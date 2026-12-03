"""Shifted asymmetric uncertainty gate (round 2): the gate's tent with a learned centre and slope ratio.

The uncertainty gate ranks rows by 1 - |2 p - 1|, a symmetric tent with its peak at p_direct = 0.5. The data
show an asymmetric picture (routing helps for p_direct in 0.3-0.55 and tends to hurt above 0.7; Figure 4 of the
report), so this router ranks by an asymmetric tent

    score(p) = -(c - p) / c          for p <= c
    score(p) = -r (p - c) / (1 - c)  for p >  c

with peak c and slope ratio r (r > 1: forecasts above the peak are penalised more). The routing rule only uses
the order within a block, so (c, r) are the only parameters; (c, r) = (0.5, 1) is exactly the gate. Both are
chosen inside fit() from a grid of 81 pairs by the Brier of the training frame routed with the block rule;
the tent has no other fitted part, so this is the same as an inner leave-one-partition-out criterion. Ties prefer
the gate's values. With ``bags`` the choice is repeated under Bayesian bootstrap weights of the questions and the
tent scores are averaged. date_partition only defines the routing blocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from methods.p1_nested_select import routed_brier
from router_harness import PRIMARY_FRACTION, SEED, RouterMethod, route_top_fraction

CENTRES = (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)
RATIOS = (0.1, 0.2, 0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def tent(p, c, r) -> np.ndarray:
    """Asymmetric tent score with peak ``c`` and slope ratio ``r`` (higher = route first)."""
    p = np.asarray(p, float)
    return np.where(p <= c, -(c - p) / c, -r * (p - c) / (1 - c))


class P1ShiftedGate(RouterMethod):
    """Uncertainty gate with peak and asymmetry chosen inside fit() on the training frame.

    Args:
        centres: candidate peaks c.
        ratios: candidate slope ratios r.
        fraction: routed share per block used by the inner criterion.
        bags: 0 = one choice on the training frame; B > 0 = B choices under Bayesian bootstrap weights of the
            questions, whose tent scores are averaged (reduces the variance of the grid choice).
        seed: seed of the bootstrap weights.
    """

    name = "p1_shifted_gate"

    def __init__(self, centres=CENTRES, ratios=RATIOS, fraction=PRIMARY_FRACTION, bags=0, seed=SEED):
        self.centres, self.ratios, self.fraction = tuple(centres), tuple(ratios), fraction
        self.bags, self.seed = bags, seed

    def _row_brier(self, frame) -> dict:
        """Per-row Brier for each (c, r) when every date partition is routed with the block rule."""
        parts = frame["date_partition"].to_numpy()
        p = frame["p_direct"].to_numpy(float)
        out = {}
        for c in self.centres:
            for r in self.ratios:
                s, loss = tent(p, c, r), np.zeros(len(frame))
                for q in set(parts):
                    m = parts == q
                    loss[m] = routed_brier(frame[m], route_top_fraction(frame[m], s[m], self.fraction))
                out[(c, r)] = loss
        return out

    @staticmethod
    def _best(crit: dict) -> tuple:
        """Pair with the lowest criterion; ties go to the pair closest to the gate (0.5, 1)."""
        best = min(crit.values())
        ties = [k for k, v in crit.items() if v <= best + 1e-12]
        return min(ties, key=lambda k: (abs(k[0] - 0.5), abs(np.log(k[1]))))

    def fit(self, frame, row_weight=None):
        """Choose (c, r) on ``frame``; with ``bags`` > 0, once per Bayesian bootstrap of the questions.

        Args:
            frame: training frame.
            row_weight: optional non-negative weight per row (e.g. recency weights); the criterion is the
                weighted mean routed Brier. None = equal weights (the default behaviour).
        Returns:
            self, with ``pairs_`` (the chosen (c, r) per bag, or one pair), ``c_``/``r_`` (first pair)
            and ``inner_brier_`` (unweighted training Brier per pair).
        """
        rows = self._row_brier(frame)
        keys, L = list(rows), np.vstack(list(rows.values()))
        w = np.ones(len(frame)) if row_weight is None else np.asarray(row_weight, float)
        self.inner_brier_ = dict(zip(keys, L.mean(axis=1)))
        if not self.bags:
            crit = self.inner_brier_ if row_weight is None else dict(zip(keys, L @ (w / w.sum())))
            self.pairs_ = [self._best(crit)]
        else:
            q = pd.factorize(frame["split_group_id"])[0]
            rng = np.random.default_rng(self.seed)
            self.pairs_ = []
            for _ in range(self.bags):
                b = rng.dirichlet(np.ones(q.max() + 1))[q] * w
                self.pairs_.append(self._best(dict(zip(keys, L @ (b / b.sum())))))
        self.c_, self.r_ = self.pairs_[0]
        return self

    def score(self, frame):
        """Asymmetric tent of p_direct, averaged over the chosen (c, r) pairs."""
        p = frame["p_direct"].to_numpy(float)
        return np.mean([tent(p, c, r) for c, r in self.pairs_], axis=0)
