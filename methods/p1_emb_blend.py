"""SECONDARY (text), R7: a text router's score blended with the uncertainty gate, w chosen inside fit() by inner LOPO.

score = (1 - w) * z(base score) + w * z(direct_uncertainty), z() with training statistics; w = 1 is the gate.
w is chosen from ``grid`` exactly as in methods/p1_tuned_blend.py (inner leave-one-date-partition-out on the training
frame; inner Brier with the harness block rule; ties to the largest w). The base is any R7 text router given by
class name and keyword arguments (so its configuration is part of this method's configuration); its no-text twin is
the same blend of the base's twin.
"""
from __future__ import annotations

import numpy as np

from methods.p1_emb_exact import P1EmbExact
from methods.p1_emb_knn import P1EmbKNN
from methods.p1_emb_logit import P1EmbLogit
from router_harness import PRIMARY_FRACTION, RouterMethod, route_top_fraction

BASES = {"logit": P1EmbLogit, "exact": P1EmbExact, "knn": P1EmbKNN}


def _row_brier(f, route):
    y = f["y"].to_numpy(float)
    return np.where(route == 1, (f["p_routed"].to_numpy(float) - y) ** 2, (f["p_direct"].to_numpy(float) - y) ** 2)


class P1EmbBlend(RouterMethod):
    """Blend of an R7 text router (``base`` in ``BASES`` with ``base_kw``) and the gate; w by inner LOPO.

    Args:
        base: ``"logit"``, ``"exact"`` or ``"knn"``.
        base_kw: keyword arguments of the base router (a tuple of (key, value) pairs or a dict).
        grid: candidate weights w of the gate.
        fraction: routed share per block in the inner loop.
    """

    name = "p1_emb_blend"

    def __init__(self, base="logit", base_kw=(), grid=tuple(np.round(np.linspace(0, 1, 11), 2)),
                 fraction=PRIMARY_FRACTION):
        self.base, self.base_kw = base, tuple(sorted(dict(base_kw).items()))
        self.grid, self.fraction = tuple(grid), fraction

    def _new_base(self):
        return BASES[self.base](**dict(self.base_kw))

    @staticmethod
    def _stats(s, u):
        return (float(s.mean()), float(s.std()) or 1.0), (float(u.mean()), float(u.std()) or 1.0)

    @staticmethod
    def _combine(s, u, stats, w):
        (sm, ss), (um, us) = stats
        return (1 - w) * (s - sm) / ss + w * (u - um) / us

    def fit(self, frame):
        """Choose w by inner LOPO on the training frame, then refit the base on all of it.

        Args:
            frame: training frame with date_partition.
        Returns:
            self (attributes w_, inner_curve_, base_, stats_).
        """
        parts = frame["date_partition"].to_numpy()
        losses = {w: [] for w in self.grid}
        for p in sorted(set(parts)):
            tr, va = np.where(parts != p)[0], np.where(parts == p)[0]
            ftr, fva = frame.iloc[tr], frame.iloc[va]
            b = self._new_base().fit(ftr)
            stats = self._stats(b.score(ftr), ftr["direct_uncertainty"].to_numpy(float))
            s, u = b.score(fva), fva["direct_uncertainty"].to_numpy(float)
            for w in self.grid:
                losses[w].append(_row_brier(fva, route_top_fraction(fva, self._combine(s, u, stats, w), self.fraction)))
        self.inner_curve_ = {w: float(np.concatenate(v).mean()) for w, v in losses.items()}
        best = min(self.inner_curve_.values())
        self.w_ = max(w for w, v in self.inner_curve_.items() if v <= best + 1e-9)
        self.base_ = self._new_base().fit(frame)
        self.stats_ = self._stats(self.base_.score(frame), frame["direct_uncertainty"].to_numpy(float))
        self.n_features_ = getattr(self.base_, "n_features_", np.nan)
        return self

    def score(self, frame):
        """Blended standardised score (higher = route first)."""
        return self._combine(self.base_.score(frame), frame["direct_uncertainty"].to_numpy(float), self.stats_, self.w_)
