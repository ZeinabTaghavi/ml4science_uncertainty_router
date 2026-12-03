"""Recency-weighted routers (round 3): a response to the temporal drift of the routing signal.

Round 2 showed that the value of routing by the direct forecast's uncertainty shrinks over time (train ->
forward chaining -> validation). A router fitted with equal weights on all training partitions may therefore
follow an older relation. Here every training row gets the weight

    w = 0.5 ** (age / h),   age = number of date partitions between the row's partition and the latest
                                  training partition (0 for the latest),

with half-life h (in partitions; h = inf gives equal weights, i.e. the unweighted router). h is chosen inside
fit() by an inner FORWARD criterion on the training frame only: for each of the last ``n_inner`` training
partitions (fewer if the frame is short, keeping at least 2 earlier partitions), fit on the earlier partitions with that h, route the partition with the harness block rule, and
average the routed Brier. Ties go to the largest h (least weighting). date_partition defines the weights and the
inner folds; it is never a feature.

Base routers (``base``):
* ``"logit_F0"`` / ``"logit_F1"``: weighted L2 logistic regression of 1[Delta > 0] on the feature set, C by
  inner question-grouped CV (as FEDirect);
* ``"shifted"``: the shifted asymmetric gate (methods/p1_shifted_gate.py) with weighted choice of (c, r),
  bagged over ``bags`` Bayesian bootstraps of the questions.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegressionCV

from methods._p1_fe_parts import C_GRID, inner_folds
from methods._p1_features import P1Features
from methods.p1_nested_select import count_convergence_warnings, routed_brier
from methods.p1_shifted_gate import P1ShiftedGate
from router_harness import PRIMARY_FRACTION, SEED, RouterMethod, route_top_fraction, target_help

HALF_LIVES = (np.inf, 8.0, 4.0, 2.0, 1.0)


def partition_age(frame) -> np.ndarray:
    """Age of each row in date partitions, 0 for the latest partition of ``frame``."""
    parts = frame["date_partition"].astype(str).to_numpy()
    order = {p: i for i, p in enumerate(sorted(set(parts)))}
    rank = np.array([order[p] for p in parts], float)
    return rank.max() - rank


def recency_weights(frame, half_life) -> np.ndarray:
    """Weights 0.5 ** (age / half_life), normalised to mean 1; all ones for an infinite half-life."""
    if not np.isfinite(half_life):
        return np.ones(len(frame))
    w = 0.5 ** (partition_age(frame) / half_life)
    return w / w.mean()


class _WeightedLogit:
    """L2 logistic regression of 1[Delta > 0] with row weights; C by inner question-grouped CV."""

    def __init__(self, features, C_grid=C_GRID):
        self.features, self.C_grid = features, tuple(C_grid)

    def fit(self, frame, w):
        """Fit features and the weighted logistic model (row weights ``w``); sets ``C_``."""
        self.fe_ = P1Features(self.features).fit(frame)
        X = self.fe_.transform(frame).to_numpy()
        self.m_ = LogisticRegressionCV(Cs=list(self.C_grid), cv=inner_folds(frame), scoring="neg_log_loss",
                                       max_iter=5000).fit(X, target_help(frame), sample_weight=w)
        self.C_ = float(self.m_.C_[0])
        return self

    def score(self, frame):
        """Predicted P(Delta > 0) (higher = route first)."""
        return self.m_.predict_proba(self.fe_.transform(frame).to_numpy())[:, 1]


class P1Recency(RouterMethod):
    """Router fitted with recency weights whose half-life is chosen inside fit() by an inner forward criterion.

    Args:
        base: ``"logit_F0"``, ``"logit_F1"`` or ``"shifted"``.
        half_lives: candidate half-lives in date partitions (``inf`` = unweighted).
        n_inner: number of latest training partitions used as inner forward test partitions.
        fraction: routed share per block used by the inner criterion.
        bags: Bayesian bootstraps for the ``"shifted"`` base.
        seed: seed of the bootstraps.
    """

    name = "p1_recency"

    def __init__(self, base="logit_F0", half_lives=HALF_LIVES, n_inner=3, fraction=PRIMARY_FRACTION, bags=50,
                 seed=SEED):
        self.base, self.half_lives, self.n_inner = base, tuple(half_lives), n_inner
        self.fraction, self.bags, self.seed = fraction, bags, seed

    def _fit_base(self, frame, half_life):
        """Fit the base router on ``frame`` with recency weights of half-life ``half_life``."""
        w = recency_weights(frame, half_life)
        if self.base == "shifted":
            return P1ShiftedGate(bags=self.bags, seed=self.seed).fit(frame, row_weight=w)
        return _WeightedLogit(self.base.split("_")[1]).fit(frame, w)

    def inner_forward(self, frame) -> dict:
        """Inner forward routed Brier per half-life on ``frame`` (training rows only).

        Returns:
            dict half-life -> mean routed Brier over the last k = min(``n_inner``, n_partitions - 2)
            partitions (each fitted on all earlier ones, so at least 2); empty if k < 1.
        """
        parts = sorted(frame["date_partition"].astype(str).unique())
        k = min(self.n_inner, len(parts) - 2)
        if k < 1:
            return {}
        p = frame["date_partition"].astype(str).to_numpy()
        out = {}
        for h in self.half_lives:
            losses = []
            for q in parts[-k:]:
                tr, te = frame[p < q], frame[p == q]
                m, n = count_convergence_warnings(lambda: self._fit_base(tr, h))
                self.n_convergence_warnings_ += n
                losses.append(routed_brier(te, route_top_fraction(te, m.score(te), self.fraction)))
            out[h] = float(np.concatenate(losses).mean())
        return out

    def fit(self, frame):
        """Choose the half-life by the inner forward criterion (largest h on ties), then refit on ``frame``.

        Returns:
            self, with ``inner_brier_`` (half-life -> inner Brier), ``half_life_``, the fitted ``model_`` and
            ``n_convergence_warnings_`` (ConvergenceWarnings over all inner and final fits).
        """
        self.n_convergence_warnings_ = 0
        self.inner_brier_ = self.inner_forward(frame)
        if self.inner_brier_:
            best = min(self.inner_brier_.values())
            self.half_life_ = max(h for h, v in self.inner_brier_.items() if v <= best + 1e-12)
        else:
            self.half_life_ = np.inf
        self.model_, n = count_convergence_warnings(lambda: self._fit_base(frame, self.half_life_))
        self.n_convergence_warnings_ += n
        return self

    def score(self, frame):
        """Score of the recency-weighted base router (higher = route first)."""
        return self.model_.score(frame)
