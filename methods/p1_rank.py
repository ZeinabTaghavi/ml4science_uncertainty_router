"""Budget-aware pairwise ranking router (round 2): learn the ORDER of rows inside each routing block.

The routing rule only uses the order of the scores inside each model x date_partition block (top 20% routed),
so the natural objective is a ranking loss within blocks, not a regression of Delta over all rows.
For every pair (i, j) of training rows in the same block with Delta_i != Delta_j, a linear score s(x) = w'x is
fitted by L2 logistic regression on x_i - x_j with label 1[Delta_i > Delta_j] and weight |Delta_i - Delta_j|
(pairs whose order matters more for the Brier score count more; RankNet with a linear scorer).
C is chosen inside fit() by inner question-grouped CV on the weighted pairwise log loss of held-out pairs.
date_partition only defines the blocks of the training pairs; it is never a feature.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from methods._p1_fe_parts import C_GRID, inner_folds
from methods._p1_features import P1Features
from router_harness import RouterMethod, target_delta


def block_pairs(frame, rows=None) -> tuple[np.ndarray, np.ndarray]:
    """All ordered pairs (i, j), i < j, of positional rows that share a model x date_partition block.

    Args:
        frame: training frame with ``model`` and ``date_partition``.
        rows: optional positional subset; pairs are formed only among these rows.
    Returns:
        (i, j): two integer arrays of equal length.
    """
    rows = np.arange(len(frame)) if rows is None else np.asarray(rows)
    keys = (frame["model"].astype(str) + "|" + frame["date_partition"].astype(str)).to_numpy()[rows]
    ii, jj = [], []
    for k in np.unique(keys):
        r = rows[keys == k]
        a, b = np.triu_indices(len(r), 1)
        ii.append(r[a])
        jj.append(r[b])
    return (np.concatenate(ii), np.concatenate(jj)) if ii else (np.zeros(0, int), np.zeros(0, int))


def pair_data(X, d, i, j):
    """Pairwise design: differences x_i - x_j, labels 1[d_i > d_j], weights |d_i - d_j|; ties dropped.

    Both orientations are included so that the problem is symmetric and needs no intercept.
    """
    keep = d[i] != d[j]
    i, j = i[keep], j[keep]
    Z = X[i] - X[j]
    y = (d[i] > d[j]).astype(int)
    w = np.abs(d[i] - d[j])
    return np.vstack([Z, -Z]), np.r_[y, 1 - y], np.r_[w, w]


def _pair_loss(model, Z, y, w):
    """Weighted pairwise log loss of a fitted pair model on pairs (Z, y, w)."""
    p = np.clip(model.predict_proba(Z)[:, 1], 1e-12, 1 - 1e-12)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


class P1PairwiseRank(RouterMethod):
    """Linear pairwise ranker within routing blocks, C by inner grouped CV.

    Args:
        features: feature-set key for ``P1Features`` (default ``"F0"``: logit p, uncertainty, model).
        C_grid: candidate inverse regularisation strengths.
    """

    name = "p1_pairwise_rank"

    def __init__(self, features="F0", C_grid=C_GRID):
        self.features, self.C_grid = features, tuple(C_grid)

    def _fit_pairs(self, X, d, frame, rows, C):
        """Fit the no-intercept logistic pair model on the block pairs among ``rows`` (None = all)."""
        Z, y, w = pair_data(X, d, *block_pairs(frame, rows))
        return LogisticRegression(C=C, fit_intercept=False, max_iter=5000).fit(Z, y, sample_weight=w)

    def _select_C(self, X, d, frame) -> dict:
        """Inner grouped-CV pairwise log loss for every C in the grid (C -> loss)."""
        loss = {}
        for C in self.C_grid:
            fold_losses = []
            for a, b in inner_folds(frame):
                m = self._fit_pairs(X, d, frame, a, C)
                fold_losses.append(_pair_loss(m, *pair_data(X, d, *block_pairs(frame, b))))
            loss[C] = float(np.mean(fold_losses))
        return loss

    def fit(self, frame):
        """Fit features, choose C by inner grouped CV, refit the ranker on all pairs of ``frame``.

        Args:
            frame: training frame as passed by the harness (contains ``y`` and ``p_routed`` for the target).
        Returns:
            self, with ``C_``, ``inner_loss_``, ``n_iter_`` and ``coef_``.
        """
        self.fe_ = P1Features(self.features).fit(frame)
        X, d = self.fe_.transform(frame).to_numpy(), target_delta(frame)
        self.inner_loss_ = self._select_C(X, d, frame)
        self.C_ = min(self.inner_loss_, key=self.inner_loss_.get)
        self.m_ = self._fit_pairs(X, d, frame, None, self.C_)
        self.n_iter_ = int(np.max(self.m_.n_iter_))
        self.coef_ = dict(zip(self.fe_.feature_names_, self.m_.coef_[0]))
        return self

    def score(self, frame):
        """Linear ranking score w'x (higher = route first)."""
        return self.fe_.transform(frame).to_numpy() @ self.m_.coef_[0]
