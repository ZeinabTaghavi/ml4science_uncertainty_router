"""SECONDARY (text), R7: P1-exact on F0 (methods/p1_fe_exact.py) with PCA(k) of a frozen text embedding added to the
y* model, to the routed-forecast model, or to both.

score(x) = E[Brier_direct | x] - E[Brier_routed | x]
         = y* (1-p)^2 + (1-y*) p^2 - { y* [(1-m1)^2 + v1] + (1-y*) [m0^2 + v0] }      (as in P1ExactFE)

* y* = P(Y=1 | x): L2 logistic regression on F0 [+ PCA(k)]; (k, C) by inner grouped CV (log loss).
* E[p_routed | x, Y]: ridge on [F0 [+ PCA(k)], Y, Y x u]; (k, alpha) by inner grouped CV (squared error);
  residual variance per outcome.
The no-text twin is ``where="none"``: both components on F0 with the same grids and inner selection (k = 0).
Every statistic (F0 scaling, PCA, its scaling, k, C, alpha) is fitted inside fit() on the training frame only.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss

from methods._p1_fe_parts import ALPHA_GRID, inner_folds
from methods.p1_emb_logit import C_GRID, K_GRID, FeatEmb
from router_harness import RouterMethod

PLACES = ("ystar", "routed", "both", "none")


class _YStar:
    """y* on F0 + PCA(k); (k, C) by inner grouped CV."""

    def __init__(self, emb_kw, k_grid, C_grid):
        self.emb_kw, self.k_grid, self.C_grid = emb_kw, k_grid, C_grid

    def fit(self, frame):
        """Choose (k, C) by inner grouped CV on log loss, then refit on the whole training frame."""
        y, loss = frame["y"].astype(int).to_numpy(), {}
        for k in self.k_grid:
            per = {C: [] for C in self.C_grid}
            for a, b in inner_folds(frame):
                blk = FeatEmb(k=k, **self.emb_kw).fit(frame.iloc[a])
                Xa, Xb = blk.transform(frame.iloc[a]), blk.transform(frame.iloc[b])
                for C in self.C_grid:
                    p = LogisticRegression(C=C, max_iter=5000).fit(Xa, y[a]).predict_proba(Xb)[:, 1]
                    per[C].append(log_loss(y[b], p, labels=[0, 1]))
            loss.update({(k, C): float(np.mean(v)) for C, v in per.items()})
        self.loss_ = loss
        self.k_, self.C_ = min(loss, key=loss.get)
        self.blk_ = FeatEmb(k=self.k_, **self.emb_kw).fit(frame)
        self.clf_ = LogisticRegression(C=self.C_, max_iter=5000).fit(self.blk_.transform(frame), y)
        return self

    def predict(self, frame):
        """y* = P(Y = 1 | x) for each row."""
        return self.clf_.predict_proba(self.blk_.transform(frame))[:, 1]


class _Routed:
    """E[p_routed | x, Y] = ridge on [F0 + PCA(k), Y, Y x u]; (k, alpha) by inner grouped CV; variance per Y."""

    def __init__(self, emb_kw, k_grid, alpha_grid):
        self.emb_kw, self.k_grid, self.alpha_grid = emb_kw, k_grid, alpha_grid

    @staticmethod
    def _design(blk, frame, y):
        X = blk.transform(frame)
        u_col = blk.fe.feature_names_.index("u")
        y = np.asarray(y, float)
        return np.hstack([X, y[:, None], (X[:, u_col] * y)[:, None]])

    def fit(self, frame):
        """Choose (k, alpha) by inner grouped CV on squared error, refit, and store the residual variance per Y."""
        y, t, loss = frame["y"].to_numpy(float), frame["p_routed"].to_numpy(float), {}
        for k in self.k_grid:
            per = {a: [] for a in self.alpha_grid}
            for a_idx, b_idx in inner_folds(frame):
                fa, fb = frame.iloc[a_idx], frame.iloc[b_idx]
                blk = FeatEmb(k=k, **self.emb_kw).fit(fa)
                Xa, Xb = self._design(blk, fa, y[a_idx]), self._design(blk, fb, y[b_idx])
                for al in self.alpha_grid:
                    pred = Ridge(alpha=al).fit(Xa, t[a_idx]).predict(Xb)
                    per[al].append(float(np.mean((t[b_idx] - pred) ** 2)))
            loss.update({(k, al): float(np.mean(v)) for al, v in per.items()})
        self.loss_ = loss
        self.k_, self.alpha_ = min(loss, key=loss.get)
        self.blk_ = FeatEmb(k=self.k_, **self.emb_kw).fit(frame)
        self.reg_ = Ridge(alpha=self.alpha_).fit(self._design(self.blk_, frame, y), t)
        r2 = (t - np.clip(self.reg_.predict(self._design(self.blk_, frame, y)), 0, 1)) ** 2
        self.v_ = {c: float(r2[y == c].mean()) for c in (0, 1)}
        return self

    def moments(self, frame):
        """(m1, m0, v1, v0): mean and variance of p_routed given Y = 1 and Y = 0."""
        n = len(frame)
        m1 = np.clip(self.reg_.predict(self._design(self.blk_, frame, np.ones(n))), 0, 1)
        m0 = np.clip(self.reg_.predict(self._design(self.blk_, frame, np.zeros(n))), 0, 1)
        return m1, m0, np.full(n, self.v_[1]), np.full(n, self.v_[0])


class P1EmbExact(RouterMethod):
    """P1-exact expected Brier gain on F0, with a frozen text embedding in y*, the routed model, both or none.

    Args:
        encoder, field, pooling: the cached embedding (methods/_p1_emb.py).
        where: ``"ystar"``, ``"routed"``, ``"both"`` or ``"none"`` (the no-text twin).
        k_grid, C_grid, alpha_grid: inner-CV grids (k for the text components; C for y*; alpha for the ridge).
    """

    name = "p1_emb_exact"

    def __init__(self, encoder="minilm", field="qr", pooling=None, where="ystar", k_grid=K_GRID, C_grid=C_GRID,
                 alpha_grid=ALPHA_GRID):
        if where not in PLACES:
            raise ValueError(f"where must be one of {PLACES}")
        self.encoder, self.field, self.pooling, self.where = encoder, field, pooling, where
        self.k_grid, self.C_grid, self.alpha_grid = tuple(k_grid), tuple(C_grid), tuple(alpha_grid)

    def fit(self, frame):
        """Fit y* and the routed-given-Y model, each with its own inner (k, C) or (k, alpha) selection.

        Args:
            frame: training frame.
        Returns:
            self (attributes ys_, rg_, chosen_, n_features_).
        """
        kw = dict(features="F0", encoder=self.encoder, field=self.field, pooling=self.pooling)
        k_y = self.k_grid if self.where in ("ystar", "both") else (0,)
        k_r = self.k_grid if self.where in ("routed", "both") else (0,)
        # the missing-response indicator belongs to the text field: the twin keeps it only where text would enter
        kw_y = kw if self.where in ("ystar", "both", "none") else dict(kw, field="question")
        kw_r = kw if self.where in ("routed", "both", "none") else dict(kw, field="question")
        self.ys_ = _YStar(kw_y, k_y, self.C_grid).fit(frame)
        self.rg_ = _Routed(kw_r, k_r, self.alpha_grid).fit(frame)
        self.chosen_ = {"k_ystar": self.ys_.k_, "C": self.ys_.C_, "k_routed": self.rg_.k_, "alpha": self.rg_.alpha_}
        self.n_features_ = self.ys_.blk_.n_features_ + self.rg_.blk_.n_features_
        return self

    def score(self, frame):
        """Exact expected Brier gain of routing each row (higher = route first)."""
        ys = self.ys_.predict(frame)
        p = frame["p_direct"].to_numpy(float)
        m1, m0, v1, v0 = self.rg_.moments(frame)
        return ys * (1 - p) ** 2 + (1 - ys) * p ** 2 - (ys * ((1 - m1) ** 2 + v1) + (1 - ys) * (m0 ** 2 + v0))
