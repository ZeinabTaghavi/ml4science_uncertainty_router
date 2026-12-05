"""SECONDARY (text), R7: F0 plus PCA(k) of a frozen text embedding in an L2 logistic regression of 1[Delta > 0].

The no-text twin is the same class with ``k_grid=(0,)``: F0 alone, the same C grid and the same inner selection.
Inside ``fit()`` (training frame only): for every k, the F0 statistics, the PCA and its scaling are refitted on each
inner question-grouped training part (methods/_p1_fe_parts.py: inner_folds), and (k, C) is chosen by the mean inner
log loss; the chosen model is then refitted on the whole training frame. The embedding is a fixed function of the
text (methods/_p1_emb.py); nothing post-routing is ever an input.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from methods._p1_emb import EmbBlock
from methods._p1_fe_parts import inner_folds
from methods._p1_features import P1Features
from router_harness import RouterMethod, target_help

K_GRID = (4, 8, 16, 32)
C_GRID = (0.001, 0.01, 0.1, 1.0)


class FeatEmb:
    """Feature set (``P1Features``) plus an ``EmbBlock``, both fitted on the same training rows."""

    def __init__(self, features="F0", encoder="minilm", field="question", pooling=None, k=8):
        self.fe = P1Features(features)
        self.emb = EmbBlock(encoder, field, pooling, k)

    def fit(self, frame):
        """Fit both blocks on ``frame``."""
        self.fe.fit(frame)
        self.emb.fit(frame)
        return self

    def transform(self, frame) -> np.ndarray:
        """[features, embedding components] for ``frame``."""
        return np.hstack([self.fe.transform(frame).to_numpy(), self.emb.transform(frame)])

    @property
    def n_features_(self) -> int:
        """Number of output columns (structured features plus embedding block)."""
        return self.fe.n_features_ + self.emb.n_features_


def _lr(C):
    return LogisticRegression(C=C, max_iter=5000)


class P1EmbLogit(RouterMethod):
    """F0 + PCA(k) of an embedding -> L2 logistic regression of 1[Delta > 0]; (k, C) by inner grouped CV.

    Args:
        encoder, field, pooling: the cached embedding (methods/_p1_emb.py); pooling None = encoder's primary.
        k_grid: candidate numbers of PCA components ((0,) = the no-text twin).
        C_grid: candidate inverse L2 strengths.
        features: the structured feature set (F0 by default).
    """

    name = "p1_emb_logit"

    def __init__(self, encoder="minilm", field="question", pooling=None, k_grid=K_GRID, C_grid=C_GRID,
                 features="F0"):
        self.encoder, self.field, self.pooling = encoder, field, pooling
        self.k_grid, self.C_grid, self.features = tuple(k_grid), tuple(C_grid), features

    def _block(self, k):
        return FeatEmb(self.features, self.encoder, self.field, self.pooling, k)

    def select(self, frame) -> dict:
        """Mean inner log loss of every (k, C) (inner question-grouped folds of ``frame``)."""
        y, loss = target_help(frame), {}
        folds = inner_folds(frame)
        for k in self.k_grid:
            per_c = {C: [] for C in self.C_grid}
            for a, b in folds:
                fa, fb = frame.iloc[a], frame.iloc[b]
                blk = self._block(k).fit(fa)
                Xa, Xb = blk.transform(fa), blk.transform(fb)
                for C in self.C_grid:
                    p = _lr(C).fit(Xa, y[a]).predict_proba(Xb)[:, 1]
                    per_c[C].append(log_loss(y[b], p, labels=[0, 1]))
            loss.update({(k, C): float(np.mean(v)) for C, v in per_c.items()})
        return loss

    def fit(self, frame):
        """Choose (k, C) by inner grouped CV, then refit the blocks and the model on the whole training frame.

        Args:
            frame: training frame.
        Returns:
            self (attributes chosen_, inner_loss_, blk_, m_, n_features_).
        """
        self.inner_loss_ = self.select(frame)
        k, C = min(self.inner_loss_, key=self.inner_loss_.get)
        self.chosen_ = {"k": k, "C": C}
        self.blk_ = self._block(k).fit(frame)
        self.m_ = _lr(C).fit(self.blk_.transform(frame), target_help(frame))
        self.n_features_ = self.blk_.n_features_
        return self

    def score(self, frame):
        """Predicted P(Delta > 0) (higher = route first)."""
        return self.m_.predict_proba(self.blk_.transform(frame))[:, 1]
