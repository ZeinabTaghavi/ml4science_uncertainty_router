"""Partial pooling across LLMs (round 3): shared slopes plus shrunk per-LLM deviations.

Round 2 found that almost all of every router's gain over the gate comes from one LLM (nano), and the
leave-one-model-out check shows that the relation between the direct forecast and the routing gain differs
between LLMs. A model with one slope per LLM overfits (about 140 rows per LLM); one shared slope ignores the
difference. Partial pooling sits between them: an L2 logistic regression of 1[Delta > 0] on

    [shared core features x,  tau * (one-hot(LLM) (x) x)]

where x = (logit p_direct, direct_uncertainty, direct_uncertainty^2) and the LLM one-hot is included in the
shared part. With one L2 penalty 1/C on all coefficients, the scale tau sets the RELATIVE penalty of the per-LLM
deviations (penalty 1/(C tau^2)): tau = 0 is the fully pooled model, large tau is no pooling. (C, tau) are chosen
inside fit() by inner question-grouped CV on log loss. Feature statistics (standardisation) are fitted on the
training frame only; date_partition is never a feature.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from methods._p1_fe_parts import inner_folds
from router_harness import RouterMethod, target_help

TAUS = (0.0, 0.25, 0.5, 1.0, 2.0)
POOL_C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)


class P1Pooled(RouterMethod):
    """Logistic router with shared slopes and per-LLM deviations shrunk by a scale tau chosen inside fit().

    Args:
        taus: candidate relative scales of the per-LLM deviation block (0 = fully pooled).
        C_grid: candidate inverse regularisation strengths.
    """

    name = "p1_pooled"

    def __init__(self, taus=TAUS, C_grid=POOL_C_GRID):
        self.taus, self.C_grid = tuple(taus), tuple(C_grid)

    def _core(self, frame) -> np.ndarray:
        """Shared covariates: logit p_direct (clipped), direct_uncertainty and its square."""
        p = np.clip(frame["p_direct"].to_numpy(float), 0.01, 0.99)
        u = frame["direct_uncertainty"].to_numpy(float)
        return np.column_stack([np.log(p / (1 - p)), u, u ** 2])

    def _design(self, frame, tau) -> np.ndarray:
        """Design: standardised core, LLM one-hot, and tau x (LLM one-hot x core) deviations."""
        x = (self._core(frame) - self.mu_) / self.sd_
        d = (frame["model"].astype(str).to_numpy()[:, None] == np.array(self.models_)[None, :]).astype(float)
        inter = (d[:, :, None] * x[:, None, :]).reshape(len(frame), -1)
        return np.hstack([x, d, tau * inter])

    def fit(self, frame):
        """Fit standardisation and LLM levels on ``frame``, choose (C, tau) by inner grouped CV, refit.

        Returns:
            self, with ``C_``, ``tau_``, ``inner_loss_`` ((C, tau) -> mean inner log loss) and ``m_``.
        """
        core = self._core(frame)
        self.mu_, self.sd_ = core.mean(axis=0), core.std(axis=0) + 1e-9
        self.models_ = sorted(frame["model"].astype(str).unique())
        y, folds = target_help(frame), inner_folds(frame)
        self.inner_loss_ = {}
        for tau in self.taus:
            X = self._design(frame, tau)
            for C in self.C_grid:
                losses = [log_loss(y[b], LogisticRegression(C=C, max_iter=5000).fit(X[a], y[a]).predict_proba(X[b])[:, 1],
                                   labels=[0, 1]) for a, b in folds]
                self.inner_loss_[(C, tau)] = float(np.mean(losses))
        best = min(self.inner_loss_.values())
        # ties: the most pooled (smallest tau), then the strongest penalty (smallest C)
        self.C_, self.tau_ = min((k for k, v in self.inner_loss_.items() if v <= best + 1e-12), key=lambda k: (k[1], k[0]))
        self.m_ = LogisticRegression(C=self.C_, max_iter=5000).fit(self._design(frame, self.tau_), y)
        return self

    def score(self, frame):
        """Predicted P(Delta > 0) (higher = route first)."""
        return self.m_.predict_proba(self._design(frame, self.tau_))[:, 1]
