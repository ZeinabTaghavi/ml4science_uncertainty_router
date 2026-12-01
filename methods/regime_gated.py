"""Regime-gated router (tutorial method P3b): a smaller, four-term version of the regime idea.

Plain-language idea
-------------------
Disagreement with the market (``dis``) predicts the gain only when the market is decisive. We therefore let the
market's own uncertainty ``m`` switch it down: the four features are  dis, dis*m, u, u*m  (``u`` is the agent's
uncertainty). A ridge regression of Delta on these four terms gives the score. No model dummies are used: they
would not change the order of rows inside a model x date_partition block anyway.
``soft=False`` replaces ``m`` by a hard 0/1 switch at ``threshold``.

SECONDARY method only (project decision 2026-11-28): the whole idea rests on the market columns, so it must be
run with ``H.cross_validate(..., use_market=True)``. It is the market ablation, not a primary-analysis method.
"""
import numpy as np
from sklearn.linear_model import Ridge

from router_harness import RouterMethod, target_delta


class RegimeGated(RouterMethod):
    name = "regime_gated"

    def __init__(self, alpha=1.0, soft=True, threshold=0.3):
        self.alpha, self.soft, self.threshold = alpha, soft, threshold
        self.n_features_ = 4

    def _X(self, f):
        dis = f["direct_market_disagreement"].to_numpy(float)
        u = f["direct_uncertainty"].to_numpy(float)
        m = f["external_market_uncertainty"].to_numpy(float)
        if not self.soft:
            m = (m >= self.threshold).astype(float)
        return np.c_[dis, dis * m, u, u * m]

    def fit(self, frame):
        X = self._X(frame)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        self.model_ = Ridge(alpha=self.alpha).fit((X - self.mu_) / self.sd_, target_delta(frame))
        return self

    def score(self, frame):
        return self.model_.predict((self._X(frame) - self.mu_) / self.sd_)
