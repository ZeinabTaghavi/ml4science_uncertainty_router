"""Shrunk-residual router (tutorial method P2b).

Plain-language idea
-------------------
Step 1 (the simple part): fit a straight line  Delta ~ a + b * |p_direct - market|  (the market gate's feature).
Step 2 (the residual): the *residual* is what the line did not explain: ``Delta - line``. We try to predict it
        from all the other features, with a very strong ridge penalty (``alpha`` = 100) that pulls every
        coefficient toward zero ("shrinks" them).
score = line + lam * predicted_residual.

If the other features carry no real signal, the shrunk correction is about zero and the score is the market
gate. The correction only matters where the data clearly supports it. Knobs: ``alpha`` (bigger = closer to the
base rule), ``lam`` (0 = exactly the line), ``with_cost``.

``use_market`` (default False = PRIMARY, no-market analysis): the line is fitted on the agent's own uncertainty
``direct_uncertainty`` (the uncertainty gate's feature) instead of |p_direct - market|. ``use_market=True`` is the
SECONDARY version described above; run it with ``H.cross_validate(..., use_market=True)``.
"""
import numpy as np
from sklearn.linear_model import Ridge

from methods._common import engineered
from router_harness import RouterMethod, target_delta


class ShrunkResidual(RouterMethod):
    name = "shrunk_residual"

    def __init__(self, lam=1.0, alpha=100.0, with_model=True, with_cost=False, use_market=False):
        self.lam, self.alpha, self.with_model, self.with_cost = lam, alpha, with_model, with_cost
        self.use_market = use_market
        self.base_ = "absd" if use_market else "u"     # the simple rule's feature

    def _Z(self, X):
        return ((X[self.cols_] - self.mu_) / self.sd_).clip(-5, 5).to_numpy()

    def fit(self, frame):
        X = engineered(frame, self.with_model, self.with_cost, self.use_market)
        self.cols_ = list(X.columns)
        self.mu_, self.sd_ = X.mean(), X.std(ddof=0).replace(0, 1)
        delta = target_delta(frame)
        absd = X[self.base_].to_numpy()
        self.b_, self.a_ = np.polyfit(absd, delta, 1)               # the simple part: a straight line
        residual = delta - (self.a_ + self.b_ * absd)                # what the line leaves unexplained
        self.r_ = Ridge(alpha=self.alpha).fit(self._Z(X), residual)  # strongly shrunk correction
        self.n_features_ = len(self.cols_)
        return self

    def score(self, frame):
        X = engineered(frame, self.with_model, self.with_cost, self.use_market)
        base = self.a_ + self.b_ * X[self.base_].to_numpy()
        return base + self.lam * self.r_.predict(self._Z(X))
