"""Regime-aware router, continuous version (P3 variant, tutorial "things to try" item 3).

The two-regime split of ``regime_ridge`` / ``regime_gated`` is a step function of the market's own
uncertainty ``mu``: the coefficients jump between "decisive" and "unsure". Here the switch is replaced by a
smooth second-order basis, so the coefficients can drift continuously instead of jumping:

    features: dis, dis*mu, dis*mu^2, u, u*mu, u*mu^2      (dis = |p_direct - market|, u = 1 - |2p_direct - 1|)
    score   = ridge prediction of Delta

``mu`` is ``external_market_uncertainty``. No statistics are computed in ``score()``: the scaling is fitted.
Knob: ``alpha`` (ridge strength). Small features x 714 rows, so keep ``alpha`` moderate.
"""
import numpy as np
from sklearn.linear_model import Ridge

from router_harness import RouterMethod, target_delta


class RegimeQuad(RouterMethod):
    name = "regime_quad"

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.n_features_ = 6

    def _X(self, frame):
        dis = frame["direct_market_disagreement"].to_numpy(float)
        u = frame["direct_uncertainty"].to_numpy(float)
        mu = frame["external_market_uncertainty"].to_numpy(float)
        return np.c_[dis, dis * mu, dis * mu ** 2, u, u * mu, u * mu ** 2]

    def fit(self, frame):
        X = self._X(frame)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        self.model_ = Ridge(alpha=self.alpha).fit((X - self.mu_) / self.sd_, target_delta(frame))
        return self

    def score(self, frame):
        return self.model_.predict((self._X(frame) - self.mu_) / self.sd_)
