"""Regime-aware router with importance weighting (P3 variant, tutorial "things to try" item 2).

The problem the weighting addresses: train is 68 % decisive-market rows, test is 49 % unsure rows (section 5.1
of notebook 03). The regime coefficients for the unsure regime are therefore fitted on rows that are rare in
training but common at scoring time.

``RegimeIW`` fits the four ``regime_gated`` terms but gives each training row the weight

    weight = target_share(regime of the row) / train_share(regime of the row)

so that the fit sees the market-uncertainty mix of the *target* split. Only **covariates** enter the weights
(the target mix comes from the market probabilities of the scoring split, never from outcomes), so this is
legitimate under the project's information boundary.

``target_mix=None`` means no weighting (identical to ``regime_gated``). The mix is a 3-tuple of shares
(decisive < 0.1, middle 0.1-0.4, unsure >= 0.4) of ``external_market_uncertainty``.

Knobs: ``alpha``, ``target_mix``, ``edges``.
"""
import numpy as np
from sklearn.linear_model import Ridge

from router_harness import RouterMethod, target_delta


class RegimeIW(RouterMethod):
    name = "regime_iw"

    def __init__(self, alpha=1.0, target_mix=None, edges=(0.1, 0.4)):
        self.alpha = alpha
        self.target_mix = None if target_mix is None else tuple(float(x) for x in target_mix)
        self.edges = tuple(edges)
        self.n_features_ = 4

    def _X(self, frame):
        dis = frame["direct_market_disagreement"].to_numpy(float)
        u = frame["direct_uncertainty"].to_numpy(float)
        m = frame["external_market_uncertainty"].to_numpy(float)
        return np.c_[dis, dis * m, u, u * m]

    def _stratum(self, frame):
        mu = frame["external_market_uncertainty"].to_numpy(float)
        lo, hi = self.edges
        return np.where(mu < lo, 0, np.where(mu < hi, 1, 2))

    def fit(self, frame):
        X = self._X(frame)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        sw = np.ones(len(frame))
        if self.target_mix is not None:
            stratum = self._stratum(frame)
            base = np.array([(stratum == k).mean() for k in range(3)])
            ratio = np.array(self.target_mix) / np.where(base > 0, base, np.nan)
            sw = np.nan_to_num(ratio[stratum], nan=1.0)
        self.model_ = Ridge(alpha=self.alpha).fit(Z, target_delta(frame), sample_weight=sw)
        return self

    def score(self, frame):
        return self.model_.predict((self._X(frame) - self.mu_) / self.sd_)
