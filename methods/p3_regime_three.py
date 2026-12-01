"""Regime-aware router with three regimes (P3 variant, tutorial "things to try" item 3).

``regime_ridge`` uses two regimes with a smooth switch between ``lo`` and ``hi``. Train has three
reasonably populated groups of market uncertainty (section 3f of notebook 03), and the middle group is a
third of validation: below 0.1 (decisive), 0.1--0.4 (middle), 0.4 and above (unsure). This method gives
each regime its own coefficients:

    features: dis*r_k and u*r_k for k in {decisive, middle, unsure}, r_k = 1{mu in regime k}
    score   = ridge prediction of Delta

The regime indicators depend on one covariate row by row, so ``score()`` stays stateless.
Knobs: ``alpha``, ``edges`` (the two cut points of ``mu``).
"""
import numpy as np
from sklearn.linear_model import Ridge

from router_harness import RouterMethod, target_delta


class RegimeThree(RouterMethod):
    name = "regime_three"

    def __init__(self, alpha=1.0, edges=(0.1, 0.4)):
        self.alpha = alpha
        self.edges = tuple(edges)
        self.n_features_ = 6

    def _X(self, frame):
        dis = frame["direct_market_disagreement"].to_numpy(float)
        u = frame["direct_uncertainty"].to_numpy(float)
        mu = frame["external_market_uncertainty"].to_numpy(float)
        lo, hi = self.edges
        parts = []
        for mask in ((mu < lo), (mu >= lo) & (mu < hi), (mu >= hi)):
            m = mask.astype(float)
            parts += [dis * m, u * m]
        return np.column_stack(parts)

    def fit(self, frame):
        X = self._X(frame)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        self.model_ = Ridge(alpha=self.alpha).fit((X - self.mu_) / self.sd_, target_delta(frame))
        return self

    def score(self, frame):
        return self.model_.predict((self._X(frame) - self.mu_) / self.sd_)
