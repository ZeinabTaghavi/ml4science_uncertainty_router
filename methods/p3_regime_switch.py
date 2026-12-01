"""Regime-aware router, parsimonious switch (P3 variant).

``regime_gated`` fits four coefficients: disagreement and agent uncertainty, each with and without an
interaction with market uncertainty. The unsure-market regime only has 84 rows / 18 questions in train, so
four of the six regime coefficients are estimated from very little data -- and step 2 shows one of them even
gets the "wrong" sign.

This variant takes the regime premise literally and fits the smallest possible model:

    w = decisive(mu)                                  # smooth, 1 = decisive market, 0 = unsure market
    score = a1 * dis * w + a2 * u * (1 - w)           # market signal only when decisive, agent signal only when unsure

Two coefficients, each estimated from the rows of its own regime. ``lo``/``hi`` place the smooth switch.

Knobs: ``alpha``, ``lo``, ``hi``.
"""
import numpy as np
from sklearn.linear_model import Ridge

from methods._common import decisive
from router_harness import RouterMethod, target_delta


class RegimeSwitch(RouterMethod):
    name = "regime_switch"

    def __init__(self, alpha=10.0, lo=0.15, hi=0.45):
        self.alpha, self.lo, self.hi = alpha, lo, hi
        self.n_features_ = 2

    def _X(self, frame):
        dis = frame["direct_market_disagreement"].to_numpy(float)
        u = frame["direct_uncertainty"].to_numpy(float)
        w = decisive(frame["external_market_uncertainty"].to_numpy(float), self.lo, self.hi)
        return np.c_[dis * w, u * (1 - w)]

    def fit(self, frame):
        X = self._X(frame)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        self.model_ = Ridge(alpha=self.alpha).fit((X - self.mu_) / self.sd_, target_delta(frame))
        return self

    def score(self, frame):
        return self.model_.predict((self._X(frame) - self.mu_) / self.sd_)
