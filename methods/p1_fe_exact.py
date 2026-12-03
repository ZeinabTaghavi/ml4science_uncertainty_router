"""P1-exact with engineered feature sets (round 2): the exact expected Brier gain with y* and the routed-forecast
model built on a ``P1Features`` feature set, regularisation chosen by inner grouped CV inside fit().

score(x) = E[Brier_direct | x] - E[Brier_routed | x]
         = y* (1-p)^2 + (1-y*) p^2 - { y* [(1-m1)^2 + v1] + (1-y*) [m0^2 + v0] }
with p = p_direct, y* = P(Y=1 | x), m_y / v_y = mean / variance of p_routed given x and Y = y.
"""
from __future__ import annotations

import numpy as np

from methods._p1_fe_parts import FERoutedGivenY, FEYStar
from router_harness import RouterMethod


class P1ExactFE(RouterMethod):
    """P1-exact expected Brier gain with y* and the routed-forecast model built on engineered feature sets.

    Args:
        ystar_features: feature set of the y* model.
        routed_features: feature set of the p_routed | x, Y model.
        y_inter: feature columns interacted with Y in the p_routed model (shape of the covariance term).
    """

    name = "p1_exact_fe"

    def __init__(self, ystar_features="F0", routed_features="F0", y_inter=("u",)):
        self.ystar_features, self.routed_features, self.y_inter = ystar_features, routed_features, tuple(y_inter)

    def fit(self, frame):
        """Fit the y* model and the routed-given-Y model on their feature sets.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes ys_, rg_, n_features_).
        """
        self.ys_ = FEYStar(self.ystar_features).fit(frame)
        self.rg_ = FERoutedGivenY(self.routed_features, self.y_inter).fit(frame)
        self.n_features_ = self.ys_.fe_.n_features_ + self.rg_.fe_.n_features_
        return self

    def components(self, frame) -> dict:
        """y*, the routed-forecast moments and the two expected Brier scores per row."""
        ys = self.ys_.predict(frame)
        p = frame["p_direct"].to_numpy(float)
        m1, m0, v1, v0 = self.rg_.moments(frame)
        e_bd = ys * (1 - p) ** 2 + (1 - ys) * p ** 2
        e_br = ys * ((1 - m1) ** 2 + v1) + (1 - ys) * (m0 ** 2 + v0)
        return {"ystar": ys, "m1": m1, "m0": m0, "e_brier_direct": e_bd, "e_brier_routed": e_br,
                "gain": e_bd - e_br}

    def expected_gain(self, frame) -> np.ndarray:
        """Exact expected Brier gain of routing each row.

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of expected gains.
        """
        return self.components(frame)["gain"]

    def score(self, frame):
        """Routing score: the exact expected gain (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        return self.expected_gain(frame)
