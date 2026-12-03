"""Building blocks that put a ``P1Features`` feature set into the P1 components (round 2). Not a method itself.

Every regularisation strength is chosen INSIDE ``fit()`` by an inner question-grouped 5-fold CV on the
training frame only (``inner_folds``), so nested evaluation by the harness stays honest:

* ``FEYStar``: y* = P(Y = 1 | x), L2 logistic regression on the feature set; C from ``C_GRID`` by inner log loss.
* ``FERoutedGivenY``: E[p_routed | x, Y] = ridge on [features, Y, Y x interaction features]; alpha from
  ``ALPHA_GRID`` by inner squared error; residual variance per outcome (as in ``RoutedGivenY``).
  ``y_inter`` lists the feature columns whose effect on p_routed may differ with Y (the covariance term).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import GroupKFold

from methods._p1_features import P1Features

C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
ALPHA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
N_INNER = 5


def inner_folds(frame: pd.DataFrame, n: int = N_INNER) -> list:
    """Question-grouped inner folds of the training frame (positional indices)."""
    groups = frame["split_group_id"].to_numpy()
    return list(GroupKFold(n_splits=min(n, len(np.unique(groups)))).split(frame, groups=groups))


class FEYStar:
    """y* from a feature set: L2 logistic regression of y, C chosen by inner grouped CV (log loss).

    Args:
        features: feature-set key or group tuple for ``P1Features``.
        C_grid: candidate inverse regularisation strengths.
    """

    def __init__(self, features="F0", C_grid=C_GRID):
        self.features, self.C_grid = features, tuple(C_grid)

    def fit(self, frame: pd.DataFrame) -> "FEYStar":
        """Fit the feature set and the logistic regression of y, choosing C by inner grouped CV.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes fe_, clf_, C_, n_iter_).
        """
        self.fe_ = P1Features(self.features).fit(frame)
        X, y = self.fe_.transform(frame).to_numpy(), frame["y"].astype(int).to_numpy()
        self.clf_ = LogisticRegressionCV(Cs=list(self.C_grid), cv=inner_folds(frame), scoring="neg_log_loss",
                                         max_iter=5000).fit(X, y)
        self.C_ = float(self.clf_.C_[0])
        self.n_iter_ = int(np.max(self.clf_.n_iter_))
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict y* = P(Y = 1 | x) for each row.

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of probabilities.
        """
        return self.clf_.predict_proba(self.fe_.transform(frame).to_numpy())[:, 1]


class FERoutedGivenY:
    """E[p_routed | x, Y] and Var[p_routed | x, Y] from a feature set (ridge, alpha by inner grouped CV).

    Args:
        features: feature set for the mean of p_routed.
        y_inter: feature columns interacted with Y (default: ``("u",)``, the uncertainty), so that the gap
            kappa(x) = E[p_routed | x, Y=1] - E[p_routed | x, Y=0] can vary with x.
        alpha_grid: candidate ridge penalties.
    """

    def __init__(self, features="F0", y_inter=("u",), alpha_grid=ALPHA_GRID):
        self.features, self.y_inter, self.alpha_grid = features, tuple(y_inter), tuple(alpha_grid)

    def _design(self, frame, y):
        """Design matrix: features plus Y and the Y x feature interactions in ``y_inter``."""
        X = self.fe_.transform(frame)
        y = np.asarray(y, float)
        inter = X[list(self.y_inter)].to_numpy() * y[:, None] if self.y_inter else np.zeros((len(X), 0))
        return np.hstack([X.to_numpy(), y[:, None], inter])

    def fit(self, frame: pd.DataFrame) -> "FERoutedGivenY":
        """Fit the feature set and the ridge of p_routed on [features, Y, Y x interactions]; alpha by inner CV.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes fe_, reg_, alpha_, v_ = residual variance per outcome).
        """
        self.fe_ = P1Features(self.features).fit(frame)
        y, t = frame["y"].to_numpy(float), frame["p_routed"].to_numpy(float)
        self.reg_ = RidgeCV(alphas=list(self.alpha_grid), cv=inner_folds(frame)).fit(self._design(frame, y), t)
        self.alpha_ = float(self.reg_.alpha_)
        r2 = (t - np.clip(self.reg_.predict(self._design(frame, y)), 0, 1)) ** 2
        self.v_ = {k: float(r2[y == k].mean()) for k in (0, 1)}
        return self

    def moments(self, frame: pd.DataFrame):
        """Returns (m1, m0, v1, v0): conditional means and variances of p_routed given Y = 1 and Y = 0."""
        n = len(frame)
        m1 = np.clip(self.reg_.predict(self._design(frame, np.ones(n))), 0, 1)
        m0 = np.clip(self.reg_.predict(self._design(frame, np.zeros(n))), 0, 1)
        return m1, m0, np.full(n, self.v_[1]), np.full(n, self.v_[0])
