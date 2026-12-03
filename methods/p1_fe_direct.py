"""Direct-target learners on engineered feature sets (round 2): the fair baselines for P1.

They learn the routing target directly instead of going through the expected-gain formula:
* ``learner="logit"``: L2 logistic regression of 1[Delta > 0]; C by inner grouped CV (log loss);
* ``learner="ridge"``: ridge regression of Delta; alpha by inner grouped CV (squared error);
* ``learner="gbm"``: shallow gradient boosting classifier of 1[Delta > 0]; (max_depth, max_iter) by inner
  grouped CV (log loss) over ``GBM_GRID``; learning rate 0.05, min_samples_leaf 20, l2 1.0 fixed.
Every statistic and hyperparameter is fitted inside fit() on the training frame only.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import log_loss

from methods._p1_fe_parts import ALPHA_GRID, C_GRID, inner_folds
from methods._p1_features import P1Features
from router_harness import SEED, RouterMethod, target_delta, target_help

GBM_GRID = tuple((d, it) for d in (1, 2, 3) for it in (10, 25, 50, 100, 200, 400))


def _gbm(depth, iters):
    """Gradient-boosting classifier with the fixed settings and the given depth and iterations."""
    return HistGradientBoostingClassifier(max_depth=depth, max_iter=iters, learning_rate=0.05, l2_regularization=1.0,
                                          min_samples_leaf=20, random_state=SEED)


def select_gbm(X, y, folds, grid=GBM_GRID):
    """Inner grouped CV over (max_depth, max_iter); returns the best pair by mean log loss."""
    loss = {}
    for d, it in grid:
        fold_losses = [log_loss(y[b], _gbm(d, it).fit(X[a], y[a]).predict_proba(X[b])[:, 1], labels=[0, 1])
                       for a, b in folds]
        loss[(d, it)] = float(np.mean(fold_losses))
    return min(loss, key=loss.get), loss


class FEDirect(RouterMethod):
    """Direct-target router: a logit, ridge or gbm learner of the routing target on an engineered feature set.

    Args:
        learner: ``"logit"``, ``"ridge"`` or ``"gbm"``.
        features: feature-set key (``"F0"`` ... ``"F4"``) or group tuple for ``P1Features``.
    """

    name = "p1_fe_direct"

    def __init__(self, learner="logit", features="F2"):
        self.learner, self.features = learner, features

    def fit(self, frame):
        """Fit the feature set and the chosen learner, with hyperparameters picked by inner grouped CV.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes fe_, m_, chosen_, n_features_; inner_loss_ for gbm).
        """
        self.fe_ = P1Features(self.features, standardize=self.learner != "gbm").fit(frame)
        X, folds = self.fe_.transform(frame).to_numpy(), inner_folds(frame)
        if self.learner == "logit":
            self.m_ = LogisticRegressionCV(Cs=list(C_GRID), cv=folds, scoring="neg_log_loss", max_iter=5000)
            self.m_.fit(X, target_help(frame))
            self.chosen_ = {"C": float(self.m_.C_[0]), "n_iter": int(np.max(self.m_.n_iter_))}
        elif self.learner == "ridge":
            self.m_ = RidgeCV(alphas=list(ALPHA_GRID), cv=folds).fit(X, target_delta(frame))
            self.chosen_ = {"alpha": float(self.m_.alpha_)}
        else:
            (d, it), self.inner_loss_ = select_gbm(X, target_help(frame), folds)
            self.m_ = _gbm(d, it).fit(X, target_help(frame))
            self.chosen_ = {"max_depth": d, "max_iter": it, "n_iter": int(self.m_.n_iter_)}
        self.n_features_ = self.fe_.n_features_
        return self

    def score(self, frame):
        """Routing score: predicted Delta for ridge, predicted P(Delta > 0) otherwise (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        X = self.fe_.transform(frame).to_numpy()
        return self.m_.predict(X) if self.learner == "ridge" else self.m_.predict_proba(X)[:, 1]
