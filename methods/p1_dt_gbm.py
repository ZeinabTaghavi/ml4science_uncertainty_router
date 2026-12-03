"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py; superseded for new work by the round-2 modules (see README).

Direct-target baseline (Step 6): shallow gradient boosting on Delta (or on 1[Delta > 0]), no-market features."""
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from methods._p1_direct import DirectDesign
from router_harness import SEED, RouterMethod, target_delta, target_help


class DirectGBM(RouterMethod):
    """Shallow gradient boosting on Delta or on 1[Delta > 0], using the no-market design.

    Args:
        target: "delta" fits a regressor of Delta; anything else fits a classifier of 1[Delta > 0].
        max_depth: maximum tree depth.
        learning_rate: boosting learning rate.
        max_iter: number of boosting iterations.
        l2: L2 regularisation strength.
        min_leaf: minimum samples per leaf.
        extra: add the extra no-market row features to the design.
    """

    name = "p1_dt_gbm"

    def __init__(self, target="delta", max_depth=2, learning_rate=0.05, max_iter=150, l2=1.0, min_leaf=20, extra=True):
        self.target, self.max_depth, self.learning_rate, self.max_iter = target, max_depth, learning_rate, max_iter
        self.l2, self.min_leaf, self.extra = l2, min_leaf, extra

    def fit(self, frame):
        """Fit the design and the boosting model on the training frame.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes d_, m_).
        """
        self.d_ = DirectDesign(extra=self.extra).fit(frame)
        kw = dict(max_depth=self.max_depth, learning_rate=self.learning_rate, max_iter=self.max_iter,
                  l2_regularization=self.l2, min_samples_leaf=self.min_leaf, random_state=SEED)
        X = self.d_.raw(frame)
        if self.target == "delta":
            self.m_ = HistGradientBoostingRegressor(**kw).fit(X, target_delta(frame))
        else:
            self.m_ = HistGradientBoostingClassifier(**kw).fit(X, target_help(frame))
        return self

    def score(self, frame):
        """Routing score: predicted Delta, or predicted P(Delta > 0) for the classifier (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        X = self.d_.raw(frame)
        return self.m_.predict(X) if self.target == "delta" else self.m_.predict_proba(X)[:, 1]
