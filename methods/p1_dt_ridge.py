"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py; superseded for new work by the round-2 modules (see README).

Direct-target baseline (Step 6): ridge regression of Delta on the no-market design of methods._p1_direct."""
from sklearn.linear_model import Ridge

from methods._p1_direct import DirectDesign
from router_harness import RouterMethod, target_delta


class DirectRidgeDelta(RouterMethod):
    """Ridge regression of Delta on the no-market design.

    Args:
        alpha: ridge penalty.
        extra: add the extra no-market row features to the design.
    """

    name = "p1_dt_ridge"

    def __init__(self, alpha=30.0, extra=True):
        self.alpha, self.extra = alpha, extra

    def fit(self, frame):
        """Fit the design and the ridge regression on the training frame.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes d_, m_).
        """
        self.d_ = DirectDesign(extra=self.extra).fit(frame)
        self.m_ = Ridge(alpha=self.alpha).fit(self.d_.transform(frame), target_delta(frame))
        return self

    def score(self, frame):
        """Routing score: predicted Delta (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        return self.m_.predict(self.d_.transform(frame))
