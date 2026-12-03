"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py; superseded for new work by the round-2 modules (see README).

Direct-target baseline (Step 6): L2 logistic regression of 1[Delta > 0] on the no-market design."""
from sklearn.linear_model import LogisticRegression

from methods._p1_direct import DirectDesign
from router_harness import RouterMethod, target_help


class DirectLogitHelp(RouterMethod):
    """L2 logistic regression of 1[Delta > 0] on the no-market design.

    Args:
        C: inverse regularisation strength.
        extra: add the extra no-market row features to the design.
    """

    name = "p1_dt_logit"

    def __init__(self, C=0.1, extra=True):
        self.C, self.extra = C, extra

    def fit(self, frame):
        """Fit the design and the logistic regression on the training frame.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes d_, m_).
        """
        self.d_ = DirectDesign(extra=self.extra).fit(frame)
        self.m_ = LogisticRegression(C=self.C, max_iter=5000).fit(self.d_.transform(frame), target_help(frame))
        return self

    def score(self, frame):
        """Routing score: predicted P(Delta > 0) (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        return self.m_.predict_proba(self.d_.transform(frame))[:, 1]
