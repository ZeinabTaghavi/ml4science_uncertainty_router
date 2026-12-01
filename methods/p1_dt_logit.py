"""Direct-target baseline (Step 6): L2 logistic regression of 1[Delta > 0] on the no-market design."""
from sklearn.linear_model import LogisticRegression

from methods._p1_direct import DirectDesign
from router_harness import RouterMethod, target_help


class DirectLogitHelp(RouterMethod):
    name = "p1_dt_logit"

    def __init__(self, C=0.1, extra=True):
        self.C, self.extra = C, extra

    def fit(self, frame):
        self.d_ = DirectDesign(extra=self.extra).fit(frame)
        self.m_ = LogisticRegression(C=self.C, max_iter=5000).fit(self.d_.transform(frame), target_help(frame))
        return self

    def score(self, frame):
        return self.m_.predict_proba(self.d_.transform(frame))[:, 1]
