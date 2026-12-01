"""Direct-target baseline (Step 6): ridge regression of Delta on the no-market design of methods._p1_direct."""
from sklearn.linear_model import Ridge

from methods._p1_direct import DirectDesign
from router_harness import RouterMethod, target_delta


class DirectRidgeDelta(RouterMethod):
    name = "p1_dt_ridge"

    def __init__(self, alpha=30.0, extra=True):
        self.alpha, self.extra = alpha, extra

    def fit(self, frame):
        self.d_ = DirectDesign(extra=self.extra).fit(frame)
        self.m_ = Ridge(alpha=self.alpha).fit(self.d_.transform(frame), target_delta(frame))
        return self

    def score(self, frame):
        return self.m_.predict(self.d_.transform(frame))
