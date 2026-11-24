"""Reference learned method: ridge regression on the Brier improvement Delta."""
from sklearn.linear_model import Ridge

from router_harness import FeatureBuilder, RouterMethod, target_delta


class RidgeDelta(RouterMethod):
    """Standardised ridge regression; score = predicted Delta (route the rows with the highest
    predicted improvement).

    Features are built by :class:`router_harness.FeatureBuilder`, fitted on the training rows only.
    ``feature_cols=None`` uses every pre-routing feature (``FEATURE_COLUMNS``).
    """

    name = "ridge_delta"

    def __init__(self, alpha: float = 10.0, feature_cols=None):
        self.alpha = alpha
        self.feature_cols = feature_cols

    def fit(self, frame):
        self.builder_ = FeatureBuilder(self.feature_cols).fit(frame)
        self.model_ = Ridge(alpha=self.alpha).fit(self.builder_.transform(frame), target_delta(frame))
        self.n_features_ = self.builder_.n_features_
        return self

    def score(self, frame):
        return self.model_.predict(self.builder_.transform(frame))
