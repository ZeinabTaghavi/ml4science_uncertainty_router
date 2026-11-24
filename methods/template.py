"""TEMPLATE: copy this file to methods/<your_method>.py and fill in the TODOs.

Rules (details in router_harness.py and methods/README.md):
  * fit() receives a training frame WITH outcomes (y, p_routed, brier_improvement, ...). It must `return self`.
  * score() receives a frame WITHOUT outcomes and returns one float per row; higher = route first.
    score() must be stateless with respect to the frame: the score of a row must not depend on the other
    rows being scored (no re-standardising, ranking or imputing on the scoring frame).
  * Use only pre-routing features (router_harness.FEATURE_COLUMNS). FeatureBuilder enforces this; if you
    read raw columns yourself, that is on you.
  * Fit every statistic (means, scalers, thresholds) in fit(), never in score().
  * Seeding: the project seed is 433 (router_harness.SEED). If your model is random (e.g. a forest), give it
    its own `random_state=SEED` / `np.random.default_rng(SEED)` so results are reproducible.
  * Do not tune anything on the validation set.
"""
from router_harness import SEED, FeatureBuilder, RouterMethod, target_delta, target_help  # noqa: F401  (use what you need)


class MyMethod(RouterMethod):
    name = "my_method"                       # TODO: a short UNIQUE class name for the METHODS registry (the notebook's
                                             # METHOD_NAME / OWNER, not this, name the row in the results log)

    def __init__(self, feature_cols=None):   # TODO: add your hyper-parameters here (they are hashed into the log)
        self.feature_cols = feature_cols

    def fit(self, frame):
        self.builder_ = FeatureBuilder(self.feature_cols).fit(frame)
        X = self.builder_.transform(frame)
        y = target_delta(frame)              # TODO: or target_help(frame) for classification
        # TODO: self.model_ = <your model>.fit(X, y)
        self.n_features_ = self.builder_.n_features_
        return self                          # required

    def score(self, frame):
        X = self.builder_.transform(frame)
        # TODO: return self.model_.predict(X)  (or predict_proba(X)[:, 1] for classification)
        raise NotImplementedError("implement score()")
