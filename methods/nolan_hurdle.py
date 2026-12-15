"""Nolan's hurdle expected-Delta router (P2a, extended).

Idea (from methods/hurdle_delta.py): split the prediction of Delta into three small models and combine them:

    score = expected Delta = P(help) * typical gain  +  (1 - P(help)) * typical loss

* P(help)      : classifier on all rows, target 1 if routing helped (Delta > 0)     -> make_classifier(clf, C)
* typical gain : regressor fitted only on rows where routing helped (Delta > 0)    -> make_model(model, alpha)
* typical loss : regressor fitted only on rows where it did not (Delta <= 0)       -> make_model(model, alpha)

All three use the same feature table (_X, built by engineered(); no baseline line here).
use_market=False (main analysis, per supervisor 2026-11-30): no market features. use_market=True: secondary only,
run with H.cross_validate(..., use_market=True). Defaults (clf="logistic", C=0.3, model="ridge", alpha=10) reproduce
methods/hurdle_delta.py, apart from the random seeds.
Same code as methods/Nolan_hurdle.ipynb (keep the two identical).
"""
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet, HuberRegressor, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier)
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from methods._common import engineered          # builds the hand-made feature table
from router_harness import RouterMethod, target_delta, SEED


def make_model(name, alpha, epsilon=1.35):
    """Regressor for the gain and loss models. Library defaults; only the seed (SEED = 433, every model that
    accepts one), alpha (linear models) and epsilon (huber) are set.

    alpha is used by ridge, lasso, elasticnet and huber only, and its scale differs per model: ridge ~1-1000;
    lasso / elasticnet ~1e-3 to 1e-2; huber's alpha is a small L2 penalty (default 1e-4; try 0.1-100 to shrink).
    """
    if name == "ridge":
        return Ridge(alpha=alpha, random_state=SEED)              # seed only used by the sag/saga solvers
    if name == "lasso":
        return Lasso(alpha=alpha, random_state=SEED)              # seed only used if selection="random"
    if name == "elasticnet":
        return ElasticNet(alpha=alpha, l1_ratio=0.5, random_state=SEED)   # same as lasso
    if name == "huber":
        return HuberRegressor(alpha=alpha, epsilon=epsilon)   # deterministic, no seed; epsilon only used here
    if name == "svr":
        return SVR()                              # deterministic, no seed; RBF kernel
    if name == "knn":
        return KNeighborsRegressor()              # deterministic, no seed
    if name == "rf":
        return RandomForestRegressor(random_state=SEED)
    if name == "extratrees":
        return ExtraTreesRegressor(random_state=SEED)
    if name == "gbr":
        return HistGradientBoostingRegressor(random_state=SEED)
    if name == "xgboost":
        from xgboost import XGBRegressor        # needs: pip install xgboost
        return XGBRegressor(random_state=SEED)
    if name == "mlp":
        return MLPRegressor(early_stopping=True, random_state=SEED)
    raise ValueError(f"unknown model: {name}")


def make_classifier(name, C):
    """Classifier for P(help). Must provide predict_proba. Library defaults; only the seed and C (logistic) are set.

    C is used by logistic only: smaller C = stronger regularisation (hurdle_delta.py uses 0.3).
    """
    if name == "logistic":
        return LogisticRegression(C=C, max_iter=2000, random_state=SEED)   # seed only used by some solvers
    if name == "svc":
        return SVC(probability=True, random_state=SEED)   # RBF kernel; probabilities via internal CV (slower)
    if name == "knn":
        return KNeighborsClassifier()             # deterministic, no seed
    if name == "rf":
        return RandomForestClassifier(random_state=SEED)
    if name == "extratrees":
        return ExtraTreesClassifier(random_state=SEED)
    if name == "gbr":
        return HistGradientBoostingClassifier(random_state=SEED)
    if name == "xgboost":
        from xgboost import XGBClassifier       # needs: pip install xgboost
        return XGBClassifier(random_state=SEED)
    if name == "mlp":
        return MLPClassifier(early_stopping=True, random_state=SEED)
    raise ValueError(f"unknown classifier: {name}")


class NolanHurdle(RouterMethod):
    name = "nolan_hurdle"

    def __init__(self, clf="logistic", C=0.3, model="ridge", alpha=10.0, epsilon=1.35,
                 use_market=False, with_model=True, with_cost=False):
        self.clf = clf                  # P(help) classifier: "logistic", "svc", "knn", "rf", "extratrees", "gbr", "xgboost", "mlp"
        self.C = C                      # logistic only: smaller = more regularised
        self.model = model              # gain / loss regressor: "ridge", "lasso", "elasticnet", "huber", "svr", "knn", "rf", "extratrees", "gbr", "xgboost", "mlp"
        self.alpha = alpha              # penalty for ridge/lasso/elasticnet/huber (ignored by the others)
        self.epsilon = epsilon          # huber only (sklearn default 1.35, must be > 1)
        self.use_market = use_market    # False = no-market version (main analysis), True = market version (secondary)
        self.with_model = with_model    # add one 0/1 column per LLM (deepseek, gemini, ...)
        self.with_cost = with_cost      # add cost / token / tool-call features

    def _X(self, frame):
        """Feature table for these rows (market features only if use_market is True)."""
        # The harness already hides the raw market columns unless use_market=True;
        # use_market tells engineered() whether to build the market features.
        return engineered(frame, self.with_model, self.with_cost, with_market=self.use_market)

    def _Z(self, X):
        """Standardise with the TRAINING mean/sd, clip extremes to +-5."""
        return ((X[self.cols_] - self.mu_) / self.sd_).clip(-5, 5).to_numpy()

    def fit(self, frame):
        X = self._X(frame)
        delta = target_delta(frame)                       # what routing gained on each row
        helped = delta > 0                                # Delta == 0 counts as "did not help" (as in hurdle_delta.py)

        self.cols_ = list(X.columns)                      # all features (no baseline is split off in the hurdle)
        self.mu_ = X[self.cols_].mean()                   # learned on training rows only
        self.sd_ = X[self.cols_].std(ddof=0).replace(0, 1)
        Z = self._Z(X)

        self.clf_ = make_classifier(self.clf, self.C).fit(Z, helped.astype(int))                       # P(help)
        self.gain_ = make_model(self.model, self.alpha, self.epsilon).fit(Z[helped], delta[helped])    # gain (> 0)
        self.loss_ = make_model(self.model, self.alpha, self.epsilon).fit(Z[~helped], delta[~helped])  # loss (<= 0)

        self.n_features_ = len(self.cols_)
        return self

    def score(self, frame):
        Z = self._Z(self._X(frame))
        p_help = self.clf_.predict_proba(Z)[:, 1]
        return p_help * self.gain_.predict(Z) + (1 - p_help) * self.loss_.predict(Z)   # expected Delta; higher = route first
