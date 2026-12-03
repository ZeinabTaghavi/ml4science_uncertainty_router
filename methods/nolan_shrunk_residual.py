"""Nolan's shrunk-residual router (P2b, extended).

use_market=False (main analysis, per supervisor 2026-11-30): no market columns; the line uses u (agent uncertainty),
  the correction uses p, u_sq, enc_dis (+ model dummies / cost if switched on).
use_market=True  (secondary): the line uses absd = |p_direct - market|.
The baseline feature is left out of the residual correction.
Step-2 algorithm is selectable with `model` (ridge, lasso, elasticnet, huber, svr, knn, rf, extratrees, gbr, xgboost, mlp).
Same code as methods/Nolan_shrunkresidual.ipynb (keep the two identical).
"""
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from methods._common import engineered          # builds the hand-made feature table
from router_harness import RouterMethod, target_delta, SEED


def make_model(name, alpha, epsilon=1.35):
    """Step-2 model for the residual. Library defaults; only the seed (SEED = 433, every model that accepts one)
    and alpha (linear models) are set.

    alpha is used by ridge, lasso, elasticnet and huber only, and its scale differs per model: ridge ~10-1000;
    lasso / elasticnet ~1e-3 to 1e-2 and huber ~1e-4 to 1e-2 (a ridge-sized alpha makes their correction ~0,
    so the score is just the line).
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
        return SVR()                              # deterministic, no seed; RBF kernel, slow on very large training sets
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


class NolanShrunkResidual(RouterMethod):
    name = "nolan_shrunk_residual"

    def __init__(self, lam=1.0, alpha=100.0, base= "direct_uncertainty", model="ridge", epsilon=1.35, use_market=False, with_model=True, with_cost=False):
        self.lam = lam                  # weight of the correction (0 = use the line only)
        self.alpha = alpha              # penalty for ridge/lasso/elasticnet/huber: bigger = smaller correction (ignored by the others)
        self.epsilon = epsilon          # huber only: residuals beyond epsilon (in robust-scale units) count linearly, not squared (sklearn default 1.35, must be > 1)
        self.model = model              # step-2 algorithm: "ridge", "lasso", "elasticnet", "huber", "svr", "knn", "rf", "extratrees", "gbr", "xgboost", "mlp"
        self.use_market = use_market  # False = no-market version (main analysis), True = market version (secondary)
        if not self.use_market:
            self.base = base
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

        # Step 1: a straight line on the baseline feature.
        #   no-market: u = agent uncertainty (the uncertainty gate's feature)
        #   market:    absd = |p_direct - market| (the market gate's feature)
        if self.use_market:
            self.base_ = "absd"
        elif self.base== "direct_uncertainty":
            self.base_ = "u"
        elif self.base== "p_direct":
            self.base_ = "p"
        else:
            raise ValueError(f"unknown base: {self.base}")
        x0 = X[self.base_].to_numpy()
        self.b_, self.a_ = np.polyfit(x0, delta, 1)      # delta ~ a_ + b_ * x0 (a_ = intercept, b_ = slope)

        # Step 2: predict what the line missed from all OTHER features (baseline column excluded), shrunk.
        #   market version: absd_sq, absd_x_u, absd_x_mu and signed are still built from absd.
        residual = delta - (self.a_ + self.b_ * x0)
        self.cols_ = [c for c in X.columns if c != self.base_]
        self.mu_ = X[self.cols_].mean()                   # learned on training rows only
        self.sd_ = X[self.cols_].std(ddof=0).replace(0, 1)
        self.r_ = make_model(self.model, self.alpha, self.epsilon).fit(self._Z(X), residual)

        self.n_features_ = len(self.cols_) + 1            # correction features + the baseline
        return self

    def score(self, frame):
        X = self._X(frame)
        line = self.a_ + self.b_ * X[self.base_].to_numpy()
        correction = self.r_.predict(self._Z(X))
        return line + self.lam * correction               # higher = route first
