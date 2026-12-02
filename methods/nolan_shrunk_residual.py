"""Nolan's shrunk-residual router (P2b, extended).

with_market=False (main analysis, per supervisor 2026-11-30): no market columns; the line uses u (agent uncertainty).
with_market=True  (secondary): the line uses absd = |p_direct - market|.
The baseline feature is left out of the residual correction.
Step-2 algorithm is selectable with `model` (ridge, lasso, rf, gbr, xgboost).
Generated from methods/Nolan_shrunkresidual.ipynb.
"""
import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from methods._common import engineered          # builds the hand-made feature table
from router_harness import RouterMethod, target_delta, SEED

# Features from engineered() that use the market price; dropped in the no-market version.
#   absd      = |p_direct - m|            (market gate's feature)
#   signed    = p_direct - m              (same, sign kept)
#   mu        = 1 - |2m - 1|              (market uncertainty)
#   m         = market probability
#   absd_x_u  = absd * u                  (u = agent uncertainty)
#   absd_x_mu = absd * mu
#   absd_sq   = absd ** 2
MARKET_COLS = ["absd", "signed", "mu", "m", "absd_x_u", "absd_x_mu", "absd_sq"]


def make_model(name, alpha):
    """Step-2 model for the residual. Library defaults; only the seed (and alpha for ridge/lasso) is set."""
    if name == "ridge":
        return Ridge(alpha=alpha)
    if name == "lasso":
        return Lasso(alpha=alpha)
    if name == "rf":
        return RandomForestRegressor(random_state=SEED)
    if name == "gbr":
        return HistGradientBoostingRegressor(random_state=SEED)
    if name == "xgboost":
        from xgboost import XGBRegressor        # needs: pip install xgboost
        return XGBRegressor(random_state=SEED)
    raise ValueError(f"unknown model: {name}")


class NolanShrunkResidual(RouterMethod):
    name = "nolan_shrunk_residual"

    def __init__(self, lam=1.0, alpha=100.0, model="ridge", with_market=False, with_model=True, with_cost=False):
        self.lam = lam                  # weight of the correction (0 = use the line only)
        self.alpha = alpha              # ridge/lasso penalty: bigger = smaller correction (ignored by rf/gbr/xgboost)
        self.model = model              # step-2 algorithm: "ridge", "lasso", "rf", "gbr", "xgboost"
        self.with_market = with_market  # False = no-market version (main analysis), True = market version (secondary)
        self.with_model = with_model    # add one 0/1 column per LLM (deepseek, gemini, ...)
        self.with_cost = with_cost      # add cost / token / tool-call features

    def _X(self, frame):
        """Feature table for these rows; market columns removed if with_market is False."""
        X = engineered(frame, self.with_model, self.with_cost)
        if not self.with_market:
            X = X.drop(columns=MARKET_COLS)
        return X

    def _Z(self, X):
        """Standardise with the TRAINING mean/sd, clip extremes to +-5."""
        return ((X[self.cols_] - self.mu_) / self.sd_).clip(-5, 5).to_numpy()

    def fit(self, frame):
        X = self._X(frame)
        delta = target_delta(frame)                       # what routing gained on each row

        # Step 1: a straight line on the baseline feature.
        #   no-market: u = agent uncertainty (the uncertainty gate's feature)
        #   market:    absd = |p_direct - market| (the market gate's feature)
        self.base_ = "absd" if self.with_market else "u"
        x0 = X[self.base_].to_numpy()
        self.b_, self.a_ = np.polyfit(x0, delta, 1)      # delta ~ a_ + b_ * x0 (a_ = intercept, b_ = slope)

        # Step 2: predict what the line missed from all OTHER features (baseline excluded), heavily shrunk.
        residual = delta - (self.a_ + self.b_ * x0)
        self.cols_ = [c for c in X.columns if c != self.base_]
        self.mu_ = X[self.cols_].mean()                   # learned on training rows only
        self.sd_ = X[self.cols_].std(ddof=0).replace(0, 1)
        self.r_ = make_model(self.model, self.alpha).fit(self._Z(X), residual)

        self.n_features_ = len(self.cols_) + 1            # correction features + the baseline
        return self

    def score(self, frame):
        X = self._X(frame)
        line = self.a_ + self.b_ * X[self.base_].to_numpy()
        correction = self.r_.predict(self._Z(X))
        return line + self.lam * correction               # higher = route first
