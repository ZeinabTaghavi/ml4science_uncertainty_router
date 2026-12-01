"""Regime-aware ridge router (tutorial method P3a).

Plain-language idea
-------------------
The market is a useful guide only when it is *decisive* (its probability is far from 50%). When the market
is unsure, |p_direct - market| says much less, while the agent's own uncertainty keeps its signal. In later
periods more markets are unsure, so we let the coefficients differ between the two "regimes":

    w = decisive(market uncertainty)           # about 1 when decisive, about 0 when unsure (smooth)
    features: absd*w, absd*(1-w), u*w, u*(1-w), w, model dummies
    score = ridge prediction of Delta

Knobs: ``alpha``, ``lo``/``hi`` (where the smooth switch starts and ends), ``soft`` (False = hard switch at 0.4).

SECONDARY method only (project decision 2026-11-28): the whole idea rests on the market columns, so it must be
run with ``H.cross_validate(..., use_market=True)``. It is the market ablation, not a primary-analysis method.
"""
import pandas as pd
from sklearn.linear_model import Ridge

from methods._common import decisive, engineered
from router_harness import RouterMethod, target_delta


class RegimeRidge(RouterMethod):
    name = "regime_ridge"

    def __init__(self, alpha=10.0, lo=0.15, hi=0.45, with_model=True, soft=True):
        self.alpha, self.lo, self.hi, self.with_model, self.soft = alpha, lo, hi, with_model, soft

    def _X(self, frame):
        e = engineered(frame, self.with_model, False)
        w = decisive(e["mu"], self.lo, self.hi) if self.soft else (e["mu"] < 0.4).astype(float).to_numpy()
        out = pd.DataFrame(index=frame.index)
        out["absd_dec"], out["absd_und"] = e["absd"] * w, e["absd"] * (1 - w)
        out["u_dec"], out["u_und"] = e["u"] * w, e["u"] * (1 - w)
        out["w"] = w
        if self.with_model:
            for c in e.columns:
                if c.startswith("model="):
                    out[c] = e[c]
        return out

    def fit(self, frame):
        X = self._X(frame)
        self.cols_ = list(X.columns)
        self.mu_, self.sd_ = X.mean(), X.std(ddof=0).replace(0, 1)
        Z = ((X - self.mu_) / self.sd_).clip(-5, 5).to_numpy()
        self.m_ = Ridge(alpha=self.alpha).fit(Z, target_delta(frame))
        self.n_features_ = len(self.cols_)
        return self

    def score(self, frame):
        X = self._X(frame)[self.cols_]
        return self.m_.predict(((X - self.mu_) / self.sd_).clip(-5, 5).to_numpy())
