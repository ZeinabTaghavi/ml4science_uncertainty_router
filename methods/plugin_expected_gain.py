"""Plug-in expected-gain router (tutorial method P1), with an optional blend with the uncertainty gate.

Plain-language idea
-------------------
Brier score is a squared distance to the true outcome y (0 or 1). If we knew the *true chance* y* that the event
happens, the expected Brier gain of routing would be exactly

    (p_direct - y*)^2   -   E[(p_routed - y*)^2]

i.e. "how far the cheap forecast is from the truth" minus "how far the expensive forecast is expected to be".
We never know y*, so we plug in estimates (hence "plug-in"):

* y*      : a logistic regression on logit(p_direct) and model dummies (a re-calibration of the agent);
            with ``use_market=True`` also logit(market probability) (secondary ablation only).
* p_routed: predicted from p_direct and the model name (ridge); with ``use_market=True`` also the market
            probability. The *true* routed forecast is only an auxiliary training target.
* sigma2  : per-model leftover variance of p_routed, so noisy routed forecasts are valued less.

score = (p_direct - y*)^2 - (p_routed_hat - y*)^2 - sigma2_model
``PluginGateBlend`` adds ``beta`` times the agent's centred uncertainty. (beta was looked at on train CV only.)
Outcomes (y, p_routed) are used inside ``fit()`` only. The primary analysis is ``use_market=False``; run the
market variant through the harness with ``use_market=True`` (otherwise the market columns are hidden).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from router_harness import RouterMethod

EPS = 1e-3
MODELS = ["deepseek", "gemini", "mini", "nano", "sonnet"]


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _dummies(f):
    return np.stack([(f["model"] == m).to_numpy(float) for m in MODELS], 1)


class PluginExpectedGain(RouterMethod):
    name = "plugin_expected_gain"

    def __init__(self, C=1.0, alpha=1.0, use_market=False):
        self.C, self.alpha, self.use_market = C, alpha, use_market
        self.n_features_ = 1 + int(use_market) + len(MODELS)

    def _z(self, f):
        cols = [_logit(f["p_direct"])]
        if self.use_market:
            cols.append(_logit(f["external_market_probability"]))
        return np.c_[tuple(cols) + (_dummies(f),)]

    def _design(self, f):
        cols = [f["p_direct"].to_numpy(float)]
        if self.use_market:
            cols.append(f["external_market_probability"].to_numpy(float))
        return np.c_[tuple(cols) + (_dummies(f),)]

    def fit(self, frame):
        self.ystar_ = LogisticRegression(C=self.C, max_iter=1000).fit(self._z(frame), frame["y"].astype(int).to_numpy())
        X = self._design(frame)
        self.reg_ = Ridge(alpha=self.alpha).fit(X, frame["p_routed"].to_numpy(float))
        res = frame["p_routed"].to_numpy(float) - self.reg_.predict(X)
        self.s2_ = {m: float(np.mean(res[(frame["model"] == m).to_numpy()] ** 2))
                    if (frame["model"] == m).any() else float(np.mean(res ** 2)) for m in MODELS}
        self.u_mean_ = float(frame["direct_uncertainty"].mean())
        return self

    def expected_gain(self, frame):
        ys = self.ystar_.predict_proba(self._z(frame))[:, 1]
        pd_ = frame["p_direct"].to_numpy(float)
        pr = np.clip(self.reg_.predict(self._design(frame)), 0, 1)
        s2 = frame["model"].map(self.s2_).to_numpy(float)
        return (pd_ - ys) ** 2 - (pr - ys) ** 2 - s2

    def score(self, frame):
        return self.expected_gain(frame)


class PluginGateBlend(PluginExpectedGain):
    """Plug-in expected gain + beta * (direct_uncertainty - its training mean)."""
    name = "plugin_gate_blend"

    def __init__(self, beta=0.15, **kw):
        super().__init__(**kw)
        self.beta = beta

    def score(self, frame):
        return self.expected_gain(frame) + self.beta * (frame["direct_uncertainty"].to_numpy(float) - self.u_mean_)
