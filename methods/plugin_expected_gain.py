"""Plug-in expected-gain router (tutorial method P1), with an optional blend with the uncertainty gate.

Plain-language idea
-------------------
Brier score is a squared distance to the true outcome y (0 or 1). If we knew the *true chance* y* that the event
happens, the expected Brier gain of routing would be exactly

    (p_direct - y*)^2   -   E[(p_routed - y*)^2]
  = (p_direct - y*)^2   -   (E[p_routed] - y*)^2   -   Var(p_routed)

i.e. "how far the cheap forecast is from the truth" minus "how far the expensive forecast is expected to be".
We never know y*, E[p_routed] or Var(p_routed), so we plug in estimates (hence "plug-in"):

* y*          : a logistic regression ("re-calibration") of the outcome on logit(p_direct) and the model name.
* p_routed_hat: a ridge regression of p_routed on p_direct and the model name. The *true* routed forecast is only
                an auxiliary training target; it is never needed when scoring.
* sigma2      : per-model leftover variance of p_routed around p_routed_hat, so noisy routed forecasts are
                valued less.

    score = (p_direct - y*)^2 - (p_routed_hat - y*)^2 - sigma2_model

PRIMARY analysis (project decision 2026-11-28): no market columns. ``use_market=True`` adds
logit(external_market_probability) to the y* model and the market probability to the p_routed model; that is
the SECONDARY comparison and must be run with ``H.cross_validate(..., use_market=True)``.
``ystar_model=False`` drops the model dummies from the y* model (the original tutorial version used
``use_market=True, ystar_model=False``).

``PluginGateBlend`` adds ``beta`` times the agent's centred uncertainty (beta is chosen on train CV only).
Outcomes (y, p_routed) are used inside ``fit()`` only.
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

    def __init__(self, C=1.0, alpha=1.0, ystar_model=True, use_market=False):
        self.C, self.alpha, self.ystar_model, self.use_market = C, alpha, ystar_model, use_market

    def _z(self, f):
        """Inputs of the y* (true-chance) model."""
        cols = [_logit(f["p_direct"])[:, None]]
        if self.use_market:
            cols.append(_logit(f["external_market_probability"])[:, None])
        if self.ystar_model:
            cols.append(_dummies(f))
        return np.hstack(cols)

    def _x(self, f):
        """Inputs of the p_routed model."""
        cols = [f["p_direct"].to_numpy(float)[:, None]]
        if self.use_market:
            cols.append(f["external_market_probability"].to_numpy(float)[:, None])
        cols.append(_dummies(f))
        return np.hstack(cols)

    def fit(self, frame):
        # step 1: y* = P(y = 1 | direct forecast, model), a re-calibration of the agent
        self.ystar_ = LogisticRegression(C=self.C, max_iter=2000).fit(self._z(frame), frame["y"].astype(int).to_numpy())
        # step 2: p_routed_hat = what the expensive run will probably say
        X = self._x(frame)
        self.reg_ = Ridge(alpha=self.alpha).fit(X, frame["p_routed"].to_numpy(float))
        # step 3: sigma2 = how much the routed forecast scatters around that guess, per model
        res = frame["p_routed"].to_numpy(float) - self.reg_.predict(X)
        self.s2_ = {m: float(np.mean(res[(frame["model"] == m).to_numpy()] ** 2))
                    if (frame["model"] == m).any() else float(np.mean(res ** 2)) for m in MODELS}
        self.u_mean_ = float(frame["direct_uncertainty"].mean())
        self.n_features_ = self._z(frame).shape[1] + X.shape[1]
        return self

    def parts(self, frame):
        """The three plug-in quantities per row (for inspection): y*, p_routed_hat, sigma2."""
        ys = self.ystar_.predict_proba(self._z(frame))[:, 1]
        pr = np.clip(self.reg_.predict(self._x(frame)), 0, 1)
        s2 = frame["model"].map(self.s2_).to_numpy(float)
        return ys, pr, s2

    def expected_gain(self, frame):
        ys, pr, s2 = self.parts(frame)
        pd_ = frame["p_direct"].to_numpy(float)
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
