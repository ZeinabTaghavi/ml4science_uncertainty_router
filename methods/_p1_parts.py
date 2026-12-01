"""Building blocks for the P1 (plug-in expected gain) variants. Not a method itself (underscore file).

Every component has ``fit(frame)`` (training frame, may use outcomes) and ``predict(frame)`` (outcome-free
frame, row-wise, no statistics from the scored rows). The components only read no-market pre-routing columns
unless they are built with ``use_market=True``.

score = (p_direct - y*)^2 - (p_routed_hat - y*)^2 - sigma2(x)            (plug-in, ``P1Modular``)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import SplineTransformer

from router_harness import RouterMethod

EPS = 1e-3
MODELS = ["deepseek", "gemini", "mini", "nano", "sonnet"]
SOURCES = ["infer", "manifold", "metaculus", "polymarket"]


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def model_dummies(f):
    return np.stack([(f["model"].astype(str) == m).to_numpy(float) for m in MODELS], 1)


def extra_raw(f):
    """No-market pre-routing row features beyond p_direct and model (log-transformed counts)."""
    cols = {
        "parsable": f["parsable_direct"].astype(float),
        "override": f["direct_probability_semantics_override"].astype(float),
        "enc_dis": f["direct_encoding_disagreement"].astype(float),
        "log_tools": np.log1p(f["direct_tool_calls"].astype(float)),
        "log_urls": np.log1p(f["direct_response_url_count"].astype(float)),
        "log_reason": np.log1p(f["direct_reasoning_tokens"].astype(float)),
        "log_words": np.log1p(f["direct_response_word_count"].astype(float)),
        "log_qwords": np.log1p(f["question_word_count"].astype(float)),
    }
    d = pd.DataFrame(cols, index=f.index).fillna(0.0)
    for s in SOURCES:
        d[f"src={s}"] = (f["source"].astype(str) == s).astype(float)
    return d


class Standardizer:
    """z-scoring with training statistics (clipped to +-5)."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        return np.clip((np.asarray(X, float) - self.mu_) / self.sd_, -5, 5)


# ------------------------------------------------------------------------------------------------ y*
class YStar:
    """Estimated P(Y=1 | pre-routing info): a re-calibration of p_direct.

    kind:
      * ``platt``      logistic on logit(p_direct) + model dummies (Step 0 default);
      * ``platt_pm``   + model x logit(p_direct) interactions (per-model slope, L2-shrunk toward pooled);
      * ``spline``     logistic on a cubic spline of logit(p_direct) + model dummies;
      * ``spline_pm``  spline + model dummies + model x logit(p_direct);
      * ``isotonic``   pooled isotonic regression of y on p_direct, per-model isotonic shrunk toward it
                       with weight n_m / (n_m + k);
    ``extra=True`` adds the no-market row features of :func:`extra_raw` (linear, standardised).
    ``use_market=True`` adds logit(market probability) (secondary analysis only).
    """

    def __init__(self, kind="platt", C=1.0, n_knots=5, extra=False, k_shrink=100.0, use_market=False):
        self.kind, self.C, self.n_knots, self.extra, self.k_shrink = kind, C, n_knots, extra, k_shrink
        self.use_market = use_market

    def _X(self, f, fit=False):
        z = logit(f["p_direct"])[:, None]
        parts = []
        if self.kind.startswith("spline"):
            if fit:
                self.spl_ = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                              extrapolation="linear").fit(z)
            parts.append(self.spl_.transform(z))
        else:
            parts.append(z)
        D = model_dummies(f)
        parts.append(D)
        if self.kind.endswith("_pm"):
            parts.append(D * z)
        if self.use_market:
            parts.append(logit(f["external_market_probability"])[:, None])
        if self.extra:
            E = extra_raw(f).to_numpy()
            if fit:
                self.ex_std_ = Standardizer().fit(E)
            parts.append(self.ex_std_.transform(E))
        X = np.hstack(parts)
        if fit:
            self.std_ = Standardizer().fit(X)
        return self.std_.transform(X)

    def fit(self, frame):
        y = frame["y"].astype(int).to_numpy()
        if self.kind == "isotonic":
            p = frame["p_direct"].to_numpy(float)
            kw = dict(out_of_bounds="clip", y_min=0.01, y_max=0.99)
            self.pool_ = IsotonicRegression(**kw).fit(p, y)
            self.per_ = {}
            for m in MODELS:
                mask = (frame["model"] == m).to_numpy()
                if mask.sum() >= 10:
                    self.per_[m] = (IsotonicRegression(**kw).fit(p[mask], y[mask]), mask.sum() / (mask.sum() + self.k_shrink))
            return self
        self.clf_ = LogisticRegression(C=self.C, max_iter=5000).fit(self._X(frame, fit=True), y)
        return self

    def predict(self, frame):
        if self.kind == "isotonic":
            p = frame["p_direct"].to_numpy(float)
            out = self.pool_.predict(p)
            for m, (iso, w) in self.per_.items():
                mask = (frame["model"] == m).to_numpy()
                if mask.any():
                    out[mask] = w * iso.predict(p[mask]) + (1 - w) * out[mask]
            return out
        return self.clf_.predict_proba(self._X(frame))[:, 1]


# ------------------------------------------------------------------------------------------- p_routed
class RoutedMean:
    """Predicted routed forecast E[p_routed | x].

    kind: ``linear`` (ridge on p_direct + model dummies; Step 0 default), ``linear_pm`` (+ model x p_direct),
    ``spline`` (spline of p_direct + model dummies + model x p_direct), ``logit`` (spline/pm model on
    logit(p_routed), mapped back with the sigmoid). ``extra=True`` adds :func:`extra_raw`.
    """

    def __init__(self, kind="linear", alpha=1.0, n_knots=5, extra=False, use_market=False):
        self.kind, self.alpha, self.n_knots, self.extra, self.use_market = kind, alpha, n_knots, extra, use_market

    def _X(self, f, fit=False):
        p = f["p_direct"].to_numpy(float)[:, None]
        D = model_dummies(f)
        parts = [p, D]
        if self.kind in ("linear_pm", "spline", "logit"):
            parts.append(D * p)
        if self.kind in ("spline", "logit"):
            if fit:
                self.spl_ = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                              extrapolation="linear").fit(p)
            parts.append(self.spl_.transform(p))
        if self.use_market:
            parts.append(f["external_market_probability"].to_numpy(float)[:, None])
        if self.extra:
            E = extra_raw(f).to_numpy()
            if fit:
                self.ex_std_ = Standardizer().fit(E)
            parts.append(self.ex_std_.transform(E))
        return np.hstack(parts)

    def fit(self, frame):
        X = self._X(frame, fit=True)
        t = frame["p_routed"].to_numpy(float)
        if self.kind == "logit":
            t = logit(t)
        self.reg_ = Ridge(alpha=self.alpha).fit(X, t)
        return self

    def predict(self, frame):
        out = self.reg_.predict(self._X(frame))
        if self.kind == "logit":
            out = 1 / (1 + np.exp(-out))
        return np.clip(out, 0, 1)


# --------------------------------------------------------------------------------------------- sigma2
class RoutedVar:
    """Variance of p_routed around RoutedMean.

    kind: ``per_model`` (mean squared residual per model; a per-model constant, so it never changes the
    ranking inside a model x date block), ``none`` (0), ``hetero`` (ridge on squared residuals with the
    same design as the mean model plus a spline of p_direct; floored at 0).
    """

    def __init__(self, kind="per_model", alpha=10.0, n_knots=5):
        self.kind, self.alpha, self.n_knots = kind, alpha, n_knots

    def _X(self, f, fit=False):
        p = f["p_direct"].to_numpy(float)[:, None]
        if fit:
            self.spl_ = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                                          extrapolation="linear").fit(p)
        D = model_dummies(f)
        return np.hstack([self.spl_.transform(p), D, D * p])

    def fit(self, frame, resid):
        r2 = np.asarray(resid, float) ** 2
        if self.kind == "per_model":
            self.s2_ = {m: float(r2[(frame["model"] == m).to_numpy()].mean()) if (frame["model"] == m).any()
                        else float(r2.mean()) for m in MODELS}
        elif self.kind == "hetero":
            self.reg_ = Ridge(alpha=self.alpha).fit(self._X(frame, fit=True), r2)
        return self

    def predict(self, frame):
        if self.kind == "none":
            return np.zeros(len(frame))
        if self.kind == "per_model":
            return frame["model"].astype(str).map(self.s2_).fillna(np.mean(list(self.s2_.values()))).to_numpy(float)
        return np.maximum(self.reg_.predict(self._X(frame)), 0.0)


# --------------------------------------------------------------------------------------------- method
class P1Modular(RouterMethod):
    """Plug-in expected gain with exchangeable components, plus an optional gate blend.

    score = (p_direct - y*)^2 - (p_routed_hat - y*)^2 - sigma2 + beta * (direct_uncertainty - train mean)
    """

    name = "p1_modular"

    def __init__(self, ystar=None, routed=None, var=None, beta=0.0):
        self.ystar = ystar if ystar is not None else dict(kind="platt")
        self.routed = routed if routed is not None else dict(kind="linear")
        self.var = var if var is not None else dict(kind="per_model")
        self.beta = beta

    def fit(self, frame):
        self.ys_ = YStar(**self.ystar).fit(frame)
        self.rm_ = RoutedMean(**self.routed).fit(frame)
        resid = frame["p_routed"].to_numpy(float) - self.rm_.predict(frame)
        self.rv_ = RoutedVar(**self.var).fit(frame, resid)
        self.u_mean_ = float(frame["direct_uncertainty"].mean())
        return self

    def components(self, frame):
        ys = self.ys_.predict(frame)
        pr = self.rm_.predict(frame)
        s2 = self.rv_.predict(frame)
        pd_ = frame["p_direct"].to_numpy(float)
        return {"ystar": ys, "p_routed_hat": pr, "sigma2": s2, "gain": (pd_ - ys) ** 2 - (pr - ys) ** 2 - s2}

    def expected_gain(self, frame):
        return self.components(frame)["gain"]

    def score(self, frame):
        g = self.expected_gain(frame)
        if self.beta:
            g = g + self.beta * (frame["direct_uncertainty"].to_numpy(float) - self.u_mean_)
        return g
