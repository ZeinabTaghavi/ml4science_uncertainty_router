"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py and by the pre-registered method; superseded for new work by the round-2 modules (see README).

Building blocks for the P1 (plug-in expected gain) variants. Not a method itself (underscore file).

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
    """Logit of probabilities clipped to [EPS, 1 - EPS].

    Args:
        p: probabilities (array-like).

    Returns:
        ndarray of log-odds.
    """
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def model_dummies(f):
    """One-hot columns of the model name, in the order of ``MODELS``.

    Args:
        f: frame with a "model" column.

    Returns:
        ndarray of shape (n_rows, len(MODELS)).
    """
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
        """Store the column means and standard deviations (zero deviations replaced by 1).

        Args:
            X: training matrix.

        Returns:
            self, fitted (attributes mu_, sd_).
        """
        X = np.asarray(X, float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ < 1e-12] = 1.0
        return self

    def transform(self, X):
        """Standardise with the training statistics and clip to +-5.

        Args:
            X: matrix with the same columns as at fit time.

        Returns:
            ndarray of z-scores.
        """
        return np.clip((np.asarray(X, float) - self.mu_) / self.sd_, -5, 5)


# ------------------------------------------------------------------------------------------------ y*
class YStar:
    """Estimated P(Y=1 | pre-routing info): a re-calibration of p_direct.

    kind:
      * ``platt``      logistic on logit(p_direct) + model dummies (Step 0 default);
      * ``platt_pm``   + model x logit(p_direct) interactions (per-model slope, L2-shrunk toward pooled);
      * ``spline``     logistic on a cubic spline of logit(p_direct) + model dummies;
      * ``spline_pm``  spline + model dummies + model x logit(p_direct);
      * ``raw``        no re-calibration: y* = p_direct (ablation);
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
        """Fit the y* model on the training outcomes.

        Args:
            frame: training frame with "y".

        Returns:
            self, fitted (attribute clf_ for the logistic kinds; pool_ and per_ for isotonic; nothing for raw).
        """
        y = frame["y"].astype(int).to_numpy()
        if self.kind == "raw":                  # ablation: no re-calibration, y* = p_direct
            return self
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
        """Predict y* = P(Y = 1 | x) for each row.

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of probabilities.
        """
        if self.kind == "raw":
            return np.clip(frame["p_direct"].to_numpy(float), EPS, 1 - EPS)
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
        """Fit the ridge regression of p_routed (or of its logit for kind "logit").

        Args:
            frame: training frame with "p_routed".

        Returns:
            self, fitted (attribute reg_, plus spl_ and ex_std_ when the design uses them).
        """
        X = self._X(frame, fit=True)
        t = frame["p_routed"].to_numpy(float)
        if self.kind == "logit":
            t = logit(t)
        self.reg_ = Ridge(alpha=self.alpha).fit(X, t)
        return self

    def predict(self, frame):
        """Predict E[p_routed | x], clipped to [0, 1].

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of predicted routed probabilities.
        """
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
        """Fit the variance model on the residuals of the routed-mean model.

        Args:
            frame: training frame.
            resid: residuals p_routed minus the predicted mean, one per row.

        Returns:
            self, fitted (attribute s2_ for per_model; spl_ and reg_ for hetero; nothing for none).
        """
        r2 = np.asarray(resid, float) ** 2
        if self.kind == "per_model":
            self.s2_ = {m: float(r2[(frame["model"] == m).to_numpy()].mean()) if (frame["model"] == m).any()
                        else float(r2.mean()) for m in MODELS}
        elif self.kind == "hetero":
            self.reg_ = Ridge(alpha=self.alpha).fit(self._X(frame, fit=True), r2)
        return self

    def predict(self, frame):
        """Predict Var[p_routed | x] for each row.

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of variances (zeros for kind "none").
        """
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
        """Fit the y* model, the routed-mean model and the variance model.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes ys_, rm_, rv_, u_mean_).
        """
        self.ys_ = YStar(**self.ystar).fit(frame)
        self.rm_ = RoutedMean(**self.routed).fit(frame)
        resid = frame["p_routed"].to_numpy(float) - self.rm_.predict(frame)
        self.rv_ = RoutedVar(**self.var).fit(frame, resid)
        self.u_mean_ = float(frame["direct_uncertainty"].mean())
        return self

    def components(self, frame):
        """Return the pieces of the plug-in gain for each row.

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            Dict of arrays: ystar, p_routed_hat, sigma2 and
            gain = (p_direct - y*)^2 - (p_routed_hat - y*)^2 - sigma2.
        """
        ys = self.ys_.predict(frame)
        pr = self.rm_.predict(frame)
        s2 = self.rv_.predict(frame)
        pd_ = frame["p_direct"].to_numpy(float)
        return {"ystar": ys, "p_routed_hat": pr, "sigma2": s2, "gain": (pd_ - ys) ** 2 - (pr - ys) ** 2 - s2}

    def expected_gain(self, frame):
        """Plug-in expected Brier gain of routing each row (without the uncertainty blend).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of expected gains.
        """
        return self.components(frame)["gain"]

    def score(self, frame):
        """Routing score: plug-in gain plus beta times the centred direct uncertainty (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        g = self.expected_gain(frame)
        if self.beta:
            g = g + self.beta * (frame["direct_uncertainty"].to_numpy(float) - self.u_mean_)
        return g


# ------------------------------------------------------------------------- routed forecast given Y
class RoutedGivenY:
    """Model of p_routed conditional on the pre-routing row x AND the outcome Y (Y is known in training only).

    Gives m_y(x) = E[p_routed | x, Y=y] and v_y(x) = Var[p_routed | x, Y=y] for y in {0, 1}, so that at scoring
    time Y can be integrated out with y*:  E[(p_routed - Y)^2 | x] = y* [(1-m1)^2 + v1] + (1-y*) [m0^2 + v0].

    kind:
      * ``shift``     one ridge on the RoutedMean design + Y  (m1 - m0 = kappa, one number);
      * ``shift_pm``  + Y x model dummies (kappa per model, L2-shrunk);
      * ``separate``  two RoutedMean fits, on the Y=1 rows and on the Y=0 rows.
    var: ``per_y`` (residual variance per outcome), ``per_y_model`` (per outcome and model, shrunk to per_y with
    weight n/(n+k_var)), ``hetero`` (per outcome, ridge on squared residuals with a spline of p_direct and model
    terms, penalty ``var_alpha``), ``none``.
    """

    def __init__(self, kind="shift", mean_kind="linear_pm", alpha=1.0, var="per_y", k_var=30.0, extra=False,
                 var_alpha=10.0, use_market=False):
        self.kind, self.mean_kind, self.alpha, self.var, self.k_var, self.extra = kind, mean_kind, alpha, var, k_var, extra
        self.var_alpha, self.use_market = var_alpha, use_market

    def _base(self):
        return RoutedMean(kind=self.mean_kind, alpha=self.alpha, extra=self.extra, use_market=self.use_market)

    def _Xy(self, f, y, fit=False):
        X = self.base_._X(f, fit=fit)
        y = np.asarray(y, float)[:, None]
        parts = [X, y]
        if self.kind == "shift_pm":
            parts.append(model_dummies(f) * y)
        return np.hstack(parts)

    def fit(self, frame):
        """Fit the model of p_routed given x and Y, and the residual variances.

        Args:
            frame: training frame with "y" and "p_routed".

        Returns:
            self, fitted (attributes v_ and vm_; base_ and reg_ for the shift kinds, m1_ and m0_ for separate;
            vh_ for var "hetero").
        """
        y = frame["y"].to_numpy(float)
        t = frame["p_routed"].to_numpy(float)
        if self.kind == "separate":
            self.m1_ = self._base().fit(frame[y == 1])
            self.m0_ = self._base().fit(frame[y == 0])
            pred = np.where(y == 1, self.m1_.predict(frame), self.m0_.predict(frame))
        else:
            self.base_ = self._base()
            self.reg_ = Ridge(alpha=self.alpha).fit(self._Xy(frame, y, fit=True), t)
            pred = np.clip(self.reg_.predict(self._Xy(frame, y)), 0, 1)
        r2 = (t - pred) ** 2
        self.v_ = {k: float(r2[y == k].mean()) for k in (0, 1)}
        self.vm_ = {}
        if self.var == "hetero":            # variance as a smooth function of p_direct and model, per outcome
            self.vh_ = {k: RoutedVar("hetero", alpha=self.var_alpha).fit(frame[y == k], (t - pred)[y == k]) for k in (0, 1)}
        if self.var == "per_y_model":
            for k in (0, 1):
                for m in MODELS:
                    mask = (y == k) & (frame["model"] == m).to_numpy()
                    w = mask.sum() / (mask.sum() + self.k_var)
                    self.vm_[(k, m)] = w * (float(r2[mask].mean()) if mask.any() else 0.0) + (1 - w) * self.v_[k]
        return self

    def moments(self, frame):
        """Return the conditional means and variances of p_routed given Y = 1 and Y = 0.

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            (m1, m0, v1, v0): four ndarrays, one value per row.
        """
        n = len(frame)
        if self.kind == "separate":
            m1, m0 = self.m1_.predict(frame), self.m0_.predict(frame)
        else:
            m1 = np.clip(self.reg_.predict(self._Xy(frame, np.ones(n))), 0, 1)
            m0 = np.clip(self.reg_.predict(self._Xy(frame, np.zeros(n))), 0, 1)
        if self.var == "none":
            v1 = v0 = np.zeros(n)
        elif self.var == "hetero":
            v1, v0 = self.vh_[1].predict(frame), self.vh_[0].predict(frame)
        elif self.var == "per_y":
            v1, v0 = np.full(n, self.v_[1]), np.full(n, self.v_[0])
        else:
            mod = frame["model"].astype(str).to_numpy()
            v1 = np.array([self.vm_.get((1, m), self.v_[1]) for m in mod])
            v0 = np.array([self.vm_.get((0, m), self.v_[0]) for m in mod])
        return m1, m0, v1, v0


class P1Exact(RouterMethod):
    """P1 with the routed forecast modelled conditional on the outcome (no plug-in approximation):

    score = E[Brier_direct | x] - E[Brier_routed | x]
          = y* (1-p)^2 + (1-y*) p^2  -  { y* [(1-m1)^2 + v1] + (1-y*) [m0^2 + v0] }   (+ beta x centred uncertainty)

    Compared with the plug-in this keeps the term 2 Cov(p_routed, Y | x), i.e. the information the routed run
    adds about the outcome.
    """

    name = "p1_exact_modular"

    def __init__(self, ystar=None, routed=None, beta=0.0, rest_weight=1.0):
        self.ystar = ystar if ystar is not None else dict(kind="spline", C=0.1)
        self.routed = routed if routed is not None else dict(kind="shift")
        self.beta = beta
        self.rest_weight = rest_weight

    def fit(self, frame):
        """Fit the y* model and the routed-forecast-given-Y model.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes ys_, rg_, u_mean_).
        """
        self.ys_ = YStar(**self.ystar).fit(frame)
        self.rg_ = RoutedGivenY(**self.routed).fit(frame)
        self.u_mean_ = float(frame["direct_uncertainty"].mean())
        return self

    def components(self, frame):
        """Return the pieces of the exact expected gain for each row.

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            Dict of arrays: ystar, m1, m0, v1, v0, e_brier_direct, e_brier_routed, gain and the resolution term
            (2 kappa - kappa^2) y*(1-y*) with kappa = m1 - m0.
        """
        ys = self.ys_.predict(frame)
        p = frame["p_direct"].to_numpy(float)
        m1, m0, v1, v0 = self.rg_.moments(frame)
        e_bd = ys * (1 - p) ** 2 + (1 - ys) * p ** 2
        e_br = ys * ((1 - m1) ** 2 + v1) + (1 - ys) * (m0 ** 2 + v0)
        kappa = m1 - m0
        resolution = (2 * kappa - kappa ** 2) * ys * (1 - ys)
        return {"ystar": ys, "m1": m1, "m0": m0, "v1": v1, "v0": v0, "e_brier_direct": e_bd,
                "e_brier_routed": e_br, "gain": e_bd - e_br, "resolution": resolution}

    def expected_gain(self, frame):
        """Exact gain if ``rest_weight`` = 1; with ``rest_weight`` = 0 only the resolution term
        (2 kappa - kappa^2) y*(1-y*) is kept (a calibrated uncertainty gate when kappa is constant)."""
        c = self.components(frame)
        return c["resolution"] + self.rest_weight * (c["gain"] - c["resolution"])

    def score(self, frame):
        """Routing score: the expected gain plus beta times the centred direct uncertainty (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        g = self.expected_gain(frame)
        if self.beta:
            g = g + self.beta * (frame["direct_uncertainty"].to_numpy(float) - self.u_mean_)
        return g
