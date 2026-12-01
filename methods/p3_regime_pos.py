"""Regime-aware router with sign constraints (P3 variant, robustness).

Same four terms as ``regime_gated`` (dis, dis*m, u, u*m with m = market uncertainty) but every coefficient is
forced to be **non-negative**. Reason: each term measures "the direct run looks shaky in this regime", so the
expected gain should not go down when one of them grows. The unconstrained fit does give a negative sign to
one of them on some folds (see ``experiments/p3_step02_premise.py``), which is the signature of fitting noise.

Ridge with a non-negativity constraint is solved exactly by ``scipy.optimize.lsq_linear`` on the augmented
system ``[X; sqrt(alpha) I]``. No intercept is fitted: a constant is a per-block constant under the
model x date_partition budget rule, so it cannot change any routing decision.

Knob: ``alpha`` (ridge strength).
"""
import numpy as np
from scipy.optimize import lsq_linear

from router_harness import RouterMethod, target_delta


class RegimePos(RouterMethod):
    name = "regime_pos"

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.n_features_ = 4
        self.coef_ = None

    def _X(self, frame):
        dis = frame["direct_market_disagreement"].to_numpy(float)
        u = frame["direct_uncertainty"].to_numpy(float)
        m = frame["external_market_uncertainty"].to_numpy(float)
        return np.c_[dis, dis * m, u, u * m]

    def fit(self, frame):
        X = self._X(frame)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu_) / self.sd_
        y = target_delta(frame)
        A = np.vstack([Z, np.sqrt(self.alpha) * np.eye(Z.shape[1])])
        rhs = np.concatenate([y, np.zeros(Z.shape[1])])
        self.coef_ = lsq_linear(A, rhs, bounds=(0.0, np.inf)).x
        return self

    def score(self, frame):
        return ((self._X(frame) - self.mu_) / self.sd_) @ self.coef_
