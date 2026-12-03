"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py; superseded for new work by the round-2 modules (see README).

Shared no-market design for the direct-target baselines of Step 6 (not a method itself)."""
import numpy as np
from sklearn.preprocessing import SplineTransformer

from methods._p1_parts import Standardizer, extra_raw, model_dummies


class DirectDesign:
    """spline(p_direct) + direct_uncertainty + model dummies + model x p_direct (+ extra no-market row features)."""

    def __init__(self, extra=True, n_knots=5):
        self.extra, self.n_knots = extra, n_knots

    def _raw(self, f, fit=False):
        p = f["p_direct"].to_numpy(float)[:, None]
        if fit:
            self.spl_ = SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile", extrapolation="linear").fit(p)
        D = model_dummies(f)
        parts = [self.spl_.transform(p), f["direct_uncertainty"].to_numpy(float)[:, None], D, D * p]
        if self.extra:
            parts.append(extra_raw(f).to_numpy())
        return np.hstack(parts)

    def fit(self, f):
        """Fit the p_direct spline and the standardiser on the training frame.

        Args:
            f: training frame.

        Returns:
            self, fitted (attributes spl_, std_).
        """
        self.std_ = Standardizer().fit(self._raw(f, fit=True))
        return self

    def transform(self, f):
        """Return the standardised design matrix.

        Args:
            f: frame to transform.

        Returns:
            ndarray of standardised features.
        """
        return self.std_.transform(self._raw(f))

    def raw(self, f):
        """Unscaled features for tree models (spline basis included)."""
        return self._raw(f)
