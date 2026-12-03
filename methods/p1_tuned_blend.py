"""Round 0, frozen: this is the pre-registered method evaluated once on validation; kept unchanged.

P1 blended with the uncertainty gate, with the blend weight chosen by nested time-aware CV inside fit() (Step 5).

score = (1 - w) * z(P1 gain) + w * z(direct_uncertainty)
z() = standardisation with training statistics. w = 0 is pure P1, w = 1 is exactly the uncertainty gate.
w is chosen from ``grid`` by an inner loop on the TRAINING frame only:
  * inner="forward": fit on partitions < k, score partition k, for the later half of the training partitions;
  * inner="lopo":    leave one training date_partition out.
The inner Brier uses the same block rule as the harness (top ``fraction`` per model x date_partition).
date_partition is only used to build the inner folds, never as a feature.
"""
import numpy as np

from methods._p1_parts import P1Exact, P1Modular
from router_harness import PRIMARY_FRACTION, RouterMethod, route_top_fraction


def _row_brier(f, route):
    y = f["y"].to_numpy(float)
    return np.where(route == 1, (f["p_routed"].to_numpy(float) - y) ** 2, (f["p_direct"].to_numpy(float) - y) ** 2)


class P1TunedBlend(RouterMethod):
    """Pre-registered P1 method: expected gain blended with the uncertainty gate, weight w chosen inside fit().

    score = (1 - w) * z(gain) + w * z(direct_uncertainty), with z() using training statistics. The gain is the
    P1-exact or the plug-in expected gain. w is chosen from ``grid`` by an inner LOPO or forward-chaining loop on
    the training frame only.

    Args:
        base: "plugin" (P1Modular gain) or "exact" (P1Exact gain); anything else raises ValueError.
        grid: candidate blend weights w (0 = pure P1, 1 = the uncertainty gate).
        inner: inner scheme: "forward" (fit on earlier date partitions, score the next one, later half only) or
            "lopo" (leave one date partition out).
        fraction: share of rows routed per model x date_partition when scoring the inner folds.
        min_fit_partitions: forward scheme only; minimum training partitions before the first validated one.
        fixed_w: if not None, use this w and skip the inner search.
        ystar_kind: kind of the y* model (see ``YStar``; C is fixed at 1.0).
        rest_weight: weight of the non-resolution part of the exact gain (used when base is "exact").
        use_market: let the y* and routed models use the market probability (secondary analysis).
    """

    name = "p1_tuned_blend"

    def __init__(self, base="plugin", grid=tuple(np.round(np.linspace(0, 1, 11), 2)), inner="forward",
                 fraction=PRIMARY_FRACTION, min_fit_partitions=2, fixed_w=None, ystar_kind="platt",
                 rest_weight=1.0, use_market=False):
        self.base, self.grid, self.inner, self.fraction = base, tuple(grid), inner, fraction
        self.min_fit_partitions, self.fixed_w = min_fit_partitions, fixed_w
        self.ystar_kind, self.rest_weight, self.use_market = ystar_kind, rest_weight, use_market

    def _new_base(self):
        ys = dict(kind=self.ystar_kind, C=1.0, use_market=self.use_market)
        if self.base == "plugin":
            return P1Modular(ystar=ys, routed=dict(kind="linear", use_market=self.use_market))
        if self.base == "exact":
            return P1Exact(ystar=ys, routed=dict(kind="shift", use_market=self.use_market),
                           rest_weight=self.rest_weight)
        raise ValueError(self.base)

    @staticmethod
    def _parts(base, f):
        return base.expected_gain(f), f["direct_uncertainty"].to_numpy(float)

    def _combine(self, g, u, stats, w):
        (gm, gs), (um, us) = stats
        return (1 - w) * (g - gm) / gs + w * (u - um) / us

    def _stats(self, g, u):
        return ((float(g.mean()), float(g.std()) or 1.0), (float(u.mean()), float(u.std()) or 1.0))

    def _inner_folds(self, frame):
        parts = frame["date_partition"].to_numpy()
        ps = sorted(set(parts))
        if self.inner == "lopo":
            return [(np.where(parts != p)[0], np.where(parts == p)[0]) for p in ps]
        start = max(self.min_fit_partitions, len(ps) // 2)
        return [(np.where(parts < p)[0], np.where(parts == p)[0]) for p in ps[start:]]

    def fit(self, frame):
        """Choose the blend weight w by the inner loop (unless ``fixed_w``), then fit the base on all rows.

        Ties in inner Brier (within 1e-9) go to the largest w, the one closest to the gate.

        Args:
            frame: training frame with date_partition.

        Returns:
            self, fitted (attributes w_, inner_curve_, base_, stats_).
        """
        if self.fixed_w is not None:
            self.w_ = float(self.fixed_w)
            self.inner_curve_ = {}
        else:
            folds = self._inner_folds(frame)
            losses = {w: [] for w in self.grid}
            for tr, va in folds:
                if len(tr) == 0 or len(va) == 0:
                    continue
                ftr, fva = frame.iloc[tr], frame.iloc[va]
                b = self._new_base().fit(ftr)
                stats = self._stats(*self._parts(b, ftr))
                g, u = self._parts(b, fva)
                for w in self.grid:
                    route = route_top_fraction(fva, self._combine(g, u, stats, w), self.fraction)
                    losses[w].append(_row_brier(fva, route))
            self.inner_curve_ = {w: float(np.concatenate(v).mean()) for w, v in losses.items() if v}
            best = min(self.inner_curve_.values())
            # ties (within 1e-9): prefer the weight closest to the gate (w = 1), the simpler policy
            self.w_ = max(w for w, v in self.inner_curve_.items() if v <= best + 1e-9)
        self.base_ = self._new_base().fit(frame)
        self.stats_ = self._stats(*self._parts(self.base_, frame))
        return self

    def score(self, frame):
        """Routing score: blend of standardised gain and standardised direct uncertainty (higher = route first).

        Args:
            frame: frame with the pre-routing columns.

        Returns:
            ndarray of scores.
        """
        g, u = self._parts(self.base_, frame)
        return self._combine(g, u, self.stats_, self.w_)
