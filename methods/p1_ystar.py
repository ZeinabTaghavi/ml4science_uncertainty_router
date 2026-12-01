"""P1 with a re-calibrated y* (Step 2): the y* model is exchangeable, the rest is the Step 0 plug-in.

kind: platt | platt_pm | spline | spline_pm | isotonic (see ``methods._p1_parts.YStar``).
"""
from methods._p1_parts import P1Modular


class P1YStar(P1Modular):
    name = "p1_ystar"

    def __init__(self, kind="spline", C=1.0, n_knots=5, extra=False, k_shrink=100.0, beta=0.0, use_market=False):
        super().__init__(ystar=dict(kind=kind, C=C, n_knots=n_knots, extra=extra, k_shrink=k_shrink,
                                    use_market=use_market),
                         routed=dict(kind="linear", use_market=use_market), var=dict(kind="per_model"), beta=beta)
