"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py; superseded for new work by the round-2 modules (see README).

P1 with a re-calibrated y* (Step 2): the y* model is exchangeable, the rest is the Step 0 plug-in.

kind: platt | platt_pm | spline | spline_pm | isotonic (see ``methods._p1_parts.YStar``).
"""
from methods._p1_parts import P1Modular


class P1YStar(P1Modular):
    """Plug-in P1 with a selectable y* calibration model and a linear routed-mean model.

    Args:
        kind: y* model kind (platt, platt_pm, spline, spline_pm, isotonic, raw).
        C: inverse L2 strength of the y* model.
        n_knots: spline knots for the spline kinds.
        extra: add the extra no-market row features to the y* model.
        k_shrink: shrinkage constant of the per-model isotonic fits.
        beta: weight of the centred direct uncertainty added to the score.
        use_market: let the y* and routed models use the market probability (secondary analysis).
    """

    name = "p1_ystar"

    def __init__(self, kind="spline", C=1.0, n_knots=5, extra=False, k_shrink=100.0, beta=0.0, use_market=False):
        super().__init__(ystar=dict(kind=kind, C=C, n_knots=n_knots, extra=extra, k_shrink=k_shrink,
                                    use_market=use_market),
                         routed=dict(kind="linear", use_market=use_market), var=dict(kind="per_model"), beta=beta)
