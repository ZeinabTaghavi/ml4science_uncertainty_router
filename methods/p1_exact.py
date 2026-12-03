"""Round 0, frozen for reproduction: used by Steps 1-12 of experiments/p1_reproduce.py; superseded for new work by the round-2 modules (see README).

P1-exact (Step 3): expected Brier gain with the routed forecast modelled conditional on the outcome.

See ``methods._p1_parts.P1Exact``. Defaults: spline y* (C=0.1), routed model ``shift`` (p_routed = a(x) + kappa Y).
``rest_weight`` = 0 keeps only the resolution term (2 kappa - kappa^2) y*(1-y*), i.e. a calibrated gate.
"""
from methods._p1_parts import P1Exact


class P1ExactGain(P1Exact):
    """P1-exact expected Brier gain, configured through flat keyword arguments.

    Args:
        ystar_kind: y* model kind (see ``YStar``).
        ystar_C: inverse L2 strength of the y* model.
        routed_kind: routed-given-Y kind (see ``RoutedGivenY``).
        mean_kind: kind of the routed-mean design.
        alpha: ridge penalty of the routed-given-Y model.
        var: variance kind (per_y, per_y_model, hetero or none).
        beta: weight of the centred direct uncertainty added to the score.
        extra: add the extra no-market row features to the routed model.
        rest_weight: weight of the non-resolution part of the gain (0 keeps only the resolution term).
        var_alpha: ridge penalty of the heteroscedastic variance model.
    """

    name = "p1_exact"

    def __init__(self, ystar_kind="spline", ystar_C=0.1, routed_kind="shift", mean_kind="linear_pm", alpha=1.0,
                 var="per_y", beta=0.0, extra=False, rest_weight=1.0, var_alpha=10.0):
        super().__init__(ystar=dict(kind=ystar_kind, C=ystar_C),
                         routed=dict(kind=routed_kind, mean_kind=mean_kind, alpha=alpha, var=var, extra=extra,
                                     var_alpha=var_alpha),
                         beta=beta, rest_weight=rest_weight)
