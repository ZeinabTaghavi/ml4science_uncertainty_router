"""Plug-in P1 with a heteroscedastic sigma2 (Step 4): Var(p_routed | x) from a ridge on squared residuals
(spline of p_direct, model dummies, model x p_direct) instead of one number per model."""
from methods._p1_parts import P1Modular


class P1HeteroVar(P1Modular):
    name = "p1_hetero_var"

    def __init__(self, ystar_kind="platt", ystar_C=1.0, var_alpha=10.0, beta=0.0):
        super().__init__(ystar=dict(kind=ystar_kind, C=ystar_C), routed=dict(kind="linear"),
                         var=dict(kind="hetero", alpha=var_alpha), beta=beta)
