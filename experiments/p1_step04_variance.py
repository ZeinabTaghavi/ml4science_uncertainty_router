"""Step 4: heteroscedastic routed variance (plug-in sigma2 and P1-exact v_y), plus the sigma2 = 0 ablation.

python experiments/p1_step04_variance.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_all, table, hide_api_notices  # noqa: E402
from methods._p1_parts import P1Modular  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402
from methods.p1_hetero import P1HeteroVar  # noqa: E402

STEP = "step04"
if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    outs = [evaluate_all("p1_plugin_sigma2_none", lambda: P1Modular(ystar=dict(kind="platt", C=1.0), var=dict(kind="none")),
                         step=STEP, notes="plug-in with sigma2 = 0 (ablation)"),
            evaluate_all("p1_plugin_sigma2_permodel", lambda: P1Modular(ystar=dict(kind="platt", C=1.0)),
                         step=STEP, notes="plug-in with per-model sigma2 (P1Modular default)")]
    for a in (1.0, 10.0, 100.0):
        outs.append(evaluate_all(f"p1_hetero_var_a{a:g}", lambda a=a: P1HeteroVar(var_alpha=a), step=STEP,
                                 notes=f"plug-in, heteroscedastic sigma2, ridge alpha={a}"))
    for a in (1.0, 10.0, 100.0):
        outs.append(evaluate_all(f"p1_exact_platt_varhetero_a{a:g}",
                                 lambda a=a: P1ExactGain(ystar_kind="platt", ystar_C=1.0, var="hetero", var_alpha=a),
                                 step=STEP, notes=f"P1-exact (Platt y*), heteroscedastic v_y per outcome, alpha={a}"))
    t = table(outs)
    print(t.to_string())
    t.to_csv(OUT / STEP / "routing.csv", index=False)
