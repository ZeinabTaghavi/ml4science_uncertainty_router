"""Step 3: P1-exact, the routed forecast modelled conditional on the outcome (keeps 2 Cov(p_routed, Y | x)).

python experiments/p1_step03_exact.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_all, table, hide_api_notices  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402

STEP = "step03"
VARIANTS = {
    "shift_platt": dict(ystar_kind="platt", ystar_C=1.0),
    "shift_spline": dict(),
    "shift_pm_spline": dict(routed_kind="shift_pm"),
    "separate_spline": dict(routed_kind="separate"),
    "shift_spline_varpm": dict(var="per_y_model"),
    "shift_spline_meanspline": dict(mean_kind="spline"),
    # ablation of the exact formula: resolution term only (= calibrated uncertainty gate), and half of the rest
    "shift_spline_resonly": dict(rest_weight=0.0),
    "shift_spline_rest0.5": dict(rest_weight=0.5),
    "shift_platt_resonly": dict(ystar_kind="platt", ystar_C=1.0, rest_weight=0.0),
}

if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    outs = [evaluate_all(f"p1_exact_{k}", lambda kw=kw: P1ExactGain(**kw), step=STEP, notes=f"P1-exact {k}")
            for k, kw in VARIANTS.items()]
    outs.append(evaluate_all("p1_exact_shift_spline_b0.15", lambda: P1ExactGain(beta=0.15), step=STEP,
                             notes="P1-exact + 0.15 x centred uncertainty"))
    outs.append(evaluate_all("p1_exact_shift_platt", lambda: P1ExactGain(ystar_kind="platt", ystar_C=1.0, extra=False),
                             step=STEP, encoding="paper", notes="paper encoding"))
    t = table(outs)
    print(t.to_string())
    t.to_csv(OUT / STEP / "routing.csv", index=False)
