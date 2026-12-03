"""Round 2, R1 Step 3: one evaluation table for every reported method and baseline (train only, no market).

python experiments/p1_step14_main_table.py   -> outputs/p1/step14/main_table.csv   (about 3 min, 12 processes)

For every method: grouped 5-fold CV, LOPO, forward chaining and 5x repeated CV; pooled differences vs the gate
and vs always-direct with 95% question-clustered CIs; mean (sd) across folds / held-out partitions; cost; and
Holm-adjusted p-values over the family (all methods x {LOPO, forward}).
Names reuse the earlier step names, so unchanged methods add no new log rows (identical rows are skipped).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, table  # noqa: E402  (sets OMP_NUM_THREADS first)
from experiments.p1_final import final_factory  # noqa: E402
from experiments.p1_step12_datacard_baselines import CANDIDATES as DATACARD  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402
from methods.p1_fe_direct import FEDirect  # noqa: E402
from methods.plugin_expected_gain import PluginExpectedGain, PluginGateBlend  # noqa: E402
from methods.random_score import RandomScore  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402

STEP = "step14"
GROUPS = {"baseline": ["random_score", "uncertainty_gate_policy"],
          "reference": ["ridge_delta_a10_nomarket_datacard", "p1_dt_logit_C0.01_datacard", "p1_dt_gbm_help_datacard",
                        "fe_logit_F0", "fe_gbm_F1"],
          "P1": ["p1_plugin_expected_gain", "p1_plugin_gate_blend_b015", "p1_exact_shift_platt",
                 "p1_tuned_blend_exact_lopo"]}


def candidates() -> dict:
    """Return the methods of the main table.

    Returns:
        Dict name -> zero-argument factory: random score, uncertainty gate, data-card baselines, two FEDirect
        learners, plug-in variants, P1-exact and the final tuned blend.
    """
    return {"random_score": RandomScore, "uncertainty_gate_policy": UncertaintyGate,
            **DATACARD, "fe_logit_F0": lambda: FEDirect("logit", "F0"), "fe_gbm_F1": lambda: FEDirect("gbm", "F1"),
            "p1_plugin_expected_gain": PluginExpectedGain, "p1_plugin_gate_blend_b015": PluginGateBlend,
            "p1_exact_shift_platt": lambda: P1ExactGain(ystar_kind="platt", ystar_C=1.0, extra=False),
            "p1_tuned_blend_exact_lopo": final_factory}


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=12, notes="R1 step 3: consolidated main table")
    t = table(outs)
    role = {n: g for g, names in GROUPS.items() for n in names}
    t.insert(1, "role", t["method"].map(role))
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "main_table.csv", index=False)
    print(t.drop(columns=["p LOPO", "p FWD"]).round(4).to_string())
