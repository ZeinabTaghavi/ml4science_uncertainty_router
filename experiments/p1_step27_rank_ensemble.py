"""Round 4, R4 Step 1: equal-weight rank ensemble, nothing selected (train only).

python experiments/p1_step27_rank_ensemble.py   -> outputs/p1/step27/rank_ensemble.csv   (about 6 min)

methods/p1_rank_ensemble.py averages the percentile ranks of the gate, the pre-registered blend, the logistic
model on F0 and the bagged shifted gate. Leave-one-member-out variants show how much each member contributes.
Criterion for a robust improvement, fixed before the run: ahead of the gate in LOPO, forward and grouped CV,
with the LOPO and forward intervals excluding 0.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, table  # noqa: E402
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods.p1_rank_ensemble import MEMBERS, P1RankEnsemble  # noqa: E402

STEP = "step27"


def candidates() -> dict:
    """Anchors, the full ensemble and each leave-one-member-out ensemble."""
    keep = ("uncertainty_gate_policy", "p1_tuned_blend_exact_lopo", "fe_logit_F0")
    out = {k: v for k, v in main_candidates().items() if k in keep}
    out["rank_ensemble_all"] = P1RankEnsemble
    for m in MEMBERS:
        rest = tuple(k for k in MEMBERS if k != m)
        out[f"rank_ensemble_without_{m}"] = lambda rest=rest: P1RankEnsemble(rest)
    return out


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=8,
                         notes="R4 step 1: equal-weight average of percentile ranks, members fixed a priori")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "rank_ensemble.csv", index=False)
    print(t[["method", "LOPO vs gate", "FWD vs gate", "CV vs gate", "rep vs gate", "p_holm LOPO", "p_holm FWD"]].to_string())
