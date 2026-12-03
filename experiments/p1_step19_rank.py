"""Round 2, R2 Step 2: a budget-aware pairwise ranking objective within routing blocks (train only).

python experiments/p1_step19_rank.py   -> outputs/p1/step19/rank.csv   (a few minutes)

methods/p1_rank.py learns a linear score from pairs of rows in the same model x date block, weighted by how much
their order matters for the Brier score; it matches the top-20%-per-block routing rule. Compared on the same
features with the logistic model of 1[Delta > 0] (fe_logit) and with the gate and the pre-registered method.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, table  # noqa: E402  (sets OMP_NUM_THREADS first)
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods.p1_rank import P1PairwiseRank  # noqa: E402

STEP = "step19"


def candidates() -> dict:
    """Return the pairwise-ranking study.

    Returns:
        Dict name -> zero-argument factory: the gate, pre-registered method and fe_logit_F0 as anchors, plus
        P1PairwiseRank on feature sets F0, F1 and F2.
    """
    keep = ("uncertainty_gate_policy", "p1_tuned_blend_exact_lopo", "fe_logit_F0")
    anchors = {k: v for k, v in main_candidates().items() if k in keep}
    return {**anchors, **{f"rank_{fs}": (lambda f=fs: P1PairwiseRank(f)) for fs in ("F0", "F1", "F2")}}


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=6,
                         notes="R2 step 2: pairwise ranking within model x date blocks, weight |Delta_i - Delta_j|")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "rank.csv", index=False)
    print(t.drop(columns=["p LOPO", "p FWD"]).round(4).to_string())
