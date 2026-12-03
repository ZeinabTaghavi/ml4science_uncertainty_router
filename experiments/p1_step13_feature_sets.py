"""Round 2, R1 Step 2: the nested feature sets F0 -> F4 in the direct learners and in P1-exact (train only).

python experiments/p1_step13_feature_sets.py   -> outputs/p1/step13/feature_sets.csv   (about 5 min, 18 processes)

Feature sets (methods/_p1_features.py): F0 core (logit p, uncertainty, model); F1 + special codes + response
metadata; F2 + interactions; F3 + source and question length; F4 + text SVD (SECONDARY, data card).
Every learner chooses its regularisation inside fit() by inner question-grouped CV (methods/_p1_fe_parts.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, table  # noqa: E402  (sets OMP_NUM_THREADS first)
from methods.p1_fe_direct import FEDirect  # noqa: E402
from methods.p1_fe_exact import P1ExactFE  # noqa: E402

STEP = "step13"
SETS = ("F0", "F1", "F2", "F3")


def candidates() -> dict:
    """Return the feature-set sweep.

    Returns:
        Dict name -> zero-argument factory: FEDirect (logit, ridge, gbm) and P1ExactFE for each feature set in
        ``SETS``, plus two F4 text variants marked secondary.
    """
    c = {}
    for fs in SETS:
        for learner in ("logit", "ridge", "gbm"):
            c[f"fe_{learner}_{fs}"] = (lambda l=learner, f=fs: FEDirect(l, f))
        c[f"fe_exact_{fs}"] = (lambda f=fs: P1ExactFE(f, f))
    c["fe_logit_F4_text_secondary"] = lambda: FEDirect("logit", "F4")
    c["fe_exact_F4_text_secondary"] = lambda: P1ExactFE("F4", "F3")
    return c


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=18,
                         notes="R1 step 2: feature set in learner; inner grouped CV for regularisation")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "feature_sets.csv", index=False)
    print(t.drop(columns=["p LOPO", "p FWD"]).round(4).to_string())
