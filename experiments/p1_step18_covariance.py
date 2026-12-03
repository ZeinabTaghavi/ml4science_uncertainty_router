"""Round 2, R2 Step 1: the shape of the covariance term in P1-exact (train only).

python experiments/p1_step18_covariance.py   -> outputs/p1/step18/covariance.csv   (about 3 min, 8 processes)

P1-exact gains 2 Cov(p_routed, Y | x) through the gap kappa(x) = E[p_routed | x, Y=1] - E[p_routed | x, Y=0]
of its routed-forecast model (methods/_p1_fe_parts.py, FERoutedGivenY). ``y_inter`` lists the F0 columns whose
effect on p_routed may differ with Y, i.e. how kappa varies with x: constant (no column), with the uncertainty,
with logit p_direct, per LLM, or with every F0 column. Everything else is fixed (y* and routed model on F0,
regularisation by inner grouped CV). The gate and the pre-registered method are the anchors of the table.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, table  # noqa: E402  (sets OMP_NUM_THREADS first)
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods.p1_fe_exact import P1ExactFE  # noqa: E402

STEP = "step18"
MODELS = tuple(f"model={m}" for m in ("deepseek", "gemini", "mini", "nano", "sonnet"))
SHAPES = {"const": (), "u": ("u",), "logitp": ("logit_p",), "u_logitp": ("u", "logit_p"),
          "model": MODELS, "u_model": ("u",) + MODELS, "allF0": ("u", "logit_p") + MODELS}


def candidates() -> dict:
    """Return the covariance-shape study.

    Returns:
        Dict name -> zero-argument factory: the gate and pre-registered anchors plus a P1ExactFE for each
        ``y_inter`` shape in ``SHAPES``.
    """
    anchors = {k: v for k, v in main_candidates().items()
               if k in ("uncertainty_gate_policy", "p1_tuned_blend_exact_lopo")}
    return {**anchors, **{f"fe_exact_F0_kappa_{k}": (lambda s=s: P1ExactFE("F0", "F0", y_inter=s))
                          for k, s in SHAPES.items()}}


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=9,
                         notes="R2 step 1: shape of kappa(x) in the P1-exact routed model (y_inter)")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "covariance.csv", index=False)
    print(t.drop(columns=["p LOPO", "p FWD"]).round(4).to_string())
