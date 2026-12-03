"""Round 2, R1 Step 4: feature-group ablation (train only, no market).

python experiments/p1_step15_group_ablation.py   -> outputs/p1/step15/group_ablation.csv, figures/ablation_groups.png

Two directions for each group g in {special, meta, inter, question}:
  * add one:  F0 + g          (does g carry signal on top of p_direct, uncertainty and model?)
  * drop one: F3 - g          (is g needed once everything else is in?)
in four places: the logistic and gradient-boosting direct learners, and the two P1-exact components
(y* on the feature set with the p_routed model on F0, and the p_routed model on the feature set with y* on F0).
About 3 min with 24 processes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, table  # noqa: E402  (sets OMP_NUM_THREADS first)
from experiments import p1_plots as P  # noqa: E402
from methods._p1_features import FEATURE_SETS  # noqa: E402
from methods.p1_fe_direct import FEDirect  # noqa: E402
from methods.p1_fe_exact import P1ExactFE  # noqa: E402

STEP = "step15"
ABLATED = ("special", "meta", "inter", "question")
PLACES = {"logit": lambda fs: FEDirect("logit", fs), "gbm": lambda fs: FEDirect("gbm", fs),
          "exact_ystar": lambda fs: P1ExactFE(fs, "F0"), "exact_routed": lambda fs: P1ExactFE("F0", fs)}


def feature_sets() -> dict:
    """name -> tuple of groups, for the add-one and drop-one variants (plus F0 and F3 as anchors)."""
    sets = {"F0": FEATURE_SETS["F0"], "F3": FEATURE_SETS["F3"]}
    for g in ABLATED:
        sets[f"F0+{g}"] = FEATURE_SETS["F0"] + (g,)
        sets[f"F3-{g}"] = tuple(x for x in FEATURE_SETS["F3"] if x != g)
    return sets


def candidates() -> dict:
    """Return the feature-group ablation methods.

    Returns:
        Dict "abl_<place>_<set name>" -> zero-argument factory, one per (place in ``PLACES``, feature set).
    """
    return {f"abl_{place}_{name}": (lambda make=make, gs=gs: make(gs))
            for place, make in PLACES.items() for name, gs in feature_sets().items()}


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=24, repeated=True,
                         notes="R1 step 4: feature-group ablation (add one to F0 / drop one from F3)")
    t = table(outs)
    t.insert(1, "place", t["method"].str.extract(r"abl_(logit|gbm|exact_ystar|exact_routed)_")[0])
    t.insert(2, "feature set", t["method"].str.split("_").str[-1])
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "group_ablation.csv", index=False)
    P.fig_ablation(t)
    print(t[["place", "feature set", "LOPO vs gate", "FWD vs gate", "rep vs gate", "p_holm LOPO"]].to_string())
