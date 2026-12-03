"""Round 2, R2 Step 4: the shifted asymmetric uncertainty gate (train only).

python experiments/p1_step21_shifted_gate.py   -> outputs/p1/step21/shifted_gate.csv, chosen.csv   (about 1 min)

methods/p1_shifted_gate.py replaces the gate's symmetric tent around p_direct = 0.5 by a tent with a learned peak
c and slope ratio r (2 parameters, chosen inside fit()). Variants fix one of the two parameters to the gate's
value to show which one matters; the bagged variant averages the tents chosen under 50 Bayesian bootstrap
weightings of the questions (R2 Step 5: variance of the grid choice). chosen.csv lists the (c, r) chosen on each LOPO training fold and on all train.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, load_train, table, visible  # noqa: E402
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods.p1_shifted_gate import P1ShiftedGate  # noqa: E402

STEP = "step21"
VARIANTS = {"shifted_gate_c_r": {}, "shifted_gate_c_only": {"ratios": (1.0,)},
            "shifted_gate_r_only": {"centres": (0.5,)}, "shifted_gate_bagged50": {"bags": 50}}


def candidates() -> dict:
    """Return the shifted-gate study.

    Returns:
        Dict name -> zero-argument factory: anchors plus a P1ShiftedGate for each variant in ``VARIANTS``.
    """
    keep = ("uncertainty_gate_policy", "p1_tuned_blend_exact_lopo", "fe_logit_F0")
    anchors = {k: v for k, v in main_candidates().items() if k in keep}
    return {**anchors, **{k: (lambda kw=kw: P1ShiftedGate(**kw)) for k, kw in VARIANTS.items()}}


def chosen_per_fold(train) -> pd.DataFrame:
    """(c, r) chosen on each LOPO training fold and on all train."""
    rows = []
    for p in sorted(train["date_partition"].unique()) + ["(none: all train)"]:
        m = P1ShiftedGate().fit(visible(train[train["date_partition"] != p]))
        rows.append({"left out": p, "c": m.c_, "r": m.r_})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=6,
                         notes="R2 step 4: asymmetric tent of p_direct, peak and slope ratio chosen inside fit()")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "shifted_gate.csv", index=False)
    ch = chosen_per_fold(load_train())
    ch.to_csv(OUT / STEP / "chosen.csv", index=False)
    print(t.drop(columns=["p LOPO", "p FWD"]).round(4).to_string())
    print(ch.to_string())
