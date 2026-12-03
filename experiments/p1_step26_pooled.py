"""Round 3, R3 Step 2: partial pooling across LLMs (train only).

python experiments/p1_step26_pooled.py   -> outputs/p1/step26/pooled.csv, chosen_per_fold.csv   (about 40 s)

methods/p1_pooled.py fits shared slopes of logit p_direct, direct_uncertainty and its square plus per-LLM
deviations whose relative penalty (scale tau, 0 = fully pooled) and overall C are chosen inside fit() by inner
question-grouped CV. Compared with the fully pooled and the unpooled versions (tau fixed to 0 or 2) and the anchors.
chosen_per_fold.csv lists (C, tau) on every outer LOPO training fold.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, load_train, table, visible  # noqa: E402
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods.p1_pooled import P1Pooled  # noqa: E402

STEP = "step26"


def candidates() -> dict:
    """Return the pooling study: anchors, partial pooling (tau chosen), fully pooled (tau 0), unpooled (tau 2)."""
    keep = ("uncertainty_gate_policy", "p1_tuned_blend_exact_lopo", "fe_logit_F0")
    anchors = {k: v for k, v in main_candidates().items() if k in keep}
    return {**anchors, "pooled_partial": P1Pooled, "pooled_full": lambda: P1Pooled(taus=(0.0,)),
            "pooled_none": lambda: P1Pooled(taus=(2.0,))}


def chosen_per_fold(train) -> pd.DataFrame:
    """(C, tau) chosen by the partial-pooling router on each outer LOPO training fold and on all train."""
    rows = []
    for p in sorted(train["date_partition"].unique()) + ["(none: all train)"]:
        m = P1Pooled().fit(visible(train[train["date_partition"] != p]))
        rows.append({"left out": p, "C": m.C_, "tau": m.tau_})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=6,
                         notes="R3 step 2: shared slopes + per-LLM deviations, relative penalty chosen inside fit()")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "pooled.csv", index=False)
    ch = chosen_per_fold(load_train())
    ch.to_csv(OUT / STEP / "chosen_per_fold.csv", index=False)
    print(t[["method", "LOPO vs gate", "FWD vs gate", "CV vs gate", "rep vs gate", "p_holm LOPO", "p_holm FWD"]].to_string())
    print(ch.to_string())
