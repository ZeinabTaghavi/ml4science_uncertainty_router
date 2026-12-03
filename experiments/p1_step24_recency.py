"""Round 3, R3 Step 1: recency-weighted routers against temporal drift (train only).

python experiments/p1_step24_recency.py   -> outputs/p1/step24/recency.csv, half_life_per_fold.csv   (about 8 min, 8 processes)

methods/p1_recency.py fits a router with weights 0.5 ** (age / h) over the date partitions of the training frame;
the half-life h (inf = unweighted, 8, 4, 2, 1 partitions) is chosen inside fit() by an inner forward criterion
on the last 3 training partitions. Bases: logistic on F0 and F1 and the bagged shifted gate. Each is compared with
its unweighted twin; forward chaining is the decisive scheme because drift is a forward-in-time problem.
half_life_per_fold.csv lists the half-life chosen on each outer LOPO and forward training fold.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, load_train, table, visible  # noqa: E402
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods.p1_fe_direct import FEDirect  # noqa: E402
from methods.p1_recency import P1Recency  # noqa: E402
from methods.p1_shifted_gate import P1ShiftedGate  # noqa: E402

STEP = "step24"
BASES = ("logit_F0", "logit_F1", "shifted")


def candidates() -> dict:
    """Return the recency study.

    Returns:
        Dict name -> zero-argument factory: gate and pre-registered anchors, the unweighted twins
        (fe_logit_F0, fe_logit_F1, bagged shifted gate) and one P1Recency per base in ``BASES``.
    """
    keep = ("uncertainty_gate_policy", "p1_tuned_blend_exact_lopo", "fe_logit_F0")
    anchors = {k: v for k, v in main_candidates().items() if k in keep}
    twins = {"fe_logit_F1": lambda: FEDirect("logit", "F1"), "shifted_gate_bagged50": lambda: P1ShiftedGate(bags=50)}
    rec = {f"recency_{b}": (lambda b=b: P1Recency(base=b)) for b in BASES}
    return {**anchors, **twins, **rec}


def half_life_per_fold(train) -> pd.DataFrame:
    """Half-life chosen by each recency router on every outer LOPO and forward training fold.

    Returns:
        DataFrame with columns base, scheme, held_out, half_life.
    """
    parts = sorted(train["date_partition"].unique())
    folds = [("lopo", p, train["date_partition"] != p) for p in parts]
    folds += [("forward", p, train["date_partition"] < p) for p in parts[3:]]
    rows = []
    for b in BASES:
        for scheme, p, mask in folds:
            m = P1Recency(base=b).fit(visible(train[mask]))
            rows.append({"base": b, "scheme": scheme, "held_out": p, "half_life": m.half_life_})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=8,
                         notes="R3 step 1: recency weights 0.5**(age/h), h chosen inside fit() by inner forward")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "recency.csv", index=False)
    print(t.drop(columns=["p LOPO", "p FWD"]).round(4).to_string())
    h = half_life_per_fold(load_train())
    h.to_csv(OUT / STEP / "half_life_per_fold.csv", index=False)
    print(h.pivot_table(index=["scheme", "held_out"], columns="base", values="half_life", aggfunc="first").to_string())
