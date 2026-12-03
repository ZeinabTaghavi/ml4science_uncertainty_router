"""Round 3, R3 Step 3: what is in the p_direct = 0.5 bin, and does the sentinel drive the gate? (train only)

python experiments/p1_step25_half.py   -> outputs/p1/step25/half_bin.csv, sentinel_gate.csv   (about 1 min)

The 0.45-0.55 bin of Figure 4 has the largest mean routing gain (Delta +0.157, n = 21). Most of its rows are
exactly 0.5, either because the answer could not be parsed (the sentinel, parsable_direct = 0) or because the
LLM really said 50%. half_bin.csv gives mean Delta with a question-clustered 95% CI for each kind; sentinel_gate.csv
evaluates the gate with the sentinel rows ranked last or first (methods/p1_sentinel_gate.py) under the usual
schemes, to show whether the gate's advantage depends on routing parse failures.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_many, load_train, table  # noqa: E402
from experiments.p1_stats import cluster_boot  # noqa: E402
from methods.p1_sentinel_gate import P1SentinelGate  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402
from router_harness import target_delta  # noqa: E402

STEP = "step25"


def half_bin(train) -> pd.DataFrame:
    """Mean Delta (95% question-clustered CI) for the kinds of rows near p_direct = 0.5.

    Returns:
        DataFrame with columns kind, n, mean_delta, lo, hi, models.
    """
    f = train.assign(delta=target_delta(train))
    p, parsed = f["p_direct"].to_numpy(float), f["parsable_direct"].to_numpy(float) == 1
    kinds = {"unparsed sentinel (p = 0.5)": (p == 0.5) & ~parsed, "genuine 0.5": (p == 0.5) & parsed,
             "0.45-0.55 without 0.5": (p >= 0.45) & (p < 0.55) & (p != 0.5),
             "whole 0.45-0.55 bin": (p >= 0.45) & (p < 0.55), "all rows": np.ones(len(f), bool)}
    rows = []
    for k, m in kinds.items():
        g = f[m]
        est, lo, hi = cluster_boot(g, lambda x: x["delta"].mean())
        rows.append({"kind": k, "n": int(m.sum()), "mean_delta": est, "lo": lo, "hi": hi,
                     "models": ", ".join(f"{a} {b}" for a, b in g["model"].value_counts().items())})
    return pd.DataFrame(rows)


def candidates() -> dict:
    """Gate and the two sentinel rules (no fitted parameters)."""
    return {"uncertainty_gate_policy": UncertaintyGate, "sentinel_last": lambda: P1SentinelGate("last"),
            "sentinel_first": lambda: P1SentinelGate("first")}


if __name__ == "__main__":
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    hb = half_bin(load_train())
    hb.to_csv(OUT / STEP / "half_bin.csv", index=False)
    print(hb.round(3).to_string())
    outs = evaluate_many(candidates(), step=STEP, processes=3,
                         notes="R3 step 3: gate with the unparsed 0.5 sentinel ranked last or first")
    t = table(outs)
    t.to_csv(OUT / STEP / "sentinel_gate.csv", index=False)
    print(t[["method", "LOPO vs gate", "FWD vs gate", "CV vs gate", "rep vs gate"]].to_string())
