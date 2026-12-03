"""Round 2, R1 Step 6: over- / underfitting diagnostics (train only; validation only through SAVED numbers).

python experiments/p1_step17_fit_gap.py
  -> outputs/p1/step17/fit_gap.csv           in-sample (fit and score all train) vs out-of-fold Brier per method
  -> outputs/p1/step17/train_vs_validation.csv  pre-registered method: train schemes vs the single validation look
Reads outputs/p1/step14/*.json (run p1_step14_main_table.py first) and results/p1_final/validation_final.csv
(the committed numbers of the single look; validation outcomes are not read and nothing is refit on validation).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import log_diagnostic, OUT, ROOT, load_train, visible  # noqa: E402
from experiments.p1_step14_main_table import candidates  # noqa: E402

STEP = "step17"


def in_sample(factory, train) -> dict:
    """Fit on all train and route train by the method's own scores (optimistic: the rows were seen in fit)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = factory().fit(visible(train))
        score = m.score(H.strip_outcomes(train))
    route = H.route_top_fraction(train, score)
    gate = H.route_top_fraction(train, train["direct_uncertainty"])
    return {"in-sample Brier": H.evaluate_route(train, route)["brier"],
            "in-sample vs gate": H.evaluate_route(train, route)["brier"] - H.evaluate_route(train, gate)["brier"]}


def fit_gap(train) -> pd.DataFrame:
    """Compare the in-sample Brier of every main-table method with its saved out-of-fold Brier.

    Args:
        train: training frame.

    Returns:
        DataFrame with one row per method: in-sample and CV Brier, differences against the gate, and the gap.
    """
    rows = []
    for name, factory in candidates().items():
        o = json.loads((OUT / "step14" / f"{name}.json").read_text())
        r = {"method": name, **in_sample(factory, train), "CV Brier (out of fold)": o["cv"]["brier"],
             "CV vs gate": o["cv"]["vs_uncertainty_gate"][0], "LOPO vs gate": o["lopo"]["vs_uncertainty_gate"][0],
             "forward vs gate": o["fwd"]["vs_uncertainty_gate"][0]}
        r["in-sample minus CV Brier (negative = optimistic fit)"] = r["in-sample Brier"] - r["CV Brier (out of fold)"]
        log_diagnostic(name, "step17", "in-sample", r["in-sample Brier"],
                       notes="R2 step 6 fit gap: fit on all train, route train (optimistic by design)",
                       in_sample_vs_gate=r["in-sample vs gate"], gap_vs_cv=r["in-sample minus CV Brier (negative = optimistic fit)"])
        rows.append(r)
    return pd.DataFrame(rows)


def train_vs_validation() -> pd.DataFrame:
    """Pre-registered method: the same quantities on train (out-of-fold schemes) and on the single validation look."""
    o = json.loads((OUT / "step14" / "p1_tuned_blend_exact_lopo.json").read_text())
    val = pd.read_csv(ROOT / "results" / "p1_final" / "validation_final.csv").set_index("run").loc["primary"]
    rows = []
    for label, k in (("train, grouped 5-fold CV", "cv"), ("train, LOPO", "lopo"), ("train, forward chaining", "fwd")):
        s = o[k]
        rows.append({"evaluation": label, "method Brier": s["brier"], "gate Brier": s["gate"],
                     "always-direct Brier": s["direct"], "method - gate": H.fmt_ci(*s["vs_uncertainty_gate"]),
                     "method - always direct": H.fmt_ci(*s["vs_always_direct"]), "gate - always direct": s["gate"] - s["direct"]})
    rows.append({"evaluation": "validation, single pre-registered look (saved)", "method Brier": val["brier"],
                 "gate Brier": val["uncertainty_gate brier"], "always-direct Brier": val["always_direct brier"],
                 "method - gate": val["vs_uncertainty_gate [95% CI]"], "method - always direct": val["vs_always_direct [95% CI]"],
                 "gate - always direct": val["uncertainty_gate brier"] - val["always_direct brier"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    gap, tv = fit_gap(load_train()), train_vs_validation()
    gap.to_csv(OUT / STEP / "fit_gap.csv", index=False)
    tv.to_csv(OUT / STEP / "train_vs_validation.csv", index=False)
    pd.set_option("display.width", 250)
    print(gap.round(4).to_string()); print(tv.round(4).to_string())
