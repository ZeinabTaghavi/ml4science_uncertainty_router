"""Pre-registered final P1 method: single validation look and test predictions.

python experiments/p1_final.py validation        # ONE call ever: final_run on validation (+ market twin, secondary)
python experiments/p1_final.py submission        # writes results/submission_p1.csv (fit on TRAIN only)

The method and its parameters are fixed here and in the Google Doc tab "Pre-registration" BEFORE the
validation look. Validation outcomes are never used to choose anything.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import router_harness as H  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402

OWNER = "zeinab"
FINAL_NAME = "p1_tuned_blend_exact_lopo"
FINAL_KW = dict(base="exact", inner="lopo")          # all other parameters at their defaults (see the class)


def final_factory():
    return P1TunedBlend(**FINAL_KW)


def market_twin_factory():
    return P1TunedBlend(**FINAL_KW, use_market=True)


def run_validation():
    train, validation, _ = H.load_data(ROOT / "data")
    out = {}
    res = H.final_run(final_factory, train, validation, final=True, name=FINAL_NAME, owner=OWNER,
                      notes="PRE-REGISTERED primary no-market P1 (see Google Doc tab Pre-registration)")
    out["primary"] = res
    res_m = H.final_run(market_twin_factory, train, validation, final=True, name=FINAL_NAME + "_mkt", owner=OWNER,
                        use_market=True, notes="SECONDARY market twin of the pre-registered method")
    out["market_twin"] = res_m
    rows = []
    for k, r in out.items():
        s, m = r["summary"], r["metrics"]
        rows.append({"run": k, "look_no": r["look_no"], "brier": s["brier"], "agent_cost": s["agent_cost"],
                     "always_direct": m["always_direct"]["brier"], "uncertainty_gate": m["uncertainty_gate"]["brier"],
                     "random_matched": m["random_matched"]["brier"], "market_gate": m["market_gate"]["brier"],
                     **{f"{d} [95% CI]": H.fmt_ci(*r["diffs"][d]) for d in r["diffs"]}})
    df = pd.DataFrame(rows)
    path = ROOT / "outputs" / "p1" / "final"
    path.mkdir(parents=True, exist_ok=True)
    df.to_csv(path / "validation_final.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.T.to_string())


def write_submission():
    train, _, test = H.load_data(ROOT / "data")
    template = pd.read_csv(ROOT / "data" / "submission_template.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = final_factory().fit(H.visible_view(train))
        vis = H.visible_view(H.strip_outcomes(test))
        score = m.score(vis)
        gain = m.base_.expected_gain(vis)              # P1-exact expected Brier improvement (predicted Delta)
    sub = pd.DataFrame({"row_id": test["row_id"], "predicted_brier_improvement": gain, "routing_score": score,
                        "route_at_primary_budget": H.route_top_fraction(test, score, H.PRIMARY_FRACTION)})
    sub = template[["row_id"]].merge(sub, on="row_id", how="left")
    assert sub["row_id"].tolist() == template["row_id"].tolist() and sub.notna().all().all()
    sub.to_csv(ROOT / "results" / "submission_p1.csv", index=False)
    print(f"wrote results/submission_p1.csv: {len(sub)} rows, routed {int(sub.route_at_primary_budget.sum())} "
          f"({sub.route_at_primary_budget.mean():.1%}); chosen w = {m.w_}; inner curve {m.inner_curve_}")


if __name__ == "__main__":
    {"validation": run_validation, "submission": write_submission}[sys.argv[1]]()
