"""Pre-registered final P1 method: single validation look and test predictions.

python experiments/p1_final.py validation        # ONE call ever: final_run on validation (+ market twin, secondary)
python experiments/p1_final.py submission        # writes results/submission_p1.csv (fit on TRAIN only)

The method and its parameters are fixed here and in the Google Doc tab "Pre-registration" BEFORE the
validation look. Validation outcomes are never used to choose anything.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import router_harness as H  # noqa: E402
from experiments.p1_common import api_notices_hidden  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402

OWNER = "zeinab"
FINAL_NAME = "p1_tuned_blend_exact_lopo"
FINAL_KW = dict(base="exact", inner="lopo")          # all other parameters at their defaults (see the class)


def final_factory():
    """Build the final pre-registered method (P1TunedBlend with ``FINAL_KW``).

    Returns:
        A new unfitted P1TunedBlend.
    """
    return P1TunedBlend(**FINAL_KW)


def market_twin_factory():
    """Build the secondary market twin of the final method (P1TunedBlend with ``FINAL_KW`` and use_market=True).

    Returns:
        A new unfitted P1TunedBlend.
    """
    return P1TunedBlend(**FINAL_KW, use_market=True)


def _threshold_on_train(train):
    """Required baseline #5: a direct-uncertainty threshold chosen on TRAIN only (route if u >= t, any rate)."""
    grid = np.round(np.arange(0.0, 1.0001, 0.02), 2)
    br = [H.evaluate_route(train, (train["direct_uncertainty"].to_numpy() >= t).astype(int))["brier"] for t in grid]
    return float(grid[int(np.argmin(br))])


FINAL_DIR = ROOT / "results" / "p1_final"            # committed: everything from the single validation look


def already_looked(log=None) -> bool:
    """True if the shared log already holds a final (validation) row for the pre-registered P1 method."""
    log = pd.read_csv(log or H.DEFAULT_LOG, dtype=str, keep_default_na=False)
    return bool(((log["stage"] == "final") & (log["owner"] == OWNER) & (log["name"] == FINAL_NAME)).any())


def run_validation():
    """The ONE validation look. Everything that will ever be reported from validation is computed here, from the
    scores of this single call, and written to results/p1_final/ (committed) and copied into the Google Doc."""
    if already_looked():
        raise RuntimeError(f"{FINAL_NAME!r} already has its single validation look in {H.DEFAULT_LOG}; it is never "
                           f"repeated (the harness guard keys on the code hash, so this script checks the name too).")
    train, validation, _ = H.load_data(ROOT / "data")
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    out["primary"] = H.final_run(final_factory, train, validation, final=True, name=FINAL_NAME, owner=OWNER,
                                 notes="PRE-REGISTERED primary no-market P1 (see Google Doc tab Pre-registration)")
    _save_scores(validation, "primary", out["primary"])
    out["market_twin"] = H.final_run(market_twin_factory, train, validation, final=True, name=FINAL_NAME + "_mkt",
                                     owner=OWNER, use_market=True,
                                     notes="SECONDARY market twin of the pre-registered method")
    _save_scores(validation, "market_twin", out["market_twin"])
    postprocess(train, validation, out, FINAL_DIR)


def _save_scores(frame, key, r, path=None):
    """Write the validation scores and routes of one method to <path>/validation_scores_<key>.csv."""
    path = path or FINAL_DIR
    pd.DataFrame({"row_id": frame["row_id"], "model": frame["model"], "score": r["scores"],
                  "route": r["route"]}).to_csv(path / f"validation_scores_{key}.csv", index=False)


def postprocess(train, validation, out, path):
    """Tables from the scores of the single look (no refit, no new scoring)."""
    rows, curve, per_model = [], [], []
    y = validation["y"].to_numpy(float)
    row_brier = lambda r: np.where(np.asarray(r) == 1, (validation["p_routed"].to_numpy() - y) ** 2,
                                   (validation["p_direct"].to_numpy() - y) ** 2)
    gate20 = H.route_top_fraction(validation, validation["direct_uncertainty"], H.PRIMARY_FRACTION)
    for k, r in out.items():
        s, m = r["summary"], r["metrics"]
        rows.append({"run": k, "look_no": r["look_no"], "brier": s["brier"], "agent_cost": s["agent_cost"],
                     "total_cost": m["method"]["total_cost"], "route_rate": s["route_rate"],
                     **{f"{ref} brier": m[ref]["brier"] for ref in ("always_direct", "uncertainty_gate", "random_matched", "market_gate")},
                     **{f"{d} [95% CI]": H.fmt_ci(*r["diffs"][d]) for d in r["diffs"]}})
        for mod in sorted(validation["model"].unique()):
            mask = (validation["model"] == mod).to_numpy()
            per_model.append({"run": k, "model": mod, "n": int(mask.sum()),
                              "method - gate": float((row_brier(r["route"])[mask] - row_brier(gate20)[mask]).mean()),
                              "method - direct": float((row_brier(r["route"])[mask] - row_brier(np.zeros(len(y)))[mask]).mean())})
        for b in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
            rt = H.route_top_fraction(validation, r["scores"], b)
            g = H.route_top_fraction(validation, validation["direct_uncertainty"], b)
            ev, eg = H.evaluate_route(validation, rt), H.evaluate_route(validation, g)
            d = H.paired_diff_ci(row_brier(rt), row_brier(g), validation["split_group_id"])
            curve.append({"run": k, "budget": b, "brier": ev["brier"], "gate brier": eg["brier"], "agent_cost": ev["agent_cost"],
                          "gate agent_cost": eg["agent_cost"], "method - gate [95% CI]": H.fmt_ci(*d)})
    t = _threshold_on_train(train)
    base = H.baselines_table(validation, include_oracle=True)
    base.loc[f"uncertainty_threshold_train (t*={t})"] = pd.Series(
        H.evaluate_route(validation, (validation["direct_uncertainty"].to_numpy() >= t).astype(int)))
    pd.DataFrame(rows).to_csv(path / "validation_final.csv", index=False)
    pd.DataFrame(curve).to_csv(path / "validation_budget_curve.csv", index=False)
    pd.DataFrame(per_model).to_csv(path / "validation_per_model.csv", index=False)
    base.to_csv(path / "validation_baselines.csv")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).T.to_string())
    print(pd.DataFrame(curve).to_string())
    print(pd.DataFrame(per_model).round(4).to_string())
    print(base.round(4).to_string())


def write_submission(check=False):
    """Fit the final method on the training data only and write the test submission file.

    The file has the expected Delta (``predicted_brier_improvement``), the ranked ``routing_score`` and the
    route flag at the primary budget for every row of the submission template.

    Args:
        check: if True, write to outputs/p1/final_check and compare with results/submission_p1.csv without
            overwriting it; if False, write results/submission_p1.csv and the chosen blend weight.
    """
    train, _, test = H.load_data(ROOT / "data")
    template = pd.read_csv(ROOT / "data" / "submission_template.csv")
    with api_notices_hidden():
        m = H._fit_method(final_factory(), train, "submission fit")             # train only, hidden columns removed
        score = H._score_method(m, test, "submission test")                     # harness checks: stateless, finite
        gain = m.base_.expected_gain(H.strip_outcomes(test))    # P1-exact expected Delta (not the ranked score)
    sub = pd.DataFrame({"row_id": test["row_id"], "predicted_brier_improvement": gain, "routing_score": score,
                        "route_at_primary_budget": H.route_top_fraction(test, score, H.PRIMARY_FRACTION)})
    sub = template[["row_id"]].merge(sub, on="row_id", how="left")
    assert sub["row_id"].tolist() == template["row_id"].tolist() and sub.notna().all().all()
    if check:   # reproduce mode: write elsewhere and compare with the committed file, never overwrite it
        chk = ROOT / "outputs" / "p1" / "final_check"
        chk.mkdir(parents=True, exist_ok=True)
        sub.to_csv(chk / "submission_p1.csv", index=False)
        ref = pd.read_csv(ROOT / "results" / "submission_p1.csv")
        same = ref["row_id"].equals(sub["row_id"]) and np.allclose(ref.iloc[:, 1:].to_numpy(float), sub.iloc[:, 1:].to_numpy(float))
        print(f"submission check: identical to results/submission_p1.csv = {same}")
        return
    sub.to_csv(ROOT / "results" / "submission_p1.csv", index=False)
    path = FINAL_DIR
    path.mkdir(parents=True, exist_ok=True)
    pd.Series({"w": m.w_, **{f"inner_brier_w{k}": v for k, v in m.inner_curve_.items()}}).to_csv(path / "submission_fit_w.csv")
    print(f"wrote results/submission_p1.csv: {len(sub)} rows, routed {int(sub.route_at_primary_budget.sum())} "
          f"({sub.route_at_primary_budget.mean():.1%}); chosen w = {m.w_}; inner curve {m.inner_curve_}")


if __name__ == "__main__":
    {"validation": run_validation, "submission": write_submission,
     "submission-check": lambda: write_submission(check=True)}[sys.argv[1]]()
