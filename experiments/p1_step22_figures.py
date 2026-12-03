"""Round 2, R2 Step 7: data and figures for the results section (train only; validation only from saved numbers).

python experiments/p1_step22_figures.py   (about 5 min; run p1_step17_fit_gap.py, p1_step23 and p1_step28 first)
  -> outputs/p1/step22/{budget, per_model, delta_by_p, routed_share_by_p, routing_differences,
     train_vs_validation_long}.csv
  -> outputs/p1/figures/{budget_curves_ci, per_model_forest, delta_frontier, train_vs_validation,
     learning_curve}.png   (plotting in experiments/p1_plots_results.py)
The final PNGs are copied to results/p1_figures/ (committed) by experiments/p1_reproduce.py.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments import p1_plots_results as P  # noqa: E402
from experiments.p1_common import OUT, ROOT, load_train, api_notices_hidden  # noqa: E402
from experiments.p1_stats import cluster_boot, row_brier  # noqa: E402
from methods.p1_fe_direct import FEDirect  # noqa: E402
from methods.p1_shifted_gate import P1ShiftedGate  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402
from methods.random_score import RandomScore  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402

STEP = "step22"
BUDGETS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
METHODS = {"uncertainty gate": UncertaintyGate, "pre-registered blend": lambda: P1TunedBlend(base="exact", inner="lopo"),
           "fe_logit_F0": lambda: FEDirect("logit", "F0"), "shifted gate (bagged)": lambda: P1ShiftedGate(bags=50)}
P_BINS = (0, 0.1, 0.2, 0.3, 0.45, 0.55, 0.7, 0.8, 0.9, 1.0001)


def _quiet(f, *a, **k):
    """Call ``f`` with library API notices hidden (other warnings stay visible)."""
    with api_notices_hidden():
        return f(*a, **k)


def budget_table(train) -> pd.DataFrame:
    """Method minus always-direct and minus the gate at each budget, LOPO and forward, with 95% CIs (harness)."""
    rows = []
    for label, factory in {**METHODS, "random": RandomScore}.items():
        for scheme, cv in (("lopo", H.cross_validate_lopo), ("fwd", H.cross_validate_forward)):
            for b in BUDGETS:
                s = _quiet(cv, factory, train, fraction=b, n_boot=1000)["summary"]
                rows.append({"label": label, "scheme": scheme, "budget": b,
                             **{f"{k}{e}": s[f"{k}{e}"] for k in ("vs_always_direct", "vs_uncertainty_gate")
                                for e in ("", "_lo", "_hi")}})
    return pd.DataFrame(rows)


def lopo_routes(train) -> dict:
    """Pooled LOPO routing vector of each method at the primary budget."""
    return {k: _quiet(H.cross_validate_lopo, f, train, n_boot=10)["route"] for k, f in METHODS.items()}


def per_model(train, routes) -> pd.DataFrame:
    """Method minus gate per LLM and overall (LOPO routes, 95% question-clustered CI)."""
    gate = row_brier(train, routes["uncertainty gate"])
    rows = []
    for k, r in routes.items():
        if k == "uncertainty gate":
            continue
        f = train.assign(_d=row_brier(train, r) - gate)
        for m in P.MODELS + ["all"]:
            g = f if m == "all" else f[f["model"] == m]
            est, lo, hi = cluster_boot(g, lambda x: x["_d"].mean())
            rows.append({"method": k, "model": m, "n": len(g), "est": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def frontier(train, routes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean Delta by p_direct bin (95% CI) and the share of each bin routed by the gate and the shifted gate."""
    b = pd.cut(train["p_direct"], P_BINS, right=False)
    labels = [f"{lo:.2f}-{min(hi, 1):.2f}" for lo, hi in zip(P_BINS[:-1], P_BINS[1:])]
    lab = b.cat.rename_categories(labels)
    rows, share = [], []
    for name in labels:
        g = train[lab == name]
        est, lo, hi = cluster_boot(g, lambda x: x["brier_improvement"].mean())
        rows.append({"bin": name, "n": len(g), "est": est, "lo": lo, "hi": hi})
        for m in ("uncertainty gate", "shifted gate (bagged)"):
            share.append({"bin": name, "method": m, "share": routes[m][(lab == name).to_numpy()].mean()})
    return pd.DataFrame(rows), pd.DataFrame(share)


def train_vs_validation_long() -> pd.DataFrame:
    """Long format of outputs/p1/step17/train_vs_validation.csv for the figure (parses 'est [lo, hi]').

    The grouped-CV row is labelled "harness rule" and followed by the same comparison with routing inside each
    held-out fold (outputs/p1/step28/within_fold_runs.csv, fold seed 433; Section 6 of the report).
    """
    tv = pd.read_csv(OUT / "step17" / "train_vs_validation.csv")
    w = pd.read_csv(OUT / "step28" / "within_fold_runs.csv")
    w = w[(w["method"] == "p1_tuned_blend_exact_lopo") & (w["seed"] == H.SEED)].iloc[0]
    rows = []
    for _, r in tv.iterrows():
        ev = r["evaluation"].replace(" (saved)", "").replace("grouped 5-fold CV", "grouped CV, harness rule")
        for comp in ("method - gate", "method - always direct"):
            est, lo, hi = (float(x) for x in r[comp].replace("[", "").replace("]", "").replace(",", "").split())
            rows.append({"evaluation": ev, "comparison": comp, "est": est, "lo": lo, "hi": hi})
        if "grouped" in ev:
            rows += [{"evaluation": "train, grouped CV, within folds", "comparison": "method - gate",
                      "est": w["within vs gate"], "lo": w["within lo"], "hi": w["within hi"]},
                     {"evaluation": "train, grouped CV, within folds", "comparison": "method - always direct",
                      "est": w["within vs direct"], "lo": w["within vs direct lo"], "hi": w["within vs direct hi"]}]
    return pd.DataFrame(rows)


def routing_differences(train, routes) -> pd.DataFrame:
    """Where each learned router's difference to the gate comes from, per LLM x p_direct bin (LOPO routes).

    For the rows routed by the method but not the gate (row Brier changes by -Delta) and by the gate but not the
    method (+Delta), the table gives their counts and the contribution of the bin to the mean Brier difference
    method minus gate over all 714 rows (negative = the method gains there). Bins as in experiments/p1_eda.py.
    """
    b = pd.cut(train["p_direct"], [0, .3, .45, .55, .7, 1.0001], right=False).astype(str).to_numpy()
    d, gate, n = train["brier_improvement"].to_numpy(float), routes["uncertainty gate"], len(train)
    rows = []
    for k, r in routes.items():
        if k == "uncertainty gate":
            continue
        only_m, only_g = (r == 1) & (gate == 0), (gate == 1) & (r == 0)
        for m in P.MODELS:
            for lab in sorted(set(b)):
                cell = (train["model"].to_numpy() == m) & (b == lab)
                rows.append({"method": k, "model": m, "bin": lab, "n": int(cell.sum()),
                             "method only": int((cell & only_m).sum()), "gate only": int((cell & only_g).sum()),
                             "contribution": float((-d[cell & only_m]).sum() + d[cell & only_g].sum()) / n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    train = load_train()
    out = OUT / STEP
    out.mkdir(parents=True, exist_ok=True)
    routes = lopo_routes(train)
    tabs = {"budget": budget_table(train), "per_model": per_model(train, routes),
            "train_vs_validation_long": train_vs_validation_long()}
    tabs["delta_by_p"], tabs["routed_share_by_p"] = frontier(train, routes)
    tabs["routing_differences"] = routing_differences(train, routes)
    for k, t in tabs.items():
        t.to_csv(out / f"{k}.csv", index=False)
    P.fig_budget(tabs["budget"])
    P.fig_per_model(tabs["per_model"])
    P.fig_frontier(tabs["delta_by_p"], tabs["routed_share_by_p"])
    P.fig_train_vs_validation(tabs["train_vs_validation_long"])
    P.fig_learning_curve(pd.read_csv(OUT / "step23" / "learning_curve.csv"))
    print(tabs["per_model"].round(4).to_string())
