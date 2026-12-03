"""Round 2, R1 Step 5: hyperparameter table and convergence checks for every reported method (train only).

python experiments/p1_step16_hparams.py
  -> outputs/p1/step16/hyperparameters.csv   every hyperparameter: range, search procedure, criterion, chosen value
  -> outputs/p1/step16/chosen_per_fold.csv   value chosen inside fit() on each LOPO training fold and on all train
  -> outputs/p1/step16/convergence.csv       iterations used vs the cap and ConvergenceWarnings, per method and fold
About 15 min (one process, 126 fits; the GBM grid dominates).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import log_diagnostic, OUT, load_train, visible  # noqa: E402
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods._p1_fe_parts import ALPHA_GRID, C_GRID  # noqa: E402
from methods.p1_fe_direct import GBM_GRID, FEDirect  # noqa: E402
from methods.p1_fe_exact import P1ExactFE  # noqa: E402

STEP = "step16"
INNER = "inner question-grouped 5-fold CV inside fit() (training fold only)"
OUTER = "outer train-only comparison (LOPO + forward vs gate), committed step script"
APRIORI = "fixed a priori (not tuned)"
# method, hyperparameter, search range, procedure, criterion, chosen value (inner-CV values: see chosen_per_fold.csv)
SPEC = [
    ("p1_tuned_blend_exact_lopo (pre-registered)", "blend weight w", "{0, 0.1, ..., 1}", "nested leave-one-partition-out inside fit()",
     "inner Brier at the 20% block budget; ties -> larger w", "0.7 on all train"),
    ("p1_tuned_blend_exact_lopo (pre-registered)", "base model / inner scheme", "{plug-in, exact} x {forward, LOPO}",
     OUTER + " (experiments/p1_step05_tuned_blend.py, Step 5)", "LOPO and forward vs gate", "exact, LOPO"),
    ("P1-exact components (all P1-exact variants)", "y* kind and C", "{platt, platt_pm, spline, spline_pm, isotonic} x C in {0.1, 1}",
     OUTER + " (experiments/p1_step02_ystar.py, Step 2)", "routing Brier vs gate; calibration", "platt, C = 1"),
    ("P1-exact components", "routed model", "{shift, shift_pm, separate} x var {per_y, per_y_model, hetero}",
     OUTER + " (experiments/p1_step03_exact.py, p1_step04_variance.py)", "LOPO and forward vs gate", "shift, per_y"),
    ("P1-exact components", "ridge alpha of the routed model", "1.0", APRIORI, "-", "1.0"),
    ("p1_plugin_gate_blend_b015", "beta", "0.15", APRIORI + " (Step 0 default; Step 5 replaces it by the tuned w)", "-", "0.15"),
    ("p1_plugin_expected_gain / gate blend", "y* C, ridge alpha", "C = 1, alpha = 1", APRIORI + " (Step 0 defaults)", "-", "1, 1"),
    ("ridge_delta_a10_nomarket_datacard", "alpha", "10", APRIORI + " (notebook 01 reference ridge)", "-", "10"),
    ("p1_dt_logit_C0.01_datacard", "C", "{0.01, 0.1}", OUTER + " (experiments/p1_step06_direct_baselines.py)", "LOPO and forward vs gate", "0.01"),
    ("p1_dt_gbm_help_datacard", "depth, learning rate, iterations, l2, min leaf", "2, 0.05, 150, 1.0, 20", APRIORI, "-", "as listed"),
    ("fe_logit_F* (FEDirect logit)", "C", "{0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}", INNER, "log loss of 1[Delta > 0]", "per fold"),
    ("fe_ridge_F* (FEDirect ridge)", "alpha", "{0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000}", INNER, "squared error of Delta", "per fold"),
    ("fe_gbm_F* (FEDirect gbm)", "max_depth x max_iter", "{1, 2, 3} x {10, 25, 50, 100, 200, 400}", INNER, "log loss of 1[Delta > 0]", "per fold"),
    ("fe_gbm_F*", "learning rate, l2, min leaf", "0.05, 1.0, 20", APRIORI, "-", "as listed"),
    ("fe_exact_F* (P1ExactFE)", "y* C; routed alpha", "C grid as fe_logit; alpha grid as fe_ridge", INNER,
     "log loss of y; squared error of p_routed", "per fold"),
    ("feature builder (methods/_p1_features.py)", "logit clip, z clip, text SVD dims, TF-IDF min_df",
     "0.01, +-5, 20, 3", APRIORI, "-", "as listed"),
    ("evaluation", "budget, folds, bootstrap", "20% per block; 5 folds; 1,000 replicates; seed 433", APRIORI + " (harness)", "-", "as listed"),
]
INNER_METHODS = {"fe_logit_F0": lambda: FEDirect("logit", "F0"), "fe_logit_F1": lambda: FEDirect("logit", "F1"),
                 "fe_ridge_F0": lambda: FEDirect("ridge", "F0"), "fe_gbm_F1": lambda: FEDirect("gbm", "F1"),
                 "fe_exact_F0": lambda: P1ExactFE("F0", "F0")}


def chosen(m) -> dict:
    """Hyperparameters a fitted method chose inside fit()."""
    if hasattr(m, "chosen_"):
        return dict(m.chosen_)
    if hasattr(m, "ys_") and hasattr(m.ys_, "C_"):
        return {"ystar_C": m.ys_.C_, "routed_alpha": m.rg_.alpha_, "n_iter": m.ys_.n_iter_}
    if hasattr(m, "w_"):
        return {"w": m.w_}
    return {}


def at_edge(row) -> bool:
    """True if any value chosen by inner CV sits at an open end of its search grid (then the grid should be wider).

    max_depth = 1 (stumps, an additive model) is the natural lower bound, so only its upper end counts.
    """
    grids = {"C": C_GRID, "ystar_C": C_GRID, "alpha": ALPHA_GRID, "routed_alpha": ALPHA_GRID,
             "max_iter": sorted({i for _, i in GBM_GRID})}
    edge = any(pd.notna(row.get(k)) and row[k] in (min(g), max(g)) for k, g in grids.items())
    return edge or (pd.notna(row.get("max_depth")) and row["max_depth"] == max(d for d, _ in GBM_GRID))


def _lopo_frames(train):
    """The eight LOPO training frames (labelled by the held-out partition) plus all train."""
    parts = sorted(train["date_partition"].unique())
    return [(p, train[train["date_partition"] != p]) for p in parts] + [("all train", train)]


def fit_and_record(name, factory, train):
    """Fit on every LOPO training fold and on all train; record chosen values, iterations and warnings."""
    rows = []
    for fold, frame in _lopo_frames(train):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = factory().fit(visible(frame))
        conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        rows.append({"method": name, "fit on": f"train without {fold}" if fold != "all train" else fold,
                     **chosen(m), "convergence_warnings": conv})
    return rows


def main():
    """Write the hyperparameter table, the values chosen per fold and convergence counts to outputs/p1/step16."""
    train = load_train()
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(SPEC, columns=["method", "hyperparameter", "search range", "procedure", "criterion", "chosen"]).to_csv(
        OUT / STEP / "hyperparameters.csv", index=False)
    per_fold = [r for k, f in INNER_METHODS.items() for r in fit_and_record(k, f, train)]
    pf = pd.DataFrame(per_fold)
    pf["at grid edge"] = pf.apply(at_edge, axis=1)
    pf.to_csv(OUT / STEP / "chosen_per_fold.csv", index=False)
    conv = [r for k, f in {**main_candidates(), **INNER_METHODS}.items() for r in fit_and_record(k, f, train)]
    c = pd.DataFrame(conv).groupby("method").agg(fits=("fit on", "size"), convergence_warnings=("convergence_warnings", "sum"))
    c.to_csv(OUT / STEP / "convergence.csv")
    for name, g in pf.groupby("method"):
        log_diagnostic(name, "step16", "hparams", notes="R1 step 5: values chosen inside fit() per LOPO fold and on all train",
                       fits=len(g), at_grid_edge=int(g["at grid edge"].sum()),
                       chosen_all_train=g[g["fit on"] == "all train"].drop(columns=["method", "fit on"]).iloc[0].to_dict())
    for name, r in c.iterrows():
        log_diagnostic(name, "step16", "convergence", notes="R1 step 5: ConvergenceWarnings over all fits",
                       fits=int(r["fits"]), convergence_warnings=int(r["convergence_warnings"]))
    pd.set_option("display.width", 250)
    print(pf.to_string()); print(c.to_string())


if __name__ == "__main__":
    main()
