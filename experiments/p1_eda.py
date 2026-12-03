"""Exploratory data analysis for P1 (round 2): feature inventory, distributions, target, univariate signal,
redundancy, covariate shift and categorical variables.

python experiments/p1_eda.py     -> outputs/p1/eda/*.csv and outputs/p1/figures/eda_*.png  (about 1 min, CPU)

Outcomes (y, p_routed, Delta) are read from TRAIN only. Validation and test are used only through their
pre-routing covariates (shift analysis); no validation outcome is read here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, skew
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import router_harness as H  # noqa: E402
from experiments.p1_common import hide_api_notices  # noqa: E402
from experiments import p1_plots as P  # noqa: E402
from experiments.p1_stats import boot_p, boot_reps, cluster_boot, holm, spearman  # noqa: E402
from methods._p1_features import FEATURE_SPEC, P1Features  # noqa: E402

OUT = ROOT / "outputs" / "p1" / "eda"
NOT_READ = set(H.EXCLUDED_FEATURES) | set(H.MARKET_FEATURES)      # is_augmented and the market columns
SEED = 433
NUMERIC = ["p_direct", "direct_uncertainty", "direct_agent_cost", "direct_filter_cost", "direct_prompt_tokens",
           "direct_completion_tokens", "direct_reasoning_tokens", "direct_tool_calls", "direct_llm_calls",
           "direct_response_word_count", "direct_response_char_count", "direct_response_url_count",
           "question_word_count", "question_char_count"]
TRANSFORM = {"p_direct": ("logit (clip 0.01)", lambda s: np.log(np.clip(s, .01, .99) / (1 - np.clip(s, .01, .99)))),
             "direct_agent_cost": ("log", np.log), "direct_filter_cost": ("log1p(1000 x)", lambda s: np.log1p(1000 * s)),
             "direct_prompt_tokens": ("log1p", np.log1p), "direct_completion_tokens": ("log1p", np.log1p),
             "direct_reasoning_tokens": ("log1p", np.log1p), "direct_response_word_count": ("log1p", np.log1p),
             "question_word_count": ("log1p", np.log1p)}


def _special_counts(col: str, s: pd.Series) -> str:
    """Counts of the special codes of column ``col`` (sentinels, exact zeros) as text for the inventory."""
    checks = {"p_direct": lambda: f"p=0: {(s == 0).sum()}, p=1: {(s == 1).sum()}, p=0.5: {(s == 0.5).sum()}",
              "yhat_direct": lambda: f"-1: {(s == -1).sum()}",
              "parsable_direct": lambda: f"0: {(s == 0).sum()}",
              "direct_response_word_count": lambda: f"0: {(s == 0).sum()}",
              "direct_filter_cost": lambda: f"0: {(s == 0).sum()}",
              "direct_reasoning_tokens": lambda: f"0: {(s == 0).sum()}",
              "direct_response_url_count": lambda: f">0: {(s > 0).sum()}"}
    return checks[col]() if col in checks else ""


def inventory(tr, va, te) -> pd.DataFrame:
    """One row per pre-routing / identifier column: spec from FEATURE_SPEC plus measured statistics."""
    rows = []
    for col, (typ, role, special, enc) in FEATURE_SPEC.items():
        base = {"column": col, "type": typ, "predictor role": role, "special values": special, "encoding": enc}
        if col in NOT_READ:          # excluded columns are not read at all, not even for their statistics
            rows.append({**base, "missing train/val/test": "not read", "distinct (train)": "",
                         "measured special counts (train)": "not read (excluded)"})
            continue
        rows.append({**base, "missing train/val/test": f"{tr[col].isna().sum()}/{va[col].isna().sum()}/"
                     f"{te[col].isna().sum()}", "distinct (train)": int(tr[col].nunique()),
                     "measured special counts (train)": _special_counts(col, tr[col])})
    post = [c for c in tr.columns if c not in te.columns]
    rows.append({"column": f"{len(post)} outcome / post-routing columns (y, p_routed, brier_*, delta, rescue, ...)",
                 "type": "mixed", "predictor role": "forbidden: evaluation only (not in the test file)",
                 "special values": "-", "encoding": "targets only, read in fit()", "missing train/val/test": "-",
                 "distinct (train)": "", "measured special counts (train)": ""})
    return pd.DataFrame(rows)


def distributions(tr) -> pd.DataFrame:
    """Skewness and quantiles of the numeric features, raw and after the chosen transform, overall and per model."""
    rows = []
    for col in NUMERIC:
        for model, g in [("all", tr)] + list(tr.groupby("model")):
            s = g[col].astype(float)
            name, fn = TRANSFORM.get(col, ("none", None))
            t = fn(s) if fn else s
            rows.append({"feature": col, "model": model, "n": len(s), "mean": s.mean(), "median": s.median(),
                         "p95": s.quantile(.95), "max": s.max(), "share_zero": (s == 0).mean(),
                         "skew_raw": skew(s) if s.std() > 0 else np.nan, "transform": name,
                         "skew_transformed": skew(t) if fn is not None and t.std() > 0 else np.nan,
                         "skew_transformed_nonzero": skew(t[s > 0]) if fn is not None and (s > 0).sum() > 2 else np.nan})
    return pd.DataFrame(rows)


def _ci_mean(g, col):
    """Mean of ``col`` with a 95% question-clustered bootstrap CI (500 resamples)."""
    return cluster_boot(g, lambda f: f[col].mean(), n_boot=500)


def target_side(tr) -> pd.DataFrame:
    """Delta, rescue and harm by model, source and date partition (train), with 95% clustered CIs for Delta."""
    rows = []
    for by in ("all", "model", "source", "date_partition"):
        groups = [("all", tr)] if by == "all" else list(tr.groupby(by))
        for k, g in groups:
            m, lo, hi = _ci_mean(g, "delta")
            rows.append({"by": by, "level": k, "n": len(g), "questions": g["split_group_id"].nunique(),
                         "mean_delta": m, "lo": lo, "hi": hi, "share_delta_pos": (g["delta"] > 0).mean(),
                         "share_delta_neg": (g["delta"] < 0).mean(), "rescue_rate": g["rescue"].mean(),
                         "harm_rate": g["harm"].mean(), "base_rate_y": g["y"].mean()})
    return pd.DataFrame(rows)


def headroom(tr) -> pd.DataFrame:
    """Brier at the 20% budget for always-direct, gate, random, oracle (unattainable) and always-route."""
    t = H.baselines_table(tr, include_oracle=True)
    t = t[[not i.startswith("market") for i in t.index]]          # the market gate is secondary: not shown here
    return t[["brier", "route_rate", "agent_cost"]]


def univariate(tr) -> pd.DataFrame:
    """Spearman rho of every engineered F3 feature with Delta and with 1[Delta > 0] (train).

    95% CI and two-sided p-value from the same question-clustered bootstrap; p-values Holm-adjusted over all
    2 x n_features tests. Exploratory screening, not a selection step.
    """
    X = P1Features("F3", standardize=False).fit_transform(tr)
    df = pd.concat([X, tr[["delta", "split_group_id"]].reset_index(drop=True)], axis=1)
    df["help"] = (df["delta"] > 0).astype(float)
    rows = []
    for c in X.columns:
        for target in ("delta", "help"):
            stat = lambda f, c=c, t=target: spearman(f[c], f[t])
            reps = boot_reps(df, stat, n_boot=500)
            lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) else (np.nan, np.nan)
            est = stat(df)
            rows.append({"feature": c, "target": target, "rho": est, "lo": lo, "hi": hi, "p_boot": boot_p(est, reps)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_boot"])
    return out


def delta_by_model_p(tr) -> pd.DataFrame:
    """Mean Delta (95% question-clustered CI) for every LLM x p_direct bin (train).

    Coarser bins than Figure 4 (about 140 rows per LLM): [0, 0.3), [0.3, 0.45), [0.45, 0.55), [0.55, 0.7),
    [0.7, 1]. Shows whether the routing gain near 0.5 is shared by the LLMs or carried by one of them.
    """
    edges = [0, .3, .45, .55, .7, 1.0001]
    b = pd.cut(tr["p_direct"], edges, right=False)
    rows = []
    for (model, k), g in tr.groupby([tr["model"], b], observed=True):
        m, lo, hi = _ci_mean(g, "delta") if len(g) > 1 else (g["delta"].mean(), np.nan, np.nan)
        rows.append({"model": model, "bin": str(k), "n": len(g), "mean_delta": m, "lo": lo, "hi": hi,
                     "share_delta_pos": (g["delta"] > 0).mean()})
    return pd.DataFrame(rows)


def binned_delta(tr, col, edges) -> pd.DataFrame:
    """Mean Delta (95% clustered CI) in bins of one feature (for the univariate figure)."""
    b = pd.cut(tr[col], edges, include_lowest=True)
    rows = []
    for k, g in tr.groupby(b, observed=True):
        m, lo, hi = _ci_mean(g, "delta")
        rows.append({"feature": col, "bin": str(k), "mid": g[col].mean(), "n": len(g), "mean_delta": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def redundancy(tr) -> pd.DataFrame:
    """Spearman correlation matrix of the raw numeric features (train)."""
    num = tr[NUMERIC].astype(float)
    return num.rank().corr()


def _smd(a, b):
    """Standardised mean difference of b relative to a (pooled sd); 0 if both are constant."""
    sd = np.sqrt((a.var() + b.var()) / 2)
    return (b.mean() - a.mean()) / sd if sd > 0 else 0.0


def shift_table(tr, va, te) -> pd.DataFrame:
    """Covariates only: standardised mean difference and KS statistic, train vs validation and train vs test."""
    rows = []
    feats = NUMERIC + ["model", "source"]
    for col in feats:
        if col in ("model", "source"):
            for lv in sorted(tr[col].unique()):
                a, b, c = (tr[col] == lv).astype(float), (va[col] == lv).astype(float), (te[col] == lv).astype(float)
                rows.append(_shift_row(f"{col}={lv}", a, b, c))
        else:
            rows.append(_shift_row(col, tr[col].astype(float), va[col].astype(float), te[col].astype(float)))
    return pd.DataFrame(rows)


def _shift_row(name, a, b, c):
    """Means, standardised differences and KS statistics of one feature: train vs validation and test."""
    return {"feature": name, "mean_train": a.mean(), "mean_val": b.mean(), "mean_test": c.mean(),
            "smd_val": _smd(a, b), "smd_test": _smd(a, c), "ks_val": ks_2samp(a, b).statistic,
            "ks_val_p": ks_2samp(a, b).pvalue, "ks_test": ks_2samp(a, c).statistic, "ks_test_p": ks_2samp(a, c).pvalue}


def _adv_oof(both, y, groups, make_clf):
    """Out-of-fold adversarial probabilities by question-grouped 5-fold CV, features fitted per fold."""
    oof = np.zeros(len(both))
    for a, b in GroupKFold(5).split(both, y, groups):
        fe = P1Features("F3").fit(both.iloc[a])                 # fold-safe: features fitted on the fold's rows
        oof[b] = make_clf().fit(fe.transform(both.iloc[a]), y[a]).predict_proba(fe.transform(both.iloc[b]))[:, 1]
    return oof


def adversarial_auc(tr, other, label) -> dict:
    """'Train or <other>?' classifiers on the F3 features (covariates only), question-grouped 5-fold CV.

    Logistic (C = 0.1) and shallow gradient boosting; AUC 0.5 = no detectable shift. Also lists the largest
    logistic coefficients (fit on all rows) to show which covariates move.
    """
    both = pd.concat([tr.assign(_is=0), other.assign(_is=1)], ignore_index=True)
    y, groups = both["_is"].to_numpy(), both["split_group_id"].to_numpy()
    lr = lambda: LogisticRegression(C=0.1, max_iter=5000)
    gb = lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05, random_state=SEED)
    auc_lr, auc_gb = (roc_auc_score(y, _adv_oof(both, y, groups, f)) for f in (lr, gb))
    fe = P1Features("F3").fit(both)
    coef = pd.Series(lr().fit(fe.transform(both), y).coef_[0], index=fe.feature_names_)
    top = coef.sort_values(key=np.abs, ascending=False).head(6)
    return {"comparison": f"train vs {label}", "auc": auc_lr, "auc_gbm": auc_gb, "n_train": len(tr),
            "n_other": len(other), "top_coefficients": "; ".join(f"{k} {v:+.2f}" for k, v in top.items())}


def p_bins_by_split(tr, va, te) -> pd.DataFrame:
    """Share of rows per p_direct bin in each split (the routing-relevant region is 0.3-0.7)."""
    edges = [0, .1, .2, .3, .45, .55, .7, .8, .9, 1.0001]  # same bins as Figure 4 (p1_step22_figures.P_BINS)
    out = {}
    for n, f in (("train", tr), ("validation", va), ("test", te)):
        out[n] = pd.cut(f["p_direct"], edges, right=False).value_counts(normalize=True).sort_index()
    t = pd.DataFrame(out)
    t.index = t.index.astype(str)
    return t


def categorical(tr, va, te) -> pd.DataFrame:
    """Counts of model x source and model x date_partition per split."""
    rows = []
    for n, f in (("train", tr), ("validation", va), ("test", te)):
        for (m, s), k in f.groupby(["model", "source"]).size().items():
            rows.append({"split": n, "model": m, "level_type": "source", "level": s, "rows": k})
        for (m, s), k in f.groupby(["model", "date_partition"]).size().items():
            rows.append({"split": n, "model": m, "level_type": "date_partition", "level": s, "rows": k})
    return pd.DataFrame(rows)


def main():
    """Build every EDA table, write one CSV per table and the EDA figures, and print two key tables."""
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va, te = H.load_data(ROOT / "data")
    va_x, te_x = H.strip_outcomes(va), H.strip_outcomes(te)   # covariates only (no outcomes, market, is_augmented)
    tabs = {"inventory": inventory(tr, va_x, te_x), "distributions": distributions(tr),
            "target": target_side(tr), "headroom": headroom(tr), "univariate": univariate(tr),
            "redundancy": redundancy(tr), "shift": shift_table(tr, va_x, te_x),
            "p_bins_by_split": p_bins_by_split(tr, va_x, te_x), "categorical": categorical(tr, va_x, te_x),
            "model_by_p": delta_by_model_p(tr)}
    tabs["adversarial"] = pd.DataFrame([adversarial_auc(tr, va_x, "validation"), adversarial_auc(tr, te_x, "test")])
    tabs["binned"] = pd.concat([binned_delta(tr, "direct_uncertainty", [0, .2, .4, .6, .8, 1]),
                                binned_delta(tr, "direct_completion_tokens", list(tr["direct_completion_tokens"].quantile(np.linspace(0, 1, 6)))),
                                binned_delta(tr, "direct_response_word_count", list(tr["direct_response_word_count"].quantile(np.linspace(0, 1, 6))))])
    for k, t in tabs.items():
        t.to_csv(OUT / f"{k}.csv", index=k in ("headroom", "redundancy", "p_bins_by_split"))
    P.eda_figures(tr, va_x, te_x, tabs)
    pd.set_option("display.width", 250)
    for k in ("adversarial", "headroom"):
        print(tabs[k].round(4).to_string())
    print("EDA tables in", OUT)


if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    main()
