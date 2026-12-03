"""Plotting for the P1 report (only plotting: the numbers come from the experiment scripts' tables).

Every figure is sized for a two-column paper page (width 7.0 in) with fonts >= 8 pt, and saved as PNG (200 dpi)
under outputs/p1/figures/. The script that calls each function is named in the report caption.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "outputs" / "p1" / "figures"
MODELS = ["deepseek", "gemini", "mini", "nano", "sonnet"]
COLORS = dict(zip(MODELS, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})


def _save(fig, name):
    """Lay out ``fig`` and save it as outputs/p1/figures/<name> (200 dpi)."""
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def _box_by_model(ax, tr, values, label):
    """Box plot of ``values`` per LLM on ``ax`` (LLM colours of COLORS)."""
    data = [values[tr["model"].to_numpy() == m] for m in MODELS]
    bp = ax.boxplot(data, tick_labels=MODELS, patch_artist=True, widths=.6, flierprops=dict(markersize=2))
    for patch, m in zip(bp["boxes"], MODELS):
        patch.set_facecolor(COLORS[m]); patch.set_alpha(.6)
    ax.set_ylabel(label); ax.tick_params(axis="x", rotation=30)


def fig_distributions(tr):
    """Six panels: p_direct per model and the transformed response metadata per model."""
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.8))
    bins = np.linspace(0, 1, 21)
    for m in MODELS:
        ax[0, 0].hist(tr.loc[tr.model == m, "p_direct"], bins=bins, histtype="step", lw=1.3, color=COLORS[m], label=m)
    ax[0, 0].set_xlabel("p_direct"); ax[0, 0].set_ylabel("rows"); ax[0, 0].legend(ncol=1, fontsize=7)
    ax[0, 0].set_title("(a) direct forecast: point masses at 0, 1")
    _box_by_model(ax[0, 1], tr, np.log10(tr["direct_agent_cost"].to_numpy()), "log10 agent cost (USD)")
    ax[0, 1].set_title("(b) cost: priced per model")
    _box_by_model(ax[0, 2], tr, np.log1p(tr["direct_completion_tokens"].to_numpy()), "log1p completion tokens")
    ax[0, 2].set_title("(c) completion tokens")
    _box_by_model(ax[1, 0], tr, np.log1p(tr["direct_reasoning_tokens"].to_numpy()), "log1p reasoning tokens")
    ax[1, 0].set_title("(d) reasoning tokens: 0 = not reported")
    _box_by_model(ax[1, 1], tr, np.log1p(tr["direct_response_word_count"].to_numpy()), "log1p response words")
    ax[1, 1].set_title("(e) response length")
    share = pd.crosstab(tr["model"], tr["direct_tool_calls"], normalize="index").reindex(MODELS)
    share.plot.bar(stacked=True, ax=ax[1, 2], color=["#bbbbbb", "#80b1d3", "#08519c"], width=.7)
    ax[1, 2].set_ylabel("share of rows"); ax[1, 2].legend(title="tool calls", fontsize=7, title_fontsize=7)
    ax[1, 2].set_title("(f) tool calls: ordinal 0/1/2"); ax[1, 2].tick_params(axis="x", rotation=30); ax[1, 2].set_xlabel("")
    _save(fig, "eda_distributions.png")


def _ci_bars(ax, t, label_col, color="#4c72b0"):
    """Mean Delta with 95% CI error bars per row of ``t``; x labels show the level and n."""
    x = np.arange(len(t))
    ax.errorbar(x, t["mean_delta"], yerr=[t["mean_delta"] - t["lo"], t["hi"] - t["mean_delta"]], fmt="o",
                color=color, capsize=3)
    ax.axhline(0, color="black", lw=.8)
    labels = [f"{lv}\n(n={n})" for lv, n in zip(t[label_col].astype(str), t["n"])]
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)


def fig_target(tr, target):
    """Delta histogram, mean Delta by model and by date partition (95% question-clustered CIs)."""
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.1, 1, 1.4]))
    d = tr["delta"]
    ax[0].hist(d[d != 0], bins=40, color="#4c72b0")
    ax[0].set_yscale("log"); ax[0].set_xlabel("Delta = Brier_direct - Brier_routed"); ax[0].set_ylabel("rows (log)")
    ax[0].set_title(f"(a) Delta, train (Delta = 0: {(d == 0).sum()} rows)")
    _ci_bars(ax[1], target[target.by == "model"], "level")
    ax[1].set_ylabel("mean Delta"); ax[1].set_title("(b) by model")
    t = target[target.by == "date_partition"].copy()
    t["level"] = t["level"].str[:10]
    _ci_bars(ax[2], t, "level")
    ax[2].set_title("(c) by date partition (time)")
    _save(fig, "eda_target.png")


def fig_univariate(uni):
    """Forest plot: Spearman rho with Delta for every F3 feature (95% clustered CI; filled = Holm p < 0.05)."""
    t = uni[uni.target == "delta"].sort_values("rho").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    y = np.arange(len(t))
    sig = t["p_holm"] < 0.05
    ax.errorbar(t["rho"], y, xerr=[t["rho"] - t["lo"], t["hi"] - t["rho"]], fmt="none", ecolor="#888888", capsize=2)
    ax.scatter(t["rho"][sig], y[sig], color="#c44e52", zorder=3, label="Holm-adjusted p < 0.05")
    ax.scatter(t["rho"][~sig], y[~sig], facecolor="white", edgecolor="#4c72b0", zorder=3, label="not significant")
    ax.axvline(0, color="black", lw=.8)
    ax.set_yticks(y); ax.set_yticklabels(t["feature"], fontsize=7)
    ax.set_xlabel("Spearman rho with Delta (train, 95% question-clustered bootstrap CI)")
    ax.legend(loc="lower right")
    _save(fig, "eda_univariate.png")


def fig_redundancy(corr):
    """Spearman correlation heatmap of the raw numeric features."""
    short = {c: c.replace("direct_", "").replace("response_", "resp_").replace("question_", "q_") for c in corr.columns}
    c = corr.rename(index=short, columns=short)
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    im = ax.imshow(c.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index, fontsize=7)
    for i in range(len(c)):
        for j in range(len(c)):
            v = c.iat[i, j]
            if np.isfinite(v) and abs(v) >= .5 and i != j:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if abs(v) > .8 else "black")
    fig.colorbar(im, ax=ax, shrink=.8, label="Spearman rho (train)")
    _save(fig, "eda_redundancy.png")


def fig_shift(shift, pbins, adv):
    """(a) standardised mean difference of each covariate, validation and test vs train; (b) p_direct bins."""
    t = shift.reindex(shift["smd_test"].abs().sort_values().index)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 4.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    y = np.arange(len(t))
    ax[0].barh(y - .2, t["smd_val"], height=.4, color="#8da0cb", label="validation - train")
    ax[0].barh(y + .2, t["smd_test"], height=.4, color="#fc8d62", label="test - train")
    ax[0].set_yticks(y); ax[0].set_yticklabels(t["feature"].str.replace("direct_", ""), fontsize=6.5)
    ax[0].axvline(0, color="black", lw=.8)
    for v in (-.2, .2):
        ax[0].axvline(v, color="grey", ls=":", lw=.8)
    auc = "; ".join(f"{r.comparison}: AUC {r.auc:.2f} / {r.auc_gbm:.2f}" for r in adv.itertuples())
    ax[0].set_xlabel("standardised mean difference (covariates only)"); ax[0].legend(fontsize=7)
    ax[0].set_title(f"(a) shift per covariate; adversarial AUC (logistic / GBM)\n{auc}", fontsize=7.5)
    pbins.plot.bar(ax=ax[1], color=["#66c2a5", "#8da0cb", "#fc8d62"], width=.8)
    ax[1].set_xlabel("p_direct bin"); ax[1].set_ylabel("share of rows in the split")
    ax[1].set_title("(b) where the direct forecasts lie"); ax[1].tick_params(axis="x", rotation=60)
    _save(fig, "eda_shift.png")


def eda_figures(tr, va, te, tabs):
    """All EDA figures from the tables computed in experiments/p1_eda.py."""
    fig_distributions(tr)
    fig_target(tr, tabs["target"])
    fig_univariate(tabs["univariate"])
    fig_redundancy(tabs["redundancy"])
    fig_shift(tabs["shift"], tabs["p_bins_by_split"], tabs["adversarial"])
    fig_model_p(tabs["model_by_p"])


def fig_model_p(t):
    """Mean Delta per LLM x p_direct bin (train) as a heat map; each cell shows the mean, its 95% CI and n.

    Args:
        t: outputs/p1/eda/model_by_p.csv (model, bin, n, mean_delta, lo, hi).
    """
    bins = list(dict.fromkeys(t.sort_values("bin")["bin"]))
    v = t.pivot(index="model", columns="bin", values="mean_delta").reindex(index=MODELS, columns=bins)
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    lim = np.nanmax(np.abs(v.to_numpy()))
    im = ax.imshow(v.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for _, r in t.iterrows():
        i, j = MODELS.index(r["model"]), bins.index(r["bin"])
        ci = "" if np.isnan(r["lo"]) else f"\n[{r['lo']:+.2f}, {r['hi']:+.2f}]"
        dark = abs(r["mean_delta"]) > 0.6 * lim                       # white text on the darkest cells
        ax.text(j, i, f"{r['mean_delta']:+.3f}{ci}\nn={int(r['n'])}", ha="center", va="center", fontsize=6.5,
                color="white" if dark else "black")
    for i, j in zip(*np.where(v.isna().to_numpy())):
        ax.text(j, i, "no rows", ha="center", va="center", fontsize=6.5, color="grey")
    ax.set_xticks(range(len(bins)), [f"p_direct\n{b}" for b in bins], fontsize=7.5)
    ax.set_yticks(range(len(MODELS)), MODELS)
    fig.colorbar(im, ax=ax, label="mean Delta (> 0: routing helps)")
    _save(fig, "eda_model_p.png")


def _ci_cols(t, col):
    """Split a column of "est [lo, hi]" strings into three float arrays."""
    v = t[col].str.extract(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]").astype(float)
    return v[0].to_numpy(), v[1].to_numpy(), v[2].to_numpy()


PLACE_TITLE = {"logit": "logistic model", "gbm": "gradient boosting", "exact_ystar": "P1-exact: y* model",
               "exact_routed": "P1-exact: routed model"}


def fig_ablation(t):
    """Feature-group ablation: method minus gate (LOPO and forward, 95% CI) per feature set, one panel per place."""
    places = ["logit", "gbm", "exact_ystar", "exact_routed"]
    order = ["F0", "F0+special", "F0+meta", "F0+inter", "F0+question", "F3", "F3-special", "F3-meta", "F3-inter",
             "F3-question"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.8), sharey=True, sharex=True)
    for ax, place in zip(axes, places):
        g = t[t["place"] == place].set_index("feature set").reindex(order).reset_index()
        y = np.arange(len(g))
        for col, dy, color, lab in (("LOPO vs gate", -.17, "#4c72b0", "LOPO"), ("FWD vs gate", .17, "#dd8452", "forward")):
            m, lo, hi = _ci_cols(g, col)
            ax.errorbar(m, y + dy, xerr=[m - lo, hi - m], fmt="o", ms=3, color=color, capsize=1.5, lw=.8, label=lab)
        ax.axvline(0, color="black", lw=.8); ax.axhline(4.5, color="grey", lw=.6, ls=":")
        ax.set_title(PLACE_TITLE[place], fontsize=8.5); ax.tick_params(axis="x", labelsize=7)
    axes[0].set_yticks(np.arange(len(order))); axes[0].set_yticklabels(order, fontsize=7.5); axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=7.5, frameon=False)
    fig.supxlabel("method minus uncertainty gate, mean Brier (95% CI; negative = better)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "ablation_groups.png", dpi=200)
    plt.close(fig)
