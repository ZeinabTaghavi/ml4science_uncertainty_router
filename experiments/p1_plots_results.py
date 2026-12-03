"""Result figures of the P1 report (round 2): budget curves with CI bands, per-model forest plot, Delta vs
p_direct frontier, train vs validation, learning curve. Plotting only; the numbers come from the step tables.

Same conventions as experiments/p1_plots.py (7.0 in wide, fonts >= 8 pt, 200 dpi, outputs/p1/figures/).
Called by experiments/p1_step22_figures.py; each caption in the report names that script and the source table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.p1_plots import FIG, MODELS, _save, plt

STYLE = {"uncertainty gate": ("#555555", "s"), "pre-registered blend": ("#d95f02", "o"),
         "fe_logit_F0": ("#1b9e77", "^"), "shifted gate (bagged)": ("#7570b3", "D"), "random": ("#bbbbbb", "v"),
         "fe_gbm_F1": ("#e7298a", "P")}
# Readable legend labels for the method keys used in the CSVs.
LABEL = {"fe_logit_F0": "logistic model on F0", "fe_gbm_F1": "gradient boosting on F1",
         "shifted gate (bagged)": "shifted gate (bagged)", "pre-registered blend": "pre-registered blend",
         "uncertainty gate": "uncertainty gate", "random": "random (same budget)"}


def _budget_panel(ax, g, col, band_only=None):
    """Lines of ``col`` by budget per method; CI as a band (``band_only`` methods) or as dodged error bars."""
    labels = list(dict.fromkeys(g["label"]))
    for k, label in enumerate(labels):
        h = g[g["label"] == label].sort_values("budget")
        c, mk = STYLE[label]
        x = 100 * h["budget"].to_numpy()
        if band_only is None:
            x = x + (k - (len(labels) - 1) / 2) * 0.9
            ax.errorbar(x, h[col], yerr=[h[col] - h[col + "_lo"], h[col + "_hi"] - h[col]], fmt=mk + "-", ms=3.5,
                        color=c, capsize=1.5, lw=1, label=LABEL.get(label, label))
        else:
            ax.plot(x, h[col], marker=mk, ms=3.5, color=c, label=LABEL.get(label, label))
            if label in band_only:
                ax.fill_between(x, h[col + "_lo"], h[col + "_hi"], color=c, alpha=.18)
    ax.axhline(0, color="k", lw=.8)


def fig_budget(b: pd.DataFrame) -> None:
    """Two rows x two schemes. Top: Brier minus always direct (95% CI band for the gate). Bottom: method minus
    gate with dodged 95% CI error bars.

    Args:
        b: outputs/p1/step22/budget.csv (label, scheme, budget, vs_always_direct(_lo/_hi),
            vs_uncertainty_gate(_lo/_hi)).
    """
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), sharex=True, sharey="row")
    for j, (scheme, title) in enumerate((("lopo", "Leave one date partition out"), ("fwd", "Forward chaining"))):
        g = b[b["scheme"] == scheme]
        _budget_panel(axes[0, j], g, "vs_always_direct", band_only=("uncertainty gate",))
        _budget_panel(axes[1, j], g[~g["label"].isin(["uncertainty gate", "random"])], "vs_uncertainty_gate")
        axes[0, j].set_title(title)
        axes[1, j].set_xlabel("routed share per model x date block (%)")
    axes[0, 0].set_ylabel("Brier minus always direct\n(negative = routing helps)")
    axes[1, 0].set_ylabel("method minus gate\n(negative = better than gate)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False)   # two rows: no label is cut at the edges
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "budget_curves_ci.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_per_model(t: pd.DataFrame) -> None:
    """Forest plot: method minus gate per LLM (LOPO, 95% question-clustered CI), one marker per method.

    Args:
        t: outputs/p1/step22/per_model.csv (columns method, model, n, est, lo, hi).
    """
    methods = list(dict.fromkeys(t["method"]))
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for k, m in enumerate(methods):
        g = t[t["method"] == m].set_index("model").reindex(MODELS + ["all"])
        y = np.arange(len(g)) + (k - (len(methods) - 1) / 2) * 0.22
        c, mk = STYLE[m]
        ax.errorbar(g["est"], y, xerr=[g["est"] - g["lo"], g["hi"] - g["est"]], fmt=mk, ms=4, color=c, capsize=2,
                    lw=1, label=LABEL.get(m, m))
    n = t.drop_duplicates("model").set_index("model")["n"].reindex(MODELS + ["all"])
    ax.set_yticks(range(len(n)), [f"{m} (n={int(v)})" for m, v in n.items()])
    ax.invert_yaxis(); ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("method minus uncertainty gate, mean Brier (LOPO, 95% CI; negative = better)")
    ax.legend(loc="lower right", frameon=False)
    _save(fig, "per_model_forest.png")


def fig_frontier(bins: pd.DataFrame, share: pd.DataFrame) -> None:
    """Left: mean Delta by p_direct bin (95% CI, n). Right: share of rows routed per bin by the gate and the
    shifted gate (LOPO out-of-fold routes).

    Args:
        bins: outputs/p1/step22/delta_by_p.csv (bin, n, est, lo, hi).
        share: outputs/p1/step22/routed_share_by_p.csv (bin, method, share).
    """
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    x = np.arange(len(bins))
    a.errorbar(x, bins["est"], yerr=[bins["est"] - bins["lo"], bins["hi"] - bins["est"]], fmt="o", color="#333333",
               capsize=2, ms=4)
    a.axhline(0, color="k", lw=.8)
    a.set_ylabel("mean Delta, Brier direct minus\nBrier routed (> 0: routing helps)")
    a.set_xticks(x, bins["bin"], rotation=45, fontsize=7)
    for xi, top, n in zip(x, bins["hi"], bins["n"]):
        a.annotate(f"n={n}", (xi, top), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6.5)
    a.set_ylim(min(bins["lo"].min(), 0) - 0.02, bins["hi"].max() + 0.05)  # room for the n labels
    for k, (m, g) in enumerate(share.groupby("method", sort=False)):
        c, _ = STYLE[m]
        b.bar(x + (k - .5) * 0.38, 100 * g["share"].to_numpy(), width=.38, color=c, label=LABEL.get(m, m))
    b.set_ylabel("rows routed (%)"); b.set_ylim(0, 135)
    b.legend(frameon=False, loc="upper center", ncol=2, fontsize=7)  # above the 100% bars
    b.set_xticks(x, bins["bin"], rotation=45, fontsize=7)
    a.set_xlabel("p_direct bin"); b.set_xlabel("p_direct bin")
    _save(fig, "delta_frontier.png")


def fig_train_vs_validation(tv: pd.DataFrame) -> None:
    """Pre-registered method minus gate and minus always-direct in each train scheme and on validation (95% CI).

    Args:
        tv: rows (evaluation, comparison, est, lo, hi) built from outputs/p1/step17/train_vs_validation.csv.
    """
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    evals = list(dict.fromkeys(tv["evaluation"]))
    for k, (comp, c) in enumerate((("method - gate", "#d95f02"), ("method - always direct", "#1b9e77"))):
        g = tv[tv["comparison"] == comp].set_index("evaluation").reindex(evals)
        y = np.arange(len(evals)) + (k - .5) * 0.25
        ax.errorbar(g["est"], y, xerr=[g["est"] - g["lo"], g["hi"] - g["est"]], fmt="o", color=c, capsize=2,
                    ms=4, label=comp.replace("method", "pre-registered blend"))
    ax.set_yticks(range(len(evals)), evals); ax.invert_yaxis(); ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("difference in mean Brier (95% CI; negative = blend better)")
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(FIG / "train_vs_validation.png", dpi=200)
    plt.close(fig)


def fig_learning_curve(lc: pd.DataFrame) -> None:
    """Method minus gate (LOPO) against the share of training questions kept.

    Shares below 100%: mean and range (band) over 5 subsamples. 100%: the single run with its 95%
    question-clustered bootstrap CI (error bar), so the band does not suggest certainty where there is one run.

    Args:
        lc: outputs/p1/step23/learning_curve.csv (method, share, seed, vs_gate, lo, hi).
    """
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    for k, (m, g) in enumerate(lc.groupby("method", sort=False)):
        s = g.groupby("share")["vs_gate"].agg(["mean", "min", "max"])
        c, mk = STYLE[m]
        ax.plot(100 * s.index, s["mean"], marker=mk, color=c, label=LABEL.get(m, m), ms=4)
        sub = s[s.index < 1]
        ax.fill_between(100 * sub.index, sub["min"], sub["max"], color=c, alpha=.15)
        full = g[g["share"] >= 1].iloc[0]
        x = 100 + (k - 1.5) * 1.2  # dodge the error bars
        ax.errorbar([x], [full["vs_gate"]], yerr=[[full["vs_gate"] - full["lo"]], [full["hi"] - full["vs_gate"]]],
                    color=c, capsize=2, lw=1)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("share of training questions kept in each LOPO training fold (%); at 100%: one run, 95% CI")
    ax.set_ylabel("method minus gate\n(LOPO mean Brier)")
    ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)  # above the axes
    _save(fig, "learning_curve.png")
