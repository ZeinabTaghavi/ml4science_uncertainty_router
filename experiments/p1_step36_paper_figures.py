"""Step 36: rebuild the appendix figures and Table III of the paper directly from the raw split files.

python experiments/p1_step36_paper_figures.py   (about 2 min, CPU)

Replaces the values that were transcribed from the committed PNGs. Writes, under outputs/p1/step36/:
  * model_by_p.csv + fig_eda_heatmap.pdf + tab_cells.tex : mean Delta per LLM x p_direct bin (Fig. 1, Table III)
  * target_hist.csv, target_by_llm.csv + fig_apx_target.pdf : Delta histogram and mean Delta per LLM (Fig. 4)
  * shift.csv, p_bins.csv + fig_apx_shift.pdf : covariate shift of validation / test vs train (Fig. 5)
  * per_model.csv + fig_apx_forest.pdf : router minus gate per LLM, LOPO (Fig. 6)
Outcomes are read from train only; validation and test enter through their pre-routing covariates.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments import p1_eda as E  # noqa: E402
from experiments import p1_step22_figures as F  # noqa: E402
from experiments.p1_common import OUT, ROOT, hide_api_notices  # noqa: E402

STEP = "step36"
LLMS = ["deepseek", "gemini", "mini", "nano", "sonnet"]
HEAT_BINS = ["[0,.3)", "[.3,.45)", "[.45,.55)", "[.55,.7)", "[.7,1]"]
P_BINS = [0, .1, .2, .3, .45, .55, .7, .8, .9, 1.0001]
P_LABELS = ["[0,.1)", "[.1,.2)", "[.2,.3)", "[.3,.45)", "[.45,.55)", "[.55,.7)", "[.7,.8)", "[.8,.9)", "[.9,1]"]
SHIFT_ROWS = {"source=polymarket": "source: Polymarket", "source=metaculus": "source: Metaculus",
              "source=manifold": "source: Manifold", "source=infer": "source: INFER",
              "question_word_count": "question length (words)", "p_direct": r"direct forecast $p_d$",
              "direct_uncertainty": r"direct uncertainty $u$", "model=deepseek": "LLM: deepseek"}
FOREST = [("pre-registered blend", "blend", "#D55E00", "o"),
          ("fe_logit_F0", r"logistic on $\mathbb{1}[\Delta>0]$, F0", "#009E73", "^"),
          ("shifted gate (bagged)", "shifted gate (bagged)", "#0072B2", "D")]
W = 3.45  # IEEE column width in inches
C_LOPO, C_FWD = "#D55E00", "#0072B2"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "serif", "pdf.fonttype": 42,
    "mathtext.fontset": "dejavuserif", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def heat_table(tr: pd.DataFrame) -> pd.DataFrame:
    """Mean Delta (95% clustered CI) per LLM x bin, as a full 5 x 5 grid (empty cells have n = 0)."""
    t = E.delta_by_model_p(tr)
    t["col"] = t["bin"].map(dict(zip(sorted(t["bin"].unique(), key=lambda s: float(s[1:].split(",")[0])), HEAT_BINS)))
    grid = pd.MultiIndex.from_product([LLMS, HEAT_BINS], names=["model", "col"])
    t = t.set_index(["model", "col"]).reindex(grid).reset_index()
    t["n"] = t["n"].fillna(0).astype(int)
    t["star"] = (t["n"] >= 10) & ((t["lo"] > 0) | (t["hi"] < 0))
    return t


def plot_heatmap(t: pd.DataFrame, path: Path) -> None:
    mean = t.pivot(index="model", columns="col", values="mean_delta").loc[LLMS, HEAT_BINS].to_numpy()
    n = t.pivot(index="model", columns="col", values="n").loc[LLMS, HEAT_BINS].to_numpy()
    star = t.pivot(index="model", columns="col", values="star").loc[LLMS, HEAT_BINS].to_numpy()
    fig, ax = plt.subplots(figsize=(W, 1.78))
    im = ax.imshow(np.ma.masked_invalid(mean.astype(float)), cmap="RdBu", vmin=-.17, vmax=.17, aspect="auto")
    for i in range(5):
        for j in range(5):
            if n[i, j] == 0:
                ax.text(j, i, "no rows", ha="center", va="center", fontsize=7, color="0.4")
                continue
            dark = abs(mean[i, j]) > .09
            ax.text(j, i, f"{mean[i, j]:+.3f}{'*' if star[i, j] else ''}\nn={n[i, j]}", ha="center",
                    va="center", fontsize=7, color="white" if dark else "black", linespacing=1.1)
    ax.set_xticks(range(5), HEAT_BINS)
    ax.set_yticks(range(5), LLMS)
    ax.set_xlabel(r"direct forecast $p_d$ (bin)")
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"mean $\Delta$")
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


def cells_tex(t: pd.DataFrame) -> str:
    """Body rows of Table III (one line per LLM), in the format of tables/tab_cells.tex."""
    s = lambda v, d: f"${v:+.{d}f}$".replace("+0.00$", "+0.00$")
    lines = []
    for m in LLMS:
        cells = []
        for b in HEAT_BINS:
            r = t[(t["model"] == m) & (t["col"] == b)].iloc[0]
            cells.append("no rows" if r["n"] == 0 else
                         f"{s(r['mean_delta'], 3)} [{s(r['lo'], 2)}, {s(r['hi'], 2)}] ({r['n']})")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines).replace("$+-", "$-").replace("$-0.00$", "$-0.00$")


def plot_target(tr: pd.DataFrame, by_llm: pd.DataFrame, path: Path) -> pd.DataFrame:
    d = tr["delta"].to_numpy(float)
    nz = d[d != 0]
    edges = np.linspace(nz.min(), nz.max(), 41)
    counts, _ = np.histogram(nz, edges)
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=C_FWD, lw=0)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 300)
    ax.set_xlabel(r"routing gain $\Delta$")
    ax.set_ylabel("rows")
    ax.set_title(rf"(a) $\Delta\neq0$ ({int((d == 0).sum())} rows have $\Delta=0$)")
    ax = axes[1]
    b = by_llm.set_index("level").loc[LLMS]
    x, m = np.arange(5), b["mean_delta"].to_numpy()
    ax.errorbar(x, m, yerr=[m - b["lo"], b["hi"] - m], fmt="o", color=C_FWD, ms=3.5, capsize=2, elinewidth=0.9)
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(x, [f"{l} ({k})" for l, k in zip(LLMS, b["n"])], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel(r"mean $\Delta$")
    ax.set_title("(b) per LLM (rows)")
    fig.tight_layout(pad=0.2, w_pad=0.8)
    fig.savefig(path)
    plt.close(fig)
    return pd.DataFrame({"left": edges[:-1], "right": edges[1:], "count": counts})


def plot_shift(shift: pd.DataFrame, bins: pd.DataFrame, path: Path) -> None:
    s = shift.set_index("feature").loc[list(SHIFT_ROWS)]
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), gridspec_kw=dict(height_ratios=[1.05, 1]))
    ax = axes[0]
    yy = np.arange(len(s))[::-1]
    ax.barh(yy + .2, s["smd_val"], height=.38, color=C_FWD, label="validation $-$ train")
    ax.barh(yy - .2, s["smd_test"], height=.38, color=C_LOPO, label="test $-$ train")
    ax.axvline(0, color="0.3", lw=0.6)
    for v in (-.2, .2):
        ax.axvline(v, color="0.6", lw=0.5, ls=":")
    ax.set_yticks(yy, list(SHIFT_ROWS.values()))
    ax.set_xlabel("standardised mean difference")
    ax.set_title("(a)", loc="left")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, columnspacing=1.0)
    ax = axes[1]
    x = np.arange(len(P_LABELS))
    for k, (lab, col) in enumerate([("train", "0.55"), ("validation", C_FWD), ("test", C_LOPO)]):
        ax.bar(x + (k - 1) * .27, bins[lab] / bins[lab].sum(), width=.27, color=col, label=lab, lw=0)
    ax.set_xticks(x, P_LABELS, rotation=35)
    ax.set_xlabel(r"direct forecast $p_d$ (bin)")
    ax.set_ylabel("share of rows")
    ax.set_title(r"(b) distribution of $p_d$ per split")
    ax.set_ylim(0, 0.33)
    ax.legend(frameon=False, ncol=1, loc="upper right")
    fig.tight_layout(pad=0.2, h_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def plot_forest(pm: pd.DataFrame, path: Path) -> None:
    n = pm[pm["method"] == FOREST[0][0]].set_index("model")["n"]
    order = LLMS + ["all"]
    fig, ax = plt.subplots(figsize=(W, 2.6))
    y = np.arange(len(order))[::-1].astype(float)
    ax.axhspan(-0.5, 0.5, color="0.92", lw=0, zorder=0)
    for k, (key, lab, col, mk) in enumerate(FOREST):
        g = pm[pm["method"] == key].set_index("model").loc[order]
        m = g["est"].to_numpy()
        ax.errorbar(m, y + (1 - k) * .24, xerr=[m - g["lo"], g["hi"] - m], fmt=mk, color=col, ms=3, capsize=1.5,
                    elinewidth=0.8, label=lab, zorder=3)
    ax.axvline(0, color="0.3", lw=0.6)
    ax.set_yticks(y, [f"{m} ({n[m]})" for m in order])
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.set_xlabel("router $-$ gate, mean Brier (LOPO)\n< 0: router better")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.2), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    hide_api_notices()
    out = OUT / STEP
    out.mkdir(parents=True, exist_ok=True)
    tr, va, te = H.load_data(ROOT / "data")
    va_x, te_x = H.strip_outcomes(va), H.strip_outcomes(te)

    heat = heat_table(tr)
    heat.to_csv(out / "model_by_p.csv", index=False)
    plot_heatmap(heat, out / "fig_eda_heatmap.pdf")
    (out / "tab_cells_rows.tex").write_text(cells_tex(heat) + "\n")

    target = E.target_side(tr)
    by_llm = target[target["by"] == "model"]
    by_llm.to_csv(out / "target_by_llm.csv", index=False)
    plot_target(tr, by_llm, out / "fig_apx_target.pdf").to_csv(out / "target_hist.csv", index=False)

    shift = E.shift_table(tr, va_x, te_x)
    shift.to_csv(out / "shift.csv", index=False)
    bins = pd.DataFrame({k: pd.cut(f["p_direct"], P_BINS, right=False).value_counts().sort_index().to_numpy()
                         for k, f in (("train", tr), ("validation", va_x), ("test", te_x))}, index=P_LABELS)
    bins.to_csv(out / "p_bins.csv")
    plot_shift(shift, bins, out / "fig_apx_shift.pdf")

    train = tr.copy()
    pm = F.per_model(train, F.lopo_routes(train))
    pm.to_csv(out / "per_model.csv", index=False)
    plot_forest(pm, out / "fig_apx_forest.pdf")
    print(pm.round(4).to_string(index=False))
    print("figures and tables in", out)
