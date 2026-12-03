"""Figures and summary tables for the P1 report (train only; reads outputs/p1/* written by the step scripts).

python experiments/p1_figures.py
Writes outputs/p1/figures/{delta_by_pdirect.png, blend_weight_curve.png} and outputs/p1/report/*.csv.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, load_train, visible  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402
from methods.plugin_expected_gain import PluginExpectedGain  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG, REP = OUT / "figures", OUT / "report"


def fig_delta_by_p(train):
    """Mean Delta by p_direct bin (95% question-clustered CI) and the shape of three scores as a function of p."""
    edges = [0, .05, .15, .3, .45, .55, .7, .85, .95, 1.0001]
    b = pd.cut(train["p_direct"], edges, right=False)
    rows = []
    for k, g in train.groupby(b, observed=True):
        m, lo, hi, _ = H.cluster_bootstrap_mean(g["delta"], g["split_group_id"])
        rows.append({"bin": str(k), "mid": g["p_direct"].mean(), "n": len(g), "delta": m, "lo": lo, "hi": hi,
                     "share_yes": g["y"].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(REP / "delta_by_pdirect.csv", index=False)
    vis = visible(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pe = PluginExpectedGain().fit(vis)
        ex = P1ExactGain(ystar_kind="platt", ystar_C=1.0).fit(vis)
    grid = np.linspace(0.01, 0.99, 99)
    probe = pd.DataFrame({"p_direct": grid, "model": "mini", "direct_uncertainty": 1 - np.abs(2 * grid - 1)})
    curves = {"uncertainty gate: 1-|2p-1|": probe["direct_uncertainty"].to_numpy(),
              "P1 plug-in gain": pe.expected_gain(probe), "P1-exact gain": ex.expected_gain(probe)}
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].errorbar(t["mid"], t["delta"], yerr=[t["delta"] - t["lo"], t["hi"] - t["delta"]], fmt="o-", capsize=3)
    ax[0].axhline(0, color="black", lw=0.8)
    for _, r in t.iterrows():
        ax[0].annotate(f"n={r.n}\nYES {r.share_yes:.0%}", (r.mid, r.hi), fontsize=7, ha="center", va="bottom")
    ax[0].set_xlabel("p_direct (bin mean)"); ax[0].set_ylabel("mean Delta = Brier_direct - Brier_routed")
    ax[0].set_title("Where routing helps (train, 95% question-clustered CI)")
    for k, v in curves.items():
        z = (v - v.mean()) / v.std()
        ax[1].plot(grid, z, label=k)
    ax[1].set_xlabel("p_direct (model = mini)"); ax[1].set_ylabel("score (standardised over the grid)")
    ax[1].set_title("Shape of the routing scores (fit on all train)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "delta_by_pdirect.png", dpi=130); plt.close(fig)


def fig_blend_curve():
    """Plot the fixed-w blend curve (method minus gate Brier, LOPO and forward, 95% CI) to a PNG.

    Reads step05/fixed_w_curve.csv; the curve is for transparency only, w is chosen inside fit().
    """
    c = pd.read_csv(OUT / "step05" / "fixed_w_curve.csv")
    c["base"] = c["method"].str.extract(r"blend_(\w+?)_w")[0]
    c["w"] = c["method"].str.extract(r"_w([\d.]+)")[0].astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, scheme in zip(axes, ["LOPO vs gate", "FWD vs gate"]):
        for base, g in c.groupby("base"):
            v = g[scheme].str.extract(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]").astype(float)
            ax.plot(g["w"], v[0], "o-", label=f"base = {base}")
            ax.fill_between(g["w"], v[1], v[2], alpha=0.12)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("blend weight w (0 = pure P1, 1 = uncertainty gate)")
        ax.set_title(scheme.replace(" vs gate", "") + ": method minus gate (95% CI)")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Brier difference (negative = better)"); axes[0].legend()
    fig.suptitle("Transparency curve (fixed w; not used for selection: w is chosen inside fit() by nested LOPO)")
    fig.tight_layout(); fig.savefig(FIG / "blend_weight_curve.png", dpi=130); plt.close(fig)


def main_table():
    """One row per key policy: LOPO / forward / CV difference vs gate, repeated CV, cost."""
    pick = {"step01": ["uncertainty_gate_policy", "ridge_delta_a10_nomarket", "p1_plugin_expected_gain",
                       "p1_plugin_gate_blend_b015", "p1_plugin_expected_gain_mkt", "p1_plugin_gate_blend_b015_mkt"],
            "step03": ["p1_exact_shift_platt", "p1_exact_shift_platt_resonly"],
            "step06": ["p1_dt_logit_C0.01", "p1_dt_gbm_help"],
            "step08": ["p1_tuned_blend_cand_full", "p1_tuned_blend_abl_inner_forward", "p1_tuned_blend_cand_full_mkt",
                       "p1_tuned_blend_cand_full_paper"]}
    rows = []
    for step, names in pick.items():
        for n in names:
            o = json.loads((OUT / step / f"{n}.json").read_text())
            f = lambda d: f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]"
            rows.append({"policy": n, "secondary": o["use_market"] or o["encoding"] != "primary",
                         "LOPO Brier": o["lopo"]["brier"], "LOPO vs gate": f(o["lopo"]["vs_uncertainty_gate"]),
                         "forward vs gate": f(o["fwd"]["vs_uncertainty_gate"]), "CV Brier": o["cv"]["brier"],
                         "CV vs gate": f(o["cv"]["vs_uncertainty_gate"]),
                         "repeated CV vs gate": f"{o['rep']['vs_gate_mean']:+.4f} ({o['rep']['vs_gate_sd']:.4f})",
                         "LOPO vs direct": f(o["lopo"]["vs_always_direct"]),
                         "agent $/row": o["lopo"]["agent_cost"], "extra $/row": o["lopo"]["extra_cost"],
                         "Brier gain per extra $": o["lopo"]["gain_per_extra_dollar"]})
    t = pd.DataFrame(rows)
    t.to_csv(REP / "main_table.csv", index=False)
    pd.set_option("display.width", 300)
    print(t.round(4).to_string())


def fig_validation_curve():
    """Validation budget curve from the saved single look (results/p1_final; no refit, no rescoring)."""
    p = ROOT / "results" / "p1_final" / "validation_budget_curve.csv"
    if not p.exists():
        return
    c = pd.read_csv(p)
    base = pd.read_csv(ROOT / "results" / "p1_final" / "validation_baselines.csv", index_col=0)
    # Primary figure: no market. The market twin goes in a separate SECONDARY figure (report Section 5.7).
    for fname, with_market in (("validation_budget_curve.png", False), ("validation_budget_curve_market_secondary.png", True)):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        g = c[c.run == "primary"]
        ax.plot(g["budget"], g["gate brier"], "s--", color="grey", label="uncertainty gate")
        ax.plot(g["budget"], g["brier"], "o-", label="P1 tuned blend (pre-registered, no market)")
        if with_market:
            m = c[c.run == "market_twin"]
            ax.plot(m["budget"], m["brier"], "^:", label="market twin (SECONDARY, uses market)")
        ax.axhline(base.loc["always_direct", "brier"], color="black", lw=0.8, label="always direct")
        ax.set_xlabel("budget: share routed per model x date_partition block"); ax.set_ylabel("validation Brier (lower = better)")
        title = "Validation (single look, 170 rows / 34 questions)" + (": SECONDARY, uses market" if with_market else ", no market")
        ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(FIG / fname, dpi=130); plt.close(fig)


def covariate_shift():
    """Feature-only comparison of p_direct between the splits (no outcomes used)."""
    tr, va, te = H.load_data(ROOT / "data")
    rows = {}
    for n, f in (("train", tr), ("validation", va), ("test", te)):
        p = f["p_direct"]
        rows[n] = {"rows": len(f), "mean p_direct": p.mean(), "share p>0.7": (p > 0.7).mean(),
                   "share 0.3<=p<=0.55": ((p >= .3) & (p <= .55)).mean(),
                   "mean direct_uncertainty": f["direct_uncertainty"].mean(), "share p in {0,1}": p.isin([0, 1]).mean()}
    pd.DataFrame(rows).T.round(3).to_csv(REP / "covariate_shift.csv")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True); REP.mkdir(parents=True, exist_ok=True)
    train = load_train()
    fig_delta_by_p(train)
    fig_blend_curve()
    main_table()
    covariate_shift()
    fig_validation_curve()
    print("figures in", FIG)
