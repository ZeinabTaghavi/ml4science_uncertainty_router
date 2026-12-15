"""Step 35: per-LLM kappa of the covariance-aware score, and a reliability check of its out-of-fold scores (train only).

python experiments/p1_step35_kappa_reliability.py   (about 1 min)

(1) kappa = E[p_routed | x, Y=1] - E[p_routed | x, Y=0] in the routed model of Eq. (3) (ridge on p_direct, LLM,
    their products and Y). Reported shared (the value used by the router), per LLM from the shift_pm fit
    (Y x LLM dummies, L2-shrunk) and per LLM from separate fits, with 95% question-clustered bootstrap CIs.
(2) Reliability: LOPO out-of-fold s_cov (fixed Platt / ridge components of Table I) against the realised mean
    routing gain Delta, per direct-forecast bin of Fig. 1. Writes outputs/p1/step35/{kappa.csv, reliability.csv,
    fig_reliability.pdf}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, load_train, hide_api_notices  # noqa: E402
from methods._p1_parts import RoutedGivenY, MODELS  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402

STEP = "step35"
BINS = [0.0, 0.30, 0.45, 0.55, 0.70, 1.0000001]
LABELS = ["[0,.3)", "[.3,.45)", "[.45,.55)", "[.55,.7)", "[.7,1]"]
N_BOOT = 1000


def kappa_of(frame: pd.DataFrame, kind: str = "shift") -> dict:
    """Fitted kappa (coefficient of Y) of the routed model; per LLM for kind 'shift_pm'."""
    r = RoutedGivenY(kind=kind).fit(frame)
    j = r.base_._X(frame).shape[1]          # Y is the first column after the RoutedMean design
    c = r.reg_.coef_
    if kind == "shift":
        return {"shared": float(c[j])}
    return {m: float(c[j] + c[j + 1 + i]) for i, m in enumerate(MODELS)}


def kappa_table(train: pd.DataFrame) -> pd.DataFrame:
    """Point estimates and question-clustered bootstrap CIs of the shared and per-LLM kappas."""
    def all_kappas(f):
        out = kappa_of(f)
        out.update({f"pm_{m}": v for m, v in kappa_of(f, "shift_pm").items()})
        for m in MODELS:
            s = f[f["model"] == m]
            out[f"sep_{m}"] = kappa_of(s)["shared"] if len(s) > 10 else np.nan
        return out

    point = all_kappas(train)
    qs = train["question_id"].unique()
    rng = np.random.default_rng(H.SEED)
    groups = {q: g for q, g in train.groupby("question_id")}
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(qs, size=len(qs), replace=True)
        boots.append(all_kappas(pd.concat([groups[q] for q in pick], ignore_index=True)))
    boots = pd.DataFrame(boots)
    rows = []
    for k, v in point.items():
        lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
        n = len(train) if k == "shared" or k.startswith("pm_") else int((train["model"] == k[4:]).sum())
        rows.append({"kappa": k, "estimate": v, "lo": lo, "hi": hi, "n_rows": n})
    return pd.DataFrame(rows)


def reliability(train: pd.DataFrame) -> pd.DataFrame:
    """LOPO out-of-fold s_cov against the realised mean Delta per direct-forecast bin."""
    res = H.cross_validate_lopo(lambda: P1ExactGain(ystar_kind="platt", ystar_C=1.0, extra=False), train,
                                n_boot=200)
    df = pd.DataFrame({"pd": train["p_direct"].to_numpy(float), "score": res["oof_scores"],
                       "delta": H.target_delta(train), "q": train["question_id"].to_numpy()})
    df["bin"] = pd.cut(df["pd"], BINS, right=False, labels=LABELS)
    rows = []
    for b, g in df.groupby("bin", observed=True):
        m, lo, hi, _ = H.cluster_bootstrap_mean(g["delta"].to_numpy(), g["q"].to_numpy(), n_boot=N_BOOT)
        rows.append({"bin": b, "n": len(g), "mean_score": g["score"].mean(), "mean_delta": m,
                     "delta_lo": lo, "delta_hi": hi})
    out = pd.DataFrame(rows)
    out.attrs["lopo_brier"] = res["metrics"]["method"]["brier"]
    out.attrs["corr"] = float(np.corrcoef(df["score"], df["delta"])[0, 1])
    out.attrs["mean_score"], out.attrs["mean_delta"] = float(df["score"].mean()), float(df["delta"].mean())
    return out


def plot(rel: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "font.family": "serif", "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif",
                         "axes.linewidth": 0.6})                      # same style as the paper figures
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    x, y = rel["mean_score"].to_numpy(), rel["mean_delta"].to_numpy()
    ax.errorbar(x, y, yerr=[y - rel["delta_lo"], rel["delta_hi"] - y], fmt="o", color="#1f77b4",
                ms=4, capsize=2, lw=1)
    offsets = {"[0,.3)": (-38, 4), "[.55,.7)": (5, -14)}     # keep the two bins near zero apart
    for xi, yi, b, n in zip(x, y, rel["bin"], rel["n"]):
        ax.annotate(f"{b} n={n}", (xi, yi), textcoords="offset points", xytext=offsets.get(b, (5, -3)), fontsize=6)
    lim = [min(x.min(), y.min()) - 0.03, max(x.max(), y.max()) + 0.04]
    ax.plot(lim, lim, ":", color="grey", lw=1)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel(r"mean out-of-fold $s_{\mathrm{cov}}$ (LOPO)")
    ax.set_ylabel(r"realised mean $\Delta$")
    fig.tight_layout(pad=0.2)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    hide_api_notices()
    train = load_train()
    out = OUT / STEP
    out.mkdir(parents=True, exist_ok=True)
    kt = kappa_table(train[train["p_routed"].notna()].reset_index(drop=True))
    kt.to_csv(out / "kappa.csv", index=False)
    print(kt.round(3).to_string(index=False))
    rel = reliability(train)
    rel.to_csv(out / "reliability.csv", index=False)
    print(rel.round(4).to_string(index=False))
    print({k: round(v, 4) for k, v in rel.attrs.items()})
    plot(rel, out / "fig_reliability.pdf")
