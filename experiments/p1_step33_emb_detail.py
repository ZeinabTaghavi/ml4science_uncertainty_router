"""Round 7 (secondary, text), R7 Step 4b: per-LLM results and learning curve of the selected text router (train only).

python experiments/p1_step33_emb_detail.py   (about 3 min, 30 processes; run p1_step32_emb_eval.py first)
  -> outputs/p1/step33/per_model.csv       router minus gate and minus twin per LLM (LOPO routes, 95% clustered CI)
  -> outputs/p1/step33/learning_curve.csv  LOPO with 50%, 75% and 100% of the training questions per fold
                                           (5 subsample seeds below 100%), router minus gate and text minus twin
  -> outputs/p1/step33/k_choice.csv        number of PCA components the inner CV chooses in each LOPO training fold,
                                           with the brief's grid k in {4, 8, 16, 32} and with k = 0 (no text) allowed,
                                           for every p1_emb_logit router (diagnostic: does the inner CV want text?)
  -> outputs/p1/figures/emb_per_model_forest.png, emb_learning_curve.png

"Selected" = the stage-2 base of step 32 (the text router with the best mean of LOPO and forward difference to its
no-text twin), its blend with the gate, and their twins. The learning curve uses the selected router and its twin.
"""
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, api_notices_hidden, load_train, log_diagnostic, visible  # noqa: E402
from experiments.p1_stats import cluster_boot, row_brier  # noqa: E402
from experiments.p1_step23_learning_curve import lopo_route  # noqa: E402
from experiments.p1_step32_emb_eval import NOTES, SPEC, blend_specs, factory, specs  # noqa: E402

STEP = "step33"
SHARES = (0.5, 0.75, 1.0)
MODELS = ["deepseek", "gemini", "mini", "nano", "sonnet"]


def selected() -> tuple[str, str, str, str]:
    """(text router, its twin, blend, blend twin) of step 32."""
    t = pd.read_csv(OUT / "step32" / "emb_table.csv")
    base = t.loc[t["stage-2 base"], "router"].iloc[0]
    blend = t.loc[t["router"].str.startswith("emb_blend"), ["router", "twin"]].iloc[0]
    return base, t.loc[t["router"] == base, "twin"].iloc[0], blend["router"], blend["twin"]


def per_model(train, routes, pairs) -> pd.DataFrame:
    """Router minus reference per LLM and overall, LOPO routes, 95% question-clustered CI."""
    gate = H.route_top_fraction(train, train["direct_uncertainty"])
    rows = []
    for a, ref in pairs:
        rb = gate if ref == "gate" else routes[(ref, "lopo")]["route"]
        f = train.assign(_d=row_brier(train, routes[(a, "lopo")]["route"]) - row_brier(train, rb))
        for m in MODELS + ["all"]:
            g = f if m == "all" else f[f["model"] == m]
            est, lo, hi = cluster_boot(g, lambda x: x["_d"].mean())
            rows.append({"router": a, "reference": ref, "model": m, "n": len(g), "est": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def _lc(job) -> dict:
    """One learning-curve run (router, share, seed): pooled LOPO route with subsampled training questions."""
    name, share, seed = job
    SPEC.update(specs())
    train = load_train()
    r = lopo_route(factory(name), train, share, seed)
    return {"router": name, "share": share, "seed": seed, "route": r}


def learning_curve(train, names) -> pd.DataFrame:
    """Router minus gate and text minus twin (pooled LOPO, 95% CI) per share and seed."""
    jobs = [(n, s, k) for n in names for s in SHARES for k in (range(5) if s < 1 else [0])]
    with Pool(30) as pool:
        res = pool.map(_lc, jobs, chunksize=1)
    route = {(r["router"], r["share"], r["seed"]): r["route"] for r in res}
    gate = row_brier(train, H.route_top_fraction(train, train["direct_uncertainty"]))
    rows = []
    text, twin = names
    for (n, s, k), r in route.items():
        b = row_brier(train, r)
        est, lo, hi = cluster_boot(train.assign(_d=b - gate), lambda x: x["_d"].mean(), n_boot=500)
        row = {"router": n, "share": s, "seed": k, "brier": float(b.mean()), "vs_gate": est, "lo": lo, "hi": hi}
        if n == text:
            d = b - row_brier(train, route[(twin, s, k)])
            row.update(dict(zip(("vs_twin", "vs_twin_lo", "vs_twin_hi"),
                                cluster_boot(train.assign(_d=d), lambda x: x["_d"].mean(), n_boot=500))))
        rows.append(row)
        log_diagnostic(n, STEP, f"lopo-sub{s}-s{k}", row["brier"], (est, lo, hi),
                       notes=f"{NOTES}; learning curve: LOPO with a share of the training questions")
    return pd.DataFrame(rows)


def _k_choice(job) -> dict:
    """Inner-CV choice of k in one LOPO training fold, with and without k = 0 in the grid."""
    name, part = job
    SPEC.update(specs())
    train = load_train()
    fr = visible(train[train["date_partition"] != part])
    cls, kw, _ = SPEC[name]
    with api_notices_hidden():
        a = cls(**kw).fit(fr).chosen_["k"]
        b = cls(**dict(kw, k_grid=(0, 4, 8, 16, 32))).fit(fr).chosen_["k"]
    return {"router": name, "held-out partition": part, "k (grid 4-32)": a, "k (grid 0-32)": b}


def k_choice(train) -> pd.DataFrame:
    """k chosen by the inner CV per LOPO fold for every p1_emb_logit router, with and without k = 0 allowed."""
    names = [n for n in SPEC if n.startswith("emb_logit_")]
    jobs = [(n, p) for n in names for p in sorted(train["date_partition"].unique())]
    with Pool(48) as pool:
        return pd.DataFrame(pool.map(_k_choice, jobs, chunksize=1))


def fig_forest(t: pd.DataFrame, path) -> None:
    """Two panels: router minus gate, and text router minus its no-text twin, per LLM (LOPO, 95% CI)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    order = MODELS + ["all"]
    for ax, refkind in zip(axes, ("gate", "twin")):
        sub = t[(t["reference"] == "gate") == (refkind == "gate")]
        routers = list(dict.fromkeys(sub["router"]))
        for k, r in enumerate(routers):
            g = sub[sub["router"] == r].set_index("model").reindex(order)
            y = np.arange(len(order)) + (k - (len(routers) - 1) / 2) * 0.18
            ax.errorbar(g["est"], y, xerr=[g["est"] - g["lo"], g["hi"] - g["est"]], fmt="o", ms=3.5, capsize=2,
                        lw=1, label=r if refkind == "gate" else f"{r} - {g['reference'].iloc[0]}")
        ax.axvline(0, color="k", lw=.8)
        ax.set_title("minus the uncertainty gate" if refkind == "gate" else "text router minus its no-text twin",
                     fontsize=10)
        ax.set_xlabel("mean Brier difference (LOPO, 95% CI; < 0 = better)")
        ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    n = t.drop_duplicates("model").set_index("model")["n"].reindex(order)
    axes[0].set_yticks(range(len(order)), [f"{m} (n={int(v)})" for m, v in n.items()])
    axes[0].invert_yaxis()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_lc(t: pd.DataFrame, path) -> None:
    """Router minus gate by share of training questions (mean over subsample seeds; error bar = sd)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for n, g in t.groupby("router", sort=False):
        s = g.groupby("share")["vs_gate"].agg(["mean", "std"]).fillna(0)
        ax.errorbar(s.index * 100, s["mean"], yerr=s["std"], marker="o", capsize=3, label=n)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel("% of training questions kept per LOPO fold")
    ax.set_ylabel("minus gate, mean Brier (LOPO)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    SPEC.update(specs())
    train = load_train()
    base, twin, blend, blend_twin = selected()
    SPEC.update(blend_specs(base))
    with open(OUT / "step32" / "routes.pkl", "rb") as fh:
        routes = pickle.load(fh)
    out = OUT / STEP
    out.mkdir(parents=True, exist_ok=True)
    pm = per_model(train, routes, [(base, "gate"), (twin, "gate"), (blend, "gate"), (blend_twin, "gate"),
                                   (base, twin), (blend, blend_twin)])
    pm.to_csv(out / "per_model.csv", index=False)
    lc = learning_curve(train, [base, twin])
    lc.to_csv(out / "learning_curve.csv", index=False)
    kc = k_choice(train)
    kc.to_csv(out / "k_choice.csv", index=False)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig_forest(pm, OUT / "figures" / "emb_per_model_forest.png")
    fig_lc(lc, OUT / "figures" / "emb_learning_curve.png")
    pd.set_option("display.width", 200)
    print(pm.round(4).to_string())
    print(kc.groupby("router")[["k (grid 4-32)", "k (grid 0-32)"]].agg(lambda x: list(x)).to_string())
    print(lc.groupby(["router", "share"])[["vs_gate", "vs_twin"]].agg(["mean", "std"]).round(4).to_string())
