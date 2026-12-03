"""Step 7: budget curves (5-50 %) and cost accounting for the main candidates (train only).

python experiments/p1_step07_budget.py
Out-of-fold scores are computed once per scheme (LOPO, forward, grouped CV) and routed at every budget.
Writes outputs/p1/step07/budget.csv and outputs/p1/figures/budget_curves.png; logs one row per
method x budget x scheme (owner zeinab).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, OWNER, load_train, hide_api_notices  # noqa: E402
from methods.p1_dt_logit import DirectLogitHelp  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402
from methods.plugin_expected_gain import PluginExpectedGain, PluginGateBlend  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402

STEP = "step07"
BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
METHODS = {
    "uncertainty_gate": UncertaintyGate,
    "p1_plugin (Step 0)": PluginExpectedGain,
    "p1_plugin_blend_b0.15 (Step 0)": PluginGateBlend,
    "p1_exact (Platt y*)": lambda: P1ExactGain(ystar_kind="platt", ystar_C=1.0),
    "p1_resolution_only": lambda: P1ExactGain(rest_weight=0.0),
    "p1_tuned_blend_exact_lopo": lambda: P1TunedBlend(base="exact", inner="lopo"),
    "p1_tuned_blend_exact_forward": lambda: P1TunedBlend(base="exact", inner="forward"),
    "p1_dt_logit_C0.01": lambda: DirectLogitHelp(C=0.01),
}
SCHEMES = {"lopo": H.cross_validate_lopo, "fwd": H.cross_validate_forward, "cv": H.cross_validate}


def oof_scores(fn, factory, train):
    """Run a harness cross-validation function and return the out-of-fold scores with the rows they belong to.

    Args:
        fn: harness cross-validation function (for example ``H.cross_validate_lopo``).
        factory: zero-argument callable that builds the method.
        train: training frame.

    Returns:
        (rows, scores): positional indices of the scored rows and their out-of-fold scores.
    """
    r = fn(factory, train, n_boot=10)
    rows = r.get("rows", np.arange(len(train)))
    return rows, r["oof_scores"]          # forward: already restricted to the scored rows


if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    train = load_train()
    records = []
    for scheme, fn in SCHEMES.items():
        for mname, fac in METHODS.items():
            rows, sc = oof_scores(fn, fac, train)
            sub = train.iloc[rows]
            for b in BUDGETS:
                res = H._oof_result(sub, sc, b, 1000, [np.nan], "budget", {"fold_seed": scheme})
                s, m = res["summary"], res["metrics"]
                extra = s["agent_cost"] - m["always_direct"]["agent_cost"]
                rec = {"scheme": scheme, "method": mname, "budget": b, "brier": s["brier"],
                       "direct": m["always_direct"]["brier"], "gate": m["uncertainty_gate"]["brier"],
                       "random": m["random_matched"]["brier"], "agent_cost": s["agent_cost"],
                       "direct_cost": m["always_direct"]["agent_cost"], "extra_cost": extra,
                       "gain_per_extra_dollar": (m["always_direct"]["brier"] - s["brier"]) / extra,
                       "route_rate": s["route_rate"]}
                for k in ("vs_uncertainty_gate", "vs_always_direct", "vs_random_matched"):
                    rec[k], rec[k + "_lo"], rec[k + "_hi"] = s[k], s[k + "_lo"], s[k + "_hi"]
                records.append(rec)
                if mname != "uncertainty_gate":
                    H.log_result(f"budget_{mname.split(' ')[0]}", OWNER, s,
                                 notes=f"{STEP} budget curve; scheme={scheme}; budget={b}; method={mname}")
    df = pd.DataFrame(records)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / STEP / "budget.csv", index=False)
    pd.set_option("display.width", 250)
    for scheme in SCHEMES:
        piv = df[df.scheme == scheme].pivot(index="method", columns="budget", values="vs_uncertainty_gate")
        print(f"\n[{scheme}] method minus gate, by budget\n", piv.round(4).to_string())
    g = df[(df.scheme == "lopo") & (df.method == "uncertainty_gate")][["budget", "brier", "direct", "agent_cost",
                                                                         "extra_cost", "gain_per_extra_dollar", "random"]]
    print("\n[lopo] gate cost table\n", g.round(5).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=False)
    show = ["uncertainty_gate", "p1_plugin (Step 0)", "p1_exact (Platt y*)", "p1_tuned_blend_exact_lopo",
            "p1_dt_logit_C0.01"]
    for ax, scheme in zip(axes, ["lopo", "fwd", "cv"]):
        d = df[df.scheme == scheme]
        for mname in show:
            dd = d[d.method == mname]
            ax.plot(dd.agent_cost, dd.brier, marker="o", label=mname)
        dd = d[d.method == "uncertainty_gate"]
        ax.plot(dd.agent_cost, dd.random, ls=":", color="grey", label="random (same budget)")
        ax.axhline(dd.direct.iloc[0], ls="--", color="black", lw=1, label="always direct")
        ax.set_title({"lopo": "LOPO", "fwd": "forward chaining", "cv": "grouped CV"}[scheme])
        ax.set_xlabel("agent cost per row (USD)")
        ax.set_ylabel("mean Brier (lower is better)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Train only, no market: Brier vs agent cost (budgets 5-50% per model x date block)")
    fig.tight_layout()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "budget_curves.png", dpi=130)
    print("saved", OUT / "figures" / "budget_curves.png")
