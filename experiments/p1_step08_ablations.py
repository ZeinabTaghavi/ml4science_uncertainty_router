"""Step 8: ablations and robustness of the leading candidate (self-tuned blend, P1-exact base, inner LOPO).

python experiments/p1_step08_ablations.py
Ablations remove one component at a time. Leave-one-model-out (LOMO): 25 folds = held-out LLM x grouped
question fold, fit on the other 4 LLMs AND the other question folds (question-disjoint, so the harness
accepts the folds). Secondary: market twin (use_market=True) and paper encoding.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, OWNER, evaluate_all, fmt, load_train, table, hide_api_notices  # noqa: E402
from methods.p1_dt_logit import DirectLogitHelp  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402
from methods.plugin_expected_gain import PluginExpectedGain, PluginGateBlend  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402

STEP = "step08"
CAND = dict(base="exact", inner="lopo")
ABLATIONS = {
    "cand_full": dict(CAND),
    "abl_no_covariance_term (plug-in base)": dict(CAND, base="plugin"),
    "abl_no_recalibration (y*=p_direct)": dict(CAND, ystar_kind="raw"),
    "abl_resolution_only_base": dict(CAND, rest_weight=0.0),
    "abl_no_blend (w=0, P1-exact alone)": dict(CAND, fixed_w=0.0),
    "abl_no_P1 (w=1, the gate)": dict(CAND, fixed_w=1.0),
    "abl_inner_forward": dict(CAND, inner="forward"),
}


def lomo_folds(train):
    """Build leave-one-model-out folds crossed with the harness folds.

    For every model m and harness fold k, validation is the rows of model m in fold k and training is the rows of
    the other models outside fold k.

    Args:
        train: training frame.

    Returns:
        List of (train_positions, validation_positions) arrays.
    """
    base = H.make_folds(train)
    fold = np.empty(len(train), int)
    for k, (_, va) in enumerate(base):
        fold[va] = k
    model = train["model"].to_numpy()
    out = []
    for m in sorted(set(model)):
        for k in range(len(base)):
            va = np.where((model == m) & (fold == k))[0]
            tr = np.where((model != m) & (fold != k))[0]
            out.append((tr, va))
    return out


if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    outs = []
    for tag, kw in ABLATIONS.items():
        name = "p1_tuned_blend_" + tag.split(" ")[0]
        outs.append(evaluate_all(name, lambda kw=kw: P1TunedBlend(**kw), step=STEP, notes=f"ablation: {tag}"))
    outs.append(evaluate_all("p1_tuned_blend_cand_full", lambda: P1TunedBlend(**CAND, use_market=True),
                             use_market=True, step=STEP, notes="SECONDARY market twin of the candidate"))
    outs.append(evaluate_all("p1_tuned_blend_cand_full", lambda: P1TunedBlend(**CAND), encoding="paper",
                             step=STEP, notes="paper-encoding sensitivity of the candidate"))
    t = table(outs)
    print(t.to_string())
    t.to_csv(OUT / STEP / "ablations.csv", index=False)

    train = load_train()
    folds = lomo_folds(train)
    rows = []
    for name, fac in {"uncertainty_gate": UncertaintyGate, "p1_plugin (Step 0)": PluginExpectedGain,
                      "p1_plugin_blend_b0.15": PluginGateBlend,
                      "p1_exact (Platt y*)": lambda: P1ExactGain(ystar_kind="platt", ystar_C=1.0),
                      "candidate (tuned blend)": lambda: P1TunedBlend(**CAND),
                      "p1_dt_logit_C0.01": lambda: DirectLogitHelp(C=0.01)}.items():
        r = H.cross_validate(fac, train, folds=folds)
        if name != "uncertainty_gate":
            H.log_result("lomo_" + name.split(" ")[0], OWNER, r["summary"], notes=f"{STEP} leave-one-model-out x question folds (25 folds)")
        by_model = {}
        route, gate = r["route"], H.route_top_fraction(train, train["direct_uncertainty"])
        y = train["y"].to_numpy()
        lb = lambda rt: np.where(rt == 1, (train["p_routed"] - y) ** 2, (train["p_direct"] - y) ** 2)
        for m in sorted(train["model"].unique()):
            mask = (train["model"] == m).to_numpy()
            by_model[m] = float((lb(route)[mask] - lb(gate)[mask]).mean())
        rows.append({"method": name, "LOMO Brier": r["summary"]["brier"], "vs gate": fmt(r["diffs"]["vs_uncertainty_gate"]),
                     "vs direct": fmt(r["diffs"]["vs_always_direct"]), **{f"{m} vs gate": v for m, v in by_model.items()}})
    lomo = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(lomo.round(4).to_string())
    lomo.to_csv(OUT / STEP / "lomo.csv", index=False)
