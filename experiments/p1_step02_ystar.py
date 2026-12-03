"""Step 2: does a better y* (re-calibration of p_direct) make the no-market plug-in beat the gate?

python experiments/p1_step02_ystar.py
Prints (a) out-of-fold quality of y* itself (Brier / log loss vs y, grouped CV, LOPO and forward) and
(b) the routing results of each y* variant, pure plug-in (beta=0) and blended (beta=0.15).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, evaluate_all, load_train, table, hide_api_notices  # noqa: E402
from methods._p1_parts import YStar  # noqa: E402
from methods.p1_ystar import P1YStar  # noqa: E402

STEP = "step02"
VARIANTS = {
    "platt_C1": dict(kind="platt", C=1.0),
    "platt_pm_C1": dict(kind="platt_pm", C=1.0),
    "platt_pm_C0.1": dict(kind="platt_pm", C=0.1),
    "spline_C1": dict(kind="spline", C=1.0),
    "spline_C0.1": dict(kind="spline", C=0.1),
    "spline_k4_C1": dict(kind="spline", C=1.0, n_knots=4),
    "spline_pm_C0.1": dict(kind="spline_pm", C=0.1),
    "isotonic_k100": dict(kind="isotonic", k_shrink=100.0),
    "isotonic_k25": dict(kind="isotonic", k_shrink=25.0),
    "spline_extra_C0.1": dict(kind="spline", C=0.1, extra=True),
}


def ystar_quality(train, kw):
    """Out-of-fold Brier and log loss of y* as a forecast of y (lower = better calibrated / sharper)."""
    out = {}
    parts = train["date_partition"].to_numpy()
    schemes = {"cv": H.make_folds(train),
               "lopo": [(np.where(parts != p)[0], np.where(parts == p)[0]) for p in sorted(set(parts))]}
    ps = sorted(set(parts))
    schemes["fwd"] = [(np.where(parts < p)[0], np.where(parts == p)[0]) for p in ps[3:]]
    y = train["y"].to_numpy(float)
    for sch, folds in schemes.items():
        pred = np.full(len(train), np.nan)
        for tr, va in folds:
            pred[va] = YStar(**kw).fit(train.iloc[tr]).predict(H.strip_outcomes(train.iloc[va]))
        m = np.isfinite(pred)
        p = np.clip(pred[m], 0.01, 0.99)
        raw = np.clip(train["p_direct"].to_numpy(float)[m], 0.01, 0.99)
        out[sch] = {"brier": float(np.mean((pred[m] - y[m]) ** 2)), "raw_brier": float(np.mean((train["p_direct"].to_numpy()[m] - y[m]) ** 2)),
                    "logloss": float(-np.mean(y[m] * np.log(p) + (1 - y[m]) * np.log(1 - p))),
                    "raw_logloss": float(-np.mean(y[m] * np.log(raw) + (1 - y[m]) * np.log(1 - raw)))}
    return out


if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    train = load_train()
    q = []
    for tag, kw in VARIANTS.items():
        r = ystar_quality(train, kw)
        q.append({"ystar": tag, **{f"{s} brier": r[s]["brier"] for s in r}, **{f"{s} logloss": r[s]["logloss"] for s in r}})
    raw = ystar_quality(train, VARIANTS["platt_C1"])
    q.append({"ystar": "raw p_direct", **{f"{s} brier": raw[s]["raw_brier"] for s in raw},
              **{f"{s} logloss": raw[s]["raw_logloss"] for s in raw}})
    qdf = pd.DataFrame(q)
    print(qdf.round(4).to_string())
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    qdf.to_csv(OUT / STEP / "ystar_quality.csv", index=False)
    outs = []
    for tag, kw in VARIANTS.items():
        for beta in (0.0, 0.15):
            outs.append(evaluate_all(f"p1_ystar_{tag}_b{beta}", lambda kw=kw, b=beta: P1YStar(beta=b, **kw), step=STEP,
                                     notes=f"y* variant {tag}, beta={beta}"))
    t = table(outs)
    print(t.to_string())
    t.to_csv(OUT / STEP / "routing.csv", index=False)
