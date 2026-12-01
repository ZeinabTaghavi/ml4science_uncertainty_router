"""Shared helpers for the P3 (regime-aware) experiments.

Train only: nothing here reads validation/test outcomes. The only validation/test information used
anywhere in `experiments/p3_*` is *covariates* (market-uncertainty mix), and only in step 4.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import router_harness as H                                    # noqa: E402
from router_harness import fmt_ci                             # noqa: E402

N_BOOT = 2000                                                 # project standard (notebook 02)
SCHEMES = ["CV", "LOPO", "Forward"]


def load():
    return H.load_data(REPO / "data")


def evaluate(factory, train, n_boot=N_BOOT, seeds=range(5)):
    """The four train-only checks used by notebook 03: grouped CV, LOPO, forward chaining, repeated CV.

    P3 uses the market columns, so it is a SECONDARY analysis: every run passes ``use_market=True``.
    """
    return {"CV": H.cross_validate(factory, train, n_boot=n_boot, use_market=True),
            "LOPO": H.cross_validate_lopo(factory, train, n_boot=n_boot, use_market=True),
            "Forward": H.cross_validate_forward(factory, train, n_boot=n_boot, use_market=True),
            "Repeated": H.repeated_cv(factory, train, seeds=seeds, n_boot=200, use_market=True)}


def word(ci):
    return "better" if ci[2] < 0 else ("worse" if ci[1] > 0 else "not distinguishable")


def scheme_table(res):
    """One row per scheme: method Brier, the three yardsticks, and the two paired differences."""
    rows = []
    for s in SCHEMES:
        r = res[s]
        m = r["metrics"]
        rows.append({"scheme": s, "method": m["method"]["brier"], "always direct": m["always_direct"]["brier"],
                     "uncertainty gate": m["uncertainty_gate"]["brier"], "market gate": m["market_gate"]["brier"],
                     "method - market gate [95% CI]": fmt_ci(*r["diffs"]["vs_market_gate"]),
                     "method - unc. gate [95% CI]": fmt_ci(*r["diffs"]["vs_uncertainty_gate"]),
                     "vs market gate": word(r["diffs"]["vs_market_gate"])})
    rp = res["Repeated"]
    rows.append({"scheme": "Repeated CV (5 seeds)", "method": rp["brier_mean"],
                 "method - market gate [95% CI]": f"{rp['vs_market_mean']:+.4f} (sd {rp['vs_market_sd']:.4f} over seeds)",
                 "method - unc. gate [95% CI]": f"{rp['vs_gate_mean']:+.4f} (sd {rp['vs_gate_sd']:.4f} over seeds)",
                 "vs market gate": "(fold-seed sd only)"})
    return pd.DataFrame(rows).set_index("scheme")


def summary_line(name, res):
    ahead = sum(res[s]["diffs"]["vs_market_gate"][0] < 0 for s in SCHEMES)
    clear = [s for s in SCHEMES if res[s]["diffs"]["vs_market_gate"][2] < 0]
    return (f"[{name}] point estimate ahead of the market gate in {ahead} of 3 schemes; "
            f"CI entirely below 0 in {len(clear)} ({', '.join(clear) or 'none'}). Train only; not a project result.")


def row_brier(frame, route):
    """Per-row Brier of the final forecast under a 0/1 routing vector."""
    route = np.asarray(route).astype(bool)
    return np.where(route, frame["brier_routed"].to_numpy(), frame["brier_direct"].to_numpy())


def md_table(df, digits=4):
    """Markdown table without an extra dependency (tabulate is not installed)."""
    d = df.reset_index()
    for c in d.columns:
        d[c] = d[c].map(lambda v: f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v))
    head = "| " + " | ".join(d.columns) + " |\n|" + "|".join("---" for _ in d.columns) + "|\n"
    body = "".join("| " + " | ".join(r) + " |\n" for r in d.itertuples(index=False))
    return head + body


def regime_labels(mu):
    """The three regimes used by notebook 03 section 3f."""
    return pd.cut(mu, [-0.001, 0.1, 0.4, 1.0],
                  labels=["decisive (<0.1)", "middle (0.1-0.4)", "unsure (>=0.4)"])
