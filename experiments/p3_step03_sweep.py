"""P3 step 3: knob sweep for the regime family, selected by forward chaining (tutorial item 1).

The tutorial lists five things to try for P3; this step covers the knob part of items 1 and 3:

* ``RegimeRidge``: where the smooth switch starts/ends (``lo``/``hi``), ridge ``alpha``, and a no-model-dummies twin.
* ``RegimeGated``: ridge ``alpha``, soft weight vs hard switch at several thresholds.
* new variants: ``RegimeQuad`` (continuous mu^2 basis), ``RegimeThree`` (three regimes), ``RegimePos`` (sign constraints).

Selection rule, fixed before looking at the numbers: rank by **forward-chaining Brier** (the time-aware
scheme), because P3's claim is about robustness to later periods, not about plain CV. CV and repeated CV are
printed next to it as checks; the market gate is the reference everywhere.

Cheap settings on purpose (n_boot=200, 3 fold seeds): this is a screen, not a report. The finalists are
re-run with the full 4-scheme protocol in step 4.

Run:  python experiments/p3_step03_sweep.py
"""
import warnings

warnings.filterwarnings("ignore")

import pandas as pd

from p3_common import load, md_table                      # noqa: E402
from methods import METHODS                               # noqa: E402
import router_harness as H                                # noqa: E402

OWNER = "christine"


def cheap(factory, train, n_boot=200, seeds=range(3)):
    cv = H.cross_validate(factory, train, n_boot=n_boot, use_market=True)
    fw = H.cross_validate_forward(factory, train, n_boot=n_boot, use_market=True)
    rp = H.repeated_cv(factory, train, seeds=seeds, n_boot=100, use_market=True)
    return {"cv": cv, "fw": fw, "rp": rp}


def configs():
    """(label, zero-argument factory). Knobs are inside the label so the table is self-explanatory."""
    rr, rg = METHODS["regime_ridge"], METHODS["regime_gated"]
    out = []
    for a in (0.1, 0.3, 1.0, 3.0):
        out.append((f"regime_gated soft a={a}", lambda a=a: rg(alpha=a, soft=True)))
    for t in (0.2, 0.3, 0.4):
        out.append((f"regime_gated hard t={t}", lambda t=t: rg(alpha=1.0, soft=False, threshold=t)))
    for lo, hi in ((0.05, 0.20), (0.10, 0.30), (0.15, 0.45), (0.20, 0.50)):
        out.append((f"regime_ridge lo={lo} hi={hi}", lambda lo=lo, hi=hi: rr(alpha=10.0, lo=lo, hi=hi)))
    for a in (1.0, 100.0):
        out.append((f"regime_ridge a={a}", lambda a=a: rr(alpha=a)))
    out.append(("regime_ridge no model dummies", lambda: rr(alpha=10.0, with_model=False)))
    for a in (0.1, 1.0, 10.0):
        out.append((f"regime_quad a={a}", lambda a=a: METHODS["regime_quad"](alpha=a)))
    for a in (1.0, 10.0):
        out.append((f"regime_three a={a}", lambda a=a: METHODS["regime_three"](alpha=a)))
    for a in (1.0, 10.0):
        out.append((f"regime_pos a={a}", lambda a=a: METHODS["regime_pos"](alpha=a)))
    return out


def main():
    train, _, _ = load()
    rows, logs = [], []
    for label, factory in configs():
        r = cheap(factory, train)
        rows.append({"config": label,
                     "CV": r["cv"]["metrics"]["method"]["brier"],
                     "CV - gate": r["cv"]["diffs"]["vs_market_gate"][0],
                     "forward": r["fw"]["metrics"]["method"]["brier"],
                     "forward - gate": r["fw"]["diffs"]["vs_market_gate"][0],
                     "rep. CV": r["rp"]["brier_mean"],
                     "rep. CV - gate": r["rp"]["vs_market_mean"]})
        logs.append((label, r["cv"]))
    tbl = pd.DataFrame(rows).set_index("config").sort_values("forward")
    print("### Knob screen (cheap: n_boot=200, 3 fold seeds); sorted by forward-chaining Brier\n")
    print(md_table(tbl))
    print("\nmarket gate, same cheap settings (reference):")
    ref = cheap(lambda: METHODS["uncertainty_gate"](), train)
    print(f"  CV {ref['cv']['metrics']['market_gate']['brier']:.4f}   "
          f"forward {ref['fw']['metrics']['market_gate']['brier']:.4f}")

    for label, cv in logs:
        H.log_result(f"p3_sweep_{label.replace(' ', '_').replace('=', '')}", OWNER, cv["summary"],
                     notes=f"P3 knob screen, cheap evaluation (n_boot=200), forward-chaining selection; {label}")


if __name__ == "__main__":
    main()
