"""P3 step 5: the two finalists under the full 4-scheme protocol, plus the two tutorial baselines.

Finalists fixed by the pre-declared rule of step 3 (forward-chaining Brier):
* ``regime_switch`` alpha=10, lo=0.15, hi=0.45 -- best forward chaining of the whole sweep, 2 coefficients.
* ``regime_pos``    alpha=1                     -- best CV and repeated CV, sign-constrained, 4 coefficients.

Full protocol: grouped CV, leave-one-period-out, forward chaining (n_boot=2000 each) and repeated CV over
5 fold seeds. Every difference is method minus reference (negative = better). CV rows are appended to
results/experiments.csv.

Run:  python experiments/p3_step05_finalists.py
"""
import warnings

warnings.filterwarnings("ignore")

from p3_common import N_BOOT, evaluate, load, md_table, scheme_table, summary_line   # noqa: E402
from methods import METHODS                                                         # noqa: E402
import router_harness as H                                                          # noqa: E402

OWNER = "christine"
FINALISTS = {
    "regime_switch (a=10, lo=.15, hi=.45)": lambda: METHODS["regime_switch"](alpha=10.0, lo=0.15, hi=0.45),
    "regime_pos (a=1)": lambda: METHODS["regime_pos"](alpha=1.0),
    "regime_gated (tutorial P3b, a=1)": lambda: METHODS["regime_gated"](alpha=1.0),
    "regime_ridge (tutorial P3a, a=10)": lambda: METHODS["regime_ridge"](alpha=10.0),
}


def main():
    train, _, _ = load()
    for label, factory in FINALISTS.items():
        res = evaluate(factory, train)
        print(f"\n### {label}\n")
        print(md_table(scheme_table(res)))
        print(summary_line(label, res))
        for s in ("CV", "LOPO", "Forward"):
            r = res[s]
            print(f"- {s}: Brier {r['metrics']['method']['brier']:.4f}; "
                  f"vs always direct {H.fmt_ci(*r['diffs']['vs_always_direct'])}; "
                  f"vs uncertainty gate {H.fmt_ci(*r['diffs']['vs_uncertainty_gate'])}; "
                  f"vs market gate {H.fmt_ci(*r['diffs']['vs_market_gate'])}")
        rp = res["Repeated"]
        print(f"- Repeated CV (5 fold seeds): Brier {rp['brier_mean']:.4f} (sd {rp['brier_sd']:.4f}); "
              f"vs market gate {rp['vs_market_mean']:+.4f} (sd {rp['vs_market_sd']:.4f})")
        key = label.split(" (")[0]
        H.log_result(f"p3_final_{key}", OWNER, res["CV"]["summary"],
                     notes=f"P3 finalist, full protocol; {label}; CV row (LOPO/forward/repeated with it)")


if __name__ == "__main__":
    main()
