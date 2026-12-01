"""P3 step 1: reproduce the two tutorial methods (P3a RegimeRidge, P3b RegimeGated) on train only.

Runs the four checks notebook 03 uses (grouped CV, LOPO, forward chaining, repeated CV) against the
market gate and the uncertainty gate, prints a Markdown table and logs the CV rows to
results/experiments.csv (append-only, owner = christine).

Run:  python experiments/p3_step01_baselines.py
"""
import warnings

warnings.filterwarnings("ignore")

from p3_common import (N_BOOT, evaluate, load, md_table, scheme_table, summary_line)   # noqa: E402
from methods import METHODS                                                           # noqa: E402
from methods.regime_gated import RegimeGated                                          # noqa: E402
from methods.regime_ridge import RegimeRidge                                          # noqa: E402
import router_harness as H                                                            # noqa: E402

OWNER = "christine"
CANDIDATES = {"regime_ridge (P3a, defaults)": RegimeRidge,
              "regime_gated (P3b, defaults)": RegimeGated}


def main():
    train, _, _ = load()
    bt = H.baselines_table(train)
    print(f"train: {len(train)} rows / {train['split_group_id'].nunique()} questions\n")
    print("### Yardsticks (no CV needed)\n")
    print(md_table(bt[["brier", "route_rate", "agent_cost"]]))

    for label, factory in CANDIDATES.items():
        cls = factory if isinstance(factory, type) else type(factory)
        res = evaluate(lambda f=factory: f(), train)
        print(f"\n### {label}\n")
        print(md_table(scheme_table(res)))
        print(summary_line(label, res))
        print("markdown:")
        for s in ["CV", "LOPO", "Forward"]:
            r = res[s]
            print(f"- {s}: Brier {r['metrics']['method']['brier']:.4f}; "
                  f"vs always direct {H.fmt_ci(*r['diffs']['vs_always_direct'])}; "
                  f"vs uncertainty gate {H.fmt_ci(*r['diffs']['vs_uncertainty_gate'])}; "
                  f"vs market gate {H.fmt_ci(*r['diffs']['vs_market_gate'])}")
        rp = res["Repeated"]
        print(f"- Repeated CV (5 fold seeds): Brier {rp['brier_mean']:.4f} (sd {rp['brier_sd']:.4f}); "
              f"vs market gate {rp['vs_market_mean']:+.4f} (sd {rp['vs_market_sd']:.4f})")

        name = f"p3_{cls.name}"
        H.log_result(name, OWNER, res["CV"]["summary"],
                     notes=f"P3 default knobs {vars(cls())!r}; CV only, n_boot={N_BOOT}")


if __name__ == "__main__":
    main()
