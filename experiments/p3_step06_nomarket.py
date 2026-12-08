"""P3 step 6: the no-market reduction of the regime switch (reproduces the `Regime, no market` row).

Without the market columns the regime switch has nothing to condition on: only the agent term survives, so
``score = theta2 * u``. This script checks the two claims made in the report appendix:

1. ``theta2 > 0`` in **every** fold -- five grouped-CV fold seeds x five folds, plus the eight leave-one-period-out
   folds (33 fits). Fitted on standardised ``direct_uncertainty`` with ridge ``alpha=10``, the setting of the
   regime switch.
2. Under the harness' pooled cross-fold ranking the reduced router reads **0.1358** against the gate's
   **0.1317** in CV (a 0.0041 pessimistic distortion: the same router with one global scaling routes exactly
   like the gate, as LOPO shows), while CV/LOPO/forward mean Brier are otherwise the gate's.

The CV row is appended to ``results/experiments.csv`` so the report's number is traceable.

Run:  python experiments/p3_step06_nomarket.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from p3_common import N_BOOT, load, md_table                      # noqa: E402
from router_harness import FeatureBuilder, RouterMethod, target_delta  # noqa: E402
import router_harness as H                                        # noqa: E402
from sklearn.linear_model import Ridge                            # noqa: E402

OWNER = "christine"


class NoMarketReduction(RouterMethod):
    """The regime switch with the market columns removed: score = theta2 * direct_uncertainty."""

    name = "p3_switch_nomarket"

    def __init__(self, alpha=10.0):
        self.alpha = alpha
        self.n_features_ = 1

    def fit(self, frame):
        self.builder_ = FeatureBuilder(["direct_uncertainty"]).fit(frame)
        self.model_ = Ridge(alpha=self.alpha).fit(self.builder_.transform(frame), target_delta(frame))
        self.theta2_ = float(self.model_.coef_[0])
        return self

    def score(self, frame):
        return self.model_.predict(self.builder_.transform(frame))


def main():
    train, _, _ = load()
    factory = lambda: NoMarketReduction(alpha=10.0)          # noqa: E731

    print("### 1. theta2 (weight on u) in every fold\n")
    coefs, labels = [], []
    for seed in range(5):
        for k, (tr, _) in enumerate(H.make_folds(train, 5, seed)):
            coefs.append(NoMarketReduction().fit(train.iloc[tr]).theta2_)
            labels.append(f"CV seed {seed} fold {k}")
    n_cv = len(coefs)
    for p in sorted(train.date_partition.unique()):
        coefs.append(NoMarketReduction().fit(train[train.date_partition != p]).theta2_)
        labels.append(f"LOPO {p}")
    coefs = np.array(coefs)
    print(md_table(pd.DataFrame({"fit": labels, "theta2": coefs}).set_index("fit")))
    print(f"\n{len(coefs)} fits ({n_cv} CV + {len(coefs) - n_cv} LOPO): min {coefs.min():+.4f}, "
          f"max {coefs.max():+.4f}, all > 0: {bool((coefs > 0).all())}\n")

    print("### 2. Brier of the reduced router vs the uncertainty gate\n")
    cv = H.cross_validate(factory, train, n_boot=N_BOOT)
    lo = H.cross_validate_lopo(factory, train, n_boot=N_BOOT)
    fw = H.cross_validate_forward(factory, train, n_boot=N_BOOT)
    gate = H.route_top_fraction(train, train["direct_uncertainty"].to_numpy())
    rows = []
    for scheme, r in (("CV", cv), ("LOPO", lo), ("Forward", fw)):
        rows.append({"scheme": scheme, "reduced router": r["metrics"]["method"]["brier"],
                     "uncertainty gate": r["metrics"]["uncertainty_gate"]["brier"],
                     "difference": r["metrics"]["method"]["brier"] - r["metrics"]["uncertainty_gate"]["brier"],
                     "routes exactly like the gate": bool(np.array_equal(r["route"], gate))})
    print(md_table(pd.DataFrame(rows).set_index("scheme"), digits=4))

    H.log_result("p3_switch_nomarket", OWNER, cv["summary"],
                 notes=f"P3 no-market reduction of the regime switch: theta2>0 in all {len(coefs)} folds "
                       f"({coefs.min():+.4f}..{coefs.max():+.4f}); CV row (see experiments/p3_step06_nomarket.py)")


if __name__ == "__main__":
    main()
