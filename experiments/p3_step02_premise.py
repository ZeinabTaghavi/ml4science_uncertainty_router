"""P3 step 2: is the regime premise true, and are the regime coefficients stable?

1. Per-regime Spearman correlations with Delta, question-clustered 95% CIs (the P3 idea assumes
   disagreement is a strong signal only when the market is decisive).
2. Market-regime mix by split: covariates only, no outcomes.
3. Coefficient stability: refit RegimeRidge on every CV fold (5 fold seeds) and look at the four
   regime terms -- if their signs flip, the split is fitting noise.

Run:  python experiments/p3_step02_premise.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

from p3_common import load, md_table, regime_labels                           # noqa: E402
from methods.regime_ridge import RegimeRidge                                 # noqa: E402
import router_harness as H                                                   # noqa: E402

SEED = H.SEED


def clustered_spearman(frame, xcol, ycol="brier_improvement", n_boot=1000, seed=SEED):
    """Spearman rho and its question-clustered bootstrap CI (resampling whole questions)."""
    x, y = frame[xcol].to_numpy(float), frame[ycol].to_numpy(float)
    rho = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    groups = frame["split_group_id"].to_numpy()
    uniq = np.unique(groups)
    idx_of = {q: np.where(groups == q)[0] for q in uniq}
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_of[q] for q in pick])
        if np.ptp(x[rows]) > 0 and np.ptp(y[rows]) > 0:
            boots.append(stats.spearmanr(x[rows], y[rows]).statistic)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return rho, lo, hi


def main():
    train, validation, test = load()
    train = train.assign(regime=regime_labels(train["external_market_uncertainty"]))

    print("### 1. Per-regime signal (train, question-clustered 95% CI)\n")
    rows = []
    for regime, g in train.groupby("regime", observed=True):
        rho_d, lo_d, hi_d = clustered_spearman(g, "direct_market_disagreement")
        rho_u, lo_u, hi_u = clustered_spearman(g, "direct_uncertainty")
        rows.append({"regime": regime, "rows": len(g), "questions": g["split_group_id"].nunique(),
                     "rho(disagreement, Delta) [95% CI]": f"{rho_d:+.3f} [{lo_d:+.3f}, {hi_d:+.3f}]",
                     "rho(uncertainty, Delta) [95% CI]": f"{rho_u:+.3f} [{lo_u:+.3f}, {hi_u:+.3f}]"})
    print(md_table(pd.DataFrame(rows).set_index("regime")))

    print("\n### 2. Market-regime mix by split (covariates only)\n")
    mix = []
    for split, f in [("train", train), ("validation", validation), ("test", test)]:
        lab = regime_labels(f["external_market_uncertainty"])
        mix.append({"split": split, "rows": len(f),
                    "decisive (<0.1)": f"{(lab == 'decisive (<0.1)').mean():.1%}",
                    "middle (0.1-0.4)": f"{((lab == 'middle (0.1-0.4)')).mean():.1%}",
                    "unsure (>=0.4)": f"{(lab == 'unsure (>=0.4)').mean():.1%}",
                    "mean market uncertainty": f"{f['external_market_uncertainty'].mean():.3f}"})
    print(md_table(pd.DataFrame(mix).set_index("split")))

    print("\n### 3. Coefficient stability of RegimeRidge across folds (5 fold seeds x 5 folds)\n")
    coefs = []
    for seed in range(5):
        for tr_idx, _ in H.make_folds(train, 5, seed):
            m = RegimeRidge().fit(train.iloc[tr_idx])
            coefs.append(pd.Series(m.m_.coef_, index=m.cols_))
    coef = pd.DataFrame(coefs)
    terms = [c for c in coef.columns if c.startswith(("absd", "u_", "w"))]
    stab = pd.DataFrame({"mean": coef[terms].mean(), "sd": coef[terms].std(),
                         "share of fits with this sign": [
                             (np.sign(coef[t]) == np.sign(coef[t].mean())).mean() for t in terms]})
    print(md_table(stab))


if __name__ == "__main__":
    main()
