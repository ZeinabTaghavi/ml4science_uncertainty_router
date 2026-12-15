"""P2, family (b) per-fold ranking: grouped and repeated CV with routing inside each held-out fold (paper Table I).

python experiments/p2_family_b_within.py   -> outputs/p2/family_b_within.csv   (about 1 min)

Applies the within-fold rule of experiments/p1_step28_within_fold.py (the rule behind the "per-fold ranking" column
of Table I for every other router) to the two final family (b) routers, with the settings of their logged LOPO and
forward runs (notebooks/02_Nolan_hurdle.ipynb, notebooks/02_Nolan_shrunkresidual.ipynb):

* hurdle: logistic C=0.03, lasso alpha=0.01 (no market features)
* shrunk residual: line on p_direct, Huber alpha=0.001, epsilon=1.35, lambda=1 (no market features)

Each router runs on seed 433 and the 5 repeated-CV seeds; every run is appended to results/experiments.csv (owner
Nolan, fold_seed ``cv-within-s<seed>``). Table I reports the mean (s.d.) of "within vs gate" over seeds 0-4.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import ROOT, log_skips_hidden  # noqa: E402
from experiments.p1_step28_within_fold import SEEDS, one_run, summarise  # noqa: E402
from methods.nolan_hurdle import NolanHurdle  # noqa: E402
from methods.nolan_shrunk_residual import NolanShrunkResidual  # noqa: E402

OUT = ROOT / "outputs" / "p2"
OWNER = "Nolan"


def candidates() -> dict:
    """The two final family (b) routers, named as their LOPO / forward rows in results/experiments.csv."""
    return {"nolan_hu_logistic_C0.03_lasso_a0.01":
            lambda: NolanHurdle(clf="logistic", C=0.03, model="lasso", alpha=0.01, epsilon=1.35, use_market=False),
            "nolan_sr_p_direct_huber_a0.001_eps1.35":
            lambda: NolanShrunkResidual(base="p_direct", model="huber", alpha=0.001, epsilon=1.35, lam=1.0,
                                        use_market=False)}


def _run(job) -> dict:
    """Worker: one (router, seed) run."""
    return one_run(job, factory=lambda n: candidates()[n])


if __name__ == "__main__":
    jobs = [(n, s) for n in candidates() for s in SEEDS]
    with Pool(min(len(jobs), 12)) as pool:
        runs = pd.DataFrame(pool.map(_run, jobs, chunksize=1))
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "family_b_within_runs.csv", index=False)
    for _, r in runs.iterrows():
        summary = {"fold_seed": f"cv-within-s{r['seed']}", "brier": r["within brier"],
                   "vs_uncertainty_gate": r["within vs gate"], "vs_uncertainty_gate_lo": r["within lo"],
                   "vs_uncertainty_gate_hi": r["within hi"], "route_rate": r["within route rate"],
                   "pooled_vs_gate": r["pooled vs gate"]}
        with log_skips_hidden():
            H.log_result(r["method"], OWNER, summary,
                         notes=f"P2 [cv-within-s{r['seed']}]; family (b) final variant, grouped CV with the "
                               "block rule applied inside each held-out fold, no market (paper Table I per-fold column)")
    t = summarise(runs)
    t.to_csv(OUT / "family_b_within.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["method", "CV pooled (harness rule)", "CV within-fold", "rep within mean (sd)", "p_holm within"]].to_string())
    print(json.dumps({m: g.sort_values("seed")[["seed", "within vs gate"]].values.tolist()
                      for m, g in runs.groupby("method")}))
