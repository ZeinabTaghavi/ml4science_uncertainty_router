"""Round 6, R6 Step 1: grouped and repeated CV with routing inside each held-out fold for EVERY router of the report.

python experiments/p1_step29_within_fold_all.py   -> outputs/p1/step29/within_fold_all.csv   (about 1.5 min, 32 processes)

Step 28 showed that the harness's grouped CV, which ranks the out-of-fold scores of five fold models together inside
each LLM x date block, gives advantages over the gate that disappear when every routing decision stays inside one
fold. This step applies the same budget-matched within-fold rule (experiments/p1_step28_within_fold.py) to every
router whose grouped- or repeated-CV number appears in the report: the feature-set sweep (step 13), the main table
(14), the covariance, ranking and shifted-gate studies (18, 19, 21), nested selection (20), recency and pooling (24,
26), the rank ensembles (27) and the ablations of the pre-registered method (8). Each router is run once (seed 433
and the 5 repeated-CV seeds) and reported in every study that contains it; Holm correction is per study, over its
non-gate routers, as in the original tables.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, log_diagnostic  # noqa: E402
from experiments.p1_step08_ablations import ABLATIONS  # noqa: E402
from experiments.p1_step13_feature_sets import candidates as fs_candidates  # noqa: E402
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from experiments.p1_step18_covariance import candidates as cov_candidates  # noqa: E402
from experiments.p1_step19_rank import candidates as rank_candidates  # noqa: E402
from experiments.p1_step20_nested import candidates as nested_candidates  # noqa: E402
from experiments.p1_step21_shifted_gate import candidates as shifted_candidates  # noqa: E402
from experiments.p1_step24_recency import candidates as recency_candidates  # noqa: E402
from experiments.p1_step26_pooled import candidates as pooled_candidates  # noqa: E402
from experiments.p1_step27_rank_ensemble import candidates as ensemble_candidates  # noqa: E402
from experiments.p1_step28_within_fold import SEEDS, one_run, summarise  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402

STEP = "step29"


def ablation_candidates() -> dict:
    """The Step 8 ablations of the pre-registered method, named as in outputs/p1/step08/ablations.csv."""
    return {"p1_tuned_blend_" + tag.split(" ")[0]: (lambda kw=kw: P1TunedBlend(**kw)) for tag, kw in ABLATIONS.items()}


def studies() -> dict:
    """Study name -> {router name -> factory}; the gate is dropped (it is the reference)."""
    raw = {"step13 feature sets": fs_candidates(), "step14 main table": main_candidates(),
           "step18 covariance": cov_candidates(), "step19 ranking": rank_candidates(),
           "step20 nested selection": nested_candidates(), "step21 shifted gate": shifted_candidates(),
           "step24 recency": recency_candidates(), "step26 pooling": pooled_candidates(),
           "step27 rank ensemble": ensemble_candidates(), "step08 ablations": ablation_candidates()}
    return {k: {n: f for n, f in v.items() if n != "uncertainty_gate_policy"} for k, v in raw.items()}


def all_factories() -> dict:
    """Every router once (the same name always means the same factory across the step scripts)."""
    out = {}
    for c in studies().values():
        out.update(c)
    return out


def _run(job) -> dict:
    """Worker: one (router, seed) run with the factories of this step."""
    return one_run(job, factory=lambda n: all_factories()[n])


if __name__ == "__main__":
    names = list(all_factories())
    jobs = [(n, s) for n in names for s in SEEDS]
    with Pool(32) as pool:
        runs = pd.DataFrame(pool.map(_run, jobs, chunksize=1))
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / STEP / "within_fold_all_runs.csv", index=False)
    for _, r in runs.iterrows():
        log_diagnostic(r["method"], STEP, f"cv-within-s{r['seed']}", brier=r["within brier"],
                       vs_gate=(r["within vs gate"], r["within lo"], r["within hi"]),
                       notes="R6 step 1: grouped CV with the block rule applied inside each held-out fold",
                       route_rate=r["within route rate"], pooled_vs_gate=r["pooled vs gate"])
    tabs = []
    for study, c in studies().items():
        t = summarise(runs[runs["method"].isin(list(c))])
        t.insert(0, "study", study)
        tabs.append(t)
    t = pd.concat(tabs, ignore_index=True)
    t.to_csv(OUT / STEP / "within_fold_all.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["study", "method", "CV pooled (harness rule)", "CV within-fold", "rep pooled mean (sd)",
             "rep within mean (sd)", "p_holm within"]].to_string())
