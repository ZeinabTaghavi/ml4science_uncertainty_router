"""Round 5, R5 Step 1: grouped and repeated CV with routing inside each held-out fold (train only).

python experiments/p1_step28_within_fold.py   -> outputs/p1/step28/within_fold.csv   (about 1 min, 8 processes)

Why: the harness's grouped CV (router_harness.cross_validate) pools the out-of-fold scores of all five fold models
and then routes the top 20% of each LLM x date block. In question-grouped CV a block spans all five folds, so rows
scored by different fitted models are ranked against each other. A router whose score is a fold-specific
transformation (z-scores with fold statistics, percentiles of fold training scores, a fitted model) can then
reorder rows across folds although it would not reorder them within a fold. This is a known caveat of the
harness (its docstring says so). LOPO and forward chaining are not affected: every block lies in one held-out
date partition, hence in one fold.

Supplementary evaluation (the harness is unchanged): the same harness folds and out-of-fold scores, but each
block's harness count k = max(1, ceil(0.2 n)) is split across the folds in proportion to their rows (largest
remainder), and inside each fold the rows with the highest scores are routed (ties by row_id). The same quotas
are used for the method AND the gate, so every routing decision compares rows of one fitted model and the routed
share equals the harness share (21.8%). (Applying the block rule with its ceil() inside each fold instead would
route 31.5%.) "pooled" repeats the harness rule on the same scores, so pooled minus within is the size of the
cross-fold artifact.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, api_notices_hidden, load_train, log_diagnostic  # noqa: E402
from experiments.p1_stats import holm  # noqa: E402
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from experiments.p1_step21_shifted_gate import candidates as shifted_candidates  # noqa: E402
from experiments.p1_step27_rank_ensemble import candidates as ensemble_candidates  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402

STEP = "step28"
SEEDS = (H.SEED, 0, 1, 2, 3, 4)          # the grouped-CV split of the main tables, then the 5 repeated-CV splits
CAND = dict(base="exact", inner="lopo")


def candidates() -> dict:
    """Routers whose grouped-CV results are quoted in the report, plus the gate as a sanity check (difference 0)."""
    main, shifted, ens = main_candidates(), shifted_candidates(), ensemble_candidates()
    return {"uncertainty_gate_policy": main["uncertainty_gate_policy"],
            "p1_tuned_blend_exact_lopo": main["p1_tuned_blend_exact_lopo"],
            "abl_no_P1 (w=1, the gate)": lambda: P1TunedBlend(**dict(CAND, fixed_w=1.0)),
            "abl_no_blend (w=0, P1-exact alone)": lambda: P1TunedBlend(**dict(CAND, fixed_w=0.0)),
            "fe_logit_F0": main["fe_logit_F0"],
            "shifted_gate_bagged50": shifted["shifted_gate_bagged50"],
            "rank_ensemble_all": ens["rank_ensemble_all"],
            "rank_ensemble_without_shifted_bagged": ens["rank_ensemble_without_shifted_bagged"]}


def fold_quotas(frame: pd.DataFrame, folds, fraction: float = H.PRIMARY_FRACTION) -> dict:
    """Routed count per (LLM x date block, fold) with the same total per block as the harness rule.

    Each block gets k = max(1, ceil(fraction * n)) routes (as ``H.route_top_fraction``), split across the folds in
    proportion to the block's rows in each fold (largest remainder; ties to the lower fold index). The quotas
    depend only on the fold sizes, never on scores or outcomes, and are the same for every router.
    """
    fold_of = np.empty(len(frame), dtype=int)
    for f, (_, va) in enumerate(folds):
        fold_of[va] = f
    quotas = {}
    for key, idx in frame.groupby(H.BLOCK, sort=False).indices.items():
        n_f = np.bincount(fold_of[idx], minlength=len(folds))
        k = max(1, int(np.ceil(fraction * len(idx))))
        share = k * n_f / len(idx)
        q = np.floor(share).astype(int)
        for f in sorted(range(len(folds)), key=lambda f: (-(share[f] - q[f]), f))[:k - q.sum()]:
            q[f] += 1
        quotas[key] = q
    return quotas


def route_within_folds(frame: pd.DataFrame, score, folds, quotas: dict) -> np.ndarray:
    """Route, inside each fold's held-out rows of each block, the ``quotas`` rows with the highest score.

    Ties are broken by row_id ascending, as in the harness rule. Every routing decision therefore compares only
    rows scored by the same fitted model, and the routed count per block equals the harness count.
    """
    score, row_id = np.asarray(score, float), frame["row_id"].to_numpy()
    fold_of = np.empty(len(frame), dtype=int)
    for f, (_, va) in enumerate(folds):
        fold_of[va] = f
    route = np.zeros(len(frame), dtype=int)
    for key, idx in frame.groupby(H.BLOCK, sort=False).indices.items():
        for f, q in enumerate(quotas[key]):
            sub = idx[fold_of[idx] == f]
            if q > 0 and len(sub):
                route[sub[np.lexsort((row_id[sub], -score[sub]))[:q]]] = 1
    return route


def one_run(args, factory=None) -> dict:
    """Out-of-fold scores of one router on the split of one seed; method minus gate, pooled and within-fold.

    Args:
        args: (router name, fold seed).
        factory: name -> zero-argument router factory (default: this step's ``candidates()``).
    """
    name, seed = args
    factory = factory or (lambda n: candidates()[n])
    train = load_train()
    folds = H.make_folds(train, seed=seed)
    quotas = fold_quotas(train, folds)
    with api_notices_hidden():
        res = H.cross_validate(factory(name), train, folds=folds, n_boot=10, fold_seed=seed)
    oof, groups = res["oof_scores"], train["split_group_id"].to_numpy()
    u = train["direct_uncertainty"].to_numpy(float)
    out = {"method": name, "seed": seed}
    for kind, rule in (("pooled", lambda s: H.route_top_fraction(train, s)),
                       ("within", lambda s: route_within_folds(train, s, folds, quotas))):
        mine, gate = H._row_brier(train, rule(oof)), H._row_brier(train, rule(u))
        n_boot = 1000 if seed == H.SEED else 200
        est, lo, hi = H.paired_diff_ci(mine, gate, groups, n_boot, H.SEED)
        out.update({f"{kind} vs gate": est, f"{kind} lo": lo, f"{kind} hi": hi,
                    f"{kind} route rate": float(rule(oof).mean()), f"{kind} brier": float(mine.mean()),
                    f"{kind} gate brier": float(gate.mean())})
    direct = H._row_brier(train, np.zeros(len(train), dtype=int))
    est, lo, hi = H.paired_diff_ci(H._row_brier(train, route_within_folds(train, oof, folds, quotas)), direct, groups,
                                   1000 if seed == H.SEED else 200, H.SEED)
    out.update({"within vs direct": est, "within vs direct lo": lo, "within vs direct hi": hi})
    return out


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per router: grouped CV (seed 433) pooled and within-fold with CI, repeated-CV mean (sd) of both.

    Holm correction of the within-fold p-values over all non-gate routers in ``runs`` (one family).
    """
    rows = []
    for name, g in runs.groupby("method", sort=False):
        s, rep = g[g["seed"] == H.SEED].iloc[0], g[g["seed"] != H.SEED]
        z = abs(s["within vs gate"]) / max((s["within hi"] - s["within lo"]) / (2 * 1.96), 1e-12)
        rows.append({"method": name,
                     "CV pooled (harness rule)": f"{s['pooled vs gate']:+.4f} [{s['pooled lo']:+.4f}, {s['pooled hi']:+.4f}]",
                     "CV within-fold": f"{s['within vs gate']:+.4f} [{s['within lo']:+.4f}, {s['within hi']:+.4f}]",
                     "artifact (pooled - within)": s["pooled vs gate"] - s["within vs gate"],
                     "rep pooled mean (sd)": f"{rep['pooled vs gate'].mean():+.4f} ({rep['pooled vs gate'].std(ddof=1):.4f})",
                     "rep within mean (sd)": f"{rep['within vs gate'].mean():+.4f} ({rep['within vs gate'].std(ddof=1):.4f})",
                     "route rate pooled / within": f"{s['pooled route rate']:.3f} / {s['within route rate']:.3f}",
                     "p within": float(2 * norm.sf(z)) if name != "uncertainty_gate_policy" else float("nan")})
    t = pd.DataFrame(rows)
    m = t["method"] != "uncertainty_gate_policy"
    t.loc[m, "p_holm within"] = holm(t.loc[m, "p within"].to_numpy())
    return t


if __name__ == "__main__":
    jobs = [(k, s) for k in candidates() for s in SEEDS]
    with Pool(8) as pool:
        runs = pd.DataFrame(pool.map(one_run, jobs))
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / STEP / "within_fold_runs.csv", index=False)
    for _, r in runs.iterrows():
        log_diagnostic(r["method"], STEP, f"cv-within-s{r['seed']}", brier=r["within brier"],
                       vs_gate=(r["within vs gate"], r["within lo"], r["within hi"]),
                       notes="R5 step 1: grouped CV with the block rule applied inside each held-out fold",
                       route_rate=r["within route rate"], pooled_vs_gate=r["pooled vs gate"])
    t = summarise(runs)
    t.to_csv(OUT / STEP / "within_fold.csv", index=False)
    print(t.to_string())
