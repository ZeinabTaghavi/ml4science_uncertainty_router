# Uncertainty-aware routing for cost-effective agentic forecasting (CS-433 ML4Science)

For each (model, question) pair, an LLM forecasting agent first produces a cheap
**direct** forecast (`D=0` delegations, `T=2` tool calls). A **router** then decides,
using only information available after the direct run, whether to also run an
expensive **Orchestrator** (`D=2, T=2`, about 4x the agent cost; a separate run
that does not reuse direct state). All runs are already logged, so the project is
fully offline. The target is the paired Brier improvement
`brier_improvement = (p_direct - y)^2 - (p_routed - y)^2` (positive = routing helped).
Primary cost = `direct_agent_cost` on every row + `routed_agent_cost` on routed rows.

This repository currently contains the **basic part**: a data and leakage audit, a
reproduction of the Chapter 3 diagnostic, and the six required baselines. No learned
router has been trained yet.

## Repository layout

```
data/                     data package (train / validation / test features, dictionary, ...)
notebooks/
  01_data_audit_and_baselines.ipynb   main deliverable (executed, outputs saved)
starter_code/             official starter code, unchanged (leakage checks, evaluator, ridge baseline)
project_proposal.md/.pdf  course project proposal (research question, baselines, milestones)
DATA_CARD.md              data provenance, probability semantics, leakage boundary, limitations
requirements.txt
```

**Data provenance:** `data/` is the course-provided CS-433 ML4Science data package,
committed unchanged. Test outcomes are deliberately absent and must not be looked up.

## How to run

Requires **Python 3.10–3.13** (tested with 3.13.18). Upper-bounded requirements, with the
tested versions noted, are in `requirements.txt`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python starter_code/leakage_checks.py                 # optional: official checks
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_audit_and_baselines.ipynb
# or open it interactively: jupyter lab 01_data_audit_and_baselines.ipynb
```

The notebook finds `../data` automatically (it also searches parent folders) and
imports the official evaluator from `starter_code/` to cross-check its own numbers.
The full run takes about 40 s on a laptop. All randomness is seeded (`SEED = 433`).

## Key results so far

Validation = 34 questions / 170 rows (later in time than train). Primary encoding.

| Policy | Val. Brier | Val. agent cost / row | Train Brier |
|---|---|---|---|
| always direct | **0.2007** | $0.0086 | 0.1427 |
| always route | 0.2238 | $0.0448 | 0.1401 |
| random, matched to top-20% block counts (exact expectation) | 0.2055 | $0.0161 | 0.1420 |
| top-20% direct-uncertainty gate (model x date_partition) | 0.2079 | $0.0161 | 0.1317 |
| uncertainty threshold chosen on train (t* = 0.46, routes ~51%) | 0.2150 | $0.0264 | 0.1271 (in-sample) |
| ex-post oracle, top-20% (UNATTAINABLE) | 0.1437 | $0.0160 | 0.0914 |
| ex-post oracle, unlimited (UNATTAINABLE) | 0.1331 | $0.0254 | 0.0816 |

Intervals below are 95% question-clustered bootstrap CIs.

* **Leakage checks** (official and additional) pass. The split is strictly chronological and grouped by question.
* **Chapter 3 diagnostic reproduces qualitatively** on train+validation (no published value is shipped with the package to match numerically). Spearman rho(direct uncertainty, Brier improvement) is positive for all five model families under both the Chapter 3 encoding (pooled 0.25 [0.18, 0.31]) and the primary encoding (pooled 0.29 [0.22, 0.36]). The signal comes from the training period (pooled rho ~0.31–0.35) and is near zero on validation alone (~0.02–0.05).
* **On validation, no attainable baseline beats always direct**. The uncertainty gate is +0.007 [−0.010, +0.027] Brier worse than always direct and not better than matched random. On train the gate is significantly better than both. Conclusions are unchanged under the Chapter 3 encoding.
* All deterministic baselines match `starter_code/evaluate_development.py` exactly. The random baseline (reported as an exact expectation) agrees with the official 500-draw mean up to Monte Carlo noise, and our replica of those draws matches it exactly.
* Large headroom remains relative to the (unattainable) oracle (see the table and notebook Section 7.3).

## Next steps

Learned routers on structured pre-routing features (ridge, gradient boosting) at the
primary block-matched budget. The matched-cost reference is the top-20% uncertainty gate
(same per-block route counts), and the uncertainty-gate curve at equal realised agent cost
for other budgets; temporal grouped cross-validation; the ablations listed in
the proposal; leave-one-model-out transfer; cost-aware policies with Brier-vs-cost curves.

## P1: plug-in expected gain router (branch `zeinab-test`)

P1 scores each row by the expected Brier gain of routing,
`E[(p_direct - Y)^2 | x] - E[(p_routed - Y)^2 | x]`, built from small models fitted on train
(y* = P(Y = 1 | x) and the routed forecast given x and Y), and compares it with direct-target learners and the
uncertainty gate. The primary analysis uses no market columns, never `is_augmented`, and the data-card encoding.
All selection and tuning is on train (grouped CV, leave-one-date-partition-out, forward chaining, repeated CV);
validation was used once, for the pre-registered method (`results/p1_final/`).

### Files

| File | Content |
|---|---|
| `methods/_p1_features.py` | Column inventory (`FEATURE_SPEC`: type, role, special codes, encoding) and the fold-safe feature builder `P1Features` (feature sets F0-F4) |
| `methods/_p1_parts.py` | P1 components: y* models, routed-forecast models, plug-in and exact expected gain |
| `methods/_p1_fe_parts.py` | P1 components on a feature set, regularisation by inner grouped CV inside `fit()` |
| `methods/p1_tuned_blend.py` | `P1TunedBlend`: P1 blended with the gate, weight chosen by nested CV inside `fit()` (pre-registered method: `base="exact", inner="lopo"`) |
| `methods/p1_exact.py`, `p1_ystar.py`, `p1_hetero.py` | Round 0, kept for reproduction: P1-exact and its component variants (Steps 2-4) |
| `methods/p1_fe_exact.py`, `p1_fe_direct.py` | P1-exact and direct-target learners (logistic, ridge, gradient boosting) on engineered feature sets |
| `methods/p1_dt_*.py`, `_p1_direct.py`, `p1_text.py` | Round 0, kept for reproduction: direct-target baselines of Steps 6 and 12 (superseded by `p1_fe_direct.py`) and the secondary text model (Step 9) |
| `methods/p1_rank.py` | Pairwise ranking router within model x date blocks (round 2, R2 Step 2) |
| `methods/p1_nested_select.py` | Router that chooses among candidate routers by inner LOPO inside `fit()` (R2 Step 3, selection-adjusted estimate) |
| `methods/p1_shifted_gate.py` | Asymmetric tent of `p_direct` with peak and slope ratio chosen inside `fit()`, optionally bagged and row-weighted (R2 Steps 4-5) |
| `methods/p1_recency.py` | Recency-weighted routers: half-life of the time-decay weights chosen inside `fit()` by an inner forward criterion (round 2, R3 Step 1) |
| `methods/p1_pooled.py` | Partial pooling across LLMs: shared slopes plus per-LLM deviations with a relative penalty chosen inside `fit()` (R3 Step 2) |
| `methods/p1_rank_ensemble.py` | Equal-weight average of the training-score percentiles of four routers, nothing selected (R4 Step 1) |
| `methods/p1_sentinel_gate.py` | Gate with the unparsed 0.5 sentinel ranked last or first (sensitivity check, R3 Step 3) |
| `methods/_p1_emb.py` | SECONDARY (text, R7): cached frozen text embeddings looked up by the hash of the text; `EmbBlock` = PCA(k) fitted inside `fit()` |
| `methods/p1_emb_logit.py`, `p1_emb_exact.py`, `p1_emb_knn.py`, `p1_emb_blend.py` | SECONDARY (text, R7): F0 + embedding PCA in a logistic model; in P1-exact's y* and/or routed model; kNN routing-history feature; blend with the gate. Each has a no-text twin (same class, embedding removed) |
| `experiments/p1_common.py` | Evaluation driver: all four CV schemes, fold spread, Holm correction, cost, logging |
| `experiments/p1_stats.py` | Clustered bootstrap, Spearman, Holm, per-fold spread (no I/O) |
| `experiments/p1_plots.py` | Plotting only: shared figure helpers, EDA and ablation figures |
| `experiments/p1_plots_results.py` | Plotting only: result figures (budget curves, per-LLM forest plot, Delta vs p_direct, train vs validation, learning curve); imports the helpers of `p1_plots.py` |
| `experiments/p1_eda.py` | Data exploration: inventory, distributions, target (also by LLM x p_direct bin), univariate signal, redundancy, covariate shift |
| `experiments/p1_step01_*.py` ... `p1_step29_*.py` | One script per experiment step; each writes `outputs/p1/<step>/` and logs to `results/experiments.csv` (Steps 1-12: round 0; 13-17: round 2, R1; 18-23: round 2, R2, with 22 the result figures and 23 the learning curve; 24-26: round 2, R3; 27: round 2, R4; 28: round 2, R5, grouped CV with routing inside each held-out fold, the check of the cross-fold scaling caveat of the harness's grouped CV; 29: round 2, R6, the same check for every router of the report; 30-34: R7, SECONDARY text analysis with frozen embeddings) |
| `experiments/p1_figures.py`, `p1_report_numbers.py` | Round-0 report figures and the report numbers from the step outputs |
| `experiments/p1_final.py` | Single validation look (already done; refuses a second look) and the test submission |
| `experiments/p1_reproduce.py` | Runs everything above in order |
| `tests/test_p1*.py` | Leakage, banned-column, fold-safety, helper, ranking, shifted-gate, nested-selection, recency, pooling, embedding / kNN leakage (`test_p1_emb.py`) and docstring-coverage tests |
| `results/submission_p1.csv` | Test predictions of the pre-registered method (fit on train only) |
| `results/p1_final/*.csv` | Saved numbers of the single validation look |

### How to run

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m pytest -q tests/                # about 35 s
python experiments/p1_eda.py              # data exploration only, about 40 s
python experiments/p1_reproduce.py        # every P1 table and figure, see below
```

`p1_reproduce.py` regenerates all P1 tables and figures into `outputs/p1/` (git-ignored), reruns every selection
step that produced the final configuration, and checks that a fresh train-only fit reproduces
`results/submission_p1.csv` (it never overwrites it). It runs on CPU only (several steps use parallel worker
processes; `OMP_NUM_THREADS=1` is set per process). The seed is 433 everywhere (harness folds, bootstrap,
gradient boosting, SVD). Warnings: the scripts hide only library API notices (FutureWarning,
DeprecationWarning); scikit-learn ConvergenceWarnings are counted per method (column `convergence warnings` of
the step tables) and every other warning is printed. Rerunning appends a log row to `results/experiments.csv` only when a method's code or
parameters changed (identical rows are skipped). Runtime: see the table below.

| Command | Main outputs | Runtime (64-core server) |
|---|---|---|
| `python experiments/p1_eda.py` | `outputs/p1/eda/*.csv`, `outputs/p1/figures/eda_*.png` | ~40 s |
| `python experiments/p1_step13_feature_sets.py` | `outputs/p1/step13/feature_sets.csv` | ~3.5 min |
| `python experiments/p1_step14_main_table.py` | `outputs/p1/step14/main_table.csv` | ~3 min |
| `python experiments/p1_step15_group_ablation.py` | `outputs/p1/step15/group_ablation.csv`, `figures/ablation_groups.png` | ~3.5 min |
| `python experiments/p1_step16_hparams.py` | `outputs/p1/step16/{hyperparameters,chosen_per_fold,convergence}.csv` | ~15 min (single process, 126 fits) |
| `python experiments/p1_step17_fit_gap.py` | `outputs/p1/step17/{fit_gap,train_vs_validation}.csv` | ~10 s (needs Step 14 outputs) |
| `python experiments/p1_step18_covariance.py` | `outputs/p1/step18/covariance.csv` | ~2 min |
| `python experiments/p1_step19_rank.py` | `outputs/p1/step19/rank.csv` | ~2 min |
| `python experiments/p1_step20_nested.py` | `outputs/p1/step20/{nested,chosen_per_fold}.csv` | ~7 min (5 processes) + ~2 min per-fold choices |
| `python experiments/p1_step21_shifted_gate.py` | `outputs/p1/step21/{shifted_gate,chosen}.csv` | ~1 min |
| `python experiments/p1_step23_learning_curve.py` | `outputs/p1/step23/learning_curve.csv` | ~1.5 min (8 processes) |
| `python experiments/p1_step22_figures.py` | `outputs/p1/step22/*.csv`, `outputs/p1/figures/*.png` (needs Steps 14, 17, 23) | ~2 min |
| `python experiments/p1_step24_recency.py` | `outputs/p1/step24/{recency,half_life_per_fold}.csv` | ~8 min (8 processes) |
| `python experiments/p1_step25_half.py` | `outputs/p1/step25/{half_bin,sentinel_gate}.csv` | ~1 min |
| `python experiments/p1_step26_pooled.py` | `outputs/p1/step26/{pooled,chosen_per_fold}.csv` | ~40 s |
| `python experiments/p1_step27_rank_ensemble.py` | `outputs/p1/step27/rank_ensemble.csv` | ~1 min (8 processes) |
| `python experiments/p1_step28_within_fold.py` | `outputs/p1/step28/within_fold.csv`, `within_fold_runs.csv` | ~1 min (8 processes) |
| `python experiments/p1_step29_within_fold_all.py` | `outputs/p1/step29/within_fold_all.csv` (one row per router and study, Holm per study), `within_fold_all_runs.csv` | ~1.5 min (32 processes) |
| `python experiments/p1_reproduce.py` | all of the above plus Steps 1-12, `results/p1_figures/` and the submission check | ~42 min (measured end to end, 2026-12-03, after round 6) |

Secondary text analysis (R7; needs `torch` and `sentence-transformers`, see `requirements.txt`; the encoders are
downloaded once from Hugging Face at pinned revisions). It runs only with `python experiments/p1_reproduce.py --emb`
(after the steps above), `--emb-only` (these steps alone) or step by step:

| Command | Main outputs | Runtime (64-core server) |
|---|---|---|
| `CUDA_VISIBLE_DEVICES=0 python experiments/p1_step30_embed.py` | `outputs/p1/emb/*.npy`, `index.csv`, `meta.json` (frozen MiniLM and BGE embeddings of question, response, both; mean / max / CLS pooling) | ~35 s on one GPU |
| `python experiments/p1_step31_emb_eda.py` | `outputs/p1/step31/{pca_spearman,question_share,adversarial}.csv`, `figures/emb_umap.png` | ~1 min |
| `python experiments/p1_step32_emb_eval.py` | `outputs/p1/step32/{emb_table,reference_table,fit_gap}.csv`, `routes.pkl` (text routers vs gate and vs their no-text twins; LOPO, forward, within-fold CV) | STEP32_TIME |
| `python experiments/p1_step33_emb_detail.py` | `outputs/p1/step33/{per_model,learning_curve}.csv`, `figures/emb_per_model_forest.png`, `emb_learning_curve.png` | STEP33_TIME |
| `python experiments/p1_step34_emb_audit.py` | `outputs/p1/step34/{top_changed,flags_all,rerun}.csv` (leakage audit) | STEP34_TIME |
