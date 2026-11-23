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
