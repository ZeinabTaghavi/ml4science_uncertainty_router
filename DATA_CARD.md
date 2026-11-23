# Data card

## Intended use

The data support the CS-433 ML4Science project described in
`project_proposal.pdf`. The primary task is to learn a policy that chooses
between returning a cheap direct forecast (`D=0,T=2`) and invoking an observed
more expensive Orchestrator run (`D=2,T=2`). The package is intended for
offline research and course evaluation, not deployment.

## Coverage

The dataset contains 1,099 matched model-question pairs over 228 benchmark
questions and five base-model families. Mini, nano, Sonnet, and Gemini each
have 228 pairs. DeepSeek has 187 because 41 routed runs are missing, all in the
training period.

The split is chronological and grouped by question:

- train: 151 questions and 714 model-question rows;
- validation: 34 questions and 170 rows; and
- hidden test: 43 questions and 215 rows.

All model versions of a question remain in the same split. Use
`split_group_id`, rather than individual rows, for cross-validation and
bootstrap resampling.

## Information boundary

Columns marked `pre_routing_feature` in `data/data_dictionary.csv` are
available after the direct run and before the route-or-stop decision. The
question and the sanitized direct response are included. The response text is
limited to the model-produced `reasoning` field. It excludes search payloads,
retrieved pages, system prompts, routed responses, subagent traces, private
paths, and credentials. Do not use `row_id`, `question_id`,
`split_group_id`, `date_partition`, or `split` as predictive features. The
`model` column is an allowed pre-routing context feature.

Training and validation include the observed outcome, routed forecast, costs,
and targets. The test file omits these columns entirely. Do not retrieve
resolved outcomes from the web or from other copies of the benchmark.

Eight direct responses have an empty `reasoning` field in the original logs.
Treat these as missing text; do not reconstruct them from full traces. Some
nonempty responses may contain residual post-cutoff evidence despite the
contamination filter. Treat the structured, no-text specification as the
primary analysis. Any text-based model must be reported as a secondary
extension, include a leakage-focused error audit, and be compared against the
same model without text. Do not follow URLs or perform external browsing for
hidden-test work.

## Probability semantics

Every probability in this package is represented as `P(Y=1)`. The original
agent schema sometimes mixed confidence in the emitted label with the event
probability. We therefore rebuild probabilities from the raw summary rows using
an outcome-blind rule:

1. For a valid `TRUE, X` output, set `P(Y=1)=X`.
2. For a valid `FALSE, X` output, the default is `P(Y=1)=1-X`.
3. When a `FALSE` output reports `X<0.5`, use `P(Y=1)=X`. This is the documented
   low-X semantics override found in the audit.
4. If the answer or number is invalid, set the probability to 0.5 and mark the
   row unparseable.

The direct override flag is supplied because it is known before routing. The
routed override flag is evaluation-only. Across the five models, this
reconstruction preserves the positive Stage 2 relationship between direct
uncertainty and paired Brier improvement. The low-X rule is an outcome-blind,
semantics-normalized sensitivity encoding. Its headline mini routed cases were
manually audited, but it was not manually verified for every output from every
model. Direct uncertainty itself is unchanged if a probability is replaced by
its complement; the semantic choice affects the Brier-based targets.

The unsuffixed probability and Brier columns use this semantics-normalized
encoding and define the project's primary target. Columns ending in
`_paper_encoding` retain the encoding used in the Chapter 3 analysis. Use them
to reproduce the published diagnostic and report whether substantive policy
conclusions are robust to the encoding choice.

This correction is post hoc and should be reported as a limitation. A future
prospective experiment should request `P(Y=1)` explicitly and validate
label-probability consistency before scoring.

## Targets

The primary target is

`brier_improvement = (p_direct-y)^2 - (p_routed-y)^2`.

Positive values favor routing. `route_improves_brier`, `rescue`, and `harm` are
secondary targets and diagnostics. These are single observed stochastic runs,
not estimates of the expected treatment effect of compute.

## Primary submission budget

For the frozen submission, route the same number of observations within each
`model` by `date_partition` block as the fixed top-20% baseline implemented in
`starter_code/evaluate_development.py`. Small blocks are rounded up, so the
realized routing rate can be slightly above 20%. This block-matched rule keeps
the action quota comparable across models and time; report the actual realized
agent cost because equal route counts do not imply exactly equal dollar cost.

## Cost accounting

The policy first observes the direct run. The logged routed run is a separate
execution and does not reuse direct-run state. The primary conservative cost is
therefore

`direct_agent_cost + route * routed_agent_cost`.

The same convention applies to total pipeline cost. A secondary optimistic
analysis may use the standalone routed-minus-direct difference as a reusable-
state approximation, but it must be labeled separately. Agent-side cost is the
primary axis because it is the compute allocation controlled by the policy.
Total cost includes the contamination filter and is a secondary deployment
measure.

## Main limitations

- The sample has 228 independent questions, despite 1,099 model-question rows.
- Each action is generally represented by one stochastic realization.
- Logged comparisons support offline policy replay, not a causal claim.
- Probability semantics required a documented post-hoc correction.
- Residual contamination may remain despite the shared evidence filter.
- The result is scoped to verifier-free forecasting and the available models,
  questions, and two actions.

