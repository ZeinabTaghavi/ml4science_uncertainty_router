# Adding a routing method

**Primary route: the notebook.** Copy `notebooks/02_router_harness.ipynb` to
`notebooks/02_<yourname>.ipynb` and commit only your copy (the original stays untouched as the template;
`results/experiments.csv` is append-only and has `merge=union` in `.gitattributes`). Only two cells are marked
`EDIT`: (1) the config cell in Section 1: `OWNER`, `METHOD_NAME`, `NOTES`; (2) the Section 5 cell: the import
and the `METHOD_FACTORY` line. Your method class lives in `methods/<your_method>.py`. Everything else (data,
folds, routing rule, metrics, bootstrap, log) is fixed so the results are comparable.

**Optional: plain Python.**

```python
import router_harness as H
from methods.my_method import MyMethod

train, validation, test = H.load_data()
res = H.cross_validate(lambda: MyMethod(), train)          # out-of-fold, TRAIN only
H.log_result("my_method_v1", "yourname", res["summary"], notes="what changed")
# only for the method you finally chose, once:
# H.final_run(lambda: MyMethod(), train, validation, final=True, name="my_method_v1", owner="yourname")
```

## Steps
1. Copy `methods/template.py` to `methods/<your_method>.py`, rename the class and give it a unique class attribute `name` (the key in the `METHODS` registry; a duplicate name triggers a warning).
2. `fit(frame)` gets a training frame **with** outcomes (build targets with `target_delta` or
   `target_help`) and must `return self`. `score(frame)` gets a frame **without** outcomes and returns
   one number per row (array, or an index-aligned Series), **higher = route first**.
3. Evaluate with a factory (`lambda: MyMethod()`, never an instance). Robustness checks:
   `cross_validate_lopo`, `cross_validate_forward`, `repeated_cv`.
4. Log every try, also bad ones (`log_result`). Differences in the log are **method minus reference**
   (negative = better). Reference policies: `always_direct`, `uncertainty_gate`, `random_matched`,
   `market_gate` (no-fit policy: route by `direct_market_disagreement`).
5. Final: `final_run(..., final=True)` once per owner and method (honor system; the look number is logged).
   **Pre-register your single final method with the team before you use `FINAL_RUN`**: every validation look
   is another chance to pick a lucky method, and renaming bypasses the guard.

## Rules
- **Only `FeatureBuilder` is guarded** against leakage (pre-routing columns only; raises `LeakageError`).
  If you read raw columns yourself it is on you: never use `y`, `p_routed`, `brier_*`, `rescue`, `harm`,
  `routed_*`. `score()` cannot see outcome columns at all (it gets the 34 test-file columns).
- Fit every statistic (scalers, thresholds, medians) in `fit`, never in `score`. The score of a row must not
  depend on the other rows being scored. The harness checks this (re-scores the first rows alone) and raises
  `ValueError` if it is violated; a **constant** score (all ties, e.g. a collapsed model) only raises a warning.
- Tune on train CV only; never choose by validation results. Use seed 433 for your own randomness.
- A broken file in `methods/` is skipped (and reported in `methods.FAILED`) instead of breaking the others.

## Things to know about the data (read before trusting a CV gain)
- **`is_augmented == 1` implies `y == 1`** in every labelled row (110 train + 10 validation rows). It is a
  pre-routing column, so it is allowed, but it is leakage-like: avoid it, or be careful what you conclude.
- **One feature drives the reference ridge result:** `direct_market_disagreement` (= |p_direct - external
  market probability|). Ridge on this single column gets the same train-CV Brier (about 0.119) as ridge on all
  features; without it ridge reaches only about 0.134 (always direct 0.143, uncertainty gate 0.132).
- **The market is much more informative in train than later:** market-only Brier is 0.063 on train (the
  validation value, 0.117, is quoted for context only: it uses validation outcomes and must not guide model
  choice); 68 % of train market probabilities lie outside [0.05, 0.95], against 32 % in validation and 30 %
  in test. **Gains found in train CV may not transfer**: check the forward-chaining and validation results.

Reference methods: `ridge_delta.py` (learned), `uncertainty_gate.py` (the fixed baseline),
`random_score.py` (sanity check). New methods are discovered automatically.
