# P3 — regime-aware routing: results (train only)

Owner: christine · Branch: `p3-regime` · Harness: `router_harness.py` (unchanged)
Everything below uses **train outcomes only** (714 rows / 151 questions). Validation and test are used for
*one* thing: the market-uncertainty mix of their **covariates** (never outcomes, never a validation look).
No `final_run` has been made.

## Verdict in three lines

1. The regime **premise is real**: disagreement with the market predicts the routing gain when the market is
   decisive (rho +0.41 [+0.32, +0.50]) and carries **no signal** when it is unsure (-0.05 [-0.33, +0.26]).
2. The regime **methods do not cash it in**: every P3 variant is statistically indistinguishable from the
   zero-parameter market gate on CV, LOPO, forward chaining and repeated CV (all |diff| <= 0.002 Brier).
3. Under a **test-like market mix** (49 % unsure rows vs 12 % in train) every policy degrades by ~0.06 Brier and
   the market gate stays the best P3-family reference; only P1's `plugin_gate_blend` looks better (-0.005
   [-0.016, +0.006]). Best P3 variant under shift: `regime_pos`, +0.0015 [-0.0028, +0.0068] vs the gate.

## References (train, block rule top-20 % per model x date_partition)

| policy | Brier | route rate |
|---|---|---|
| always direct | 0.1427 | 0.000 |
| random, same budget | 0.1420 | 0.218 |
| uncertainty gate | 0.1317 | 0.218 |
| **market gate** (`direct_market_disagreement`) | **0.1186** | 0.218 |
| oracle (unattainable) | 0.0914 | 0.218 |

## 1. Premise: is the regime split justified?

Spearman with `brier_improvement`, question-clustered 95 % CI (`experiments/p3_step02_premise.py`):

| market regime (`external_market_uncertainty`) | rows | questions | rho(disagreement, Delta) | rho(agent uncertainty, Delta) |
|---|---|---|---|---|
| decisive (<0.1) | 487 | 103 | **+0.413 [+0.320, +0.503]** | +0.354 [+0.250, +0.458] |
| middle (0.1-0.4) | 143 | 30 | **+0.400 [+0.218, +0.581]** | +0.315 [+0.160, +0.464] |
| unsure (>=0.4) | 84 | 18 | **-0.047 [-0.332, +0.263]** | +0.257 [-0.022, +0.480] |

The premise holds. It also shows the weakness: the regime where the idea should pay off is the one with
84 rows / 18 questions, and there even the agent's own uncertainty is only weakly informative.

## 2. The covariate shift that motivates P3 (covariates only)

Question-level share of each regime:

| split | decisive (<0.1) | middle (0.1-0.4) | unsure (>=0.4) | mean market uncertainty |
|---|---|---|---|---|
| train | 68.2 % | 19.9 % | 11.9 % | 0.136 |
| validation | 32.4 % | 35.3 % | 32.4 % | 0.327 |
| test | 30.2 % | 20.9 % | **48.8 %** | 0.410 |

So the test set is dominated by the regime where the market gate's signal is dead. That is the entire case
for a regime-aware router — and it is a case that train CV *cannot* test directly.

## 3. Knob screen (cheap protocol: n_boot=200, 3 fold seeds; sorted by forward chaining)

| config | CV | CV - gate | forward | forward - gate | rep. CV | rep. CV - gate |
|---|---|---|---|---|---|---|
| regime_gated soft a=0.1..3 | 0.1184 | -0.0002 | 0.1318 | -0.0016 | 0.1194 | +0.0008 |
| regime_switch a=1-10, lo=.15 hi=.45 | 0.1180 | -0.0007 | 0.1327 | -0.0007 | 0.1188 | +0.0002 |
| regime_ridge a=100 | 0.1191 | +0.0005 | 0.1328 | -0.0006 | 0.1203 | +0.0017 |
| regime_ridge lo=.15 hi=.45 (default) | 0.1188 | +0.0001 | 0.1330 | -0.0004 | 0.1203 | +0.0016 |
| regime_quad a=10 | 0.1191 | +0.0004 | 0.1333 | -0.0001 | 0.1193 | +0.0006 |
| regime_gated **hard** t=0.3 | 0.1200 | +0.0013 | 0.1339 | +0.0005 | 0.1206 | +0.0019 |
| regime_pos a=1 | 0.1182 | -0.0005 | 0.1348 | +0.0014 | 0.1186 | -0.0001 |
| regime_three a=1 | 0.1218 | +0.0031 | 0.1356 | +0.0022 | 0.1234 | +0.0048 |

What the screen shows:

* **No knob matters.** Ridge strength is flat from 0.1 to 3 (soft) and the switch position barely moves anything.
* **A hard switch is worse** than the smooth one at every threshold (+0.001 to +0.003 CV).
* **Three regimes are clearly worse** (+0.003 CV, +0.002 forward): splitting 84 unsure rows into finer regimes
  only buys variance.
* **A continuous mu^2 basis** is neutral: the regime effect is not a smooth drift, it is "decisive vs not".
* Dropping the model dummies *looks* slightly worse (+0.0017 CV) although they cannot change a decision:
  ridge shrinkage couples coefficients, so removing block-constant columns changes how hard the remaining
  ones are shrunk. Small, but worth knowing when reading such ablations.

## 4. Finalists under the full protocol (n_boot=2000; method minus reference, negative = better)

Selection was fixed in advance: forward-chaining Brier. Finalists: `regime_switch` (a=10, lo=0.15, hi=0.45)
and `regime_pos` (a=1); tutorial baselines shown for context.

| method | CV | LOPO | Forward | Rep. CV | vs market gate (CV) | vs gate (forward) | vs gate (rep.) |
|---|---|---|---|---|---|---|---|
| regime_switch | 0.1180 | 0.1182 | 0.1327 | 0.1189 | -0.0007 [-0.0067, +0.0062] | -0.0007 [-0.0104, +0.0088] | +0.0003 |
| regime_pos | 0.1182 | 0.1180 | 0.1348 | 0.1188 | -0.0005 [-0.0044, +0.0032] | +0.0014 [-0.0042, +0.0067] | +0.0002 |
| regime_gated (P3b, a=1) | 0.1184 | 0.1164 | 0.1318 | 0.1192 | -0.0002 [-0.0047, +0.0049] | -0.0016 [-0.0072, +0.0035] | +0.0006 |
| regime_ridge (P3a, a=10) | 0.1188 | 0.1163 | 0.1330 | 0.1210 | +0.0001 [-0.0033, +0.0038] | -0.0004 [-0.0070, +0.0056] | +0.0023 |

`regime_switch` is ahead of the gate in 3 of 3 schemes but the CI is never entirely below 0; `regime_pos` is
ahead in 2 of 3. All four are, for practical purposes, the market gate with extra parameters.

## 5. Does the regime idea survive a test-like market mix?

**Simulation** (`experiments/p3_step04_shift.py`): resample whole questions (all five agent rows together)
inside the three regimes so that the mix matches the target split, keep the out-of-fold scores, and re-apply
the official per-block rule on each resampled frame (500 resamples). This changes *which* rows sit in a block,
so it changes decisions, not only weights.

| policy | train mix | validation mix | **test mix** | test-mix vs market gate [95 % CI] |
|---|---|---|---|---|
| always direct | 0.1432 | 0.1848 | 0.1979 | +0.0190 [+0.0069, +0.0323] |
| uncertainty gate | 0.1333 | 0.1764 | 0.1907 | +0.0118 [-0.0025, +0.0261] |
| **market gate** | 0.1194 | 0.1616 | **0.1789** | — |
| regime_gated | 0.1210 | 0.1651 | 0.1840 | +0.0051 [-0.0027, +0.0135] |
| regime_ridge | 0.1219 | 0.1679 | 0.1855 | +0.0066 [-0.0042, +0.0178] |
| regime_quad | 0.1211 | 0.1660 | 0.1842 | +0.0053 [-0.0029, +0.0126] |
| regime_switch | 0.1213 | 0.1651 | 0.1828 | +0.0039 [-0.0073, +0.0160] |
| regime_iw (weighted to test mix) | 0.1213 | 0.1662 | 0.1851 | +0.0062 [-0.0013, +0.0142] |
| **regime_pos** | 0.1200 | 0.1627 | **0.1804** | +0.0015 [-0.0028, +0.0068] |
| **plugin_gate_blend (P1)** | 0.1167 | 0.1570 | **0.1736** | **-0.0053 [-0.0160, +0.0055]** |
| ridge_delta | 0.1213 | 0.1631 | 0.1806 | +0.0017 [-0.0095, +0.0139] |

**Importance-weighted loss** (fixed CV decisions, rows reweighted to the target regime mix) gives the same
ordering: on the test mix, market gate 0.1769, regime_pos 0.1705, plugin_gate_blend 0.1674, regime_switch 0.1783.

**Unsure-market subset** (market uncertainty >= 0.3; 123 rows / 26 questions; decisions from the full-train
block rule) — this is where a regime method should shine:

| policy | Brier on subset | rows routed in subset |
|---|---|---|
| always direct | 0.2417 | 0 / 123 |
| uncertainty gate | 0.2262 | 43 |
| market gate | 0.2231 | 30 |
| regime_gated | 0.2248 | 47 |
| regime_ridge | 0.2198 | 47 |
| regime_switch | 0.2277 | 29 |
| regime_iw | 0.2210 | 51 |
| **regime_pos** | **0.2102** | 43 |
| plugin_gate_blend (P1) | 0.2122 | 33 |
| ridge_delta | 0.2231 | 35 |

So P3 does help *inside* the unsure regime (`regime_pos`: -0.013 vs the gate, `plugin_gate_blend`: -0.011),
but the gain does not survive as an overall improvement, because the top-20 % budget forces the same number of
routes per block and the method spends them differently.

## 6. What the sign constraint does (why `regime_pos` is the safest P3 variant)

Fitted coefficients on all of train (standardised), `regime_gated` vs `regime_pos`:

| term | regime_gated (free) | regime_pos (>= 0) |
|---|---|---|
| dis | +0.1006 | +0.0694 |
| dis * m | -0.0310 | 0.0000 (bound) |
| u | -0.0380 | 0.0000 (bound) |
| u * m | +0.0474 | +0.0162 |

The unconstrained fit gives **negative** coefficients to "disagreement when the market is unsure" and to
"agent uncertainty when the market is decisive" — the two signs the story says should be positive. The
constraint removes them and keeps exactly the interpretable core: *route on disagreement with the market, plus
the agent's own uncertainty scaled by how unsure the market is.* Across 25 refits (5 seeds x 5 folds) the free
fit keeps those negative signs in 96-100 % of folds, i.e. they are stable but substantively wrong, which is why
they are the first thing to drop rather than to trust.

## 7. Recommendation to the team

* **P3 entry for the final comparison: `regime_switch` (2 coefficients) or `regime_pos` (sign-constrained).**
  Both are within noise of the market gate on every train-only scheme; `regime_pos` is the better one on the
  unsure-regime subset and under the test-like mix, `regime_switch` the better one on forward chaining.
* **Do not claim a gain over the market gate.** The honest P3 contribution is the mechanism (premise +
  shift quantification), not a lower CV number.
* **Use the shift simulation as the P3 argument**, and say plainly that it isolates the *mix* effect: it reuses
  train questions, so it cannot reproduce the later periods' questions.
* **Watch P1.** `plugin_gate_blend` is the only method that is better than the market gate under the test-like
  mix (-0.005 [-0.016, +0.006]) and it is also better on the unsure subset. If one method has to be the final
  router, the evidence currently favours P1's blend over any P3 variant.
* **Do not spend a validation look on P3 alone** until the team picks one method; nothing here would justify
  spending it.

## 8. Two-sentence explanation (checklist item)

*Regime-aware routing splits rows by how sure the market is: when the market is decisive, disagreement between
the agent's direct forecast and the market is the best routing signal, and when the market is unsure that
signal disappears (measured: rho +0.41 in decisive rows, -0.05 in unsure rows). A regime-aware router learns
separate coefficients for the two situations and hands over to the agent's own uncertainty when the market is
unsure — which matters because the test period is 49 % unsure rows against 12 % in train.*

## 9. Reproduce

```bash
python experiments/p3_step01_baselines.py    # tutorial P3a/P3b, four schemes, logs CV rows
python experiments/p3_step02_premise.py      # per-regime correlations, mix by split, coefficient stability
python experiments/p3_step03_sweep.py        # knob screen (21 configs), logs CV rows
python experiments/p3_step04_shift.py        # shift simulation, importance-weighted loss, unsure subset
python experiments/p3_step05_finalists.py    # finalists, full protocol, logs CV rows
```

Total runtime a few seconds per step on a laptop. All rows appended to `results/experiments.csv`
(owner `christine`).

## 10. Caveats

* Train only. No validation or test outcome was read; the only validation/test information used is the
  covariates' market-uncertainty mix, in steps 2 and 4.
* The shift simulation reuses train questions, so it measures the *mix* effect, not the later periods.
* The unsure regime has 84 rows / 18 questions: its coefficients are the least reliable in the project, and
  that is precisely why the constraint and the shrinkage matter.
* OOF scores of different folds come from different fitted models (harness-documented approximation); the
  repeat over 5 fold seeds shows the conclusion does not depend on the split.
* Knob selection used forward chaining as pre-declared; CV and repeated CV are reported next to it as checks,
  not as selection criteria.
