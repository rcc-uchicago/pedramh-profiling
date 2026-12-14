# Would each candidate channel cost anything as a diagnostic? Three inference-only probes (prereg, 2026-12-02, before any number)

The user: "okay do them all as probes for all flux and previously mentioned channels that should be diagnostic".

**Follows:** `../flux_input_probe_2026-12-02` (7909986, valid). It found FLUX_PROBE=FLUXES_USED: FSNT U 11.7 and
FSNTOA 11.8 at 6 h, and every derived and near-surface channel USED. TMQ's and PSL's influence grows with lead time.
That probe could not separate cloud information from the sun-phase inconsistency of a 6-h-stale flux, and it measured
sensitivity, not skill or harm.

**Candidates:** FSNT, FSNTOA, TMQ, PSL, TREFHT, U10, RHREFHT, each alone and all seven together (ALL7).

**Shared setup** (as the input probe): D-eq e40 EMA, Z3 hook l15–17, dry air from config, t1-z3hypso a2ce6852c2ba,
16 ICs at 2044 frames 8 + 90k, 20 steps.

**Units:** core = PS and the 3-D T/U/V/RELHUM; errors are in δ units, area-weighted.

**Input space:** the job refuses to run unless the dataset's raw frame equals the flattened model input
(FLUX_DIAG_INPUT_SPACE), since parts B and C substitute raw frames.

## A. 24-h stale nudge (sun-consistent)

- **Nudge:** input c at the IC is replaced by its value 24 h earlier. The sun is in the same place; the clouds and
  weather are a day old.
- **Metric:** U24_c, the input probe's metric (core response per δ of nudge ÷ the median of the same 10 core
  references).
- **Rule:** with r = mean over FSNT and FSNTOA of U24/U6:
  - **FLUX24=CLOUD_INFO** if r ≥ 0.5: most of the 6-h response survives once the sun is consistent, so the model is
    reading state (cloud) information from the fluxes;
  - **FLUX24=SUN_PHASE** if r < 0.5: the 6-h number was mostly the inconsistent sun.

## B. Analog ablation: "act diagnostic"

- **Substitution:** at every step (IC included), input c is replaced by E3SM's **2043** value at the same frame: the
  same date and hour, bit-identical forcing, and no information about the current 2044 state. This is the closest an
  untrained model gets to "never reads c".
- **Metric:** cost_c = RMSE_core(ablated) ÷ RMSE_core(base) against 2044 truth, pooled over ICs. Reported at
  6 h / 24 h / 5 d, together with c's own-output ratio.
- **Classes, at 24 h:**

  | class | cost_c |
  |---|---|
  | CHEAP | ≤ 1.02 |
  | MODERATE | 1.02–1.05 |
  | COSTLY | > 1.05 |

- **References** for context: the same ablation on PS, T_l10, U_l10 and RELHUM_l10.
- **Pessimistic bound:** a model *retrained* without c can learn to use other channels instead, so CHEAP is strong
  evidence and COSTLY is weak.

## C. Truth forcing: do c's own errors leak into the core?

- **Substitution:** at every step, input c is replaced by E3SM 2044 truth instead of the model's prediction.
- **Metric:** gain_c = RMSE_core(forced) ÷ RMSE_core(base) at 5 d.
- **Classes:** **ERROR_PATH** if gain_c ≤ the median gain from truth-forcing the 4 core references (c's errors matter as
  much as a core channel's); **NEUTRAL** otherwise.
- **Caveat:** truth also injects information the model doesn't have, so this is an upper bound on harm.

## Per-channel call (fixed now; `DIAG_<c>=`)

| B | C | call |
|---|---|---|
| CHEAP | any | DROP_CANDIDATE |
| MODERATE | ERROR_PATH | DROP_CANDIDATE |
| COSTLY | NEUTRAL | KEEP_STATE |
| any other combination | | MIXED |

DROP_CANDIDATE means worth a diagnostic retrain arm; it is not an adoption. Adoption is only by a matched retrain under
the user's bar.

**VOID** if FLUX_DIAG_OK is missing or any error token is present.

## Predictions (main session, before data)

| | prediction | probability |
|---|---|---|
| A | FLUX24=CLOUD_INFO | 0.55 |
| B | FSNT/FSNTOA COSTLY | 0.4 |
| B | TMQ CHEAP | 0.5 |
| B | PSL CHEAP | 0.6 |
| B | ALL7 COSTLY | 0.6 |
| C | TMQ ERROR_PATH | 0.5 |
| C | PSL ERROR_PATH | 0.45 |
| C | FSNT ERROR_PATH | 0.3 |
| call | at least one candidate DROP_CANDIDATE | 0.8 |
| call | FSNT DROP_CANDIDATE | 0.4 |

## Not established

- 5-day leads only, no 30-yr roll.
- No retraining, so B is pessimistic.
- C conflates error removal with information injection.
- One model, one year, 16 ICs.
- The 2043 analog is one alternative year.

## Cost

One debug node, under 1 h (about 42 rolls per IC × 20 steps × 16 ICs).

## Addendum A1 (2026-12-03, after 7910187, before any number)

**7910187 is VOID.** It stopped at its own guard, `ERROR FLUX_DIAG_INPUT_SPACE dataset state != flattened input`, before
computing anything. A raw dataset frame `d[i][0]` is not the space (or shape) the model reads.

**Fix:** every substitute (the B analog, the C truth) and the truth used for RMSE now pass through the model's own input
pipeline, `cache_unpredicted_features` → `flatten_history` (`flat()`). That is how start() builds the IC and how the
input probe built its stale nudge. The job logs the raw vs flattened shapes (INPUT_SPACE, info only) and refuses to run
unless `flat()` equals start() at the first IC.

**Rules, classes, thresholds and predictions are unchanged.**
