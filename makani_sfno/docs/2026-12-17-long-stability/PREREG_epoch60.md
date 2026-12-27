# Does training to epoch 60 help or hurt? Pre-registration (2026-12-27)

Written before any number below exists. The user asked for both tests: the training-years-against-unseen-years
forecasts at epochs 40 and 60, and the matching 30-year comparison.

**Known already:** in this run the validation loss (2045-2047, averaged weights) is 0.01838 at epoch 40 and 0.01780
at epoch 60. In the run with four surface inputs hidden (seed 2), the 30-year error against a common reference was
+2.65 % at epoch 40 and +4.23 % at epoch 60.

## What is compared

One training run, `ez_z3diag_4n_b32_e60_scratch_fp32_nf4_seed2` (the December recipe, seed 2), at epoch 40
(`ckpt_mp0_v39`) and epoch 60 (`ckpt_mp0_v59`): averaged weights, height fix 15-17, dry-air fix on. The learning
rate restarts every 20 epochs, so both checkpoints sit at the same point of their cycle.

## Test A: 10-day forecasts, training years against unseen years

Start dates, leads, scores and statistics are those of [`PREREG_forecast_skill.md`](PREREG_forecast_skill.md)
(16 starts in 2048-2049, 32 in training years), with its stored monthly climatology.

- **A1, the gap** (unseen / training error, median over 99 fields), epoch 60 minus epoch 40 at day 3, with a paired
  bootstrap 95 % interval: `LARGER`, `SMALLER` or `SAME` (the interval contains 0).
- **A2, unseen-year error**, epoch 60 against epoch 40, RMSE paired by start, t-tests with Benjamini-Hochberg at
  q = 0.05, at days 3 and 5:
  - `HARMFUL`: at both leads more fields are worse than better, and the median change is above 0;
  - `STILL_IMPROVING`: at both leads more fields are better than worse, and the median change is below 0;
  - `NO_CLEAR_CHANGE`: anything else.

Only `HARMFUL` is overfitting in the usual sense. `LARGER` alone is a wider generalization gap.

## Test B: the 30-year climate

The standard 30-year test at epoch 60, 8 simulations from the alternative start dates, compared with the same run's
stored epoch-40 test (`E-eq-hooktrain-s2-e40-extremes-1224`): the median change of the 2065-2074 error over the 99
fields, and the numbers of fields better, worse and not clearly different.

- **`WORSE`**: median change above 0 and more fields worse than better. **`BETTER`**: the reverse.
  **`NO_CLEAR_CHANGE`**: anything else. A run that becomes unstable is `WORSE`.
- For scale: a new seed alone changed the median by +1.43 % (0 better, 20 worse).
- **Extremes:** the three gated ratios R (hot-day q99.9, cold-night q0.1, rain q99.9) are reported at both epochs; a
  difference below 0.09 (twice the scorecard's noise unit of 0.045) is not called a change.

## Predictions

- **P1:** A1 is `LARGER` (day-3 gap about 1.45). Moderate confidence.
- **P2:** A2 is not `HARMFUL`. Moderate confidence.
- **P3:** B is `WORSE`, by 0-3 %. Low confidence.

## What this may and may not decide

- 2048-2049 is the held-out test set, so Test A describes the two checkpoints; it does not select one.
- One training run. The December model (seed 1) has no epoch 60, so no outcome here replaces it. If B is
  `BETTER`, the next step is a second 60-epoch seed, not a promotion.
- Nothing about forced response.

## Mechanics

`FORECAST_SKILL_OK` with 48 of 48 forecasts per checkpoint, `THIRTY_YEAR_TEST_OK` with 8 of 8 simulations, and
`EXTREMES_TEST_OK`. The December model's stored scores (`skill_dec_e40.npz`) are read again by the same analysis and
must give its earlier day-3 gap of 1.380.

---

# Readout (2026-12-27, added after the runs; everything above is unchanged)

Jobs 8096300 (`THIRTY_YEAR_TEST_OK`, 8 of 8, none unstable), 8096360 (`FORECAST_SKILL_OK`, 48 of 48 forecasts for both
checkpoints) and 8096443 (`EXTREMES_TEST_OK`). The December model's stored day-3 gap was reproduced (1.380).

| test | result | class |
|---|---|---|
| A1, day-3 gap | 1.375 at epoch 40, 1.415 at epoch 60: +0.040 [+0.028, +0.049] | `LARGER` |
| A2, unseen-year RMSE | day 3: 26 fields better, 1 worse, median -0.8 %; day 5: 15 better, 0 worse, median -0.2 % | `STILL_IMPROVING` |
| B, 30-year climate | median +0.40 %; 3 better, 0 worse, 96 no clear change | `NO_CLEAR_CHANGE` |

| gated extreme, R | epoch 40 | epoch 60 | by the 0.09 rule |
|---|---|---|---|
| hot days q99.9 | 3.10 | 2.97 | better |
| cold nights q0.1 | 2.45 | 2.32 | better |
| rain q99.9 | 1.88 | 1.89 | no change |

All three stay above the 1.5 target. Heavy rain is still 4.3 mm/day too weak, with a narrow tail (index 0.90).

**Predictions:** P1 held in direction (the gap is 1.415, not 1.45). P2 held. P3 failed: the 30-year climate did not get
worse, unlike the hidden-inputs run, whose error against a common reference rose from +2.65 % to +4.23 %.

**Reading:** training from epoch 40 to 60 widened the generalization gap without harming unseen years. It bought
slightly better forecasts and temperature extremes, nothing for heavy rain and no clear change in climate. One seed.
