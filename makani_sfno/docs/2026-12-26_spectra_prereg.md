# Spatial power spectra of the 30-year simulations: pre-registration

**Written 2026-12-26, before any spectrum of the December model has been computed.** The code is
`thirty_year_test/spectra.py`; the bars below are its constants. The user approved building the tool
and running it on the December model.

## The question

The December model's heavy rain is 7-13 % too weak, and its rain tail about 10 % too narrow, in both
training seeds. Two explanations predict different spectra:
- **Resolution.** `scale_factor: 3` limits the network's spectral layers to degrees below 60. Finer
  scales pass only through the pointwise encoder and decoder and the input skip. This predicts
  missing power from degree 60 up, and about the right power below.
- **The squared-error loss.** Predicting the conditional mean smooths everything that is hard to
  predict. This predicts missing power that starts below degree 60 and grows with degree.

## What is run

- **Models:** the December recipe at epoch 40, EMA weights, height fix 15-17, dry-air fix on. Seed 1
  (`ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1`) and seed 2
  (`ez_z3diag_4n_b32_e60_scratch_fp32_nf4_seed2`, `ckpt_mp0_v39`).
- **Simulations:** 4 per seed, 2045-2074, from the alternative start dates 0, 3, 5 and 6 (15 October
  2042, 15 July 2043, 15 January 2044, 15 April 2044). One node, one job.
- **E3SM:** 2015-2044, the same frames of each year.
- **Sampling:** every 9th 6-hourly frame of each year (163 a year, all four times of day in turn).

## What is measured

For each of the 99 fields and each 5-year block:
- **total power** P(l): the sum over m of |a_lm|^2, averaged over frames;
- **stationary power** S(l): the same for the block-mean field (terrain, coastlines);
- **transient power** T(l) = P(l) - S(l): the weather. The diagnosis below uses T, because stationary
  power at small scales is mostly terrain that the model receives as an input.

E3SM is the mean of its six blocks; the model is the mean of its last two blocks (2065-2074) and of its
simulations. A band ratio is the model's power summed over the band, divided by E3SM's.

**Bands:** 10-39, 40-59, 60-88. Degrees 89-179 are plotted but not used: on this 180-row grid the
latitude integral is exact only for products of degrees up to 179, so above 89 the spectrum is
approximate.

**Transform:** the rows sit at 89.5, 88.5, ... degrees, without rows at the poles, so the integral uses
Fejer's first rule. torch-harmonics' `equiangular` grid assumes rows at the poles and is not used.

## Reading the December model

Applied to the transient ratio, for each field. DEFICIT is below 0.9, EXCESS above 1.1, OK in between.

| 10-39 | 40-59 | 60-88 | class | reading |
|---|---|---|---|---|
| OK | OK | OK | `NO_DEFICIT` | smoothing does not explain the errors; neither a finer grid nor a spectral loss is supported |
| OK | OK | DEFICIT | `FROM_60` | consistent with the resolution limit; supports pre-registering a finer internal grid |
| OK | DEFICIT | any | `FROM_40` | ambiguous: the last degrees below a cut-off can suffer too |
| DEFICIT | any | any | `BROAD` | not the resolution limit alone; consistent with the loss, or with a wrong climate |
| any EXCESS, no DEFICIT | | | `EXCESS` | too much small-scale power: noise or ringing |
| anything else | | | `MIXED` | reported as it is |

- **The headline is rain (`PRECT`).** All fields are tabulated.
- **A class stands only if both seeds give it.** Otherwise it is `SEEDS_DISAGREE`.
- **Also reported, not gated:** the step at the cut-off, ratio(60-64) / ratio(55-59). A resolution limit
  should give a visible step at exactly 60.

A spectrum shows where power is missing, not why. `FROM_60` or `BROAD` ranks the next experiment; it does
not prove a cause. Weak heavy rain can also come from a drier tropical climate, which this does not test.

## Predictions, made now

- **P1:** PRECT is `BROAD` or `FROM_40`, with a 60-88 ratio below 0.8. Moderate confidence.
- **P2:** the upper-air fields (T, U, V, Z3) are closer to 1 than PRECT in all three bands.
- **P3:** a step below 0.9 at degree 60 in PRECT. Low confidence.

## T3 of the CRPS plan

The plan's T3 (a) asks for total power above degree 60 in [0.7, 1.3] of E3SM's (median over fields) and
"closer to 1 than the December model's", with no noise margin. The margin is fixed here, as a rule, before
any spectrum exists; job results only fill in the numbers:
- **m** = the median over the 99 fields of the total-power ratio in degrees 61-88, years 21-30.
- **D** = |ln m|. **D_dec** = the mean of D over the two December seeds.
- **u** = the RMS over the 99 fields of ln ratio(seed 2) - ln ratio(seed 1).
- **T3 (a) passes if** m is in [0.7, 1.3] **and** either D < D_dec - 2u, or m is in [0.9, 1.1] and
  D <= D_dec + 2u. The second case is there because a December model already near 1 leaves no room to be
  2u closer.
- **T3 (b)** is unchanged: the median over fields of |ln(power in years 1-5 / power in years 26-30)|, same
  degrees, at most ln 1.1.

## Mechanics: must hold before any number is read

- **M1** `SPECTRA_SELFTEST_OK`: exact answers for single harmonics; Parseval's identity; a random field's
  coefficients recovered to 1e-9 for degrees up to 89; aliasing from degrees 90-179 below 5 % in each band
  for a realistic spectrum; a known filter recovered and classified; the frame sampling of the writer.
- **M2** `SPECTRA_REF_OK`: E3SM 2015-2044, 163 frames in each year, all finite.
- **M3** `SPECTRA_RUN_OK` for 8 of 8 simulations: 6 blocks of 815 frames, all finite.
- **M4** the measurement does not change the simulation: it reads a copy of each prediction.
- **E3SM's own spread:** the range of its six 5-year blocks around their mean is reported. If it exceeds
  5 % in a band for PRECT, the 0.9 / 1.1 bars are too tight for that band and it is reported, not classed.

## Not established by this

- Any cause (above), or anything about forced response.
- Whether a finer grid would fix rain: that needs a training run with its own pre-registration.

---

# Readout (2026-12-26, added after the run; everything above is unchanged)

Jobs 8093686 (preparation) and 8093714 (run), `SPECTRA_TEST_OK`, 8 of 8 simulations. Results:
`runs/makani_eval/spectra_2026-12-26/score/` (`spectra.json`, `summary.md`, `spectra_curves.npz`).
A first preparation job (8093664) stopped in the self-test before any spectrum was computed: the test asked
for zero stray power at degrees where the integral is not exact. Only the test was changed (`d2d2009e`).

**Rain is `BROAD` in both seeds: the resolution limit alone does not explain it.** Transient power,
model / E3SM, seed 1 / seed 2:

| 10-39 | 40-59 | 60-88 | step at 60 |
|---|---|---|---|
| 0.883 / 0.870 | 0.697 / 0.688 | 0.490 / 0.484 | 0.899 / 0.900 |

- The ratio falls below 0.9 at degree 22 / 20 and keeps falling smoothly. E3SM's own 5-year blocks differ
  by at most 1.0 % in these bands.
- The model lacks 26.5 % / 27.4 % of E3SM's transient rain power (degrees 1-179). Of E3SM's total, about 11
  points are missing below degree 60 and 16 above; the 9 points above 88 are approximate.

**Over the 99 fields:** 36 `BROAD`, 46 `FROM_40`, 16 `EXCESS`, 1 `SEEDS_DISAGREE`; none `NO_DEFICIT` or
`FROM_60`.

**The cut-off does mark other fields.** Not a pre-registered test, read from the curves:
- Winds drop at degree 60: the ratio at 60 over that at 59 is below 0.9 in 24 of 36 U and V fields
  (median 0.76 / 0.79).
- PS, PSL and most Z3 levels have too much power from 60 up (PSL 3.3x / 2.8x, PS 7.5x / 3.5x, Z3_l12
  3.9x / 5.2x in 60-88). The amplitude is small: for PSL 40 / 37 Pa RMS against E3SM's 22, where the whole
  transient field has 838.

**Predictions:**
- **P1 held:** `BROAD`, 60-88 ratio 0.49 / 0.48.
- **P2 failed:** the upper-air fields are not closer to 1 than rain in all bands. In 40-59 the T, U, V medians
  are 0.55, 0.51, 0.47 (seed 1) against rain's 0.70.
- **P3 not met:** 0.8988 / 0.9005 straddle the bar. The same ratio at degrees 45-55 is already
  0.95-0.96, so rain has a kink at 60, not a clear step.

**T3 of the CRPS plan:** m = 0.404 / 0.400, D_dec = 0.911, u = 0.0886. December fails T3 (a) and passes
T3 (b) (0.003 / 0.003, bar 0.095). D < D_dec - 2u means m > 0.480, so the plan's own floor of 0.7 is what
binds. The median over fields can hide the Z3 excess, so the per-field table must be read with it.

**What it supports:** first a change to how the model is trained (the CRPS run tests one), since much of the
loss is at scales the network does resolve. A finer internal grid stays a separate candidate, mainly for upper-air
winds and the pressure/height noise. Neither cause is proven here.

**Correction 2026-12-27 to "The question" (the text above the line is left as written).** Its first sentence gives
one range for both training runs. Heavy rain is 7-13 % too weak in the first December training run and 8-14 % in the
second (the four rain metrics of each run's `extremes/extremes.json`, bias divided by E3SM's mean), and the rain tail
is 9 % and 10 % too narrow (tail-width index 0.907 and 0.897). All five extremes scorecards are in
[the extremes page](2026-12-22_december_extremes/README.md#five-scorecards-added-2026-12-27).
