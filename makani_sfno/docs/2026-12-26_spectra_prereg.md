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
