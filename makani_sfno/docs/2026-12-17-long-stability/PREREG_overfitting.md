# Is the December model overfitting? Pre-registration (2026-12-16)

Written before any of the numbers below exist. The 100-year tests (study 11) found no drift at all. The user asked
whether that means overfitting. This file fixes the tests and their thresholds before computing them.

**What is already known (not a result of these tests):**
- The training data is E3SMv3's SSP2-4.5 AMIP run with one year of sea-surface temperature repeating
  (`E3SMv3_SSP245AMIP_CTL_SST0051_REST0101`). The model's 7 forcing inputs (land-sea mask, topography, glacier,
  vegetation, SST, sunlight, sea ice) are therefore the same in every year, so the model cannot tell one year from
  another. The jobs check this (O0).
- E3SM's slow changes over 2015-2049 come from greenhouse gases and aerosols, which the model never sees.
- The 30-year and 100-year scores measure distance from the 2015-2044 climate, which is also the training period.

**Models:**
- December model: `ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1`, EMA weights of `ckpt_mp0_v39.tar`.
- Four surface variables hidden (SD): `ezsd_z3diag_sfcmask_4n_b32_e40_scratch_fp32_nf4_seed1`, EMA weights of
  `ckpt_mp0_v39.tar`.
- Both use height fix 15:16:17 and the dry-air correction, as in their 100-year tests.

**Common definitions:**
- Error = area-weighted (cos latitude) RMS difference over the globe, per field, in physical units: the 30-year test's
  `pattern_rmse`.
- C = E3SM's 2015-2044 climate (`stats/time_means.npy`).
- L = E3SM's 2045-2049 climate: the mean of all 6-hourly frames of the validation and test years.
- Fields: the 99 model outputs.

## O0. Forcing check (information)

The largest |forcing(2015) − forcing(2049)| over all 7 channels, at frames 0, 700 and 1400. It is expected to be 0.

## O1. Training years against held-out years (the classic overfitting test)

- **Forecasts:** 3-day forecasts (12 steps of 6 h) from each start date, through the same rollout code as the 30-year
  tests.
- **Start dates:** frames 56, 236, 416, 596, 780, 960, 1148 and 1328 of each year.
  - Training years 2018, 2026, 2034 and 2042: 32 starts per model.
  - Held-out years 2048 and 2049: 16 starts per model. These are test years, never used in training or in choosing a
    checkpoint.
- **Error:** each forecast's error against E3SM at leads 6 h, 24 h and 72 h. The group error is the mean over the
  group's starts.
- **Gap ratio** = held-out group error / training group error, per field and lead. The summary is the median over the
  99 fields.
- **Interval:** 95% bootstrap interval (2000 resamples of starts within each group, seed 0).
- **Null, for scale:** training years (2018, 2034) against (2026, 2042), computed the same way.
- **Rule:**
  - **OVERFIT** if at any lead the median ratio is ≥ 1.10 and the lower bound of its 95% interval is > 1.05.
  - **GENERALIZES** if at all three leads the median ratio is ≤ 1.05.
  - **INCONCLUSIVE** otherwise.

## O2. The climate in the held-out years

- **Model climate:** for each of the 8 runs of each 100-year test, M = the mean of its 2045-2049 yearly maps.
- **Per field:**
  - e_held = error(M, L) and e_train = error(M, C), each the median over runs;
  - d = error(L, C), how far E3SM's own held-out climate is from its training climate;
  - n = the noise in a 5-year mean, from the spread of E3SM's five yearly maps: sqrt of the area mean of
    var_years / 5 (information).
- **Summaries:** the median over fields of e_held / e_train and of e_train / d.
- **Rule:**
  - **PINNED** if the median e_train / d is < 0.5. The model's 5-year climate would then sit less than half as far
    from the training climate as E3SM's own 5-year climate does.
  - **GENERALIZES** if it is not PINNED and the median e_held / e_train is ≤ 1.25.
  - **INCONCLUSIVE** otherwise.

## O3. The 100-year stability against E3SM's held-out climate

- **New error:** for each 100-year run, each year's error against L instead of C.
- **Error drift:** computed with rule B of study 11 (`long_stability.py`): the slope over 2050-2144 in % of the
  2050-2059 level per century. It is STABLE if the 90% interval lies within ±5, and DRIFTING if the 95% interval
  excludes 0 with Benjamini-Hochberg q < 0.05.
- **Level:** the median over fields of error vs L / error vs C at the 30-, 60-, 75- and 100-year decades (information).
- **Rule:**
  - **ROBUST** if no field of either model is DRIFTING.
  - **CHANGED** otherwise (the drifting fields are listed).

## O4. Response to a warmer and a cooler ocean

- **Change:** SST is raised by ΔK over open ocean, SST + ΔK × (1 − land fraction) × (1 − sea-ice fraction), and never
  lowered below −1.8 °C. Sea ice, land and everything else are unchanged.
- **Arms:**
  - December model: +2 K and −2 K;
  - SD: +2 K.
- **Runs:** the 30-year test's 8 alternative start dates (2042-2044), run to the end of 2049.
- **Analysis:** years 2046-2049 (at least 1.4 years after each start). Each run is paired with the same run of the
  model's 100-year test (same start state, real forcing), over the same years.
- **Expected for +2 K:** these are standard results of uniform-SST-warming (AMIP+4K-type) experiments, scaled to 2 K
  over 65% of the globe.
  - **a.** Global-mean 2-m temperature warms by +1.5 to +3.0 K.
  - **b.** Global column water vapour rises by +8% to +20% (about 7% per K).
  - **c.** Global precipitation rises by +1% to +10%.
  - **d.** In the tropics (30°S-30°N), level 10 (about 300 hPa) warms more than level 17, with a ratio > 1.2.
- **Measurement:** the mean over the 8 paired runs, with 95% t-intervals.
- **Rule for each +2 K arm:**
  - **RESPONDS** if a-d all hold.
  - **PINNED** if the 2-m temperature warms by < 0.5 K.
  - **UNPHYSICAL** otherwise.
- **Rule for the −2 K arm:**
  - **PINNED** if |ΔTREFHT| < 0.5 K.
  - **SYMMETRIC** if −ΔTREFHT(−2 K) / ΔTREFHT(+2 K) is in [0.5, 2.0].
  - **ASYMMETRIC** otherwise.
- A run that does not finish is reported as such: it is a result, not a failure of the test.

## What the write-up may say

- "Overfitting" only if O1 is OVERFIT.
- "Pinned to its training climate" only if O2 or O4 is PINNED.
- "The 100-year stability holds against a fairer reference" only if O3 is ROBUST.
