# Does the model use the ocean? SST input test: pre-registration (2026-12-19)

Written before any number below exists.

**Background:**
- The ±2 K ocean tests (O4, study 11) found a weak response: the air over the ocean warmed 0.48 K above a sea surface
  2 K warmer, a slope of about 0.24.
- The SST input repeats one year, so replacing it with its climatology would change nothing.
- This test instead alters the ocean the model sees in two ways, and asks how far the forecasts and the simulated air
  temperature follow.

**Model:** the December model, EMA weights of `ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1/ckpt_mp0_v39.tar`, with
height fix 15:16:17 and the dry-air correction.

## Arms

The SST and sea-ice channels are changed together; everything else is untouched (`sst_perturbed_rollout.py`,
`SST_MODE`). The forcing is identical in every year, so one year's forcing defines every year.

- **ctrl:** the real forcing.
- **annual:** each point's SST and sea ice replaced by their annual means, so the ocean has no seasonal cycle.
- **shift6:** SST and sea ice taken from the same point half a year (730 six-hourly frames) later, so the ocean is in
  the opposite season.

## Tests

### S1. Short forecasts

- **Forecasts:** 3-day forecasts (12 steps, a snapshot every step) from the 16 held-out start dates (frames 56, 236,
  416, 596, 780, 960, 1148 and 1328 of 2048 and 2049), for each arm.
- **Ratio:** RMSE(arm) / RMSE(ctrl) per field at 6, 24 and 72 h, each the mean over the 16 starts. Reported as the
  median over the 99 fields, plus TREFHT, TMQ, PRECT and T_l17.
- **Rule for each altered arm:**
  - **USES_SST** if the median ratio at 72 h is ≥ 1.05 or the TREFHT ratio at 72 h is ≥ 1.10;
  - **IGNORES_SST** otherwise.

### S2. The simulated air over the ocean

- **Runs:** 8 runs per arm from the 30-year test's alternative start dates, to the end of 2049. Monthly maps are kept.
- **Months analysed:** January 2046 to December 2049.
- **Open ocean:** land fraction < 0.5 and annual-mean sea-ice fraction < 0.15.
- **Slope, per run:** pair each altered run with the ctrl run of the same start. Then
  slope = Σ w ΔT ΔS / Σ w ΔS², summed over open-ocean points and months, where:
  - ΔT is the change in monthly TREFHT;
  - ΔS is the change in monthly SST that the arm imposes;
  - w is the area weight (cos latitude).
- **Measurement:** the mean over the 8 runs, with a 95% t-interval.
- **Physical expectation:** close to 1. Over open ocean, near-surface air temperature follows SST, with an air-sea
  difference of about 1 K.
- **Rule for each altered arm:**
  - **FOLLOWS** if the slope is ≥ 0.7;
  - **WEAK** if it is in [0.3, 0.7);
  - **IGNORES** if it is < 0.3.
- **For comparison (information):** the O4 +2 K slope, 0.48 / 2 = 0.24.
- **Annual arm, also (information):** the seasonal amplitude (maximum minus minimum of the 2046-2049 mean annual cycle)
  of TREFHT over open ocean, annual / ctrl, area-weighted mean over open ocean.

## What the write-up may say

- "The model largely ignores the ocean" only if S2 is IGNORES or WEAK for both altered arms.
- "Short forecasts do not depend on the ocean" only if S1 is IGNORES_SST for both altered arms.
