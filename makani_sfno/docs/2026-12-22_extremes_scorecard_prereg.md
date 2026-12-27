# Extremes scorecard: pre-registration

**Written 2026-12-22, before any extremes number of any model has been computed.** The code is
`thirty_year_test/extremes.py`, and the bars below are its constants. Nothing here is to be moved
after a result exists (CLAUDE.md #1, #11). The user decides whether a verdict changes what we do.

## Why

The project is an emulator of E3SM under solar radiation modification. The test it names is the
representation of changes in **regional weather extremes**. Every 30-year score so far is a
yearly-mean map, and the simulation files are deleted after scoring, so no model has ever had
its extremes measured. This scorecard measures them:
- first for the December model (the deterministic baseline);
- then for every model that follows, starting with the CRPS ensemble (its plan's T4 is defined
  through this scorecard).

## What is measured

**Daily fields.** Model and E3SM are treated alike. Each comes from the four 6-hourly frames
4d..4d+3 of noleap day d:

| field | from | reduction | units |
|---|---|---|---|
| TX | TREFHT | daily maximum | K |
| TN | TREFHT | daily minimum | K |
| PR | PRECT | daily mean | mm/day |
| WX | U10 (wind speed) | daily maximum | m/s |
| PN | PSL | daily minimum | hPa |

The four instantaneous samples give a daily maximum lower than E3SM's true one. That
understatement applies to model and truth alike, so it cancels in the comparison.

**Samples.**
- **Model:** the 30-year test's 8 simulations, years 2045-2074 (2050 onward repeats the 2049
  forcing), pooled. Complete simulations only; at least 4.
- **E3SM:** the training years 2015-2044, as for the yearly-mean test.

**22 metrics, per grid cell:**
- tail quantiles of all days:
  - TX, PR, WX: q99 and q99.9;
  - TN, PN: q1 and q0.1;
- the mean yearly extreme: TXx, TNn, Rx1day, WXx, PNn;
- its 20-year return level: a GEV fitted by L-moments (Hosking 1990; minima by negation);
- **HW:** the longest yearly run of days with TX above E3SM's local 90th percentile of TX;
- **CDD:** the longest yearly run of days with PR below 1 mm/day.

**Score.** For each metric:
- **R** = RMS_w(model - E3SM) / floor, with cos(latitude) area weights.
  - floor = RMS_w(E3SM odd years - E3SM even years) x sqrt((1/n_model + 1/30) / (2/15)), where
    n_model is the number of model years (240 for 8 x 30).
  - The odd/even split keeps E3SM's slow drift out of the noise estimate.
  - R is about 1 for a model whose metric differs from E3SM only by sampling.
- **Classes:** CONSISTENT R <= 1.5, BIASED 1.5 < R <= 3, POOR R > 3.
- **Also reported:** the signed area-mean bias.

**Tail-width index TI**, per field: the area-weighted median over cells of the model's tail width
divided by E3SM's.
- Width = q99.9 - q50 for TX, PR, WX, and q50 - q0.1 for TN, PN.
- Cells where E3SM's width is at most 1 mm/day (PR) or 0.001 (the others) are left out.
- **Classes:** DAMPED < 0.9, OK 0.9-1.1, INFLATED > 1.1.
- The same index for E3SM odd vs even years is reported as its null (information only).

**Regions.** Six latitude bands (90S-60S, 60S-30S, 30S-EQ, EQ-30N, 30N-60N, 60N-90N) x land
(lsm >= 0.5) and ocean: 12 regions. R uses the same formula restricted to the region's cells.

**Extremes-ready** (the CRPS plan's T4b): TX q99.9, TN q0.1 and PR q99.9 all CONSISTENT, and TI of
TX, TN and PR all OK.

## Mechanics: must hold before any number is read

- **M1:** `EXTREMES_SELFTEST_OK`. Synthetic data with known answers:
  - a model drawn from E3SM's own distribution gives median R in (0.5, 1.6), **every one of the
    22 R values in (0.3, 3.0)** (printed per metric), and TI within 0.1 of 1;
  - a damped model is DAMPED in all five fields, PR included;
  - the GEV return level is within 2 % of the truth at n = 20,000, and **its mean over 2,000
    samples of 30 years is within 8 %**;
  - the writer reproduces the offline reduction.
- **M2: the daily writer changes nothing else.** The December model's 30-year test, run with
  EXTREMES=1, compared with its stored result (`E-eq-hooktrain-e40N`) gives median change
  exactly 0.00 %, 0 better, 0 worse. Earlier reruns of this test were exact, so any difference
  is a fault of the hook.
- **M3:** 8 of 8 daily files complete, with 10,950 days each, all finite (`EXTREMES_DAILY_OK`).
- **M4:** the E3SM reference has 30 years x 365 days per field, all finite (`EXTREMES_REF_OK`).

## Predictions for the December model

Recorded now; they are predictions, not gates.

- **P1:** PR is DAMPED (TI < 0.9), and PR q99.9 and Rx1day are not CONSISTENT (R > 1.5). A
  squared-error model is smooth, and precipitation is its least Gaussian field.
- **P2:** WX is DAMPED.
- **P3:** TX and TN q99 and q1 are no worse than BIASED (R <= 3). Temperature extremes follow the
  seasonal cycle and the prescribed SST, which the model sees.
- **P4:** HW has a negative mean bias (shorter hot spells). Evidence: the model's interannual
  variability is about 0.75x E3SM's (Study 11). Low confidence.
- **P5:** PN is INFLATED (TI > 1.1). Evidence: PSL's year-to-year spread is 2.4x E3SM's
  (Study 11, Table 4). Low confidence, because daily minima need not follow yearly means.
- **Expected:** the December model is not extremes-ready.

## Reading the result

- **Scope:** the scorecard describes how far a model's extremes are from E3SM's, in units of
  E3SM's own sampling noise. It does not test SRM responses; that needs scenario data
  (`docs/2026-12-22_srm_interpolation_test_prereg.md`).
- **Where to look:** a POOR or DAMPED metric points to what the next model must fix. The
  regional table shows where.

## How to run

    bash thirty_year_test/submit_thirty_year_test.sh --extremes <test_name>          # the December model
    bash thirty_year_test/submit_thirty_year_test.sh --run <run> --epoch 40 --extremes \
        --extremes-compare-to <december test>/extremes <test_name>                   # a model vs the December one

- **First job:** the 30-year test, writing daily fields.
- **Second job:** starts when the first succeeds. It runs the self-test, builds the E3SM reference
  once (cached in `runs/makani_eval/extremes_ref/e3sm_2015_2044`), and scores.
- **Results:** `<test>/extremes/`: `extremes.json`, `summary.md`, `extremes_maps.npz`,
  `extremes_gated.png`.
- **Success line:** `EXTREMES_TEST_OK`.
- **Restarts:** the E3SM reference keeps finished years, and the scorer keeps finished fields
  (`extremes/partial/`), so resubmitting an interrupted job resumes it.
- **Length:** `--extremes` is for 30-year tests only; the scorer holds one field of all
  simulations in memory.

## Amendment log

- **2026-12-22**, after a 2-agent review, before any extremes number existed (job 8083535 still
  queued):
  - **M1 strengthened:** a per-metric null bound, a GEV check at 30-year samples, and PR in the
    DAMPED check.
  - **The E3SM reference build reads only the needed channels.** Before, each read loaded every
    25.9 MB chunk whole, about 3.4 TB for 30 years; now it reads about 45 GB.
  - Reference years and scored fields resume after an interruption.
  - The return level's docstring now says Hosking's approximation is accurate for |k| <= 0.5, and
    that the clip only keeps the Gamma function finite.
  - The metrics, bars and predictions are unchanged.
