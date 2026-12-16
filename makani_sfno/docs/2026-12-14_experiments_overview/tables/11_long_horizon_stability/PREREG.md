# Long-horizon stability of the 100-year runs — pre-registration (2026-12-16)

Written before any of the numbers below were computed. The thresholds are fixed here and are not changed after the
run; a result that misses them is reported as it is.

## Question

The 100-year tests (2045-2144, 8 runs each, the 2049 forcing repeating from 2050) showed both models finishing every
run with no field past 3 standard deviations. This analysis asks, with confidence intervals:
1. Does each field's error, or the climate itself, drift over 2050-2144, and is any drift small enough to call the
   model stable?
2. When does stability stop — the year a field first leaves its own early level for good — and which fields go
   first?
3. Is either model more stable than the other?

## Data

| model | test | runs | years |
|---|---|---|---|
| December model (E route, epoch 40, height fix in training) | `thirty_year_tests/december_100yr` | 8 | 2045-2144 |
| SD seed 1, epoch 40 (four surface inputs hidden) | `thirty_year_tests/sd_seed1_e40_100yr` | 8 | 2045-2144 |
| BP16 — positive control (known to warm and moisten without bound by 30 years, read 2026-11-18) | `longroll_2026-11-11/BP16` | 8 | 2045-2074 |

Inputs: each run's yearly mean maps (`annual/annual_<name>NN.npy`); the training data's 2015-2044 climate (the pack's
`stats/time_means.npy`); E3SM's annual global means, `window_truth/truth_annual_gm_2015_2047_stride1.npz`.

Definitions:
- **yearly error**: the 30-year test's error — the area-weighted RMS difference between a year's mean map and the
  2015-2044 climate (`score_thirty_year.py`, recomputed from the maps and checked against `results.json`).
- **global mean**: the cos(latitude)-weighted mean of a year's map, the weighting of the truth file.
- **σ_IAV**: E3SM's interannual standard deviation of a field's annual global mean, 2015-2044, after removing a linear
  trend (as in the 2026-10-09 drift census).
- **base decade**: 2050-2059, the first decade of repeated forcing. **Drift window**: 2050 to the last year.
- Each run is one unit (n = 8): statistics are computed per run, then across runs with a two-sided t-interval
  (7 degrees of freedom). Multiple comparisons: Benjamini-Hochberg at q = 0.05 across the 99 fields, separately per
  model and per analysis.

## Analyses and rules

**A. Survival.** Runs that finished every year, with the exact (Clopper-Pearson) two-sided 95% interval on the
probability of finishing. Reported, no threshold.

**B. Error drift.** Per run and field, the least-squares slope of yearly error against year over the drift window, as
a percentage of that run's base-decade mean error, per century. Across runs: mean, standard error, 95% interval.
- STABLE if the 90% interval lies within ±5 % per century (equivalence, TOST at the 5% level);
- DRIFTING UP / DOWN if the 95% interval excludes 0 and the slope's t-test survives Benjamini-Hochberg;
- INCONCLUSIVE otherwise.

**C. Climate drift.** The same for the annual global mean, as a slope in σ_IAV per century.
- STABLE if the 90% interval lies within ±1 σ_IAV per century;
- DRIFTING UP / DOWN and INCONCLUSIVE as in B.
Also reported: the base-decade and final-decade offset from E3SM's 2015-2044 mean, in σ_IAV.

**D. Onset of instability.** Per run and field, z(t) = (global mean in year t − its base-decade mean) / σ_IAV. Onset =
the first year from 2060 that starts 3 consecutive years with |z| > 3; a run without one is censored at its last
year. Per field: runs with an onset, median onset year, and the median over runs of the largest |z| reached.
"Which fields go first": per model, fields ranked by runs with an onset, then by median onset year; with no onset
anywhere, the ten fields with the largest median max |z| are the watch list.

**E. Early warning.** Per run and field, the global mean detrended (linear) over the drift window; in a 20-year moving
window, its variance and lag-1 autocorrelation; Kendall's τ of each against time. A field shows RISING VARIABILITY if
the 8 per-run τ for variance are above 0 by a Wilcoxon signed-rank test that survives Benjamini-Hochberg (the same for
autocorrelation, reported separately). Reported for December and SD (BP16's 25 years are too short for a 20-year
window and are skipped).

**F. December vs SD.** Paired by start date: the difference in error drift (B) and in climate drift (C) per field,
95% interval; SD BETTER, WORSE or NO CLEAR DIFFERENCE, with the median across fields.

**G. Positive control.** The method must see BP16's known drift. Expected: climate drift (C) DRIFTING UP for TREFHT,
TMQ and T_l17, and an onset (D) in at least 4 of 8 runs for at least one of them. If not, the method is not sensitive
enough to call December or SD stable, and the summary says so first.

## Outputs

`stability.json`, `stability_by_field.csv`, `summary.md` and figures: error drift per field with intervals (one per
model), climate drift per field (both models), key fields' global means by year against E3SM's ±2 and ±3 σ_IAV bands
(one per model, and BP16), onset/max-|z| heatmaps, early-warning trends for key fields, and the December-vs-SD
difference. Script: `makani_sfno/thirty_year_test/long_stability.py`.
