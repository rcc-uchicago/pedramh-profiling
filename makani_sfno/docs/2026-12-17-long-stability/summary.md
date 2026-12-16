# Long-Horizon Stability of the 100-Year Runs

Rules: `PREREG.md` in this folder, written before the numbers. Each run is one unit (8 runs per model); intervals are two-sided t-intervals across runs, and field counts are corrected for testing 99 fields (Benjamini-Hochberg, q = 0.05). Error drift is in % of a run's 2050-2059 error per century (stable within ±5); climate drift is the annual global mean's slope in units of E3SM's interannual σ per century (stable within ±1); an onset is 3 years in a row more than 3 σ from the run's own 2050-2059 level.

## The method's own check (positive control: bp16)

**PASS:** the method flags the control's known drift — TREFHT climate drifting up, onset in 8/8 runs, TMQ climate drifting up, onset in 8/8 runs, T_l17 climate drifting up, onset in 8/8 runs.

## Summary

| | runs finished | error drift: stable / up / down / inconclusive | median error drift | climate drift: stable / up / down / inconclusive | fields with an onset | rising variance |
|---|---|---|---|---|---|---|
| december | 8 of 8 (95% interval on finishing: 63-100%) | 74 / 0 / 0 / 25 | -0.3% per century | 99 / 0 / 0 / 0 | 2 | 0 |
| sd | 8 of 8 (95% interval on finishing: 63-100%) | 67 / 0 / 0 / 32 | +0.2% per century | 97 / 0 / 0 / 2 | 3 | 0 |
| bp16 | 8 of 8 (95% interval on finishing: 63-100%) | 0 / 99 / 0 / 0 | +1564.5% per century | 0 / 69 / 22 / 8 | 95 | 0 |

![Error drift](error_drift_by_field.png)

*Each field's error drift with its 95% interval, coloured by class; the shaded band is the stable range.*

![Climate drift](climate_drift_by_field.png)

*Each field's climate drift (annual global mean) with its 95% interval.*

## december

![Key fields](global_mean_by_year_december.png)

**When stability stops, and which fields go first:** PSL (5 runs, median onset 2090); V_l04 (6 runs, median onset 2110).
Early warning: no field shows rising variance or autocorrelation.

## sd

![Key fields](global_mean_by_year_sd.png)

**When stability stops, and which fields go first:** T_l00 (2 runs, median onset 2135); T_l03 (2 runs, median onset 2105); V_l04 (8 runs, median onset 2071).
Early warning: no field shows rising variance or autocorrelation.

## bp16

![Key fields](global_mean_by_year_bp16.png)

**When stability stops, and which fields go first:** PS (8 runs, median onset 2060); TREFHT (8 runs, median onset 2060); U10 (8 runs, median onset 2060); RHREFHT (8 runs, median onset 2060); PSL (8 runs, median onset 2060); TMQ (8 runs, median onset 2060).
Climate drifting: PS +2163.13 σ/century [+2040.78, +2285.48], TREFHT +597.74 σ/century [+548.40, +647.08], U10 +1050.56 σ/century [+975.27, +1125.85], RHREFHT +419.16 σ/century [+403.64, +434.68], PSL -27082.36 σ/century [-28812.45, -25352.27], TMQ +2162.47 σ/century [+2040.18, +2284.76], FSNT -562.40 σ/century [-633.25, -491.55], FSNTOA +3288.72 σ/century [+3076.51, +3500.94], T_l02 +140.20 σ/century [+90.26, +190.15], T_l03 +278.04 σ/century [+206.09, +350.00], T_l04 +36.03 σ/century [+23.97, +48.09], T_l06 +273.89 σ/century [+247.33, +300.46].

## sd compared with december

![Comparison](compare_sd_vs_december.png)

Error drift: sd better on 2 fields, worse on 1, no clear difference on 96 (median difference +0.56% per century). |Climate drift|: better on 10, worse on 3, no clear difference on 86.

Every field, with standard errors and intervals: `stability_by_field.csv`. Largest departure per field and run: `max_z_heatmap.png`. Early-warning trends of the key fields: `early_warning_<model>.png`.
