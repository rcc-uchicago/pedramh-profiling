# Forecast skill on held-out years, December model and earlier best models: pre-registration (2026-12-19)

Written before any number below exists. The user asked:
- how the checkpoints perform on the held-out years, including anomaly correlation (ACC), not only RMSE;
- to compare with the earlier best models.

It also bears on whether the overfitting found in study 11 matters: whether held-out forecasts are still skilful, and
whether the earlier models show the same gap.

## Checkpoints

All use EMA weights and the dry-air correction in simulation. The height fix (Z3 levels 15-17) is used as in each
model's 30-year tests.

| label | run | checkpoint | height fix |
|---|---|---|---|
| dec_e08, dec_e20, dec_e40 | ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1 (December model) | v7, v19, v39 | yes |
| sd_e08, sd_e20, sd_e40 | ezsd_z3diag_sfcmask_4n_b32_e40_scratch_fp32_nf4_seed1 (four surface variables hidden) | v7, v19, v39 | yes |
| prevbest_e40 | f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4 (D-eq-hookinf-e40, previous best) | v39 | yes |
| oct_e16 | f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4 (D-eq-raw-e16, October pick G4D16) | v15 | no |
| octE_e15 | f_nosoil_4n_b32_e23_scratch_fp32_nf4 (E-eq-raw-e15, G4E15fix) | v14 | no |

## Forecasts and scores

- **Forecasts:** 10-day forecasts (40 steps of 6 h) from the 48 start dates of the overfitting tests.
  - Held-out: 16 starts, 2048-2049.
  - Training years: 32 starts, 2018/2026/2034/2042.
  - Start frames: 56, 236, 416, 596, 780, 960, 1148 and 1328 of each year.
- **Leads scored:** 1, 3, 5 and 10 days.
- **Scores**, per field, area-weighted (cos latitude):
  - RMSE against E3SM;
  - ACC = Σ w f′o′ / √(Σ w f′² Σ w o′²), where f′ and o′ are anomalies from a monthly climatology;
  - two baselines: persistence (the E3SM state at the start) and climatology (the monthly climatology).
- **Monthly climatology:** E3SM's mean for each calendar month (365-day calendar) over the training years 2016,
  2019, …, 2043 (10 years).

## Rules

- **R1 Useful skill.** A checkpoint has USEFUL medium-range skill if its held-out ACC of 500 hPa height (Z3_l12) at
  day 5 is ≥ 0.6. This is the conventional limit of useful skill.
- **R2 Beats the baselines.** A checkpoint is BEATS_BASELINES if, on the held-out starts:
  - the median over the 99 fields of RMSE(model) / RMSE(persistence) is < 1 at days 1, 3 and 5;
  - and the median of RMSE(model) / RMSE(climatology) is < 1 at days 1 and 3.
- **R3 Gap.**
  - For each checkpoint: held-out / training RMSE at each lead, with the same statistic and bootstrap as O1
    (2000 resamples of starts, seed 0).
  - The December e40 gap minus the previous best's gap, at day 3: a bootstrap 95% interval on the difference of the
    median ratios. LARGER, SMALLER or SAME (the interval contains 0).
- **R4 Held-out comparison.** December e40 against the previous best on the 16 held-out starts, paired by start, at
  days 3 and 5, for RMSE and ACC:
  - a field is BETTER or WORSE if the paired t-test is significant after Benjamini-Hochberg at q = 0.05;
  - otherwise NO CLEAR DIFFERENCE.
  - The same for SD e40 against December e40 (information).
- **Key fields for tables:**
  - Z3_l12 (500 hPa height), T_l15 (850 hPa temperature), U_l15 (850 hPa east-west wind), TREFHT (2-m temperature);
  - PSL (sea-level pressure), TMQ (column water vapour), PRECT (precipitation);
  - plus the median over all 99 fields.

## What the write-up may say

- "Skilful on unseen years" only if R1 is USEFUL and R2 is BEATS_BASELINES.
- "The December model overfits more than the previous best" only if R3 is LARGER.
