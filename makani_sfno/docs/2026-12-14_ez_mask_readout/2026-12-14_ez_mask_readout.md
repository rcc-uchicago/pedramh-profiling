# Masking surface or flux inputs in the E-eq-hooktrain recipe — 30-year read-out (2026-12-14)

**Jobs:**
- analysis: debug 8059781, `EZ_ANALYSIS_OK`;
- figures and tables: debug 8060508, `EZ_FIGURES_OK` (a layout re-run of 8060491).

Nothing was re-rolled. Every arm's recomputed RMSEs reproduce its results.json exactly (max rel 0.0), and the
figures' paired changes equal the analysis's (max abs 0.0). This read-out is descriptive. The pre-registered verdict
stays `EZ_READOUT_OK FLUXDIAG=WORSE SFCDIAG=WORSE` (`readout/readout.txt`). Each arm has one training seed (seed 1).

## Arms

Names follow `runs/makani_eval/NAMES.md`; old labels are in brackets.

| run (training) | what differs from the control | rolled as |
|---|---|---|
| **E-eq-hooktrain** [EZ] | control: E route, Z3 l15–17 diagnosed in training, 40 epochs | `E-eq-hooktrain-e40-newdates`, `E-eq-hooktrain-e15` |
| **E-eq-hooktrain-sfcmask** [EZ-sfcdiag, SD] | inputs TMQ, PSL, TREFHT, RHREFHT masked to their time mean | `…-e40-newdates-sfcmask`, `…-e15-sfcmask` |
| **E-eq-hooktrain-fluxmask** [EZ-fluxdiag, FD] | inputs FSNT, FSNTOA masked | `…-e40-newdates-fluxmask`, `…-e15-fluxmask` |

A masked channel is still predicted and scored. The network just never reads it as an input. Each arm was rolled at
two checkpoints, with 8 members each, for 30 years of perpetual 2049 forcing:
- **e40-newdates** is the final epoch (checkpoint v39), on the alternative start dates;
- **e15** is checkpoint v14, on the standard start dates.

## Results

**The sfcmask run had the better 30-year climate at both checkpoints, and the gain was broad.** We paired each
member with the control member that started on the same date. We then compared the annual pattern RMSE against the
2015–2044 climate over the final decade (2065–74), per channel, with a 95% CI. As Table 1 and Figure 3 show:
- `E-eq-hooktrain-e40-newdates-sfcmask` lowered the median channel by −1.8%, with 22 channels lower and 6 higher;
- `E-eq-hooktrain-e15-sfcmask` lowered it by −3.2%, with 46 lower and 7 higher.

The masked channels improved most:
- TREFHT changed by −12.1% [−14.8, −9.4] at e40 and by −14.5% at e15;
- RHREFHT changed by −12.0% at e40 and by −16.5% at e15;
- PSL and TMQ were n.s. at e40, and −12.9% and −9.1% at e15.

Figure 1 shows the TREFHT and RHREFHT gap is there from the first year and holds for all 30. Therefore the
model did not need those fields as inputs. It predicted them better over 30 years when it had to infer them from the
rest of the state.

| comparison (final decade 2065–74) | median Δ | lower | higher | n.s. | PS | TREFHT | Z3_l12 |
|---|---|---|---|---|---|---|---|
| E-eq-hooktrain-e40-newdates-sfcmask vs E-eq-hooktrain-e40-newdates | −1.8% | 22 | 6 | 71 | −0.7% n.s. | −12.1% | −4.8% |
| E-eq-hooktrain-e15-sfcmask vs E-eq-hooktrain-e15 | −3.2% | 46 | 7 | 46 | −5.3% | −14.5% | −4.4% |
| E-eq-hooktrain-e40-newdates-fluxmask vs E-eq-hooktrain-e40-newdates | +2.7% | 1 | 36 | 62 | +5.0% | −0.9% n.s. | −0.7% n.s. |
| E-eq-hooktrain-e15-fluxmask vs E-eq-hooktrain-e15 | −0.0% | 3 | 15 | 81 | +3.0% n.s. | +1.8% n.s. | −0.4% n.s. |

Table 1. Paired change in annual pattern RMSE vs the 2015–2044 climate (masked / control − 1), mean over 8 paired
members. The class comes from each channel's 95% CI. In the first window, 2045–49, the e40 sfcmask comparison is
mostly n.s. (95/99 channels): the advantage builds up over the rollout. Every channel is in
`tables/paired_change_final_decade.{md,csv}`, and member-median levels by arm are in `tables/annual_rmse_headline.md`.

**The sfcmask run's large losses were all in the upper levels (l00–l05).** Its 6 higher channels at e40 were:
- U_l04 +32%;
- RELHUM_l05 +15%;
- T_l00 +13%;
- T_l03 +12%;
- RELHUM_l15 and RELHUM_l16, each +2–3%.

At e15 the same channels rose further: U_l04 +102%, U_l01 +68% and T_l00 +44%.

The fluxmask run shows the same upper-level signature. At e15 its top three were T_l00 +63%, U_l04 +57% and
RELHUM_l05 +31%, and at e40 U_l02 rose by +52%. Neither masked group feeds those levels directly.

The two checkpoints show this signature differently:
- **At e40** (Figure 1) the U_l04 medians stay close to the control. The +32% comes mostly from one sfcmask member
  that spikes to ~8 m/s.
- **At e15** (Figure 2) the gap is systematic. Both masked runs sit at ~3 m/s for all 30 years, against ~1.3 m/s for
  the control, from the first year on.

This score cannot say whether that is worse. It is RMSE against the 2015–2044 mean climate, so a run with a real QBO
is penalised for the oscillation's year-to-year anomalies, and a run whose QBO is weak or frozen scores *lower*.
Stratospheric U error is already known to act mostly as a QBO proxy (`runs/makani_eval/channel_stats_2026-12-01/`).

We hypothesize that the upper-level differences reflect QBO amplitude or phase, not a defect caused by the mask. The
QBO periods at e40 are: control 35.7 months (amplitude 16.3), sfcmask 31.3 (14.1), fluxmask 48.7 (18.0). E3SM's own
period is ~24 months.

Two things would test this hypothesis:
- a QBO diagnostic of the e15 rolls, which the readout does not report;
- the seed-2 runs, `E-eq-hooktrain-e60-seed2` (preemptable 8059774) and `E-eq-hooktrain-sfcmask-e60-seed2`
  (capacity 8059773).

**The fluxmask run was worse at e40, broadly but mildly.** As Table 1 shows, 36 channels were higher against 1 lower,
the median change was +2.7% and PS rose by +5.0% [+1.4, +8.7]. Its own masked channels were unchanged: FSNT −0.4% and
FSNTOA −0.4%, both n.s. At e15 it was indistinguishable from the control (median −0.0%, 81/99 n.s.). Therefore the
network predicts the two TOA fluxes equally well without reading them. Withholding them made the rest of the climate
worse at the final checkpoint.

**No run had a material global-mean bias.** In every arm and window the global offset was at most 6.3% of the pattern
MSE (fluxmask Z3_l12, 2070–74; `gmbias/results.txt`). At e40 the sfcmask run's Z3_l12 offset was smaller than the
control's (+0.60 m vs +0.97 m). It carried a slightly dry PRECT (−0.021 mm/day vs +0.004) and a moister TMQ
(+0.051 kg/m² vs +0.028), each ≤1.3% of the MSE. Therefore the RMSE changes above are pattern changes, not drifts or
offsets.

## Figures

![Figure 1](figures/annual_rmse_e40_newdates.png)

![Figure 2](figures/annual_rmse_e15.png)

![Figure 3](figures/paired_change_final_decade.png)


- **Figure 1** — `figures/annual_rmse_e40_newdates.png`. Annual pattern RMSE, 2045–2074, for 12 channels, at the
  e40-newdates checkpoint. Line = member median, band = min–max over 8 members, shaded = the scored final decade.
  Blue = control, orange = sfcmask, green = fluxmask.
- **Figure 2** — `figures/annual_rmse_e15.png`. The same at e15.
- **Figure 3** — `figures/paired_change_final_decade.png`. All 99 channels, four comparisons, with 95% CIs. Filled
  = significant. Within each variable, levels run from l00 (top) to l17 (surface).

## Limits

- **One training seed per run.** The e40/e15 agreement shows the effect survives a different checkpoint and different
  start dates within one training run, not a different run. The seed-2 runs are the test.
- **Weather is outside this read-out.** The sfcmask run's `SFCDIAG=WORSE` comes from its failure on R2 and from the
  6-hour weather check on the mass class (median RMSE ratio vs control 1.031 at 6 h, 1.005 at 24 h).
- **The upper-level U/T differences are not interpretable from this score alone.** RMSE against the mean climate
  penalises a real QBO. A QBO read of the e15 rolls has not been done.

## Verdict

**Masking the surface-state inputs (`E-eq-hooktrain-sfcmask`) gives a broadly better 30-year climate, with the
largest gains in the very fields it no longer reads. It costs some short-lead mass accuracy. Its higher upper-level U/T
error may reflect a different QBO rather than a defect; that is untested. Masking the TOA fluxes (`E-eq-hooktrain-fluxmask`) buys nothing and makes the e40
climate worse.**

The pre-registered `SFCDIAG=WORSE` rests on R2 and the 6-hour mass check, not on the long-roll climate. Whether to
accept that trade is the user's call. The seed-2 runs will show whether either side of it is real.

## Reproduce

Copies of these scripts are in `scripts/`. The run directory is
`runs/makani_eval/ez_fluxdiag_2026-12-04/`, with the analysis outputs in `analysis/`. Submit them from `eval-protocol/makani_sfno/`:
- `qsub polaris_ez_analysis.pbs` (paired compare + global bias);
- `qsub polaris_ez_figures.pbs` (`ez_figures.py`: figures and tables).
