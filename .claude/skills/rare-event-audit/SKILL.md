---
name: rare-event-audit
description: Route a makani rare-event or forced-climate question (forced response, long-rollout tails, memorization, extreme hindcasts, QBO, spatial spectra) to the analysis that already exists, or to the pre-registered new one it needs. Use before proposing any diagnostic run or new analysis script for extremes, climate shifts or out-of-sample skill.
---

# Rare-event and forced-climate audit

Most of these questions have already been measured. Find the existing result first; propose new compute only for a
real gap, and pre-register it (skill `prereg-experiment`).

## 0. Facts that decide most proposals

- **The forcing is the same in every year.** All 7 forcing inputs (land-sea mask, topography, glacier, vegetation,
  SST, sunlight, sea ice) are bit-identical in 2015, 2048 and 2049 at all 1,460 frames:
  `$MEMBER_ROOT/runs/makani_eval/longroll_2026-11-11/forcing_check.json`, and check O0 in
  `thirty_year_tests/overfitting_2026-12-16/summary.md`. The run repeats one SST year (`SST0051`); greenhouse gases
  and aerosols are not model inputs. So a "historical-forcing" rollout from 2015 differs from a "frozen-2049" one only
  in its initial state, and the model cannot produce a forced trend.
- **Validation is not selection-free.** 2045–2047 drives the logged validation loss and `--epoch best`. It is held out
  from training, not from model selection.
- The CPU repro (`makani_sfno/docs/2026-12-14_experiments_overview/scripts/all_experiments.py`, then `build_docs.py`)
  reads cached per-member errors and `results.json` only. It has no map-level code and carries an exact-reproduction
  gate. Write new analyses as sibling scripts; don't extend it.

## 1. Where each question is already answered

| question | existing result | inputs kept for re-analysis |
|---|---|---|
| Forced response (does the climate move with the ocean?) | Study 11 O4, `thirty_year_tests/overfitting_2026-12-16/summary.md`: +2 K SST gives +0.38 K TREFHT and +1.8% TMQ (December), so the model is PINNED | `overfitting_2026-12-16/truth/truth_annual_2045_2049.npy` (E3SM yearly maps, includes test years) |
| Is a gain a global-mean shift or a pattern change? | `makani_sfno/docs/2026-12-14_ez_mask_readout/gmbias/results.txt`: in the seven fields checked, global offsets explain at most 6.3% of the squared error in any run (4.0% for the December model; both in the height at level 12, and at most 1.3% in the other six fields) | `longroll_2026-11-11/<arm>/annual/annual_<arm>NN.npy`: yearly maps of 30 yr × 99 fields, per member (monthly NetCDFs deleted) |
| 30-yr tails (TX/TN/PR/WX/PN) | Extremes scorecard: `thirty_year_tests/E-eq-hooktrain-e40-extremes-1222/extremes/summary.md` (the December model). Four later scorecards, same file in each folder: `E-eq-hooktrain-s2-e40-extremes-1224` and `E-eq-hooktrain-s2-e60-extremes-1227` (the December recipe's second training run, epochs 40 and 60), `E-eq-hooktrain-sfcdiag-s1-e40-extremes-1224` and `E-eq-hooktrain-sfcdiag-s2-e40-extremes-1224` (four surface variables hidden, first and second runs). None is extremes-ready; code `thirty_year_test/extremes.py` on branch `feat/extremes-scorecard` (PR #43) | E3SM 2015–2044 daily reference: `$MEMBER_ROOT/runs/makani_eval/extremes_ref/e3sm_2015_2044` |
| 1–10 day skill, train vs held-out gap | `thirty_year_tests/forecast_skill_2026-12-19/summary.md`; O1 in `overfitting_2026-12-16`; code `forecast_skill.py`, `overfitting.py` on branch `feat/overfitting-tests` (PR #41) | none kept beyond the scores |
| QBO | `$MEMBER_ROOT/runs/makani_eval/bp16_hooked_2026-12-01/qbo_one.py` on the kept `longroll_2026-11-11/<arm>/monthly/zonal_*.npz` | yes |
| Spatial power spectra (at which scales is power missing?) | `spectra_2026-12-26/score/summary.md`, both training runs of the December recipe: rain is `BROAD` (power is missing from about degree 20 up, not only above the network's cut-off at degree 60). Rules and read-out: `makani_sfno/docs/2026-12-26_spectra_prereg.md`; code `thirty_year_test/spectra.py` on branch `feat/spectra-tool` (no PR yet) | `spectra_2026-12-26/score/spectra_curves.npz`, `spectra.json` |
| Ocean use (SST input test) | `thirty_year_tests/sst_ablation_2026-12-19/summary.md`; `sst_perturbed_rollout.py` on `feat/overfitting-tests` | — |

Paths are under `$MEMBER_ROOT/runs/makani_eval/` unless they start with `makani_sfno/`.

## 2. Real gaps (each needs a PREREG first)

- **Memorization beyond day 10.** The `AGENTS.md` split contract requires day-30+ synoptic decorrelation from
  training dates before claiming tail or coupling skill from long rollouts. Not built. Cheapest route: extend the forecast-skill
  scoring to 15–60 day leads from its existing training-year and held-out start frames (one debug job).
- **Event-initialised extreme hindcasts on 2045–2047.** Allowed by the split contract. Steps:
  1. Pick the events from E3SM truth only (no scan of 2045–2047 daily maxima exists yet).
  2. Use leads of 1–10 days, through `submit_simulation.sh --start <date> --steps N --save-every 1` or the
     forecast-skill rollout path.
  3. Score model peak / E3SM peak, displacement, and decay with lead, against a matched non-extreme null.

  Budget one 30–45 min debug job, event selection included. It is a diagnostic input to the CRPS run's
  pre-registered outcome matrix (branch `feat/crps-ensemble`), not the decider between deterministic and stochastic.

A gap with no tool is `ERROR NOT_BUILT <what>`: say so; don't improvise a metric.

## 3. Split rules for any new analysis

- 2045–2047: hindcasts and forced-response shift; never hill-climb raw 3-yr 99.99th-percentile counts.
- 2048–2049: only as a held-out score under a committed PREREG. Existing 2045–2049 files mix in the test years; slice
  to 2045–2047 or pre-register.
- No checkpoint or epoch is chosen from any of these results.
