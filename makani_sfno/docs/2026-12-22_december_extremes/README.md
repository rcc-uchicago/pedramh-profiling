# Weather extremes of the December model: the first scorecard

**2026-12-22.** The December model at epoch 40 (EMA weights, height fix, dry-air fix), the 30-year
test's 8 simulations of 2045-2074 (240 model-years), against E3SM 2015-2044. Rules and predictions
were fixed before the run in
[`../2026-12-22_extremes_scorecard_prereg.md`](../2026-12-22_extremes_scorecard_prereg.md). Code:
commit 0ceea1e0. Jobs: 8083535 (simulations), 8083586 (scoring). Full numbers:
[`summary.md`](summary.md) and [`extremes.json`](extremes.json).

## In short

- **The model is not extremes-ready.** Of 22 metrics, 2 are CONSISTENT with E3SM, 13 BIASED and
  7 POOR.
- **The tails have the right width.** The tail-width index is 0.91-1.02 in all five fields. So
  this squared-error model does not have tails that are too narrow, the failure the CRPS run was
  meant to fix. Its extremes errors are in **where and how strong**:
  - **Heavy rain is too weak:** the wettest day of the year is 11 % below E3SM, and its 20-year
    return level 13 % below. About two thirds of the deficit is in the tropics (30S-30N). It is
    largest over the tropical West Pacific and the Maritime Continent (30S-30N, 90-180E: a quarter
    of the deficit on an eighth of the globe), where the wettest 0.1 % of days are 8 mm/day too
    weak on average and up to 45 mm/day in single cells. (Corrected 2026-12-27; the first version
    said "most of the deficit" and "up to 20 mm/day".)
  - **Dry spells are too long:** 49 days against 41.
  - **Hot extremes are too cool over the northern continents** (Eurasia, North America,
    Sahara): by 0.8 K on average over land at 30N-60N, and by 2-4 K in the worst areas.
    (Corrected 2026-12-27; the first version gave 2-4 K without saying it was the worst areas.)
  - **Cold extremes are too mild over Siberia and Central Asia**, by up to 4 K.
  - **Hot spells are too long in the tropics.**
  - **Wind extremes are 3-5 % weak.**
  - **Pressure minima** (storms) are the best: 2 of 4 metrics CONSISTENT.
- **The global means hide this.** The average bias of the hottest 0.1 % of days is -0.02 K, but
  the RMS error across the map is 0.84 K: errors of both signs cancel.

Update 2026-12-27: four more scorecards now exist, and they change two of these conclusions (the
width of the rain tail, and hot spells over the tropical ocean); see
[Five scorecards](#five-scorecards-added-2026-12-27) at the end of this page.

**Read R as detectability, not size.** R divides the error by E3SM's own sampling noise. Over the
ocean, prescribed SST that repeats every year makes that noise very small. Errors there of a few
tenths of a kelvin can therefore score POOR, as in the Southern Ocean's TX R of 6.6. The absolute
errors are in the table.

## Mechanics: all passed

| gate | result |
|---|---|
| M1 self-tests | `EXTREMES_SELFTEST_OK writer=checked`, in both jobs; the per-metric null bound, the GEV at 30 years, and PR damped all held |
| M2 the daily writer changes nothing | against the stored December result `E-eq-hooktrain-e40N`, all 99 fields: **median change +0.00 %, better 0, worse 0** |
| M3 daily files | 8/8 `EXTREMES_DAILY_OK`, 10,950 days each |
| M4 E3SM reference | `EXTREMES_REF_OK` 2015-2044, built in 241 s |

## The 22 metrics

R = RMS(model - E3SM) / E3SM's sampling noise. CONSISTENT <= 1.5 < BIASED <= 3 < POOR. The noise
floor is E3SM odd years against even years, x 0.53 for these sample sizes. "Bias" is the
area-weighted mean of model minus E3SM. "RMS error" is the same difference's area-weighted RMS.

| metric | meaning | units | model | E3SM | bias | RMS error | class, R | noise floor |
|---|---|---|---|---|---|---|---|---|
| TX_q99 | hottest 1 % of days (daily max 2-m temperature) | K | 297.73 | 297.76 | -0.03 | 0.65 | POOR 4.1 | 0.16 |
| TX_q99.9 | hottest 0.1 % of days | K | 298.82 | 298.84 | -0.02 | 0.84 | POOR 3.1 | 0.27 |
| TXx_mean | hottest day of the year | K | 298.34 | 298.37 | -0.04 | 0.70 | POOR 4.2 | 0.17 |
| TXx_RL20 | 20-year return level of the hottest day | K | 299.41 | 299.47 | -0.06 | 0.97 | BIASED 2.8 | 0.35 |
| HW_longest | longest hot spell of the year | days | 11.56 | 10.73 | +0.83 (+8 %) | 7.14 | POOR 7.6 | 0.94 |
| TN_q1 | coldest 1 % of nights (daily min 2-m temperature) | K | 277.76 | 277.72 | +0.04 | 0.81 | BIASED 2.9 | 0.28 |
| TN_q0.1 | coldest 0.1 % of nights | K | 275.86 | 275.83 | +0.03 | 1.07 | BIASED 2.3 | 0.47 |
| TNn_mean | coldest night of the year | K | 276.75 | 276.74 | +0.01 | 0.88 | BIASED 2.8 | 0.32 |
| TNn_RL20 | 20-year return level of the coldest night | K | 274.85 | 274.77 | +0.07 | 1.24 | BIASED 2.1 | 0.59 |
| PR_q99 | wettest 1 % of days | mm/day | 21.66 | 23.36 | -1.70 (-7 %) | 2.71 | BIASED 2.6 | 1.04 |
| PR_q99.9 | wettest 0.1 % of days | mm/day | 38.88 | 42.73 | -3.85 (-9 %) | 6.91 | BIASED 1.8 | 3.84 |
| Rx1day_mean | wettest day of the year | mm/day | 34.42 | 38.60 | -4.19 (-11 %) | 6.35 | BIASED 2.2 | 2.88 |
| Rx1day_RL20 | 20-year return level of the wettest day | mm/day | 53.79 | 62.17 | -8.38 (-13 %) | 14.67 | BIASED 1.7 | 8.55 |
| CDD_longest | longest dry spell of the year | days | 49.06 | 41.26 | +7.80 (+19 %) | 22.84 | POOR 6.3 | 3.62 |
| WX_q99 | windiest 1 % of days (daily max 10-m wind) | m/s | 13.79 | 14.22 | -0.44 (-3 %) | 0.71 | POOR 4.4 | 0.16 |
| WX_q99.9 | windiest 0.1 % of days | m/s | 16.08 | 16.70 | -0.62 (-4 %) | 1.08 | BIASED 2.7 | 0.40 |
| WXx_mean | windiest day of the year | m/s | 15.38 | 16.02 | -0.64 (-4 %) | 0.99 | POOR 3.4 | 0.29 |
| WXx_RL20 | 20-year return level of the windiest day | m/s | 17.62 | 18.53 | -0.91 (-5 %) | 1.51 | BIASED 2.0 | 0.75 |
| PN_q1 | deepest 1 % of daily sea-level pressure minima | hPa | 992.26 | 992.05 | +0.21 | 0.87 | BIASED 1.6 | 0.53 |
| PN_q0.1 | deepest 0.1 % | hPa | 986.09 | 985.64 | +0.45 | 1.59 | CONSISTENT 1.3 | 1.21 |
| PNn_mean | deepest pressure of the year | hPa | 988.55 | 987.99 | +0.56 | 1.26 | BIASED 1.5 | 0.83 |
| PNn_RL20 | 20-year return level of the deepest pressure | hPa | 982.25 | 981.22 | +1.03 | 2.55 | CONSISTENT 1.3 | 2.02 |

(The job's own `summary.md` and `extremes.json` print the two spell metrics with their field's
units, K and mm/day. They are days; fixed in the code after this run.)

| field | tail-width index (model / E3SM) | class | E3SM odd vs even |
|---|---|---|---|
| TX | 1.012 | OK | 1.003 |
| TN | 1.018 | OK | 1.005 |
| PR | 0.907 | OK | 1.003 |
| WX | 0.965 | OK | 1.000 |
| PN | 0.991 | OK | 1.009 |

## Regions

R of the three gated metrics and the spells, in the 12 pre-registered regions:

| region | TX q99.9 | TN q0.1 | PR q99.9 | hot spell | dry spell |
|---|---|---|---|---|---|
| 90S-60S land | 3.5 | 2.7 | 2.0 | 4.1 | 4.0 |
| 90S-60S ocean | 6.6 | 2.5 | 1.6 | 4.1 | 1.4 |
| 60S-30S land | 2.9 | 3.2 | 1.8 | 3.2 | 2.0 |
| 60S-30S ocean | 3.9 | 1.8 | 1.7 | 2.4 | 1.4 |
| 30S-EQ land | 4.0 | 3.3 | 2.4 | 14.9 | 3.3 |
| 30S-EQ ocean | 4.4 | 3.0 | 1.4 | 6.6 | 9.7 |
| EQ-30N land | 4.2 | 2.6 | 2.3 | 12.1 | 1.9 |
| EQ-30N ocean | 4.6 | 3.3 | 1.9 | 10.0 | 5.8 |
| 30N-60N land | 2.7 | 1.8 | 2.0 | 4.0 | 1.8 |
| 30N-60N ocean | 4.9 | 2.7 | 1.7 | 3.7 | 1.7 |
| 60N-90N land | 2.2 | 3.4 | 1.9 | 2.7 | 2.3 |
| 60N-90N ocean | 5.5 | 3.1 | 2.0 | 8.6 | 2.1 |

**The tropics stand out for spells:** hot-spell R of 10-15 on tropical land and the northern
tropical ocean (6.6 on the southern tropical ocean), and dry-spell R of 9.7 over the southern
tropical ocean. The model holds tropical weather states too long.
Update 2026-12-27: for hot spells over the tropical ocean this holds in this training run only;
see [Five scorecards](#five-scorecards-added-2026-12-27).

![E3SM and model-minus-E3SM maps of TX q99.9, TN q0.1 and PR q99.9](extremes_gated.png)

The difference maps also show wave-like ripples over the ocean in TN and PR. These are probably
ringing from the spherical-harmonic transform. They were not tested here, but the CRPS plan's
spectra test (T3) would measure them.

## The predictions, scored

| | prediction (made before the run) | result |
|---|---|---|
| P1 | PR tails DAMPED (TI < 0.9), and PR q99.9 and Rx1day not CONSISTENT | **half right.** R part right (1.80, 2.20); TI part wrong, since TI is 0.907, OK by a hair |
| P2 | WX tails DAMPED | **wrong** (TI 0.965) |
| P3 | TX and TN q99/q1 no worse than BIASED | **wrong for TX** (q99 R 4.06, POOR), right for TN (2.87) |
| P4 | shorter hot spells | **wrong**: longer, +0.8 days globally, much more in the tropics |
| P5 | PN tails INFLATED | **wrong** (TI 0.991) |
| — | not extremes-ready | **right** |

The main prediction behind the CRPS run, that a squared-error model has damped tails, is not what
this model shows. Its tails have the right width; its extremes are shifted and too persistent.
Update 2026-12-27: for rain this rests on one training run sitting 0.007 above the bar; the rain
tail is `DAMPED` in the four later scorecards. See
[Five scorecards](#five-scorecards-added-2026-12-27).

## What this means for the next steps

- **For the CRPS run (8081428).** Its T4b (extremes-ready) needs TX q99.9, TN q0.1 and PR q99.9
  CONSISTENT and the tail widths OK. The widths already pass, so T4b will be decided by the
  shifts: continental temperature extremes and tropical heavy rain. A CRPS objective may help
  rain intensity; nothing here says it will fix continental temperature biases.
  Update 2026-12-27: the rain width passes in this scorecard only (0.907); it fails T4b's band
  in the four later ones (0.883-0.897). See [Five scorecards](#five-scorecards-added-2026-12-27).
- **For the SRM test.** The SRM test asks how extremes **change** between scenarios. A model can
  get the change right while its absolute extremes are biased, and pattern scaling assumes just
  that. Still, the biases above are where an SRM response would be least trustworthy: tropical
  rain and spell persistence.
- **Persistence is the strongest signal.** Spell metrics have the largest R of any. They are
  measured relative to E3SM's own thresholds, so they compound frequency and duration. The
  thresholds may deserve a second definition: a calendar-day percentile in place of one
  all-year threshold. That would be a new pre-registered metric, not a change to this one.

## Five scorecards (added 2026-12-27)

Everything above describes one training run, the December model. A single run cannot show which
of its errors belong to the recipe and which to the random seed. Between 12-24 and 12-27 the same
scorecard, with the same rules, was computed for four more models: the second training run of the
December recipe at epochs 40 and 60, and both training runs of the December recipe with four
surface variables hidden from the inputs (2-m temperature, 2-m humidity, sea-level pressure and
column water vapour; study 10 of the
[experiments overview](../2026-12-14_experiments_overview/studies/10_hidden_inputs.md)). Each is
8 simulations of 2045-2074 against E3SM 2015-2044 (Table 1).

| model | test folder (scoring job) | CONSISTENT / BIASED / POOR | hot days q99.9, R | cold nights q0.1, R | rain q99.9, R | longest hot spell, R | hot-spell bias (days) | rain q99.9 bias (mm/day) | rain tail-width index (class) |
|---|---|---|---|---|---|---|---|---|---|
| December model (this page) | `E-eq-hooktrain-e40-extremes-1222` (8083586) | 2 / 13 / 7 | 3.13 | 2.26 | 1.80 | 7.62 | +0.83 | -3.85 | 0.907 (OK) |
| second December training run, epoch 40 | `E-eq-hooktrain-s2-e40-extremes-1224` (8090098) | 2 / 11 / 9 | 3.10 | 2.45 | 1.87 | 7.47 | -0.23 | -4.19 | 0.897 (DAMPED) |
| second December training run, epoch 60 | `E-eq-hooktrain-s2-e60-extremes-1227` (8096443) | 2 / 14 / 6 | 2.97 | 2.32 | 1.89 | 7.07 | -0.06 | -4.27 | 0.896 (DAMPED) |
| four surface variables hidden, first training run | `E-eq-hooktrain-sfcdiag-s1-e40-extremes-1224` (8090704) | 2 / 13 / 7 | 2.97 | 2.13 | 2.02 | 5.79 | -0.57 | -4.86 | 0.883 (DAMPED) |
| four surface variables hidden, second training run | `E-eq-hooktrain-sfcdiag-s2-e40-extremes-1224` (8090864) | 2 / 12 / 8 | 2.93 | 2.48 | 1.98 | 5.80 | -0.71 | -4.59 | 0.891 (DAMPED) |

**Table 1.** The five scorecards. R is the RMS error divided by E3SM's own sampling noise; 1.5
or less is CONSISTENT, the target. The bias is the area-weighted mean of model minus E3SM. The
tail-width index is the model's tail width divided by E3SM's; below 0.9 is DAMPED. All models
are at epoch 40 unless stated. Every number is from `extremes/extremes.json` in the test folder
under `runs/makani_eval/thirty_year_tests/`; the class counts are also in each
`extremes_job.log`.

No model is ready for extremes. In all five scorecards the three gated ratios are above the
target of 1.5, and the verdict printed by the job is `extremes_ready=NO`. This conclusion of
12-22 stands for every model we have.

The rain tail is too narrow in all five, and the earlier conclusion about tail widths holds only
for the other four fields. The tail-width index of rain is 0.88-0.91: about 10 % too narrow in
every model. It is classed OK in the December model and DAMPED in the other four only because
the bar is 0.90 and the December model sits 0.007 above it. The temperature, wind and pressure
tails have about the right width in all five (index 0.96-1.02). So the statement above that
"this squared-error model does not have tails that are too narrow" is right for temperature,
wind and pressure and wrong for rain. Prediction P1 keeps its recorded score for this scorecard
(half right); in each of the four later scorecards both of its halves hold. The heaviest rain
itself (q99.9) is 3.9-4.9 mm/day too weak in all five, which is 9-11 % of E3SM's value.

Hot spells are too long over tropical land in all five, but not over the tropical ocean. The
global bias of the longest hot spell is +0.8 days in the December model and negative in the
other four (-0.1 to -0.7 days), so its sign depends on the training run. Over tropical land
(30S-EQ and EQ-30N) the spells are 0.9 to 2.3 days too long in every scorecard. Over the
tropical ocean they are 0.4 and 0.5 days too long in the December model and 0.7 to 2.0 days too
short in the other four. So "the model holds tropical weather states too long" is supported for
hot spells over tropical land only. Prediction P4 (shorter hot spells) keeps its recorded score,
wrong, for this scorecard; its direction matches the global bias of the other four. The spell
error remains the largest of any metric (R 5.8-7.6).

Hiding the four surface variables changed two things in both of its training runs. The hot-spell
ratio fell from 7.6 and 7.5 to 5.8 in both runs, which is closer to E3SM. The rain ratio rose,
from 1.80 and 1.87 to 2.02 and 1.98, and heavy rain was 4.6-4.9 mm/day too weak where the
December recipe's runs at epoch 40 were 3.9-4.2 mm/day too weak. The difference in rain is
small: in ln R it is 0.11 between the two first runs and 0.05 between the two second runs,
against a seed-noise unit of 0.045 ([CRPS plan](../2026-12-20_crps_ensemble_plan.md), T4a). For hot days and cold nights
the two recipes cannot be told apart: cold nights differ more between two runs of one recipe
(2.26 and 2.45; 2.13 and 2.48) than between the recipes.

Training the second December run on to epoch 60 changed no gated ratio by more than seed noise.
In ln R the changes are -0.042 for hot days, -0.056 for cold nights and +0.009 for rain, against
a margin of 0.09 (two noise units). The readout in
[`PREREG_epoch60.md`](../2026-12-17-long-stability/PREREG_epoch60.md) first called the two
temperature changes "better" and now carries a correction.

For the CRPS run (job 8081428, not started when last checked on 2026-12-27), two statements
above change. Its T4b test needs the tail-width index of hot days, cold nights and rain inside
0.9-1.1. The two temperature widths pass in all five scorecards; the rain width passes only in
the December model's. So T4b needs a wider rain tail as well as smaller errors. And the premise
that a squared-error model has damped tails, which this page called not shown, is shown for rain
and not for the other fields. The spectra of 12-26 agree for rain: the model has less rain
variability than E3SM at all scales from about degree 20 up
([readout](../2026-12-26_spectra_prereg.md)).

The map-based statements in "In short" (where rain is too weak, where hot extremes are too cool)
were checked for the December model only; the two that were corrected on 2026-12-27 are marked
there. The rain shares and the largest cell values are our own calculation from
`E-eq-hooktrain-e40-extremes-1222/extremes/extremes_maps.npz` with cosine-of-latitude weights;
the box 30S-30N, 90-180E is our choice and is not one of the pre-registered regions. The 0.8 K
is the pre-registered region "30N..60N land" in `extremes.json`.
