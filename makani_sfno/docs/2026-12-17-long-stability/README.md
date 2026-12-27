# Study 11 — How Long Do the Simulations Stay Stable?

[Back to the experiments overview](../2026-12-14_experiments_overview/README.md) (this is its study 11)

## The Question

Every study so far judged a model on 30-year simulations: how close its climate stayed to E3SM's over the final decade, 2065–74. A model can pass that test and still be creeping away, too slowly to see in 30 years. We asked two questions of the two best models. Does their climate hold for 100 years? And if it does not, when does stability stop, and which fields go first? And is a model that never drifts simply overfitting?

## What We Ran

We ran the **December model** and the December model with the **four surface variables hidden** (study 10; called the hidden-inputs model in the text below) for 100 years, 2045–2144, 8 times each from the alternative start dates. From 2050 on, the 2049 forcing repeats every year, so a model whose climate holds should keep the same errors year after year. All 16 simulations finished all 100 years, and none tripped the simulation's own instability check, which flags a field that drifts more than three standard deviations away from the climate (`channels_past_3x` is 0 for every simulation in `results.json` of `december_100yr` and `sd_seed1_e40_100yr`). The onsets in Table 4 below use a different yardstick: how far a field's annual global mean moves from its own 2050–59 level, in units of E3SM's year-to-year standard deviation of that global mean.

As a check on the method, we also analysed a model we already knew drifts: the **slow-field loss weights model** (dry-air constraint in training, no height fix, epoch 16; study 8), whose 30-year simulations warm and moisten without limit. Any test that calls the December models stable has to flag that one.

The tests and their thresholds were written down before any number was computed ([`PREREG.md`](PREREG.md)). Each simulation counts once, so every interval below is across 8 simulations. A field counts as drifting up or down, or as showing an early-warning sign, only after correction for testing 99 fields at once (Benjamini–Hochberg). The other counts are not corrected: the growing / shrinking counts of Table 1 and the better / worse counts in the comparison of the two models each use a 95% interval per field, so about 5 of 99 fields can be flagged by chance (`horizons.py` and `long_stability.py` in `makani_sfno/thirty_year_test/`).

## Results

### The error after 30, 60, 75 and 100 years

First we repeated the 30-year test at longer horizons: each horizon is the decade ending that many years after 2044 (30 years is 2065–74, 100 years is 2135–44). For each simulation we compared its error over that decade with its own error over 2065–74 (Table 1).

| horizon | years | December model: change since 30 years | growing / shrinking / no clear change | four surface variables hidden: change since 30 years | growing / shrinking / no clear change | hidden-inputs model against the December model | better / worse / no clear change |
|---|---|---|---|---|---|---|---|
| 30 years | 2065–2074 | (the reference) |  | (the reference) |  | -1.8% | 22 / 6 / 71 |
| 60 years | 2095–2104 | +1.1% | 2 / 0 / 97 | +2.4% | 7 / 0 / 92 | -1.1% | 21 / 7 / 71 |
| 75 years | 2110–2119 | +1.0% | 0 / 0 / 99 | +2.1% | 0 / 0 / 99 | -0.6% | 15 / 8 / 76 |
| 100 years | 2135–2144 | +0.6% | 3 / 1 / 95 | +1.5% | 2 / 0 / 97 | -1.3% | 24 / 10 / 65 |

**Table 1.** The median change in error across the 99 fields, and the fields whose error clearly grew or shrank. In the last two columns, negative means the hidden-inputs model is closer to E3SM's climate.

As Table 1 shows, the error barely moves after 30 years: the median change is at most +1.1% for the December model and +2.4% for the hidden-inputs model, and only a handful of the 99 fields change clearly at any horizon, about as many as chance alone would flag. The hidden-inputs model stays a little closer to E3SM's climate at every horizon, as it was at 30 years.

### Is anything drifting?

A change between two decades can miss a slow trend, so for every field and simulation we fitted a straight line through 2050–2144 (Table 2):
- **error drift:** the trend of the yearly error, in percent of the simulation's 2050–59 error per century. We call a field *stable* if the 90% interval of its trend lies within ±5% per century;
- **climate drift:** the trend of the field's annual global mean, in units of E3SM's own year-to-year standard deviation (σ, 2015–2044, trend removed) per century. *Stable* means the 90% interval lies within ±1 σ per century.

Both are equivalence tests: a field is stable only if its trend is shown to be small, not merely because no trend was detected. A field whose interval is too wide to show either is *inconclusive*.

| model | simulations finished | error drift: stable / up / down / inconclusive | median error drift | climate drift: stable / up / down / inconclusive |
|---|---|---|---|---|
| December model | 8 of 8 (95% interval on finishing: 63%–100%) | 74 / 0 / 0 / 25 | -0.3% per century | 99 / 0 / 0 / 0 |
| four surface variables hidden | 8 of 8 (95% interval on finishing: 63%–100%) | 67 / 0 / 0 / 32 | +0.2% per century | 97 / 0 / 0 / 2 |
| slow-field loss weights, no height fix (control) — 30 years | 8 of 8 (95% interval on finishing: 63%–100%) | 0 / 99 / 0 / 0 | +1564.5% per century | 0 / 69 / 22 / 8 |

**Table 2.** Drift per field over the repeated-forcing years, 2050 to the end.

The method passes its own check: it flags every field of the control model, whose error grows by +1564% per century at the median and whose climate drifts in 91 of 99 fields. Its 2-m temperature, column water vapour and lowest-level temperature all drift up, by 598, 2162 and 839 σ per century.

Against that, neither December model drifts. No field of either model drifts up or down, in its error or its climate. The climate is stable in 99 of 99 fields for the December model and 97 for the hidden-inputs model; the error is stable in 74 and 67 fields, and the rest are inconclusive. Almost all of these (24 of 25 and 30 of 32) are temperatures, winds, heights and humidity at the top seven levels, whose year-to-year swings leave wide intervals. With 8 of 8 simulations finishing, the chance that a simulation of either model fails within 100 years is below 37% at 95% confidence: 8 simulations cannot rule out more than that.

[Climate drift](figures/climate_drift_by_field.png)

*Figure 1. The climate drift of every field, with its 95% interval; the shaded band is the stable range. Grey is stable and orange inconclusive.*

| field | December model: error drift (%/century) | climate drift (σ/century) | four surface variables hidden: error drift (%/century) | climate drift (σ/century) |
|---|---|---|---|---|
| surface pressure (`PS`) | +0.9 [-1.6, +3.4] | -0.16 [-0.32, -0.00] | +1.3 [-3.2, +5.8] | +0.09 [-0.00, +0.19] |
| 2-m temperature (`TREFHT`) | -0.3 [-2.0, +1.4] | -0.05 [-0.38, +0.28] | +1.5 [-2.2, +5.2] | +0.14 [-0.10, +0.39] |
| column water vapour (`TMQ`) | +0.7 [-0.4, +1.7] | -0.17 [-0.33, -0.01] | -2.8 [-5.7, +0.1] | +0.09 [-0.00, +0.19] |
| precipitation (`PRECT`) | -0.2 [-1.4, +1.1] | -0.19 [-0.58, +0.20] | -0.7 [-2.6, +1.2] | +0.18 [-0.09, +0.45] |
| temperature, level 17 (next to the ground) (`T_l17`) | -0.3 [-2.3, +1.7] | -0.07 [-0.42, +0.27] | +1.6 [-2.2, +5.3] | +0.14 [-0.12, +0.40] |
| height, level 12 (`Z3_l12`) | -0.5 [-3.6, +2.6] | -0.14 [-0.46, +0.17] | +0.5 [-4.6, +5.5] | +0.11 [-0.03, +0.26] |
| east-west wind, level 3 (`U_l03`) | -5.6 [-13.7, +2.5] | +0.12 [-0.09, +0.32] | -0.9 [-10.2, +8.4] | -0.07 [-0.28, +0.14] |

**Table 3.** Key fields: the mean trend across the 8 simulations and its 95% interval.

![December model, key fields](figures/global_mean_by_year_december.png)

*Figure 2. The December model's annual global mean of six key fields in each simulation (thin lines) and their median (thick), against E3SM's 2015–2044 mean ±2 and ±3 σ (grey bands). The orange band is 2050–59.*

### When does stability stop, and which fields go first?

For each simulation and field we measured how far the annual global mean moved from its own 2050–59 level, in units of E3SM's year-to-year σ, and marked an *onset* where it stayed more than 3 σ away for 3 years in a row (from 2060 on).

| model | field | simulations with an onset | onset years | median largest departure | climate drift (σ/century) | year-to-year σ, model vs E3SM |
|---|---|---|---|---|---|---|
| December model | north-south wind, level 4 (`V_l04`) | 6 of 8 | 2093, 2095, 2103, 2118, 2137, 2139 | 6.1 σ | +0.11 [-0.68, +0.90] | 2.4× |
| December model | sea-level pressure (`PSL`) | 5 of 8 | 2069, 2082, 2090, 2100, 2124 | 6.6 σ | -0.04 [-0.82, +0.75] | 2.4× |
| four surface variables hidden | north-south wind, level 4 (`V_l04`) | 8 of 8 | 2061, 2062, 2066, 2069, 2074, 2086, 2099, 2128 | 13.0 σ | +0.35 [-0.69, +1.38] | 4.1× |
| four surface variables hidden | temperature, level 3 (`T_l03`) | 2 of 8 | 2069, 2141 | 4.7 σ | +0.29 [-0.18, +0.75] | 1.9× |
| four surface variables hidden | temperature, level 0 (model top) (`T_l00`) | 2 of 8 | 2131, 2140 | 5.8 σ | +0.36 [-0.44, +1.17] | 2.1× |

**Table 4.** Every field that reached an onset in at least one simulation.

No field went unstable in the sense of the control model. The onsets in Table 4 are all in fields in which no trend was detected. Three of the five rows are shown to be stable; for the hidden-inputs model's level-4 north-south wind and level-0 temperature the interval of the climate drift is too wide to say (inconclusive). The global means of these fields wander further from one year to the next than E3SM's do (the last column: 2.4× E3SM's year-to-year σ for the level-4 north-south wind in the December model, 4.1× in the hidden-inputs model), so they cross a band drawn from E3SM's variability without a detected drift. Ranked by the number of simulations with an onset, the order we fixed beforehand, the level-4 north-south wind (in the lower stratosphere) comes first in both models: all 8 simulations of the hidden-inputs model, with a median onset year of 2071.5, against 6 of 8 for the December model, with a median onset year of 2110.5. In time, the December model's earliest onsets are in sea-level pressure (5 of 8 simulations, median 2090).

The fields that moved furthest from their 2050–59 level, the ones to watch in longer simulations (median largest departure over the 8 simulations):
- **December model:** sea-level pressure 6.6 σ; north-south wind, level 4 6.1 σ; temperature, level 0 (model top) 6.0 σ; north-south wind, level 5 4.2 σ; temperature, level 3 3.5 σ; north-south wind, level 3 3.5 σ.
- **hidden-inputs model:** north-south wind, level 4 13.0 σ; temperature, level 0 (model top) 5.8 σ; temperature, level 3 4.7 σ; temperature, level 1 4.0 σ; north-south wind, level 9 3.9 σ; sea-level pressure 3.9 σ.

They are almost all stratospheric temperatures and north-south winds (levels 0–5) plus sea-level pressure. The overview's caution about the stratosphere covers only the east-west wind, which is not among these fields.

[Largest departure per field and simulation](figures/max_z_heatmap.png)

*Figure 3. The largest departure of each field's annual global mean from its 2050–59 level, in each simulation (σ = E3SM's year-to-year standard deviation); dots mark onsets. The control model, on the right, saturates.*

We also looked for the early-warning signs that precede many instabilities: a rise over time in the year-to-year variance or the year-to-year correlation of a field's global mean. No field of either model shows a rise (0 and 0 fields with rising variance, 0 and 0 with rising correlation).

### The two models compared

Run by run, the hidden-inputs model's error drifts less than the December model's in 2 fields and more in 1, with no clear difference in 96. Its climate drifts less in 10 fields (temperatures at levels 11–14 and heights at levels 8–13) and more in 3 (north-south winds at levels 3 and 6, height at level 0), with no clear difference in 86.  See image below at the link:

[Comparison](figures/compare_sd_vs_december.png)

*Figure 4. The hidden-inputs model minus the December model, field by field: error drift (left) and the size of the climate drift (right). Left of zero, the hidden-inputs model drifts less.*

### Is the stability real, or is the model overfitting?

A model that never drifts may have learned a stable climate, or it may simply sit on the climate it was trained on. Two facts make the second possibility worth testing. First, the E3SM simulation we train on repeats one year of sea-surface temperature, sea ice and sunlight, so the model's seven forcing inputs are the same in every year (we checked: the largest difference between the 2015 and the 2049 forcing is 0). The model cannot tell one year from another, and E3SM's own slow changes, which come from greenhouse gases and aerosols, are invisible to it. Second, every score so far measures the distance from the 2015–2044 climate, which is also the training period. We ran four more tests, written down before any number was computed ([`PREREG_overfitting.md`](PREREG_overfitting.md)).

**Training years against held-out years.** This is the usual test for overfitting: a model that has memorised its training data does clearly better on it than on data it has never seen. We made 3-day forecasts with each model from 32 start dates in the training years 2018, 2026, 2034 and 2042, and from 16 start dates in 2048 and 2049, years used neither in training nor in choosing a checkpoint, and compared each forecast with E3SM (Table 5).

| lead | December model | four surface variables hidden | two groups of training years (for scale) |
|---|---|---|---|
| 6 h | 1.029 [1.015, 1.047] | 1.030 [1.017, 1.047] | 1.012 |
| 24 h | 1.145 [1.131, 1.169] | 1.148 [1.128, 1.168] | 1.008 |
| 72 h | 1.380 [1.353, 1.407] | 1.379 [1.347, 1.410] | 1.002 |

**Table 5.** Forecast error from the held-out start dates divided by the error from the training start dates: the median over the 99 fields, with its 95% interval. The last column compares the training years (2018, 2034) with (2026, 2042), the same way, for the December model.

**Both models forecast their training years better than unseen years.** Forecasts from the held-out years are 3% worse at 6 hours, 14% at 24 hours and 38% at 72 hours, while two groups of training years differ by at most 1%. The gap covers every field: at 72 hours all 99 are worse from the held-out years, by 13% to 194%, and at 24 hours 83 of 99 are more than 10% worse. For most fields the gap is not caused by the held-out years being a different climate: the four training years all score within about 1% of their average at every lead, including 2042, the training year closest in climate to the held-out years, while 2048 and 2049 score 1.38 and 1.39 at 72 hours. The forecasts are better exactly for the years the model was trained on. The exception is the largest gaps, in humidity at levels 0–3 (2.2–2.9 times worse at 72 hours). With temperature at levels 0–1 and height at level 0, these are the 7 fields where E3SM's own climate moved most between the two periods, driven by greenhouse gases the model does not see: their median gap is 2.16, against 1.37 for the other 92 fields. For the four humidity fields a shifted climate is the likely cause, because their gaps are already 1.27–1.83 at 6 hours; we infer this and did not test it. The other three do not stand out as much: the temperature at level 1, the field whose climate moved most relative to its noise, has a gap of 1.36, below the median of the other fields; the temperature at level 0 has 1.45 and the height at level 0 has 1.70 ([`overfitting_by_field.csv`](overfitting_by_field.csv)). The gap meets the pre-registered definition of overfitting, a gap between training and unseen data; it is not the stricter kind, in which errors on unseen data grow with more training (see the checkpoints below).

*[Figure 5](figures/overfitting_gap.png): The forecast error ratio of Table 5 at each lead, with its 95% interval; grey crosses are the two groups of training years. The shaded band is the pre-registered "no overfitting" range and the dashed line the overfitting threshold.*

**Response to a warmer and a cooler ocean.** We raised the sea-surface temperature by 2 K over the open ocean (sea ice and land unchanged) for both models, and lowered it by 2 K for the December model, starting from the same 8 states as the 100-year simulations. Each simulation was compared with the matching 100-year simulation over 2046–2049 (Table 6). Experiments that warm the ocean of a physical climate model uniformly give a known answer, scaled here to 2 K over 65% of the globe.

| simulation | 2-m temperature (K) | over the ocean (K) | over land (K) | column water vapour | precipitation | tropical warming, level 10 / level 17 |
|---|---|---|---|---|---|---|
| expected for +2 K | +1.5 to +3.0 | about +2 | more than the ocean | +8% to +20% | +1% to +10% | above 1.2 |
| December model, +2 K | +0.38 [+0.37, +0.39] | +0.48 | +0.17 | +1.8% | +1.6% | 0.95 |
| December model, −2 K | -0.38 [-0.40, -0.36] | -0.46 | -0.21 | -1.7% | -1.6% | 0.93 |
| four surface variables hidden, +2 K | +0.30 [+0.28, +0.31] | +0.36 | +0.15 | +1.2% | +1.6% | 0.85 |

**Table 6.** The change in each global mean, the mean over 8 simulations with the 95% interval for the 2-m temperature. Every simulation finished.

**The response to a changed ocean is pinned to the training climate (recorded class of this test: `PINNED`).** With the ocean 2 K warmer, the December model's 2-m temperature rises by only 0.38 K, about a fifth of what is expected; over the ocean the air warms by 0.48 K above a sea surface that is 2 K warmer. Water vapour rises by 1.8% instead of 8%–20%, land warms less than the ocean rather than more, and the upper tropical troposphere does not warm more than the surface. The response has the right sign, is the same size with the ocean cooled, and the 8 simulations agree closely, so the model does see the ocean; it responds weakly, and the hidden-inputs model more weakly still (0.30 K). That is what one would expect of a model that never saw the ocean change from one year to the next.

*[Figure 6](figures/overfitting_ocean_response.png): The responses of Table 6; the grey bands are the expected ranges for +2 K (and their mirror images for −2 K).*

**The climate in the held-out years, and a fairer score.** Over 2045–2049 each December simulation's climate is 1.37 times further from the training climate than E3SM's own 2045–2049 climate is (median over fields; 1.29 with the four surface variables hidden), so its climate is not suspiciously close to the training climate (the recorded class of this test is `GENERALIZES` for both models; [`overfitting_summary.md`](overfitting_summary.md)), and its distance from E3SM's held-out climate is only 19% larger than from the training climate (21% with the four surface variables hidden). The exceptions are 8 fields at the top of the model (temperature at levels 0–2, height at level 0 and humidity at levels 0–3), which stay at the training climate where E3SM, driven by greenhouse gases, moved away. This test is weak: in 88 of 99 fields E3SM's own change between the two periods is mostly year-to-year noise. Finally, scored against E3SM's 2045–2049 climate instead of the 2015–2044 one, the 100-year simulations still drift in no field: 73 fields are stable and 26 inconclusive for the December model, 73 and 26 with the four surface variables hidden. The errors are 5%–7% higher against the held-out climate at every horizon.

*[Figure 7](figures/overfitting_heldout_climate.png): For each field, the distance of the model's 2045–2049 climate from the training climate divided by the distance of E3SM's own 2045–2049 climate from it; below the dashed line the model would be pinned to the training climate.*

**Across checkpoints.** Every result above is for epoch 40, the checkpoint all the studies use. We repeated the forecast test at every fourth epoch and the warmer-ocean test at epochs 8, 24 and 32 (epoch 40 is the result above), each against its own unchanged control, for both models ([`PREREG_overfitting_sweep.md`](PREREG_overfitting_sweep.md); Table 7).

| epoch | December model: held-out / training, 72 h | held-out error, against epoch 40 | 2-m temperature for +2 K | four surface variables hidden: held-out / training, 72 h | held-out error, against epoch 40 | 2-m temperature for +2 K |
|---|---|---|---|---|---|---|
| 4 | 1.090 (inconclusive) | +36% |  | 1.091 (inconclusive) | +36% |  |
| 8 | 1.192 (overfit) | +16% | +0.32 K | 1.187 (overfit) | +16% | +0.21 K |
| 12 | 1.242 (overfit) | +8% |  | 1.245 (overfit) | +9% |  |
| 16 | 1.284 (overfit) | +5% |  | 1.299 (overfit) | +6% |  |
| 20 | 1.317 (overfit) | +3% |  | 1.325 (overfit) | +4% |  |
| 24 | 1.203 (overfit) | +9% | +0.33 K | 1.208 (overfit) | +11% | +0.24 K |
| 28 | 1.290 (overfit) | +5% |  | 1.297 (overfit) | +5% |  |
| 32 | 1.334 (overfit) | +3% | +0.38 K | 1.338 (overfit) | +3% | +0.28 K |
| 36 | 1.367 (overfit) | +1% |  | 1.369 (overfit) | +1% |  |
| 40 | 1.380 (overfit) | (reference) | +0.38 K | 1.379 (overfit) | (reference) | +0.30 K |

**Table 7.** The forecast error ratio of Table 5 at 72 hours for each checkpoint, with its pre-registered class; the held-out forecast error at 72 hours relative to epoch 40 (median over the 99 fields; descriptive); and the 2-m temperature response to a 2 K warmer ocean (expected +1.5 to +3.0 K), measured at epochs 8, 24, 32 and 40 only. The sweep reproduces the epoch-40 ratios of Table 5 exactly, but not their 95% intervals, which differ in the third decimal: 1.352–1.409 in [`overfitting_sweep_by_checkpoint.csv`](overfitting_sweep_by_checkpoint.csv) against 1.353–1.407 in Table 5 for the December model. We have not traced the cause.

**The gap grows with training, but has not yet started to hurt.** From epoch 8 on, every checkpoint of both models meets the overfitting threshold; only epoch 4 does not (1.09 at 72 hours for both models, inconclusive). The gap grows steadily with training (rank correlation with epoch 0.90 and 0.87), except at epoch 24, where the learning rate restarts and the gap falls back to 1.20 before growing again. The forecasts of the held-out years still improve almost every epoch, though, and are best at epoch 40 for both models: training longer helps on years the model never saw, only much more on the years it trained on. Epoch 4 is no better model: it overfits less because it fits everything worse, and its held-out forecasts are 36% worse than epoch 40's. The weak response to the ocean is there at each of the four checkpoints tested, +0.32 K at epoch 8 rising to +0.38 K at epoch 40 for the December model, and weaker still with the four surface variables hidden; it is not a result of training too long.

*[Figure 8](figures/overfitting_sweep.png): Left, the forecast error ratio at 24 hours (dashed) and 72 hours (solid) for each checkpoint, with the two groups of training years in grey; the dotted line marks the learning-rate restart. Right, the 2-m temperature response to a 2 K warmer ocean, with the expected range shaded.*

**Forecast skill on the held-out years, and the earlier best models.** A gap matters less if the forecasts of unseen years are still good. We made 10-day forecasts from the same 48 start dates for nine checkpoints: the December model and the hidden-inputs model at epochs 8, 20 and 40, the previous best model (November, epoch 40), and two October picks (the same November training run at epoch 16, and a run with the dry-air correction in simulation only at epoch 15) ([`PREREG_forecast_skill.md`](PREREG_forecast_skill.md); Table 8). Besides the error we measured the anomaly correlation (ACC): the correlation of the forecast's departure from E3SM's monthly climate with the true departure, where 1 is perfect and 0.6 is the usual limit of a useful forecast.

| held-out years | day 1 | day 3 | day 5 | day 10 |
|---|---|---|---|---|
| December model: 500 hPa height error, ACC | 7.5 m, 0.993 | 14.8 m, 0.973 | 28.2 m, 0.897 | 63.7 m, 0.495 |
| previous best model: 500 hPa height error, ACC | 7.3 m, 0.993 | 14.6 m, 0.974 | 26.8 m, 0.908 | 62.2 m, 0.508 |
| December model: 850 hPa temperature error | 0.85 K | 1.27 K | 1.92 K | 3.52 K |
| December model: 2-m temperature error | 0.91 K | 1.20 K | 1.61 K | 2.69 K |
| December model: precipitation ACC | 0.78 | 0.60 | 0.40 | 0.15 |
| 500 hPa height error of persistence, of climatology | 48.6 m, 64.4 m | 73.0 m, 64.3 m | 80.1 m, 62.5 m | 85.8 m, 62.9 m |

**Table 8.** Forecasts from the 16 held-out start dates (2048–2049). Persistence repeats the starting state; climatology forecasts E3SM's monthly climate.

**The forecasts of unseen years are skilful, and the December model is no more overfitted than its predecessors.** Every one of the nine checkpoints is useful at day 5 (500 hPa height ACC 0.86–0.91) and, for the median field, beats persistence and climatology to day 5; by day 10 the error reaches that of climatology. Precipitation is the exception: it beats climatology only to day 3 (6.19 against 7.48 mm/day), and at day 5 its error (7.60 mm/day) is that of climatology (7.50), although its ACC is still positive (0.40). The December model and the previous best are indistinguishable: no field is clearly better or worse at days 3 and 5, in error or ACC. Their gaps are the same too (the December model's day-3 gap minus the previous best's is -0.002, 95% interval -0.022 to +0.015). The gap depends on how long a model was trained, not on which recipe: 1.19 at day 3 for the December model at epoch 8, 1.28–1.30 for the October picks at epochs 15 and 16, and 1.38 for every epoch-40 model.

*[Figure 9](figures/forecast_skill_acc.png): The anomaly correlation of four fields on the held-out years, for every checkpoint, with persistence dashed and the 0.6 limit dotted. [Figure 10](figures/forecast_skill_gap.png): The held-out / training error ratio at each lead, for every checkpoint.*

**Does the model use the ocean?** The weak response to a warmer ocean could mean the model ignores the sea-surface temperature, or uses it too weakly. Replacing the ocean by its climatology would change nothing here, since it already repeats one year, so we altered its seasonal cycle instead, for the December model: an ocean held at its annual mean, and an ocean half a year out of phase, with sea ice changed alike ([`PREREG_sst_ablation.md`](PREREG_sst_ablation.md); Table 9).

| | ocean at its annual mean | ocean half a year out of phase |
|---|---|---|
| typical change of the sea surface | 2.2 K | 4.3 K |
| 3-day forecast error, altered / real ocean: median field, 2-m temperature | 1.009, 1.053 | 1.031, 1.187 |
| how far the air over the open ocean follows the sea surface (physically about 1) | 0.32 [0.31, 0.33] | 0.34 [0.33, 0.34] |
| seasonal cycle of the air over the open ocean that remains | 75% | |

**Table 9.** The ocean input test, December model, epoch 40. The slope is that of the monthly change in 2-m temperature on the monthly change in sea-surface temperature, over the open ocean in 2046–2049, from 8 runs paired with 8 runs on the real ocean, with its 95% interval.

**The model uses the ocean, but only about a third as much as it should.** Whichever way the ocean is changed, the air above the open ocean follows it with a slope of 0.32–0.34, where physically it follows almost one for one; the uniform +2 K test gave 0.24. Without the ocean's seasonal cycle, the air over the ocean keeps 75% of its own seasonal cycle: the model makes most of it from sunlight and its own state. Short forecasts barely notice a changed ocean, except when it is half a year out of phase (2-m temperature 19% worse at 3 days). This slope was measured at epoch 40 only. The weak response to a 2 K warmer ocean is there at each of the four checkpoints tested (epochs 8, 24, 32 and 40; Table 7) and was not tested at epoch 60. An ocean that repeats one year is the likely cause, but no model here was trained on a varying ocean, so the cause is not established.

**Two reviews by Claude agents.** Two agent reviewers (language-model agents, not human reviewers), one reading this project's own record and one the published literature, were given only the measured facts and asked whether this is overfitting or an acceptable error. Both judged it a benign gap. No report file is kept in this folder; the record we have is the CHANGELOG entry of 2026-12-20. In every forecast record we have, the error on unseen years falls with training. The validation loss logged during the December model's training (on 2045–2047, raw weights; `validation loss` in the run's `out.log`) falls every epoch from 0.1604 at epoch 1 to 0.01848 at epoch 40 (0.01851 for the averaged weights that are simulated), except at the learning-rate restart (epoch 24). The earlier forecast checks on 2048–2049 kept improving with training in the previous best's run: the 6-hour error fell to epoch 63, and the 14-day anomaly correlation was higher at epochs 43 and 56 (0.595 and 0.594) than at epoch 16 (0.574); it is not given for epoch 63 ([`../2026-11-02_g4d_e63_readout/README.md`](../2026-11-02_g4d_e63_readout/README.md)). The same readout shows that run's five-year climate score, on 2045–2047, getting worse after epoch 43, so this holds for forecast error and not for every score. The literature review reported a close parallel, which we have not checked against the paper: the ACE emulator, trained on a simulation with an annually repeating ocean, showed “clear signs of overfitting” with 10 years of training data, only in its stratospheric variables, which did not occur with 100 years (Watt-Meyer et al. 2023, arXiv:2310.02074, appendix I.2). Both reviews named the remedy for the gap as more varied training data rather than an earlier checkpoint, and both treated the weak ocean response as a separate limit of the data.

## Why We Tried It, and What We Concluded

We tried it because a 30-year test cannot see a slow drift, and a model meant for long climate simulations has to hold its climate for longer than that. The conclusion is that both December models are stable for at least 100 years: their errors stay where they were at 30 years, and no field of either model drifts. Stability does not stop within 100 years. What the long runs do show is where to look first if it ever does. One place is the lower stratosphere's north-south wind and temperatures, whose global means vary more than E3SM's from year to year (2.4 times as much for the level-4 wind) and more so with the four surface variables hidden (4.1 times). The other is sea-level pressure, which varies 2.4 times as much as E3SM's in the December model but 1.5 times with the four surface variables hidden, where it reached no onset (`stability.json`).

The training-against-unseen-years tests qualify this. The stability is real, in the sense that no field drifts even against E3SM's held-out climate, but it is the stability of a model that barely responds to its ocean and that has a clear generalization gap: at 72 hours its forecast error is typically 38% larger on unseen years than on the years it was trained on. Both are what we would expect of a model trained on one repeating ocean year, though no test here varies the training data, and they mean that 100 stable years do not yet show the model would get a changing climate right. The gap meets the pre-registered `OVERFIT` threshold, but it is not harmful overfitting, in which errors on unseen years would rise with more training: the checkpoint sweep shows the gap growing with training while the held-out forecasts still improve up to epoch 40, and the weak ocean response at each of the four checkpoints tested. No earlier checkpoint is a better choice: the only one below the threshold, epoch 4, forecasts the held-out years 36% worse than epoch 40. In the one run we tested for this, longer training did not change the picture. A second training run of the December recipe went on to epoch 60 ([`PREREG_epoch60.md`](PREREG_epoch60.md)). From epoch 40 to 60 its 72-hour gap widened from 1.375 to 1.415, but its forecasts of the unseen years still improved for the typical field (at day 3, 26 fields better and 1 worse, by 0.8% in the median), and its 30-year climate did not clearly change (median +0.4%; 3 fields better, 0 worse). The one field that got worse at day 3 was precipitation, in error only: its anomaly correlation did not get worse, and at day 5 no field was worse. The 26 that improved are temperatures, winds and heights at levels 0–7, plus the temperature and humidity at level 14. The second training run with the four surface variables hidden was not given the forecast test; its 30-year climate at epoch 60 was 1.17% further from E3SM's than at epoch 40, with no field better and 4 worse (`runs/makani_eval/thirty_year_tests/seed2_pairs_2026-12-27/hidden_s2_e60_vs_e40`). The response to the ocean was not tested at epoch 60 in either run. The forecasts of unseen years nevertheless remain skilful to day 5 (500 hPa height ACC 0.90 for the December model), as good as the previous best's, and the earlier models carry the same gap. The ocean test shows that the weak response is general: whichever way the ocean is changed, the air above the open ocean follows it with a slope of about a third (0.32 and 0.34, against 0.24 for the uniform 2 K). As it stands, the model cannot be used for a changed climate. For a model meant to simulate one, that, not the gap, is the limit to address. We expect it to need training data in which the ocean varies; that has not been tested.

Two limits remain. Eight simulations per model can only bound the failure rate (below 37%), not rule out rare failures. And the hidden-inputs model's small advantage over the December model (1.8% at 30 years) is no larger than the difference between two training runs of one recipe: a second training run changed the 30-year error by +1.4% for the December recipe and by +2.6% for the recipe with the four surface variables hidden. Between the two second training runs the advantage was 0.8% at epoch 40 (13 fields better, 2 worse). The gain in 2-m temperature and 2-m humidity repeated; a gain in the climate as a whole larger than a change of seed is not established, so this study does not decide between the two models ([study 10](../2026-12-14_experiments_overview/studies/10_hidden_inputs.md), Table 6).

The numbers for every field, with standard errors and intervals: [`stability_by_field.csv`](stability_by_field.csv). The analyses: `makani_sfno/thirty_year_test/long_stability.py` and, for the overfitting tests, `overfitting.py`, `forecast_skill.py` and `sst_ablation.py` with `sst_perturbed_rollout.py` (their jobs: `submit_overfitting.sh`, `polaris_overfitting_sweep.pbs`, `polaris_forecast_skill.pbs`, `polaris_sst_ablation.pbs`); the 100-year simulations: `submit_thirty_year_test.sh --years 100`.

## Files in this folder

| file | what it is |
|---|---|
| [`PREREG.md`](PREREG.md) | the tests and thresholds, written before any number was computed |
| [`stability_by_field.csv`](stability_by_field.csv) | every field of every model: trends, standard errors, intervals, verdicts, onsets |
| [`summary.md`](summary.md) | the analysis job's own summary, copied unchanged; its six figure links point beside the file, and the figures are in `figures/` |
| [`polaris_long_stability.pbs`](polaris_long_stability.pbs) | the job that ran the analysis (debug queue, about 10 minutes) |
| [`figures/climate_drift_by_field.png`](figures/climate_drift_by_field.png) | Figure 1: climate drift per field, both models |
| [`figures/error_drift_by_field.png`](figures/error_drift_by_field.png) | error drift per field, both models |
| [`figures/global_mean_by_year_december.png`](figures/global_mean_by_year_december.png) | Figure 2: key fields year by year, December model |
| [`figures/global_mean_by_year_sd.png`](figures/global_mean_by_year_sd.png) | the same, four surface variables hidden |
| [`figures/global_mean_by_year_bp16.png`](figures/global_mean_by_year_bp16.png) | the same, the control model (30 years) |
| [`figures/max_z_heatmap.png`](figures/max_z_heatmap.png) | Figure 3: largest departure per field and simulation |
| [`figures/early_warning_december.png`](figures/early_warning_december.png) | rolling variance and year-to-year correlation, December model |
| [`figures/early_warning_sd.png`](figures/early_warning_sd.png) | the same, four surface variables hidden |
| [`figures/compare_sd_vs_december.png`](figures/compare_sd_vs_december.png) | Figure 4: the two models compared |
| [`PREREG_overfitting.md`](PREREG_overfitting.md) | the overfitting tests and their thresholds, written before any number was computed |
| [`overfitting_by_field.csv`](overfitting_by_field.csv) | every field of both models: forecast error ratios at 6, 24 and 72 hours, the held-out climate distances, and the drift against the held-out climate |
| [`overfitting_summary.md`](overfitting_summary.md) | the overfitting analysis job's own summary, copied unchanged; the `PREREG.md` its first line names is `PREREG_overfitting.md` in this folder |
| [`figures/overfitting_gap.png`](figures/overfitting_gap.png) | Figure 5: training years against held-out years |
| [`figures/overfitting_ocean_response.png`](figures/overfitting_ocean_response.png) | Figure 6: the response to the ocean changed by ±2 K |
| [`figures/overfitting_heldout_climate.png`](figures/overfitting_heldout_climate.png) | Figure 7: the climate in the held-out years |
| [`PREREG_overfitting_sweep.md`](PREREG_overfitting_sweep.md) | the checkpoint sweep's tests and thresholds, written before any number was computed (the `../overfitting_2026-12-16/PREREG.md` it cites is `PREREG_overfitting.md` in this folder) |
| [`overfitting_sweep_by_checkpoint.csv`](overfitting_sweep_by_checkpoint.csv) | every checkpoint of both models: forecast error ratios, their classes, and the response to a 2 K warmer ocean |
| [`overfitting_sweep_summary.md`](overfitting_sweep_summary.md) | the sweep job's own summary, copied unchanged; the `PREREG.md` it names is `PREREG_overfitting_sweep.md` here |
| [`figures/overfitting_sweep.png`](figures/overfitting_sweep.png) | Figure 8: the overfitting tests by checkpoint |
| [`PREREG_forecast_skill.md`](PREREG_forecast_skill.md) | the forecast-skill tests and their thresholds, written before any number was computed |
| [`forecast_skill_key_fields.csv`](forecast_skill_key_fields.csv) | every checkpoint: error and ACC of seven key fields at days 1, 3, 5 and 10, on held-out and training years, with persistence and climatology |
| [`forecast_skill_summary.md`](forecast_skill_summary.md) | the forecast-skill job's own summary, copied unchanged; the `PREREG.md` it names is `PREREG_forecast_skill.md` here |
| [`figures/forecast_skill_acc.png`](figures/forecast_skill_acc.png) | Figure 9: anomaly correlation on the held-out years |
| [`figures/forecast_skill_gap.png`](figures/forecast_skill_gap.png) | Figure 10: the held-out / training error ratio by lead and checkpoint |
| [`PREREG_sst_ablation.md`](PREREG_sst_ablation.md) | the ocean input test and its thresholds, written before any number was computed |
| [`sst_ablation_summary.md`](sst_ablation_summary.md) | the ocean input test's own summary, copied unchanged; the `PREREG.md` it names is `PREREG_sst_ablation.md` here |
| [`PREREG_epoch60.md`](PREREG_epoch60.md) | the epoch-60 tests of the December recipe's second training run: their rules, written before any number was computed, and the readout |

The full result files stay with the runs: `stability.json` in `runs/makani_eval/thirty_year_tests/stability_100yr_2026-12-16/`, `overfitting.json` in `runs/makani_eval/thirty_year_tests/overfitting_2026-12-16/`, `sweep.json` in `runs/makani_eval/thirty_year_tests/overfitting_sweep_2026-12-17/`, `skill.json` in `runs/makani_eval/thirty_year_tests/forecast_skill_2026-12-19/`, `ablation.json` in `runs/makani_eval/thirty_year_tests/sst_ablation_2026-12-19/`, and for the epoch-60 tests `skill.json` in `runs/makani_eval/thirty_year_tests/forecast_skill_e60_2026-12-27/` and `comparison/comparison.json` and `extremes/extremes.json` in `runs/makani_eval/thirty_year_tests/E-eq-hooktrain-s2-e60-extremes-1227/`.
