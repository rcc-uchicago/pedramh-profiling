# Study 11 — How Long Do the Simulations Stay Stable?

[Back to the experiments overview](../2026-12-14_experiments_overview/README.md) (this is its study 11)

## The Question

Every study so far judged a model on 30-year simulations: how close its climate stayed to E3SM's over the final decade, 2065–74. A model can pass that test and still be creeping away, too slowly to see in 30 years. We asked two questions of the two best models. Does their climate hold for 100 years? And if it does not, when does stability stop, and which fields go first?

## What We Ran

We ran the **December model** and the December model with the **four surface variables hidden** (study 10) for 100 years, 2045–2144, 8 times each from the alternative start dates. From 2050 on, the 2049 forcing repeats every year, so a model whose climate holds should keep the same errors year after year. All 16 simulations finished all 100 years, and no field ever drifted more than three standard deviations from the climate.

As a check on the method, we also analysed a model we already knew drifts: the **slow-field loss weights model** (dry-air constraint in training, no height fix, epoch 16; study 8), whose 30-year simulations warm and moisten without limit. Any test that calls the December models stable has to flag that one.

The tests and their thresholds were written down before any number was computed ([`PREREG.md`](PREREG.md)). Each simulation counts once, so every interval below is across 8 simulations, and counts over the 99 fields are corrected for testing many fields at once (Benjamini–Hochberg).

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

Against that, neither December model drifts. No field of either model drifts up or down, in its error or its climate. The climate is stable in 99 of 99 fields for the December model and 97 for the hidden-inputs model; the error is stable in 74 and 67 fields, and the rest are inconclusive, mostly stratospheric winds and temperatures whose year-to-year swings leave wide intervals. With 8 of 8 simulations finishing, the chance that a simulation of either model fails within 100 years is below 37% at 95% confidence: 8 simulations cannot rule out more than that.

![Climate drift](figures/climate_drift_by_field.png)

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

No field went unstable in the sense of the control model. The onsets in Table 4 are all in fields with no trend: their global means wander further from one year to the next than E3SM's do (the last column: 2.4× E3SM's year-to-year σ for the level-4 north-south wind in the December model, 4.1× in the hidden-inputs model), so they cross a band drawn from E3SM's variability without drifting away. The level-4 north-south wind (in the lower stratosphere) is the first such field in both models, and much earlier in the hidden-inputs model: in all 8 of its simulations, against 6 of 8 in the December model.

The fields that moved furthest from their 2050–59 level, the ones to watch in longer simulations (median largest departure over the 8 simulations):
- **December model:** sea-level pressure 6.6 σ; north-south wind, level 4 6.1 σ; temperature, level 0 (model top) 6.0 σ; north-south wind, level 5 4.2 σ; temperature, level 3 3.5 σ; north-south wind, level 3 3.5 σ.
- **hidden-inputs model:** north-south wind, level 4 13.0 σ; temperature, level 0 (model top) 5.8 σ; temperature, level 3 4.7 σ; temperature, level 1 4.0 σ; north-south wind, level 9 3.9 σ; sea-level pressure 3.9 σ.

They are almost all stratospheric temperatures and winds (levels 0–5) plus sea-level pressure. The stratosphere is also where the overview already cautions that the climate score is least reliable.

![Largest departure per field and simulation](figures/max_z_heatmap.png)

*Figure 3. The largest departure of each field's annual global mean from its 2050–59 level, in each simulation (σ = E3SM's year-to-year standard deviation); dots mark onsets. The control model, on the right, saturates.*

We also looked for the early-warning signs that precede many instabilities: a rise over time in the year-to-year variance or the year-to-year correlation of a field's global mean. No field of either model shows a rise (0 and 0 fields with rising variance, 0 and 0 with rising correlation).

### The two models compared

Run by run, the hidden-inputs model's error drifts less than the December model's in 2 fields and more in 1, with no clear difference in 96. Its climate drifts less in 10 fields (temperatures at levels 11–14 and heights at levels 8–13) and more in 3 (north-south winds at levels 3 and 6, height at level 0), with no clear difference in 86.  See image below at the link:

[Comparison](figures/compare_sd_vs_december.png)

*Figure 4. The hidden-inputs model minus the December model, field by field: error drift (left) and the size of the climate drift (right). Left of zero, the hidden-inputs model drifts less.*

## Why We Tried It, and What We Concluded

We tried it because a 30-year test cannot see a slow drift, and a model meant for long climate simulations has to hold its climate for longer than that. The conclusion is that both December models are stable for at least 100 years: their errors stay where they were at 30 years, and no field of either model drifts. Stability does not stop within 100 years. What the long runs do show is where to look first if it ever does: the lower stratosphere's north-south wind and temperatures, and sea-level pressure, whose global means vary more than E3SM's from year to year, more so with the four surface variables hidden.

Two limits remain. Eight simulations per model can only bound the failure rate (below 37%), not rule out rare failures. And the hidden-inputs model's small advantage over the December model is within the spread between two training runs of the same recipe (study 10), so this study does not decide between them.

The numbers for every field, with standard errors and intervals: [`stability_by_field.csv`](stability_by_field.csv). The analysis: `makani_sfno/thirty_year_test/long_stability.py`; the 100-year simulations: `submit_thirty_year_test.sh --years 100`.

## Files in this folder

| file | what it is |
|---|---|
| [`PREREG.md`](PREREG.md) | the tests and thresholds, written before any number was computed |
| [`stability_by_field.csv`](stability_by_field.csv) | every field of every model: trends, standard errors, intervals, verdicts, onsets |
| [`summary.md`](summary.md) | the analysis job's own summary |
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

The full result file (`stability.json`) stays with the run, in `runs/makani_eval/thirty_year_tests/stability_100yr_2026-12-16/`.
