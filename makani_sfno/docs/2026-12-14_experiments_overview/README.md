# Every 30-Year makani Experiment (2026-12-14)

Since November we have been trying to make our makani model produce stable, accurate 30-year climate simulations.
This page sets out what we varied, compares the best version of every experiment, and links to one page per study.
Each study page describes what we compared, gives the numbers and figures, and explains why we tried the idea and why
we kept it or stopped.

## The Model

makani is a neural network that emulates the E3SM climate model on a 1° grid, one step every 6 hours. We trained it on
the years **2015–2044**, used 2045–2047 for validation, and held out 2048–2049.

Every experiment used the same fields. The network reads **105 inputs**: the 98 fields that describe the atmosphere,
plus 7 prescribed fields (the land–sea mask, topography, glacier cover, natural vegetation, sea-surface temperature,
sea ice and incoming sunlight). It predicts **99 outputs**: the same 98 atmospheric fields, plus precipitation.

The 98 atmospheric fields are eight surface variables and five variables on 18 levels:
- **Surface variables:** surface pressure, sea-level pressure, 2-m temperature, 2-m humidity, 10-m wind speed, column
  water vapour, and the net solar flux at the model top and at the top of the atmosphere.
- **Variables on 18 levels:** temperature, the two wind components, humidity and geopotential height (Z3). Level 0 is
  the top of the model and level 17 is next to the ground.

### How Every Model Was Tested

We ran each model **8 times for 30 years** (2045–2074), starting from 8 different dates. From 2050 on, the 2049 forcing
repeats every year. For each year of each simulation we averaged the maps and measured how far that yearly map was
from the 2015–2044 climate. That gives one error per field per year, and **lower is better**.

To compare two models, we paired their simulations start date by start date and compared their errors over the final
decade, 2065–74. A field counts as *better* or *worse* only if the 95% confidence interval of the change excludes
zero. Our single summary number is the **median change across all 99 fields**. We call a simulation *unstable* if any
field drifts more than three standard deviations away from the climate.

One caution applies throughout. This score is not fair to the east-west wind in the stratosphere (levels 0–4). The
real atmosphere has a regular two-year oscillation there, the quasi-biennial oscillation, and a distance-from-average
score penalises a model that reproduces it while rewarding one whose winds stay still. We report those numbers but do
not decide on them.

## What We Changed

### 1. The Height Fix

Z3 is the height of each model level above sea level. The three lowest levels (15, 16 and 17) follow the terrain:
level 17 sits almost on the ground, so its height is mostly the mountain underneath. Physics gives these heights
directly from the temperature of the air below them. When calculating Z3 from the physical equation, we call it
**the height fix**.

The physical equation is the hypsometric relation: the height of a level above the ground is set by the temperature
of the air column below it, because warm air is less dense and takes up more height.

$$
Z_j = Z_{\mathrm{sfc}} + \frac{R}{g} \int_{\sigma_j}^{1} T \, \frac{d\sigma}{\sigma}
$$

Here $Z_j$ is the height of level $j$ and $Z_{\mathrm{sfc}}$ the height of the ground. $T$ is temperature, and
$\sigma = p / 1000\ \mathrm{hPa}$ is the level's pressure as a fraction of 1000 hPa, using each level's nominal
pressure. $R = 287.05$ J kg⁻¹ K⁻¹ is the gas constant of dry air and $g = 9.80665$ m s⁻² is gravity.

The model uses this in a discrete form, written as a change from each grid point's 2015–2044 average (marked with a
bar). Because the ground does not move, its height drops out:

$$
Z_j = \bar{Z}_j + \sum_{k=j}^{17} M_{jk} \, \left( T_k - \bar{T}_k \right), \qquad j = 15, 16, 17
$$

The $M_{jk}$ are fixed weights: $R/g$ times the trapezoid rule in $\ln \sigma$ from level $j$ down to the ground, with
the ground point taking the temperature of level 17. Only that step's own predicted temperatures are used. The formula
ignores changes in surface pressure, which is why we apply it only to the three levels nearest the ground, where it is
most accurate. We used the height fix in three ways (Table 1).

| name used in this document | during training | during a 30-year simulation |
|---|---|---|
| **no height fix** | The network predicts all 18 heights, and all of them count in the loss. | The network's predicted heights are used and fed back into the next step. |
| **height fix in simulation** | As above: the network still learns to predict the three lowest heights. | After every 6-hour step, the network's three lowest heights are thrown away and computed from that step's predicted temperatures. The computed values are fed into the next step. |
| **height fix built into training** | At every training step the network's three lowest heights are replaced by the computed values, and these three heights get zero weight in the loss, so the network never has to learn them. | The same replacement after every step. |

**Table 1.** The three ways we produced the three lowest heights. The height fix in simulation can be added to any
existing model; the height fix built into training needs a new training run.

### 2. The Dry-Air Constraint

The total mass of dry air in the atmosphere should stay the same. After each 6-hour step, a correction shifts the
predicted surface pressure by the same small amount everywhere, so that the global dry-air mass equals the input's.
Dry-air mass here is surface pressure minus the weight of the water column, and the water itself is left untouched.
We used the correction in two ways (Table 2).

| name used in this document | during training | during a 30-year simulation |
|---|---|---|
| **dry-air constraint in training** | The correction is on while the network trains, so it learns with it. | The correction is applied after every step. |
| **dry-air correction in simulation only** | No correction: the network trains without it. | The correction is applied after every step. |

**Table 2.** The two ways we held dry-air mass constant. Both correct dry air during simulations; they differ only in
whether the network was trained with the correction in place.

### 3. Other Things We Varied

- **Loss weights:** how much each of the 99 outputs counts in training. Normally all are equal (study 8).
- **Hidden inputs:** in study 10 a few inputs are replaced by their long-term average, so they tell the network
  nothing about the current weather. The network still predicts those fields.
- **Checkpoint and schedule:** which epoch is simulated, and the learning-rate schedule. Training normally uses a
  cosine learning-rate cycle that restarts every 20 epochs, at epochs 24 and 44.

### Model Names Used Throughout

- **Previous best model:** dry-air constraint in training, height fix in simulation, epoch 40. This is a November
  training run, with the height fix added afterwards.
- **December model:** a new training run from scratch with the dry-air correction in simulation only and the height
  fix built into training, trained for 40 epochs.

## How Much Each Field Counts in Training

During training the model's error on each of the 99 output fields is squared and added up into one number, the loss.
Every field gets the same weight, 1/99, but that does not mean every field counts equally. Each field is first scaled
by its natural range across the globe, and for some fields that range is dominated by things that never change.
Surface pressure's range is set mostly by the mountains, so its 6-hour changes look tiny once scaled.

We measured how much of the loss each field actually makes up, in the Z3 information study of 11-05 (job 7824590):

1. **Model:** the epoch-16 checkpoint of the November run with the dry-air constraint in training and no height fix.
   We used its averaged (EMA) weights, which are the ones that get simulated.
2. **Data:** 36 start times from the training years 2015–2044, spread across all 30 years, all seasons and all four
   6-hourly times of day.
3. **Forecast:** from each start time, the model made the same 5-step (30-hour) forecast it makes in training, with
   the dry-air constraint applied inside it.
4. **Loss per field:** at each of the 5 steps, the squared difference between the forecast and the true field was
   summed over the globe, weighting each grid cell by its area. Each field was in its normalised units, divided by its
   own standard deviation over the whole globe and all training years. That error was multiplied by the field's weight
   (1/99) and the step weight (1/5), and the 5 steps were added up. This is exactly the loss used in training.
5. **Share:** each field's loss was divided by the total over all 99 fields for each start time, and the result was
   averaged over the 36 start times.

An equal share would be 1/99 = 1.01%.

| field | variable | share of the loss | compared with an equal share |
|---|---|---|---|
| precipitation | `PRECT` | 10.8% | 10.7× |
| 10-m wind speed | `U10` | 1.72% | 1.7× |
| 2-m relative humidity | `RHREFHT` | 1.38% | 1.4× |
| net solar flux, model top / top of atmosphere | `FSNT`, `FSNTOA` | 0.93% each | 0.9× |
| column water vapour | `TMQ` | 0.22% | 0.2× |
| sea-level pressure | `PSL` | 0.11% | 0.1× |
| 2-m temperature | `TREFHT` | 0.064% | 0.06× |
| **surface pressure** | `PS` | **0.0095%** | **0.009×** |
| north-south wind, all 18 levels | `V_l00`–`V_l17` | 28.7% | 1.6× per level |
| relative humidity, all 18 levels | `RELHUM_l00`–`RELHUM_l17` | 37.7% | 2.1× per level |
| east-west wind, all 18 levels | `U_l00`–`U_l17` | 13.3% | 0.7× per level |
| temperature, all 18 levels | `T_l00`–`T_l17` | 3.9% | 0.2× per level |
| **geopotential height (Z3), all 18 levels** | `Z3_l00`–`Z3_l17` | **0.19%** | **0.01× per level** |

**Table 3.** The share of the training loss made up by each field when every field has the same weight. The full table
for all 99 fields is [`tables/loss_share_by_field.md`](tables/loss_share_by_field.md).

![Share of the training loss for each field](figures/loss_share_by_field.png)

*Figure 1. The share of the training loss for each of the 99 output fields when every field has the same weight (both
axes logarithmic). (a) One bar per surface variable and precipitation. (b) One line per variable on 18 levels, one
point per level from the top of the model (0) to next to the ground (17). The dashed and dotted lines mark an equal
share, 1/99 = 1.01%.*

Humidity, wind and precipitation made up about 90% of the loss (Table 3). Precipitation alone made up 10.8%, about 11
times an equal share. Therefore training is driven mostly by these fields.

Surface pressure, the heights and 2-m temperature were nearly invisible to training. As Figure 1 shows, the heights
sit 50–300 times below an equal share, and the three lowest heights (levels 15–17) make up only about 0.003% each.
Therefore giving those three heights zero weight, as the height fix built into training does, changes very little
about what the network is trained on.

Being nearly invisible to the loss did not mean being badly predicted, with one exception. Over a single 6-hour step,
most of these fields were still learned reasonably well; for surface pressure the error was roughly 0.6 of its typical
6-hour change (an estimate). The exception was the two lowest heights, levels 16 and 17, where the network did worse
than simply repeating the previous value. What went wrong in long simulations was surface pressure and those
near-surface heights drifting, and that is what the height fix addressed (study 2). The weighting experiments of
study 8 tried to correct the imbalance directly, and none of them helped. The weighting review that discussed these
numbers is [`../2026-12-01_channel_weighting/SYNTHESIS.md`](../2026-12-01_channel_weighting/SYNTHESIS.md).

## The Best Version of Every Experiment

We compared the best checkpoint of every experiment with the previous best model, on the same start dates
(Figures 2 and 3, Table 4). The best checkpoint is the one with the lowest median change, with ties going to the one
with fewer fields worse. Most rows use the standard start dates; the three December models use the alternative dates
and are compared with the previous best on those dates. Experiments that were only run at epoch 16 or 36 are
handicapped against an epoch-40 reference (study 4).

![Best version of every experiment](figures/overview_median_change.png)

*Figure 2. The median change across all 99 fields for the best checkpoint of each experiment, compared with the
previous best model. Left of zero is better. The column on the right counts the fields that were clearly better and
clearly worse.*

![Key fields, best version of every experiment](figures/key_fields_heatmap.png)

*Figure 3. The change for twelve key fields, for the same comparisons as Figure 2. Blue is better, red is worse, and
grey numbers mark no clear change.*

| experiment | best checkpoint | checkpoints considered | median change vs previous best | better / worse |
|---|---|---|---|---|
| Dry-air constraint in training, no height fix | epoch 36 | epoch 16, epoch 36, epoch 40, epoch 43 | +8.8% | 0 / 63 |
| Dry-air correction in simulation only, no height fix | epoch 15 | epoch 15 | +12.5% | 4 / 75 |
| PREVIOUS BEST: dry-air constraint in training, height fix in simulation | epoch 40 | epoch 40 | reference |  |
| Previous best recipe, second training run | epoch 36 | epoch 36 | +3.4% | 6 / 47 |
| Dry-air correction in simulation only, height fix in simulation | epoch 23 | epoch 15, epoch 23, epoch 15 alt. | +2.5% | 7 / 32 |
| Slow-field loss weights (trained from scratch), height fix in simulation | epoch 16 | epoch 16 | +1.1% | 15 / 18 |
| Constant high learning rate after epoch 36 | epoch 43 | epoch 43, epoch 56 | +1.4% | 2 / 16 |
| Constant low learning rate after epoch 36 | epoch 43 | epoch 43, epoch 56 | +1.0% | 0 / 2 |
| Height fix on five levels, using temperature, pressure and moisture | epoch 36 | epoch 36 | +1.2% | 2 / 29 |
| Height fix on three levels, using temperature, pressure and moisture | epoch 36 | epoch 36 | +3.0% | 1 / 41 |
| Mixed height fix (levels 13-14 with pressure and moisture, 15-17 from temperature) | epoch 36 | epoch 36 | +2.5% | 1 / 37 |
| Fine-tune, equal loss weights | epoch 40 + 2 | epoch 40 + 2 | +1.4% | 0 / 3 |
| Fine-tune, half equal / half slow-field loss weights | epoch 40 + 2 | epoch 40 + 2 | +2.3% | 0 / 17 |
| Fine-tune, slow-field loss weights | epoch 40 + 2 | epoch 40 + 2 | +1.2% | 8 / 5 |
| Fine-tune, the ACE2 emulator's loss weights as published | epoch 40 + 2 | epoch 40 + 2 | +2.3% | 1 / 35 |
| Fine-tune, the ACE2 emulator's weights on core fields only | epoch 40 + 2 | epoch 40 + 2 | +2.0% | 3 / 16 |
| DECEMBER MODEL: dry-air correction in simulation only, height fix built into training | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -2.0% | 16 / 0 |
| December model, four surface variables hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -4.0% | 42 / 1 |
| December model, two solar-flux variables hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -0.1% | 10 / 11 |

**Table 4.** The best checkpoint of each experiment and the checkpoints it was chosen from.

Only two models beat the previous best, both from the December recipe. With all inputs the December model was 2.0%
better at the median, with 16 fields better and none worse. With the four surface variables hidden it was 4.0%
better, with 42 fields better and 1 worse. The third December model, with the two solar-flux variables hidden, only
matched the previous best (−0.1%; 10 fields better, 11 worse). Therefore the December recipe is the first to improve
on the previous best. Every row of Table 4 is one training run; what second training runs of the two better models
showed is in [study 10](studies/10_hidden_inputs.md).

## The Studies

| study | question | outcome |
|---|---|---|
| [1](studies/01_first_models.md) | How good were our first 30-year simulations, and which checkpoint was best? | They settled rather than drifted, but with a large surface-pressure error (12–16 hPa) |
| [2](studies/02_height_fix.md) | Does the height fix help? | **Kept.** The surface-pressure error fell by about 90%, and 53–84 fields got better |
| [3](studies/03_height_fix_formula.md) | Does a more detailed formula for the height fix help more? | Stopped: no gain |
| [4](studies/04_which_epoch.md) | With the height fix on, which checkpoint gives the best climate? | **Kept epoch 40** |
| [5](studies/05_learning_rate.md) | Does a different learning-rate schedule after epoch 36 help? | Stopped: nothing beat epoch 40 |
| [6](studies/06_noise.md) | How much do results change if we simply train again? | Much less once the height fix is on: two training runs of the November recipe differed on 23 of 99 fields, against 82–90 without it. Two later pairs of runs of the December recipes differed on 20 and 42 fields, by 1.4% and 2.6% at the median |
| [7](studies/07_dry_air.md) | Should the dry-air constraint be used during training, or only during simulation? | A trade: better stratospheric wind, worse 2-m temperature. Led to study 9 |
| [8](studies/08_loss_weighting.md) | Should some fields count more in the training loss? | Stopped: unstable training, or trades between fields, never a clean gain |
| [9](studies/09_height_fix_in_training.md) | Does building the height fix into training, in a new model trained from scratch, beat adding it afterwards? | **Kept** (the December model). The first model to beat the previous best with no field worse |
| [10](studies/10_hidden_inputs.md) | Can the model do without some surface or radiation inputs? | In the first training run, hiding four surface variables gave the widest margin over the previous best; its recorded verdict is `WORSE`, because one weather condition was missed by 0.09 percentage points. In the second training runs the gain in 2-m temperature and 2-m humidity repeated; a gain in the climate as a whole larger than a change of seed is not established |
| [11](../2026-12-17-long-stability/README.md) | How long do the simulations stay stable? | Both December models hold their climate for 100 years: no field drifts (climate stable in 99 and 97 of 99 fields); the lower-stratosphere north-south wind wanders most. Tests on unseen years: a generalization gap (3-day forecast errors 38% larger on unseen years than on training years, as for the earlier models), with forecasts of unseen years still skilful (500 hPa height ACC 0.90 at day 5); the air follows a changed ocean only about a third as much as it should, so the model cannot yet be used for a changed climate |

**Table 5.** The eleven studies and their outcomes. The rows for studies 2, 6, 10 and 11 were revised on 2026-12-27.

## Current Status

### Current Best Model

The current best model is **the December model at epoch 40**: dry-air correction in simulation only, height fix built
into training, trained from scratch for 40 epochs with equal loss weights and all 105 inputs. It brings together the
three results that held up. It is the first training run of this recipe (run directory
`ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1`). One further training run of this recipe, and one of the recipe with
the four surface variables hidden, have since been trained to epoch 60 and tested; neither replaces it
([study 10](studies/10_hidden_inputs.md), Table 6).

**The height fix** ([study 2](studies/02_height_fix.md)). The heights of the three lowest levels are calculated from
temperature instead of predicted. Added to the November model, it cut the surface-pressure error by about 90%, from
14.4 to 1.2 hPa at epoch 40. It made 53–84 of the 99 fields better and at most 9 worse
(at most 2 for the November model), and left 6- and 24-hour weather
unchanged. In the December model it is built into training, so the network never spends effort on those three
heights.

**Training to epoch 40** ([study 4](studies/04_which_epoch.md)). For the November model, epoch 40 was the best
checkpoint: every other epoch was worse on 12–73 fields, except epoch 43, which tied. The December model is trained to
40 epochs, and its final epoch is the one we use.

**The December model itself** ([study 9](studies/09_height_fix_in_training.md)). On the alternative start dates it
beat the previous best model with 16 fields better, none worse, and a median change of −2.0%. It is the first model to
improve on the previous best without any field getting clearly worse, and it passed every test we had set in advance,
including stability and the stratospheric oscillation (gates `R0`–`R4` and `RS` in
[`readout.txt`](../2026-12-14_ez_mask_readout/readout/readout.txt)). A second training run of the same recipe with a
new random seed was 1.43% further from the climate at epoch 40, with no field better and 20 worse, and training that
run on to epoch 60 did not clearly change its 30-year climate (+0.40%; 3 fields better, none worse). The December
model therefore stays at epoch 40 of its first training run.

### What the Later Tests Found (added 2026-12-27)

The studies above judge a model by how close its 30-year climate stays to E3SM's. Between 12-16 and 12-27 we tested
the December model, and three further training runs, in other ways. Each paragraph below gives one result and
where its numbers are.

The simulations hold for 100 years, but the model does not respond to a changed ocean as it should
([Study 11](../2026-12-17-long-stability/README.md)). No field of the December model drifted in 100 years. With the
sea surface 2 K warmer, however, its 2-m air warmed by 0.38 K, where 1.5 to 3.0 K is expected, and over
the open ocean the air followed a changed sea surface with a slope of 0.32–0.34, where about 1 is expected.
Therefore the model cannot be used for a changed climate as it stands. The training ocean repeats one year, which
is the likely reason, but we have not trained on a varying ocean to test that.

The model forecasts the years it was trained on better than years it has not seen. At 72 hours the December model's
error was 38% larger on 2048–2049 than on training years. In the second training run this ratio was 1.375 at epoch
40 and 1.415 at epoch 60, while the error on the unseen years at day 3 still fell (26 fields better, 1 worse, median
−0.8%; [`PREREG_epoch60.md`](../2026-12-17-long-stability/PREREG_epoch60.md)). This is a generalization gap: it
widens with training, but errors on unseen years do not rise with training.

No model is ready for weather extremes
([the extremes page](../2026-12-22_december_extremes/README.md#five-scorecards-added-2026-12-27)). We scored daily
extremes for five models: the December model, the second December training run at epochs 40 and 60, and both
training runs with the four surface variables hidden. The score R is the error divided by E3SM's own sampling noise,
and the target is 1.5 or less. For the hottest 0.1% of days R was 2.9–3.1, for the coldest 0.1% of nights 2.1–2.5
and for the wettest 0.1% of days 1.8–2.0. The wettest 0.1% of days were 3.9–4.9 mm/day too weak, and the rain tail
was about 10% too narrow in all five (tail-width index 0.88–0.91), while the temperature, wind and pressure tails
had about the right width (0.96–1.02).

The rain the model lacks is not only at the scales its layers cannot resolve
([spectra readout](../2026-12-26_spectra_prereg.md)). We compared the spatial power spectrum of rain variability
with E3SM's, by spherical-harmonic degree (a higher degree is a smaller scale; the network's spectral layers stop at
degree 60). In the first and second December training runs the model had 0.88 and 0.87 of E3SM's power in degrees
10–39, 0.70 and 0.69 in degrees 40–59, and 0.49 and 0.48 in degrees 60–88. The loss starts near degree 20, so the
cut-off at degree 60 is not the only cause. This is consistent with smoothing by the squared-error loss; a spectrum
shows where power is missing, not why.

A training run with a different loss is waiting to start ([CRPS plan](../2026-12-20_crps_ensemble_plan.md)). It
trains the December recipe as a 2-member ensemble with a loss that rewards the right spread (CRPS, the continuous
ranked probability score). Job 8081428 was still queued on the `capacity` queue when last checked (2026-12-27 06:02
UTC). It addresses extremes and small scales, not the response to forcing.

### Where the Work Stands Against the Project Goal (added 2026-12-27)

The project's goal is an emulator for solar radiation modification (SRM): a model trained on E3SM output under
different idealized SRM perturbations, and tested on how well it interpolates between SRM scenarios and represents
changes in regional weather extremes. What we have is the base of such an emulator: a model that reproduces E3SM's
climate under the one forcing it was trained on and holds it for 100 years. Four things the goal needs are still
missing. First, there are no E3SM runs under SRM perturbations; all training data come from one control run whose
ocean and sunlight repeat every year. Second, the model has no input that carries the intervention, and it has
never seen a forcing change: its 7 prescribed inputs are identical in the years that were compared (2015, 2048 and
2049 in `runs/makani_eval/longroll_2026-11-11/forcing_check.json`; 2045–2049 in the overfitting analysis log of
Study 11). Third, the
model does not yet respond physically to a change in forcing, as the ocean test above shows. Fourth, the
interpolation test is written down
([`2026-12-22_srm_interpolation_test_prereg.md`](../2026-12-22_srm_interpolation_test_prereg.md)) but cannot run
until scenario data exist. On the second half of the goal, the extremes scorecard exists and no model passes it;
the CRPS run addresses that half only. Therefore the CRPS run, whatever its outcome, can advance only the extremes
half of the goal; the interpolation half waits on SRM scenario data and an input that carries the intervention.

### Experiments Demoted

| experiment | study | why it was demoted |
|---|---|---|
| No height fix (the network predicts all 18 heights) | [1](studies/01_first_models.md), [2](studies/02_height_fix.md) | Surface-pressure error of 12–16 hPa; replaced by the height fix |
| More detailed height-fix formulas (with surface pressure and moisture, or on five levels) | [3](studies/03_height_fix_formula.md) | No clear gain over the temperature-only formula |
| Other checkpoints of the November model (epochs 15–37 and 56) | [4](studies/04_which_epoch.md) | Worse than epoch 40 on 12–73 fields |
| Constant high or low learning rate after epoch 36 | [5](studies/05_learning_rate.md) | No model better than epoch 40 |
| Dry-air constraint in training | [7](studies/07_dry_air.md) | A trade rather than a loss: better 2-m temperature, but much worse stratospheric winds. The December model uses the simulation-only correction instead |
| All five loss-weighting schemes | [8](studies/08_loss_weighting.md) | Unstable training from scratch, or a gain in one field paid for in another. The one scheme that beat equal weights by more than run-to-run noise (slow-field weights with the height fix: 49 fields better, 3 worse) made the net solar flux 56% worse |
| Two solar-flux variables hidden | [10](studies/10_hidden_inputs.md) | 36 fields worse at epoch 40, nothing gained |

**Table 6.** The experiments we demoted, and why.

### Open Questions

1. **Is hiding the four surface variables a real improvement?** ([study 10](studies/10_hidden_inputs.md)) Partly
   answered on 2026-12-27. In the first training run it had the widest margin over the previous best, with 42 fields
   better and 1 worse, and its recorded verdict is `WORSE`, because its 6-hour weather error for the mass fields was
   3.09% above the December model's, against a 3% limit. Second training runs of both recipes with a new seed (jobs
   8059774 and 8059773, 60 epochs) have finished and been tested. The gain in 2-m temperature and 2-m humidity
   repeated (10.8% and 12.6% better at epoch 40). The gain in the climate as a whole did not exceed a change of seed:
   −0.79% at the median between the two second runs (13 fields better, 2 worse), where a new seed alone moved the
   December recipe by +1.43%. So a general gain is not established, and not ruled out. Still open: the 6-hour and
   24-hour weather check has not been repeated for the second runs, and two runs of each recipe are too few to
   settle a difference of about 1%.
2. **Was the dry-air choice itself responsible for any of the December model's gain?** The December model changed two
   things at once: the dry-air correction moved to simulation only, and the height fix moved into training. We have
   never trained a December model with the dry-air constraint, so the dry-air effect has not been isolated.
3. **Can 10-m wind speed be dropped as an input?** It was the only clear candidate in the input tests (study 10), but
   we have not trained a model without it.
4. **Are the upper-level wind differences good or bad?** Our 30-year score cannot judge the stratospheric winds,
   because it penalises a realistic oscillation. We hypothesize that the differences reflect the oscillation rather
   than real errors. Checking them with the oscillation statistics would settle it.

These four questions date from 12-14 and concern the 30-year climate score. The questions that bear on the project
goal (SRM training data, an input for the intervention, the weak response to the ocean, and extremes) are set out
under "Where the Work Stands Against the Project Goal" above; they have not yet been ranked against these four.

The code names used in run directories and older notes are listed in [studies/code_names.md](studies/code_names.md).
The numbers of the 45 registered experiments come from `scripts/all_experiments.py`, a CPU-only debug job of about 6
minutes. Nothing was re-run, and every experiment reproduces its original result files: 42 of 45 exactly and the
other three to within 2e-7, against a tolerance of 1e-3 (`repro` in `tables/all_experiments.json`). The pages were
assembled by `scripts/build_docs.py` in the job directory `runs/makani_eval/experiments_overview_2026-12-14/`, where
the templates and tables sit beside the script, and copied here; as committed, with the templates in
`scripts/templates/`, the script does not find them. The pages and the templates have since been edited by hand,
together (the Study 11 row, and the 2026-12-27 revisions, whose numbers come from later tests and carry their own
sources), so a rebuild from the job directory's older templates would undo those edits.
