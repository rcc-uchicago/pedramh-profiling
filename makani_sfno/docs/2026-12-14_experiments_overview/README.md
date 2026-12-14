# Every 30-year makani experiment (2026-12-14)

Since November we have been trying to make our makani model produce stable, accurate 30-year climate simulations.
This page explains what we varied, shows the best version of every experiment side by side, and links to one page
per study. Each study page covers:
- what we compared;
- the numbers and figures;
- why we tried it;
- why we kept it or stopped.

## The model

makani is a neural network that emulates the E3SM climate model on a 1° grid, one step every 6 hours. It is trained
on the years **2015–2044**; 2045–2047 are used for validation and 2048–2049 are held out.

Every experiment uses the same fields:
- **Inputs (105):** the 98 fields that describe the atmosphere, plus 7 prescribed fields: land–sea mask, topography,
  glacier cover, natural vegetation, sea-surface temperature, sea ice and incoming sunlight.
- **Outputs (99):** the same 98 atmospheric fields, plus precipitation.

The 98 atmospheric fields are eight surface fields plus five variables on 18 levels:
- **Surface:** surface pressure, sea-level pressure, 2-m temperature, 2-m humidity, 10-m wind speed, column water
  vapour, and two net solar fluxes.
- **On 18 levels:** temperature, two wind components, humidity, and geopotential height (Z3). Level 0 is the model
  top and level 17 is next to the ground.

## What we changed, explained

### 1. How the lowest three Z3 levels are produced

Z3 is the height of each model level. The lowest levels follow the terrain: level 17 sits almost on the ground, so
its height is mostly the mountains underneath. Physics gives these heights directly from the temperature of the air
column below them (the hydrostatic relation). We tried three ways of producing levels 15, 16 and 17:

| name used in this document | in training | in a 30-year simulation |
|---|---|---|
| **all Z3 levels learned** | The network predicts all 18 levels. Every level counts in the loss. | The network's predicted levels are used and fed back into the next step. |
| **recomputed in rollouts** | Exactly as above: the network still learns to predict levels 15–17. | After every step, the network's levels 15–17 are thrown away and recomputed from that step's predicted temperatures. The recomputed values are fed into the next step. |
| **recomputed in training and rollouts** | The network's levels 15–17 are replaced by the recomputed values at every training step, and these three levels get zero weight in the loss. The network never has to learn them. | The same replacement after every step. |

"Recomputed in rollouts" can be applied to any existing model without retraining it. "Recomputed in training and
rollouts" needs a new training run. All three ways use the same formula: the height difference between levels is
set by the average temperature between them, and the long-term average from the training years anchors it. It uses
only the step's own predicted temperatures.

### 2. How dry-air mass is held constant

The total mass of dry air in the atmosphere should not change. After each step, a correction shifts the predicted
surface pressure by the same amount everywhere, so that the global dry-air mass equals the input's. Dry-air mass here
is surface pressure minus the weight of the water column. Water vapour itself is left untouched.

| name used in this document | in training | in a 30-year simulation |
|---|---|---|
| **dry air fixed in training** | The correction is part of the model during training: the network learns with it on. | The correction is applied after every step. |
| **dry air corrected in rollouts** | No correction: the network trains without it. | The correction is applied after every step. |

So both versions are corrected in simulation. The difference is whether the network was trained with the correction
in place.

### 3. Other things we varied

- **Loss weights:** how much each of the 99 outputs counts in training. Normally all are equal (see study 8).
- **Hidden inputs:** in study 10, a few inputs are replaced by their long-term average, so the network cannot read
  them. It still predicts those fields.
- **Checkpoint and schedule:** which epoch is simulated, and the learning-rate schedule. Training normally uses a
  cosine learning-rate cycle that restarts every 20 epochs, at epochs 24 and 44.

## How every model was tested

**The test.**
- Each model was run **8 times for 30 years** (2045–2074), starting from 8 different dates. From 2050 on, the 2049
  forcing repeats.
- For each year we average the maps and measure how far that yearly map is from the 2015–2044 climate. That gives
  one error per field per year. **Lower is better.**

**Comparing two models.**
- Two models are compared start date by start date over the final decade (2065–74).
- A field counts as *better* or *worse* only if the 95% confidence interval of the change excludes zero.
- The single summary number is the **median change across all 99 fields**.
- A simulation is *unstable* if any field drifts more than three standard deviations from the climate.

**One caution:** this score is not fair to the stratospheric east-west wind (levels 0–4). The real atmosphere has a
regular two-year oscillation there (the quasi-biennial oscillation). A distance-from-average score penalises a model
that reproduces it and rewards one whose winds stay still. We report those numbers but do not decide on them.

## The best version of every experiment

One row per experiment, at its best checkpoint, compared with the previous best model:

> **dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40**

"Best checkpoint" is the one with the lowest median change. Ties go to the one with fewer fields worse.

Some caveats on reading the rows:
- Most rows use the standard start dates. The three December retrains use the alternative dates, and are compared
  with the previous best on those dates.
- Experiments that were only run at epoch 16 or 36 are handicapped against an epoch-40 reference (study 4).

![Best version of every experiment](figures/overview_median_change.png)

![Key fields, best version of every experiment](figures/key_fields_heatmap.png)

| experiment | best checkpoint | checkpoints considered | median change vs previous best | better / worse |
|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned | epoch 36 | epoch 16, epoch 36, epoch 40, epoch 43 | +8.8% | 0 / 63 |
| Dry air corrected in rollouts, all Z3 levels learned | epoch 15 | epoch 15 | +12.5% | 4 / 75 |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts (PREVIOUS BEST) | epoch 40 | epoch 40 | reference |  |
| The same, second training run | epoch 36 | epoch 36 | +3.4% | 6 / 47 |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts | epoch 23 | epoch 15, epoch 23, epoch 15 alt. | +2.5% | 7 / 32 |
| Slow-field loss weights from scratch, Z3 recomputed in rollouts | epoch 16 | epoch 16 | +1.1% | 15 / 18 |
| Constant high learning rate after epoch 36 | epoch 43 | epoch 43, epoch 56 | +1.4% | 2 / 16 |
| Constant low learning rate after epoch 36 | epoch 43 | epoch 43, epoch 56 | +1.0% | 0 / 2 |
| Lowest five Z3 levels recomputed from temperature, pressure and moisture | epoch 36 | epoch 36 | +1.2% | 2 / 29 |
| Lowest three Z3 levels recomputed from temperature, pressure and moisture | epoch 36 | epoch 36 | +3.0% | 1 / 41 |
| Z3 levels 13-14 from temperature, pressure and moisture; 15-17 from temperature | epoch 36 | epoch 36 | +2.5% | 1 / 37 |
| Fine-tune, equal loss weights | epoch 40 + 2 | epoch 40 + 2 | +1.4% | 0 / 3 |
| Fine-tune, half equal / half slow-field loss weights | epoch 40 + 2 | epoch 40 + 2 | +2.3% | 0 / 17 |
| Fine-tune, slow-field loss weights | epoch 40 + 2 | epoch 40 + 2 | +1.2% | 8 / 5 |
| Fine-tune, the ACE2 emulator's loss weights as published | epoch 40 + 2 | epoch 40 + 2 | +2.3% | 1 / 35 |
| Fine-tune, the ACE2 emulator's weights on core fields only | epoch 40 + 2 | epoch 40 + 2 | +2.0% | 3 / 16 |
| December retrain: dry air corrected in rollouts, Z3 recomputed in training | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -2.0% | 16 / 0 |
| December retrain, surface inputs hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -4.0% | 42 / 1 |
| December retrain, flux inputs hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -0.1% | 10 / 11 |

## The studies

| study | question | outcome |
|---|---|---|
| [1](studies/01_first_models.md) | The first 30-year models: does the error keep growing, and which epoch is best? | They settle rather than drift, but with a large surface-pressure error (12–16 hPa) |
| [2](studies/02_z3_recomputed.md) | Recompute the lowest three Z3 levels from temperature? | **Kept.** Surface-pressure error falls about 90%; 73–84 fields better |
| [3](studies/03_z3_formula.md) | Recompute Z3 with pressure and moisture as well? | Stopped: no gain |
| [4](studies/04_which_epoch.md) | Which epoch, once Z3 is recomputed? | **Kept epoch 40** |
| [5](studies/05_learning_rate.md) | Change the learning-rate schedule after epoch 36? | Stopped: nothing beats epoch 40 |
| [6](studies/06_noise.md) | How big is run-to-run noise? | Small once Z3 is recomputed (23 of 99 fields differ, against 82–90 without it) |
| [7](studies/07_dry_air.md) | Dry air fixed in training, or corrected only in rollouts? | A trade: better stratospheric wind, worse 2-m temperature. Led to study 9 |
| [8](studies/08_loss_weighting.md) | Give some fields more weight in the loss? | Stopped: unstable training, or trades between fields, never a clean gain |
| [9](studies/09_retrain_z3_in_training.md) | Retrain from scratch with Z3 recomputed in training and dry air corrected in rollouts? | **Kept.** First model to beat the previous best with no field worse |
| [10](studies/10_hidden_inputs.md) | Hide some surface or flux fields from the inputs? | Surface fields hidden is the best model so far; formally "not better" by a 0.0009 weather margin. Second runs queued |

## Where this leaves us

**Kept:**
- recomputing the lowest three Z3 levels (study 2);
- epoch 40 (study 4);
- the December retrain (study 9).

**Stopped:** other Z3 formulas, learning-rate schedules and every loss-weighting scheme. None gave a gain beyond
run-to-run noise without a trade somewhere else.

**Open:** hiding the four surface inputs (study 10). Second, 60-epoch training runs of the retrain and of the
surface-hidden model are queued to tell whether the difference is real.

Code names used in run directories and older notes are listed in [studies/code_names.md](studies/code_names.md).
Numbers come from `scripts/all_experiments.py` (pages assembled by `scripts/build_docs.py` from `scripts/templates/`), a CPU-only debug job of about 6 minutes. Nothing was re-run, and
every experiment reproduces its original result files exactly.
