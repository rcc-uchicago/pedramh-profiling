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

### 1. The height fix

Z3 is the height of each model level above sea level. The three lowest levels (15, 16 and 17) follow the terrain:
level 17 sits almost on the ground, so its height is mostly the mountain underneath. Physics gives these heights
directly from the temperature of the air below them (warm air is thicker). We call computing them this way, instead
of letting the network predict them, **the height fix**.

| name used in this document | during training | during a 30-year simulation |
|---|---|---|
| **no height fix** | The network predicts all 18 heights. All of them count in the loss. | The network's predicted heights are used and fed back into the next step. |
| **height fix in simulation** | Same as above: the network still learns to predict the three lowest heights. | After every 6-hour step, the network's three lowest heights are thrown away and computed from that step's predicted temperatures. The computed values are fed into the next step. |
| **height fix built into training** | At every training step the network's three lowest heights are replaced by the computed values, and these three heights get zero weight in the loss. The network never has to learn them. | The same replacement after every step. |

*Height fix in simulation* can be added to any model that already exists. *Height fix built into training* needs a
new training run. All three use the same calculation, from that step's own predicted temperatures only.

### 2. The dry-air constraint

The total mass of dry air in the atmosphere should stay the same. After each 6-hour step, a correction shifts the
predicted surface pressure by the same small amount everywhere, so that the global dry-air mass equals the input's.
Dry-air mass here is surface pressure minus the weight of the water column. The water itself is left untouched.

| name used in this document | during training | during a 30-year simulation |
|---|---|---|
| **dry-air constraint in training** | The correction is on while the network trains, so it learns with it. | The correction is applied after every step. |
| **dry-air correction in simulation only** | No correction: the network trains without it. | The correction is applied after every step. |

Both versions correct dry air during simulations. The only difference is whether the network was trained with the
correction in place.

### Model names used throughout

- **Previous best model:** dry-air constraint in training, height fix in simulation, epoch 40 (a November training
  run, with the height fix added afterwards).
- **December model:** a new training run from scratch with the dry-air correction in simulation only and the height
  fix built into training, 40 epochs.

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

> **previous best model: dry-air constraint in training, height fix in simulation, epoch 40**

"Best checkpoint" is the one with the lowest median change. Ties go to the one with fewer fields worse.

Some caveats on reading the rows:
- Most rows use the standard start dates. The three December models use the alternative dates, and are compared
  with the previous best on those dates.
- Experiments that were only run at epoch 16 or 36 are handicapped against an epoch-40 reference (study 4).

![Best version of every experiment](figures/overview_median_change.png)

![Key fields, best version of every experiment](figures/key_fields_heatmap.png)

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
| December model, surface inputs hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -4.0% | 42 / 1 |
| December model, flux inputs hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -0.1% | 10 / 11 |

## The studies

| study | question | outcome |
|---|---|---|
| [1](studies/01_first_models.md) | How good were our first 30-year simulations, and which checkpoint was best? | They settle rather than drift, but with a large surface-pressure error (12–16 hPa) |
| [2](studies/02_height_fix.md) | Does the height fix help? | **Kept.** Surface-pressure error falls about 90%; 73–84 fields better |
| [3](studies/03_height_fix_formula.md) | Does a more detailed formula for the height fix help more? | Stopped: no gain |
| [4](studies/04_which_epoch.md) | With the height fix on, which checkpoint gives the best climate? | **Kept epoch 40** |
| [5](studies/05_learning_rate.md) | Does a different learning-rate schedule after epoch 36 help? | Stopped: nothing beats epoch 40 |
| [6](studies/06_noise.md) | How much do results change if we simply train again? | Little once the height fix is on (23 of 99 fields differ, against 82–90 without it) |
| [7](studies/07_dry_air.md) | Should the dry-air constraint be used during training, or only during simulation? | A trade: better stratospheric wind, worse 2-m temperature. Led to study 9 |
| [8](studies/08_loss_weighting.md) | Should some fields count more in the training loss? | Stopped: unstable training, or trades between fields, never a clean gain |
| [9](studies/09_height_fix_in_training.md) | Does building the height fix into training, in a new model trained from scratch, beat adding it afterwards? | **Kept** (the December model). First model to beat the previous best with no field worse |
| [10](studies/10_hidden_inputs.md) | Can the model do without some surface or radiation inputs? | Hiding four surface inputs gives the best model so far; formally "not better" by a 0.09-point weather margin. Second runs queued |

## Where this leaves us

**Kept:**
- the height fix (study 2);
- epoch 40 (study 4);
- the December model (study 9).

**Stopped:** other height-fix formulas, learning-rate schedules and every loss-weighting scheme. None gave a gain beyond
run-to-run noise without a trade somewhere else.

**Open:** hiding the four surface inputs (study 10). Second, 60-epoch training runs of the December model and of the
surface-hidden model are queued to tell whether the difference is real.

Code names used in run directories and older notes are listed in [studies/code_names.md](studies/code_names.md).
Numbers come from `scripts/all_experiments.py` (pages assembled by `scripts/build_docs.py` from `scripts/templates/`), a CPU-only debug job of about 6 minutes. Nothing was re-run, and
every experiment reproduces its original result files exactly.
