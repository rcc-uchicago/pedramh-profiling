# Every 30-year makani experiment, study by study (2026-12-14)

## What this document is

Since November we have tried to make our makani weather model produce stable, accurate 30-year climate simulations.
This document gathers every experiment that was run on the same 30-year test and tells the story one study at a
time:
- what we compared, with every model named in full;
- the numbers and a figure;
- why we tried the idea;
- why we either kept it or stopped.

Nothing here was re-run. All numbers are recomputed from the saved yearly maps of each simulation, and every
experiment reproduces its original result files exactly.

### The model and what never changed

The model is an emulator of the climate model we are learning from (E3SM, 1° grid, one step every 6 hours).

**Channels.** Every experiment uses the same channels:
- **105 inputs:** the 98 fields that describe the state of the atmosphere, plus 7 prescribed fields (land–sea mask,
  topography, glacier cover, natural vegetation, sea-surface temperature, sea ice, incoming solar radiation).
- **99 outputs:** the same 98 state fields plus precipitation.

**The 98 state fields** are:
- surface pressure, sea-level pressure, 2-m temperature, 2-m relative humidity, 10-m wind speed, column water
  vapour, and the net solar flux at the model top and at the top of the atmosphere;
- temperature, the two horizontal wind components, relative humidity and geopotential height (Z3) on 18 levels,
  from level 0 at the top of the model to level 17 next to the ground.

Two experiments in the last study hide a few inputs from the network; that is said where it happens.

### The five things that changed between experiments

| what changed | the options we tried |
|---|---|
| **How dry-air mass is held constant** | **fixed in training**: the training enforces it. **Corrected in rollouts**: training does not; during a simulation a correction keeps the global dry-air mass fixed. |
| **How the lowest Z3 levels are produced** | **All levels learned**: the network predicts all 18. **Recomputed in rollouts**: during a simulation the lowest three levels (15–17) are replaced at every step by a hydrostatic calculation from temperature. **Recomputed in training and rollouts**: the same replacement happens during training too, and those levels carry no weight in the loss. Two variants also use surface pressure and moisture, or recompute five levels. |
| **Loss weights** | **Equal** (each of the 99 outputs counts the same), or schemes that give more weight to **slowly changing fields** such as surface pressure, including the scheme used by the ACE2 climate emulator from the Allen Institute. |
| **Which inputs the network can read** | All of them, or with four surface fields or two radiation fluxes hidden (the last study). |
| **Training length and schedule** | The checkpoint (epoch) that is simulated, a second independent training run, and different learning-rate schedules after epoch 36. Training normally uses a cosine learning-rate cycle that restarts every 20 epochs, at epochs 24 and 44. |

### How every experiment was tested

- Each model was run **8 times for 30 years** (2045–2074) from 8 different start dates, with the forcing held at
  the year 2049. Most experiments use one set of start dates (*standard*); a few use a second set (*alternative*).
- For every year we average the simulation's maps and measure how far that yearly map is from the 2015–2044
  climate of the original model: an area-weighted error, one number per field per year. **Lower is better.**
- Two models are compared **start date by start date** over the final decade, 2065–74, which gives 8 pairs per
  field. A field counts as *better* or *worse* only if the 95% confidence interval of the change excludes zero;
  otherwise it is *no clear change*.
- The bar charts show the **median change across all 99 fields**, a single summary number. The tables also give
  five fields that matter on their own.
- A simulation is called **unstable** if any field drifts more than three standard deviations away from the
  climate.

**One caution applies throughout.** For the east-west wind in the stratosphere (levels 0–4), this error is not a
fair score. The original model has a regular 2-year oscillation of those winds (the quasi-biennial oscillation).
A distance-from-average score *penalises* a model that reproduces it and *rewards* one whose winds stay still. We
report those numbers but do not judge models on them.

## Overview: every experiment against the previous best model

The reference is the best model we had before the December retraining:

> **Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40**

Every other experiment is compared with it on the same start dates. Blue bars are better, red worse; bars past
±25% are cut off and labelled with their value. The column on the right counts how many of the 99 fields changed
clearly.

![Overview](figures/overview_median_change.png)

The key-field view of the same comparison:

![Key fields](figures/key_fields_heatmap.png)

Three experiments beat the reference. All three are December retrains, rolled on the alternative start dates:
- **surface inputs hidden:** median −4.0%, 42 fields better and 1 worse;
- **the plain retrain:** median −2.0%, 16 better and 0 worse;
- **flux inputs hidden:** no clear overall change.

---

In every study table:
- *median change* is the median over all 99 fields;
- the next column counts the fields that are clearly better / clearly worse / show no clear change;
- *stable simulations* counts how many of the 8 stayed within bounds;
- the last five columns give the change for five individual fields, where `~` means no clear change.

Negative is better throughout.

## Study 1 — The first 30-year models: does the error keep growing, and which epoch is best?

**What we compared.** Our first model to be run for 30 years was **dry air fixed in training, all Z3 levels learned,
epoch 16**. We compared it with the same training run at three later checkpoints:
- **dry air fixed in training, all Z3 levels learned, epoch 36**;
- the same at **epoch 40**;
- the same at **epoch 43**.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, epoch 36 | Dry air fixed in training, all Z3 levels learned, epoch 16 | -6.8% | 67 / 5 / 27 | 8 of 8 | -21% | -7% | -5% | -22% | +27% |
| Dry air fixed in training, all Z3 levels learned, epoch 40 | Dry air fixed in training, all Z3 levels learned, epoch 16 | +1.6% | 24 / 37 / 38 | 8 of 8 | -9% | +2% | +3% | -9% | +20% |
| Dry air fixed in training, all Z3 levels learned, epoch 43 | Dry air fixed in training, all Z3 levels learned, epoch 16 | +3.3% | 28 / 48 / 23 | 8 of 8 | -14% | -3% | +4% | -15% | -3% ~ |

![Study 1 time series](figures/s01_first_baseline_series.png)

![Study 1 comparison](figures/s01_first_baseline_comparison.png)

**Why we tried this.** In November we made long stable simulations the goal: the longer a model stays stable, the
better. We needed to know whether these models drift away over decades or settle.

**What we found.**
- **All 32 simulations stayed stable for 30 years.** The error grows over the first five years and then levels off;
  it does not keep drifting (the time series).
- **The level it settles at is high.** Surface pressure ends 12–16 hPa away from the climate, and the height of
  level 12 is 77–98 m away.
- **Epoch 36 was the best of the four**: 67 fields better than epoch 16 and 5 worse, with surface pressure 21%
  better.
- **Epochs 40 and 43 were mixed** against epoch 16, with more fields worse than better.

**Why we did not stop here.** An error review found that about 93% of what remained wrong in these models was a
single pattern: surface pressure and the lowest Z3 levels. Those levels follow the terrain (level 17 sits about at
the ground), so they are hard for the network but easy to compute from physics. That led to study 2.

## Study 2 — Recomputing the lowest three Z3 levels from temperature, versus letting the network predict them

**What we compared.** In each pair below the model is the same; the only difference is that, in the first, the
lowest three Z3 levels are recomputed at every step of the simulation by a hydrostatic calculation from temperature.
The pairs are:
- **dry air fixed in training, lowest three Z3 levels recomputed in rollouts** at epochs 36, 40 and 43, each
  against **dry air fixed in training, all Z3 levels learned** at the same epoch;
- the epoch-40 pair repeated on the alternative start dates;
- **dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15** against **dry air
  corrected in rollouts, all Z3 levels learned, epoch 15**.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | Dry air fixed in training, all Z3 levels learned, epoch 36 | -4.9% | 53 / 1 / 45 | 8 of 8 | -90% | -53% | -7% | -88% | -3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | Dry air fixed in training, all Z3 levels learned, epoch 40 | -14.8% | 84 / 0 / 15 | 8 of 8 | -92% | -58% | -17% | -91% | +8% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | Dry air fixed in training, all Z3 levels learned, epoch 43 | -16.5% | 73 / 2 / 24 | 8 of 8 | -91% | -57% | -18% | -90% | +30% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | Dry air fixed in training, all Z3 levels learned, epoch 40 | -14.1% | 79 / 0 / 20 | 8 of 8 | -92% | -59% | -17% | -90% | +4% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | Dry air corrected in rollouts, all Z3 levels learned, epoch 15 | -7.6% | 65 / 9 / 25 | 8 of 8 | -91% | -47% | -11% | -90% | -23% |

![Study 2 time series](figures/s02_z3_hook_series.png)

![Study 2 comparison](figures/s02_z3_hook_comparison.png)

**Why we tried this.** An earlier information study found that the network's lowest Z3 levels were nearly copies of
what temperature and the hydrostatic relation already imply. Recomputing them costs nothing to train, so it can be
tried on any existing checkpoint.

**What we found.** It is the largest single improvement in this document, and it holds in every pair:
- **surface pressure** error fell by about 90%, from about 14.4 to 1.2 hPa at epoch 40;
- the **height of level 12** fell by about 90%, and **2-m temperature** by 47–59%;
- **73–84 of the 99 fields** got clearly better, and at most 2 got worse;
- it does not hurt short-range weather: the 6-hour and 24-hour weather errors were unchanged (median ratio 1.000,
  checked separately).

The stratospheric wind numbers move in both directions; see the caution above.

**What we kept.** Every later model recomputes the lowest three Z3 levels. **Dry air fixed in training, lowest three
Z3 levels recomputed in rollouts, epoch 40** became the reference for the rest of this document.

## Study 3 — Recomputing Z3 from temperature, surface pressure and moisture, instead of temperature alone

**What we compared.** Three variants of the recomputation, all on the epoch-36 model, each against **dry air fixed
in training, lowest three Z3 levels recomputed in rollouts (from temperature), epoch 36**:
- **lowest five Z3 levels recomputed in rollouts from temperature, pressure and moisture**;
- **lowest three Z3 levels recomputed from temperature, pressure and moisture**;
- **Z3 levels 13–14 from temperature, pressure and moisture, levels 15–17 from temperature**.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest five Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | -0.5% | 6 / 3 / 90 | 8 of 8 | -5% | -1% ~ | -2% ~ | +1% ~ | +3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | +0.7% | 0 / 6 / 93 | 8 of 8 | -1% ~ | -0% ~ | -1% ~ | +1% ~ | +2% ~ |
| Dry air fixed in training, Z3 levels 13-14 from temperature, pressure and moisture, levels 15-17 from temperature, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | +0.2% | 4 / 0 / 95 | 8 of 8 | -2% ~ | +0% ~ | -2% ~ | +1% ~ | -3% ~ |

![Study 3 time series](figures/s03_z3_formula_series.png)

![Study 3 comparison](figures/s03_z3_formula_comparison.png)

**Why we tried this.** A fuller formula that also uses surface pressure and moisture was more accurate than the
network one step at a time, including at levels 13 and 14. We hoped it would extend the gain of study 2 upward.

**What we found.** Almost nothing changed:
- recomputing five levels lowered surface pressure error by 5.1%, the only clear gain;
- the fuller formula made level 16 itself 8–9% worse than the temperature-only formula;
- the mixed version changed nothing clearly, with 4 fields better and none worse.

**Why we stopped.** None of the three cleared the pre-set bar for an improvement, so the simpler temperature-only
recomputation of three levels stayed.

## Study 4 — Which training epoch to keep once the lowest three Z3 levels are recomputed

**What we compared.** The same training run with the lowest three Z3 levels recomputed in rollouts, at epochs 15,
23, 32, 35, 36, 37, 43 and 56. Each is compared with **epoch 40** (the reference). Epoch 36 is also compared on the
alternative start dates.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +5.7% | 3 / 73 / 23 | 8 of 8 | +16% | +7% | +8% | +7% | -10% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 23 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.2% | 0 / 12 / 87 | 6 of 8 | +4% ~ | +4% | +3% | +2% ~ | +4% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 32 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +5.2% | 2 / 61 / 36 | 8 of 8 | +23% | +10% | +4% | +17% | -10% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 35 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.8% | 2 / 37 / 60 | 8 of 8 | +10% | +5% | +3% | +7% | +5% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.3% | 0 / 36 / 63 | 8 of 8 | +6% | +4% | +3% | +5% | -1% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 37 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.2% | 0 / 18 / 81 | 8 of 8 | +4% ~ | +1% ~ | +2% ~ | +3% ~ | +5% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +0.3% | 0 / 0 / 99 | 8 of 8 | -1% ~ | -0% ~ | +0% ~ | -1% ~ | +1% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +3.1% | 0 / 39 / 60 | 8 of 8 | +7% | +4% | +2% ~ | +8% | -6% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.1% | 0 / 27 / 72 | 8 of 8 | +8% | +4% | +2% ~ | +6% | -4% ~ |

![Study 4 comparison](figures/s04_epoch_scan_comparison.png)

**Why we tried this.** Once the near-surface error was gone, the remaining differences between checkpoints became
visible. Our earlier choice of checkpoint had been made on 5-year simulations without the recomputation.

**What we found.**
- **Epoch 40 was the best checkpoint.** Every other epoch was worse on 12–73 fields, except epoch 43.
- **Epoch 43 was indistinguishable from epoch 40**: no field better or worse.
- The quality follows the learning-rate cycle. Checkpoints just after a restart (epoch 32) are worse; those near
  the end of a cycle (40, 43) are best.
- **Epoch 23 left the bounds in 2 of its 8 simulations.**
- On the alternative start dates, epoch 36 was again worse than epoch 40 on 27 fields, which confirmed the choice
  on new dates.

**What we kept.** Epoch 40.

## Study 5 — Changing the learning-rate schedule after epoch 36

**What we compared.** Starting from the epoch-36 checkpoint of the run with dry air fixed in training, we trained on
under three schedules. All of them were then simulated with the lowest three Z3 levels recomputed in rollouts.
The schedules were:
- **the same cosine schedule again** (a repeat, to epoch 43);
- **a constant high learning rate** (5.5 × 10⁻⁴), to epochs 43 and 56;
- **a constant low learning rate** (10⁻⁴), to epochs 43 and 56.

Each is compared with the original run at the same epoch.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, epochs 36-43 retrained (repeat) | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +0.8% | 1 / 0 / 98 | 8 of 8 | +3% ~ | +0% ~ | +1% ~ | +2% ~ | +2% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant high learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +1.0% | 1 / 5 / 93 | 8 of 8 | +3% ~ | +1% ~ | +2% ~ | +2% ~ | -7% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant low learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +1.3% | 0 / 0 / 99 | 8 of 8 | +2% ~ | +1% ~ | -1% ~ | +3% ~ | +4% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant high learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | -0.9% | 17 / 2 / 80 | 8 of 8 | -2% ~ | -3% | +1% ~ | -5% | +3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant low learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | -1.2% | 38 / 3 / 58 | 8 of 8 | -5% | -4% | -0% ~ | -7% | +7% ~ |

![Study 5 comparison](figures/s05_lr_schedule_comparison.png)

**Why we tried this.** Study 4 showed that quality follows the learning-rate cycle. A constant learning rate might
avoid the bad stretches after each restart.

**What we found.**
- At epoch 43, neither constant schedule differed clearly from the original.
- At epoch 56 both constant schedules beat the original epoch 56 (17 and 38 fields better). But the original epoch
  56 is itself worse than epoch 40, and the overview shows that none of these models beats epoch 40.

**Why we stopped.** No schedule produced a model better than the one we already had.

## Study 6 — How large is run-to-run noise? Second training runs and repeated training

**What we compared.**
- **Second training runs:** an independent second run of the same recipe, against the original, at epochs 16 and 36
  simulated without the Z3 recomputation, and at epoch 36 simulated with it.
- **Repeated training:** the epoch 36–43 stretch trained again from the same epoch-36 checkpoint, then simulated
  with and without the Z3 recomputation.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, epoch 16, second training run | Dry air fixed in training, all Z3 levels learned, epoch 16 | +5.2% | 20 / 62 / 17 | 8 of 8 | -16% | -7% | +14% | -19% | -3% ~ |
| Dry air fixed in training, all Z3 levels learned, epoch 36, second training run | Dry air fixed in training, all Z3 levels learned, epoch 36 | +12.0% | 16 / 74 / 9 | 8 of 8 | -1% | +2% ~ | +22% | -6% | -39% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36, second training run | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | +0.6% | 8 / 15 / 76 | 8 of 8 | +7% | +3% ~ | -0% ~ | -1% ~ | -29% |
| Dry air fixed in training, all Z3 levels learned, epoch 43, epochs 36-43 retrained (repeat) | Dry air fixed in training, all Z3 levels learned, epoch 43 | +4.5% | 0 / 53 / 46 | 8 of 8 | +4% | +5% | +3% | +4% | +9% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, epochs 36-43 retrained (repeat) | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +0.8% | 1 / 0 / 98 | 8 of 8 | +3% ~ | +0% ~ | +1% ~ | +2% ~ | +2% ~ |

![Study 6 comparison](figures/s06_noise_comparison.png)

**Why we tried this.** To tell a real improvement from luck, we needed to know how much two runs of the same recipe
differ.

**What we found.**
- **Without the Z3 recomputation the noise is large.** A second training run differs on 82–90 of the 99 fields
  (median +5% and +12%), and even repeating seven epochs of training makes 53 fields worse.
- **With the recomputation the models become far more reproducible.** The second run at epoch 36 differs on only
  23 fields (median +0.6%), and the repeated training changes just 1 field.
- **The exception is the stratospheric wind**, which still differs by about 29% between runs.

**What we kept.** This set the noise margin used by every later decision. It is also a second argument for the Z3
recomputation: it makes results repeatable.

## Study 7 — Keeping dry-air mass fixed during training, versus correcting it only during rollouts

**What we compared.**
- **Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts** at epochs 15 and 23, each against
  **dry air fixed in training, lowest three Z3 levels recomputed in rollouts** at the same epoch;
- the epoch-15 rollout-corrected model against the reference on the alternative start dates.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | +1.1% | 6 / 20 / 73 | 8 of 8 | -4% | +11% | +1% ~ | +2% ~ | -10% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 23 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 23 | +0.4% | 12 / 15 / 72 | 8 of 8 | -1% ~ | +5% | +0% ~ | +1% ~ | -26% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +6.9% | 4 / 60 / 35 | 8 of 8 | +11% | +19% | +8% | +8% | -22% |

![Study 7 time series](figures/s07_dry_air_series.png)

![Study 7 comparison](figures/s07_dry_air_comparison.png)

**Why we tried this.** Holding dry-air mass fixed during training was found to make the stratospheric winds two to
three times worse. The model trained without that constraint was the only one whose stratospheric winds oscillated
roughly like the original model's.

**What we found.**
- **At matched epochs the two approaches are close overall** (median +1.1% and +0.4%).
- **The trade is clear.** The rollout-corrected models have stratospheric winds a third closer to the climate
  (level 2: −33% to −37%), but 2-m temperature 5–11% worse.
- On the alternative start dates, the epoch-15 rollout-corrected model was worse than the reference on 60 fields.
  That is mostly the earlier epoch (study 4).

**What we did next.** We first tried to combine the two models directly: the stratosphere of one with the rest of
the other. That broke the oscillation, and those simulations are not part of this 30-year set. We then decided to
retrain from scratch (study 10). The rollout correction of dry air was kept because it costs nothing elsewhere and
helps the stratosphere. On 1 December we also decided that the accuracy of the stratospheric oscillation should not
drive training decisions.

## Study 8 — Loss weights that favour slowly changing fields, trained from scratch

**What we compared.**
- **Dry air fixed in training, all Z3 levels learned, slow-field loss weights, epoch 16** against the equal-weight
  **dry air fixed in training, all Z3 levels learned, epoch 16**;
- the same slow-field model with the lowest three Z3 levels recomputed in rollouts, against **dry air fixed in
  training, lowest three Z3 levels recomputed in rollouts, epoch 15**.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, slow-field loss weights, epoch 16 | Dry air fixed in training, all Z3 levels learned, epoch 16 | +1228.3% | 0 / 99 / 0 | 0 of 8 | +1670% | +1673% | +848% | +1671% | +451% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, slow-field loss weights, epoch 16 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | -4.5% | 49 / 3 / 47 | 8 of 8 | -25% | -8% | -2% ~ | -8% | -32% |

![Study 8 time series](figures/s08_slow_weights_series.png)

![Study 8 comparison](figures/s08_slow_weights_comparison.png)

**Why we tried this.** With equal weights, surface pressure makes up only about 0.01% of the training loss, because
it changes very little in 6 hours. A scheme that gives more weight to slowly changing fields (capped, so no field
dominates) was meant to make the network care about surface pressure.

**What we found.**
- **Training was unstable.** The run blew up at the first learning-rate restart (epoch 24), three times out of three
  attempts.
- **Without the Z3 recomputation, its epoch-16 model ran away in all 8 simulations**, 10–15 years in.
  2-m temperature ended almost 18 K from the climate, and every field ended clearly worse.
- **With the recomputation it was stable, and better on 49 fields** (surface pressure −25%). But the net solar flux
  at the model top got 56% worse, because the scheme starves the radiation and moisture fields of weight.

**Why we stopped.**
- The training itself fails at epoch 24.
- Its stable version trades radiation for pressure, and our goal is better statistics for every field with no
  trades.
- Its overall gain did not clear the pre-set noise margin.

## Study 9 — Fine-tuning the epoch-40 model with five different loss-weighting schemes

**What we compared.** Five short fine-tunes of the epoch-40 model: 2 more epochs at a constant low learning rate,
with the lowest three Z3 levels recomputed during training.
- **Fine-tuned with equal loss weights** is the control. It is compared with the reference to show what the
  fine-tune itself does.
- Four weighting schemes are compared with that control:
  - **half equal and half slow-field weights**;
  - **slow-field weights** (with a 1% floor so no field is starved completely);
  - **the ACE2 emulator's weights as published**;
  - **the ACE2 emulator's weights applied to the core state fields only**, with every other field kept at its
    equal weight.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +1.4% | 0 / 3 / 96 | 8 of 8 | +1% ~ | -0% ~ | +1% ~ | +1% ~ | +10% ~ |
| Epoch-40 model fine-tuned 2 more epochs, loss weights half equal and half slow-field | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +1.1% | 0 / 0 / 99 | 8 of 8 | -2% ~ | +0% ~ | -0% ~ | +2% ~ | -1% ~ |
| Epoch-40 model fine-tuned 2 more epochs, slow-field loss weights | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +0.1% | 11 / 1 / 87 | 7 of 8 | -6% | -2% ~ | -0% ~ | -1% ~ | -6% ~ |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's loss weights as published | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +0.8% | 3 / 21 / 75 | 8 of 8 | -6% | +6% | +3% | +4% ~ | -8% |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's weights on core state fields only | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +0.6% | 4 / 9 / 86 | 8 of 8 | -6% | -0% ~ | +0% ~ | +1% ~ | -1% ~ |

![Study 9 comparison](figures/s09_weight_finetunes_comparison.png)

**Why we tried this.** After study 8, the question was whether a gentler weighting would help once the troublesome
Z3 levels were out of the loss. ACE2 is a successful climate emulator that weights its loss this way. Fine-tunes
answer the question for a fraction of the cost of retraining.

**What we found.**
- **The fine-tune itself changes almost nothing**: 3 fields worse than the reference.
- **Half-and-half weighting** produced no clear change at all.
- **Full slow-field weighting** improved surface pressure 5.7% but left the bounds in 1 of its 8 simulations.
- **ACE2's published weights** made 21 fields worse (2-m temperature +6%), because they starve every field outside
  the core state.
- **ACE2's weights on the core fields only** were milder, but still 9 fields worse and only 4 better.

**Why we stopped.** No weighting beat equal weights by more than the noise without some field getting worse. This
closed the weighting question.

## Study 10 — Retraining from scratch with the lowest three Z3 levels recomputed during training

**What we compared.** A new 40-epoch training run, **dry air corrected in rollouts, lowest three Z3 levels
recomputed in training and rollouts, new training run**. It was compared three ways:
- at **epoch 40**, against the reference on the alternative start dates;
- at **epoch 15**, against the reference;
- at **epoch 15**, against the older **dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts,
  epoch 15**. That model differs only in recomputing Z3 at rollout time instead of during training.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | -2.0% | 16 / 0 / 83 | 8 of 8 | -4% ~ | -0% ~ | -2% ~ | -2% ~ | -19% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +6.3% | 5 / 67 / 27 | 8 of 8 | +13% | +7% | +8% | +7% | -52% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | -0.7% | 21 / 8 / 70 | 8 of 8 | +2% ~ | -9% | -1% ~ | -3% ~ | -39% |

![Study 10 time series](figures/s10_retrain_z3_in_training_series.png)

![Study 10 comparison](figures/s10_retrain_z3_in_training_comparison.png)

**Why we tried this.** By late November we were patching a model at simulation time that had been trained to predict
levels we then threw away. A retrain from scratch costs about the same as another round of probes. It brings the
recomputation into training, so the network spends nothing on those levels. It also uses the rollout correction of
dry air that helped the stratosphere in study 7.

**What we found.**
- **At epoch 40 the retrain is the first model to beat the reference with nothing clearly worse**: 16 fields better,
  0 worse, median −2.0%. It passed every gate set in advance, including stability and the stratospheric oscillation.
- **At epoch 15 it is worse than the reference** (+6.3%), as early epochs always are (study 4).
- **Against the older epoch-15 model with the same dry-air treatment**, recomputing Z3 in training rather than only
  in rollouts was better on 21 fields and worse on 8. 2-m temperature improved 8.9%.

**What we kept.** This model is the new base. Study 11 and the queued second training runs build on it.

## Study 11 — Hiding surface or flux fields from the network's inputs

### How we chose which inputs to hide

Before training anything, we ran two short tests on the epoch-40 model: dry air fixed in training, lowest three Z3
levels recomputed in rollouts. Both ran from 16 start dates in 2044 and followed the forecast for 5 days. Neither
retrained the model, so they show how much the *existing* model leans on each input, not what a model trained
without it could do.

The candidates were the two solar fluxes, which the original design listed as outputs only, plus five near-surface
fields that are partly derivable from the rest of the state. Each candidate input was tested in four ways:
- **How much the model reads it.** We swapped the input for its value 6 hours earlier and measured how far the rest
  of the forecast moved, relative to the same test on ten ordinary state fields. 1× means it matters about as much as
  a typical temperature or wind level.
- **The cost of taking it away.** At every step we gave the model that field from the same date and hour one year
  earlier (2043), so the field carries no information about the current weather. The number is the error of the
  core forecast (surface pressure, temperature, winds, humidity) at 24 hours, divided by the normal error. Below 1.02
  is cheap, 1.02–1.05 moderate, above 1.05 costly.
- **Its own error when taken away.** The same test, measuring that field's own forecast error.
- **Whether its errors leak into the rest.** At every step we fed the model the *true* value instead of its own
  prediction and measured the core error at 5 days. If that error falls by more than it does when the same is done
  for core fields (below 0.976 here), the field's own mistakes are feeding back into the rest of the atmosphere.

| field | how much the model reads it | cost of taking it away (core error at 24 h) | its own error when taken away (24 h) | core error at 5 days when given the true value | what the test said |
|---|---|---|---|---|---|
| net solar flux at model top | 11.7× | 1.12, costly | 1.17× | 1.026, no leak | keep as input |
| net solar flux at top of atmosphere | 11.8× | 1.12, costly | 1.15× | 1.021, no leak | keep as input |
| column water vapour | 1.4× | **1.42, costly** | 6.2× | **0.947, leaks** | unclear: costly, but an error path |
| sea-level pressure | 2.5× | **1.97, costly** | 11.0× | **0.945, leaks** | unclear: costly, but an error path |
| 2-m temperature | 1.2× | 1.03, moderate | 2.0× | 0.999, no leak | unclear |
| 2-m relative humidity | 1.6× | 1.05, moderate | 2.8× | 0.998, no leak | unclear |
| 10-m wind speed | 0.4× | 1.02, cheap | 1.8× | 1.005, no leak | candidate to drop |
| *all seven at once* | — | 2.20 | 5.7× | 0.902 | — |
| *for reference: surface pressure* | 0.3× | 1.05 | — | 0.998 | — |
| *for reference: temperature, level 10* | 1.1× | 1.32 | — | 0.965 | — |
| *for reference: east-west wind, level 10* | 1.3× | 1.46 | — | 0.928 | — |

A further check on the two fluxes swapped them for their value 24 hours earlier, when the sun is in the same place.
The forecast reacted just as strongly (1.18 times the 6-hour response). So the model reads genuine cloud information
from the fluxes, not just the time of day.

**What we took from this.**
- **The two fluxes are the model's only direct view of clouds,** and it uses them heavily. The test said keep them
  as inputs.
- **Column water vapour and sea-level pressure are expensive to remove, but they are error paths.** Feeding the model
  their true values cut the 5-day error by about 5%, as much as for a core field. Hiding them might therefore help
  long simulations even though it hurts the first day. An untrained test cannot settle that.
- **2-m temperature and 2-m humidity are moderate and do not leak.**
- **10-m wind speed was the only clear candidate to drop.** It is in neither training run below; it remains untested.

Because no test on an existing model could answer the question, we decided on full training runs from scratch: one
with the two fluxes hidden and one with the four surface fields hidden. Keeping the two groups apart means a bad
result can be traced to one of them.

The setup and results of both tests are in `probes/`:
- `flux_input_probe_2026-12-02/`: how much the model reads each input;
- `flux_diag_probe_2026-12-02/`: cost, own error and leaks.

Each folder has the test plan written before the run (`PREREG.md`), the script, the job file and `results.json`.
The per-group loss shares that motivated the weighting studies are in
[`../2026-12-01_channel_weighting/SYNTHESIS.md`](../2026-12-01_channel_weighting/SYNTHESIS.md).

### The comparison

**What we compared.** Two more training runs, identical to the study-10 retrain except that the network cannot read
some inputs:
- **surface inputs hidden:** 2-m temperature, 2-m relative humidity, sea-level pressure and column water vapour;
- **flux inputs hidden:** the net solar flux at the model top and at the top of the atmosphere.

Hidden inputs are replaced by their long-term average at each grid point, but the network still predicts and is
trained on those fields. Each is compared with the retrain at the same epoch, on the same start dates.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 40 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | -1.8% | 22 / 6 / 71 | 8 of 8 | -1% ~ | -12% | -1% ~ | -5% | +32% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 40 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | +2.7% | 1 / 36 / 62 | 8 of 8 | +5% | -1% ~ | +1% | -1% ~ | -5% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 15 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | -3.2% | 46 / 7 / 46 | 8 of 8 | -5% | -15% | -5% | -4% | +102% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 15 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | -0.0% | 3 / 15 / 81 | 8 of 8 | +3% ~ | +2% ~ | -1% ~ | -0% ~ | +57% |

![Study 11 time series](figures/s11_hidden_inputs_series.png)

![Study 11 comparison](figures/s11_hidden_inputs_comparison.png)

**Why we tried this.** The original design wanted these six fields as outputs only, not fed back as inputs. A short
probe on an existing model suggested the two fluxes should stay as inputs. We asked for full training runs rather
than fine-tunes, so the answer would not depend on a model trained with the inputs present.

**What we found.**
- **Hiding the surface inputs gave a better 30-year climate at both epochs**: median −1.8% at epoch 40 and −3.2% at
  epoch 15. The largest gains were in the hidden fields themselves: 2-m temperature and 2-m humidity 12–16% better.
- **Against the old reference it is the best model in this document**: 42 fields better, 1 worse.
- **Its losses are in the upper-level winds and temperatures.** As the caution above explains, this score cannot
  tell whether that is worse.
- **Hiding the fluxes gained nothing.** The model predicts the fluxes just as well without reading them, but 36
  other fields got worse at epoch 40.

**Where it stands.** The rule written before the runs requires short-range weather to stay within 3% of the retrain
for every group of fields.
- **Flux inputs hidden** fails on several counts.
- **Surface inputs hidden** passes every condition but one: its 6-hour weather error for the mass fields is 1.0309×
  the retrain's, against a limit of 1.03.

The rule stands as written, so both are recorded as not better. A second, 60-epoch training run of the retrain and
of the surface-hidden model is queued to show whether the gain and the 6-hour gap are real. The fuller read-out of
this study is in [`../2026-12-14_ez_mask_readout/`](../2026-12-14_ez_mask_readout/2026-12-14_ez_mask_readout.md).


---

## Where this leaves us

**What we kept:**
- recomputing the lowest three Z3 levels from temperature (study 2), which removed about 90% of the surface
  pressure error;
- epoch 40 of that model (study 4);
- retraining from scratch with those levels recomputed during training and with dry-air mass corrected in rollouts
  (study 10). That retrain is the first model to beat the previous best without any field getting clearly worse.

**What we stopped:**
- other ways of recomputing Z3 (study 3);
- learning-rate schedule changes (study 5);
- every loss-weighting scheme (studies 8 and 9).
None gave a gain beyond run-to-run noise without a trade somewhere else.

**What is open:**
- Hiding the four surface inputs (study 11) gives the best 30-year climate of anything we have run. It misses the
  pre-registered weather limit by 0.0009.
- A second, 60-epoch training run of the plain retrain and of the surface-hidden version is queued to tell whether
  that difference is real.

## Appendix: code names

The run directories and older notes use short code names. They map to the full names as follows.

| experiment | dry-air mass | Z3 (geopotential height) levels | loss weights | inputs the network reads | training / checkpoint | code name |
|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, epoch 16 | kept fixed during training | all 18 levels learned | equal | all | epoch 16; cosine learning-rate cycles (restart every 20 epochs) | `G4D16` |
| Dry air fixed in training, all Z3 levels learned, epoch 36 | kept fixed during training | all 18 levels learned | equal | all | epoch 36; cosine learning-rate cycles (restart every 20 epochs) | `G4D36` |
| Dry air fixed in training, all Z3 levels learned, epoch 40 | kept fixed during training | all 18 levels learned | equal | all | epoch 40; cosine learning-rate cycles (restart every 20 epochs) | `G4D40` |
| Dry air fixed in training, all Z3 levels learned, epoch 43 | kept fixed during training | all 18 levels learned | equal | all | epoch 43; cosine learning-rate cycles (restart every 20 epochs) | `G4D43` |
| Dry air fixed in training, all Z3 levels learned, epoch 43, epochs 36-43 retrained (repeat) | kept fixed during training | all 18 levels learned | equal | all | resumed at epoch 36, same cosine schedule to 43 | `C43` |
| Dry air fixed in training, all Z3 levels learned, epoch 16, second training run | kept fixed during training | all 18 levels learned | equal | all | independent training run (seed 1), epoch 16 | `S1_16` |
| Dry air fixed in training, all Z3 levels learned, epoch 36, second training run | kept fixed during training | all 18 levels learned | equal | all | independent training run (seed 1), epoch 36 | `S1_36` |
| Dry air fixed in training, all Z3 levels learned, slow-field loss weights, epoch 16 | kept fixed during training | all 18 levels learned | favour slowly changing channels (capped) | all | epoch 16 (this run diverged at epoch 24) | `BP16` |
| Dry air corrected in rollouts, all Z3 levels learned, epoch 15 | corrected only during rollouts | all 18 levels learned | equal | all | epoch 15; cosine learning-rate cycles (restart every 20 epochs) | `G4E15fix` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 15; cosine learning-rate cycles (restart every 20 epochs) | `T1D15` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 23 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 23 (end of the first cycle) | `T1D23` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 32 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 32; cosine learning-rate cycles (restart every 20 epochs) | `T1Z32` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 35 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 35; cosine learning-rate cycles (restart every 20 epochs) | `T1Z35` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 36; cosine learning-rate cycles (restart every 20 epochs) | `T1Z36` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 37 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 37; cosine learning-rate cycles (restart every 20 epochs) | `T1Z37` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 40; cosine learning-rate cycles (restart every 20 epochs) | `T1Z40` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 43 (end of the second cycle) | `T1Z43` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 56; cosine learning-rate cycles (restart every 20 epochs) | `T1Z56` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36, second training run | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | independent training run (seed 1), epoch 36 | `T1S36` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, slow-field loss weights, epoch 16 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | favour slowly changing channels (capped) | all | epoch 16 of the slow-channel-weights run | `T1B16` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | corrected only during rollouts | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 15; cosine learning-rate cycles (restart every 20 epochs) | `T1E15` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 23 | corrected only during rollouts | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 23 (end of the first cycle) | `T1E23` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, epochs 36-43 retrained (repeat) | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | resumed at epoch 36, same cosine schedule to 43 | `T1C43` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant high learning rate after epoch 36 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | resumed at epoch 36, constant learning rate 5.5e-4 to 43 | `T1K43` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant high learning rate after epoch 36 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | resumed at epoch 36, constant learning rate 5.5e-4 to 56 | `T1K56` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant low learning rate after epoch 36 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | resumed at epoch 36, constant learning rate 1e-4 to 43 | `T1L43` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant low learning rate after epoch 36 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | resumed at epoch 36, constant learning rate 1e-4 to 56 | `T1L56` |
| Dry air fixed in training, lowest five Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | kept fixed during training | l13-l17 recomputed during rollouts from temperature, surface pressure and moisture | equal | all | epoch 36; cosine learning-rate cycles (restart every 20 epochs) | `T2D36` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | kept fixed during training | l15-l17 recomputed during rollouts from temperature, surface pressure and moisture | equal | all | epoch 36; cosine learning-rate cycles (restart every 20 epochs) | `T2bD36` |
| Dry air fixed in training, Z3 levels 13-14 from temperature, pressure and moisture, levels 15-17 from temperature, epoch 36 | kept fixed during training | l13-l14 from temperature, surface pressure and moisture; l15-l17 from temperature (rollouts) | equal | all | epoch 36; cosine learning-rate cycles (restart every 20 epochs) | `T2cD36` |
| Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | kept fixed during training | l15-l17 recomputed from temperature during training and rollouts | equal | all | 2 extra epochs from epoch 40, constant learning rate 1e-4 | `D-floor0-hooktrain-e40-ft2` |
| Epoch-40 model fine-tuned 2 more epochs, loss weights half equal and half slow-field | kept fixed during training | l15-l17 recomputed from temperature during training and rollouts | half equal, half slowly-changing | all | 2 extra epochs from epoch 40, constant learning rate 1e-4 | `D-floor0p5-hooktrain-e40-ft2` |
| Epoch-40 model fine-tuned 2 more epochs, slow-field loss weights | kept fixed during training | l15-l17 recomputed from temperature during training and rollouts | slowly-changing, 1% floor | all | 2 extra epochs from epoch 40, constant learning rate 1e-4 | `D-floor1-hooktrain-e40-ft2` |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's loss weights as published | kept fixed during training | l15-l17 recomputed from temperature during training and rollouts | ACE2 emulator's rule, as published | all | 2 extra epochs from epoch 40, constant learning rate 1e-4 | `D-ace2lit-hooktrain-e40-ft2` |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's weights on core state fields only | kept fixed during training | l15-l17 recomputed from temperature during training and rollouts | ACE2 emulator's rule on core state channels only | all | 2 extra epochs from epoch 40, constant learning rate 1e-4 | `D-ace2core-hooktrain-e40-ft2` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | corrected only during rollouts | l15-l17 recomputed from temperature during training and rollouts | equal | all | new 40-epoch training from scratch (seed 1), epoch 15 | `E-eq-hooktrain-e15` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 15 | corrected only during rollouts | l15-l17 recomputed from temperature during training and rollouts | equal | hidden: 2-m temperature, 2-m humidity, sea-level pressure, column water vapour | new 40-epoch training from scratch (seed 1), epoch 15 | `E-eq-hooktrain-sfcdiag-e15` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 15 | corrected only during rollouts | l15-l17 recomputed from temperature during training and rollouts | equal | hidden: net solar flux at model top and at top of atmosphere | new 40-epoch training from scratch (seed 1), epoch 15 | `E-eq-hooktrain-fluxdiag-e15` |
| Dry air fixed in training, all Z3 levels learned, epoch 40 | kept fixed during training | all 18 levels learned | equal | all | epoch 40; cosine learning-rate cycles (restart every 20 epochs) | `G4D40N` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 40; cosine learning-rate cycles (restart every 20 epochs) | `T1Z40N` |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | kept fixed during training | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 36; cosine learning-rate cycles (restart every 20 epochs) | `T1Z36N` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | corrected only during rollouts | l15-l17 recomputed from temperature during rollouts | equal | all | epoch 15; cosine learning-rate cycles (restart every 20 epochs) | `T1E15N` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | corrected only during rollouts | l15-l17 recomputed from temperature during training and rollouts | equal | all | new 40-epoch training from scratch (seed 1), final epoch | `E-eq-hooktrain-e40N` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 40 | corrected only during rollouts | l15-l17 recomputed from temperature during training and rollouts | equal | hidden: 2-m temperature, 2-m humidity, sea-level pressure, column water vapour | new 40-epoch training from scratch (seed 1), final epoch | `E-eq-hooktrain-sfcdiag-e40N` |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 40 | corrected only during rollouts | l15-l17 recomputed from temperature during training and rollouts | equal | hidden: net solar flux at model top and at top of atmosphere | new 40-epoch training from scratch (seed 1), final epoch | `E-eq-hooktrain-fluxdiag-e40N` |

## Reproduce

All of this comes from `scripts/all_experiments.py`, run by `polaris_all_experiments.pbs` (debug job, CPU only, about 6 min,
token `ALL_EXPERIMENTS_OK`):
- per-study tables: `tables/s01…s11.md` and `.json`;
- every experiment with its settings: `tables/all_experiments.csv`;
- absolute error levels: `tables/final_decade_error_levels.csv`.

The run directory is `runs/makani_eval/experiments_overview_2026-12-14/`.
