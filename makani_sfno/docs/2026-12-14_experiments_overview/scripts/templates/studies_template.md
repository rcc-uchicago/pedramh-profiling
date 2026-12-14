In every study table:
- *median change* is the median over all 99 fields;
- the next column counts the fields that are clearly better / clearly worse / show no clear change;
- *stable simulations* counts how many of the 8 stayed within bounds;
- the last five columns give the change for five individual fields, where `~` means no clear change.

Negative is better throughout.

## Study 1 — How Good Were Our First 30-Year Simulations, and Which Checkpoint Was Best?

## What We Compared

Our first model to be run for 30 years was **dry-air constraint in training, no height fix,
epoch 16**. We compared it with the same training run at three later checkpoints:
- **dry-air constraint in training, no height fix, epoch 36**;
- the same at **epoch 40**;
- the same at **epoch 43**.

## Results

{{TABLE:s01_first_baseline}}

![Study 1 time series](figures/s01_first_baseline_series.png)

![Study 1 comparison](figures/s01_first_baseline_comparison.png)

## Why We Tried This

In November we made long stable simulations the goal: the longer a model stays stable, the
better. We needed to know whether these models drift away over decades or settle.

## What We Found

- **All 32 simulations stayed stable for 30 years.** The error grows over the first five years and then levels off;
  it does not keep drifting (the time series).
- **The level it settles at is high.** Surface pressure ends 12–16 hPa away from the climate, and the height of
  level 12 is 77–98 m away.
- **Epoch 36 was the best of the four**: 67 fields better than epoch 16 and 5 worse, with surface pressure 21%
  better.
- **Epochs 40 and 43 were mixed** against epoch 16, with more fields worse than better.

## Why We Did Not Stop Here

An error review found that about 93% of what remained wrong in these models was a
single pattern: surface pressure and the heights of the lowest levels. Those levels follow the terrain (level 17 sits about at
the ground), so they are hard for the network but easy to compute from physics. That led to study 2.

## Study 2 — Does the Height Fix Help? Computing the Three Lowest Levels' Heights from Temperature Instead of Predicting Them

## What We Compared

In each pair below the model is the same; the only difference is that the first has the height fix on: at every step of the simulation, the three lowest heights are computed from temperature instead of taken from the network.
The pairs are:
- **dry-air constraint in training, height fix in simulation** at epochs 36, 40 and 43, each
  against **dry-air constraint in training, no height fix** at the same epoch;
- the epoch-40 pair repeated on the alternative start dates;
- **dry-air correction in simulation only, height fix in simulation, epoch 15** against **dry-air correction in simulation only, no height fix, epoch 15**.

## Results

{{TABLE:s02_z3_hook}}

![Study 2 time series](figures/s02_z3_hook_series.png)

![Study 2 comparison](figures/s02_z3_hook_comparison.png)

## Why We Tried This

An earlier information study found that the network's three lowest heights were nearly copies of
what temperature and the hydrostatic relation already imply. Computing them this way needs no retraining, so it can be
tried on any existing checkpoint.

## What We Found

It is the largest single improvement in this document, and it holds in every pair:
- **surface pressure** error fell by about 90%, from about 14.4 to 1.2 hPa at epoch 40;
- the **height of level 12** fell by about 90%, and **2-m temperature** by 47–59%;
- **73–84 of the 99 fields** got clearly better, and at most 2 got worse;
- it does not hurt short-range weather: the 6-hour and 24-hour weather errors were unchanged (median ratio 1.000,
  checked separately).

The stratospheric wind numbers move in both directions; see the caution on the overview page.

## What We Kept

Every later model uses the height fix. **Dry-air constraint in training, height fix in simulation, epoch 40** became the reference for the rest of this document.

## Study 3 — Does a More Detailed Formula for the Height Fix Help More?

## What We Compared

Three variants of the height fix, all on the epoch-36 model, each against **dry-air constraint in training, height fix in simulation, epoch 36**:
- **height fix on five levels, using temperature, pressure and moisture**;
- **height fix on three levels, using temperature, pressure and moisture**;
- **mixed height fix (levels 13–14 with pressure and moisture, 15–17 from temperature)**.

## Results

{{TABLE:s03_z3_formula}}

![Study 3 time series](figures/s03_z3_formula_series.png)

![Study 3 comparison](figures/s03_z3_formula_comparison.png)

## Why We Tried This

A fuller formula that also uses surface pressure and moisture was more accurate than the
network one step at a time, including at levels 13 and 14. We hoped it would extend the gain of study 2 upward.

## What We Found

Almost nothing changed:
- the five-level height fix lowered surface pressure error by 5.1%, the only clear gain;
- the fuller formula made level 16 itself 8–9% worse than the temperature-only formula;
- the mixed version changed nothing clearly, with 4 fields better and none worse.

## Why We Stopped

None of the three cleared the pre-set bar for an improvement, so the simpler temperature-only height fix on three levels stayed.

## Study 4 — With the Height Fix On, Which Training Checkpoint Gives the Best Climate?

## What We Compared

The same training run with the height fix in simulation, at epochs 15,
23, 32, 35, 36, 37, 43 and 56. Each is compared with **epoch 40** (the reference). Epoch 36 is also compared on the
alternative start dates.

## Results

{{TABLE:s04_epoch_scan}}

![Study 4 comparison](figures/s04_epoch_scan_comparison.png)

## Why We Tried This

Once the near-surface error was gone, the remaining differences between checkpoints became
visible. Our earlier choice of checkpoint had been made on 5-year simulations without the height fix.

## What We Found

- **Epoch 40 was the best checkpoint.** Every other epoch was worse on 12–73 fields, except epoch 43.
- **Epoch 43 was indistinguishable from epoch 40**: no field better or worse.
- The quality follows the learning-rate cycle. Checkpoints just after a restart (epoch 32) are worse; those near
  the end of a cycle (40, 43) are best.
- **Epoch 23 left the bounds in 2 of its 8 simulations.**
- On the alternative start dates, epoch 36 was again worse than epoch 40 on 27 fields, which confirmed the choice
  on new dates.

## What We Kept

Epoch 40.

## Study 5 — Does a Different Learning-Rate Schedule After Epoch 36 Help?

## What We Compared

Starting from the epoch-36 checkpoint of the run with dry-air constraint in training, we trained on
under three schedules. All of them were then simulated with the height fix in simulation.
The schedules were:
- **the same cosine schedule again** (a repeat, to epoch 43);
- **a constant high learning rate** (5.5 × 10⁻⁴), to epochs 43 and 56;
- **a constant low learning rate** (10⁻⁴), to epochs 43 and 56.

Each is compared with the original run at the same epoch.

## Results

{{TABLE:s05_lr_schedule}}

![Study 5 comparison](figures/s05_lr_schedule_comparison.png)

## Why We Tried This

Study 4 showed that quality follows the learning-rate cycle. A constant learning rate might
avoid the bad stretches after each restart.

## What We Found

- At epoch 43, neither constant schedule differed clearly from the original.
- At epoch 56 both constant schedules beat the original epoch 56 (17 and 38 fields better). But the original epoch
  56 is itself worse than epoch 40, and the overview shows that none of these models beats epoch 40.

## Why We Stopped

No schedule produced a model better than the one we already had.

## Study 6 — How Much Do Results Change If We Simply Train Again?

## What We Compared

- **Second training runs:** an independent second run of the same recipe, against the original, at epochs 16 and 36
  simulated without the height fix, and at epoch 36 simulated with it.
- **Repeated training:** the epoch 36–43 stretch trained again from the same epoch-36 checkpoint, then simulated
  with and without the height fix.

## Results

{{TABLE:s06_noise}}

![Study 6 comparison](figures/s06_noise_comparison.png)

## Why We Tried This

To tell a real improvement from luck, we needed to know how much two runs of the same recipe
differ.

## What We Found

- **Without the height fix the noise is large.** A second training run differs on 82–90 of the 99 fields
  (median +5% and +12%), and even repeating seven epochs of training makes 53 fields worse.
- **With the height fix the models become far more reproducible.** The second run at epoch 36 differs on only
  23 fields (median +0.6%), and the repeated training changes just 1 field.
- **The exception is the stratospheric wind**, which still differs by about 29% between runs.

## What We Kept

This set the noise margin used by every later decision. It is also a second argument for the height fix: it makes results repeatable.

## Study 7 — Should the Dry-Air Constraint Be Used During Training, or Only During Simulation?

## What We Compared

- **Dry-air correction in simulation only, height fix in simulation** at epochs 15 and 23, each against
  **dry-air constraint in training, height fix in simulation** at the same epoch;
- the epoch-15 model with the dry-air correction in simulation only against the reference on the alternative start dates.

## Results

{{TABLE:s07_dry_air}}

![Study 7 time series](figures/s07_dry_air_series.png)

![Study 7 comparison](figures/s07_dry_air_comparison.png)

## Why We Tried This

Holding dry-air mass fixed during training was found to make the stratospheric winds two to
three times worse. The model trained without that constraint was the only one whose stratospheric winds oscillated
roughly like the original model's.

## What We Found

- **At matched epochs the two approaches are close overall** (median +1.1% and +0.4%).
- **The trade is clear.** The models with the dry-air correction in simulation only have stratospheric winds a third closer to the climate
  (level 2: −33% to −37%), but 2-m temperature 5–11% worse.
- On the alternative start dates, the epoch-15 model with the dry-air correction in simulation only was worse than the reference on 60 fields.
  That is mostly the earlier epoch (study 4).

## What We Did Next

We first tried to combine the two models directly: the stratosphere of one with the rest of
the other. That broke the oscillation, and those simulations are not part of this 30-year set. We then decided to
train a new model from scratch (study 10). The dry-air correction in simulation only was kept because it costs nothing elsewhere and
helps the stratosphere. On 1 December we also decided that the accuracy of the stratospheric oscillation should not
drive training decisions.

## Study 8 — Loss Weights That Favour Slowly Changing Fields, Trained from Scratch

## What We Compared

- **Dry-air constraint in training, no height fix, slow-field loss weights, epoch 16** against the equal-weight
  **dry-air constraint in training, no height fix, epoch 16**;
- the same slow-field model with the height fix in simulation, against **dry-air constraint in training, height fix in simulation, epoch 15**.

## Results

{{TABLE:s08_slow_weights}}

![Study 8 time series](figures/s08_slow_weights_series.png)

![Study 8 comparison](figures/s08_slow_weights_comparison.png)

## Why We Tried This

With equal weights, surface pressure makes up only about 0.01% of the training loss, because
it changes very little in 6 hours. A scheme that gives more weight to slowly changing fields (capped, so no field
dominates) was meant to make the network care about surface pressure.

## What We Found

- **Training was unstable.** The run blew up at the first learning-rate restart (epoch 24), three times out of three
  attempts.
- **Without the height fix, its epoch-16 model ran away in all 8 simulations**, 10–15 years in.
  2-m temperature ended almost 18 K from the climate, and every field ended clearly worse.
- **With the height fix it was stable, and better on 49 fields** (surface pressure −25%). But the net solar flux
  at the model top got 56% worse, because the scheme starves the radiation and moisture fields of weight.

## Why We Stopped

- The training itself fails at epoch 24.
- Its stable version trades radiation for pressure, and our goal is better statistics for every field with no
  trades.
- Its overall gain did not clear the pre-set noise margin.

## Study 9 — Fine-Tuning the Epoch-40 Model with Five Different Loss-Weighting Schemes

## What We Compared

Five short fine-tunes of the epoch-40 model: 2 more epochs at a constant low learning rate,
with the height fix built into training.
- **Fine-tuned with equal loss weights** is the control. It is compared with the reference to show what the
  fine-tune itself does.
- Four weighting schemes are compared with that control:
  - **half equal and half slow-field weights**;
  - **slow-field weights** (with a 1% floor so no field is starved completely);
  - **the ACE2 emulator's weights as published**;
  - **the ACE2 emulator's weights applied to the core state fields only**, with every other field kept at its
    equal weight.

## Results

{{TABLE:s09_weight_finetunes}}

![Study 9 comparison](figures/s09_weight_finetunes_comparison.png)

## Why We Tried This

After study 8, the question was whether a gentler weighting would help once the troublesome
three lowest heights were out of the loss. ACE2 is a successful climate emulator that weights its loss this way. Fine-tunes
answer the question for a fraction of the cost of retraining.

## What We Found

- **The fine-tune itself changes almost nothing**: 3 fields worse than the reference.
- **Half-and-half weighting** produced no clear change at all.
- **Full slow-field weighting** improved surface pressure 5.7% but left the bounds in 1 of its 8 simulations.
- **ACE2's published weights** made 21 fields worse (2-m temperature +6%), because they starve every field outside
  the core state.
- **ACE2's weights on the core fields only** were milder, but still 9 fields worse and only 4 better.

## Why We Stopped

No weighting beat equal weights by more than the noise without some field getting worse. This
closed the weighting question.

## Study 10 — Does Building the Height Fix into Training, in a New Model Trained from Scratch, Beat Adding It Afterwards?

## What We Compared

A new 40-epoch training run, **dry-air correction in simulation only, height fix built into training, new training run**. It was compared three ways:
- at **epoch 40**, against the reference on the alternative start dates;
- at **epoch 15**, against the reference;
- at **epoch 15**, against the older **dry-air correction in simulation only, height fix in simulation,
  epoch 15**. That model differs only in adding the height fix only in simulation instead of building it into training.

## Results

{{TABLE:s10_retrain_z3_in_training}}

![Study 10 time series](figures/s10_retrain_z3_in_training_series.png)

![Study 10 comparison](figures/s10_retrain_z3_in_training_comparison.png)

## Why We Tried This

By late November we were patching a model at simulation time that had been trained to predict
levels we then threw away. A retrain from scratch costs about the same as another round of probes. It brings the
height fix into training, so the network spends nothing on those levels. It also uses the dry-air correction in simulation only that helped the stratosphere in study 7.

## What We Found

- **At epoch 40 the December model is the first model to beat the reference with nothing clearly worse**: 16 fields better,
  0 worse, median −2.0%. It passed every gate set in advance, including stability and the stratospheric oscillation.
- **At epoch 15 it is worse than the reference** (+6.3%), as early epochs always are (study 4).
- **Against the older epoch-15 model with the same dry-air treatment**, building the height fix into training rather than only
  in simulation was better on 21 fields and worse on 8. 2-m temperature improved 8.9%.

## What We Kept

This model is the new base. Study 11 and the queued second training runs build on it.

## Study 11 — Can the Model Do Without Some Surface or Radiation Inputs?

### How We Chose Which Inputs to Hide

Before training anything, we ran two short tests on the epoch-40 model: dry-air constraint in training, height fix in simulation. Both ran from 16 start dates in 2044 and followed the forecast for 5 days. Neither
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

## What We Took from This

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

### The Comparison

## What We Compared

Two more training runs, identical to the December model except that the network cannot read
some inputs:
- **four surface variables hidden:** 2-m temperature, 2-m relative humidity, sea-level pressure and column water vapour;
- **two solar-flux variables hidden:** the net solar flux at the model top and at the top of the atmosphere.

Hidden inputs are replaced by their long-term average at each grid point, but the network still predicts and is
trained on those fields. Each is compared with the December model at the same epoch, on the same start dates.

## Results

{{TABLE:s11_hidden_inputs}}

![Study 11 time series](figures/s11_hidden_inputs_series.png)

![Study 11 comparison](figures/s11_hidden_inputs_comparison.png)

## Why We Tried This

The original design wanted these six fields as outputs only, not fed back as inputs. A short
probe on an existing model suggested the two fluxes should stay as inputs. We asked for full training runs rather
than fine-tunes, so the answer would not depend on a model trained with the inputs present.

## What We Found

- **Hiding the four surface variables gave a better 30-year climate at both epochs**: median −1.8% at epoch 40 and −3.2% at
  epoch 15. The largest gains were in the hidden fields themselves: 2-m temperature and 2-m humidity 12–16% better.
- **Against the old reference it is the best model in this document**: 42 fields better, 1 worse.
- **Its losses are in the upper-level winds and temperatures.** As the caution on the overview page explains, this score cannot
  tell whether that is worse.
- **Hiding the fluxes gained nothing.** The model predicts the fluxes just as well without reading them, but 36
  other fields got worse at epoch 40.

## Where It Stands

The rule written before the runs requires short-range weather to stay within 3% of the December model
for every group of fields.
- **Two solar-flux variables hidden** fails on several counts.
- **Four surface variables hidden** passes every condition but one: its 6-hour weather error for the mass fields is 1.0309×
  the December model's, against a limit of 1.03.

The rule stands as written, so both are recorded as not better. A second, 60-epoch training run of the December model and
of the surface-hidden model is queued to show whether the gain and the 6-hour gap are real. The fuller read-out of
this study is in `../ez_fluxdiag_2026-12-04/analysis/RESULTS.md`.
