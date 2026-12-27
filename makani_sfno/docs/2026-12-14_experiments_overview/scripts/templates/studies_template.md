## Study 1 — How Good Were Our First 30-Year Simulations, and Which Checkpoint Was Best?

## What We Compared

We compared four checkpoints of the same November training run: dry-air constraint in training and no height fix,
at epochs 16, 36, 40 and 43. Epoch 16 was our first model to be run for 30 years, so we used it as the baseline and
compared the other three against it.

## Results

{{TABLE:s01_first_baseline}}

**Table 1.** Each row compares a model with the model in the second column over the final decade, 2065–74. The
median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero,
and `~` marks no clear change. Negative is better.

![Study 1 time series](figures/s01_first_baseline_series.png)

*Figure 1. The error of each year's average map against the 2015–2044 climate for four fields. The line is the
median of the 8 simulations and the band their range; the grey area is the final decade used in Table 1.*

![Study 1 comparison](figures/s01_first_baseline_comparison.png)

*Figure 2. The median change across all 99 fields for each comparison in Table 1.*

## Why We Tried This

In November we made long, stable simulations the goal of the project: the longer a model stays stable, the better
it is. Before improving anything we needed to know how these models behave over decades, whether they drift away
from the climate or settle.

## What We Found

All 32 simulations stayed stable for 30 years. As Figure 1 shows, the error grew over the first five years and then
levelled off rather than drifting. Therefore the first models did not break down over long runs.

The level they settled at was high, however. Surface pressure ended 12–16 hPa away from the climate, and the height
of level 12 ended 77–98 m away. Therefore stability alone was not enough: the models were stable but wrong in a
persistent way.

Epoch 36 was the best of the four checkpoints. As Table 1 shows, it was better than epoch 16 on 67 fields and worse
on 5, and its surface-pressure error was 21% lower. Epochs 40 and 43 were mixed against epoch 16, with more fields
worse than better. Therefore, without the height fix, more training did not reliably give a better climate.

## Why We Did Not Stop Here

An error review found that about 93% of what remained wrong in these models was a single pattern: surface pressure
together with the heights of the lowest levels. Those levels follow the terrain, and level 17 sits almost on the
ground, so their heights are hard for the network to predict but easy to compute from physics. That led us to
study 2.

## Study 2 — Does the Height Fix Help? Computing the Three Lowest Levels' Heights from Temperature Instead of Predicting Them

## What We Compared

We compared each model with the height fix in simulation against the same model without it. The only difference in
each pair is that, in the first model, the three lowest heights are computed from temperature at every step instead
of taken from the network. We made five such comparisons:
- dry-air constraint in training at epochs 36, 40 and 43, each with and without the height fix;
- the epoch-40 pair again on the alternative start dates;
- dry-air correction in simulation only, epoch 15, with and without the height fix.

## Results

{{TABLE:s02_z3_hook}}

**Table 1.** Each row compares a model with the model in the second column over the final decade, 2065–74. The
median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero,
and `~` marks no clear change. Negative is better.

![Study 2 time series](figures/s02_z3_hook_series.png)

*Figure 1. The yearly error of four fields for the epoch-40 model with and without the height fix. The line is the
median of the 8 simulations and the band their range.*

![Study 2 comparison](figures/s02_z3_hook_comparison.png)

*Figure 2. The median change across all 99 fields for each pair in Table 1.*

## Why We Tried This

An earlier study of the heights found that the network's three lowest heights were nearly copies of what
temperature and the hydrostatic relation already imply. Computing them from temperature needs no retraining, so we
could try it on any model we already had.

## What We Found

The height fix was the largest single improvement in this document, and it held in every pair. As Table 1 shows, it
cut the surface-pressure error by about 90%, from 14.4 to 1.2 hPa at epoch 40, and it cut the error of the height of
level 12 by a similar amount. The error of 2-m temperature fell by 47–59%. Between 53 and 84 of the 99 fields got
clearly better, and at most 9 got worse. For the November model (the first four rows), at most 2 got worse; the
9 are in the epoch-15 pair with the dry-air correction in simulation only. Therefore most of what was wrong with the
first models came from the three lowest heights.

Figure 1 shows that the gain appeared in the first year and lasted for all 30. Without the height fix the error of
surface pressure climbed to about 14 hPa within five years. With it, the error stayed near 1.2 hPa throughout.

The height fix did not hurt short-range weather. In a separate check, the 6-hour and 24-hour forecast errors were
unchanged, with a median ratio of 1.000. The stratospheric winds moved in both directions, but our score cannot judge
them (see the caution on the overview page).

## What We Kept

We kept the height fix for every later model. The model with the dry-air constraint in training, the height fix in
simulation and epoch 40 became the previous best model, the reference for the rest of this document.

## Study 3 — Does a More Detailed Formula for the Height Fix Help More?

## What We Compared

We compared three more detailed versions of the height fix against the standard one. All four used the same model,
the dry-air constraint in training at epoch 36. The three variants were:
- the height fix on five levels (13–17), using temperature, surface pressure and moisture;
- the height fix on the usual three levels, using temperature, surface pressure and moisture;
- a mixed version: levels 13–14 with temperature, surface pressure and moisture, and levels 15–17 from temperature
  alone.

## Results

{{TABLE:s03_z3_formula}}

**Table 1.** Each row compares a variant with the standard height fix over the final decade, 2065–74. The median
change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero, and `~`
marks no clear change. Negative is better.

![Study 3 time series](figures/s03_z3_formula_series.png)

*Figure 1. The yearly error of four fields for the standard height fix and two of the variants.*

![Study 3 comparison](figures/s03_z3_formula_comparison.png)

*Figure 2. The median change across all 99 fields for each variant in Table 1.*

## Why We Tried This

One step at a time, the fuller formula, which also uses surface pressure and moisture, was more accurate than the
network, including at levels 13 and 14. We hoped it would extend the gain of study 2 higher up.

## What We Found

Almost nothing changed. As Table 1 shows, the five-level version lowered the surface-pressure error by 5.1%, and that
was the only clear gain. The fuller formula made level 16 itself 8–9% worse than the temperature-only formula did, and
the mixed version made no field clearly worse and only 4 clearly better. Therefore the extra terms did not pay off
over 30 years.

## Why We Stopped

None of the three variants cleared the bar we had set in advance for an improvement, so we kept the simpler
temperature-only height fix on three levels.

## Study 4 — With the Height Fix On, Which Training Checkpoint Gives the Best Climate?

## What We Compared

We compared eight checkpoints of the November run, all simulated with the height fix, against epoch 40: epochs 15,
23, 32, 35, 36, 37, 43 and 56. We also compared epoch 36 with epoch 40 on the alternative start dates.

## Results

{{TABLE:s04_epoch_scan}}

**Table 1.** Each row compares a checkpoint with epoch 40 over the final decade, 2065–74. The median change is taken
over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero, and `~` marks no clear
change. Negative is better.

![Study 4 comparison](figures/s04_epoch_scan_comparison.png)

*Figure 1. The median change across all 99 fields for each checkpoint against epoch 40.*

## Why We Tried This

Once the height fix had removed the large near-surface error, the smaller differences between checkpoints became
visible. Our earlier choice of checkpoint had been made on 5-year simulations without the height fix, so we needed to
choose again.

## What We Found

Epoch 40 was the best checkpoint. As Table 1 shows, every other epoch was worse on between 12 and 73 fields, except
epoch 43, which was indistinguishable from epoch 40, with no field clearly better or worse. Therefore we used
epoch 40.

The quality of a checkpoint followed the learning-rate cycle. Checkpoints just after a restart, such as epoch 32,
were worse, and those near the end of a cycle, epochs 40 and 43, were best. Epoch 23 also left the bounds in 2 of its
8 simulations. Therefore where a checkpoint falls in the cycle matters more than how long the model has trained.

The choice held on the alternative start dates, where epoch 36 was again worse than epoch 40 on 27 fields.

## What We Kept

We kept epoch 40.

## Study 5 — Does a Different Learning-Rate Schedule After Epoch 36 Help?

## What We Compared

Starting from the epoch-36 checkpoint of the run with the dry-air constraint in training, we trained on under three
schedules and simulated each result with the height fix:
- the same cosine schedule again, to epoch 43, as a repeat;
- a constant high learning rate of 5.5 × 10⁻⁴, to epochs 43 and 56;
- a constant low learning rate of 10⁻⁴, to epochs 43 and 56.

We compared each with the original run at the same epoch.

## Results

{{TABLE:s05_lr_schedule}}

**Table 1.** Each row compares a schedule with the original run at the same epoch over the final decade, 2065–74.
The median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero,
and `~` marks no clear change. Negative is better.

![Study 5 comparison](figures/s05_lr_schedule_comparison.png)

*Figure 1. The median change across all 99 fields for each schedule in Table 1.*

## Why We Tried This

Study 4 showed that the quality of a checkpoint follows the learning-rate cycle. We asked whether a constant learning
rate would avoid the poor stretches after each restart.

## What We Found

At epoch 43 neither constant schedule differed clearly from the original (Table 1). At epoch 56 both beat the original
epoch 56, by 17 and 38 fields. The original epoch 56, however, is itself worse than epoch 40, and the overview shows
that none of these models beat epoch 40. Therefore changing the schedule did not give a better model than the one we
had.

## Why We Stopped

No schedule produced a model better than epoch 40, so we stopped.

## Study 6 — How Much Do Results Change If We Simply Train Again?

## What We Compared

We made two kinds of comparison:
- **A second training run:** an independent second run of the same recipe against the original, at epochs 16 and 36
  simulated without the height fix, and at epoch 36 simulated with it.
- **Repeated training:** the stretch from epoch 36 to 43 trained again from the same epoch-36 checkpoint, then
  simulated with and without the height fix.

## Results

{{TABLE:s06_noise}}

**Table 1.** Each row compares a repeat with the original over the final decade, 2065–74. The median change is taken
over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero, and `~` marks no clear
change. Negative is better.

![Study 6 comparison](figures/s06_noise_comparison.png)

*Figure 1. The median change across all 99 fields for each repeat in Table 1.*

## Why We Tried This

To tell a real improvement from luck, we needed to know how much two runs of the same recipe differ.

## What We Found

Without the height fix, the noise was large. As Table 1 shows, a second training run differed on 82–90 of the 99
fields, with median changes of +5% and +12%. Even repeating seven epochs of training made 53 fields worse.

With the height fix, the models became far more reproducible. The second run at epoch 36 differed on only 23 fields,
with a median change of +0.6%, and the repeated training changed a single field. The exception was the stratospheric
wind, which still differed by about 29% between runs. Therefore the height fix also made our results repeatable.

Two later pairs of training runs, both with the height fix built into training, show that this noise is not always
so small (added 2026-12-27; study 10, Table 6). The second training run of the December recipe differed from the
first on 20 fields, with a median change of +1.4%. The second run with the four surface variables hidden differed
from its first on 42 fields, with a median change of +2.6%. Therefore a difference of 1–3% at the median between two
single training runs is within what a new seed alone produces. The 95% intervals on these pages cover the 8 start
dates, not the training seed, so they do not include this noise.

## What We Kept

This set the noise margin we used in the decisions of studies 7 to 10. It came from one pair of training runs of
the November recipe at epoch 36; the two later pairs above are the measure to use for the December recipes.

## Study 7 — Should the Dry-Air Constraint Be Used During Training, or Only During Simulation?

## What We Compared

We compared models with the dry-air correction in simulation only against models with the dry-air constraint in
training, at the same epochs and all with the height fix in simulation:
- epoch 15 against epoch 15, and epoch 23 against epoch 23;
- the epoch-15 model with the correction in simulation only against the previous best model, on the alternative
  start dates.

## Results

{{TABLE:s07_dry_air}}

**Table 1.** Each row compares a model with the dry-air correction in simulation only against the model in the
second column over the final decade, 2065–74. The median change is taken over all 99 fields. The counts give the
fields whose 95% confidence interval excludes zero, and `~` marks no clear change. Negative is better.

![Study 7 time series](figures/s07_dry_air_series.png)

*Figure 1. The yearly error of four fields at epoch 15 with the dry-air constraint in training and with the
correction in simulation only.*

![Study 7 comparison](figures/s07_dry_air_comparison.png)

*Figure 2. The median change across all 99 fields for each comparison in Table 1.*

## Why We Tried This

We had found that training with the dry-air constraint made the stratospheric winds two to three times worse.
Models trained without it were the only ones whose stratospheric winds oscillated roughly like the original
climate model's.

## What We Found

At matched epochs, the two approaches were close overall, with median changes of +1.1% and +0.4% (Table 1). Therefore
neither was clearly better across all fields.

They traded one region for another. The models with the correction in simulation only had stratospheric winds a
third closer to the climate (−33% to −37% at level 2), but 2-m temperature 5–11% further from it. Therefore the
choice is a trade, not a win.

On the alternative start dates, the epoch-15 model with the correction in simulation only was worse than the
previous best on 60 fields. That mostly reflects the earlier epoch (study 4), not the dry-air treatment.

## What We Did Next

We first tried to combine the two models directly, taking the stratosphere from one and the rest from the other. That
broke the stratospheric oscillation, and those runs are not part of this 30-year set. We then trained a new model
from scratch (study 9). We kept the dry-air correction in simulation only because it costs nothing elsewhere and
helps the stratosphere. On 1 December we also decided that the accuracy of the stratospheric oscillation should not
drive training decisions.

## Study 10 — Does Building the Height Fix into Training, in a New Model Trained from Scratch, Beat Adding It Afterwards?

## What We Compared

We trained a new model from scratch for 40 epochs, the December model, with the dry-air correction in simulation only
and the height fix built into training. We compared it in three ways:
- at epoch 40, against the previous best model on the alternative start dates;
- at epoch 15, against the previous best model;
- at epoch 15, against the older model with the dry-air correction in simulation only and the height fix in
  simulation, also at epoch 15. That comparison isolates building the height fix into training instead of adding it
  afterwards.

## Results

{{TABLE:s10_retrain_z3_in_training}}

**Table 1.** Each row compares the December model with the model in the second column over the final decade,
2065–74. The median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval
excludes zero, and `~` marks no clear change. Negative is better.

![Study 9 time series](figures/s10_retrain_z3_in_training_series.png)

*Figure 1. The yearly error of four fields for the previous best model and the December model at epoch 40.*

![Study 9 comparison](figures/s10_retrain_z3_in_training_comparison.png)

*Figure 2. The median change across all 99 fields for each comparison in Table 1.*

## Why We Tried This

By late November we were correcting, at simulation time, a model that had been trained to predict heights we then
threw away. A new training run from scratch cost about the same as another round of tests on old models. It let the
height fix enter training, so that the network spends nothing on those three heights. It also let us use the
dry-air correction in simulation only, which had helped the stratosphere in study 7.

## What We Found

At epoch 40 the December model was the first to beat the previous best model with no field getting clearly worse. As
Table 1 shows, 16 fields were better, none were worse, and the median change was −2.0%. It also passed every test
we had set in advance, including stability and the stratospheric oscillation (gates `R0`–`R4` and `RS` in
[`readout.txt`](../../2026-12-14_ez_mask_readout/readout/readout.txt)). Therefore the December model replaced the
previous best.

At epoch 15 it was worse than the previous best model (+6.3%), as early checkpoints always were (study 4).

Against the older epoch-15 model with the same dry-air treatment, building the height fix into training was better
on 21 fields and worse on 8, and 2-m temperature improved by 8.9%. Therefore building the height fix into training
helped beyond adding it afterwards.

## What We Kept

The December model is the current best model, and study 10 builds on it. A second training run of the same recipe
with a new random seed has since been tested (added 2026-12-27; study 10, Table 6). At epoch 40 it was 1.43% further
from the climate than the December model, with no field better and 20 worse, and training it on to epoch 60 did not
clearly change its 30-year climate (+0.40%; 3 fields better, none worse). Therefore the December model stays the
first training run at epoch 40.
