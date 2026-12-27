# Study 10 — Can the Model Do Without Some Surface or Radiation Inputs?

[Back to the overview](../README.md)

## The Question

At every 6-hour step the model takes the current state of all 98 atmospheric fields as input and predicts the next
state, and its forecast of each field is fed back in as an input to the following step. Some of these fields can
largely be worked out from the others: 2-m temperature, for example, follows closely from the temperature of the
lowest model level. We asked whether the model needs such fields as inputs at all, or only needs to predict them.

There was a reason to hope it does not. Every field that is fed back in carries the model's own forecast mistakes into
the next step. A field that is only predicted, and never fed back, cannot pass its mistakes on.

## How We Chose These Fields

Before training any new model, we tested the existing one, the previous best at epoch 40, without retraining it. For
each candidate input we asked three questions, each over 5-day forecasts from 16 start dates in 2044:

1. **How much does the model rely on this input?** We changed only that input slightly, replacing it with its value
   6 hours earlier, and measured how much the rest of the forecast changed. We compared that with the same test on
   ordinary fields, so 1× means the model relies on the input about as much as on a typical temperature or wind
   level.
2. **How much worse is the forecast without it?** At every step we replaced the input with its value on the same date
   one year earlier, so that it carried no information about the current weather, and measured how much the 24-hour
   forecast error of the main fields (surface pressure, temperature, winds and humidity) grew.
3. **Do its mistakes spread to other fields?** At every step we gave the model the true value of the field instead of
   its own forecast. If the 5-day forecast of the other fields then improved, the model's mistakes in this field had
   been making the other fields worse.

| field | variable | how much the model relies on it | forecast error without it (24 h) | do its mistakes spread? | what this suggested |
|---|---|---|---|---|---|
| net solar flux, model top and top of atmosphere | `FSNT`, `FSNTOA` | heavily: about 12× a typical field | +12% | no | keep as inputs: they are the model's only information about clouds |
| column water vapour | `TMQ` | about 1.4× a typical field | **+42%** | **yes: 5-day error 5% lower when given the truth** | unclear: costly to remove, but its mistakes spread |
| sea-level pressure | `PSL` | about 2.5× a typical field | **+97%** | **yes: 5-day error 5% lower when given the truth** | unclear: costly to remove, but its mistakes spread |
| 2-m temperature | `TREFHT` | about 1.2× a typical field | +3% | no | unclear |
| 2-m relative humidity | `RHREFHT` | about 1.5× a typical field | +5% | no | unclear |
| 10-m wind speed | `U10` | very little: about 0.4× | +2% | no | could probably be removed (not yet tried) |

**Table 1.** The three tests on the existing model, for each candidate input.

As Table 1 shows, the two solar fluxes were clearly needed. Water vapour and sea-level pressure were expensive to
remove, but their mistakes were spreading to other fields. The test could not settle the question on its own,
because it removed an input from a model that had been trained to depend on it. A model trained without the input
from the start can learn to get the same information from other fields. Therefore we trained two new models from
scratch:
- one with the two solar fluxes hidden, which the original design wanted as outputs only;
- one with the four surface variables hidden, which we added on 12-04.

We kept the two groups apart so that a bad result could be traced to one of them. The tests' plans, scripts and full
results are in [`../probes/`](../probes/).

## The Two Models

The model has eight surface variables: single-level fields with one value per grid point, rather than one per level.
The first new model hides four of them from the inputs, and the second hides the two solar fluxes (Table 2).

| surface variable | code | hidden in **four surface variables hidden** | hidden in **two solar-flux variables hidden** |
|---|---|---|---|
| 2-m temperature | `TREFHT` | **yes** | no |
| 2-m relative humidity | `RHREFHT` | **yes** | no |
| sea-level pressure | `PSL` | **yes** | no |
| column water vapour (total water vapour in the air column) | `TMQ` | **yes** | no |
| surface pressure | `PS` | no | no |
| 10-m wind speed | `U10` | no | no |
| net solar flux at the model top | `FSNT` | no | **yes** |
| net solar flux at the top of the atmosphere | `FSNTOA` | no | **yes** |

**Table 2.** The eight surface variables and which model hides each one.

Apart from that, both are copies of the December model (study 9): dry-air correction in simulation only, height fix
built into training, 40 epochs from scratch. All 90 variables on the 18 levels and the 7 prescribed fields stay inputs
in both.

A hidden input is replaced by that variable's long-term average at each grid point, so it tells the model nothing
about the current weather. The model still has to forecast the hidden variables, and they still count in the loss.
We compared each model with the December model at the same epoch and on the same start dates.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| December model, four surface variables hidden, epoch 40 (alternative start dates) | December model (new training run), epoch 40 (alternative start dates) | -1.8% | 22 / 6 / 71 | 8 of 8 | -1% ~ | -12% | -1% ~ | -5% | +32% |
| December model, two solar-flux variables hidden, epoch 40 (alternative start dates) | December model (new training run), epoch 40 (alternative start dates) | +2.7% | 1 / 36 / 62 | 8 of 8 | +5% | -1% ~ | +1% | -1% ~ | -5% ~ |
| December model, four surface variables hidden, epoch 15 | December model (new training run), epoch 15 | -3.2% | 46 / 7 / 46 | 8 of 8 | -5% | -15% | -5% | -4% | +102% |
| December model, two solar-flux variables hidden, epoch 15 | December model (new training run), epoch 15 | -0.0% | 3 / 15 / 81 | 8 of 8 | +3% ~ | +2% ~ | -1% ~ | -0% ~ | +57% |

**Table 3.** Each row compares a model with the December model over the final decade, 2065–74. The median change is
taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero, and `~` marks no
clear change. Negative is better.

![Hidden inputs, 30-year time series](../figures/s11_hidden_inputs_series.png)

*Figure 1. The yearly error of four fields at epoch 40 for the December model (blue), four surface variables hidden
(orange) and two solar-flux variables hidden (green). The line is the median of the 8 simulations and the band their
range.*

![Hidden inputs comparison](../figures/s11_hidden_inputs_comparison.png)

*Figure 2. The median change across all 99 fields for each comparison in Table 3.*

### In the First Training Run, Hiding the Four Surface Variables Gave a Better 30-Year Climate at Both Epochs

Table 3 compares one training run of each model. As it shows, the median field improved by 1.8% at epoch 40 and by
3.2% at epoch 15. The largest improvements were in the hidden variables themselves: 2-m temperature and 2-m humidity
were 12–16% better, and Figure 1 shows the gap opening in the first year. Against the previous best model, this
training run had 42 fields better and 1 worse, the widest margin in Table 4 of the overview. It did fail one of the
tests we had set in advance against the previous best: its stratosphere was not judged "no worse" (gate `R2` in
[`readout.txt`](../../2026-12-14_ez_mask_readout/readout/readout.txt)), a test the December model passed. What got
worse was mostly wind and temperature high in the atmosphere, and for the east-west wind there our 30-year score is
not a fair judge (see the caution on the overview page). Therefore, in this training run, the model without these
variables as inputs forecast them, and the climate as a whole, better than the model that was given them. One
training run of each recipe cannot show whether that holds in general; the second training runs, in the last section
of this page, address this.

### Hiding the Two Solar-Flux Variables Gained Nothing

The model forecast the two fluxes just as well without them as inputs, but 36 other fields got worse at epoch 40.
Therefore the fluxes should stay as inputs.

## Analysis

Before the runs, we wrote down when a model would count as better. Two things had to hold:
1. Its overall 30-year error is lower by more than the normal difference between two training runs.
2. Nothing else gets worse, including keeping 6-hour and 24-hour weather forecasts within 3% of the December model's
   for every group of fields.

| condition | four surface variables hidden | two solar-flux variables hidden |
|---|---|---|
| 30-year error lower by more than run-to-run noise | yes | no |
| no group of fields worse | yes | no |
| stratospheric wind oscillation kept | yes | no |
| surface pressure no more than 5% worse | yes | yes |
| 6- and 24-hour forecasts within 3% for every group | **no: the mass group (surface pressure, sea-level pressure, column water vapour and related fields) is 3.09% worse at 6 hours** | yes |
| **verdict** | **`WORSE`**, as recorded: it met every condition but one, which it missed by 0.09 percentage points | **`WORSE`** |

**Table 4.** The rule we wrote before the runs, applied to the first training run of each model. The rule's labels
are `BETTER`, `NO_WORSE`, `WORSE`, `COLLAPSE` and `VOID`; the verdicts are those printed by the readout job
([`readout.txt`](../../2026-12-14_ez_mask_readout/readout/readout.txt): `FLUXDIAG=WORSE`, `SFCDIAG=WORSE`).

As Table 4 shows, the model with the four surface variables hidden met every condition but one, and missed that one
by 0.09 percentage points: its 6-hour error for the mass group was 3.09% above the December model's, against a limit
of 3%. Under the rule, a model that misses any of the "nothing else gets worse" conditions is `WORSE`, so both models carry the same recorded verdict,
although they missed it by very different margins. We keep the rule and the verdict as written. Both recipes have
since been trained a second time with a new random seed; the last section of this page reports those runs.

### What the Test Predicted, and What Happened

| | what the test on the existing model suggested | what happened in the model trained without the four surface variables |
|---|---|---|
| short-range forecast | much worse: +42% without water vapour (`TMQ`) and +97% without sea-level pressure (`PSL`), 24-hour error of the main fields | only slightly worse: the mass group was 3.09% worse at 6 hours and 0.5% worse at 24 hours |
| the other fields | the mistakes of water vapour and sea-level pressure were spreading to them | 30-year climate better on 22 fields at epoch 40 and 46 at epoch 15, with few worse |
| the hidden variables themselves | not tested | forecast better over 30 years: 2-m temperature and 2-m humidity 12–16% better, sea-level pressure and water vapour 9–13% better at epoch 15 |

**Table 5.** What the test on the existing model suggested, set against what happened after training without the
four surface variables. The right-hand column is the first training run.

The test overstated the short-range cost. It removed inputs from a model that had been trained to depend on them,
whereas the retrained model learned to get the same information from the other fields. The test also suggested that
these variables' mistakes were spreading, and what followed is consistent with that: without them as inputs, the
30-year climate improved in the first training run, and 2-m temperature and 2-m humidity improved in both training
runs (Table 6). Therefore removing a variable as an input need not cost what a test on an existing model suggests.

The four surface variables were hidden together, so this does not tell us which of them produced the gain. More
detail on this study is in
[`../../2026-12-14_ez_mask_readout/`](../../2026-12-14_ez_mask_readout/2026-12-14_ez_mask_readout.md).

## The Second Training Runs (added 2026-12-27)

Everything above compares one training run of each recipe. Two runs of one recipe that differ only in their random
seed do not give the same climate (study 6), so a difference between two single runs may be luck. To find out how
much of the result is the recipe, we trained both recipes a second time from scratch with a new random seed, this
time for 60 epochs (the run directories `ez_z3diag_4n_b32_e60_scratch_fp32_nf4_seed2` and
`ezsd_z3diag_sfcmask_4n_b32_e60_scratch_fp32_nf4_seed2`). We then ran the same 30-year test on each at epochs 40 and
60: 8 simulations from the alternative start dates, paired with the reference start date by start date over the
final decade, 2065–74 (Table 6).

| what is compared | epoch | median change | fields better / worse / no clear change | 2-m temperature | 2-m humidity | column water vapour | sea-level pressure | result folder under `runs/makani_eval/thirty_year_tests/` |
|---|---|---|---|---|---|---|---|---|
| **A new seed alone** | | | | | | | | |
| December recipe: second training run against the first (the December model) | 40 | +1.43% | 0 / 20 / 79 | +3% ~ | +1% ~ | +3% | +1% ~ | `E-eq-hooktrain-s2-e40-extremes-1224` (job 8089894) |
| Four surface variables hidden: second training run against the first | 40 | +2.65% | 6 / 36 / 57 | +5% | +0% ~ | -0% ~ | +6% | `sd_seed2_e40` (job 8062174) |
| **Four surface variables hidden, against the December recipe** | | | | | | | | |
| First training run of each | 40 | -1.81% | 22 / 6 / 71 | -12% | -12% | -0% ~ | -4% ~ | `E-eq-hooktrain-sfcdiag-s1-e40-extremes-1224` (job 8090158) |
| Second training run of each | 40 | -0.79% | 13 / 2 / 84 | -11% | -13% | -3% | +1% ~ | `seed2_pairs_2026-12-27/hidden_vs_december_s2_e40` |
| Second training run of each | 60 | -0.03% | 7 / 5 / 87 | -8% | -13% | -5% | -1% ~ | `seed2_pairs_2026-12-27/hidden_vs_december_s2_e60` |
| Second run with the variables hidden against the first December run | 40 | -0.04% | 6 / 6 / 87 | -8% | -12% | -0% ~ | +1% ~ | `E-eq-hooktrain-sfcdiag-s2-e40-extremes-1224` (job 8090363) |
| **Epoch 60 against epoch 40, same training run** | | | | | | | | |
| December recipe, second training run | 60 against 40 | +0.40% | 3 / 0 / 96 | -3% ~ | -1% ~ | -0% ~ | +2% ~ | `E-eq-hooktrain-s2-e60-extremes-1227` (job 8096300) |
| Four surface variables hidden, second training run | 60 against 40 | +1.17% | 0 / 4 / 95 | -0% ~ | -1% ~ | -2% ~ | +1% ~ | `seed2_pairs_2026-12-27/hidden_s2_e60_vs_e40` |

**Table 6.** The 30-year tests of the second training runs. Each row compares the first-named model with the second
over the final decade, 2065–74, and is read as Table 3: the median change is taken over all 99 fields, the counts
give the fields whose 95% confidence interval excludes zero, `~` marks no clear change, and negative is better. The intervals cover the 8 start dates, not the training seed. This table
is written by hand from each test's `comparison/summary.md` and, for the three `seed2_pairs_2026-12-27` rows, from
`seed2_pairs_2026-12-27.job.log`; it is not one of the 45 registered experiments that `scripts/all_experiments.py`
reproduces. The third row repeats the first row of Table 3, with the simulations of the model with the four surface variables
hidden run again for the extremes scorecard, and gives the same result.

A new seed alone moved the 30-year climate by 1.4–2.6% at the median. The second training run of the December recipe was 1.43%
further from E3SM's climate than the first, with no field better and 20 worse. The second run with the four surface
variables hidden was 2.65% further than its first, with 6 fields better and 36 worse. Therefore a difference of 1–3%
at the median between two single training runs is within what a change of seed alone produces, and the 1.8% gain in
Table 3 is of that size.

The two second runs, set against each other, repeat the first row of Table 3 with independent training runs. We
first ran this comparison on 2026-12-27. At epoch 40, the second run of the model with the four surface variables hidden was 0.79% closer to the climate than the December recipe's second run, with 13 fields
better and 2 worse (the temperature at level 2 and the east-west wind at level 4, both in the stratosphere). In the
first runs the same comparison gave 1.81%, with 22 better and 6 worse. What repeated was the gain near the surface:
2-m temperature was 10.8% better and 2-m humidity 12.6% better, against 12.1% and 12.0% in the first runs. Column
water vapour was 3.2% better in the second runs and showed no clear change in the first; sea-level pressure showed
no clear change in either. The median gain over all 99 fields, however, was smaller in the second runs than the
1.43% by which a new seed alone moved the December recipe, and the second run with the variables hidden was level
with the December model itself (-0.04%; 6 fields better, 6 worse). Therefore hiding the four variables improves the
2-m fields it hides, in both training runs, but we have not shown that it improves the climate as a whole by more
than a change of seed does. Two training runs of each recipe can neither establish such a gain nor rule it out.

Training on to epoch 60 brought no clear gain in climate. Against its own epoch 40, the December recipe's second
run changed by +0.40% at epoch 60, with 3 fields better and none worse, and the run with the four surface variables
hidden by +1.17%, with none better and 4 worse. Between the two recipes at epoch 60 the median difference was -0.03%
(7 fields better, 5 worse), while 2-m temperature and 2-m humidity were still 8.5% and 13.4% better with the
variables hidden. Therefore the near-surface gain also held at epoch 60, and neither recipe's 30-year climate
improved with 20 more epochs. Epoch 60's effect on forecasts of unseen years is in
[Study 11](../../2026-12-17-long-stability/README.md).

One check has not been repeated. The recorded verdict in Table 4 rests on one number from the first training run, the
6-hour error of the mass group at 3.09% above the December model's. No 6-hour or 24-hour weather comparison of the
second training runs exists, so we do not know whether that small loss is a property of the recipe or of the seed.

A scorecard of daily weather extremes, computed for both training runs of both recipes, shows two
differences that repeat: with the four surface variables hidden the longest hot spell of the year is closer to
E3SM's, and the heaviest rain is further from it (Table 1 of
[the extremes page](../../2026-12-22_december_extremes/README.md#five-scorecards-added-2026-12-27)). No model is
ready for extremes by that scorecard's rule.

The current best model is still the December model at epoch 40, the first training run. Neither
second run replaces it: the December recipe's second run is not better than the first, and the gain from hiding the
four surface variables is established only for the 2-m fields.
