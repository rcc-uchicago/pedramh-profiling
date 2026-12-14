# Study 10 — Can the Model Do Without Some Surface or Radiation Inputs?

[Back to the overview](../README.md)

## The Question

At every 6-hour step the model takes the current state of all 98 atmospheric fields as input and predicts the next
state. Its own forecast of each field is then fed back in as an input to the following step. Some of these fields
can largely be worked out from the others: 2-m temperature, for example, follows closely from the temperature of the
lowest model level. The question is whether the model needs such fields as inputs at all, or only needs to predict
them.

There is a reason to hope it does not. Every field fed back in carries the model's own forecast mistakes into the next
step. A field that is only predicted, and never fed back, cannot pass its mistakes on.

## How We Chose These Fields

Before training any new model, we tested the existing model, the previous best at epoch 40, without retraining it.
For each candidate input we asked three questions, each over 5-day forecasts from 16 start dates in 2044:

1. **How much does the model rely on this input?** We changed only that input slightly, replacing it with its value
   6 hours earlier, and measured how much the rest of the forecast changed. We compare that with the same test on
   ordinary fields, so 1× means the model relies on it about as much as on a typical temperature or wind level.
2. **How much worse is the forecast without it?** At every step we replaced that input with its value on the same
   date one year earlier, so it carried no information about the current weather. We then measured how much the
   24-hour forecast error of the main fields (surface pressure, temperature, winds, humidity) grew.
3. **Do its mistakes spread to other fields?** At every step we gave the model the *true* value of that field instead
   of its own forecast. If the 5-day forecast of the other fields then improves, the model's mistakes in this field
   were making the other fields worse.

| field | variable | how much the model relies on it | forecast error without it (24 h) | do its mistakes spread? | what this suggested |
|---|---|---|---|---|---|
| net solar flux, model top and top of atmosphere | `FSNT`, `FSNTOA` | heavily: about 12× a typical field | +12% | no | keep as inputs: they are the model's only information about clouds |
| column water vapour | `TMQ` | about 1.4× a typical field | **+42%** | **yes: 5-day error 5% lower when given the truth** | unclear: costly to remove, but its mistakes spread |
| sea-level pressure | `PSL` | about 2.5× a typical field | **+97%** | **yes: 5-day error 5% lower when given the truth** | unclear: costly to remove, but its mistakes spread |
| 2-m temperature | `TREFHT` | about 1.2× a typical field | +3% | no | unclear |
| 2-m relative humidity | `RHREFHT` | about 1.5× a typical field | +5% | no | unclear |
| 10-m wind speed | `U10` | very little: about 0.4× | +2% | no | could probably be removed (not yet tried) |

This test cannot settle the question on its own. It removes an input from a model that was trained *with* it. A
model trained *without* the input from the start can learn to get the same information from other fields. So we
trained two new models from scratch:
- one with the two fluxes hidden, which the original design wanted as outputs only;
- one with the four surface variables hidden, which you added on 12-04.

The groups were kept apart so that a bad result could be traced to one of them.

The tests' plans, scripts and full results are in [`../probes/`](../probes/).

## The Two Models

The model has eight surface variables: single-level fields with one value per grid point, rather than one per level.
The first new model hides four of them from the inputs, and the second hides the two solar fluxes:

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

Apart from that, both are copies of the December model (study 9): dry-air correction in simulation only, height fix
built into training, 40 epochs from scratch. All 90 variables on the 18 levels and the 7 prescribed fields stay inputs
in both.

"Hidden" means the input is replaced by that variable's long-term average at each grid point. It then tells the model
nothing about the current weather. The model still has to forecast the hidden variables, and they still count in the
loss. Each model is compared with the December model at the same epoch and on the same start dates.

## Results

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| December model, four surface variables hidden, epoch 40 (alternative start dates) | December model (new training run), epoch 40 (alternative start dates) | -1.8% | 22 / 6 / 71 | 8 of 8 | -1% ~ | -12% | -1% ~ | -5% | +32% |
| December model, two solar-flux variables hidden, epoch 40 (alternative start dates) | December model (new training run), epoch 40 (alternative start dates) | +2.7% | 1 / 36 / 62 | 8 of 8 | +5% | -1% ~ | +1% | -1% ~ | -5% ~ |
| December model, four surface variables hidden, epoch 15 | December model (new training run), epoch 15 | -3.2% | 46 / 7 / 46 | 8 of 8 | -5% | -15% | -5% | -4% | +102% |
| December model, two solar-flux variables hidden, epoch 15 | December model (new training run), epoch 15 | -0.0% | 3 / 15 / 81 | 8 of 8 | +3% ~ | +2% ~ | -1% ~ | -0% ~ | +57% |

![Hidden inputs, 30-year time series](../figures/s11_hidden_inputs_series.png)

![Hidden inputs comparison](../figures/s11_hidden_inputs_comparison.png)

### Hiding the Four Surface Variables Gave a Better 30-Year Climate at Both Epochs

- The median field improved by 1.8% at epoch 40 and by 3.2% at epoch 15.
- The biggest improvements were in the hidden fields themselves: 2-m temperature and 2-m humidity were 12–16% better,
  from the first year on. Without these fields as inputs, the model forecast them better than when it was given them.
- Against the previous best model, it is the best model we have: 42 fields better and 1 worse.
- What got worse was mostly wind and temperature high in the atmosphere. As the overview page explains, our 30-year
  score cannot tell whether those differences are good or bad.

### Hiding the Two Solar-Flux Variables Gained Nothing

The model forecast the fluxes just as well without them as inputs,
but 36 other fields got worse at epoch 40.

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
| **verdict** | **not better** (missed by 0.09 percentage points) | **worse** |

We keep the rule as written. Second training runs are queued for the December model and for the model with the
four surface variables hidden, each 60 epochs with a new random seed. They will show whether the 30-year improvement and the small 6-hour loss
are real.

### What the Test Predicted, and What Happened

| | what the test on the existing model suggested | what happened in the model trained without the four surface variables |
|---|---|---|
| short-range forecast | much worse: +42% without water vapour (`TMQ`), +97% without sea-level pressure (`PSL`), 24-hour error of the main fields | only slightly worse: the mass group was 3.09% worse at 6 hours and 0.5% worse at 24 hours |
| the other fields | water vapour's and sea-level pressure's mistakes were spreading to them | 30-year climate better on 22 fields at epoch 40 and 46 at epoch 15, with few worse |
| the hidden fields themselves | (not tested) | forecast better over 30 years: 2-m temperature and 2-m humidity 12–16% better, sea-level pressure and water vapour 9–13% better at epoch 15 |

The test overstated the short-range cost. It removed inputs from a model that had been trained to depend on them,
while the retrained model learned to get the same information from the other fields. It was right that these fields'
mistakes were spreading: without them as inputs, the 30-year climate improved.

The four surface variables were hidden together, so this does not tell us which of them produced the gain.

More detail on this study is in
[`../../2026-12-14_ez_mask_readout/`](../../2026-12-14_ez_mask_readout/2026-12-14_ez_mask_readout.md).
