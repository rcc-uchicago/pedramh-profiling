# Study 10 — Hiding some surface or flux fields from the network's inputs

[Back to the overview](../README.md)

## The question

Does the network need to *read* every field it predicts? If it can work some fields out from the rest of the
atmosphere, those fields could become outputs only. That would remove a path by which the network's own mistakes
feed back into the next step.

## The two models

Both are copies of the December retrain (study 9): dry air corrected in rollouts, lowest three Z3 levels recomputed
in training and rollouts, 40 epochs from scratch. Each differs in one thing:

| model | inputs the network cannot read | the 2 or 4 hidden fields are still… |
|---|---|---|
| **Surface inputs hidden** | 2-m temperature, 2-m humidity, sea-level pressure, column water vapour | predicted, and counted in the loss |
| **Flux inputs hidden** | net solar flux at the model top and at the top of the atmosphere | predicted, and counted in the loss |

"Hidden" means the input is replaced by that field's long-term average at each grid point, so it carries no
information about the current weather. Each model is compared with the plain retrain at the same epoch and on the
same start dates.

## Results

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 40 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | -1.8% | 22 / 6 / 71 | 8 of 8 | -1% ~ | -12% | -1% ~ | -5% | +32% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 40 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | +2.7% | 1 / 36 / 62 | 8 of 8 | +5% | -1% ~ | +1% | -1% ~ | -5% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 15 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | -3.2% | 46 / 7 / 46 | 8 of 8 | -5% | -15% | -5% | -4% | +102% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 15 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | -0.0% | 3 / 15 / 81 | 8 of 8 | +3% ~ | +2% ~ | -1% ~ | -0% ~ | +57% |

![Hidden inputs, 30-year time series](../figures/s11_hidden_inputs_series.png)

![Hidden inputs comparison](../figures/s11_hidden_inputs_comparison.png)

**Surface inputs hidden had a better 30-year climate at both epochs.**
- The median field improved 1.8% at epoch 40 and 3.2% at epoch 15.
- The fields it can no longer read improved most: 2-m temperature and 2-m humidity were 12–16% better, from the
  first year on. Not reading them made the model predict them better.
- Against the previous best model it is the best model we have: 42 fields better, 1 worse.
- What got worse was mainly upper-level wind and temperature. As explained on the overview page, this score cannot
  tell whether that is worse.

**Flux inputs hidden gained nothing.** The model predicts the two fluxes just as well without reading them, but 36
other fields got worse at epoch 40.

## Why the formal verdict says "not better"

The rule written before the runs calls a model better only if two things hold. First, its overall 30-year error is
lower by more than the run-to-run noise. Second, nothing else gets worse, which includes keeping short-range weather
within 3% of the plain retrain for every group of fields.

| condition | surface inputs hidden | flux inputs hidden |
|---|---|---|
| 30-year error lower by more than the noise | yes | no |
| no group of fields worse | yes | no |
| stratospheric oscillation kept | yes | no |
| surface pressure no more than 5% worse | yes | yes |
| 6- and 24-hour weather within 3% for every group | **no: mass fields at 6 h are 3.09% worse** | yes |
| **verdict** | **not better** (missed by 0.09 percentage points) | **worse** |

The rule stays as written. Two second training runs are queued, of the plain retrain and of the surface-hidden model,
each 60 epochs with a different seed. They will show whether the 30-year gain and the small 6-hour loss are real.

## How we chose these fields

Before training, we ran two short tests on the existing epoch-40 model, without retraining it. Each asked three
things about a candidate input:
- **Does the model read it?** How much the forecast moves when that input is changed.
- **What does losing it cost?** The forecast error over 24 hours when the input is replaced by the same date one year
  earlier.
- **Do its own errors leak?** Whether giving the model the true value, instead of its own prediction, improves the
  rest of the forecast at 5 days.

| field | does the model read it? | cost of losing it | its errors leak into the rest? | what the test suggested |
|---|---|---|---|---|
| the two net solar fluxes | heavily (about 12× a typical field) | costly (+12%) | no | keep as inputs; they are the model's only view of clouds |
| column water vapour | yes | costly (+42%) | **yes** | unclear: costly to lose, but an error path |
| sea-level pressure | yes | costly (+97%) | **yes** | unclear: costly to lose, but an error path |
| 2-m temperature | yes | moderate (+3%) | no | unclear |
| 2-m humidity | yes | moderate (+5%) | no | unclear |
| 10-m wind speed | barely | cheap (+2%) | no | candidate to drop (not yet tested) |

The untrained test could not answer the question: a model that never reads a field can learn to rely on others. So
we trained two models from scratch. The fluxes were the original design's candidates, and the four surface fields
were your addition on 12-04. The groups were kept apart so that a bad result could be traced to one of them.

The surface result fits the "error path" reading. Water vapour and sea-level pressure looked expensive to remove, yet
the model trained without them was better over 30 years.

The tests' plans, scripts and full results are in [`../probes/`](../probes/). More detail on this study is in
[`../../2026-12-14_ez_mask_readout/`](../../2026-12-14_ez_mask_readout/2026-12-14_ez_mask_readout.md).
