# Study 8 — Giving some fields more weight in the loss

[Back to the overview](../README.md)

## What a loss weight is, and why we looked at it

During training the network predicts all 99 fields 6 hours ahead. Its error on each field is squared and added up
into one number, the loss, which training then reduces. A field's **weight** is how much its error counts in that
sum. Normally every field has the same weight, 1/99.

Equal weights do not mean equal attention. Each field is first scaled by its natural range across the whole globe,
and that range can be dominated by things that never change. Surface pressure is the extreme case: its range is set
mostly by the mountains (low pressure on high ground), so its 6-hour changes look tiny after scaling. The same
happens to the terrain-following Z3 levels. As a result, with equal weights the loss is split very unevenly:

| field group | share of the training loss with equal weights |
|---|---|
| east-west and north-south wind (36 fields) | 42.1% |
| relative humidity (18 fields) | 37.7% |
| precipitation (1 field) | 10.8% |
| temperature (18 fields) | 3.9% |
| geopotential height, all 18 levels | 0.19% |
| surface pressure (1 field) | **0.0095%** |

(From the 12-01 weighting review, [`../../2026-12-01_channel_weighting/SYNTHESIS.md`](../../2026-12-01_channel_weighting/SYNTHESIS.md).
These are group totals; a breakdown for each single field was not computed.)

Surface pressure was our worst 30-year error at the time. So the question was whether giving slowly changing fields
like surface pressure more weight would help.

## The weighting schemes we tried

| scheme | who gets more weight | how it was tested |
|---|---|---|
| **Slow-field weights** | Each field is weighted by how slowly it changes in 6 hours relative to its natural range, so surface pressure and the geopotential heights get much more weight. Capped so no single field dominates. Humidity, precipitation and the radiation fluxes get much less. | A full training run from scratch, simulated at epoch 16 with and without the Z3 recomputation |
| **Half equal, half slow-field** | A 50/50 mix: every field keeps at least half its equal weight. | 2-epoch fine-tune of the epoch-40 model |
| **Slow-field, with a 1% floor** | Slow-field weights, but no field drops below 1% of its equal weight. | 2-epoch fine-tune |
| **The ACE2 emulator's weights, as published** | Slow-field weights on the core fields (surface pressure, temperature, winds, humidity). Every other field (water vapour, precipitation, fluxes, Z3, ...) is cut to about 2% of its equal weight. Temperature then takes 42% of the loss and surface pressure 36%. | 2-epoch fine-tune |
| **The ACE2 emulator's weights, core fields only** | The same emphasis within the core fields, but every other field keeps its equal weight. Temperature then takes 32% of the loss, surface pressure 27% and Z3 16%. | 2-epoch fine-tune |

All four fine-tunes start from the epoch-40 model, train 2 more epochs at a constant low learning rate with the
lowest three Z3 levels recomputed in training, and are compared with a fifth fine-tune that uses **equal weights**.
That control shows what the fine-tune alone does. ACE2 is the climate emulator from the Allen Institute, which
weights its loss this way.

## Results

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, slow-field loss weights, epoch 16 | Dry air fixed in training, all Z3 levels learned, epoch 16 | +1228.3% | 0 / 99 / 0 | 0 of 8 | +1670% | +1673% | +848% | +1671% | +451% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, slow-field loss weights, epoch 16 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | -4.5% | 49 / 3 / 47 | 8 of 8 | -25% | -8% | -2% ~ | -8% | -32% |

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +1.4% | 0 / 3 / 96 | 8 of 8 | +1% ~ | -0% ~ | +1% ~ | +1% ~ | +10% ~ |
| Epoch-40 model fine-tuned 2 more epochs, loss weights half equal and half slow-field | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +1.1% | 0 / 0 / 99 | 8 of 8 | -2% ~ | +0% ~ | -0% ~ | +2% ~ | -1% ~ |
| Epoch-40 model fine-tuned 2 more epochs, slow-field loss weights | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +0.1% | 11 / 1 / 87 | 7 of 8 | -6% | -2% ~ | -0% ~ | -1% ~ | -6% ~ |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's loss weights as published | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +0.8% | 3 / 21 / 75 | 8 of 8 | -6% | +6% | +3% | +4% ~ | -8% |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's weights on core state fields only | Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | +0.6% | 4 / 9 / 86 | 8 of 8 | -6% | -0% ~ | +0% ~ | +1% ~ | -1% ~ |

The slow-field run from scratch, without the Z3 recomputation, against the equal-weight model:

![Slow-field weights, 30-year time series](../figures/s08_slow_weights_series.png)

![Slow-field weights from scratch](../figures/s08_slow_weights_comparison.png)

![Weighting fine-tunes](../figures/s09_weight_finetunes_comparison.png)

**What we found.**
- **Slow-field weights from scratch: unstable.** Training blew up at the first learning-rate restart (epoch 24),
  three times out of three. Simulated without the Z3 recomputation, its epoch-16 model ran away in all 8 simulations,
  10–15 years in, with 2-m temperature ending almost 18 K from the climate (the time series above).
- **With the Z3 recomputation the same model was stable and better on 49 fields** (surface pressure −25%). But the
  net solar flux got 56% worse: the scheme starves the radiation and moisture fields of weight.
- **The fine-tunes changed little.**
  - The equal-weight control itself moved 3 fields.
  - Half-and-half produced no clear change at all.
  - The 1% floor improved surface pressure 6% but left the bounds in 1 of 8 simulations.
  - ACE2's published weights made 21 fields worse (2-m temperature +6%).
  - ACE2's weights on core fields only made 9 worse and 4 better.

## Why we tried this, and why we stopped

We tried it because surface pressure carried almost no weight, and it was the field with the largest long-run
error. By the time the fine-tunes ran, the Z3 recomputation (study 2) had already removed about 90% of that error,
so there was much less left to gain.

We stopped for three reasons:
1. Training from scratch with strong slow-field weights is unstable.
2. Every scheme that helped surface pressure hurt something else, usually radiation or 2-m temperature. Our goal is
   better statistics for every field, with no trades.
3. No scheme beat equal weights by more than the run-to-run noise (study 6).
