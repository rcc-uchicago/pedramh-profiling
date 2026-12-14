# Study 7 — Should the Dry-Air Constraint Be Used During Training, or Only During Simulation?

[Back to the overview](../README.md)


## What We Compared

- **Dry-air correction in simulation only, height fix in simulation** at epochs 15 and 23, each against
  **dry-air constraint in training, height fix in simulation** at the same epoch;
- the epoch-15 model with the dry-air correction in simulation only against the reference on the alternative start dates.

## Results

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air correction in simulation only, height fix in simulation, epoch 15 | Dry-air constraint in training, height fix in simulation, epoch 15 | +1.1% | 6 / 20 / 73 | 8 of 8 | -4% | +11% | +1% ~ | +2% ~ | -10% ~ |
| Dry-air correction in simulation only, height fix in simulation, epoch 23 | Dry-air constraint in training, height fix in simulation, epoch 23 | +0.4% | 12 / 15 / 72 | 8 of 8 | -1% ~ | +5% | +0% ~ | +1% ~ | -26% |
| Dry-air correction in simulation only, height fix in simulation, epoch 15 (alternative start dates) | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) (alternative start dates) | +6.9% | 4 / 60 / 35 | 8 of 8 | +11% | +19% | +8% | +8% | -22% |

![Study 7 time series](../figures/s07_dry_air_series.png)

![Study 7 comparison](../figures/s07_dry_air_comparison.png)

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
train a new model from scratch (study 9). The dry-air correction in simulation only was kept because it costs nothing elsewhere and
helps the stratosphere. On 1 December we also decided that the accuracy of the stratospheric oscillation should not
drive training decisions.
