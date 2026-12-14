# Study 7 — Should the Dry-Air Constraint Be Used During Training, or Only During Simulation?

[Back to the overview](../README.md)


## What We Compared

We compared models with the dry-air correction in simulation only against models with the dry-air constraint in
training, at the same epochs and all with the height fix in simulation:
- epoch 15 against epoch 15, and epoch 23 against epoch 23;
- the epoch-15 model with the correction in simulation only against the previous best model, on the alternative
  start dates.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air correction in simulation only, height fix in simulation, epoch 15 | Dry-air constraint in training, height fix in simulation, epoch 15 | +1.1% | 6 / 20 / 73 | 8 of 8 | -4% | +11% | +1% ~ | +2% ~ | -10% ~ |
| Dry-air correction in simulation only, height fix in simulation, epoch 23 | Dry-air constraint in training, height fix in simulation, epoch 23 | +0.4% | 12 / 15 / 72 | 8 of 8 | -1% ~ | +5% | +0% ~ | +1% ~ | -26% |
| Dry-air correction in simulation only, height fix in simulation, epoch 15 (alternative start dates) | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) (alternative start dates) | +6.9% | 4 / 60 / 35 | 8 of 8 | +11% | +19% | +8% | +8% | -22% |

**Table 1.** Each row compares a model with the dry-air correction in simulation only against the model in the
second column over the final decade, 2065–74. The median change is taken over all 99 fields. The counts give the
fields whose 95% confidence interval excludes zero, and `~` marks no clear change. Negative is better.

![Study 7 time series](../figures/s07_dry_air_series.png)

*Figure 1. The yearly error of four fields at epoch 15 with the dry-air constraint in training and with the
correction in simulation only.*

![Study 7 comparison](../figures/s07_dry_air_comparison.png)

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
