# Study 6 — How Much Do Results Change If We Simply Train Again?

[Back to the overview](../README.md)


## What We Compared

We made two kinds of comparison:
- **A second training run:** an independent second run of the same recipe against the original, at epochs 16 and 36
  simulated without the height fix, and at epoch 36 simulated with it.
- **Repeated training:** the stretch from epoch 36 to 43 trained again from the same epoch-36 checkpoint, then
  simulated with and without the height fix.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, no height fix, epoch 16, second training run | Dry-air constraint in training, no height fix, epoch 16 | +5.2% | 20 / 62 / 17 | 8 of 8 | -16% | -7% | +14% | -19% | -3% ~ |
| Dry-air constraint in training, no height fix, epoch 36, second training run | Dry-air constraint in training, no height fix, epoch 36 | +12.0% | 16 / 74 / 9 | 8 of 8 | -1% | +2% ~ | +22% | -6% | -39% |
| Dry-air constraint in training, height fix in simulation, epoch 36, second training run | Dry-air constraint in training, height fix in simulation, epoch 36 | +0.6% | 8 / 15 / 76 | 8 of 8 | +7% | +3% ~ | -0% ~ | -1% ~ | -29% |
| Dry-air constraint in training, no height fix, epoch 43, epochs 36-43 trained again | Dry-air constraint in training, no height fix, epoch 43 | +4.5% | 0 / 53 / 46 | 8 of 8 | +4% | +5% | +3% | +4% | +9% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 43, epochs 36-43 trained again | Dry-air constraint in training, height fix in simulation, epoch 43 | +0.8% | 1 / 0 / 98 | 8 of 8 | +3% ~ | +0% ~ | +1% ~ | +2% ~ | +2% ~ |

**Table 1.** Each row compares a repeat with the original over the final decade, 2065–74. The median change is taken
over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero, and `~` marks no clear
change. Negative is better.

![Study 6 comparison](../figures/s06_noise_comparison.png)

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
