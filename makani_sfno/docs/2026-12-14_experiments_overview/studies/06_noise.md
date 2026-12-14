# Study 6 — How Much Do Results Change If We Simply Train Again?

[Back to the overview](../README.md)


## What We Compared

- **Second training runs:** an independent second run of the same recipe, against the original, at epochs 16 and 36
  simulated without the height fix, and at epoch 36 simulated with it.
- **Repeated training:** the epoch 36–43 stretch trained again from the same epoch-36 checkpoint, then simulated
  with and without the height fix.

## Results

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, no height fix, epoch 16, second training run | Dry-air constraint in training, no height fix, epoch 16 | +5.2% | 20 / 62 / 17 | 8 of 8 | -16% | -7% | +14% | -19% | -3% ~ |
| Dry-air constraint in training, no height fix, epoch 36, second training run | Dry-air constraint in training, no height fix, epoch 36 | +12.0% | 16 / 74 / 9 | 8 of 8 | -1% | +2% ~ | +22% | -6% | -39% |
| Dry-air constraint in training, height fix in simulation, epoch 36, second training run | Dry-air constraint in training, height fix in simulation, epoch 36 | +0.6% | 8 / 15 / 76 | 8 of 8 | +7% | +3% ~ | -0% ~ | -1% ~ | -29% |
| Dry-air constraint in training, no height fix, epoch 43, epochs 36-43 trained again | Dry-air constraint in training, no height fix, epoch 43 | +4.5% | 0 / 53 / 46 | 8 of 8 | +4% | +5% | +3% | +4% | +9% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 43, epochs 36-43 trained again | Dry-air constraint in training, height fix in simulation, epoch 43 | +0.8% | 1 / 0 / 98 | 8 of 8 | +3% ~ | +0% ~ | +1% ~ | +2% ~ | +2% ~ |

![Study 6 comparison](../figures/s06_noise_comparison.png)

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
