# Study 5 — Changing the learning-rate schedule after epoch 36

[Back to the overview](../README.md)

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

**What we compared.** Starting from the epoch-36 checkpoint of the run with dry air fixed in training, we trained on
under three schedules. All of them were then simulated with the lowest three Z3 levels recomputed in rollouts.
The schedules were:
- **the same cosine schedule again** (a repeat, to epoch 43);
- **a constant high learning rate** (5.5 × 10⁻⁴), to epochs 43 and 56;
- **a constant low learning rate** (10⁻⁴), to epochs 43 and 56.

Each is compared with the original run at the same epoch.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, epochs 36-43 retrained (repeat) | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +0.8% | 1 / 0 / 98 | 8 of 8 | +3% ~ | +0% ~ | +1% ~ | +2% ~ | +2% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant high learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +1.0% | 1 / 5 / 93 | 8 of 8 | +3% ~ | +1% ~ | +2% ~ | +2% ~ | -7% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant low learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +1.3% | 0 / 0 / 99 | 8 of 8 | +2% ~ | +1% ~ | -1% ~ | +3% ~ | +4% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant high learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | -0.9% | 17 / 2 / 80 | 8 of 8 | -2% ~ | -3% | +1% ~ | -5% | +3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant low learning rate after epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | -1.2% | 38 / 3 / 58 | 8 of 8 | -5% | -4% | -0% ~ | -7% | +7% ~ |

![Study 5 comparison](../figures/s05_lr_schedule_comparison.png)

**Why we tried this.** Study 4 showed that quality follows the learning-rate cycle. A constant learning rate might
avoid the bad stretches after each restart.

**What we found.**
- At epoch 43, neither constant schedule differed clearly from the original.
- At epoch 56 both constant schedules beat the original epoch 56 (17 and 38 fields better). But the original epoch
  56 is itself worse than epoch 40, and the overview shows that none of these models beats epoch 40.

**Why we stopped.** No schedule produced a model better than the one we already had.
