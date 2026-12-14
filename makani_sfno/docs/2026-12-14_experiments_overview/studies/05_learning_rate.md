# Study 5 — Does a Different Learning-Rate Schedule After Epoch 36 Help?

[Back to the overview](../README.md)


## What We Compared

Starting from the epoch-36 checkpoint of the run with the dry-air constraint in training, we trained on under three
schedules and simulated each result with the height fix:
- the same cosine schedule again, to epoch 43, as a repeat;
- a constant high learning rate of 5.5 × 10⁻⁴, to epochs 43 and 56;
- a constant low learning rate of 10⁻⁴, to epochs 43 and 56.

We compared each with the original run at the same epoch.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, height fix in simulation, epoch 43, epochs 36-43 trained again | Dry-air constraint in training, height fix in simulation, epoch 43 | +0.8% | 1 / 0 / 98 | 8 of 8 | +3% ~ | +0% ~ | +1% ~ | +2% ~ | +2% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 43, constant high learning rate after epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 43 | +1.0% | 1 / 5 / 93 | 8 of 8 | +3% ~ | +1% ~ | +2% ~ | +2% ~ | -7% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 43, constant low learning rate after epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 43 | +1.3% | 0 / 0 / 99 | 8 of 8 | +2% ~ | +1% ~ | -1% ~ | +3% ~ | +4% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 56, constant high learning rate after epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 56 | -0.9% | 17 / 2 / 80 | 8 of 8 | -2% ~ | -3% | +1% ~ | -5% | +3% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 56, constant low learning rate after epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 56 | -1.2% | 38 / 3 / 58 | 8 of 8 | -5% | -4% | -0% ~ | -7% | +7% ~ |

**Table 1.** Each row compares a schedule with the original run at the same epoch over the final decade, 2065–74.
The median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero,
and `~` marks no clear change. Negative is better.

![Study 5 comparison](../figures/s05_lr_schedule_comparison.png)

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
