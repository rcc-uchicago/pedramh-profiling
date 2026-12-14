# Study 4 — With the Height Fix On, Which Training Checkpoint Gives the Best Climate?

[Back to the overview](../README.md)


## What We Compared

We compared eight checkpoints of the November run, all simulated with the height fix, against epoch 40: epochs 15,
23, 32, 35, 36, 37, 43 and 56. We also compared epoch 36 with epoch 40 on the alternative start dates.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, height fix in simulation, epoch 15 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +5.7% | 3 / 73 / 23 | 8 of 8 | +16% | +7% | +8% | +7% | -10% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 23 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +2.2% | 0 / 12 / 87 | 6 of 8 | +4% ~ | +4% | +3% | +2% ~ | +4% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 32 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +5.2% | 2 / 61 / 36 | 8 of 8 | +23% | +10% | +4% | +17% | -10% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 35 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +2.8% | 2 / 37 / 60 | 8 of 8 | +10% | +5% | +3% | +7% | +5% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +2.3% | 0 / 36 / 63 | 8 of 8 | +6% | +4% | +3% | +5% | -1% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 37 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +2.2% | 0 / 18 / 81 | 8 of 8 | +4% ~ | +1% ~ | +2% ~ | +3% ~ | +5% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 43 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +0.3% | 0 / 0 / 99 | 8 of 8 | -1% ~ | -0% ~ | +0% ~ | -1% ~ | +1% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 56 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +3.1% | 0 / 39 / 60 | 8 of 8 | +7% | +4% | +2% ~ | +8% | -6% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 36 (alternative start dates) | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) (alternative start dates) | +2.1% | 0 / 27 / 72 | 8 of 8 | +8% | +4% | +2% ~ | +6% | -4% ~ |

**Table 1.** Each row compares a checkpoint with epoch 40 over the final decade, 2065–74. The median change is taken
over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero, and `~` marks no clear
change. Negative is better.

![Study 4 comparison](../figures/s04_epoch_scan_comparison.png)

*Figure 1. The median change across all 99 fields for each checkpoint against epoch 40.*

## Why We Tried This

Once the height fix had removed the large near-surface error, the smaller differences between checkpoints became
visible. Our earlier choice of checkpoint had been made on 5-year simulations without the height fix, so we needed to
choose again.

## What We Found

Epoch 40 was the best checkpoint. As Table 1 shows, every other epoch was worse on between 12 and 73 fields, except
epoch 43, which was indistinguishable from epoch 40, with no field clearly better or worse. Therefore we used
epoch 40.

The quality of a checkpoint followed the learning-rate cycle. Checkpoints just after a restart, such as epoch 32,
were worse, and those near the end of a cycle, epochs 40 and 43, were best. Epoch 23 also left the bounds in 2 of its
8 simulations. Therefore where a checkpoint falls in the cycle matters more than how long the model has trained.

The choice held on the alternative start dates, where epoch 36 was again worse than epoch 40 on 27 fields.

## What We Kept

We kept epoch 40.
