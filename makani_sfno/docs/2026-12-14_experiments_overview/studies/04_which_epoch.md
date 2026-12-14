# Study 4 — Which training epoch to keep once the lowest three Z3 levels are recomputed

[Back to the overview](../README.md)

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

**What we compared.** The same training run with the lowest three Z3 levels recomputed in rollouts, at epochs 15,
23, 32, 35, 36, 37, 43 and 56. Each is compared with **epoch 40** (the reference). Epoch 36 is also compared on the
alternative start dates.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +5.7% | 3 / 73 / 23 | 8 of 8 | +16% | +7% | +8% | +7% | -10% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 23 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.2% | 0 / 12 / 87 | 6 of 8 | +4% ~ | +4% | +3% | +2% ~ | +4% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 32 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +5.2% | 2 / 61 / 36 | 8 of 8 | +23% | +10% | +4% | +17% | -10% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 35 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.8% | 2 / 37 / 60 | 8 of 8 | +10% | +5% | +3% | +7% | +5% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.3% | 0 / 36 / 63 | 8 of 8 | +6% | +4% | +3% | +5% | -1% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 37 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.2% | 0 / 18 / 81 | 8 of 8 | +4% ~ | +1% ~ | +2% ~ | +3% ~ | +5% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +0.3% | 0 / 0 / 99 | 8 of 8 | -1% ~ | -0% ~ | +0% ~ | -1% ~ | +1% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +3.1% | 0 / 39 / 60 | 8 of 8 | +7% | +4% | +2% ~ | +8% | -6% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +2.1% | 0 / 27 / 72 | 8 of 8 | +8% | +4% | +2% ~ | +6% | -4% ~ |

![Study 4 comparison](../figures/s04_epoch_scan_comparison.png)

**Why we tried this.** Once the near-surface error was gone, the remaining differences between checkpoints became
visible. Our earlier choice of checkpoint had been made on 5-year simulations without the recomputation.

**What we found.**
- **Epoch 40 was the best checkpoint.** Every other epoch was worse on 12–73 fields, except epoch 43.
- **Epoch 43 was indistinguishable from epoch 40**: no field better or worse.
- The quality follows the learning-rate cycle. Checkpoints just after a restart (epoch 32) are worse; those near
  the end of a cycle (40, 43) are best.
- **Epoch 23 left the bounds in 2 of its 8 simulations.**
- On the alternative start dates, epoch 36 was again worse than epoch 40 on 27 fields, which confirmed the choice
  on new dates.

**What we kept.** Epoch 40.
