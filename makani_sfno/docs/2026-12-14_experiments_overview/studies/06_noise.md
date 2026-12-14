# Study 6 — How large is run-to-run noise? Second training runs and repeated training

[Back to the overview](../README.md)

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

**What we compared.**
- **Second training runs:** an independent second run of the same recipe, against the original, at epochs 16 and 36
  simulated without the Z3 recomputation, and at epoch 36 simulated with it.
- **Repeated training:** the epoch 36–43 stretch trained again from the same epoch-36 checkpoint, then simulated
  with and without the Z3 recomputation.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, epoch 16, second training run | Dry air fixed in training, all Z3 levels learned, epoch 16 | +5.2% | 20 / 62 / 17 | 8 of 8 | -16% | -7% | +14% | -19% | -3% ~ |
| Dry air fixed in training, all Z3 levels learned, epoch 36, second training run | Dry air fixed in training, all Z3 levels learned, epoch 36 | +12.0% | 16 / 74 / 9 | 8 of 8 | -1% | +2% ~ | +22% | -6% | -39% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36, second training run | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | +0.6% | 8 / 15 / 76 | 8 of 8 | +7% | +3% ~ | -0% ~ | -1% ~ | -29% |
| Dry air fixed in training, all Z3 levels learned, epoch 43, epochs 36-43 retrained (repeat) | Dry air fixed in training, all Z3 levels learned, epoch 43 | +4.5% | 0 / 53 / 46 | 8 of 8 | +4% | +5% | +3% | +4% | +9% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, epochs 36-43 retrained (repeat) | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | +0.8% | 1 / 0 / 98 | 8 of 8 | +3% ~ | +0% ~ | +1% ~ | +2% ~ | +2% ~ |

![Study 6 comparison](../figures/s06_noise_comparison.png)

**Why we tried this.** To tell a real improvement from luck, we needed to know how much two runs of the same recipe
differ.

**What we found.**
- **Without the Z3 recomputation the noise is large.** A second training run differs on 82–90 of the 99 fields
  (median +5% and +12%), and even repeating seven epochs of training makes 53 fields worse.
- **With the recomputation the models become far more reproducible.** The second run at epoch 36 differs on only
  23 fields (median +0.6%), and the repeated training changes just 1 field.
- **The exception is the stratospheric wind**, which still differs by about 29% between runs.

**What we kept.** This set the noise margin used by every later decision. It is also a second argument for the Z3
recomputation: it makes results repeatable.
