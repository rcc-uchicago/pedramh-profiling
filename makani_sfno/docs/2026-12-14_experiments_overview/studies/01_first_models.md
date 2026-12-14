# Study 1 — The first 30-year models: does the error keep growing, and which epoch is best?

[Back to the overview](../README.md)

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

**What we compared.** Our first model to be run for 30 years was **dry air fixed in training, all Z3 levels learned,
epoch 16**. We compared it with the same training run at three later checkpoints:
- **dry air fixed in training, all Z3 levels learned, epoch 36**;
- the same at **epoch 40**;
- the same at **epoch 43**.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, epoch 36 | Dry air fixed in training, all Z3 levels learned, epoch 16 | -6.8% | 67 / 5 / 27 | 8 of 8 | -21% | -7% | -5% | -22% | +27% |
| Dry air fixed in training, all Z3 levels learned, epoch 40 | Dry air fixed in training, all Z3 levels learned, epoch 16 | +1.6% | 24 / 37 / 38 | 8 of 8 | -9% | +2% | +3% | -9% | +20% |
| Dry air fixed in training, all Z3 levels learned, epoch 43 | Dry air fixed in training, all Z3 levels learned, epoch 16 | +3.3% | 28 / 48 / 23 | 8 of 8 | -14% | -3% | +4% | -15% | -3% ~ |

![Study 1 time series](../figures/s01_first_baseline_series.png)

![Study 1 comparison](../figures/s01_first_baseline_comparison.png)

**Why we tried this.** In November we made long stable simulations the goal: the longer a model stays stable, the
better. We needed to know whether these models drift away over decades or settle.

**What we found.**
- **All 32 simulations stayed stable for 30 years.** The error grows over the first five years and then levels off;
  it does not keep drifting (the time series).
- **The level it settles at is high.** Surface pressure ends 12–16 hPa away from the climate, and the height of
  level 12 is 77–98 m away.
- **Epoch 36 was the best of the four**: 67 fields better than epoch 16 and 5 worse, with surface pressure 21%
  better.
- **Epochs 40 and 43 were mixed** against epoch 16, with more fields worse than better.

**Why we did not stop here.** An error review found that about 93% of what remained wrong in these models was a
single pattern: surface pressure and the lowest Z3 levels. Those levels follow the terrain (level 17 sits about at
the ground), so they are hard for the network but easy to compute from physics. That led to study 2.
