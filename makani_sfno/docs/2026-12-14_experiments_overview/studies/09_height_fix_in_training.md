# Study 9 — Does Building the Height Fix into Training, in a New Model Trained from Scratch, Beat Adding It Afterwards?

[Back to the overview](../README.md)


## What We Compared

We trained a new model from scratch for 40 epochs, the December model, with the dry-air correction in simulation only
and the height fix built into training. We compared it in three ways:
- at epoch 40, against the previous best model on the alternative start dates;
- at epoch 15, against the previous best model;
- at epoch 15, against the older model with the dry-air correction in simulation only and the height fix in
  simulation, also at epoch 15. That comparison isolates building the height fix into training instead of adding it
  afterwards.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| December model (new training run), epoch 40 (alternative start dates) | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) (alternative start dates) | -2.0% | 16 / 0 / 83 | 8 of 8 | -4% ~ | -0% ~ | -2% ~ | -2% ~ | -19% |
| December model (new training run), epoch 15 | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +6.3% | 5 / 67 / 27 | 8 of 8 | +13% | +7% | +8% | +7% | -52% |
| December model (new training run), epoch 15 | Dry-air correction in simulation only, height fix in simulation, epoch 15 | -0.7% | 21 / 8 / 70 | 8 of 8 | +2% ~ | -9% | -1% ~ | -3% ~ | -39% |

**Table 1.** Each row compares the December model with the model in the second column over the final decade,
2065–74. The median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval
excludes zero, and `~` marks no clear change. Negative is better.

![Study 9 time series](../figures/s10_retrain_z3_in_training_series.png)

*Figure 1. The yearly error of four fields for the previous best model and the December model at epoch 40.*

![Study 9 comparison](../figures/s10_retrain_z3_in_training_comparison.png)

*Figure 2. The median change across all 99 fields for each comparison in Table 1.*

## Why We Tried This

By late November we were correcting, at simulation time, a model that had been trained to predict heights we then
threw away. A new training run from scratch cost about the same as another round of tests on old models. It let the
height fix enter training, so that the network spends nothing on those three heights. It also let us use the
dry-air correction in simulation only, which had helped the stratosphere in study 7.

## What We Found

At epoch 40 the December model was the first to beat the previous best model with no field getting clearly worse. As
Table 1 shows, 16 fields were better, none were worse, and the median change was −2.0%. It also passed every test
we had set in advance, including stability and the stratospheric oscillation (gates `R0`–`R4` and `RS` in
[`readout.txt`](../../2026-12-14_ez_mask_readout/readout/readout.txt)). Therefore the December model replaced the
previous best.

At epoch 15 it was worse than the previous best model (+6.3%), as early checkpoints always were (study 4).

Against the older epoch-15 model with the same dry-air treatment, building the height fix into training was better
on 21 fields and worse on 8, and 2-m temperature improved by 8.9%. Therefore building the height fix into training
helped beyond adding it afterwards.

## What We Kept

The December model is the current best model, and study 10 builds on it. A second training run of the same recipe
with a new random seed has since been tested (added 2026-12-27; study 10, Table 6). At epoch 40 it was 1.43% further
from the climate than the December model, with no field better and 20 worse, and training it on to epoch 60 did not
clearly change its 30-year climate (+0.40%; 3 fields better, none worse). Therefore the December model stays the
first training run at epoch 40.
