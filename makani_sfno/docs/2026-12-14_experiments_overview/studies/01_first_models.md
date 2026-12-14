# Study 1 — How Good Were Our First 30-Year Simulations, and Which Checkpoint Was Best?

[Back to the overview](../README.md)


## What We Compared

We compared four checkpoints of the same November training run: dry-air constraint in training and no height fix,
at epochs 16, 36, 40 and 43. Epoch 16 was our first model to be run for 30 years, so we used it as the baseline and
compared the other three against it.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, no height fix, epoch 36 | Dry-air constraint in training, no height fix, epoch 16 | -6.8% | 67 / 5 / 27 | 8 of 8 | -21% | -7% | -5% | -22% | +27% |
| Dry-air constraint in training, no height fix, epoch 40 | Dry-air constraint in training, no height fix, epoch 16 | +1.6% | 24 / 37 / 38 | 8 of 8 | -9% | +2% | +3% | -9% | +20% |
| Dry-air constraint in training, no height fix, epoch 43 | Dry-air constraint in training, no height fix, epoch 16 | +3.3% | 28 / 48 / 23 | 8 of 8 | -14% | -3% | +4% | -15% | -3% ~ |

**Table 1.** Each row compares a model with the model in the second column over the final decade, 2065–74. The
median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero,
and `~` marks no clear change. Negative is better.

![Study 1 time series](../figures/s01_first_baseline_series.png)

*Figure 1. The error of each year's average map against the 2015–2044 climate for four fields. The line is the
median of the 8 simulations and the band their range; the grey area is the final decade used in Table 1.*

![Study 1 comparison](../figures/s01_first_baseline_comparison.png)

*Figure 2. The median change across all 99 fields for each comparison in Table 1.*

## Why We Tried This

In November we made long, stable simulations the goal of the project: the longer a model stays stable, the better
it is. Before improving anything we needed to know how these models behave over decades, whether they drift away
from the climate or settle.

## What We Found

All 32 simulations stayed stable for 30 years. As Figure 1 shows, the error grew over the first five years and then
levelled off rather than drifting. Therefore the first models did not break down over long runs.

The level they settled at was high, however. Surface pressure ended 12–16 hPa away from the climate, and the height
of level 12 ended 77–98 m away. Therefore stability alone was not enough: the models were stable but wrong in a
persistent way.

Epoch 36 was the best of the four checkpoints. As Table 1 shows, it was better than epoch 16 on 67 fields and worse
on 5, and its surface-pressure error was 21% lower. Epochs 40 and 43 were mixed against epoch 16, with more fields
worse than better. Therefore, without the height fix, more training did not reliably give a better climate.

## Why We Did Not Stop Here

An error review found that about 93% of what remained wrong in these models was a single pattern: surface pressure
together with the heights of the lowest levels. Those levels follow the terrain, and level 17 sits almost on the
ground, so their heights are hard for the network to predict but easy to compute from physics. That led us to
study 2.
