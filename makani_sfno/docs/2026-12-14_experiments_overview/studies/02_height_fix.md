# Study 2 — Does the Height Fix Help? Computing the Three Lowest Levels' Heights from Temperature Instead of Predicting Them

[Back to the overview](../README.md)


## What We Compared

We compared each model with the height fix in simulation against the same model without it. The only difference in
each pair is that, in the first model, the three lowest heights are computed from temperature at every step instead
of taken from the network. We made five such comparisons:
- dry-air constraint in training at epochs 36, 40 and 43, each with and without the height fix;
- the epoch-40 pair again on the alternative start dates;
- dry-air correction in simulation only, epoch 15, with and without the height fix.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, height fix in simulation, epoch 36 | Dry-air constraint in training, no height fix, epoch 36 | -4.9% | 53 / 1 / 45 | 8 of 8 | -90% | -53% | -7% | -88% | -3% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | Dry-air constraint in training, no height fix, epoch 40 | -14.8% | 84 / 0 / 15 | 8 of 8 | -92% | -58% | -17% | -91% | +8% ~ |
| Dry-air constraint in training, height fix in simulation, epoch 43 | Dry-air constraint in training, no height fix, epoch 43 | -16.5% | 73 / 2 / 24 | 8 of 8 | -91% | -57% | -18% | -90% | +30% |
| Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) (alternative start dates) | Dry-air constraint in training, no height fix, epoch 40 (alternative start dates) | -14.1% | 79 / 0 / 20 | 8 of 8 | -92% | -59% | -17% | -90% | +4% ~ |
| Dry-air correction in simulation only, height fix in simulation, epoch 15 | Dry-air correction in simulation only, no height fix, epoch 15 | -7.6% | 65 / 9 / 25 | 8 of 8 | -91% | -47% | -11% | -90% | -23% |

**Table 1.** Each row compares a model with the model in the second column over the final decade, 2065–74. The
median change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero,
and `~` marks no clear change. Negative is better.

![Study 2 time series](../figures/s02_z3_hook_series.png)

*Figure 1. The yearly error of four fields for the epoch-40 model with and without the height fix. The line is the
median of the 8 simulations and the band their range.*

![Study 2 comparison](../figures/s02_z3_hook_comparison.png)

*Figure 2. The median change across all 99 fields for each pair in Table 1.*

## Why We Tried This

An earlier study of the heights found that the network's three lowest heights were nearly copies of what
temperature and the hydrostatic relation already imply. Computing them from temperature needs no retraining, so we
could try it on any model we already had.

## What We Found

The height fix was the largest single improvement in this document, and it held in every pair. As Table 1 shows, it
cut the surface-pressure error by about 90%, from 14.4 to 1.2 hPa at epoch 40, and it cut the error of the height of
level 12 by a similar amount. The error of 2-m temperature fell by 47–59%. Between 53 and 84 of the 99 fields got
clearly better, and at most 9 got worse. For the November model (the first four rows), at most 2 got worse; the
9 are in the epoch-15 pair with the dry-air correction in simulation only. Therefore most of what was wrong with the
first models came from the three lowest heights.

Figure 1 shows that the gain appeared in the first year and lasted for all 30. Without the height fix the error of
surface pressure climbed to about 14 hPa within five years. With it, the error stayed near 1.2 hPa throughout.

The height fix did not hurt short-range weather. In a separate check, the 6-hour and 24-hour forecast errors were
unchanged, with a median ratio of 1.000. The stratospheric winds moved in both directions, but our score cannot judge
them (see the caution on the overview page).

## What We Kept

We kept the height fix for every later model. The model with the dry-air constraint in training, the height fix in
simulation and epoch 40 became the previous best model, the reference for the rest of this document.
