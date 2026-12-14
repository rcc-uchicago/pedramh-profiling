# Study 3 — Does a More Detailed Formula for the Height Fix Help More?

[Back to the overview](../README.md)


## What We Compared

We compared three more detailed versions of the height fix against the standard one. All four used the same model,
the dry-air constraint in training at epoch 36. The three variants were:
- the height fix on five levels (13–17), using temperature, surface pressure and moisture;
- the height fix on the usual three levels, using temperature, surface pressure and moisture;
- a mixed version: levels 13–14 with temperature, surface pressure and moisture, and levels 15–17 from temperature
  alone.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, height fix on five levels using temperature, pressure and moisture, epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 36 | -0.5% | 6 / 3 / 90 | 8 of 8 | -5% | -1% ~ | -2% ~ | +1% ~ | +3% ~ |
| Dry-air constraint in training, height fix on three levels using temperature, pressure and moisture, epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 36 | +0.7% | 0 / 6 / 93 | 8 of 8 | -1% ~ | -0% ~ | -1% ~ | +1% ~ | +2% ~ |
| Dry-air constraint in training, mixed height fix (levels 13-14 with pressure and moisture, 15-17 from temperature), epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 36 | +0.2% | 4 / 0 / 95 | 8 of 8 | -2% ~ | +0% ~ | -2% ~ | +1% ~ | -3% ~ |

**Table 1.** Each row compares a variant with the standard height fix over the final decade, 2065–74. The median
change is taken over all 99 fields. The counts give the fields whose 95% confidence interval excludes zero, and `~`
marks no clear change. Negative is better.

![Study 3 time series](../figures/s03_z3_formula_series.png)

*Figure 1. The yearly error of four fields for the standard height fix and two of the variants.*

![Study 3 comparison](../figures/s03_z3_formula_comparison.png)

*Figure 2. The median change across all 99 fields for each variant in Table 1.*

## Why We Tried This

One step at a time, the fuller formula, which also uses surface pressure and moisture, was more accurate than the
network, including at levels 13 and 14. We hoped it would extend the gain of study 2 higher up.

## What We Found

Almost nothing changed. As Table 1 shows, the five-level version lowered the surface-pressure error by 5.1%, and that
was the only clear gain. The fuller formula made level 16 itself 8–9% worse than the temperature-only formula did, and
the mixed version made no field clearly worse and only 4 clearly better. Therefore the extra terms did not pay off
over 30 years.

## Why We Stopped

None of the three variants cleared the bar we had set in advance for an improvement, so we kept the simpler
temperature-only height fix on three levels.
