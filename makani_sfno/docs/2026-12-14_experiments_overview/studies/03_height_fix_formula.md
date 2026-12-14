# Study 3 — Does a More Detailed Formula for the Height Fix Help More?

[Back to the overview](../README.md)


## What We Compared

Three variants of the height fix, all on the epoch-36 model, each against **dry-air constraint in training, height fix in simulation, epoch 36**:
- **height fix on five levels, using temperature, pressure and moisture**;
- **height fix on three levels, using temperature, pressure and moisture**;
- **mixed height fix (levels 13–14 with pressure and moisture, 15–17 from temperature)**.

## Results

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, height fix on five levels using temperature, pressure and moisture, epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 36 | -0.5% | 6 / 3 / 90 | 8 of 8 | -5% | -1% ~ | -2% ~ | +1% ~ | +3% ~ |
| Dry-air constraint in training, height fix on three levels using temperature, pressure and moisture, epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 36 | +0.7% | 0 / 6 / 93 | 8 of 8 | -1% ~ | -0% ~ | -1% ~ | +1% ~ | +2% ~ |
| Dry-air constraint in training, mixed height fix (levels 13-14 with pressure and moisture, 15-17 from temperature), epoch 36 | Dry-air constraint in training, height fix in simulation, epoch 36 | +0.2% | 4 / 0 / 95 | 8 of 8 | -2% ~ | +0% ~ | -2% ~ | +1% ~ | -3% ~ |

![Study 3 time series](../figures/s03_z3_formula_series.png)

![Study 3 comparison](../figures/s03_z3_formula_comparison.png)

## Why We Tried This

A fuller formula that also uses surface pressure and moisture was more accurate than the
network one step at a time, including at levels 13 and 14. We hoped it would extend the gain of study 2 upward.

## What We Found

Almost nothing changed:
- the five-level height fix lowered surface pressure error by 5.1%, the only clear gain;
- the fuller formula made level 16 itself 8–9% worse than the temperature-only formula;
- the mixed version changed nothing clearly, with 4 fields better and none worse.

## Why We Stopped

None of the three cleared the pre-set bar for an improvement, so the simpler temperature-only height fix on three levels stayed.
