# Study 3 — Recomputing Z3 from temperature, surface pressure and moisture, instead of temperature alone

[Back to the overview](../README.md)

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

**What we compared.** Three variants of the recomputation, all on the epoch-36 model, each against **dry air fixed
in training, lowest three Z3 levels recomputed in rollouts (from temperature), epoch 36**:
- **lowest five Z3 levels recomputed in rollouts from temperature, pressure and moisture**;
- **lowest three Z3 levels recomputed from temperature, pressure and moisture**;
- **Z3 levels 13–14 from temperature, pressure and moisture, levels 15–17 from temperature**.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest five Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | -0.5% | 6 / 3 / 90 | 8 of 8 | -5% | -1% ~ | -2% ~ | +1% ~ | +3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | +0.7% | 0 / 6 / 93 | 8 of 8 | -1% ~ | -0% ~ | -1% ~ | +1% ~ | +2% ~ |
| Dry air fixed in training, Z3 levels 13-14 from temperature, pressure and moisture, levels 15-17 from temperature, epoch 36 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | +0.2% | 4 / 0 / 95 | 8 of 8 | -2% ~ | +0% ~ | -2% ~ | +1% ~ | -3% ~ |

![Study 3 time series](../figures/s03_z3_formula_series.png)

![Study 3 comparison](../figures/s03_z3_formula_comparison.png)

**Why we tried this.** A fuller formula that also uses surface pressure and moisture was more accurate than the
network one step at a time, including at levels 13 and 14. We hoped it would extend the gain of study 2 upward.

**What we found.** Almost nothing changed:
- recomputing five levels lowered surface pressure error by 5.1%, the only clear gain;
- the fuller formula made level 16 itself 8–9% worse than the temperature-only formula;
- the mixed version changed nothing clearly, with 4 fields better and none worse.

**Why we stopped.** None of the three cleared the pre-set bar for an improvement, so the simpler temperature-only
recomputation of three levels stayed.
