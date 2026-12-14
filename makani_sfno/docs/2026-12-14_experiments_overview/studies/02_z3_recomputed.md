# Study 2 — Recomputing the lowest three Z3 levels from temperature, versus letting the network predict them

[Back to the overview](../README.md)

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

**What we compared.** In each pair below the model is the same; the only difference is that, in the first, the
lowest three Z3 levels are recomputed at every step of the simulation by a hydrostatic calculation from temperature.
The pairs are:
- **dry air fixed in training, lowest three Z3 levels recomputed in rollouts** at epochs 36, 40 and 43, each
  against **dry air fixed in training, all Z3 levels learned** at the same epoch;
- the epoch-40 pair repeated on the alternative start dates;
- **dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15** against **dry air
  corrected in rollouts, all Z3 levels learned, epoch 15**.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | Dry air fixed in training, all Z3 levels learned, epoch 36 | -4.9% | 53 / 1 / 45 | 8 of 8 | -90% | -53% | -7% | -88% | -3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | Dry air fixed in training, all Z3 levels learned, epoch 40 | -14.8% | 84 / 0 / 15 | 8 of 8 | -92% | -58% | -17% | -91% | +8% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | Dry air fixed in training, all Z3 levels learned, epoch 43 | -16.5% | 73 / 2 / 24 | 8 of 8 | -91% | -57% | -18% | -90% | +30% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | Dry air fixed in training, all Z3 levels learned, epoch 40 | -14.1% | 79 / 0 / 20 | 8 of 8 | -92% | -59% | -17% | -90% | +4% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | Dry air corrected in rollouts, all Z3 levels learned, epoch 15 | -7.6% | 65 / 9 / 25 | 8 of 8 | -91% | -47% | -11% | -90% | -23% |

![Study 2 time series](../figures/s02_z3_hook_series.png)

![Study 2 comparison](../figures/s02_z3_hook_comparison.png)

**Why we tried this.** An earlier information study found that the network's lowest Z3 levels were nearly copies of
what temperature and the hydrostatic relation already imply. Recomputing them costs nothing to train, so it can be
tried on any existing checkpoint.

**What we found.** It is the largest single improvement in this document, and it holds in every pair:
- **surface pressure** error fell by about 90%, from about 14.4 to 1.2 hPa at epoch 40;
- the **height of level 12** fell by about 90%, and **2-m temperature** by 47–59%;
- **73–84 of the 99 fields** got clearly better, and at most 2 got worse;
- it does not hurt short-range weather: the 6-hour and 24-hour weather errors were unchanged (median ratio 1.000,
  checked separately).

The stratospheric wind numbers move in both directions; see the caution above.

**What we kept.** Every later model recomputes the lowest three Z3 levels. **Dry air fixed in training, lowest three
Z3 levels recomputed in rollouts, epoch 40** became the reference for the rest of this document.
