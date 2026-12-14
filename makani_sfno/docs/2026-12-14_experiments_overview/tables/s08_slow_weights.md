| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, slow-field loss weights, epoch 16 | Dry air fixed in training, all Z3 levels learned, epoch 16 | +1228.3% | 0 / 99 / 0 | 0 of 8 | +1670% | +1673% | +848% | +1671% | +451% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, slow-field loss weights, epoch 16 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | -4.5% | 49 / 3 / 47 | 8 of 8 | -25% | -8% | -2% ~ | -8% | -32% |
