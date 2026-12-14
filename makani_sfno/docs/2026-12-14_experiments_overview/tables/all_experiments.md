# Every 30-year experiment, side by side

Each row is one model rolled out 8 times for 30 years. "Change" is the change in 30-year error against the reference model on the same start dates (negative = better), final decade 2065-74. The reference is the best model before the December retrains: dry-air mass kept fixed in training, Z3 l15-l17 recomputed from temperature during rollouts, epoch 40.

| experiment | start dates | stable rollouts | median change | better / worse / no clear change | surface pressure | 2-m temperature | precipitation | height l12 | wind l04 |
|---|---|---|---|---|---|---|---|---|---|
| Dry air fixed in training, all Z3 levels learned, epoch 16 | standard | 8 of 8 | +14.6% | 4 / 83 / 12 | +1199% | +136% | +18% | +1054% | -20% |
| Dry air fixed in training, all Z3 levels learned, epoch 36 | standard | 8 of 8 | +8.8% | 0 / 63 / 36 | +923% | +121% | +11% | +803% | +2% ~ |
| Dry air fixed in training, all Z3 levels learned, epoch 40 | standard | 8 of 8 | +18.1% | 0 / 86 / 13 | +1085% | +141% | +21% | +955% | -4% ~ |
| Dry air fixed in training, all Z3 levels learned, epoch 43 | standard | 8 of 8 | +20.7% | 3 / 86 / 10 | +1014% | +130% | +22% | +878% | -22% |
| Dry air fixed in training, all Z3 levels learned, epoch 43, epochs 36-43 retrained (repeat) | standard | 8 of 8 | +28.2% | 3 / 94 / 2 | +1057% | +142% | +26% | +921% | -15% |
| Dry air fixed in training, all Z3 levels learned, epoch 16, second training run | standard | 8 of 8 | +29.8% | 3 / 91 / 5 | +993% | +120% | +34% | +830% | -22% |
| Dry air fixed in training, all Z3 levels learned, epoch 36, second training run | standard | 8 of 8 | +25.9% | 4 / 89 / 6 | +914% | +125% | +35% | +746% | -38% |
| Dry air fixed in training, all Z3 levels learned, slow-field loss weights, epoch 16 | standard | 0 of 8 | +1366.1% | 0 / 99 / 0 | +22895% | +4093% | +1015% | +20343% | +342% |
| Dry air corrected in rollouts, all Z3 levels learned, epoch 15 | standard | 8 of 8 | +12.5% | 4 / 75 / 20 | +1118% | +121% | +23% | +1016% | +2% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 15 | standard | 8 of 8 | +5.7% | 3 / 73 / 23 | +16% | +7% | +8% | +7% | -10% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 23 | standard | 6 of 8 | +2.2% | 0 / 12 / 87 | +4% ~ | +4% | +3% | +2% ~ | +4% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 32 | standard | 8 of 8 | +5.2% | 2 / 61 / 36 | +23% | +10% | +4% | +17% | -10% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 35 | standard | 8 of 8 | +2.8% | 2 / 37 / 60 | +10% | +5% | +3% | +7% | +5% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | standard | 8 of 8 | +2.3% | 0 / 36 / 63 | +6% | +4% | +3% | +5% | -1% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 37 | standard | 8 of 8 | +2.2% | 0 / 18 / 81 | +4% ~ | +1% ~ | +2% ~ | +3% ~ | +5% ~ |
| **Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best)** | standard | 8 of 8 | reference | | | | | | |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43 | standard | 8 of 8 | +0.3% | 0 / 0 / 99 | -1% ~ | -0% ~ | +0% ~ | -1% ~ | +1% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56 | standard | 8 of 8 | +3.1% | 0 / 39 / 60 | +7% | +4% | +2% ~ | +8% | -6% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36, second training run | standard | 8 of 8 | +3.4% | 6 / 47 / 46 | +13% | +6% | +3% | +4% | -30% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, slow-field loss weights, epoch 16 | standard | 8 of 8 | +1.1% | 15 / 18 / 66 | -13% | -2% | +6% | -1% ~ | -41% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | standard | 8 of 8 | +7.4% | 6 / 63 / 30 | +11% | +18% | +9% | +10% | -21% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 23 | standard | 8 of 8 | +2.5% | 7 / 32 / 60 | +3% ~ | +9% | +3% | +3% ~ | -23% |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, epochs 36-43 retrained (repeat) | standard | 8 of 8 | +1.2% | 0 / 0 / 99 | +2% ~ | -0% ~ | +1% ~ | +1% ~ | +3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant high learning rate after epoch 36 | standard | 8 of 8 | +1.4% | 2 / 16 / 81 | +2% ~ | +0% ~ | +2% | +1% ~ | -7% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant high learning rate after epoch 36 | standard | 8 of 8 | +3.2% | 0 / 18 / 81 | +5% ~ | +0% ~ | +2% ~ | +3% ~ | -3% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 43, constant low learning rate after epoch 36 | standard | 8 of 8 | +1.0% | 0 / 2 / 97 | +1% ~ | +1% ~ | -1% ~ | +1% ~ | +4% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 56, constant low learning rate after epoch 36 | standard | 8 of 8 | +1.0% | 0 / 8 / 91 | +1% ~ | -0% ~ | +2% ~ | +1% ~ | +2% ~ |
| Dry air fixed in training, lowest five Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | standard | 8 of 8 | +1.2% | 2 / 29 / 68 | +1% ~ | +3% | +1% ~ | +6% | +1% ~ |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts from temperature, pressure and moisture, epoch 36 | standard | 8 of 8 | +3.0% | 1 / 41 / 57 | +6% | +3% | +2% | +6% | -0% ~ |
| Dry air fixed in training, Z3 levels 13-14 from temperature, pressure and moisture, levels 15-17 from temperature, epoch 36 | standard | 8 of 8 | +2.5% | 1 / 37 / 61 | +4% | +4% | +1% ~ | +6% | -6% ~ |
| Epoch-40 model fine-tuned 2 more epochs with the lowest three Z3 levels recomputed in training, equal loss weights | standard | 8 of 8 | +1.4% | 0 / 3 / 96 | +1% ~ | -0% ~ | +1% ~ | +1% ~ | +10% ~ |
| Epoch-40 model fine-tuned 2 more epochs, loss weights half equal and half slow-field | standard | 8 of 8 | +2.3% | 0 / 17 / 82 | -1% ~ | +0% ~ | +1% ~ | +2% ~ | +9% ~ |
| Epoch-40 model fine-tuned 2 more epochs, slow-field loss weights | standard | 7 of 8 | +1.2% | 8 / 5 / 86 | -5% ~ | -2% | +0% ~ | -1% ~ | +3% ~ |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's loss weights as published | standard | 8 of 8 | +2.3% | 1 / 35 / 63 | -5% | +6% | +3% | +4% | +1% ~ |
| Epoch-40 model fine-tuned 2 more epochs, the ACE2 emulator's weights on core state fields only | standard | 8 of 8 | +2.0% | 3 / 16 / 80 | -5% | -0% ~ | +1% ~ | +2% ~ | +8% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | standard | 8 of 8 | +6.3% | 5 / 67 / 27 | +13% | +7% | +8% | +7% | -52% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 15 | standard | 8 of 8 | +2.4% | 6 / 39 / 54 | +7% | -8% | +3% | +2% ~ | -4% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 15 | standard | 8 of 8 | +6.4% | 3 / 71 / 25 | +16% | +9% | +7% | +6% | -26% |
| Dry air fixed in training, all Z3 levels learned, epoch 40 | alternative | 8 of 8 | +16.4% | 0 / 80 / 19 | +1086% | +143% | +20% | +949% | -1% ~ |
| **Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best)** | alternative | 8 of 8 | reference | | | | | | |
| Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 36 | alternative | 8 of 8 | +2.1% | 0 / 27 / 72 | +8% | +4% | +2% ~ | +6% | -4% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | alternative | 8 of 8 | +6.9% | 4 / 60 / 35 | +11% | +19% | +8% | +8% | -22% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | alternative | 8 of 8 | -2.0% | 16 / 0 / 83 | -4% ~ | -0% ~ | -2% ~ | -2% ~ | -19% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, surface inputs hidden, new training run, epoch 40 | alternative | 8 of 8 | -4.0% | 42 / 1 / 56 | -5% | -12% | -3% ~ | -7% | +8% ~ |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, flux inputs hidden, new training run, epoch 40 | alternative | 8 of 8 | -0.1% | 10 / 11 / 78 | +0% ~ | -1% ~ | -0% ~ | -3% ~ | -24% |

`~` = no clear change (95% CI includes 0). Full per-experiment settings and 12 key fields: `all_experiments.csv`.
