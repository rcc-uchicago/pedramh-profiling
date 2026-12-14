| experiment | best checkpoint | checkpoints considered | median change vs previous best | better / worse |
|---|---|---|---|---|
| Dry-air constraint in training, no height fix | epoch 36 | epoch 16, epoch 36, epoch 40, epoch 43 | +8.8% | 0 / 63 |
| Dry-air correction in simulation only, no height fix | epoch 15 | epoch 15 | +12.5% | 4 / 75 |
| PREVIOUS BEST: dry-air constraint in training, height fix in simulation | epoch 40 | epoch 40 | reference |  |
| Previous best recipe, second training run | epoch 36 | epoch 36 | +3.4% | 6 / 47 |
| Dry-air correction in simulation only, height fix in simulation | epoch 23 | epoch 15, epoch 23, epoch 15 alt. | +2.5% | 7 / 32 |
| Slow-field loss weights (trained from scratch), height fix in simulation | epoch 16 | epoch 16 | +1.1% | 15 / 18 |
| Constant high learning rate after epoch 36 | epoch 43 | epoch 43, epoch 56 | +1.4% | 2 / 16 |
| Constant low learning rate after epoch 36 | epoch 43 | epoch 43, epoch 56 | +1.0% | 0 / 2 |
| Height fix on five levels, using temperature, pressure and moisture | epoch 36 | epoch 36 | +1.2% | 2 / 29 |
| Height fix on three levels, using temperature, pressure and moisture | epoch 36 | epoch 36 | +3.0% | 1 / 41 |
| Mixed height fix (levels 13-14 with pressure and moisture, 15-17 from temperature) | epoch 36 | epoch 36 | +2.5% | 1 / 37 |
| Fine-tune, equal loss weights | epoch 40 + 2 | epoch 40 + 2 | +1.4% | 0 / 3 |
| Fine-tune, half equal / half slow-field loss weights | epoch 40 + 2 | epoch 40 + 2 | +2.3% | 0 / 17 |
| Fine-tune, slow-field loss weights | epoch 40 + 2 | epoch 40 + 2 | +1.2% | 8 / 5 |
| Fine-tune, the ACE2 emulator's loss weights as published | epoch 40 + 2 | epoch 40 + 2 | +2.3% | 1 / 35 |
| Fine-tune, the ACE2 emulator's weights on core fields only | epoch 40 + 2 | epoch 40 + 2 | +2.0% | 3 / 16 |
| DECEMBER MODEL: dry-air correction in simulation only, height fix built into training | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -2.0% | 16 / 0 |
| December model, four surface variables hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -4.0% | 42 / 1 |
| December model, two solar-flux variables hidden | epoch 40 (alternative dates) | epoch 15, epoch 40 alt. | -0.1% | 10 / 11 |
