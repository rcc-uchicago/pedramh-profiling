# Study 8 — Should Some Fields Count More in the Training Loss?

[Back to the overview](../README.md)

## What a Loss Weight Is, and Why We Looked at It

During training the network predicts all 99 fields 6 hours ahead. Its error on each field is squared and added up
into one number, the loss, which training then reduces. A field's weight is how much its error counts in that sum.
Normally every field has the same weight, 1/99.

Equal weights do not mean equal attention. Each field is first scaled by its natural range across the globe, and
for some fields that range is dominated by things that never change. Surface pressure is the extreme case: its range
is set mostly by the mountains, so its 6-hour changes look tiny once scaled, and the same happens to the
terrain-following heights. As Table 1 shows, the loss is therefore split very unevenly.

| field group | variables | share of the training loss with equal weights |
|---|---|---|
| east-west and north-south wind (36 fields) | `U_l00`–`U_l17`, `V_l00`–`V_l17` | 42.1% |
| relative humidity (18 fields) | `RELHUM_l00`–`RELHUM_l17` | 37.7% |
| precipitation (1 field) | `PRECT` | 10.8% |
| temperature (18 fields) | `T_l00`–`T_l17` | 3.9% |
| geopotential height, all 18 levels | `Z3_l00`–`Z3_l17` | 0.19% |
| surface pressure (1 field) | `PS` | **0.0095%** |

**Table 1.** The share of the training loss made up by each group of fields when every field has the same weight.
The share of every single field, and how it was measured, are on the overview page.

Surface pressure was our largest 30-year error at the time. We therefore asked whether giving slowly changing fields
such as surface pressure more weight would help.

## The Weighting Schemes We Tried

| scheme | which fields get more weight | how we tested it |
|---|---|---|
| **Slow-field weights** | Each field is weighted by how slowly it changes in 6 hours relative to its natural range, so surface pressure and the heights get much more weight. A cap stops any single field from dominating. Humidity, precipitation and the solar fluxes get much less. | A new training run from scratch, simulated at epoch 16 with and without the height fix |
| **Half equal, half slow-field** | A 50/50 mix, so every field keeps at least half its equal weight | A 2-epoch fine-tune of the epoch-40 model |
| **Slow-field, with a 1% floor** | Slow-field weights, but no field falls below 1% of its equal weight | A 2-epoch fine-tune |
| **The ACE2 emulator's weights, as published** | Slow-field weights on the core fields (surface pressure, temperature, winds, humidity), with every other field (water vapour, precipitation, fluxes, heights and so on) cut to about 2% of its equal weight. Temperature then makes up 42% of the loss and surface pressure 36%. | A 2-epoch fine-tune |
| **The ACE2 emulator's weights, core fields only** | The same emphasis within the core fields, but every other field keeps its equal weight. Temperature then makes up 32% of the loss, surface pressure 27% and the heights 16%. | A 2-epoch fine-tune |

**Table 2.** The five weighting schemes. ACE2 is the climate emulator from the Allen Institute, which weights its
loss in this way.

All four fine-tunes started from the epoch-40 model and trained 2 more epochs at a constant low learning rate, with
the height fix built into training. We compared each with a fifth fine-tune that kept equal weights, which shows what
the fine-tune does on its own.

## Results

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry-air constraint in training, no height fix, slow-field loss weights, epoch 16 | Dry-air constraint in training, no height fix, epoch 16 | +1228.3% | 0 / 99 / 0 | 0 of 8 | +1670% | +1673% | +848% | +1671% | +451% |
| Dry-air constraint in training, height fix in simulation, slow-field loss weights, epoch 16 | Dry-air constraint in training, height fix in simulation, epoch 15 | -4.5% | 49 / 3 / 47 | 8 of 8 | -25% | -8% | -2% ~ | -8% | -32% |

**Table 3.** The slow-field run trained from scratch, compared with the equal-weight model at the same epoch, without
and with the height fix. The median change is taken over all 99 fields over the final decade, 2065–74. The counts give
the fields whose 95% confidence interval excludes zero, and `~` marks no clear change. Negative is better.

| model | compared with | median change | fields better / worse / no clear change | stable simulations | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Previous best fine-tuned 2 more epochs with the height fix built in, equal loss weights | Dry-air constraint in training, height fix in simulation, epoch 40 (previous best) | +1.4% | 0 / 3 / 96 | 8 of 8 | +1% ~ | -0% ~ | +1% ~ | +1% ~ | +10% ~ |
| Previous best fine-tuned 2 more epochs, half equal / half slow-field loss weights | Previous best fine-tuned 2 more epochs with the height fix built in, equal loss weights | +1.1% | 0 / 0 / 99 | 8 of 8 | -2% ~ | +0% ~ | -0% ~ | +2% ~ | -1% ~ |
| Previous best fine-tuned 2 more epochs, slow-field loss weights | Previous best fine-tuned 2 more epochs with the height fix built in, equal loss weights | +0.1% | 11 / 1 / 87 | 7 of 8 | -6% | -2% ~ | -0% ~ | -1% ~ | -6% ~ |
| Previous best fine-tuned 2 more epochs, the ACE2 emulator's loss weights as published | Previous best fine-tuned 2 more epochs with the height fix built in, equal loss weights | +0.8% | 3 / 21 / 75 | 8 of 8 | -6% | +6% | +3% | +4% ~ | -8% |
| Previous best fine-tuned 2 more epochs, the ACE2 emulator's weights on core fields only | Previous best fine-tuned 2 more epochs with the height fix built in, equal loss weights | +0.6% | 4 / 9 / 86 | 8 of 8 | -6% | -0% ~ | +0% ~ | +1% ~ | -1% ~ |

**Table 4.** The five fine-tunes. The first row compares the equal-weight fine-tune with the previous best model; the
other four compare each weighting scheme with the equal-weight fine-tune. Read as Table 3.

![Slow-field weights, 30-year time series](../figures/s08_slow_weights_series.png)

*Figure 1. The yearly error of four fields for the slow-field run without the height fix (orange) and the
equal-weight model (blue), both at epoch 16. The line is the median of the 8 simulations and the band their range.*

![Slow-field weights from scratch](../figures/s08_slow_weights_comparison.png)

*Figure 2. The median change across all 99 fields for the comparisons in Table 3.*

![Weighting fine-tunes](../figures/s09_weight_finetunes_comparison.png)

*Figure 3. The median change across all 99 fields for the comparisons in Table 4.*

## What We Found

Training from scratch with slow-field weights was unstable. The run blew up at the first learning-rate restart, at
epoch 24, in three out of three attempts. Simulated without the height fix, its epoch-16 model ran away in all 8
simulations 10–15 years in, with 2-m temperature ending almost 18 K from the climate (Figure 1). Therefore strong
slow-field weights are not safe to train with.

With the height fix, the same model was stable and better on 49 fields, and its surface-pressure error was 25% lower
(Table 3). The net solar flux, however, got 56% worse, because the scheme leaves the radiation and moisture fields
with very little weight. Therefore its gain in surface pressure was paid for in radiation.

The fine-tunes changed little (Table 4). The equal-weight fine-tune itself moved only 3 fields. Half-and-half
weighting produced no clear change at all. The 1% floor improved surface pressure by 6% but left the bounds in 1 of
its 8 simulations. The ACE2 emulator's published weights made 21 fields worse, including 2-m temperature by 6%, and its
weights on the core fields only made 9 worse and 4 better. Therefore no gentler scheme gave a clean improvement
either.

## Why We Tried This, and Why We Stopped

We tried weighting because surface pressure carried almost no weight in the loss and had the largest long-run error.
By the time the fine-tunes ran, the height fix (study 2) had already removed about 90% of that error, so there was
much less left to gain.

We stopped for three reasons:
1. Training from scratch with strong slow-field weights is unstable.
2. Every scheme that helped surface pressure hurt another field, usually radiation or 2-m temperature. Our goal is
   better statistics for every field, with no trades.
3. No scheme gave a gain beyond the run-to-run noise (study 6) without a loss elsewhere. The one scheme that beat
   equal weights by more than that noise, slow-field weights with the height fix (4.5% better at the median, 49
   fields better and 3 worse; Table 3), made the net solar flux 56% worse, and its training blew up at epoch 24.
