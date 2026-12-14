# Study 9 — Retraining from scratch with the lowest three Z3 levels recomputed during training

[Back to the overview](../README.md)

In the table: *median change* is over all 99 fields; *better / worse / no clear change* counts fields whose 95% confidence interval excludes zero; *stable simulations* is out of 8; the last five columns are single fields, `~` = no clear change. Negative is better.

**What we compared.** A new 40-epoch training run, **dry air corrected in rollouts, lowest three Z3 levels
recomputed in training and rollouts, new training run**. It was compared three ways:
- at **epoch 40**, against the reference on the alternative start dates;
- at **epoch 15**, against the reference;
- at **epoch 15**, against the older **dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts,
  epoch 15**. That model differs only in recomputing Z3 at rollout time instead of during training.

| model | compared with | median change | channels better / worse / no clear change | stable rollouts | surface pressure | 2-m temperature | precipitation | height of level 12 (about 500 hPa) | east-west wind, level 4 (stratosphere) |
|---|---|---|---|---|---|---|---|---|---|
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 40 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | -2.0% | 16 / 0 / 83 | 8 of 8 | -4% ~ | -0% ~ | -2% ~ | -2% ~ | -19% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | Dry air fixed in training, lowest three Z3 levels recomputed in rollouts, epoch 40 (previous best) | +6.3% | 5 / 67 / 27 | 8 of 8 | +13% | +7% | +8% | +7% | -52% |
| Dry air corrected in rollouts, lowest three Z3 levels recomputed in training and rollouts, new training run, epoch 15 | Dry air corrected in rollouts, lowest three Z3 levels recomputed in rollouts, epoch 15 | -0.7% | 21 / 8 / 70 | 8 of 8 | +2% ~ | -9% | -1% ~ | -3% ~ | -39% |

![Study 9 time series](../figures/s10_retrain_z3_in_training_series.png)

![Study 9 comparison](../figures/s10_retrain_z3_in_training_comparison.png)

**Why we tried this.** By late November we were patching a model at simulation time that had been trained to predict
levels we then threw away. A retrain from scratch costs about the same as another round of probes. It brings the
recomputation into training, so the network spends nothing on those levels. It also uses the rollout correction of
dry air that helped the stratosphere in study 7.

**What we found.**
- **At epoch 40 the retrain is the first model to beat the reference with nothing clearly worse**: 16 fields better,
  0 worse, median −2.0%. It passed every gate set in advance, including stability and the stratospheric oscillation.
- **At epoch 15 it is worse than the reference** (+6.3%), as early epochs always are (study 4).
- **Against the older epoch-15 model with the same dry-air treatment**, recomputing Z3 in training rather than only
  in rollouts was better on 21 fields and worse on 8. 2-m temperature improved 8.9%.

**What we kept.** This model is the new base. Study 10 and the queued second training runs build on it.
