# Overfitting across checkpoints: pre-registration (2026-12-17)

Written before any number below exists. The overfitting tests of 2026-12-16 (`../overfitting_2026-12-16/PREREG.md`,
results in study 11) were run on epoch 40 only:
- O1 was OVERFIT for both models;
- O4 was PINNED for both models.

The user asked whether that holds for the other checkpoints. This sweep applies the same two tests, with the same
code and rules, to earlier checkpoints of the same two training runs.

**Models and checkpoints:** the December model and SD (four surface variables hidden), the EMA weights of each saved
epoch. Both use height fix 15:16:17 and the dry-air correction, as in every earlier test. The cosine learning-rate
cycle restarts at epoch 24.

## O1 at every 4th epoch

- **Checkpoints:** epochs 4, 8, 12, 16, 20, 24, 28, 32, 36 and 40 (`ckpt_mp0_v03` … `v39`), both models.
- **Test:** the same as O1 of 2026-12-16.
  - The same 48 start dates: 32 in the training years 2018, 2026, 2034 and 2042, and 16 in the test years 2048
    and 2049.
  - 3-day forecasts, with the error ratio held-out / training at 6, 24 and 72 h.
  - The median over the 99 fields, with a 95% bootstrap interval (2000 resamples, seed 0).
  - A training/training null.
- **Rule for each checkpoint:**
  - **OVERFIT** if at any lead the median ratio is ≥ 1.10 and the lower bound of its interval is > 1.05.
  - **GENERALIZES** if at all three leads the median ratio is ≤ 1.05.
  - **INCONCLUSIVE** otherwise.
- **Reported:**
  - each checkpoint's ratios and class;
  - the earliest epoch that is OVERFIT;
  - whether the 72 h ratio rises with epoch (Spearman correlation over the 10 checkpoints, information only).
- **Reproducibility (information):** epoch 40 is run again and compared with the 2026-12-16 ratios.

## O4 at epochs 8, 24 and 32

- **Change:** SST + 2 K over open ocean, exactly as in O4 of 2026-12-16 (`sst_perturbed_rollout.py`).
- **Runs:** 8 runs from the alternative start dates to the end of 2049, analysed over 2046-2049.
- **Control:** each checkpoint has its own control, the same 8 runs with the real forcing. The pairing is checkpoint
  with checkpoint.
- **Epoch 40:** the existing result (+2 K runs paired with the 100-year runs of the same checkpoint) is included in
  the table.
- **Rule for each checkpoint:** the O4 rule for +2 K.
  - **PINNED** if the 2-m temperature warms < 0.5 K.
  - **RESPONDS** if all of these hold:
    - 2-m temperature +1.5 to +3.0 K;
    - column water vapour +8% to +20%;
    - precipitation +1% to +10%;
    - tropical level-10 / level-17 warming > 1.2.
  - **UNPHYSICAL** otherwise.

## What the write-up may say

- "Overfitting grows with training" only if the Spearman correlation of the 72 h ratio with epoch is > 0.6 for a
  model.
- "Every checkpoint overfits" only if all 10 checkpoints of a model are OVERFIT.
- A checkpoint is named as overfitting less only if it is GENERALIZES or INCONCLUSIVE. Whether to use it is the
  user's decision: the 30-year climate of these checkpoints is not re-tested here.
