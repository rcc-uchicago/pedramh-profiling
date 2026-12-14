# Does the model need its surface or flux channels as inputs? — 30-year read-out (2026-12-14)

## In one paragraph

We trained three versions of the same makani model from scratch. They are identical except for which inputs the
network is allowed to read:
- **Baseline** reads everything;
- **Surface inputs hidden** cannot read four near-surface fields (TMQ, PSL, TREFHT, RHREFHT);
- **Flux inputs hidden** cannot read the two top-of-atmosphere radiation fluxes (FSNT, FSNTOA).

All three still *predict* every channel, including the hidden ones. In all three, the three geopotential-height
levels nearest the surface (**Z3_l15, Z3_l16, Z3_l17**) are not learned at all: they are recomputed from temperature
at every step.

Over 30-year rollouts:
- **Surface inputs hidden** has the better climate, broadly. Its biggest gains are in the very fields it cannot read
  (TREFHT and RHREFHT 12–16% better).
- **Flux inputs hidden** gains nothing, and is mildly worse at the final checkpoint.

The pre-registered verdict calls both WORSE. For Surface inputs hidden that rests on a single number: its 6-hour
weather error for the mass variables is 1.0309× Baseline, against a limit of 1.03.

## The three runs

| label in this read-out | code name | what the network can read | what it predicts |
|---|---|---|---|
| **Baseline** | `E-eq-hooktrain` [EZ] | all inputs | all 99 channels |
| **Surface inputs hidden** | `E-eq-hooktrain-sfcmask` [EZ-sfcdiag, SD] | all inputs except TMQ, PSL, TREFHT, RHREFHT | all 99 channels |
| **Flux inputs hidden** | `E-eq-hooktrain-fluxmask` [EZ-fluxdiag, FD] | all inputs except FSNT, FSNTOA | all 99 channels |

"Hidden" means the input slot is filled with that field's long-term average at each grid point, so the network sees
no information in it. The field is still an output and is still in the loss.

Everything else is shared by all three runs:
- trained from scratch for 40 epochs, seed 1, 4 nodes, fp32;
- the same data (99 channels), the same equal loss weights, and the same schedule.

### What the code name means, part by part

| part | meaning |
|---|---|
| `E` | The "E route" for dry-air mass. Training has **no** dry-air mass constraint. During rollouts, a correction keeps the global dry-air mass fixed. (The other route, `D`, enforces it during training.) |
| `eq` | **Equal loss weights**: each of the 99 channels counts 1/99. |
| `hooktrain` | **Z3_l15–l17 are not learned.** At every step, in training and in rollouts, these three near-surface geopotential heights are replaced by a hydrostatic calculation from temperature. Their loss weight is 0. (`hookinf`, used in older runs, does this only in rollouts.) |
| `sfcmask` / `fluxmask` | The hidden inputs (above). |
| `e40` / `e15` | The checkpoint rolled out: after 40 epochs (final) or after 15. |
| `newdates` | The 8 rollouts start on the alternative set of start dates; without it, the standard set. |

### Z3: which levels are removed

| Z3 level | in all three runs |
|---|---|
| l00–l14 | predicted by the network, as usual |
| **l15, l16, l17** | **not predicted**: recomputed from temperature at every step; zero loss weight |

Each run's training config confirms this (`Z3_HYPSO_LEVELS=15:16:17`, `loss_zero_channels`
[Z3_l15, Z3_l16, Z3_l17]). Every rollout ran with the same hook, and its logs show it active. Figure 4 shows the
error at every Z3 level.

## How the runs were compared

- Each checkpoint was rolled out **8 times for 30 years** (2045–2074, with the forcing held at 2049).
- For each year we averaged the rollout's maps and measured how far that yearly map is from the **2015–2044 climate**:
  an area-weighted RMSE, one number per channel per year. Lower is better.
- The comparison uses the **final decade, 2065–74**. Each rollout is compared with the Baseline rollout that started
  on the same date, giving 8 pairs and a 95% CI.
- A channel counts as **better** or **worse** only if its CI excludes zero; otherwise **no clear change**.

There are two checkpoints per run:
- **epoch 40**, the final model, on the alternative start dates;
- **epoch 15**, on the standard start dates.

## Results

**Surface inputs hidden had a better 30-year climate at both checkpoints.** As Table 1 and Figure 3 show:
- at epoch 40 the median channel's error fell by 1.8%, with 22 channels better and 6 worse;
- at epoch 15 it fell by 3.2%, with 46 better and 7 worse.

The hidden fields themselves improved most:
- TREFHT was 12.1% better [9.4, 14.8] at epoch 40 and 14.5% better at epoch 15;
- RHREFHT was 12.0% better at epoch 40 and 16.5% better at epoch 15;
- PSL and TMQ showed no clear change at epoch 40, and were 12.9% and 9.1% better at epoch 15.

Figure 1 shows the TREFHT and RHREFHT gap opening in the first year and holding for all 30. Therefore the model did
not need these four fields as inputs. It predicted them better when it had to work them out from the rest of the
atmosphere.

| comparison with Baseline, final decade 2065–74 | median change | better | worse | no clear change | PS | TREFHT | Z3_l12 |
|---|---|---|---|---|---|---|---|
| Surface inputs hidden, epoch 40 | −1.8% | 22 | 6 | 71 | −0.7% (no clear change) | −12.1% | −4.8% |
| Surface inputs hidden, epoch 15 | −3.2% | 46 | 7 | 46 | −5.3% | −14.5% | −4.4% |
| Flux inputs hidden, epoch 40 | +2.7% | 1 | 36 | 62 | +5.0% | −0.9% (no clear change) | −0.7% (no clear change) |
| Flux inputs hidden, epoch 15 | −0.0% | 3 | 15 | 81 | +3.0% (no clear change) | +1.8% (no clear change) | −0.4% (no clear change) |

Table 1. The change in each channel's 30-year error relative to Baseline (negative = better), averaged over 8 paired
rollouts. In the first five years (2045–49), the epoch-40 comparison shows no clear change for 95 of 99 channels: the
advantage builds up over the rollout.

**Surface inputs hidden lost ground only in the upper atmosphere.** Its 6 worse channels at epoch 40 were:
- U_l04 +32%;
- RELHUM_l05 +15%;
- T_l00 +13%;
- T_l03 +12%;
- RELHUM_l15 and RELHUM_l16, +2–3% each.

At epoch 15, U_l04 was +102%, U_l01 +68% and T_l00 +44%. Flux inputs hidden shows the same upper-level pattern.

The two checkpoints differ in Figure 1 and Figure 2:
- **at epoch 40** the U_l04 medians stay close to Baseline's, and one rollout spikes;
- **at epoch 15** both masked runs sit at about 3 m/s all 30 years, against about 1.3 m/s for Baseline.

This score cannot tell whether that is worse. It measures distance from the *average* climate, so a model with a
real stratospheric oscillation (the QBO) is penalised for the oscillation's year-to-year swings, and a model with a
weak or frozen QBO scores *better*. We hypothesize that the upper-level differences reflect the QBO, not damage from
the hidden inputs. A QBO check of the epoch-15 rollouts and the seed-2 runs (below) would test it.

**Flux inputs hidden was mildly worse at epoch 40.** As Table 1 shows:
- 36 channels were worse and 1 better, with a median of +2.7%;
- PS was 5.0% worse [1.4, 8.7];
- FSNT and FSNTOA themselves showed no clear change (−0.4% each).

At epoch 15 it was indistinguishable from Baseline. Therefore the network predicts the two fluxes just as well without
reading them, but hiding them made the rest of the climate slightly worse at the final checkpoint.

**No run drifted.** In every run and window the global-average offset was at most 6.3% of the error (`gmbias/`).
The differences above are in the spatial pattern, not a global warming, cooling or drying.

## Why the verdict says WORSE for both

The pre-registered rule (`PREREG.md`, written before any rollout) calls a masked run **BETTER** only if both of these
hold:
1. its 30-year total error is lower than Baseline's by more than the noise margin (log ratio ≤ −0.140);
2. it clears **the bar**:
   - no class of channels is worse by more than 5%;
   - the QBO is not degraded;
   - PS error ≤ 1.05× Baseline's;
   - **6-hour and 24-hour weather error ≤ 1.03× Baseline's for every class.**

| condition | Surface inputs hidden | Flux inputs hidden |
|---|---|---|
| 30-yr total error (log ratio vs Baseline; BETTER needs ≤ −0.140) | **−0.254** ✅ | +0.373 ❌ |
| no class worse by > 5% | ✅ | ❌ (stratosphere +0.189, troposphere +0.052) |
| QBO not degraded | ✅ | ❌ (period 48.7 months, no clear oscillation) |
| PS error ≤ 1.05× | ✅ (1.15 vs 1.16 hPa) | ✅ (1.21 vs 1.16 hPa) |
| weather, every class ≤ 1.03× at 6 h and 24 h | ❌ **mass at 6 h: 1.0309** (24 h: 1.0050) | ✅ |
| **verdict** | **WORSE** | **WORSE** |

Surface inputs hidden misses BETTER by 0.0009 on one weather ratio. The rule is applied as written: the limit is not
moved after seeing the data. It is a near miss, and the seed-2 run will show whether the 6-hour mass gap is real.

## Figures

![Figure 1](figures/annual_rmse_e40_newdates.png)

**Figure 1.** Error of each year's average map, 2045–2074, for 12 channels, at epoch 40 (alternative start dates).
Line = median of 8 rollouts, band = their range, grey = the final decade used in Figure 3. Blue = Baseline, orange =
Surface inputs hidden, green = Flux inputs hidden.

![Figure 2](figures/annual_rmse_e15.png)

**Figure 2.** The same at epoch 15.

![Figure 3](figures/paired_change_final_decade.png)

**Figure 3.** All 99 channels: the change in error relative to Baseline, final decade, with 95% CIs. Filled = clear
change. Below zero = better.

![Figure 4](figures/z3_by_level.png)

**Figure 4.** Z3 error at every level, final decade. The shaded levels, l15–l17, are recomputed from temperature in
all three runs.

## Tables

- `tables/paired_change_final_decade.md` (and `.csv`): every channel, every comparison, with CI and verdict.
- `tables/annual_rmse_headline.md` (and `.csv`): each run's error for 12 key channels, first five years and final
  decade.

## Limits

- **One training seed per run.** Two checkpoints agreeing is not two seeds. Seed-2 runs are queued:
  - Baseline: `E-eq-hooktrain-e60-seed2`, preemptable 8059774;
  - Surface inputs hidden: `E-eq-hooktrain-sfcmask-e60-seed2`, capacity 8059773.
- **The upper-level differences are not interpretable from this score.** It penalises a real QBO. A QBO check of the
  epoch-15 rollouts has not been done.

## Reproduce

These jobs re-rolled nothing, and every recomputed number matches the original roll results exactly:
- analysis: debug 8059781, `EZ_ANALYSIS_OK`;
- figures and tables: debug 8060508 and its re-run, `EZ_FIGURES_OK`.

Scripts are in `scripts/`; submit them from `eval-protocol/makani_sfno/`. The run directory is
`runs/makani_eval/ez_fluxdiag_2026-12-04/`, and the code-name glossary is `runs/makani_eval/NAMES.md`.
