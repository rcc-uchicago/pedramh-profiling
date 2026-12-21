# CRPS ensemble fine-tune of the December model — plan and pre-registered tests

**Date:** 2026-12-20. **Status:** written before any GPU run; nothing below has been
measured yet. Every number marked *(prereg)* is a bar fixed now, before the result exists,
and is not to be moved afterwards (CLAUDE.md #1, #11; memory: bitwise is not a hard gate,
a pre-set tolerance decides).

## 0. In one paragraph

The December model (`ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1`, our best deterministic
makani-SFNO on E3SM: 99 outputs, no soil, height fix at levels 15-17, 40 epochs, l2 loss) is
a point forecaster trained with a squared error. That objective rewards the conditional
mean, which is smooth: it under-represents variability, damps the small scales of the
spectrum, and cannot produce the tails that a climate emulator of rare events is for. The
fix FourCastNet 3 uses, and makani ships, is to train an **ensemble**: run the network
several times on the same input with different **noise**, and score the set of forecasts
with the **CRPS** (a proper score for a distribution against one observation) plus a
**spectral CRPS** that scores the spherical-harmonic coefficients directly. We do not
retrain from scratch (FCN3's stage 1 does not fit 40 GiB cards, docs/2026-09-10_fcn3_recipe_vs_ours.md
§4a); we **fine-tune the December weights** for 8 epochs as a 2-member ensemble, starting
from a checkpoint whose encoder has been widened by zero columns for the noise channels, so
the first step of the fine-tune computes exactly what the December model computes and
everything that follows is attributable to the new objective.

## 1. What is trained

| | December model | CRPS fine-tune (`polaris/e3sm_crps_finetune.yaml`) |
|---|---|---|
| start | random init | December EMA weights after epoch 40 (`ckpt_mp0_v39.tar`, `--ema`), encoder widened by 8 zero input columns |
| members per sample | 1 | **2** (`ensemble_size`); 4 needs `MULTISTEP=3`, see §3 |
| loss | l2, squared, constant channel weights | **`ensemble_crps`** (`skillspread` = fair kernel, `alpha` 0.95 = almost fair) + **`ensemble_spectral_crps`** at `relative_weight` 0.1 (same kernel and alpha); constant channel weights kept |
| noise | none | makani `input_noise`: diffusion, 8 channels, concatenate mode, sigma 1, uncentered (§3 assumption) |
| rollout depth in training | `MULTISTEP=5` (n_future 4) | same |
| height fix / loss-zero channels | Z3 l15-17 from T; Z3_l15-17 weight 0 | same |
| precision, EMA, optimizer | fp32, EMA 0.9995, AdamW beta2 0.95, clip 32 | same |
| batch | 16 GPUs x 2 = 32 | 16 GPUs x 1 x 2 members = **16** samples (memory: `(n_future+1)*b*E <= 13.76`) |
| lr schedule | 2e-3 peak, CosineAnnealingWarmRestarts T_0 20, 3 warmup epochs from 1 % | **2e-4** peak, 1 warmup epoch from 10 %, one CosineAnnealingLR to 1e-6 over 7 epochs |
| epochs | 40 (two LR cycles) | **8** full passes over 2015-2044 (~21.9 k updates; FCN3 stage 2: 5,040 steps at 32 x 2) |
| train step | `fast_train_step` on, `no_host_sync_fwd` on | **both off** (stock makani loop; the fast path bypasses the ensemble loop, §3) |
| wall estimate | 7.7 h on 4 nodes | 5-8 h on 4 nodes (stock step, E=2, n_future 4); walltime 16 h |

Why a lower lr and a short schedule: the run changes the objective and adds inputs the
network has never seen; the first updates are a transient the deterministic skill has to
survive, so the rate is a tenth of the December peak (FCN3's own final fine-tune drops to
4e-6 for 4 epochs). Eight epochs is enough updates for the spread to form (the noise
columns start at exactly zero and must be learned) while keeping the whole run inside one
capacity slot and the cost comparable to one December LR cycle.

## 2. Files

| file | owner | role |
|---|---|---|
| `polaris/e3sm_crps_finetune.yaml` | WP3 | the fine-tune config (§1); root key = basename; `{{WARMSTART_CKPT}}` rendered by the PBS |
| `polaris/e3sm_crps_smoke.yaml` | WP3 | the same body at smoke size; the smoke PBS refuses to run if it drifts from the fine-tune body outside the eight smoke-size keys listed in its header |
| `polaris/polaris_crps_smoke.pbs` | WP3 | 1 node, debug, 1 h: unit tests, warm-start check, ensemble smoke, deterministic equivalence (§4) |
| `polaris/polaris_crps_finetune.pbs` | WP3 | 4 nodes, capacity, 16 h: builds the warm-start checkpoint if missing, renders the yaml, runs the production launcher with the December knobs + the fine-tune overrides, reads the log out (§3) |
| `polaris/polaris_makani_multinode_scaling.pbs` | existing | the production launcher both PBS scripts call inline (as `polaris_g_smoke.pbs` does); `CONFIG_YAML` absolute, root key renamed to `e3sm_mn_scaling` |
| `polaris/e3sm_alldata_nosoil.yaml` | existing | the December config; the smoke's equivalence arms run it unchanged |
| `scripts/warmstart_ensemble_ckpt.py`, `sfno_training.models.warmstart.expand_input_channels` | WP2 | widen the encoder by K zero input columns |
| `sfno_training/trainer/plasim_trainer.py` (`PlasimEnsembleTrainer`) | WP1 | the ensemble loop on our data contract; the `ENSEMBLE_STATS` log line (§4) |
| `tests/` | WP4 | unit tests the smoke runs with `-k "ensemble or crps or warmstart or noise"` |
| `thirty_year_test/submit_thirty_year_test.sh` | existing | the 30-year climate test and its December comparison (§5) |

## 3. How the pieces fit, and what this package assumes of the others

**Launcher.** Both PBS scripts reuse `polaris_makani_multinode_scaling.pbs` rather than
copying it: it owns the fabric pins, the health preflight, the `-v` -> yaml rendering and
the `MAKANI_MN_SCALING_OK` contract, and `submit_december_model.sh` documents every knob
(`build_settings`). Two launcher behaviours matter here:

1. `FAST_TRAIN_STEP` defaults to 1 and is written over the yaml's `fast_train_step`. The
   known blocker: `PlasimTrainer.train_one_epoch` runs `_fast_epoch_body` when the flag is
   set and never reaches `EnsembleTrainer.train_one_epoch`, so an ensemble run would train a
   single member under a loss that is algebraically MAE. **Both PBS scripts pass
   `FAST_TRAIN_STEP=0 NO_HOST_SYNC_FWD=0` and gate on the launcher's
   `TRAIN_STEP_DEFAULTS ... FAST_TRAIN_STEP=0 NO_HOST_SYNC_FWD=0` line.** Assumed: WP1 does
   *not* make the fast path ensemble-aware in this round; if it does, the knobs stay off
   until an equivalence check on the ensemble path says otherwise (CLAUDE.md #6).
2. `n_future` is CLI-only (`train_plasim` sets it from `--multistep_count`), so the depth is
   `MULTISTEP=5` on the launcher line, never in the yaml.

**Warm start.** The yaml carries `warm_start_ensemble_from: <widened ckpt>` (the shared
contract key) **and** the PBS passes the same file as `PRETRAINED_CKPT`, which the fork
already loads with `Driver.restore_from_checkpoint(..., checkpoint_mode="legacy",
strict=True)` before the EMA shadow is built and logs `warm-start: loaded weights from`.
Both PBS scripts gate on that line, so the run cannot silently start from random weights if
either mechanism is a no-op. Loading the same weights twice is harmless. Assumed of WP2: the
widened file keeps makani's legacy layout (`model_state` with the source's keys) so the
strict load accepts it; the PBS state-dict check (§4, section 1) verifies the widening
itself. Assumed of WP1: `warm_start_ensemble_from`, if implemented separately, logs the same
`warm-start: loaded weights from` line, and is skipped when `params.resuming` is true.

**Noise.** makani's preprocessor reads one key, `input_noise` (`Preprocessor2D.__init__`):
`type` white|diffusion|dummy, `mode` concatenate|perturb, `n_channels`, `sigma`,
`centered`, `learnable`, `lmax`, `kT`, `lambd`. `add_noise`/`noise_std` are legacy flat keys
the preprocessor does not read; they stay at the December values. In concatenate mode the
driver adds `n_channels` to `N_dynamic_channels` (`n_noise_chan`), i.e. the network gets 8
extra inputs, which is what the zero-column widening is for. **The fork currently asserts
`input_noise.mode == "perturb"`** (`PlasimTrainer._set_data_shapes`) and overrides
`N_in_channels = n_state + n_forcing`; WP1 must allow concatenate mode and count
`n_noise_chan` there (interface need). If WP2 chooses perturb mode instead, the yaml needs
`mode: "perturb"`, `n_channels` 0 and `N_NOISE_CHAN=0` on the PBS line; nothing else
changes. `centered: false` because antithetic pairs need an ensemble-parallel group of even
size and this run has none (the `ensemble` comm group is size 1; there is no knob in
`train_plasim` to change it).

**Raising the ensemble to 4.** `ENSEMBLE_SIZE=4 MULTISTEP=3` on the fine-tune's qsub line
(the PBS refuses `MULTISTEP*ENSEMBLE_SIZE > 13`, the measured 40 GiB bound at 1 sample per
GPU). That trades rollout depth for members; alternatives are activation checkpointing
(`checkpointing_level`, unmeasured) or an ensemble-parallel group, which needs code.

**Smoke token the trainer must print** (WP1): once every `print_timings_frequency` steps on
rank 0,

    ENSEMBLE_STATS step=<int> loss=<float> spread=<float>

with `spread` the mean over batch, channels and grid of the member standard deviation in
normalised units. The smoke parses the last such line; `CRPS_SMOKE_OK` requires finite loss
and `spread > 0` (the members start identical because the noise columns are zero, so a
positive spread after 60 steps shows the noise is reaching the network and the optimizer is
using it).

## 4. How to run: smoke -> fine-tune -> ensemble 30-year runs

All from `makani_sfno/` on a Polaris login node; never run training outside PBS.

**Step 1 — smoke (1 node, debug, ~40 min).**

    qsub polaris/polaris_crps_smoke.pbs

PASS = `CRPS_SMOKE_ALL_OK 3/3` and `CRPS_UNIT_TESTS_OK` in the `.o<jobid>` file; any
failure is one `ERROR ...` line. The four sections and their tokens:

| section | what runs | token |
|---|---|---|
| 0 | `pytest -k "ensemble or crps or warmstart or noise"` over `tests/sfno_training`, `tests/sfno_ensemble` (CPU, background) | `CRPS_UNIT_TESTS_OK` |
| 1 | `warmstart_ensemble_ckpt.py --src <December v39> --out <widened> --n-noise-chan 8 --ema`, then a state-dict check: every source tensor bitwise present, exactly one tensor widened along its input dimension by 8, source values in the leading slice, zeros beyond | `WARMSTART_EQUIV_OK` |
| 2 | `e3sm_crps_smoke.yaml` through the launcher: 4 GPUs x 1 x 2 members, `MULTISTEP=5`, 60 steps, 1 epoch, EMA, height fix, warm start | `CRPS_SMOKE_OK step= loss= spread=` |
| 3 | the December recipe (`e3sm_alldata_nosoil.yaml`, ensemble_size 1, no noise, fast step on) for 20 steps on this code and on `BASELINE_ROOT` (the pre-change checkout), same seed, `PARAM_HASH=1 PARAM_DUMP=...`; no `ENSEMBLE mode` line in either log; hashes identical, or weights within the pre-set `max|a-b|/(|b|+1e-8) <= 1e-6` *(prereg)* | `CRPS_EQUIV_OK bitwise` / `CRPS_EQUIV_OK within tolerance` |

The widened checkpoint is written to `$MEMBER_ROOT/runs/crps_warmstart/december_v39_ema_noise8.tar`
and reused by the fine-tune. The 1e-6 tolerance is a fallback for a non-bitwise match
only; the fork's own fast-vs-stock check trains bitwise identically, so a tolerance pass
should be investigated (A/A: run the baseline arm twice), not accepted silently.

**Step 2 — fine-tune (4 nodes, capacity, <= 16 h).** Only after step 1 passed on the same
code.

    qsub polaris/polaris_crps_finetune.pbs                      # defaults: 2 members, 8 epochs, lr 2e-4
    qsub -v ENSEMBLE_SIZE=4,MULTISTEP=3 polaris/polaris_crps_finetune.pbs   # 4 members, depth 2

PASS = `CRPS_FINETUNE_OK run=... epochs=8 members=2`. The run lands in
`$MEMBER_ROOT/runs/makani_mn_scaling/e3sm_mn_scaling/december-crps-ens2-noise8-lr2.0E-4-e8/`
with per-epoch checkpoints (`ckpt_mp0_v0..v7`, EMA state inside) and `best_ckpt_ema_mp0.tar`.
A preempted or node-failed job is re-run by PBS (`-r y`) and resumes from the last
checkpoint; the same qsub line resubmits it by hand. The job may idle at exit after `Total
training time` (memory: makani post-train exit hang) — check the token, then `qdel`.

**Step 3 — ensemble 30-year runs.** The 30-year test is the existing tool; a probabilistic
model adds one requirement — **each simulation must get its own noise seed**. makani's
preprocessor seeds the noise from `333 + model rank + ...`, which is the same number in
every single-process rollout, so without a per-member seed all eight simulations of one
checkpoint would see the identical noise stream. Interface need for the inference side:
`climate_rollout.py --noise-seed <int>` (set through `preprocessor.set_rng` /
`set_internal_state`) and `submit_thirty_year_test.sh` passing a distinct seed per start
date (and `--members N` to run N noise members per start date). Then:

    # climate: 8 start dates x 1 noise member each (the December protocol), EMA weights, epoch 8
    bash thirty_year_test/submit_thirty_year_test.sh --run december-crps-ens2-noise8-lr2.0E-4-e8 --epoch 8 crps_ens2_e8
    # spread: 8 start dates x 4 noise members, for the spread-skill and tail tests (§5)
    bash thirty_year_test/submit_thirty_year_test.sh --run december-crps-ens2-noise8-lr2.0E-4-e8 --epoch 8 --members 4 crps_ens2_e8_m4

Until the seed knob exists the climate run is still valid (one member per start date, the
noise differs across the 8 dates only through the state), but the spread tests are not.
Rollouts keep `--height-fix 15,16,17` (default) and the dry-air fix on (default), as the
December model does.

## 5. Pre-registered acceptance tests

Reference = the December model's stored 30-year result (`submit_thirty_year_test.sh
--compare-to december`, 8 start dates, EMA weights, years 2045-2074 against the 2015-2044
climate). Truth = E3SM. All channel medians are over the 99 common channels. Bars are fixed
here *(prereg)*; a run that misses one is reported as missing it, and the bar is not moved.

**T0 — mechanics (must hold before anything is scored).** 8/8 simulations finish 30 years
without a non-finite field; `CRPS_FINETUNE_OK`; the fine-tune's validation loss at epoch 1
is finite and the first `ENSEMBLE_STATS` spread is 0 (identical members at step 0) and
positive thereafter.

**T1 — 30-year climate not worse than seed noise.** The thirty-year test's headline
comparison (the field-by-field error of the 30-year climate against E3SM, summarised as the
test's median error ratio to the reference): **ratio <= 1.0265** *(prereg)*, i.e. not worse
than the December model by more than the seed-to-seed spread of the December recipe (2.65 %,
the seed-noise figure from the long-stability work the user set as the bar). Also: no
channel class (surface, T, U, V, Z3, RELHUM, PRECT) worse than the December model by more
than 2x that, 5.3 %. Predicted direction: PRECT and near-surface classes improve, upper-level
U/Z3 unchanged within noise.

**T2 — spread-skill.** From 32 initial conditions in the test years (2045-2046, one per
month-ish), 8-member noise ensembles rolled 20 steps (5 days). For each lead and channel,
SSR = RMS ensemble spread / RMSE of the ensemble mean (area-weighted, de-biased by the
`sqrt((E+1)/E)` small-ensemble factor). **Acceptance: channel-median SSR in [0.7, 1.3] at
every lead from 24 h to 120 h** *(prereg)*; the deterministic model's SSR is 0 by
construction, so this test can only be passed by the ensemble. Reported, not gated: SSR at
6 h (the noise needs a few steps to grow) and per-class SSR.

**T3 — spectra.** Spherical-harmonic power spectra of the 30-year simulations, per channel,
averaged over years 21-30, against E3SM over the same years and against the December model.
Two numbers per channel: (a) the small-scale energy ratio, total power at degree l > 60
divided by truth; (b) spectral drift, the same ratio over years 1-5 divided by the ratio over
years 26-30. **Acceptance: channel-median (a) in [0.7, 1.3] and closer to 1 than the December
model's; channel-median |log (b)| <= log 1.1** *(prereg)*. The December model's known
failure mode is damped small scales (ratio < 1); this test is designed to see it recover.

**T4 — tails.** Per grid cell, from daily means over years 1-30 of the 8 simulations
pooled: the 99.9th percentile of PRECT and TREFHT and the 0.1th percentile of TREFHT; for
each, the area-weighted RMS over cells of log(model quantile / truth quantile) (PRECT with a
0.1 mm/day floor). **Acceptance: each of the three RMS log-ratios <= the December model's**
*(prereg)*; reported, not gated: the same at the 99th/1st percentiles and for U10 and PSL.

**T5 — weather skill is not lost.** On the 32 test initial conditions of T2, the ensemble
mean's RMSE at 24 h and 120 h, channel median, **within +5 % of the December model's
deterministic RMSE** *(prereg)*; a probabilistic fine-tune that buys spread by destroying the
mean is a regression even if T1-T4 pass.

**Outcome matrix.** T0+T1 pass and T2-T4 all pass: adopt as the new default and plan the
4-member run. T1 passes but T2 or T3 fails: the objective is right and the noise is wrong —
re-run with a larger `sigma` or perturb-mode noise before touching the loss weight. T1
fails: do not adopt; report which classes regress and whether the loss at epoch 8 was still
falling (a longer or lower-lr schedule is the next arm, not a different objective).

## 6. Cost

Smoke: one debug hour. Fine-tune: 4 nodes x 5-8 h = 20-32 node-hours (a quarter to a third
of the December model's 31). Each 30-year test: ~35 min on one node for 8 simulations; the
4-member spread run is four times that and does not fit debug (use preemptable). Eagle
quota: a 30-year simulation is ~9.4 GB and is deleted once scored unless `--keep-simulations`;
the project was at 49.88/50 TB on 11-02, so keep none.

## 7. Open items and assumptions to verify on the GPU

1. The memory bound `(n_future+1)*b*E <= 13.76` was fitted on the deterministic step; CRPS
   adds the pairwise member term and a spherical harmonic transform per member for the
   spectral term. The smoke runs the fine-tune's exact shape (4 GPUs, b=1, E=2, depth 5) so
   an OOM shows there first.
2. The `alpha`/`absolute` kwargs reach makani's constructors through `loss["parameters"]`
   (`LossHandler` unpacks it); the registry names are `ensemble_crps` and
   `ensemble_spectral_crps`. Verified by reading `makani/utils/loss.py`; the unit test
   `test_crps_loss_type_exists_in_makani_registry` guards the names for the older crps yaml
   and should be pointed at this one too (WP4).
3. Whether `channel_weights: "constant"` with `loss_zero_channels` composes correctly on the
   ensemble path (`_apply_loss_zero_channels` was written against the deterministic
   `LossHandler.channel_weights` buffer; the handler concatenates one weight vector per loss,
   so the zeroing must cover both losses' blocks).
4. The ensemble validation pass: makani's `EnsembleTrainer.validate_one_epoch` cycles the
   noise state per member; the fork's per-lead metrics (`spread_var_names=[]`) were written
   for one member. A validation `nan` from zero batches is not a divergence (launcher note).
5. The deterministic equivalence arm's bitwise reproducibility across two checkouts on the
   same node (the fork's fast-vs-stock check says yes).
6. Throughput of the stock step at E=2, depth 5, on 4 nodes — the 5-8 h estimate is a scaling
   of the measured laws, not a measurement; if an epoch exceeds 1.5 h, cut
   `n_train_samples_per_epoch` (FCN3 uses 6,720) rather than the epoch count.
