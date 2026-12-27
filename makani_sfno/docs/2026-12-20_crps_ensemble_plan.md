# CRPS ensemble trained from scratch: plan and pre-registered tests

**Written** 2026-12-20 for a fine-tune. **Rewritten 2026-12-22** for the run that was actually
submitted: a from-scratch training run, job 8081428. The user chose it on 12-20 ("fine-tuning
is not worth it, just submit to capacity"). The rewrite was made before 8081428 started, so no
result of this run exists. **Amended 2026-12-25**, still before it started (§8): T1's source label,
T4a's thresholds and the adoption rule. Every bar marked *(prereg)* is fixed here and is not to be moved
afterwards (CLAUDE.md #1, #11). A run that misses a bar is reported as missing it. The
amendment log (§8) lists what changed from the 12-20 version.

## 0. In one paragraph

The December model (`ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1`) is our best deterministic
makani-SFNO on E3SM:
- 99 outputs;
- no soil;
- height fix at levels 15-17;
- 40 epochs;
- l2 loss.

Squared error rewards the conditional mean, which is smooth. Such a model under-represents
variability, damps small scales, and cannot be expected to produce the tails a climate emulator
of rare events needs.

*Status note, 2026-12-27 (changes no bar; logged in §8).* The paragraph above is the expectation
of 12-20. Measurements since then support it in part:
- **Small scales are damped.** In both training runs of the December recipe, rain variability is
  0.88 / 0.87 of E3SM's in spherical-harmonic degrees 10-39, 0.70 / 0.69 in degrees 40-59 and
  0.49 / 0.48 in degrees 60-88 ([spectra readout](2026-12-26_spectra_prereg.md)). This is
  consistent with smoothing by the squared-error loss; a spectrum does not prove the cause.
- **The rain tail is too narrow; the other tails are not.** In five extremes scorecards (two
  training runs of the December recipe, one of them also at epoch 60, and two with four surface
  variables hidden), the rain tail is about 10 % too narrow in all five (tail-width index
  0.88-0.91; DAMPED in four, OK in one because the bar is 0.90). The temperature, wind and
  pressure tails have about the right width in all five (0.96-1.02)
  ([extremes page](2026-12-22_december_extremes/README.md#five-scorecards-added-2026-12-27)).

So the premise holds for small scales and for the rain tail, and not for the temperature, wind
and pressure tails.

The run here trains the **same recipe and schedule from random weights as a 2-member
ensemble**:
- each member gets the same input plus its own **diffusion noise** (8 extra input channels);
- the set of forecasts is scored with an almost-fair **CRPS** plus a **spectral CRPS**, as in
  FourCastNet 3.

Because the start (random), the data, the schedule and the seed match the December run, the
comparison isolates the **objective plus noise**. The fine-tune version of this plan
(warm-starting the December weights) was dropped and is not run.

## 1. What is trained

| | December model | CRPS from scratch (`polaris/e3sm_crps_scratch.yaml`) |
|---|---|---|
| start | random init, seed 1 | random init, seed 1 (encoder 105 + 8 noise inputs) |
| members per sample | 1 | **2** (`ensemble_size`) |
| loss | l2, constant channel weights | **`ensemble_crps`** (`skillspread`, alpha 0.95) + **`ensemble_spectral_crps`** at relative weight 0.1 (same kernel and alpha), constant channel weights |
| noise | none | `input_noise`: diffusion, concatenate, 8 channels, sigma 1, uncentered, **kT 1.2322e-4 = 100 km on every channel** (the user's choice, 12-22; FCN3 instead gives each channel its own scale, 50 to 6400 km), lambd 1 (one 6-h step) |
| rollout depth | `MULTISTEP=5` | same |
| height fix | Z3 l15-17 from T, weight 0 | same |
| precision, EMA, optimizer | fp32, EMA 0.9995, AdamW beta2 0.95, clip 32, wd 0 | same |
| batch | 16 GPUs x 2 = 32 | 16 GPUs x 1 sample x 2 members = **16** samples (memory) |
| samples per epoch | 43,776 (1,368 updates) | 43,776 (**2,736** updates) |
| lr schedule | 2e-3 peak, CosineAnnealingWarmRestarts T_0 20, 3 warmup epochs from 1 % | same |
| epochs | 40 | 40 |
| train step | `fast_train_step` on | **off** (the fast path bypasses makani's ensemble loop; the trainer refuses it) |
| activation checkpointing | 0 | **level 3** (`CKPT_LEVEL=3`, set on the launcher line; the yaml value is documentation only) |
| wall | 7.7 h on 4 nodes | about 40 h on 4 nodes (about 1 h per epoch); walltime 64 h |

Two differences are not attributable to the objective and are named so that no result is
read as if they were:
- **The batch is 16, not 32**, so there are twice as many updates at the same learning rate.
- **Activation checkpointing** recomputes the forward pass. It changes memory, not numerics.

## 2. Files

| file | role |
|---|---|
| `polaris/e3sm_crps_scratch.yaml` | the config (§1) |
| `polaris/polaris_crps_scratch.pbs` | 4 nodes, capacity: renders the yaml, runs the production launcher, then reads the log out (`CRPS_SCRATCH_OK`). A watchdog stops it on a non-finite loss (`ERROR LOSS_NONFINITE`), or 10 min after `Total training time` (`POST_TRAIN_HANG_KILLED`). |
| `polaris/polaris_crps_smoke.pbs`, `polaris/e3sm_crps_smoke.yaml` | the gate smoke: unit tests, warm-start widening, ensemble smoke, and deterministic equivalence with main |
| `polaris/polaris_crps_finetune.pbs`, `polaris/e3sm_crps_finetune.yaml` | the dropped fine-tune; kept, not run |
| `src/sfno_training/trainer/plasim_trainer.py` (`PlasimEnsembleTrainer`) | the ensemble loop on our data contract; prints `ENSEMBLE_TRAINER_READY` and one `ENSEMBLE_EPOCH epoch= members= loss= spread=` line per epoch |
| `scripts/climate_rollout.py --member-seed` | one noise seed per simulation |
| `thirty_year_test/` | the 30-year test (§4); `SEED_BASE` gives simulation i seed SEED_BASE + i |
| `thirty_year_test/extremes.py` | the extremes scorecard T4 uses (its own pre-registration: `docs/2026-12-22_extremes_scorecard_prereg.md`) |

## 3. Gates already passed (12-20/21, on Polaris compute nodes)

- **8081429 `ALL_GATES_OK`.**
  - Unit tests: 118 passed.
  - Warm-start widening: bit-for-bit.
  - Ensemble smoke passed.
  - The deterministic December recipe, this code vs main bdf914b6: maximum relative difference
    0.0, under the user's 1e-6 relative threshold (bitwise identical, reported as information).
- **8080677 `CRPS_SCRATCH_OK`.** 1 node, 40 steps, 2 epochs.
  - Checkpointing level 3 confirmed.
  - Peak memory 23.75 GB PyTorch + 7.97 GB other.
  - 1.1-1.2 s/step; loss 0.865 -> 0.569; spread > 0.
- **8081426 resume.** Epoch 3 continued from the epoch-2 checkpoint (`resumed=1`).

## 4. How to run and score

    qsub -q preemptable -r y -l walltime=64:00:00 polaris/polaris_crps_scratch.pbs    # job 8081428, as submitted 12-21

On 12-21 it was moved with `qmove` to `capacity`, where it waits. (The script's own header
says 96 h on capacity. 64 h was chosen for preemptable, whose maximum is 72 h.) A resume uses
the same line with the same `RUN_NUM`. The PASS token is `CRPS_SCRATCH_OK` in
`makani_crps_scratch.o8081428`. The run lands in
`$MEMBER_ROOT/runs/makani_mn_scaling/e3sm_mn_scaling/crps-scratch-ens2-noise8-e40-seed1/`.

Scoring uses the existing 30-year test. The run config has `input_noise`, so the test passes
seed 1000 + i to simulation i, and 1008 to the smoke. `--extremes-compare-to` points at the
December model's scorecard (seed 1) and adds the change of every metric against it. The `T4a=` it
prints is the rule from before the 2026-12-25 amendment, not the test: read T4a from the three R
values against the table in §5. T4b is computed with or without the option.

    bash thirty_year_test/submit_thirty_year_test.sh --run crps-scratch-ens2-noise8-e40-seed1 --epoch 40 --extremes \
        --extremes-compare-to $MEMBER_ROOT/runs/makani_eval/thirty_year_tests/E-eq-hooktrain-e40-extremes-1222/extremes \
        crps_scratch_e40

Each start date then carries one noise member, so the 8 simulations are 8 ensemble members on
8 dates. **Not built yet:** several noise members per start date (needed by T2). Until it
exists, T2 is not run and is reported as such.

## 5. Pre-registered acceptance tests

- **Reference:** the December model at epoch 40 (EMA weights), scored the same way: 8 start
  dates (alt), years 2045-2074 against the E3SM 2015-2044 climate.
- **Truth:** E3SM.
- **Channel medians** are over the 99 common channels.

**T0 — mechanics.** All of the following must hold before anything is scored:
- `CRPS_SCRATCH_OK`;
- 40 `ENSEMBLE_EPOCH` lines, each with a finite loss and spread > 0;
- 8 of 8 simulations finish 30 years with no non-finite field.

(The 12-20 clause "spread 0 at step 0" applied to the zero-widened warm start and is dropped:
from random weights the members differ from the first step.)

**T1 — 30-year climate not worse than seed noise.** The 30-year test's headline: the median,
over fields, of the change in the final-decade error against the December model.
- **Pass: median change <= +2.65 %** *(prereg)*. This is the bar the user set for this kind of
  comparison. 2.65 % is one seed pair of the **hidden-surface-inputs** recipe at epoch 40 (seed 2
  against seed 1; job 8062174), not of the December recipe.
- **Also: no channel class worse by more than 5.3 %** (surface, T, U, V, Z3, RELHUM, PRECT).
- **Reported beside it:** the December recipe's own seed pair differs by +1.43 % (seed 2 against
  seed 1, epoch 40: 0 fields better, 20 worse; job 8089894). A median change between +1.43 % and
  +2.65 % meets the bar, but is larger than the one seed difference measured for this recipe.
- **Predicted:** PRECT and near-surface classes improve; upper-level U and Z3 unchanged within
  noise.

**T2 — spread-skill.**
- **Setup:** from 32 initial conditions in 2045-2046, 8-member noise ensembles rolled 20 steps
  (5 days).
- **SSR** = RMS ensemble spread / RMSE of the ensemble mean, area-weighted, with the
  `sqrt((E+1)/E)` correction.
- **Pass: channel-median SSR in [0.7, 1.3] at every lead from 24 h to 120 h** *(prereg)*.
- **Status:** needs the multi-member rollout tool (§4); not run until it exists.

**T3 — spectra.** Power spectra of the 30-year simulations, per channel, averaged over years
21-30, against E3SM:
- **(a)** power at degree l > 60 divided by truth's;
- **(b)** (a) over years 1-5, divided by (a) over years 26-30.

**Pass:** channel-median |log (b)| <= log 1.1, and channel-median (a) in [0.7, 1.3] and closer to 1 than
the December model's by more than seed noise *(prereg)*. The margin, fixed 2026-12-26 before any
spectrum existed: with m the channel-median (a), D = |ln m|, D_dec the mean D of the December recipe's two
seeds, and u the RMS over the 99 channels of ln (a)(seed 2) - ln (a)(seed 1), T3 (a) passes if D < D_dec - 2u,
or if m is in [0.9, 1.1] and D <= D_dec + 2u. "Degree l > 60" means 61-88: above 89 the transform is
only approximate on this grid. **Status:** the tool is `thirty_year_test/spectra.py` (branch
`feat/spectra-tool`, rules in `docs/2026-12-26_spectra_prereg.md`); its first run fills in D_dec and u.

**T3 values, filled in 2026-12-27 from the first run (2026-12-26, jobs 8093686 and 8093714; no rule changed):**
D_dec = 0.911 and u = 0.0886 (`t3_margin` in `runs/makani_eval/spectra_2026-12-26/score/spectra.json`).
- The December recipe's two training runs have m = 0.404 and 0.400, so both fail (a). For (b) they
  have 0.003 and 0.003 against the bar of ln 1.1 = 0.095, so both pass (b).
- With these values, D < D_dec - 2u means m between 0.480 and 2.08. Every m in [0.7, 1.3] meets
  that, so the range [0.7, 1.3] is the part of T3 (a) that binds: the CRPS model passes (a) if its
  m is at least 0.7 and at most 1.3.
- T3 has not been run on the CRPS model.

**T4 — tails, now defined through the extremes scorecard.** The scorecard
(`thirty_year_test/extremes.py`, its own pre-registration) computes three things per metric
from the 8 simulations' daily fields against E3SM 2015-2044:
- **R:** the area-weighted RMS of the model-minus-E3SM map, divided by E3SM's own sampling
  noise (odd vs even years, scaled to the sample sizes). Classes: CONSISTENT R <= 1.5,
  BIASED 1.5 < R <= 3, POOR R > 3.
- **TI**, the tail-width index: model tail width / E3SM tail width, area-weighted median over
  cells. Classes: DAMPED < 0.9, OK 0.9-1.1, INFLATED > 1.1.
- **The three gated metrics:** TX q99.9 (daily-maximum 2-m temperature), TN q0.1 (daily-minimum
  2-m temperature) and PR q99.9 (daily precipitation).

T4 has two parts:
- **T4a (relative, used in the outcome matrix): each of the three R values below its threshold**
  *(prereg)*. The threshold is 2 noise units below the mean ln R of the December recipe's two
  seeds. The noise unit is the RMS, over the 22 metrics, of ln R(seed 2) - ln R(seed 1) =
  0.045. It comes from one pair of seeds and pools metrics that move together, so it is rough. The
  hidden-surface-inputs recipe's seed pair gives 0.067 by the same formula, and its TN q0.1
  differs by 0.154 in ln R, more than the 0.090 margin used here: a new seed alone can cross the
  TN threshold. (That pair is `E-eq-hooktrain-sfcdiag-s1-e40-extremes-1224`, scoring job 8090704, and
  `E-eq-hooktrain-sfcdiag-s2-e40-extremes-1224`, scoring job 8090864; source added 2026-12-27.)

  | metric | December, seed 1 | December, seed 2 | R must be below | worse if above |
  |---|---|---|---|---|
  | TX q99.9 | 3.13 | 3.10 | **2.84** | 3.40 |
  | TN q0.1 | 2.26 | 2.45 | **2.15** | 2.57 |
  | PR q99.9 | 1.80 | 1.87 | **1.68** | 2.01 |

  - The printed values are the bars. Compare the unrounded R from `extremes/extremes.json` with them,
    not the two-decimal log line.
  - If T4a fails, class each metric: below the threshold is better; above the last column (2 noise
    units above the two-seed mean) is worse; anything between is no clear change. A failed T4a means
    that no gain beyond seed noise was shown on all three metrics, not that the tails are unchanged.
  - `extremes.py --compare` still prints the old T4a (R <= the reference's, no margin) and stores it in
    `extremes_comparison.json`. Its FAIL is also a fail here; its PASS decides nothing.
- **T4b (absolute, "extremes-ready"): all three CONSISTENT (R <= 1.5) and TI of TX, TN and PR
  in [0.9, 1.1]** *(prereg)*.
  - Reported as a verdict of its own. It does not block adoption, because the December model is
    expected to fail it too (scorecard predictions).
    Update 2026-12-27: it did fail (`extremes_ready=NO` in both training runs of the December recipe).
- **Reported, not gated:** the other 19 scorecard metrics, the 12-region table, and the change
  of each against the December model.

**T5 — weather skill is not lost.** On the 32 initial conditions of T2: the ensemble mean's
RMSE at 24 h and 120 h, channel median.
- **Pass: within +5 % of the December model's RMSE** *(prereg)*.
- **Status:** needs the same multi-member tool as T2.

**Outcome matrix.**
- **T0 + T1 + T4a pass:** a candidate, not yet the default; plan the 4-member run. **Adopt it as the new
  default only when T2, T3 and T5 have also been run and pass.** T4b says whether extremes are
  ready for the SRM extremes test.
- **T0 + T1 + T4a pass but T2, T3 or T5 fails:** do not adopt; report each one that failed.
- **T1 passes but T4a fails:** the objective did not buy tails at this noise. The next arm is
  the noise (FCN3's multi-scale kT list, or a larger sigma), not the loss.
- **T1 fails:** do not adopt. Report which classes regress, and whether the loss at epoch 40 was
  still falling.

The tools for T2 and T5 do not exist yet. T3's tool exists and has been run on the December recipe only
(2026-12-26; values under T3 above), not on the CRPS model. Until all three have been run on it, the
verdict says so, and the December model stays the default.

## 6. Cost

- **Training:** 4 nodes x about 40 h, about 160 node-hours (about 5x the December model's 31).
- **Each 30-year test:** about 35 min on one node.
- **The extremes scorecard:** one more debug hour, plus about 14 GB of daily fields per
  simulation, deleted after scoring unless kept.
- **Eagle:** 44.85 of 53.69 TB used on 12-22.

## 7. Still to verify on the GPU

1. Throughput at 4 nodes. The 40 h figure is the 1-node smoke's step time scaled, not a
   measurement.
2. That the EMA weights of an ensemble run extract and roll out like the December model's
   (`extract_ema_ckpt.py` on a checkpoint with noise inputs). The 30-year test's smoke step
   shows it first.

## 8. Amendment log

- **2026-12-22**, before 8081428 started. Rewritten from the fine-tune plan to the from-scratch
  run:
  - §0, §1, §2 and §4 now describe what was submitted.
  - T0 drops "spread 0 at step 0".
  - T2 and T5 are marked as needing a tool that does not exist yet; T3 likewise.
  - **T4 is redefined through the extremes scorecard, with an absolute bar (T4b) added.** The
    12-20 T4 used the RMS log-ratio of daily-mean quantiles, relative to the December model
    only.
  - The outcome matrix gains T4a and refers to epoch 40.
  - The noise length is recorded as the user's choice (100 km).
- **2026-12-22**, after a 2-agent review, still before 8081428 started. §4 now:
  - shows the actual submission line (preemptable, 64 h) and the move to capacity;
  - adds `--extremes-compare-to` to the scoring command, without which T4a is not computed.
- **2026-12-25**, approved by the user, before 8081428 started (still queued, 0 time used), and checked
  by three reviewers. Reasons: near-ties on T1 and T4a could not be interpreted, and the 30-year tests
  alone do not show ensemble spread, spectra or weather skill.
  - **T1:** superseded: "2.65 % is the seed-to-seed spread of the December recipe". It is the
    hidden-surface-inputs recipe's. The December recipe's own seed difference (+1.43 %) is added. The
    bar itself is unchanged.
  - **T4a:** superseded: "each of the three R values <= the December model's". Replaced by stricter
    thresholds with a seed-noise margin, from the December recipe's seed-1 and seed-2 scorecards
    (`E-eq-hooktrain-e40-extremes-1222`, jobs 8083535 and 8083586;
    `E-eq-hooktrain-s2-e40-extremes-1224`, jobs 8089894 and 8090098).
  - **Outcome matrix:** superseded: "T0 + T1 + T4a pass: adopt as the new default" and "T2, T3 and T5
    join the matrix when their tools exist". Adoption now also needs T2, T3 and T5 run and passed.
  - **§4:** the note on `--extremes-compare-to` no longer says that the tool computes T4a.
  - The training config, the queued job and its frozen code tree are unchanged.
- **2026-12-26**, approved by the user, before 8081428 started and before any spectrum existed:
  - **T3 (a):** superseded: "closer to 1 than the December model's", which had no noise margin. The margin
    rule is in §5. It is stricter, except that a model within 10 % of E3SM no longer has to beat a December
    model that is also near 1.
  - The degrees are capped at 88, and the tool's status is updated.
- **2026-12-27**, before 8081428 started (still queued on `capacity` when last checked, 2026-12-27 06:02 UTC). No
  rule, bar or threshold changed:
  - **§0:** a status note under the opening paragraph says what has been measured of its premise: small scales
    damped, the rain tail about 10 % too narrow, the temperature, wind and pressure tails about the right width.
  - **T3:** the values from the first spectra run are filled in (D_dec = 0.911, u = 0.0886; December m = 0.404 and
    0.400), with the consequence that the range [0.7, 1.3] is what binds. The sentence after the outcome matrix
    now says that T3's tool has been run on the December recipe.
  - **T4:** the two scorecards behind the 0.067 are named, and T4b notes that the December model did fail it.
