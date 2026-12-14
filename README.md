# pedramh-profiling

This repository holds our work on **makani-SFNO**, a neural-network emulator of the E3SM climate model, trained and
run on **ALCF Polaris** (PBS). Earlier phases of the project brought up other weather models (S2S, PanguWeather, SI,
PhysicsNeMo, ACE2) on RCC Midway and Polaris; their code is still here, but makani-SFNO in
[`makani_sfno/`](makani_sfno/) is the current focus.

## 1. Start Here

Read in this order:
1. **[`makani_sfno/docs/2026-12-14_experiments_overview/`](makani_sfno/docs/2026-12-14_experiments_overview/README.md)**:
   every 30-year experiment we have run, one page per study, and the current status.
2. **[`CHANGELOG.md`](CHANGELOG.md)**: what happened, newest first. It holds the measured results, the failed approaches
   and the corrections.
3. **[`makani_bench_report.md`](makani_bench_report.md)**: how fast makani-SFNO trains on Polaris. It covers why
   production moved from 128 nodes to few, how we put makani on Slingshot, and the current 4-node configuration.
4. **[`polaris_pbs_notes.md`](polaris_pbs_notes.md)**: the durable Polaris reference (cluster facts, queues,
   environment repair). If another document disagrees with it on a cluster fact, the notes win.
5. **[`CLAUDE.md`](CLAUDE.md)** and **[`DESIGN.md`](DESIGN.md)**: how we work here, and what and why.

## 2. Where the Current Work Is

Our current best model is **the December model at epoch 40**. It was trained from scratch for 40 epochs on 4 Polaris
nodes, with a global batch of 32 (16 GPUs × 2), in about 7.7 hours. Two physical constraints are built in. The heights
of the three lowest model levels are computed from temperature instead of predicted (*the height fix*). The global
dry-air mass is held fixed during simulations (*the dry-air correction*). Over 30-year simulations it beat our previous
best model on 16 of the 99 output fields, with none worse. The overview explains both constraints and every
experiment behind them.

One result is worth knowing before planning any training. At a fixed batch size, adding nodes made training slower,
so production moved from 128 nodes to one node and later to four. One node gave 16× the optimizer updates at about
20% of the node-hours of the 128-node run; [`makani_bench_report.md`](makani_bench_report.md) has the measurements.

Two second training runs with a new random seed (jobs 8059774 and 8059773) are in progress. They test whether a variant
that hides four surface variables from the network's inputs is a real improvement.

## 3. Data

The E3SM data are not in this repository. They live on Eagle:

| what | path on Polaris |
|---|---|
| E3SM archive (HDF5) | `/eagle/lighthouse-uchicago/members/jesswan/AI4SRM/data/E3SMv3_SSP245AMIP_CTL_SST0051_REST0101/h5/plev_data` |
| makani training pack (101 fields; train 2015–2044, validation 2045–2047, test 2048–2049) | `/eagle/projects/lighthouse-uchicago/members/mehta5/data/e3sm_makani_alldata_production` |
| makani training runs and checkpoints | `/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/e3sm_mn_scaling/<run>/` |
| training timing tables | `/eagle/projects/lighthouse-uchicago/members/mehta5/bench/` |

`source polaris_env.sh` sets the same paths as `$E3SM_ROOT` (the E3SM archive) and `$MEMBER_ROOT` (your own
directory under `members/`; the paths above are for `mehta5`). The scripts use these variables, so they work for any
member.

Each training config sets the data paths and the normalisation statistics; the launcher fills them in from `PACK`.

## 4. Environment

There is no installable package. Everything runs inside a PBS job, or an interactive allocation on a compute node,
never on a login node:

```bash
source polaris_env.sh                              # cluster paths
source makani_sfno/polaris/polaris_makani_env.sh   # makani settings, defines $SFNO_VENV
source "$SFNO_VENV/bin/activate"                   # the makani virtual environment
```

Launch Python with `python -m torch.distributed.run`, not bare `torchrun` (the virtual environment has none, so the
name resolves to the wrong Python), and never with `srun`. Every job needs `-A lighthouse-uchicago` and
`-l filesystems=home:eagle`; the launcher scripts already carry both. Queues and limits are in
[`polaris_pbs_notes.md`](polaris_pbs_notes.md).

## 5. What the Model Reads and Predicts

The model takes **105 inputs** and predicts **99 outputs**, one step 6 hours ahead:
- **98 atmospheric fields** are both inputs and outputs. Eight are surface variables: surface pressure `PS`, sea-level
  pressure `PSL`, 2-m temperature `TREFHT`, 2-m relative humidity `RHREFHT`, 10-m wind speed `U10`, column water vapour
  `TMQ`, and the net solar fluxes `FSNT` and `FSNTOA`. The other 90 are five variables on 18 levels: `T`, `U`, `V`,
  `RELHUM` and `Z3`, from level 0 (model top) to level 17 (next to the ground).
- **Precipitation** (`PRECT`) is an output only and is never fed back.
- **7 prescribed fields** are inputs only, refreshed from data at every step: land–sea mask, topography, glacier
  cover, natural vegetation, sea-surface temperature, sea ice and incoming sunlight.

Three things silently produce wrong output if ignored:
1. **Inputs are normalised** with the pack's `global_means` and `global_stds`, in exactly the channel order of the
   pack's `metadata/data.json`. The checkpoint does not carry these.
2. **The network outputs the full next state**, in normalised units, not a change to add to the input. The config's
   `target: tendency` setting is never read.
3. **The prescribed fields must be refreshed from data at every step.** The model does not predict them.

## 6. How to Run the Best Checkpoint

### 6.1 Run a Simulation

The best checkpoint is epoch 40 of the December model:

```bash
RUN=/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/e3sm_mn_scaling/ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1
CKPT=$RUN/training_checkpoints/ckpt_mp0_v39.tar     # v39 = epoch 40 (file numbers start at 0)
OUT=<a directory of your own>                       # where the averaged weights and the simulation are written
```

On a compute node, with the environment from section 4, first extract the averaged (EMA) weights, which are the ones
we simulate. Then run a simulation, here from 1 October 2044 to the end of 2049 (7,667 steps of 6 hours):

```bash
cd makani_sfno
python scripts/extract_ema_ckpt.py --ckpt $CKPT --out $OUT/ema_e40.tar

python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/climate_rollout.py \
    --run-dir $RUN --ckpt $OUT/ema_e40.tar \
    --start 2044 1092 --n-steps 7667 --score-start 2045 0 --member-id m00 \
    --z3-hypso-levels 15,16,17 --dry-air-fix on \
    --out $OUT/m00.nc
```

- `--z3-hypso-levels 15,16,17` applies the height fix, and `--dry-air-fix on` applies the dry-air correction. **Always
  pass both for this model.** It was trained to rely on them.
- Success is the line `CLIMATE_ROLLOUT_OK` in the log, not the exit code.
- For an ensemble, run several members with different `--start` frames, for example `1092 + 16 × i`, which is how our
  30-year tests pick their 8 start dates.
- The 30-year simulations in the overview go past 2049 by repeating the 2049 forcing. They use a wrapper outside this
  repository, `/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_eval/longroll_2026-11-11/longroll_rollout.py`.

### 6.2 Train the Same Model Again

The whole recipe is in [`makani_sfno/polaris/submit_december_model.sh`](makani_sfno/polaris/submit_december_model.sh),
so a new run needs only a name:

```bash
cd makani_sfno
DRY_RUN=1 bash polaris/submit_december_model.sh <new_run_name>   # print the qsub command, without submitting
bash polaris/submit_december_model.sh <new_run_name>             # submit
```

The run is written to
`/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/e3sm_mn_scaling/<new_run_name>`. The
script refuses a name that already exists, because the launcher would resume that run instead of starting a new one.
Each setting in the script has a comment saying what it does. A few can be changed from the command line without
editing the script:

```bash
SEED=2 bash polaris/submit_december_model.sh december_seed2                   # a second seed
EPOCHS=60 WALL=20:00:00 bash polaris/submit_december_model.sh december_e60    # three learning-rate cycles
QUEUE=preemptable bash polaris/submit_december_model.sh december_preempt      # another queue
INPUT_MASK_CHANNELS=TMQ:PSL bash polaris/submit_december_model.sh december_hide2   # hide two inputs (section 6.3)
```

`EXTRA_VARS="NAME=value,NAME=value"` passes any other launcher setting. Training takes about 7.7 hours, and success
is the line `MAKANI_MN_SCALING_OK` in the job's log. The job may then sit idle at exit until its time limit; once the
log shows the last checkpoint and the line `Total training time`, it is safe to cancel it with `qdel`.

### 6.3 Choosing Channels: All, Fewer, or Hidden Inputs

The channels are fixed when a model is trained. A trained checkpoint cannot be given more or fewer channels at
simulation time, so each of these needs a new training run.

| you want | how |
|---|---|
| **all channels**, including the two soil fields `SOILWATER_10CM` and `TSOI_10CM` (101 outputs) | `CONFIG_YAML=e3sm_alldata_full.yaml bash polaris/submit_december_model.sh <name>` |
| **the standard set**, without the soil fields (99 outputs, as in the December model) | `CONFIG_YAML=e3sm_alldata_nosoil.yaml` |
| **remove a field completely** (neither read nor predicted) | Copy `makani_sfno/polaris/e3sm_alldata_nosoil.yaml`, add the field to `dropped_channel_names`, delete it from `channel_names` (keeping the order), and lower `n_state_channels` by one per field. Pass the copy's name as `CONFIG_YAML=<copy>.yaml`. The pack and statistics stay the same, and the launcher's `channel_subset_gate.py` stops the job if the list does not match the pack. |
| **hide an input but still predict it** | `INPUT_MASK_CHANNELS=TMQ:PSL:TREFHT:RHREFHT` (colon-separated). The input is replaced by its long-term average at each grid point; the field is still predicted and still counts in the loss. The setting is saved in the run's config, so simulations apply it automatically. |
| **stop a field counting in the loss** | Add it to `LOSS_ZERO_CHANNELS` in the script (keep `Z3_l15:Z3_l16:Z3_l17`). The field is still predicted. |

Results from models with different channel sets are not directly comparable: compare them on the fields they share.

## 7. Contributing

`main` is protected: changes go in by pull request, with one review. Work on a branch:

```bash
git clone git@github.com:rcc-uchicago/pedramh-profiling.git
cd pedramh-profiling
git checkout -b <name>/<topic>
git add <paths>                    # stage by path; `git add -A` sweeps up logs and scratch files
git commit -m "<what changed>"
git push -u origin <name>/<topic>  # then open a pull request into main
```

Older branches that split from `main` before October conflict with it, because `main` holds the October
integration as one squashed commit (#23). Merge such a branch with the tag `archive/integrate/makani-2026-10-14`,
which preserves that history, then apply the result onto `main` before opening a pull request. Finished experiment branches are kept as
tags named `archive/<branch>`, and `git checkout -b <branch> archive/<branch>` restores one.

Four directories are `git subtree`s (`makani_sfno`, `physicsnemo_sfno`, `physicsnemo_ai_rossby`, `PanguWeather`). Keep
edits there small and contiguous, so a future `subtree pull` can merge them.

Never commit secrets or large binaries (checkpoints, `.h5`, `.nc`, `.npy`): the `.gitignore` blocks them.
