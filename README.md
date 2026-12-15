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

## 6. How to Use the Best Model

### 6.1 What a Simulation Is

The model predicts the atmosphere 6 hours ahead. A simulation starts from one real state of the atmosphere, taken
from the E3SM data, and predicts the next state. It then feeds that prediction back in to predict the state after,
and repeats this thousands of times. At each step only the prescribed fields (sea-surface temperature, sea ice,
incoming sunlight and the fixed maps) come from the data; everything else is the model's own.

After a couple of weeks, the simulated weather no longer matches the real weather on the same day. That is expected,
so we do not score individual days. We score the climate instead: averages over months and years, compared with the
climate of E3SM itself. A good model stays stable for decades, and its averages stay close to E3SM's.

A simulation therefore writes averages, not every 6-hourly state. Its NetCDF file holds:

| variable | what it holds |
|---|---|
| `monthly_mean` | the mean map of every field for each month (month × field × latitude × longitude) |
| `time_mean` | the mean map of every field over all scored steps |
| `global_mean` | the global average of every field at every step, which shows any drift |
| `first_bad_step` | for each field, the first step at which it went more than 3 (and 10) standard deviations from the climate; −1 means never |
| `snapshot`, `zonal_mean` | single states and zonal averages, only when asked for with `--snapshot-every N` or `--zonal-mean` |

All values are in physical units (Pa, K, m/s and so on).

### 6.2 Run One Simulation

Running a checkpoint (inference) is one job. Submit it from your clone, on a login node; the script only checks the
options and calls `qsub`, and the simulation runs on a compute node:

```bash
cd makani_sfno
bash simulate/submit_simulation.sh -h                       # every option, with its default
bash simulate/submit_simulation.sh -n my_simulation         # check: print the summary and qsub command, submit nothing
bash simulate/submit_simulation.sh my_simulation            # submit; prints the job id and SIMULATION_QUEUED
```

With no options this runs the best checkpoint, epoch 40 of the December model, from 1 October 2044 to 31 December
2049, with both of its fixes, in the debug queue. The job extracts the averaged (EMA) weights, which are the ones we
simulate with, and runs the model on one GPU. A 5-year simulation takes about 5 minutes.

The December model's averaged weights at epoch 40 are also stored ready to use (0.6 GB, bit-for-bit what the job
extracts from `ckpt_mp0_v39.tar`):

```
/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/e3sm_mn_scaling/ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1/training_checkpoints/best_ckpt_ema_mp0.tar
```

`--ckpt <that file>` simulates it directly; any file whose name contains `ema` is used as it is. The results go to
`/eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_eval/simulations/<name>/`:

| file | what it holds |
|---|---|
| `job.log` | the job's log; it ends with `SIMULATION_OK` when the simulation is written |
| `simulation.nc` | the simulation: the averages of section 6.1, and the saved states if asked for |
| `simulation.log` | the simulation's own log |

The options change one thing at a time:

| option | default | what it changes |
|---|---|---|
| `--run NAME\|DIR`, `--epoch N` | the December model, 40 | which training run and which epoch's checkpoint; `--ckpt FILE` names a checkpoint file instead |
| `--raw-weights` | off | use the raw weights instead of their running average |
| `--start DATE` | `2044-10-01` | the starting state, `YYYY-MM-DD` or `YYYY-MM-DDTHH` (HH = 00, 06, 12 or 18), taken from the data, so in 2015–2049 |
| `--end DATE` or `--steps N` | `2049-12-31` | the last state, or the number of 6-hour steps (4 per day). After 2049 the 2049 forcing repeats every year |
| `--score-start DATE` | the next 1 January | where the averages begin; the months before it, while the simulation settles, are not counted |
| `--height-fix LEVELS` | what the run was trained with | the height fix's levels, or `off`. A model trained with it must keep it |
| `--dry-air on\|off\|config` | `on` | the dry-air correction |
| `--save-every N` | 0 (never) | also save the full state every N steps; each saved state is about 16 MB |
| `--zonal-mean` | off | also write zonal means |
| `--queue NAME`, `--walltime` | debug, from the length | the debug queue allows 1 hour, which holds about 30 simulated years; longer simulations need `--queue preemptable` |

For example:

```bash
bash simulate/submit_simulation.sh --run my_new_run --epoch 40 my_new_run_e40                   # your own model
bash simulate/submit_simulation.sh --start 2048-01-15 --steps 56 --save-every 1 forecast_14day  # every state of a 14-day forecast
bash simulate/submit_simulation.sh --end 2144-12-31 --queue preemptable december_to_2144        # 100 years
```

Every job is submitted restartable: after a preemption PBS runs it again, and the simulation starts again from its
first step. To judge a model, use the 30-year test in section 6.5 instead, which runs 8 simulations and scores them.

**Interactively, on a compute node.** The job runs the commands below, which can also be typed into an interactive
session (`qsub -I -A lighthouse-uchicago -q debug -l select=1:system=polaris -l filesystems=home:eagle -l
walltime=1:00:00`), with the environment from section 4:

```bash
RUN=/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/e3sm_mn_scaling/ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1
EMA=$RUN/training_checkpoints/best_ckpt_ema_mp0.tar  # the averaged (EMA) weights of epoch 40, ready to use
OUT=<a directory of your own>                       # where the simulation is written
```

For another epoch, extract its averaged weights first, for example epoch 20 (file numbers start at 0):
`python scripts/extract_ema_ckpt.py --ckpt $RUN/training_checkpoints/ckpt_mp0_v19.tar --out $OUT/ema_e20.tar`, and
pass `--ckpt $OUT/ema_e20.tar` below. Then run a simulation, here from 1 October 2044 to the end of 2049:

```bash
cd makani_sfno
python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/climate_rollout.py \
    --run-dir $RUN --ckpt $EMA \
    --start 2044 1092 --n-steps 7667 --score-start 2045 0 --member-id m00 \
    --z3-hypso-levels 15,16,17 --dry-air-fix on \
    --out $OUT/m00.nc
```

| argument | meaning |
|---|---|
| `--start 2044 1092` | the starting state: the year, and the 6-hourly step within it, counted from 1 January 00:00. Step 1092 is 1 October. |
| `--n-steps 7667` | how many 6-hour steps to run: 7,667 reach 31 December 2049 |
| `--score-start 2045 0` | the averages begin on 1 January 2045, so the first three months, while the simulation settles, are not counted |
| `--member-id m00` | a label for this simulation, written into the file |
| `--z3-hypso-levels 15,16,17` | the height fix: the heights of the three lowest levels are computed from temperature after every step |
| `--dry-air-fix on` | the dry-air correction: the global dry-air mass is held fixed |

- **Always pass both fixes for this model.** It was trained to rely on them, and the script refuses to run it without
  the height fix.
- Success is the line `CLIMATE_ROLLOUT_OK` in the log, not the exit code.
- The data end in 2049. To run longer, use `thirty_year_test/thirty_year_rollout.py` with the same arguments: it
  repeats the 2049 forcing every year after 2049. To judge a model, use the 30-year test in section 6.5, which runs
  these simulations for you.

### 6.3 Start a Fresh Training Run

A fresh run starts from random weights and trains from scratch; it never loads another run's weights. The December
model's whole recipe is in
[`makani_sfno/polaris/submit_december_model.sh`](makani_sfno/polaris/submit_december_model.sh), so a new run needs
only a name, and every change to the recipe is one option. Anyone in the `lighthouse-uchicago` project can run it from
their own clone, on a login node (the script only checks the options and calls `qsub`):

```bash
git clone git@github.com:rcc-uchicago/pedramh-profiling.git
cd pedramh-profiling/makani_sfno
bash polaris/submit_december_model.sh -h                       # every option, with its default
bash polaris/submit_december_model.sh -n <new_run_name>        # check: print the summary and qsub command, submit nothing
bash polaris/submit_december_model.sh <new_run_name>           # submit; prints the job id and DECEMBER_MODEL_QUEUED
```

By default the script uses the December model's Python environment and training data, both read from
`/eagle/projects/lighthouse-uchicago/members/mehta5`, so every person trains with exactly the same software and data.
The run is written to the directory of whoever submits it:
`/eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_mn_scaling/e3sm_mn_scaling/<new_run_name>`. If your
folder under `members/` is not your user name, add `--member <folder>`. The script refuses a name that already exists,
because the launcher would resume that run instead of starting a new one, and it checks every option before
submitting. The dry run (`-n`) prints the run directory, the recipe, what you changed, the data, the Python
environment and the queue; read it before submitting.

**Before submitting, check two costs.**
- **Queue.** The default, `capacity`, runs one job at a time for the whole project, so your run blocks every other
  member's `capacity` job until it ends. `--queue preemptable` allows up to 10 jobs per project, but its start time
  depends on how busy Polaris is, and a running job can be stopped by a higher-priority one; it then restarts by
  itself from its last checkpoint. Queue limits are in [`polaris_pbs_notes.md`](polaris_pbs_notes.md) §1b.
- **Disk.** Every epoch's checkpoint is kept, about 2.4 GB each, so 40 epochs take about 95 GB. The project's Eagle
  space is nearly full: check it with `lfs quota -p 11644 /lus/eagle` first.

The options change one thing at a time and leave the rest of the recipe alone:

| option | default | what it changes |
|---|---|---|
| `--epochs N` | 40 | passes over the training years (two learning-rate cycles of 20) |
| `--seed N` | 1 | the starting weights and the order of the training samples |
| `--queue NAME` | `capacity` | the Polaris queue |
| `--walltime HH:MM:SS` | `14:00:00` | the time limit; 40 epochs took 7.7 hours and 60 epochs 12.4 hours, so allow about 0.21 hours per epoch plus an hour |
| `--channels SET` | `nosoil` | `full` adds the two soil fields; or the path to your own config file, kept anywhere (section 6.4) |
| `--hide-inputs A:B` | none | fields hidden from the inputs but still predicted (section 6.4) |
| `--member NAME` | your user name | your folder under `members/` |
| `--pack DIR`, `--venv DIR` | the December model's | other training data, or another Python environment |
| `--extra LIST` | none | any other launcher setting, as `NAME=value` pairs separated by commas; one the recipe already has replaces the recipe's value |
| `--resume` | off | continue an existing run instead of starting a new one (see below) |

For example, `bash polaris/submit_december_model.sh --seed 2 december_seed2` trains a second seed. The settings most
worth changing with `--extra` are below; each setting in the script has a comment saying what it does.

| setting | December value | what it controls |
|---|---|---|
| `LR` | `2.0E-3` | the peak learning rate |
| `SCHED_T0` | `20` | epochs per learning-rate cycle; choose `--epochs` as a multiple of it, so training ends at the bottom of a cycle |
| `WARMUP_EPOCHS` | `3` | epochs over which the learning rate first ramps up |
| `MULTISTEP` | `5` | model steps per training example, each fed its own prediction (5 steps = 30 hours) |
| `LOCAL_BATCH` | `2` | samples per GPU; the global batch is 16 times this. More samples per GPU may not fit in memory |
| `EMA_DECAY` | `0.9995` | how long the running average of the weights remembers (about 2,000 updates) |
| `AMP_MODE` | `none` | the precision; models trained in bfloat16 were less stable in simulations |

For example, `--extra LR=1.0E-3,MULTISTEP=3` changes both settings and keeps the rest. The node count is fixed at 4,
and the script refuses `TARGET_NODES` in `--extra`; to change it, copy the script and change `TARGET_NODES` and the
`select=4` line together. A copy of the script is also the way to keep a recipe of your own.

**Follow the run.** The job's log is `makani_mn_scaling.o<job id>` in the `makani_sfno` directory you submitted from.
It appears when the job starts, not when it is queued, and grows as the job runs:

```bash
qstat -u $USER                                                             # Q = waiting, R = running
grep -E 'Epoch [0-9]+ summary|validation loss' makani_mn_scaling.o<job id> | tail -6
```

Each epoch ends with an `Epoch N summary` and its validation loss, for the raw weights and for their running average
(EMA). The checkpoints are in the run directory's `training_checkpoints/`: `ckpt_mp0_v<N-1>.tar` after epoch N (the
file numbers start at 0, so `v39` is epoch 40), plus `best_ckpt_mp0.tar` and `best_ckpt_ema_mp0.tar`, the epochs with
the lowest validation loss. The run has finished when the log shows the last epoch's summary and the line
`Total training time`. If the job then exits cleanly, the log ends with `MAKANI_MN_SCALING_OK`. Often it instead sits
idle at exit until its time limit, and PBS reports exit status −29; the trained run is complete all the same. Once
`Total training time` is in the log, it is safe to cancel the idle job with `qdel <job id>`.

**If the job stops early.** After a node failure or a preemption, PBS restarts the job by itself and the run continues
from its last checkpoint. If the job reaches its time limit before the last epoch, continue the run with `--resume`
and the same options as the first submission, for example
`bash polaris/submit_december_model.sh --resume --seed 2 december_seed2`. Training restarts from the last epoch's
checkpoint, so only the unfinished epoch is repeated. `--resume` refuses a run with no checkpoints.

When the run has finished, test it with the 30-year test (section 6.5):
`bash thirty_year_test/submit_thirty_year_test.sh --run <new_run_name> <test_name>`.

### 6.4 Choosing Channels: All, Fewer, or Hidden Inputs

The channels are fixed when a model is trained. A trained checkpoint cannot be given more or fewer channels at
simulation time, so each of these needs a new training run.

| you want | how |
|---|---|
| **all channels**, including the two soil fields `SOILWATER_10CM` and `TSOI_10CM` (101 outputs) | `--channels full` |
| **the standard set**, without the soil fields (99 outputs, as in the December model) | `--channels nosoil` (the default) |
| **remove a field completely** (neither read nor predicted) | Copy `makani_sfno/polaris/e3sm_alldata_nosoil.yaml` to any directory you can write to, for example `members/<you>/configs/my_channels.yaml`. In the copy, rename the top-level key `e3sm_alldata_nosoil:` to the file's name (`my_channels:`), add the field to `dropped_channel_names`, delete it from `channel_names` (keeping the order), and lower `n_state_channels` by one per field. Pass it as `--channels <path to my_channels.yaml>`. The data and statistics stay the same. The script checks the key before submitting, and the launcher's `channel_subset_gate.py` stops the job if the list does not match the data. |
| **hide an input but still predict it** | `--hide-inputs TMQ:PSL:TREFHT:RHREFHT` (colon-separated). The input is replaced by its long-term average at each grid point; the field is still predicted and still counts in the loss. The setting is saved in the run's config, so simulations apply it automatically. |
| **stop a field counting in the loss** | Add it to `LOSS_ZERO_CHANNELS` in the script (keep `Z3_l15:Z3_l16:Z3_l17`). The field is still predicted. |

Results from models with different channel sets are not directly comparable: compare them on the fields they share.

### 6.5 Analyze the Results

Whether you use the December checkpoint or train your own model, judge it the way every model in the
[experiments overview](makani_sfno/docs/2026-12-14_experiments_overview/README.md) was judged: with the 30-year test.
One command runs it and compares the result with the December model:

```bash
cd makani_sfno
bash thirty_year_test/submit_thirty_year_test.sh -h                                    # every option, with its default
bash thirty_year_test/submit_thirty_year_test.sh --run <your_run_name> <test_name>     # your model, epoch 40
bash thirty_year_test/submit_thirty_year_test.sh <test_name>                           # the December model itself
```

The test runs as one job on one node, in the debug queue, and takes about 50 minutes. It:
1. takes the averaged (EMA) weights of the checkpoint written after epoch 40 (`--epoch N` for another epoch);
2. runs 8 simulations of 30 years, 2045–2074, from 8 start dates, with the height fix and the dry-air correction.
   The data end in 2049, so from 2050 on the 2049 forcing repeats every year;
3. averages each year's maps, and measures how far each yearly map is from the 2015–2044 climate of the training
   data. That gives one error per field per year, and lower is better;
4. pairs your 8 simulations with the December model's 8, start date by start date, and compares their errors over
   the final decade, 2065–2074. A field counts as better or worse only if the 95% confidence interval of the change
   excludes zero.

The results go to `/eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_eval/thirty_year_tests/<test_name>/`:

| file | what it holds |
|---|---|
| `job.log` | the job's log; it ends with `THIRTY_YEAR_TEST_OK` |
| `comparison/summary.md` | **start here**: how many simulations survived, the median change across all fields, how many fields are better, worse or show no clear change, both figures, and a table of every field |
| `comparison/change_by_field.png` | the change in every field, coloured by verdict, with confidence intervals |
| `comparison/key_fields_by_year.png` | the yearly error of six key fields for both models |
| `comparison/comparison_by_field.csv` | the same numbers as a table, also for the first five years |
| `results.json`, `annual/` | your model's yearly errors and yearly maps (about 0.8 GB per simulation); another test can compare against this directory with `--compare-to` |

How to read it:
- **Check stability first.** If any simulation stopped early, or a field drifted more than 3 standard deviations from
  the climate, the summary says so, and the rest matters less.
- **The median change is the summary number.** Negative means your model's climate is closer to E3SM's than the
  December model's. For scale: the December model beat the previous best model by −2.0%, better on 16 fields and
  worse on none.
- **Look at what got worse.** A model that improves the median but makes a few fields clearly worse is a trade, not
  an improvement.
- **Do not decide on the stratospheric east-west wind** (`U` at levels 0–4). The real atmosphere has a two-year
  oscillation there, and this score rewards a model whose winds stay still over one that oscillates.

Useful options: `--compare-to previous-best` compares with the model before the December one, `--compare-to none`
skips the comparison, and `--compare-to <results directory>` compares two of your own tests. `--height-fix off` is
for models trained without it. The 8 simulation files (about 9.4 GB each) are deleted once scored, unless you pass
`--keep-simulations`. The scoring uses the same arithmetic as the overview: compared with the previous best, the
December model's stored result gives exactly the overview's numbers.

**Longer tests.** `--years N` (up to 150) runs the same 8 simulations for N years instead of 30, for example
`--years 100 --queue preemptable` to 2144; a 100-year test takes about 2 hours, too long for the debug queues. It is
reported at horizons rather than compared at 30 years: each horizon is the decade ending 30, 60, 75 and 100 years
after 2044, and `horizons/horizons.md` shows, for every field, how its error changed since the 30-year decade, and
whether the runs stayed stable. Given `--compare-to` another test, the two are also compared at every horizon both
reached.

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
