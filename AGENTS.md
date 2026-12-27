# AGENTS.md

Single source of agent guidance for this repository. Read only the routed files
relevant to your current task — do not preload unrelated subprojects.

## Goal & ownership

Improve the 99-channel **Makani SFNO** climate emulator on **E3SMv3 (EAMv3)**
for rare-event simulation without regressing 100-yr stability or forced climate
fidelity. Infra, diagnostics, smokes, and diffs are agent-assisted; **science
decisions** (hooks, channels, losses, promotion, reopening demoted ideas) belong
to the user.

**Current best model:** the December model at epoch 40. Run
`ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1`, checkpoint `ckpt_mp0_v39.tar` (EMA weights). Its rollouts must pass
`--z3-hypso-levels 15,16,17 --dry-air-fix on`.

`$MEMBER_ROOT` below is your directory under `members/`; `source polaris_env.sh` sets it.

## Routes (read on demand)

| Task | Read first |
|---|---|
| Channels, hook formula, gates `RS` / `R1–R4` | `$MEMBER_ROOT/runs/makani_eval/CHANNELS.md` (dated copy: `makani_sfno/docs/2026-12-03_channels/`). It is dated 12-03: its "current best model" is the one before the December model, its "next" run is the December model, and its `R3` is measured against that earlier model |
| Studies 1–10, Table 6 (demoted ideas), Open Questions | `makani_sfno/docs/2026-12-14_experiments_overview/README.md` and its `studies/` |
| Study 11: 100-yr stability, overfitting, forecast skill | `makani_sfno/docs/2026-12-17-long-stability/` |
| Weather extremes, spatial spectra, the SRM interpolation test, the CRPS run | `makani_sfno/docs/2026-12-22_december_extremes/`, `makani_sfno/docs/2026-12-26_spectra_prereg.md`, `makani_sfno/docs/2026-12-22_srm_interpolation_test_prereg.md`, `makani_sfno/docs/2026-12-20_crps_ensemble_plan.md` |
| Experiment specs and amendments | `$MEMBER_ROOT/runs/makani_eval/<experiment>/PREREG.md` (skill `prereg-experiment`) |
| Simulate, train, or 30-yr test a model | `README.md` §6 |
| Current state, failed approaches, run history | `CHANGELOG.md` "Current Status"; next actions are the overview's Open Questions (`TODO.md` is empty) |
| Training speed and node count | `makani_bench_report.md` |
| Polaris queues, venv and launcher traps | `polaris_pbs_notes.md` §1b, §6 (it wins on any cluster fact) |
| Verified makani record and retracted claims | `makani_sfno/KNOWLEDGE.md` §9 |

**Out of scope:** `PanguWeather/`, `s2s/`, `s2s-lightning/`, `si/` and `physicsnemo_ai_rossby/` are archived. Touch
them only when the user asks; then read that directory's own `CLAUDE.md` and `DESIGN.md` §2.

## Skills (`.claude/skills/`)

Invoke the matching skill (or read its `SKILL.md`) instead of improvising:
- `prereg-experiment` — draft/amend `PREREG.md` (with reopen conditions if revisiting a demoted idea).
- `makani-smoke-eval` — run a smoke and verify PASS tokens + `RS`/`R1–R4` gates.
- `rare-event-audit` — forced response, 2015–2044 tails + memorization check, 2045–2047 hindcasts, QBO/spatial spectra.
- `hpc-submit` — generate/submit Polaris PBS (or Midway SLURM) scripts safely; diagnose stuck jobs.

## Data & evaluation split contract (single 2015–2049 AMIP run)

The pack is `$MEMBER_ROOT/data/e3sm_makani_alldata_production`: train 2015–2044, validation 2045–2047, test
2048–2049. After 2049 the 2049 forcing repeats every year. The 7 forcing inputs are bit-identical in the years that
were compared (2015, 2048 and 2049 at all 1,460 frames:
`$MEMBER_ROOT/runs/makani_eval/longroll_2026-11-11/forcing_check.json`; 2045–2049 in the overfitting test). The run
repeats one SST year, so the other years are expected to match, and greenhouse gases and aerosols are not inputs.
Rollouts started in different years therefore differ only in their initial state. Until a second E3SMv3 AMIP member or
2049 time-slice exists, enforce strict split roles:

| Split / forcing mode | Allowed uses | Forbidden uses |
|---|---|---|
| **Long free rollouts** (30-yr / 100-yr, any start date) | Stability, drift (`RS`), dry-air/energy conservation; the model's climate, QBO, spatial spectra, 10–30 yr tails and multivariate coupling, compared with E3SM's 2015–2044 climate (the 30-yr test's score) | Calling that score future-climate or forced-response skill: it measures how closely the model's climate holds to E3SM's under the same forcing, and the years after 2049 are not a projection. Claiming tail or coupling skill before a memorization check shows day-30+ synoptic decorrelation from the training dates |
| **2045–2047 validation** | Forced-response shift (vs 2015–2044) & 1–10 day extreme hindcasts | Hill-climbing on raw 3-yr 99.99th-percentile counts |
| **2048–2049 test** | A held-out score under a committed `PREREG.md` (as in the overfitting and forecast-skill tests); its prescribed forcing may drive rollouts | Training, tuning, checkpoint or epoch selection, hill-climbing, or any agent loop that reads its scores |

## Verification ladder & launcher rules

| Tier | How to run | Pass criterion |
|---|---|---|
| CPU audit | `makani_sfno/docs/2026-12-14_experiments_overview/scripts/all_experiments.py`, then `build_docs.py` (CPU-only `debug` job, ~6 min) | Every experiment reproduces its result files exactly |
| Fast check | Compute node / `debug` queue only (never login node) | Touched unit tests pass + a finite step |
| Smoke | A `debug` smoke on the pattern of `$MEMBER_ROOT/runs/makani_eval/retrain_e_z3diag_2026-11-30/polaris_z3diag_smoke.pbs` | Explicit PASS token (e.g. `Z3DIAG_SMOKE_OK`) |
| Training | `makani_sfno/polaris/submit_december_model.sh` (`-n` first): 4 nodes, 16 GPUs × 2, batch 32, ~7.7 h | `MAKANI_MN_SCALING_OK` |
| Rollout | `makani_sfno/simulate/submit_simulation.sh` / `makani_sfno/thirty_year_test/submit_thirty_year_test.sh` | `SIMULATION_OK` / `THIRTY_YEAR_TEST_OK`, then all `CHANNELS.md` gates + orthogonal physics checks |

- **Launcher trap:** on Polaris never use `srun`; Makani/PhysicsNeMo require
  `python -m torch.distributed.run`, not bare `torchrun` (`polaris_pbs_notes.md` §6).
- **Distributed baselines:** generate numerical/hook baselines on single-rank,
  then verify under multi-rank distributed execution.
- **Cluster specifics:** Polaris (`-A lighthouse-uchicago`, `-l filesystems=home:eagle`, 4× A100 40 GB,
  `source polaris_env.sh`); makani has no Midway path. Fix `data_dir`/checkpoint/`.nc` paths per cluster;
  `WANDB=0` or `WANDB_MODE=offline`.
- **Job output:** `.o<jobid>` appears when the job *starts*; wait for the end token, not the file.
- **Queued jobs freeze their worktree:** a makani PBS job imports `$PBS_O_WORKDIR/src` at start and on restart. Don't
  edit a worktree that has a queued job.
- **Exit hang:** runs often finish, then hang at exit until the walltime. Before calling an Exit −29 a failure, check
  the last checkpoint and `Total training time`.
- **Quota:** Eagle project 11644 runs near full; `lfs quota -p 11644 /lus/eagle` before writing large outputs.
- **Queues:** `debug` 1-node runs are pre-authorized; surface `capacity` / `preemptable` submissions to the user first.

## Hard invariants

1. **No circular or single-metric promotion:** never optimize 99-channel annual-mean
   medians or 1D marginal quantiles in isolation. Pair every promotion claim with
   orthogonal checks: forced-response warming/moisture shift, QBO & spatial spectra,
   and multivariate physics (`PRECT`–`TMQ`–`PSL`, `U10`–`PSL`, Clausius–Clapeyron).
2. **Conditioned falsification (prevent hypothesis collapse):** check Table 6 of the experiments overview before
   proposing runs. Treat demoted results as `{idea, regime, metric_failed,
   reopen_condition}` — never retry blindly, and reopen only when the objective or
   regime changes (document the reopen condition in `PREREG.md`).
3. **Separate perf from science:** refactors/speedups must be numerically equivalent within a tolerance set *before*
   the run (bitwise is reported as information, not a gate; never loosen a threshold after a run). Modeling changes
   require a `PREREG.md` amendment and user approval.
4. **Immutable evaluator:** never edit gate thresholds, split loaders, or `--skip`/`xfail`
   checks; never trust bare exit codes (`rc=0`) without a PASS token or structured row.
5. **Live coupling:** `physicsnemo_sfno/` is an editable install imported by `makani_sfno/` in the shared venv, so an
   edit there changes what queued and running makani jobs execute. Keep edits minimal and re-run the makani smoke.
   `makani_sfno/`, `physicsnemo_sfno/`, `PanguWeather/` and `physicsnemo_ai_rossby/` are `git subtree`s: keep edits
   minimal and contiguous (`polaris_pbs_notes.md` §6b).
6. **Repo & cluster hygiene:** never push to `main` (PR + 1 review; a solo session leaves its PR open); never add
   `Co-Authored-By: Claude`; never commit secrets (`$NGC_API_KEY`) or binaries
   (`*.h5/*.nc/*.pt/*.ckpt/*.npy/*.nsys-rep/*.sqlite`); add Polaris scripts as siblings (don't overwrite Midway);
   never resubmit stuck jobs without diagnosing `queue_tags` / `eligible_time`.
7. **Concise output & handoff:** ≤10 lines on success; report max error *and where*;
   `ERROR <reason>` on one greppable line. Update `CHANGELOG.md` before ending a session.
8. **Search scope:** never `find /`, `/eagle` or `/project`. Search only inside this repo, `members/mehta5`,
   `members/jesswan` and the shared folder.
9. **Primary sources:** before acting on a number or artifact cited secondhand (a handoff, a synthesis, an older
   doc), check it against the result file or document it came from.

## Development

- One logical change per commit; a refactor is its own commit.
- A bugfix starts with a test that reproduces the bug; an optimization ships its equivalence check.
- Read the `.err` / `.o<jobid>` first: most failures are path, module or OOM and show immediately.
- Comment and naming style: `.claude/comments.md`.

## Pull request review

Use the same workflow for a first review and a re-review; gather context with the `gh` CLI (`gh pr view`,
`gh pr diff`, review threads).
- **Scope:** a first review covers the whole diff and discussion. A re-review covers the commits since a given SHA
  (or since the last review comment) and classifies each earlier comment as Addressed / Partially / Unaddressed /
  Dismissed.
- **Severity:** **Critical** (wrong numbers, split-contract or invariant breaks, broken jobs) · **Suggestion**
  (performance, error handling, clarity) · **Nit** (style, naming, docs).
- **Output:** summary (number, goal, target branch); findings by severity with `file:line`; testing gaps (missing
  smoke, PASS token or equivalence check); recommendation (ready / minor changes / needs revision).
