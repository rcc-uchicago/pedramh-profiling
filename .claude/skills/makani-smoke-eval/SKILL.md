---
name: makani-smoke-eval
description: Run a makani smoke on the Polaris debug queue and judge it by its PASS token, then evaluate a finished model against the RS and R1–R4 gates in CHANNELS.md. Use before any makani training submission, after a change to makani_sfno/ or physicsnemo_sfno/, and when reading a smoke, training or 30-year-test result.
---

# Makani smoke and gate evaluation

Never judge a job by its exit code. A job passes only when its log carries the PASS token; a log without one is a
failure, whatever `rc` says.

## 1. Smoke

The pattern is `$MEMBER_ROOT/runs/makani_eval/retrain_e_z3diag_2026-11-30/polaris_z3diag_smoke.pbs` (debug, 1 node,
1 h, `-r n`):
- **G0:** pytest of the new and touched tests (for EZ: `test_z3_hypso_training.py`, `test_z3_hypso_fix.py`,
  `test_mass_fix.py`, `test_fast_train_step.py`).
- **Run 0:** the reference config with the new knobs **off**, 60 steps. The stock path must still train.
- **Run 1:** the same with the knobs **on**, 60 steps. Check the log line that proves each knob is active, both keys
  in the rendered config, and a finite loss.
- Print one PASS token (`<NAME>_SMOKE_OK (elapsed)`) or `ERROR <NAME>_SMOKE (elapsed)`, then exit 1.

Copy its env bootstrap verbatim. Submit from the worktree's `makani_sfno/`, and leave that worktree alone while the
job is queued: it imports `$PBS_O_WORKDIR/src` at start.

## 2. Smoke → training

- **New runs:** `makani_sfno/polaris/submit_december_model.sh -n <run>` (prints the summary and the `qsub` line,
  submits nothing), then without `-n`. It prints `DECEMBER_MODEL_QUEUED`.
- **Chaining:** submit the training with `qsub -W depend=afterok:<smoke_jobid>`, as `submit_ez.sh` does.
- `$MEMBER_ROOT/runs/makani_eval/retrain_e_z3diag_2026-11-30/submit_ez.sh` is pinned to the `retrain-e-z3diag` worktree at SHA
  `a8f2c0f8` and refuses with `ERROR RUN_DIR_EXISTS`. Use it as a template for a provenance block and dependency
  chain; never re-run it.
- Ask the user before `capacity` / `preemptable` (skill `hpc-submit`).

## 3. Reading training

- Wait for the end token, not the `.o<jobid>` file: it appears when the job starts.
- Pass = `MAKANI_MN_SCALING_OK run_dir=<dir>`. If the job instead hangs at exit until walltime (Exit −29), check the
  last checkpoint and the `Total training time` line before calling it a failure.

## 4. Gates

Run `makani_sfno/thirty_year_test/submit_thirty_year_test.sh --run <run> <test_name>`; it ends with
`THIRTY_YEAR_TEST_OK`. Then read the gates at the end of `$MEMBER_ROOT/runs/makani_eval/CHANNELS.md`:

| gate | read from |
|---|---|
| `RS` 8/8 members survive 30 yr | `comparison/summary.md` (complete / unstable runs), `results.json` `R1_survival` |
| `R1` QBO present at e15 | the QBO statistic of `$MEMBER_ROOT/runs/makani_eval/bp16_hooked_2026-12-01/qbo_one.py` |
| `R2` stratosphere no worse than the incumbent's | `comparison/comparison_by_field.csv`, `U`/`T` levels 0–4 |
| `R3` ln X_fn_noU ≤ +0.140 vs D-eq-hookinf-e40-newdates | the X_fn split of the current PREREG |
| `R4` PS error ≤ 2.0 hPa | `comparison/comparison_by_field.csv`, `PS` |

Thresholds come from `CHANNELS.md` and the PREREG. Never edit them. A gate whose input is missing is
`ERROR GATE_INPUT_MISSING <gate>`, not a pass.

## 5. Report (≤10 lines)

PASS tokens with job ids, one line per gate (value, threshold, PASS/FAIL), the largest regression *and where*, and
the PREREG outcome it maps to. The verdict on promotion is the user's.
