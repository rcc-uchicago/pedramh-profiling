---
name: prereg-experiment
description: Draft a new makani PREREG.md or amend an existing one, after checking the experiments overview's Table 6 for demoted ideas. Use before proposing or submitting any makani experiment, when reopening a demoted idea, or when an experiment's rules must change before its data exist.
---

# Pre-register a makani experiment

A PREREG fixes what is run, how it is scored and what each outcome means **before any data exist**. The user approves
it; agents draft it. Nothing is sealed or blinded: the rules are committed first, then computed.

## 1. Check what was already tried

1. Read Table 6 ("Experiments Demoted") and "Open Questions" in
   `makani_sfno/docs/2026-12-14_experiments_overview/README.md`, and the linked `studies/` page.
2. If the idea is in Table 6, record it as `{idea, regime, metric_failed, reopen_condition}`. Reopen it only if the
   objective or the regime has changed; say which, in the PREREG's first section. Otherwise stop with
   `ERROR DEMOTED <idea> (study <n>)`.
3. Check the split contract in `AGENTS.md`: the 2048–2049 test years may be a held-out score here, never a selection
   criterion.

## 2. Draft

Location: `$MEMBER_ROOT/runs/makani_eval/<short_name>_<YYYY-MM-DD>/PREREG.md`. Follow the section order of
`$MEMBER_ROOT/runs/makani_eval/retrain_e_z3diag_2026-11-30/PREREG.md`:

1. **What is trained or run**: the one intended difference from the reference run, then every incidental difference
   (epochs, seed, code SHA, step settings).
2. **Evaluation (fixed now)**: checkpoints, start dates, scoring script and its arguments.
3. **Rules**: a table of rule, threshold and outcome (PASS → next step, FAIL → what it means). Thresholds use the
   existing noise margins; never invent a tighter or looser one after seeing data.
4. **Predictions**: what the main session expects, written before training.
5. **Not established by this experiment**: claims it cannot support.
6. **What the write-up may say**: one line per outcome (as in `thirty_year_tests/overfitting_2026-12-16/PREREG.md`).

Name runs readably, `<route>-<weights>-<z3>-e<epoch>`; the glossary is `$MEMBER_ROOT/runs/makani_eval/NAMES.md`.

## 3. Freeze

- Write `PREREG.sha256` (`sha256sum PREREG.md > PREREG.sha256`) and start an `attempts.txt`. Each job appends a
  `<UTC time> <step> PBS_JOBID=<id>` line, as the Study 11 tests do.
- Commit and push the PREREG before the first job runs.

## 4. Amend

Only before the affected data exist:
1. Copy the current file to `PREREG.pre-A<n>.md` (`n` = the next amendment number).
2. Append `## Amendment A<n> (<YYYY-MM-DD>, before any <arm> data; <job state>)`, giving what changes and why. In the
   rules table, mark each replaced rule **superseded by Amendment A<n>**; don't delete it.
3. Re-write `PREREG.sha256`, commit, and get the user's approval.

After data exist, a change is a new experiment, not an amendment.
