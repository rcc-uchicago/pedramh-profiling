@AGENTS.md

## Claude Code only

- **Model policy:** main session Opus 5.6 (confirm with `/model`); subagents Fable 5.2 unless a task needs another
  tier.

<!-- >>> claude-hpc polaris shell rules >>> -->
## Shell rules — ALCF Polaris login node (shared, process-capped)

Exceeding the per-user process cap kills this session mid-task.

MUST:
- Never use the Task or Agent tools or spawn parallel agents here.
- Never run compute, builds, or I/O-heavy work on login nodes.
  Submit via qsub. For short jobs only, `qsub -W block=true` as a
  single blocking call (debug queue, walltime under the Bash tool
  timeout); otherwise submit, report the job ID, and stop. Check
  `qstat -x <id>` at most once per user request — never in a loop.
- Never search or list files outside this project directory.

PREFER:
- Read/Grep/Glob tools over shelling out to cat, grep, find, ls.
- One Bash call per logical step: chain with && or write a script
  with the Write tool and run it once.
- `conda run -n <env>` over `conda activate`.
<!-- <<< claude-hpc polaris shell rules <<< -->
