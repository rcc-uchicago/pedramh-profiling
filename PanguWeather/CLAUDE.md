# PanguWeather/ (archived; out of scope unless the user asks)

Background: `DESIGN.md` §2c, `polaris_bench_report.md`, `PANGU_POLARIS_PROFILING_PLAN.md`.

- **A fork of `s2s/v2.0`, not a consumer:** ~95% identical, no import. Fixes don't propagate in either direction, and
  the `s2s/v2.0` ↔ `s2s-lightning` coupling rule does not apply here.
- **`PYTHONPATH` = exactly one tree.** It shares `utils`, `networks` and `config` names with `s2s/v2.0`.
- **`v2.0/train.py` is the current, bench-instrumented file**; `v2.0/train_optimized.py` is older despite its name.
- Bench knobs are `PANGU_*`; a stale `S2S_*` errors with `LEGACY_BENCH_ENV`.
- NVTX range names and CSV columns are a cross-project contract (`v2.0/test/bench_instrumentation_test.py`). Never
  rename them.
- This directory is a `git subtree`: keep edits minimal and contiguous (`polaris_pbs_notes.md` §6b).
