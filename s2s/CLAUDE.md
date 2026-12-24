# s2s/ (archived; out of scope unless the user asks)

Background: `DESIGN.md` §2 and `s2s/v2.0/bench_report.md`.

- **`PYTHONPATH` = exactly one tree.** `s2s/v2.0/` and `PanguWeather/v2.0/` both export `utils`, `networks` and
  `config` and import them unqualified, so the first tree on the path wins. The two `networks.pangu` differ.
- **`v2.0/train.py` is the current, bench-instrumented file**; `v2.0/train_optimized.py` is older despite its name.
- **Live coupling:** `s2s-lightning/` imports this tree via `PYTHONPATH` and has no copy. After any `s2s/v2.0/` edit,
  both smokes must pass: `v2.0/HPC_scripts/midway_bench.sh` (a new `bench_results.csv` row) and
  `../s2s-lightning/midway_smoke_train_module.sh` (`SMOKE_OK`).
- **PanguWeather is a fork, not a consumer.** Fixes here don't reach it, and the coupling rule above does not apply
  there.
- `v2.0/config/test.yaml` is the full model despite its name; it OOMs a 93 GiB H100 at its defaults.
- Its Midway scripts `module purge`; copy their env block verbatim. Polaris: `v2.0/HPC_scripts/polaris_bench.pbs`.
- NVTX range names and bench CSV columns are a cross-project contract: never rename them.
