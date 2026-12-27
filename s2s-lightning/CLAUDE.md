# s2s-lightning/ (archived; out of scope unless the user asks)

Background: `LIGHTNING_PORT.md`.

- **Live coupling:** this port imports `s2s/v2.0/` via `PYTHONPATH=../s2s/v2.0:$(pwd)` and has no copy. An edit there
  changes this port, and an edit made for this port changes S2S. Re-run both smokes: `midway_smoke_train_module.sh`
  here (or `polaris_smoke_train_module.pbs`), PASS = `SMOKE_OK` with a finite per-step loss; and
  `../s2s/v2.0/HPC_scripts/midway_bench.sh`.
- Never put `PanguWeather/v2.0` on the same `PYTHONPATH`: they share module names.
- Unlike S2S, its scripts must **not** `module purge`. Copy the env block from the existing script verbatim.
