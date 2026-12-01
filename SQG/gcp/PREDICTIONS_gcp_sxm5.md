# PREDICTIONS — the SQG solver step on Google Cloud's H100 SXM5 (Level 1 only)

Written 2026-12-01, **before any H100 run of these solvers on any cluster**. Runner: `run_inrow_gcp.sh` (one GPU of
an `a3-highgpu-8g`). This is **not** Midway's H100 NVL: never score it with `score_midway3_timing.py`, and never mix
it into the NVL table. Nothing here covers o1.2 (Levels 2–3).

"Speedup" = A100-SXM4-40GB time (Polaris; the `a100.ms` block of `PREDICTIONS_midway3_timing.md`) / H100 SXM5 time.

## Reasoning

- **f32 arms** are memory-bound. Peak HBM bandwidth: 3.35 TB/s (H100 SXM5 80 GB) against 1.555 TB/s (A100 40 GB), a
  ratio of 2.15 (2.5 for the NVL). Scaling the NVL's 2.1× point by 2.15 / 2.5 gives **1.8×**, interval **[1.3, 2.4]**.
  The top is above the bandwidth ratio because of the larger L2 cache.
- **f64 arms** (`ref`, `lean_u1`) may follow FP64 throughput instead: about 34 TFLOP/s on paper against 9.7, 3.5×.
  Point **2.4×**, interval **[1.5, 3.4]**.
- The driver, the host CPU and the container differ from Polaris (bare conda env). GPU-event timings (the in-row
  probe) should not notice; the wall-clock timings (seed 1) might, slightly.

## Predictions (ms per solver step)

| solver | A100 | H100 SXM5, point [interval] | harness |
|---|---|---|---|
| `ref` | 9.290 | 3.87 [2.73, 6.19] | seed 1 |
| `lean_u1` | 6.406 | 2.67 [1.88, 4.27] | in-row probe |
| `lean32ek_fast` | 2.696 | 1.50 [1.12, 2.07] | in-row probe |
| `if32_25` | 2.746 | 1.53 [1.14, 2.11] | in-row probe |
| `tilerows_if25` | 1.592 | 0.88 [0.66, 1.22] | in-row probe |
| `tilerows_inrow_if25` | 1.470 | 0.82 [0.61, 1.13] | in-row probe |

Directional (low confidence): the f64 arms speed up more than the f32 arms.

## Gates (a failed gate makes the run invalid; it is not a missed prediction)

- The GPU is an H100 SXM5 80 GB, `mathdx` = 1, cuFFT 11002, the tile FFT is within 1e-5 of torch, and the log has
  `SQG_MIDWAY_ENV_OK`.
- In-row probe: `IR_PROBE_DONE failures=0`, and `valid`, G32, GIF, TR_G32 and TR_GIF are all true.
- Seed 1 (only if it ran): `lean`, `lean_u1` and `lean_split` pass; `ref` drift ≤ 1%; its `lean_u1` is within 2% of
  the probe's. If seed 1 was skipped, `ref` has **no** H100 number; do not estimate one.
- Record `SEED1_BENCH_SHORTENED` if it appears: fewer calls than Polaris' 60 is a protocol difference.
