# PREDICTIONS — o1.2 training time on Google Cloud H100 SXM5 (`tilerows_inrow_if25`)

Written 2026-12-02, **before** any o1.2 run on an H100. The user asked how long o1.2 would take to train on H100s with
`tilerows_inrow_if25`. Runner: `run_o12_gcp.sh` (one GPU of a Spot `a3-highgpu-1g`; option C's knobs, 4 epochs × 30
steps; **4 or 8 GPUs since the addendum below**), projection: `project_o12_gcp.py` (o12_extrapolate.py's formula, unchanged). Not Midway's NVL: never mix these
into `PREDICTIONS_midway3_timing.md`.

## Inputs (all measured)

- A100, inside o1.2 (Polaris job 7853365, 4 GPUs, batch 16): s_step **0.8885 s**, s_frame 0.03865 s; 169.4 h on
  1 node × 4 A100, 48.9 h on 14 A100s. `project()` reproduces the 169.4 h from that job's pieces.
- Solver step, `inrow32_if_eager`: A100 1.470 ms (job 7853317), H100 SXM5 **0.728 ms** (Spot run 2026-12-02).
- One optimizer step = 12 frames × 25 solver steps = 300 solver steps.

## Reasoning

- Solver part of s_step: A100 300 × 1.470 = 0.441 s; H100 300 × 0.728 = **0.218 s**.
- The rest (ML forward/backward at batch 16 in strict fp32, frame handling, the A100's on-node all-reduce):
  A100 0.8885 − 0.441 = 0.447 s. Strict fp32 (no TF32) on H100 SXM5 vs A100: 67 vs 19.5 TFLOP/s on paper, HBM
  3.35 vs 1.555 TB/s; a small UViT at batch 16 will not reach either ratio. Speedup 1.5–3×, point 2× → 0.15–0.30 s.
- So s_step(H100, batch 16) = **0.44 s, interval [0.37, 0.52]**. The 1-GPU run has no all-reduce, which pushes it a
  little lower than a multi-GPU run would be.
- Batch 32 (o1.2's own BATCH_SIZE): the solver part does not depend on the batch, the ML part about doubles:
  s_step ≈ 0.218 + 2 × 0.22 ≈ 0.66 s [0.52, 0.82], with half the steps.

## Predictions (P = probability)

| # | prediction | P |
|---|---|---|
| G1 | `tilerows_inrow_if25` completes (`O12_RUN_DONE`), finite losses, the in-situ gate passes | 0.8 |
| G2 | s_step(`tilerows_inrow_if25`, batch 16) in [0.37, 0.52] s (point 0.44) | 0.65 |
| G3 | projected full run on 1 node × 8 H100 (batch 16) in [35, 49] h (point 42 h) | 0.6 |
| G4 | projected full run on 1 H100 (batch 16) in [280, 395] h (point 336 h, ~14 days) | 0.6 |
| G5 | projected full run on 1 node × 4 H100 (batch 16) in [70, 98] h (point 84 h) | 0.6 |
| G6 | batch 32 fits in 80 GB and completes | 0.5 |
| G7 | if G6: s_step(batch 32) in [0.52, 0.82] s; the 8-H100 batch-32 run is shorter than the batch-16 one | 0.55 |
| G8 | if `tilerows_if25` also runs: s_step(`tilerows_inrow_if25`) / s_step(`tilerows_if25`) in [0.93, 0.97] | 0.6 |

Comparison point (reported, not scored): the same formula with the A100 pieces gives 676.7 h on 1 GPU, 169.4 h on
4, 84.9 h on 8.

## Addendum (2026-12-02, still before any run): 4 or 8 GPUs, not 1

The user asked for the run on an `a3-highgpu-8g` or `a3-highgpu-4g` (Spot), not one GPU. `run_o12_gcp.sh` now runs
one process per GPU under torchrun (DDP, as on Polaris), with the one checkpoint hard-linked as member 1..N's.
- The row at the VM's own GPU count (G3 for 8, G5 for 4) is then **measured**, all-reduce included; the others
  (G4 among them) reuse its s_step.
- G2 widens for DDP over NVLink: s_step in **[0.37, 0.53] s** (point 0.45). G3, G5, G4 keep their intervals.
- Every rank starts from the same state (one checkpoint): no effect on timing.

## Addendum 2 (2026-12-02 ~21:00, after the 4-GPU run, before any 8-GPU run): `a3-highgpu-8g`

The 4-GPU run measured s_step 0.470 s (batch 16), 89.9 h; it confirmed G1-G8. Next, the same on an
`a3-highgpu-8g` (8 GPUs, NVLink), with 8 real checkpoints (members 1-4 at t=100 and t=200).

| # | prediction | P |
|---|---|---|
| H1 | completes on 8 GPUs, every in-situ gate passes, finite losses | 0.8 |
| H2 | s_step(`tilerows_inrow_if25`, batch 16, 8 GPUs) in [0.46, 0.50] s: the 4-GPU 0.470 plus a slightly larger all-reduce | 0.7 |
| H3 | the measured 8-H100 full run is in [44, 49] h (4-GPU-based projection: 45.1 h) | 0.7 |
| H4 | s_step(batch 32, 8 GPUs) in [0.67, 0.72] s (4 GPUs: 0.680) | 0.65 |

## Gates (a failed gate makes the run invalid; it is not a missed prediction)

- GPU is an H100 80GB HBM3; `SQG_MIDWAY_ENV_OK` (mathdx 1, cuFFT 11002); `O12_TEST_OK`, `O12_TR_TEST_OK`,
  `O12_MODEL_IMPORT_OK`; val store sha256 equals Midway's copy of Polaris' (`$SQG_ROOT/val_store`).
- An arm counts only with `O12_RUN_DONE`, finite losses and a passing in-situ gate (`O12_TR_GATE=1`).
- A Spot preemption mid-run voids the arms it cut; it is not a result.
