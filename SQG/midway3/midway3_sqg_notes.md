# SQG on Midway3's H100 NVL: the in-row solver and o1.2, timed as on Polaris

**Dates:** 2026-11-16 –
**Cluster:** Midway3 (RCC), partition `pedramh-gpu`, one node (midway3-0423), 4 × H100 NVL. **One node only**: every
o1.2 number here is 1 node, 4 GPUs.
**Branch:** `sqg-midway3-inrow` (from `sqg-polaris-profiling` 7d0ddf50). Brief: `SQG/midway3/MIDWAY3_INROW_PROMPT.md`.
Predictions + gates: `SQG/midway3/PREDICTIONS_midway3_timing.md` (committed 1c6176a3, before any H100 job).

Style as `SQG/polaris/polaris_sqg_notes.md`: every fact below is marked **confirmed** (with how) or **unverified**.

---

## Update (2026-12-11): Job 2 (64870944) passed. First H100 solver timing

- Ran on midway3-0423, 2026-12-10 00:00-00:07 (456 s). `IR_JOB_DONE failures=0`, `IR_PROBE_DONE failures=0`, `.err`
  empty. **Confirmed** from `SQG/analysis/logs/midway3_inrow_64870944.out`; files in `results/midway3_inrow_64870944/`.
- `CUDA_VISIBLE_DEVICES=0`, `SQG_MIDWAY_ENV_OK gpus=1xH100`. Co-tenants: **none** (`cotenants.txt` lists only this
  job), so dropping `--exclusive` did not put other jobs beside this timing. Warp compile 4.0 s.
- **Seed 1 (float64):** `SEED1_GATE_OK` for lean, lean_u1 and lean_split (bitwise, 4000-step long run rel 0). Per-call
  ms: ref 4.254, lean 3.579 (1.19x), **lean_u1 2.869 (1.48x)**, lean_split 3.428 (1.24x). Optimizer step 2.050 to
  1.385 s (1.48x).
- **In-row probe (production cuFFT 11002):** G32 and GIF pass, theta valid. Eager ms: tilerows32 0.835, **inrow32
  0.755** (ratio 0.905, `worth=True`), inrow32_if 0.757, b512 0.829 (slower than b256, as predicted). Graph: inrow32
  0.735. `score_inrow`: 13 confirmed, **2 refuted**: P11 (`tile_rows_ir` 0.235 ms) and P12 (`cufft_cols_th` 0.065 ms),
  both per-op split predictions; the end-to-end predictions (P9, P10) hold.
- **H100 NVL vs A100 40 GB (P1 of `PREDICTIONS_midway3_timing.md`):** all 8 confirmed. Per-call speedups: ref 2.18,
  lean_u1 2.20, lean32ek_fast 1.89, if32_25 1.94, tilerows_if25 1.90, tilerows_inrow_if25 1.94 (predicted 2.1-2.3).
- Midway3 scorer: `gates_failed=0`, S1, S2 (ref drift 0.12 %), I1, I2 (seed1 vs probe 1.4 %) pass. **E1 MISSING is
  expected**: it reads the `--probe` dir (Job 1, 64309350, where it passed); Job 2 passes only `--inrow`.
- **Next:** Jobs 3A-3C (o1.2, 4 GPUs). The val store is now at `/project/rcc/mehta5/sqg_midway3/val_store/`.

## Update (2026-12-09): Job 1 passed, Job 2 failed on the GPU count

- Both ran on midway3-0423 on 2026-12-03 (SLURM: COMPLETED 0:0 for both; the scripts exit 0 even when they fail).
- **64309350 (Job 1), confirmed passed:** `SQG_MIDWAY_ENV_OK gpus=4xH100 mathdx=1 tile_fft_rel=1.9e-07 cufft=11002`,
  `SQG_MIDWAY_PROBE_DONE failures=0`. Warp kernel compile 3.0 s, tile_fft median 112 us.
- **64309352 (Job 2), failed:** `--gres=gpu:1` with `--exclusive` exposed all 4 GPUs (`CUDA_VISIBLE_DEVICES=0,1,2,3`),
  so `--expect-gpus 1` failed in torch and jax. Math tests passed (`INROW_MATH_TEST_OK`, `TILEROWS_MATH_TEST_OK`);
  everything after them was skipped. `IR_JOB_DONE failures=2`, `gates_missing=17`. Warp compile 5.0 s, so the 277 s
  compile did not recur. Still no H100 solver timing.
- **Fix (applied 2026-12-09):** `--exclusive` dropped from `run_inrow_midway.sh` (user decision: the partition is
  heavily used, so Job 2 is timed with other jobs on the node's other GPUs). `cotenants.txt` records who shared it. Resubmitted as **64870944**.

## Update (2026-12-01): Job 1 failed, Jobs 1-2 resubmitted

- Job 1 (63274057) failed only its nvmath check; Job 2 (63274058, afterok) could then never start and was cancelled.
  Resubmitted with **no dependency**: Job 1 = **64309350**, Job 2 = **64309352** (Job 2 has its own `env` stage).
- Both wait for midway3-0423: job 64261957 (rajatm, 4 GPUs) may run until 2026-12-07 11:05, and 64265339 (7 days)
  follows it (afterany). Still no H100 solver timing. Details: sections 5 and 6. The summary below is from 2026-11-16.

## Summary (2026-11-16)

Everything is built, and Jobs 1–2 are queued. No H100 number exists yet.

- **The only `pedramh-gpu` node is fully held** by `UViT-N4096-dtnum` (job 63233495, user weidongli, 4 GPUs, time
  limit UNLIMITED; it had been running 15.5 h when checked on 2026-11-16). Our jobs pend until it ends. The same
  blocker stopped jobs A/B/C on 2026-11-02 (CHANGELOG). `pedramh-gpu2` (midway3-0608) was idle, but it is
  **H200**: a different GPU, not this H100-vs-A100 comparison. Using it is the user's call.
- **Jobs 3A–3C also need the val store**: the 20 MiB `o12tr_7853365/val_store/` exists only on Polaris. The user
  must copy it to `/project/rcc/mehta5/sqg_midway3/val_store/` (Globus or scp, their credentials).

## 1. Cluster facts

| fact | value | how |
|---|---|---|
| partition / node | `pedramh-gpu` = midway3-0423 only; 32 CPUs, 515,633 MB, `gpu:4`, features `gold-6346,512g,H100` | **confirmed** `sinfo`, `scontrol show node` (login) |
| partition limits | MaxTime UNLIMITED, OverSubscribe NO (so `--exclusive` is accepted), AllowAccounts pi-pedramh | **confirmed** `scontrol show partition` |
| GPU | H100 NVL ~94 GB; NVLink within the pairs GPU0↔1 and GPU2↔3 only; host PCIe Gen4 | from CHANGELOG (refuted "H200" label) and `si/bench_midway_notes.md`; Job 1 records `nvidia-smi topo -m` |
| driver, clocks, power limit | — | **unverified**: Job 1 `gpu.csv` |
| `pedramh-gpu2` | midway3-0608, 64 CPUs, 1.5 TB, `gpu:4`, **H200**, AllowGroups tmp-pedramh-gpu2 | **confirmed** `scontrol` (not used) |
| `sbatch` env | exports the submit shell (`--export=ALL`). The login shell's `LD_LIBRARY_PATH` holds only slurm + libevent, with no CUDA module | **confirmed** (login). Every Midway SQG script fails with `ERROR SQG_CUDA_ON_LD_LIBRARY_PATH` if a CUDA path appears |
| home quota | 24.7 of 30 GB used → pip caches go under `$SQG_ROOT/pip_cache`, never `~/.cache` | **confirmed** `quota` |

## 2. Environment (Option A: wdenv, read only)

- `PY=/project/pedramh/weidong/miniconda3/envs/wdenv/bin/python` (python 3.10.18). **Confirmed** by
  `setup_sqg_midway.sh`, which `pip freeze`s it (`$SQG_ROOT/wdenv-freeze.txt`) and compares it with
  `SQG/polaris/requirements-wdenv.txt`:
  - every key pin is identical: jax / jaxlib / jax-cuda12-plugin / jax-cuda12-pjrt 0.4.28, pyqg-jax 0.8.1, torch
    2.3.1, timm 0.9.12, numpy 1.26.4, nvidia-cufft-cu12 11.0.2.54, cudnn 8.9.2.26, cublas 12.1.3.1, cuda-nvcc
    12.9.86, cuda-runtime 12.1.105;
  - the 100 non-key "differences" are conda-installed packages that `pip freeze` lists as `@ file://` with no version.
    The 3 missing names are pip / setuptools / wheel. No real version drift.
  - Option B (`setup_sqg_env_midway.sh`) was therefore not needed and not written.
- **Warp / nvmath** (pip `--target`, `--no-deps`; wdenv untouched):
  `$SQG_ROOT/pylibs/warp-1.17.0` (warp-lang 1.17.0) and `$SQG_ROOT/pylibs/nvmath-1.0.0` (nvmath-python 1.0.0 +
  numba-cuda 0.30.4). **Confirmed** installed. `--no-deps` for warp too: its only dependency is numpy, which every
  harness imports from wdenv before it puts the Warp dir on `sys.path`.
- **cuFFT actually loaded, cuFFTDx (`mathdx`) and the 4096-point `tile_fft`**: **unverified** until Job 1
  (`midway_env_extra.json`). Every timed job repeats the check as its `env` stage.
- `SQG_ROOT=/project/rcc/mehta5/sqg_midway3` (group project space; 829 of 1,010 TB used by `pedramh`, plenty).

## 3. Data

- **Checkpoints confirmed:** all 16 o1.2 checkpoints (`ckpt_t0{1,2,3,4}00.00.npz` of members 1–4, 402,853,585 B
  each) exist under `/project/pedramh/weidong/SQG/SQG_deterForcing/AllTrainData/trainingdata_m0X<LABEL_TAIL>/checkpoint/`.
  They are symlinked (read only) into `$SQG_ROOT/AllTrainData/...`, and `SQG_TRAINING_ROOT` points there.
- **Val store missing:** `$SQG_ROOT/val_store/` is empty. **Taxonomy frames:** not copied, so
  `O12_BITWISE ... NO_REFERENCE` is expected.

## 4. What runs where

| job | script | GPUs | result dir | end token |
|---|---|---|---|---|
| 1 env | `SQG/midway3/sqg_env_probe_midway.sh` | 4 | `midway3_probe_<id>` | `SQG_MIDWAY_PROBE_DONE failures=0` (+ SQG_ENV_OK, SQG_IMPORT_OK, SQG_MIDWAY_ENV_OK) |
| 2 solver | `SQG/analysis/opt/inrow/run_inrow_midway.sh` | 1 (exclusive node) | `midway3_inrow_<id>` | `IR_JOB_DONE failures=N` |
| 3A o1.2 | `SQG/analysis/opt/o12run/run_o12_midway.sh` | 4 | `midway3_o12_<id>` | `O12_JOB_DONE failures=N` |
| 3B o1.2 | `SQG/analysis/opt/o12run/run_o12_tilerows_midway.sh` | 4 | `midway3_o12tr_<id>` | `O12TR_JOB_DONE failures=N` |
| 3C b32 | the same, `--export=ALL,O12TR_ARMS=ref_b32+tilerows_inrow_if25_b32` | 4 | `midway3_o12tr_<id>` | the same |

Scoring: `python3 SQG/midway3/score_midway3_timing.py --probe ... --inrow ... --o12 ... --o12tr ... --o12b32 ...`.
Table: `python3 SQG/analysis/opt/o12run/table_o12_solvers_midway.py --inrow ... --o12 ... --o12tr ... --o12b32 ...`.
Result dirs are gitignored (`results/`), so commit them with `git add -f`, as the Polaris ones were.

## 5. Job log

- **2026-11-16** — Job 1 = **63274057** (`sqg-env-probe`, 15 min), Job 2 = **63274058** (`sqg-inrow`, afterok:63274057).
  Both pending behind job 63233495.
- **2026-11-26** - 63274057 ran (12 min 53 s): `SQG_ENV_OK`, `SQG_IMPORT_OK`, 4 x H100 NVL in torch and jax, driver
  535.216.03, 400 W limit, mathdx = 1, tile_fft rel. L2 error 1.9e-7. Then `ERROR MIDWAY_ENV_NVMATH`, `failures=1`.
- **2026-12-01** - 63274058 cancelled (`DependencyNeverSatisfied`). Diagnostic 64308381 (`gpu` partition, **V100**,
  midway3-0279, not an H100 result): nvmath 1.0.0 imports, cuFFT 11002 (as Polaris). It failed only the H100-name
  checks, as expected. Resubmitted: 64309350 (Job 1) and 64309352 (Job 2), independent.
- **2026-12-03** - 64309350 passed (`failures=0`). 64309352 failed: 4 GPUs visible, `--expect-gpus 1` (see the update at the top).
- **2026-12-10** - 64870944 (Job 2, no `--exclusive`) passed, `failures=0`, 456 s (see the 2026-12-11 update).

## 6. What failed and why

- **Google Cloud (RCC Skyway, account `rcc-gcp`), 2026-12-01:** see section 7.

- **63274057, `No module named 'cuda'`:** `--no-deps` skipped nvmath's own dependencies. `setup_sqg_midway.sh` now
  installs the Polaris set (cuda-bindings 12.9.10, cuda-core 1.2.2, cuda-pathfinder 1.8.3, backports.strenum 1.3.1,
  numba 0.68.1, llvmlite 0.50.0) in one `--target` call. **Confirmed** by 64308381.
- **63274057, 277 s for one Warp kernel** (3.4 s on Polaris): **cause unconfirmed**. Cache files on `/project` were
  30-60 s apart, which suggested slow storage, but 64308381 compiled it in 14.1 s (node-local cache, run first) and
  then 3.1 s (`/project` cache, run second, file caches possibly warm). So `/project` is not always slow, and the run
  order means this does not compare the two locations. `TMPDIR` and the Warp caches are now node-local
  (`/scratch/local/jobs/<id>`, 888 GB free on midway3-0279; **unverified** on midway3-0423) as a precaution.
  Check the compile times in 64309350 and 64309352: if it recurs, Job 2 may not fit in its 1 h limit.

## 7. Google Cloud through RCC Skyway (2026-12-01)

A second route to an H100 while midway3-0423 is busy. It does **not** replace the Midway run: Google's A3 High is
**H100 SXM5 80 GB**, not NVL. Scripts and predictions: `SQG/gcp/` (`PREDICTIONS_gcp_sxm5.md`, written before any run).

- **Budget:** $100 for this user; $0.54 recorded as spent. The only H100 types in Skyway's list have 8 GPUs (`a3hg8`, $88.49/h).
  It has no Spot option. Google's own GPU quotas are separate from the budget and **block the H100** (next item).
- **H100 blocked by quota (2026-12-01, `a3hg8`, on demand):** `Quota 'GPUS_PER_GPU_FAMILY' exceeded. Limit: 0.0` in
  **all five** US regions that list A3 High: us-central1, us-east4 and us-west1 at 13:27-13:31; us-east5 and us-west4
  at 14:06-14:11 (the first try had answered only `alreadyExists` there: the name was still held by the failed
  request in another zone). Logs: `$SQG_ROOT/sqg_profile/gcp_h100_*20261201/`. The second log also ends "out of
  capacity": some zone reported no stock, and Skyway does not say which. No VM was created and nothing was charged. Retrying cannot fix a zero quota: whoever manages the project must ask Google for 8
  NVIDIA_H100 GPUs in a region that offers a3-highgpu-8g, and for `GPUs (all regions)` >= 8.
- **Image:** `build_sqg_sif_midway.sh` on Midway's `build` partition (internet; 1 job per user; 6 h), Apptainer 1.4.1
  in a root-mapped namespace (no subuid entry). Job 64311405: 3 min 48 s, 3.5 GB,
  `$SQG_ROOT/images/sqg_env_64311405.sif`. It holds packages only.
- **Rehearsals** on one Quadro RTX 6000 (`gpu` partition; no timing is a result): 64311486 crashed the in-row probe,
  `No module named 'seed2_opt'`, because the bundle followed only direct imports. 64312513, with all 24 files, was
  clean: `SQG_SIF_L4_OK`, `IR_PROBE_DONE failures=0`, `GCP_IR_DONE failures=0`, 27 min in all. Seed 1 was shortened
  (10 calls, not 60) and its long stage was skipped, to fit its 14 min budget.
- **VMs:** `g2c12`, `g2c8` and `a1` had no capacity in any US zone. `e2s8` cannot be created by Skyway 2.2.0, which sets
  `onHostMaintenance=TERMINATE` (refused for non-preemptible e2). `n1s16` (no GPU) worked: Debian 12, Apptainer 1.5.3,
  33 GB free, `/tmp/gcs` mounted (gcsfuse) and writable. Upload from Midway: 164 s.
- **Saved:** `/tmp/gcs/mehta5/images/sqg_env_64311405.sif`, checksum verified (49 s for a full read). Solver code and
  checkpoints never go in `/tmp/gcs` (shared); the approved ones go on the VM's own disk. Only the dry-run VM's
  disk holds them.
- **Skyway traps:** `skyway_alloc` never asks for confirmation and returns 0 even when no VM was created. With a VM
  listed, `skyway_list` hides the Status and Host columns unless `COLUMNS` is large (`wait_vm_ready.sh` sets it).
  A background `skyway_batch` job is recorded at its full walltime until an admin corrects it: use `--wait`.
- **GPU check passed** on a second try for `a1` (A100-SXM4-40GB, driver 610.43.02, Debian 12): `SQG_SIF_L4_OK`,
  mathdx 1, cuFFT 11002, kernel compile 5.2 s; the image copied from `/tmp/gcs` in 48 s. $0.23 for 3.7 min. Logs:
  `$SQG_ROOT/sqg_profile/gcp_a100check_64311405/`.
- **Launcher:** `submit_session.sh` -> `h100_session.sh` -> `unpack_results.sh`. Skyway joins the job file's lines
  into one quoted command, so the real steps are in an uploaded script. `--wait` stops the VM when the job ends,
  so the results are printed into the log as base64. Dry run on `n1s16` ($0.03): upload, early stop, results and
  automatic stop all worked.
- **Quota raised (2026-12-01, user: "16 GPUs", then more regions):** from 16:05, requests gave no quota error in
  us-central1, and from 16:22 none in us-east4, us-east5 or us-west1. us-west4 still answered `Limit: 0.0` at 16:33.
  All five requests (16:05-16:33) ended "out of capacity", with no VM and no charge. Skyway does not name the full
  zones, so "quota is fine, zones are full" is inferred, not confirmed, until a VM starts. Logs:
  `$SQG_ROOT/sqg_profile/gcp_h100_try_12011605/`. `retry_zone.sh` then retries: at most one session, 25 min pauses.
- **Lost VM (Skyway 2.2.0):** Skyway waits 180 s for a create, then moves on, but the VM can still start, billing,
  with nothing reserved. Dry run `mehta5-sqg-dryz` (us-central1-a): found after ~8 min, recorded as 4 min. On an a3
  it would cost $1.47/min. `submit_zone.sh` ends the request, watches ~5 min for a late VM, stops it and confirms
  (tested only with fake skyway_* commands; a later VM, or killing the script, is not covered except by the VM's
  own walltime timer). Its normal path passed a dry run (`mehta5-sqg-dryz2`, $0.04). **Do not use
  `submit_session.sh` for an H100:** it has no such guard. Use a new VM name for every request.
- Skyway locks the account's usage file for a whole zone scan (up to ~20 min), so other users' launches wait.
- **Still full (2026-12-02):** `retry_zone.sh` run `gcp_h100_retry_1201b` (8 tries, 90 min apart): tries 1-6
  (00:10-08:18) all ended "out of capacity" (the last zone named is always us-west4, `Limit: 0.0`). No VM, no charge.
- **Dynamic Workload Scheduler (queue instead of retry) is not possible through Skyway 2.2.0** (checked 2026-12-02).
  Its only GCE create call (`skyway/cloud/gcp.py`, libcloud `create_node`) passes `ex_preemptible` and nothing else
  for scheduling: no `provisioningModel=FLEX_START`, `maxRunDuration`, `requestValidForDuration` or reservation
  affinity, and no CLI option for them. There is no `gcloud` on Midway, and the account's service-account key is
  RCC's (not readable by users). Going around Skyway would also skip its budget record and walltime timer. Needs
  RCC: either add flex-start to Skyway, or create the flex-start request (or a calendar-mode reservation) in the
  `rcc-gcp` project for us. Flex-start may draw on a different (preemptible) GPU quota from the one raised above.
- **Spot workaround (user-approved 2026-12-02):** Skyway reads every config from `$SKYWAYROOT/etc/`, and a node type
  is requested preemptible only if its `cloud.yaml` entry says `preemptible: true` (RCC's only such entry, `c30p`, is
  commented out and misspelt `preemptive`). Private root `$SQG_ROOT/skyway_spot/`: `etc/cloud.yaml` = RCC's with
  `preemptible: true` added to `a3hg8` only; `etc/accounts` -> RCC's folder (no key copied; same budget and usage
  file). Use: `SQG_SKYWAYROOT=$SQG_ROOT/skyway_spot bash SQG/gcp/retry_zone.sh ...` (or `submit_zone.sh`), which sets
  `SKYWAYROOT` after `module load skyway`. Checked with fake skyway_* commands only. Skyway still records the
  on-demand $88.49/h price, and Google may stop a Spot VM at any time (no result, still billed). Re-copy
  `cloud.yaml` if RCC updates theirs.
- **One GPU is enough (user, 2026-12-02):** the solver runs only GPU 0 (`CUDA_VISIBLE_DEVICES=0`). The private
  `cloud.yaml` adds `a3hg1` = `a3-highgpu-1g` (26 vCPU, 234 GB, 1x H100 80GB), Spot, recorded at $11.06/h (1/8 of
  a3hg8 on demand, so the shared budget is over- not under-counted; ~$8.30 per 45 min session). Google offers A3 High
  below 8 GPUs only as Spot or flex-start. `retry_zone.sh` takes the type from `SQG_VM_TYPE` (default a3hg8).
  The on-demand loop `gcp_h100_retry_1201b` was stopped at try 7 (09:57, user's call; TERM to `submit_zone.sh`,
  no VM listed after). Spot loop: `SQG_SKYWAYROOT=$SQG_ROOT/skyway_spot SQG_VM_TYPE=a3hg1 retry_zone.sh ... 12 25`,
  log `$SQG_ROOT/sqg_profile/gcp_h100spot1g_1202.log`, started 10:03.
- **First H100 SXM5 result (2026-12-02, Spot `a3-highgpu-1g`, us-central1-a, try 1):** created 10:05, session
  10:06-10:15, `session rc=0`. Results: `$SQG_ROOT/sqg_profile/gcp_h100spot1g_1202/try1/results/`
  (`SQG_RESULTS_UNPACKED files=17`). GPU `NVIDIA H100 80GB HBM3`, driver 610.43.02, 700 W, 1980 MHz SM max.
  All gates pass: `SQG_MIDWAY_ENV_OK` (mathdx 1, cuFFT 11002, tile FFT 1.9e-7), `IR_PROBE_DONE failures=0`, valid +
  G32/GIF/TR_G32/TR_GIF true, seed 1 lean/lean_u1/lean_split gates OK, `ref` drift 0.17%, seed-1 `lean_u1` 2.8276
  vs probe 2.8320 (0.16%), 60 calls (not shortened). `INROW_MATH_TEST_OK`, `TILEROWS_MATH_TEST_OK`.
  Scored by hand against `SQG/gcp/PREDICTIONS_gcp_sxm5.md` (probe keys as `score_midway3_timing.py` `MS_KEY`):

  | solver | A100 | predicted [interval] | H100 SXM5 measured | in interval | speedup vs A100 |
  |---|---|---|---|---|---|
  | `ref` (seed 1) | 9.290 | 3.87 [2.73, 6.19] | 5.045 | yes | 1.84x |
  | `lean_u1` | 6.406 | 2.67 [1.88, 4.27] | 2.832 | yes | 2.26x |
  | `lean32ek_fast` | 2.696 | 1.50 [1.12, 2.07] | 1.462 | yes | 1.84x |
  | `if32_25` (`if32`) | 2.746 | 1.53 [1.14, 2.11] | 1.459 | yes | 1.88x |
  | `tilerows_if25` (`tilerows32_if_eager`) | 1.592 | 0.88 [0.66, 1.22] | 0.806 | yes | 1.98x |
  | `tilerows_inrow_if25` (`inrow32_if_eager`) | 1.470 | 0.82 [0.61, 1.13] | 0.728 | yes | 2.02x |

  6/6 inside their intervals. The f32 arms land at 1.84-2.02x (predicted 1.8x). Directional "f64 arms speed up more"
  is **not confirmed**: `lean_u1` yes (2.26x), `ref` no (1.84x). The in-row probe's own score: 13 confirmed, 2
  refuted (P11 `tile_rows_ir` 0.212 ms, P12 `cufft_cols_th` 0.062 ms). Never mix these into the NVL table.
- **Skyway cannot stop an A3 VM:** `skyway_stop` fails with `VM has a Local SSD attached but an undefined value for
  discard-local-ssd` (libcloud never sends it), so try 1 ended `SQG_ZONE_STOP_UNCONFIRMED` with the VM running.
  Stopped by hand at 10:16 with `ssh ... 'sudo shutdown -P now'`; "pending" (= STOPPING) then "stopped" by 10:17.
  `submit_zone.sh` now does this itself when `skyway_stop` fails (`SQG_ZONE_GUEST_SHUTDOWN`; checked with fake
  commands: works / not needed / both fail -> rc 5). The stopped VM still exists (its disk may bill a little);
  Skyway recorded $8.84 total spent (at our $11.06/h; the real Spot charge is lower).
- **Accounting (read in Skyway 2.2.0, 2026-12-02):** a create writes a usage row at price x the full walltime (our
  private price), stored, never re-priced. A stop outside `skyway_stop` (guest shutdown, Google preemption) leaves
  that projection in place until a later `skyway_cancel`/restart reconciles it from `lastStopTimestamp`. So Spot runs
  are over-counted, not missed. Gaps: RCC's own cloud.yaml has no `a3-highgpu-1g`/`-4g`, and a type not in the
  table is priced **-1.0 $/h** (`get_unit_price_instance`): the "Running Cost -0.75" in RCC-config listings, and a VM
  with no usage row (Skyway's lost-create bug) would *lower* the recorded usage. RCC should add those types. Stopped
  VMs' disks (hyperdisk-balanced bills provisioned performance too) are not in the ledger at all.
- **o1.2 training time on 4 H100 SXM5 (2026-12-02, Spot `a3-highgpu-4g`, us-east4-a, loop `gcp_o12spot4g_1202`
  try 1; session 20:37-20:46):** `GCP_O12_DONE failures=0`, `PROJECT_O12_GCP_OK arms=3`. Results (small files) in
  `SQG/analysis/results/gcp_o12spot4g_20261202/`. Gates: 4× `NVIDIA H100 80GB HBM3`, `SQG_MIDWAY_ENV_OK`,
  `O12_TEST_OK`, `O12_TR_TEST_OK`, val store sha256 = Midway's, every arm `O12_RUN_DONE` with finite losses and
  `O12_TR_GATE_VERDICT pass=True`. (Try 12 of the earlier loop had failed o1.2's per-member config-hash check:
  one checkpoint linked as 4 members; fixed in d42f559b.)

  | arm (4 H100, DDP) | s_step | peak | full o1.2 run, 4 H100 (measured) | 8 H100 | 1 H100 |
  |---|---|---|---|---|---|
  | `tilerows_inrow_if25`, batch 16 | **0.470 s** | 21.5 GiB | **89.9 h (3.7 d)** | 45.1 h | 358 h |
  | `tilerows_inrow_if25`, batch 32 (o1.2's own) | 0.680 s | 41.7 GiB | 65.1 h | 32.7 h | 259 h |
  | `tilerows_if25`, batch 16 (baseline) | 0.490 s | 21.6 GiB | 93.8 h | 47.1 h | 374 h |

  8- and 1-H100 columns reuse the 4-GPU s_step (all-reduce differs a little). Batch 32 halves the steps but changes
  the global batch (optimization, not just speed). vs A100 (Polaris 7853365, same arm, 4 GPUs): s_step 0.8885 ->
  0.470 s (1.89x), 169.4 -> 89.9 h. Of the H100 step, the solver is 300 × 0.728 ms = 0.218 s; the rest 0.252 s
  (A100 0.447 s: 1.77x).
  **Scored against `SQG/gcp/PREDICTIONS_gcp_o12.md` (+ addendum): 8/8 confirmed.** G1 completes + gate pass; G2
  s_step 0.470 in [0.37, 0.53]; G3 8-H100 45.1 h in [35, 49] (projected); G4 1-H100 358 h in [280, 395] (projected);
  G5 4-H100 89.9 h in [70, 98] (measured); G6 batch 32 fits (41.7 GiB) and completes; G7 s_step(b32) 0.680 in
  [0.52, 0.82] and 8-H100 b32 32.7 h < b16 45.1 h; G8 ratio 0.470 / 0.490 = 0.959 in [0.93, 0.97].
  Skyway recorded $33.18 for the 45-min slot (VM stopped by guest shutdown at ~20:46).
- **8 H100 SXM5, measured (2026-12-03, Spot `a3-highgpu-8g`, loop `gcp_o12spot8g_1202` try 12 of 48 after 11
  "out of capacity"; session 04:19-04:29):** 8 real checkpoints (members 1-4 at t=100 and t=200).
  `GCP_O12_DONE failures=0`, `PROJECT_O12_GCP_OK arms=3`; gates as for 4 GPUs (8× H100 80GB HBM3, env/tests OK,
  val store sha256 = Midway's, every arm `O12_RUN_DONE` + `O12_TR_GATE_VERDICT pass=True`). Files:
  `SQG/analysis/results/gcp_o12spot8g_20261203/`.

  | arm (8 H100, DDP) | s_step | full o1.2 run, 8 H100 (measured) | 4 H100 (measured) | 4 -> 8 speedup |
  |---|---|---|---|---|
  | `tilerows_inrow_if25`, batch 16 | **0.472 s** | **45.5 h (1.9 d)** | 89.9 h | 1.98x |
  | `tilerows_inrow_if25`, batch 32 | 0.681 s | 32.8 h | 65.1 h | 1.98x |
  | `tilerows_if25`, batch 16 | 0.492 s | 47.3 h | 93.8 h | 1.98x |

  Going from 4 to 8 GPUs adds ~0.002 s/step of all-reduce (0.470 -> 0.472): 99% scaling efficiency on one node.
  The 4-GPU-based projection for 8 GPUs (45.1 h) was within 1%. **Addendum 2 scored 4/4:** H1 completes + gates;
  H2 0.472 in [0.46, 0.50]; H3 45.5 h in [44, 49]; H4 0.681 in [0.67, 0.72]. Skyway recorded $66.37 (45-min slot);
  the stopped VM `mehta5-sqg-h100-r12-12030412` still exists.
- **Deleted** the stopped 1-GPU VM (user's call): `SKYWAYROOT=$SQG_ROOT/skyway_spot skyway_cancel -A rcc-gcp
  mehta5-sqg-h100-r1-12021003` -> "cost $8.2950 -> $2.5549" (13.9 min actual). Balance $96.90 of $100.
- **Unverified:** the a3 VM's disk size and H100 capacity.
