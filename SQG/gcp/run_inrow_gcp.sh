#!/bin/bash
# run_inrow_gcp.sh -- the solver step on ONE GPU of a Google Cloud VM (RCC Skyway): the stages of
# ../analysis/opt/inrow/run_inrow_midway.sh with Skyway paths and no Slurm, inside the image of build_sqg_sif_midway.sh.
#   bash SQG/gcp/run_inrow_gcp.sh <sqg_env.sif> <ckpt_t0100.00.npz> <out dir> <minutes>       (from the bundle root)
# Harnesses and measurement settings are unchanged, except --budget-min/--deadline, which fit <minutes>.
# GPU label (written to <out>/LABEL): any GPU except an H100 is a REHEARSAL, never a result. Google's a3-highgpu is
# H100 **SXM5 80 GB**: not Midway's H100 NVL, so it is not scored against PREDICTIONS_midway3_timing.md.
# Results are written after each stage. End token (every exit path): GCP_IR_DONE failures=N.
set -o pipefail
SIF="$(realpath "$1")"; CKPT="$(realpath "$2")"; OUT="$(realpath -m "$3")"; MINUTES="${4:?minutes}"
FAILURES=0
fail() { echo "ERROR $*"; FAILURES=$((FAILURES + 1)); }
trap 'echo "GCP_IR_DONE failures=$FAILURES"' EXIT
END=$(( $(date +%s) + MINUTES * 60 ))
SRC="$PWD"
[ -s "$SIF" ] && [ -s "$CKPT" ] || { fail GCP_MISSING_INPUT; exit 2; }
sha256sum -c --quiet MANIFEST.sha256 || { fail GCP_BUNDLE_SHA; exit 3; }
(cd SQG/fixed_ring && sha256sum -c --quiet SHA256SUMS) || { fail GCP_SOLVER_SHA; exit 3; }
LABEL_TAIL="_frozen_ring_NU_B_v2_nu0.0002_B1_mu1_kf3.5_dkf0.5_seed1_N4096_dt5e-06_Tstart0_Tspin20_Tprod1100_save0.0025_pair0.02"
CK="train/trainingdata_m01${LABEL_TAIL}/checkpoint"
mkdir -p "$OUT/tmp/warp_cache" "$OUT/$CK" || exit 2
cp "$CKPT" "$OUT/$CK/ckpt_t0100.00.npz" || { fail GCP_CKPT_COPY; exit 2; }

export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv \
    | tee "$OUT/gpu.csv"
nvidia-smi topo -m > "$OUT/topo.txt" 2>&1
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)"
case "$GPU" in *H100*) LABEL="H100 on Google Cloud, not Midway's NVL" ;; *) LABEL="REHEARSAL, not a result" ;; esac
echo "$LABEL: $GPU" | tee "$OUT/LABEL"

RUN=(apptainer exec --nv --cleanenv --no-home --bind "$SRC:/src:ro" --bind "$OUT:/out" --pwd /src
     --env CUDA_VISIBLE_DEVICES=0,TMPDIR=/out/tmp,WARP_CACHE_PATH=/out/tmp/warp_cache,SQG_INIT=random
     --env SQG_ASQG_PY=/src/SQG/fixed_ring/A-SQG_data.py,SQG_TRAINING_ROOT=/out/train
     --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,HDF5_USE_FILE_LOCKING=FALSE,PYTHONDONTWRITEBYTECODE=1
     "$SIF" python)
O=SQG/analysis/opt
LIBS=(--warp-path /opt/pylibs/warp-1.17.0 --nvmath-path /opt/pylibs/nvmath-1.0.0)
left() { echo $(( END - $(date +%s) )); }
stage() { echo "=== $1: $(date '+%T'), $(left) s left"; }

stage env
"${RUN[@]}" SQG/midway3/midway_env_extra.py --out /out "${LIBS[@]}" --expect-gpus 1 2>&1 | tee "$OUT/midway_env_extra.log"
grep -q '"mathdx": 1' "$OUT/midway_env_extra.log" && grep -q '"cufft_version": 11002' "$OUT/midway_env_extra.log" \
    || { fail GCP_ENV; exit 4; }
if [ "${LABEL%%,*}" != REHEARSAL ]; then
    grep -q "^SQG_MIDWAY_ENV_OK" "$OUT/midway_env_extra.log" || { fail GCP_ENV_NO_TOKEN; exit 4; }
fi

stage "math tests"
"${RUN[@]}" $O/inrow/test_inrow_math.py 2>&1 | tee "$OUT/test_inrow_math.log" | tail -2
grep -q INROW_MATH_TEST_OK "$OUT/test_inrow_math.log" || { fail INROW_MATH_TEST; exit 5; }
"${RUN[@]}" $O/tilerows/test_tilerows_math.py 2>&1 | tee "$OUT/test_tilerows_math.log" | tail -2
grep -q TILEROWS_MATH_TEST_OK "$OUT/test_tilerows_math.log" || { fail TR_MATH_TEST; exit 5; }

stage "in-row probe (first: it covers the solvers we care about most)"
"${RUN[@]}" $O/inrow/inrow_probe.py --out /out --tag prod --ckpt "1:/out/$CK/ckpt_t0100.00.npz" "${LIBS[@]}" \
    --deadline $(( END - 60 )) > "$OUT/inrow_probe_prod.log" 2>&1 || fail IR_PROBE_RC
grep -q "IR_PROBE_DONE failures=0" "$OUT/inrow_probe_prod.log" || fail IR_PROBE_NOT_CLEAN
grep -E "^(IR_|ERROR)" "$OUT/inrow_probe_prod.log"
# No JSON = it crashed before measuring anything: stop, rather than pay for the seed 1 baselines alone.
[ -s "$OUT/inrow_probe_prod.json" ] || { fail GCP_PROBE_NO_JSON; tail -15 "$OUT/inrow_probe_prod.log"; exit 6; }
"${RUN[@]}" $O/inrow/score_inrow.py /out/inrow_probe_prod.json 2>&1 | tee "$OUT/score_inrow.log" || fail IR_SCORE

L=$(left)
if [ "$L" -ge 720 ]; then                                  # Polaris' seed 1 took 8.2 min
    B=$(( (L - 120) / 60 )); [ "$B" -gt 14 ] && B=14
    stage "seed 1 (budget $B min)"
    timeout -k 30 $(( L - 60 )) "${RUN[@]}" $O/seed1/run_seed1.py --out /out/seed1 --budget-min "$B" \
        > "$OUT/seed1.log" 2>&1 || fail IR_SEED1_RC
    grep -q SEED1_DONE "$OUT/seed1.log" || fail IR_SEED1_NO_TOKEN
    grep -E '^(SEED1_(GATE_OK|BENCH|OPTSTEP|LONG|DONE)|ERROR |WARN )' "$OUT/seed1.log"
else
    echo "WARN GCP_SEED1_SKIPPED ($L s left)"
fi
stage end
