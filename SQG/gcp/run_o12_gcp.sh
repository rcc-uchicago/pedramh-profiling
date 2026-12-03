#!/bin/bash
# run_o12_gcp.sh -- o1.2 ITSELF (short: 4 epochs x 30 steps) on ALL the GPUs of a Google Cloud VM (4 or 8: torchrun,
# DDP, as in production), inside the image of build_sqg_sif_midway.sh, then the full-training projection
# (project_o12_gcp.py). The stages and knobs of ../analysis/opt/o12run/run_o12_tilerows_midway.sh (Jobs 3B/3C), but:
#   - one process per GPU on this VM (SQG_O12_NGPU overrides the count; the Midway rehearsal uses 2);
#   - member m's own t=100 checkpoint per rank (SQG_O12_CKPTS; o1.2 checks each config hash), one segment each
#     (o1.2 wraps around: fine for timing, not for science);
#   - arms run in order only while the time left covers their limit: tilerows_inrow_if25 (the one asked for),
#     tilerows_inrow_if25_b32 (o1.2's own BATCH_SIZE 32; may not fit 80 GB), tilerows_if25 (same-job baseline).
#   bash SQG/gcp/run_o12_gcp.sh <sqg_env.sif> <ckpt_t0100.00.npz> <val store dir> <out dir> <minutes>  (bundle root)
# Predictions: SQG/gcp/PREDICTIONS_gcp_o12.md (written before the run). GPU label as run_inrow_gcp.sh: any GPU but an
# H100 is a REHEARSAL. End token (every exit path): GCP_O12_DONE failures=N.
set -o pipefail
SIF="$(realpath "$1")"; CKPT="$(realpath "$2")"; VAL="$(realpath "$3")"; OUT="$(realpath -m "$4")"
MINUTES="${5:?minutes}"
FAILURES=0
fail() { echo "ERROR $*"; FAILURES=$((FAILURES + 1)); }
trap 'echo "GCP_O12_DONE failures=$FAILURES"' EXIT
END=$(( $(date +%s) + MINUTES * 60 ))
SRC="$PWD"
[ -s "$SIF" ] && [ -s "$CKPT" ] && [ -s "$VAL/theta.npy" ] && [ -s "$VAL/attrs.json" ] || { fail GCP_O12_MISSING_INPUT; exit 2; }
sha256sum -c --quiet MANIFEST.sha256 || { fail GCP_BUNDLE_SHA; exit 3; }
(cd SQG/fixed_ring && sha256sum -c --quiet SHA256SUMS) || { fail GCP_SOLVER_SHA; exit 3; }
LABEL_TAIL="_frozen_ring_NU_B_v2_nu0.0002_B1_mu1_kf3.5_dkf0.5_seed1_N4096_dt5e-06_Tstart0_Tspin20_Tprod1100_save0.0025_pair0.02"
NG="${SQG_O12_NGPU:-$(nvidia-smi -L | grep -c '^GPU ')}"
[ "$NG" -ge 2 ] || { fail "GCP_O12_NGPU $NG (needs 2+: 4 or 8 on Google, 2 for the rehearsal)"; exit 2; }
mkdir -p "$OUT/tmp/warp_cache" "$OUT/o12" || exit 2
# Real checkpoints only, each in its own member's folder: o1.2 asserts each checkpoint's config_hash is its member's
# (one copy linked as several members failed that check on try 12, 2026-12-02). SQG_O12_CKPTS holds m0N.npz (t=100)
# and optionally m0N_tTTTT.npz (another time of member N), uploaded as files through SQG_UPLOAD_EXTRA
# (h100_o12_session.sh: ~). Members 1..min(N GPUs, 4) exist; o1.2 deals the checkpoints out to the ranks, one segment
# each, so 8 GPUs need 8 checkpoints (members 1-4 at t=100 and t=200).
CKS="${SQG_O12_CKPTS:-$(dirname "$CKPT")/o12_ckpts}"
NM=$(( NG < 4 ? NG : 4 ))
MEMBERS=""
NCK=0
for m in $(seq 1 "$NM"); do
    mm="$(printf %02d "$m")"
    CK="train/trainingdata_m${mm}${LABEL_TAIL}/checkpoint"
    mkdir -p "$OUT/$CK" || exit 2
    src="$CKS/m${mm}.npz"; [ "$m" = 1 ] && [ ! -s "$src" ] && src="$CKPT"
    for f in "$src" "$CKS"/m${mm}_t[0-9][0-9][0-9][0-9].npz; do
        [ -e "$f" ] || continue
        case "$f" in *_t[0-9][0-9][0-9][0-9].npz) t="${f##*_t}"; t="${t%.npz}" ;; *) t=0100 ;; esac
        [ "$(stat -L -c %s "$f" 2>/dev/null)" = 402853585 ] || { fail "GCP_O12_CKPT_BAD member $m ($f)"; exit 2; }
        ln "$f" "$OUT/$CK/ckpt_t${t}.00.npz" 2>/dev/null || cp -L "$f" "$OUT/$CK/ckpt_t${t}.00.npz" \
            || { fail GCP_CKPT_COPY; exit 2; }
        NCK=$(( NCK + 1 ))
    done
    MEMBERS+="${MEMBERS:+;}$m"
done
[ "$NCK" -ge "$NG" ] || { fail "GCP_O12_CKPT_TOO_FEW $NCK checkpoints for $NG GPUs"; exit 2; }
CVD="$(seq -s, 0 $(( NG - 1 )))"
echo "gpus=$NG CUDA_VISIBLE_DEVICES=$CVD members=${MEMBERS//;/,} checkpoints=$NCK"
sha256sum "$VAL/theta.npy" "$VAL/attrs.json" | tee "$OUT/val_store.sha256"
sha256sum SQG/o1.2-TrainUViT_m16_tendency.py SQG/analysis/opt/o12run/*.py > "$OUT/o12_source.sha256"

export CUDA_VISIBLE_DEVICES="$CVD"
# apptainer's --env splits on commas, so the device list goes in through APPTAINERENV_ (kept by --cleanenv).
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CVD"
nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv \
    | tee "$OUT/gpu.csv"
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)"
case "$GPU" in *H100*) LABEL="H100 on Google Cloud, not Midway's NVL" ;; *) LABEL="REHEARSAL, not a result" ;; esac
echo "$LABEL: $GPU" | tee "$OUT/LABEL"

ENVS="TMPDIR=/out/tmp,WARP_CACHE_PATH=/out/tmp/warp_cache,PYTHONUNBUFFERED=1"
ENVS+=",SQG_ASQG_PY=/src/SQG/fixed_ring/A-SQG_data.py,SQG_TRAINING_ROOT=/out/train,WANDB_MODE=offline"
ENVS+=",PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,HDF5_USE_FILE_LOCKING=FALSE,PYTHONDONTWRITEBYTECODE=1"
ENVS+=",XLA_PYTHON_CLIENT_PREALLOCATE=false,OMP_NUM_THREADS=8"
APP=(apptainer exec --nv --cleanenv --no-home --bind "$SRC:/src:ro" --bind "$OUT:/out" --bind "$VAL:/val:ro"
     --pwd /src --env "$ENVS")
RUN=("${APP[@]}" "$SIF")
H=SQG/analysis/opt/o12run
LIBS=(--warp-path /opt/pylibs/warp-1.17.0 --nvmath-path /opt/pylibs/nvmath-1.0.0)
left() { echo $(( END - $(date +%s) )); }
stage() { echo "=== $1: $(date '+%T'), $(left) s left"; }

stage env
"${RUN[@]}" python SQG/midway3/midway_env_extra.py --out /out "${LIBS[@]}" --expect-gpus "$NG" 2>&1 \
    | tee "$OUT/midway_env_extra.log"
grep -q '"mathdx": 1' "$OUT/midway_env_extra.log" && grep -q '"cufft_version": 11002' "$OUT/midway_env_extra.log" \
    || { fail GCP_ENV; exit 4; }
if [ "${LABEL%%,*}" != REHEARSAL ]; then
    grep -q "^SQG_MIDWAY_ENV_OK" "$OUT/midway_env_extra.log" || { fail GCP_ENV_NO_TOKEN; exit 4; }
fi

stage tests
"${RUN[@]}" python $H/test_o12run.py > "$OUT/test_o12run.log" 2>&1; tail -n 2 "$OUT/test_o12run.log"
grep -q O12_TEST_OK "$OUT/test_o12run.log" || { fail O12_TEST; exit 5; }
"${RUN[@]}" python $H/test_tilerows_advance.py > "$OUT/test_tilerows_advance.log" 2>&1
tail -n 2 "$OUT/test_tilerows_advance.log"
grep -q O12_TR_TEST_OK "$OUT/test_tilerows_advance.log" || { fail O12_TR_TEST; exit 5; }
"${RUN[@]}" bash -c "cd SQG && python -c 'import model_UViT; print(\"O12_MODEL_IMPORT_OK\")'" \
    > "$OUT/model_import.log" 2>&1
grep -q O12_MODEL_IMPORT_OK "$OUT/model_import.log" || { fail O12_MODEL_IMPORT; cat "$OUT/model_import.log"; exit 5; }

# Option C's knobs (run_o12_tilerows_midway.sh); members 1..N (a comma list: through APPTAINERENV_, as above).
export APPTAINERENV_O12_MEMBERS="${MEMBERS//;/,}"
KNOBS="O12_VAL_STORE=/val,O12_BATCH=16,O12_START_PAIRS=600,O12_N_EPOCH=4,O12_STEPS_PER_EPOCH=30"
KNOBS+=",O12_N_VAL=64,O12_BUF=16384,O12_TR_GATE=1,O12_WARP_CACHE=/out/tmp/warp_cache"
KNOBS+=",O12_WARP_PATH=/opt/pylibs/warp-1.17.0,O12_NVMATH_PATH=/opt/pylibs/nvmath-1.0.0"
LOGS=()
for a in ${SQG_O12_ARMS:-tilerows_inrow_if25 tilerows_inrow_if25_b32 tilerows_if25}; do
    s="$a"; extra=""
    case "$a" in *_b32) s="${a%_b32}"; extra=",O12_BATCH=32" ;; esac
    LIMIT=480; [ "${SQG_O12_LIMIT:-}" ] && LIMIT="$SQG_O12_LIMIT"
    if [ "$(left)" -lt $(( LIMIT + 60 )) ]; then echo "WARN GCP_O12_ARM_SKIPPED $a ($(left) s left)"; continue; fi
    stage "arm $a (solver $s${extra:+, ${extra#,}}; limit $LIMIT s)"
    mkdir -p "$OUT/o12/$a"
    timeout --signal=TERM --kill-after=30 "$LIMIT" "${APP[@]}" --env "$KNOBS$extra,O12_SOLVER=$s,O12_OUT=/out/o12/$a" \
        "$SIF" python -m torch.distributed.run --standalone --nproc_per_node="$NG" --max_restarts=0 $H/o12_polaris.py \
        > "$OUT/o12/$a.log" 2> "$OUT/o12/$a.err"
    rc=$?
    [ "$rc" = 0 ] || fail "O12_ARM_RC arm=$a rc=$rc (124 = timeout)"
    if grep -q "O12_RUN_DONE solver=$s" "$OUT/o12/$a.log"; then LOGS+=(--log "$a=/out/o12/$a.log")
    else fail "O12_ARM_NO_TOKEN arm=$a"; tail -n 15 "$OUT/o12/$a.err"; fi
    grep -E "^(O12_(FILL|EPOCH|PHASES|RUN_DONE|TR_GATE|GATE)|ERROR|epoch [0-9]+:|peak GPU|ConvNextUViT|buffer filled)" \
        "$OUT/o12/$a.log" | cut -c1-220 || true
    rm -rf "$OUT/o12/$a/model_ckpt"                           # o1.2's model checkpoints: not results, never sent back
    du -sh "$OUT/o12/$a" | cut -f1 | sed "s/^/arm dir size: /"
done

stage projection
if [ "${#LOGS[@]}" -gt 0 ]; then
    "${RUN[@]}" python SQG/gcp/project_o12_gcp.py "${LOGS[@]}" --out /out 2>&1 | tee "$OUT/project_o12_gcp.log"
    grep -q PROJECT_O12_GCP_OK "$OUT/project_o12_gcp.log" || fail GCP_O12_PROJECTION
else
    fail GCP_O12_NO_ARM
fi
stage end
