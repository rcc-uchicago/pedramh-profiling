#!/bin/bash
# rehearse_o12_midway.sh -- rehearse run_o12_gcp.sh (o1.2 itself, 2 GPUs under torchrun, in the image) on Midway3's general `gpu`
# partition before any cloud GPU time is paid for: catches a missing bundle file, a path, or a crash. A REHEARSAL:
# no timing from it is a result. One arm (tilerows_inrow_if25, batch 16: Polaris peaked at 21 GB, the Quadro RTX 6000
# has 24) and a longer arm limit, as this GPU is slower than an H100.
#   SQG_BUNDLE_O12=1 bash SQG/gcp/make_bundle.sh <new dir>; sbatch SQG/gcp/rehearse_o12_midway.sh <image.sif> <bundle>
# End token: SQG_O12_REHEARSAL_DONE run=<rc>; also read GCP_O12_DONE and PROJECT_O12_GCP_OK in the log.
#SBATCH --job-name=sqg-rehearse-o12
#SBATCH --account=pi-pedramh
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=SQG/analysis/logs/midway3_rehearse_o12_%j.out
#SBATCH --error=SQG/analysis/logs/midway3_rehearse_o12_%j.err
set -o pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR SQG_REHEARSE_NOT_IN_JOB (use sbatch)"; exit 2; }
SIF="$1"; BUNDLE="$2"
SQG_ROOT="${SQG_ROOT:-/project/rcc/mehta5/sqg_midway3}"
L="/scratch/local/jobs/${SLURM_JOB_ID}"
RES="$SQG_ROOT/sqg_profile/rehearse_o12_${SLURM_JOB_ID}"
module load apptainer/1.4.1
unset PYTHONPATH PYTHONHOME
mkdir -p "$RES"
cp "$SIF" "$L/sqg_env.sif" && cp -r "$BUNDLE" "$L/bundle" && cp -r "$SQG_ROOT/val_store" "$L/val_store" \
    || { echo "ERROR SQG_REHEARSE_COPY"; exit 2; }
[ -s "$L/bundle/SQG/gcp/run_o12_gcp.sh" ] || { echo "ERROR SQG_REHEARSE_NOT_O12_BUNDLE (SQG_BUNDLE_O12=1)"; exit 2; }
CKPT=("$SQG_ROOT"/AllTrainData/trainingdata_m01*/checkpoint/ckpt_t0100.00.npz)
cd "$L/bundle" || exit 2
echo "=== host=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader -i 0): $(date '+%T')"
SQG_O12_NGPU=2 SQG_O12_ARMS=tilerows_inrow_if25 SQG_O12_LIMIT=1500 \
    bash SQG/gcp/run_o12_gcp.sh "$L/sqg_env.sif" "${CKPT[0]}" "$L/val_store" "$L/out" 45; R=$?
[ -d "$L/out" ] && rsync -a --exclude=train --exclude=tmp --exclude='*.npz' "$L/out" "$RES"/
echo "results: $RES"
echo "SQG_O12_REHEARSAL_DONE run=$R"
