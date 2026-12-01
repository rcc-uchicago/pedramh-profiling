#!/bin/bash
# rehearse_midway.sh -- check the image, then rehearse run_inrow_gcp.sh, on one GPU of Midway3's general `gpu`
# partition, before any cloud GPU time is paid for. A REHEARSAL: no timing from it is a result.
#   sbatch SQG/gcp/rehearse_midway.sh <image.sif> <bundle dir>      (from the repo root)
# End token: SQG_REHEARSAL_DONE check=<rc> run=<rc>; also read SQG_SIF_L4_OK and GCP_IR_DONE in the log.
#SBATCH --job-name=sqg-rehearse
#SBATCH --account=pi-pedramh
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=SQG/analysis/logs/midway3_rehearse_%j.out
#SBATCH --error=SQG/analysis/logs/midway3_rehearse_%j.err
set -o pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR SQG_REHEARSE_NOT_IN_JOB (use sbatch)"; exit 2; }
SIF="$1"; BUNDLE="$2"
SQG_ROOT="${SQG_ROOT:-/project/rcc/mehta5/sqg_midway3}"
L="/scratch/local/jobs/${SLURM_JOB_ID}"
RES="$SQG_ROOT/sqg_profile/rehearse_${SLURM_JOB_ID}"
module load apptainer/1.4.1
unset PYTHONPATH PYTHONHOME
mkdir -p "$RES"
cp "$SIF" "$L/sqg_env.sif" && cp -r "$BUNDLE" "$L/bundle" || { echo "ERROR SQG_REHEARSE_COPY"; exit 2; }
CKPT=("$SQG_ROOT"/AllTrainData/trainingdata_m01*/checkpoint/ckpt_t0100.00.npz)
cd "$L/bundle" || exit 2
echo "=== host=$(hostname) image check: $(date '+%T')"
bash SQG/gcp/check_sqg_sif.sh "$L/sqg_env.sif" "$L/check"; C=$?
R=skipped
if [ "$C" = 0 ]; then
    echo "=== rehearsal: $(date '+%T')"
    bash SQG/gcp/run_inrow_gcp.sh "$L/sqg_env.sif" "${CKPT[0]}" "$L/out" 38; R=$?
fi
for d in check out; do                                     # logs and JSON only, never the checkpoint or the caches
    [ -d "$L/$d" ] && rsync -a --exclude=train --exclude=tmp --exclude='*.npz' "$L/$d" "$RES"/
done
echo "results: $RES"
echo "SQG_REHEARSAL_DONE check=$C run=$R"
