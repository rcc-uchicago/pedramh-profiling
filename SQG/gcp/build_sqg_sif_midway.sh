#!/bin/bash
# build_sqg_sif_midway.sh -- build the SQG Apptainer image on Midway3's `build` partition (a compute node with internet).
#   sbatch SQG/gcp/build_sqg_sif_midway.sh          (from the repo root)
# Output: $SQG_ROOT/images/sqg_env_<jobid>.sif + .sha256 + _freeze.txt. Scratch files stay on the node's local disk.
# GPU checks are separate (check_sqg_sif.sh, on a GPU VM). End token: SQG_SIF_BUILT.
#SBATCH --job-name=sqg-sif
#SBATCH --account=pi-pedramh
#SBATCH --partition=build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=SQG/analysis/logs/midway3_sif_%j.out
#SBATCH --error=SQG/analysis/logs/midway3_sif_%j.err
set -eo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "ERROR SQG_SIF_NOT_IN_JOB (use sbatch)"; exit 2; }
cd "$SLURM_SUBMIT_DIR"
module load apptainer/1.4.1
SQG_ROOT="${SQG_ROOT:-/project/rcc/mehta5/sqg_midway3}"
W="/scratch/local/jobs/${SLURM_JOB_ID}/sif"
mkdir -p "$W/tmp" "$W/cache" "$SQG_ROOT/images"
export APPTAINER_TMPDIR="$W/tmp" APPTAINER_CACHEDIR="$W/cache"
unset PYTHONPATH PYTHONHOME
echo "host=$(hostname) $(apptainer --version) work=$W"
df -h "$W" | tail -1
unshare -Ur true || { echo "ERROR SQG_SIF_NO_USERNS"; exit 3; }
for u in https://registry-1.docker.io/v2/ https://pypi.org/simple/pip/; do
    code="$(curl -sS -o /dev/null -m 20 -w '%{http_code}' "$u")" || { echo "ERROR SQG_SIF_NO_NETWORK $u"; exit 4; }
    echo "network $u -> $code"                          # docker.io answers 401 without a token: reachable
done
cp SQG/gcp/sqg_env.def SQG/polaris/requirements-sqg.txt SQG/polaris/requirements-wdenv.txt "$W"/
cd "$W"
T0=$(date +%s)
apptainer build --mksquashfs-args "-processors ${SLURM_CPUS_PER_TASK}" sqg_env.sif sqg_env.def
echo "build took $(( $(date +%s) - T0 )) s"
apptainer exec --cleanenv --no-home sqg_env.sif cat /opt/sqg/freeze.txt > freeze.txt
for p in jax==0.4.28 jaxlib==0.4.28 torch==2.3.1 numpy==1.26.4 pyqg-jax==0.8.1 nvidia-cufft-cu12==11.0.2.54 \
         nvidia-cudnn-cu12==8.9.2.26; do
    grep -qiE "^${p//./\\.}(\+.*)?$" freeze.txt || { echo "ERROR SQG_SIF_PIN $p (have: $(grep -i "^${p%%==*}==" freeze.txt))"; exit 5; }
done
apptainer exec --cleanenv --no-home sqg_env.sif sh -c \
    'cd /opt/pylibs && ls -d warp-1.17.0/warp nvmath-1.0.0/nvmath nvmath-1.0.0/cuda/core nvmath-1.0.0/cuda/bindings'
DEST="$SQG_ROOT/images/sqg_env_${SLURM_JOB_ID}"
cp freeze.txt "${DEST}_freeze.txt"
cp sqg_env.sif "${DEST}.sif"
A="$(sha256sum < sqg_env.sif)"; B="$(sha256sum < "${DEST}.sif")"
[ "$A" = "$B" ] || { echo "ERROR SQG_SIF_COPY"; exit 6; }
echo "${A%% *}  sqg_env_${SLURM_JOB_ID}.sif" > "${DEST}.sha256"
echo "SQG_SIF_BUILT ${DEST}.sif $(stat -c %s "${DEST}.sif") bytes sha256=${A%% *}"
