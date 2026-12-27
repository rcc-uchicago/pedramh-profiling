#!/bin/bash
# ============================================================================
# Submits the overfitting tests (overfitting.py; PREREG.md in the output directory) as a chain of five restartable
# jobs, each starting when the one before it ends (afterany), on one queue (default preemptable):
#   1-3. the ocean changed by +2 K and -2 K for the December model and +2 K for SD: the 30-year test's job with
#        SST_OFFSET_K set, 8 runs from the alternative start dates to the end of 2049;
#   4.   the 3-day forecasts from training and held-out years (polaris_overfitting.pbs, MODE=gap);
#   5.   the analysis (MODE=analyse), which reads the 100-year tests too.
# Run it from makani_sfno/:  bash thirty_year_test/submit_overfitting.sh [QUEUE]
# Prints one job id per line and OVERFITTING_QUEUED last, or a line starting with ERROR.
# ============================================================================
set -uo pipefail
die() { echo "ERROR OVERFITTING_SUBMIT $*"; exit 1; }
[ -f thirty_year_test/polaris_overfitting.pbs ] || die "run from makani_sfno/"
QUEUE="${1:-preemptable}"
SHARED=/eagle/projects/lighthouse-uchicago/members/mehta5
E="${SHARED}/runs/makani_eval/thirty_year_tests"
OUT="${E}/overfitting_2026-12-16"
RUNS="${SHARED}/runs/makani_mn_scaling/e3sm_mn_scaling"
PACK="${SHARED}/data/e3sm_makani_alldata_production"
VENV="${SHARED}/conda-envs/sfno-venv"
DEC=ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1
SD=ezsd_z3diag_sfcmask_4n_b32_e40_scratch_fp32_nf4_seed1
[ -f "${OUT}/PREREG.sha256" ] || die "no pre-registration in ${OUT}"
COMMON="EXTRACT_EMA=1,HEIGHT_FIX=15:16:17,DRY_AIR=on,DATES=alt,COMPARE_TO=none,KEEP_NC=0,END_YEAR=2049,HORIZONS=30"
COMMON="${COMMON},PACK=${PACK},POLARIS_SFNO_VENV=${VENV}"
prev=""

submit() {  # log walltime settings pbs -> sets prev to the new job id
    local dep=()
    [ -z "${prev}" ] || dep=(-W "depend=afterany:${prev}")
    local id
    id="$(qsub -q "${QUEUE}" -r y -l "walltime=$2" "${dep[@]}" -o "$1" -v "$3" "$4" 2>&1)" || die "qsub: ${id}"
    [[ "${id}" == *.polaris-pbs* ]] || die "qsub: ${id}"
    prev="${id}"
    echo "${id%%.*} $(basename "$(dirname "$1")")/$(basename "$1")"
}

sst() {  # name run offset_k
    local out="${E}/$1"
    [ ! -e "${out}" ] || die "TEST_EXISTS ${out}"
    mkdir -p "${out}"
    submit "${out}/job.log" 01:00:00 "RUN_DIR=${RUNS}/$2,CKPT=${RUNS}/$2/training_checkpoints/ckpt_mp0_v39.tar,NAME=$1,OUT_DIR=${out},SST_OFFSET_K=$3,${COMMON}" \
        thirty_year_test/polaris_thirty_year_test.pbs
}

sst overfit_dec_sst_p2 "${DEC}" 2
sst overfit_dec_sst_m2 "${DEC}" -2
sst overfit_sd_sst_p2 "${SD}" 2
submit "${OUT}/gap_job.log" 01:30:00 "MODE=gap,OUT_DIR=${OUT},PACK=${PACK},POLARIS_SFNO_VENV=${VENV}" \
    thirty_year_test/polaris_overfitting.pbs
submit "${OUT}/analyse_job.log" 02:00:00 "MODE=analyse,OUT_DIR=${OUT},PACK=${PACK},POLARIS_SFNO_VENV=${VENV},DEC_LONG=${E}/december_100yr,SD_LONG=${E}/sd_seed1_e40_100yr,DEC_P2=${E}/overfit_dec_sst_p2,DEC_M2=${E}/overfit_dec_sst_m2,SD_P2=${E}/overfit_sd_sst_p2" \
    thirty_year_test/polaris_overfitting.pbs
echo "OVERFITTING_QUEUED queue=${QUEUE} last=${prev%%.*} out=${OUT}"
