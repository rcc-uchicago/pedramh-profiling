#!/bin/bash
# B′ training arms on preemptable (prereg runs/makani_eval/bprime_2026-11-14/prereg_bprime.md).
#   bash polaris/submit_bprime.sh bprime    # capped (sigma/delta)^2 weights, G4D's seed (unset)
#   bash polaris/submit_bprime.sh control   # G4D's own config, SEED=1: the seed control
# VARS = submit_g1_nf4_scratch.sh dryair (G4D = f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4), with
# only these differences, each declared in the provenance file:
#   EPOCHS 23 -> 43 (G4D reached e43 through a resume; the SGDR schedule is per-epoch and the
#   same either way), RUN_NUM, CONFIG_YAML or SEED (the arm), WANDB 1 -> 0 (logging only;
#   a wandb'd depth-4 run hung to its wall on 10-15), and the scaling CSV (a fresh file, so the
#   SCALING_CSV_SCHEMA_DRIFT guard that failed G4D's e63 resume cannot fire).
# Must run from the PINNED arm-bprime worktree with a clean, committed HEAD.
set -euo pipefail
ARM="${1:?bprime|control}"; WALL="${WALL:-24:00:00}"
M=/eagle/projects/lighthouse-uchicago/members/mehta5
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${ARM}" in
    bprime)  CFG=e3sm_alldata_nosoil_bprime.yaml; SEED_VAR="";        SUFFIX=bprime ;;
    control) CFG=e3sm_alldata_nosoil.yaml;        SEED_VAR=",SEED=1"; SUFFIX=seed1 ;;
    *) echo "ERROR ARM must be bprime or control"; exit 2 ;;
esac
case "${HERE}" in */.claude/worktrees/arm-bprime/makani_sfno) ;; *) echo "ERROR NOT_PINNED_WORKTREE: ${HERE}"; exit 2 ;; esac
SHA="$(git -C "${HERE}" rev-parse --short=12 HEAD)"
# The config the job will read must be the committed one, byte for byte (object-only git, no tree walk).
for f in "polaris/${CFG}" polaris/e3sm_alldata_nosoil_bprime.yaml polaris/polaris_bprime_train.pbs \
         polaris/polaris_makani_multinode_scaling.pbs polaris/bprime_ckpt_check.py \
         src/sfno_training/train_plasim.py src/sfno_training/trainer/plasim_trainer.py; do
    want=$(git -C "${HERE}" show "HEAD:makani_sfno/${f}" | sha256sum | cut -d' ' -f1)
    got=$(sha256sum "${HERE}/${f}" | cut -d' ' -f1)
    [ "${want}" = "${got}" ] || { echo "ERROR UNCOMMITTED_CHANGE: ${f} differs from HEAD ${SHA}"; exit 2; }
done
NODES=4; LB=2; EPOCHS=43
RUN_NUM="f_nosoil_${NODES}n_b32_e${EPOCHS}_scratch_fp32_dryair_nf4_${SUFFIX}"
[ -e "${M}/runs/makani_mn_scaling/e3sm_mn_scaling/${RUN_NUM}" ] && { echo "ERROR RUN_DIR_EXISTS ${RUN_NUM} (would resume)"; exit 2; }
# The verdict reads every <run>.log / <run>.before_*.log as this run's starts: none may predate it.
compgen -G "${M}/runs/makani_mn_scaling/${RUN_NUM}.*log" > /dev/null && { echo "ERROR RUN_LOGS_EXIST ${RUN_NUM}"; exit 2; }
VARS="TARGET_NODES=${NODES},HPAR=1,WPAR=1,LOCAL_BATCH=${LB},FULL=1,EPOCHS=${EPOCHS},EVAL_SAMPLES=512,WANDB=0"
VARS="${VARS},RUN_NUM=${RUN_NUM},LR=2.0E-3,BETA2=0.95,MAX_GRAD_NORM=32"
VARS="${VARS},SCHED=CosineAnnealingWarmRestarts,SCHED_T0=20,SCHED_TMULT=1,SCHED_MIN_LR=1.0E-6"
VARS="${VARS},WARMUP_EPOCHS=3,LR_START=0.01,CKPT_VERSIONS=250,EMA=1,EMA_DECAY=0.9995"
VARS="${VARS},CONFIG_YAML=${CFG},PACK=${M}/data/e3sm_makani_alldata_production"
VARS="${VARS},MAKANI_SCALING_CSV=${M}/bench/makani_bprime.csv,AMP_MODE=none,CONSERVE_DRY_AIR=1,MULTISTEP=5"
VARS="${VARS},ARM=${ARM},WORKTREE_SHA=${SHA}${SEED_VAR}"
PROV="${M}/runs/makani_mn_scaling/${RUN_NUM}.provenance.txt"
{
    echo "run=${RUN_NUM}  submitted=$(date -u +%FT%TZ)  by=submit_bprime.sh  git=${SHA}  arm=${ARM}"
    echo "route=scratch  nodes=${NODES} (+0 spare)  local_batch=${LB}  global_batch=32  epochs=${EPOCHS}  amp_mode=none  multistep=5 (n_future 4)"
    echo "base recipe = G4D (f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4, faf610d2); the ONLY intended differences:"
    [ "${ARM}" = "bprime" ] && echo "  loss channel weights: capped (sigma/delta)^2 list (${CFG}) instead of constant"
    [ "${ARM}" = "control" ] && echo "  SEED=1: weight init and sampler shuffle differ from G4D's unseeded default"
    echo "  epochs 43 in one run (G4D: 23, then resumed to 63)"
    echo "  WANDB=0 (logging only), scaling CSV bench/makani_bprime.csv"
    echo "vars: ${VARS}"
} > "${PROV}"
cat "${PROV}"
OUT=$(cd "${HERE}" && qsub -q preemptable -r y -l "select=${NODES}:system=polaris" -l "walltime=${WALL}" \
        -o "${M}/runs/makani_mn_scaling/${RUN_NUM}.pbs.o" -v "${VARS}" polaris/polaris_bprime_train.pbs 2>&1)
echo "${OUT}"
[[ "${OUT}" == *".polaris-pbs"* ]] && echo "BPRIME_QUEUED jobid=${OUT%%.*} arm=${ARM} run=${RUN_NUM}" || { echo "ERROR SUBMIT_REFUSED"; exit 2; }
