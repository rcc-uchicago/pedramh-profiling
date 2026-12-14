#!/bin/bash
#
# Submits a training run of the December model, our current best makani-SFNO recipe, to Polaris.
#
# The December model is trained from scratch for 40 epochs on 4 nodes (16 GPUs, 2 samples each, so a global batch
# of 32) in full 32-bit precision. The heights of the three lowest model levels are computed from temperature during
# training instead of being predicted (the height fix), and those three heights are left out of the loss. This script
# holds that whole recipe, so a new run needs only a name. It passes the recipe to the general launcher,
# polaris/polaris_makani_multinode_scaling.pbs, which carries the account and filesystem settings every job needs.
#
# Usage:
#   cd makani_sfno
#   bash polaris/submit_december_model.sh <run_name>             # submit the job
#   DRY_RUN=1 bash polaris/submit_december_model.sh <run_name>   # print the qsub command without submitting
#
# Arguments:
#   run_name: The name of the new run. The run is written to
#     /eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_mn_scaling/e3sm_mn_scaling/<run_name>
#     (for another member, their own directory under members/). The name must be new, because the launcher resumes
#     any run whose directory already exists.
#
# Environment overrides (all optional; leave them unset to train the December model exactly):
#   EPOCHS: Number of passes over the training years. Defaults to 40, two cycles of the learning-rate schedule.
#   SEED: Seed for the starting weights and the order of the training samples. Defaults to 1.
#   QUEUE: Polaris queue. Defaults to capacity (one running job per project, up to 168 hours).
#   WALL: Time limit for the job. Defaults to 14:00:00; 40 epochs take about 7.7 hours.
#   CONFIG_YAML: Channel set. Defaults to e3sm_alldata_nosoil.yaml (99 outputs); e3sm_alldata_full.yaml adds the two
#     soil fields (101 outputs).
#   INPUT_MASK_CHANNELS: Fields to hide from the network's inputs, separated by colons, for example
#     TMQ:PSL:TREFHT:RHREFHT. A hidden field is still predicted and still counts in the loss.
#   EXTRA_VARS: Any other launcher settings, written as NAME=value pairs separated by commas.
#   DRY_RUN: Set to 1 to print the qsub command instead of submitting it.
#
# Outputs:
#   The job id and the line DECEMBER_MODEL_QUEUED on success, or a line starting with ERROR on failure. The training
#   itself has succeeded when its log contains MAKANI_MN_SCALING_OK. The job may then sit idle until its time limit;
#   once the log shows `Total training time`, it is safe to cancel it with qdel.

# Stop at the first failed command, treat an unset variable as an error, and fail a pipeline if any part of it fails.
set -euo pipefail

#######################################
# Prints an error line that can be found with grep, then stops the script.
# Arguments:
#   The reason for the error, as one line of text.
# Outputs:
#   Writes "ERROR <reason>" to standard output.
# Returns:
#   Never returns; exits with status 2.
#######################################
die() {
  echo "ERROR $*"
  exit 2
}

#######################################
# Builds the comma-separated list of settings that qsub hands to the launcher.
#
# Each setting is one line below, with a comment saying what it controls. The launcher reads them as environment
# variables and writes them into the run's config file, so the config of every run records exactly how it was trained.
# Globals:
#   MEMBER_ROOT: The member's directory on Eagle, read to build the data and table paths.
#   EPOCHS, SEED, CONFIG_YAML, INPUT_MASK_CHANNELS, EXTRA_VARS: The optional overrides described at the top.
# Arguments:
#   The run name.
# Outputs:
#   Writes the settings to standard output, as NAME=value pairs separated by commas.
#######################################
build_settings() {
  local run_name="$1"    # the name of the new run, from the command line
  local settings=(       # one NAME=value pair per entry, joined with commas at the end
    # How the job is laid out on the machine.
    "TARGET_NODES=4"     # train on 4 nodes; the launcher first checks every GPU and names any broken node in the log
    "HPAR=1"             # do not split the globe across GPUs in latitude: each GPU holds the whole grid ...
    "WPAR=1"             # ... and the same in longitude, so all 16 GPUs simply share the batch
    "LOCAL_BATCH=2"      # 2 samples per GPU, so 16 GPUs give a global batch of 32
    "FULL=1"             # one epoch is one full pass over the training years (2015 to 2044), 1,368 updates
    "EPOCHS=${EPOCHS:-40}"  # number of epochs; 40 is two cycles of the learning-rate schedule below
    "EVAL_SAMPLES=512"   # validate on 512 samples from the validation years after every epoch
    "WANDB=0"            # no Weights & Biases logging; the log file and the run directory hold everything
    "RUN_NUM=${run_name}"   # the run's directory name, which is also how a restarted job finds and resumes it
    # The optimizer.
    "LR=2.0E-3"          # the peak learning rate
    "BETA2=0.95"         # Adam's second-moment decay, a short memory of about 20 updates
    "MAX_GRAD_NORM=32"   # the gradient clip; the gradient norm stays far below it, so in practice it never acts
    # The learning-rate schedule, stepped once per epoch.
    "SCHED=CosineAnnealingWarmRestarts"  # the rate falls along a cosine and then jumps back up to the peak
    "SCHED_T0=20"        # each cosine cycle lasts 20 epochs
    "SCHED_TMULT=1"      # every cycle has the same length
    "SCHED_MIN_LR=1.0E-6"   # the lowest rate, reached at the end of each cycle
    "WARMUP_EPOCHS=3"    # first ramp the rate up linearly over 3 epochs ...
    "LR_START=0.01"      # ... starting from 1% of the peak, which is 2e-5
    # Checkpoints and weight averaging.
    "CKPT_VERSIONS=250"  # keep every epoch's checkpoint (about 1.8 GB each), not only the last three
    "EMA=1"              # also keep a running average of the weights; these averaged weights are the ones we simulate
    "EMA_DECAY=0.9995"   # the average spans about 2,000 updates, roughly 1.5 epochs
    # The data and the channels.
    "CONFIG_YAML=${CONFIG_YAML:-e3sm_alldata_nosoil.yaml}"  # which fields the model reads and predicts
    "PACK=${MEMBER_ROOT}/data/e3sm_makani_alldata_production"  # the training data, including its normalisation statistics
    # The training itself.
    "AMP_MODE=none"      # train in full 32-bit precision; models trained in bfloat16 were less stable in simulations
    "MULTISTEP=5"        # each training example runs the model 5 steps (30 hours), feeding it its own predictions
    "SEED=${SEED:-1}"    # seed for the starting weights and the order of the training samples
    "Z3_HYPSO_LEVELS=15:16:17"   # the height fix: compute the heights of levels 15 to 17 from temperature
    "LOSS_ZERO_CHANNELS=Z3_l15:Z3_l16:Z3_l17"  # give those three computed heights no weight in the loss
    # Where the timing row goes.
    "MAKANI_SCALING_CSV=${MEMBER_ROOT}/bench/makani_production.csv"  # the production table, not the scaling-study table
  )
  # Hide inputs only when asked; the December model reads every input.
  if [ -n "${INPUT_MASK_CHANNELS:-}" ]; then
    settings+=("INPUT_MASK_CHANNELS=${INPUT_MASK_CHANNELS}")
  fi
  # Add any other launcher settings exactly as given.
  if [ -n "${EXTRA_VARS:-}" ]; then
    settings+=("${EXTRA_VARS}")
  fi
  # Join the entries with commas, which is the form qsub -v expects.
  local IFS=,
  echo "${settings[*]}"
}

#######################################
# Checks the run name, builds the qsub command, and then either prints it or submits it.
# Globals:
#   MEMBER_ROOT: Set by polaris_env.sh; the member's directory on Eagle.
#   QUEUE, WALL, DRY_RUN: The optional overrides described at the top.
# Arguments:
#   The run name.
# Outputs:
#   The qsub command (dry run) or the job id and DECEMBER_MODEL_QUEUED; an ERROR line on failure.
# Returns:
#   0 on success; the script exits with status 2 on any error.
#######################################
main() {
  # The run name is the only required argument.
  local run_name="${1:-}"
  [ -n "${run_name}" ] || die "NO_RUN_NAME (usage: bash polaris/submit_december_model.sh <run_name>)"

  # The makani_sfno directory, found from this script's own location, so the script works from any directory.
  local makani_dir
  makani_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

  # polaris_env.sh, at the top of the repository, sets MEMBER_ROOT and the other cluster paths.
  # shellcheck disable=SC1091
  source "${makani_dir}/../polaris_env.sh" > /dev/null
  [ -n "${MEMBER_ROOT:-}" ] || die "MEMBER_ROOT_UNSET (polaris_env.sh did not find a member directory)"

  # Refuse a name that is already taken: the launcher would resume that run instead of starting a new one.
  local run_dir="${MEMBER_ROOT}/runs/makani_mn_scaling/e3sm_mn_scaling/${run_name}"
  [ ! -e "${run_dir}" ] || die "RUN_DIR_EXISTS ${run_dir} (the launcher would resume it; choose a new name)"

  # The full list of settings for this run.
  local settings
  settings="$(build_settings "${run_name}")"

  # The qsub command, kept as an array so that no argument is split or reinterpreted by the shell.
  local cmd=(
    qsub
    -q "${QUEUE:-capacity}"                 # the queue
    -r y                                    # let PBS restart the job if a node fails; the run then resumes itself
    -l "select=4:system=polaris"            # 4 nodes, matching TARGET_NODES above
    -l "walltime=${WALL:-14:00:00}"         # the time limit
    -v "${settings}"                        # the recipe, passed to the launcher as environment variables
    polaris/polaris_makani_multinode_scaling.pbs   # the launcher, which also sets the account and the filesystems
  )

  # In a dry run, show the command, quoted so that it can be pasted into a shell, and stop.
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY_RUN (not submitted), from ${makani_dir}:"
    printf '  %q' "${cmd[@]}"
    echo
    return 0
  fi

  # Submit from makani_sfno, because the launcher's path above is relative to it.
  cd "${makani_dir}"
  local qsub_output   # what qsub printed: the job id on success, the reason on failure
  qsub_output="$("${cmd[@]}" 2>&1)" || die "SUBMIT_REFUSED ${qsub_output}"
  echo "${qsub_output}"
  # A Polaris job id looks like 1234567.polaris-pbs-01...; anything else means qsub did not accept the job.
  [[ "${qsub_output}" == *".polaris-pbs"* ]] || die "SUBMIT_REFUSED ${qsub_output}"
  echo "DECEMBER_MODEL_QUEUED job=${qsub_output%%.*} run=${run_name}"
}

main "$@"
