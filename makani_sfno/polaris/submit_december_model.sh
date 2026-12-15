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
# Anyone in the lighthouse-uchicago project can run it from their own clone of the repository. By default it trains
# with the same Python environment and the same training data as the December model, both read from the mehta5
# directory, and it writes the run into the directory of whoever runs it. Run with -h for the options.
#
# Usage:
#   cd makani_sfno
#   bash polaris/submit_december_model.sh [options] <run_name>
#
# Arguments:
#   run_name: The name of the new run, made of letters, digits, dots, dashes and underscores. The run is written to
#     /eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_mn_scaling/e3sm_mn_scaling/<run_name>. The name
#     must be new, because the launcher resumes any run whose directory already exists. With --resume it must instead
#     be an existing run, which then continues from its last checkpoint.
#
# Outputs:
#   A short summary of the run, then the job id and the line DECEMBER_MODEL_QUEUED on success, or a line starting with
#   ERROR on failure. The training itself has succeeded when its log contains MAKANI_MN_SCALING_OK. The job may then
#   sit idle until its time limit; once the log shows `Total training time`, it is safe to cancel it with qdel.

# Stop at the first failed command, treat an unset variable as an error, and fail a pipeline if any part of it fails.
set -euo pipefail

# The directory that holds the December model's Python environment and training data. Every member of the project
# can read it, so other people train with exactly what we trained with.
readonly SHARED_DIR="/eagle/projects/lighthouse-uchicago/members/mehta5"

#######################################
# Prints the help text.
# Outputs:
#   Writes the usage, the arguments and every option, with its default, to standard output.
#######################################
usage() {
  cat <<EOF
Submit a training run of the December model (the current best makani-SFNO recipe) to Polaris.

Usage:
  cd makani_sfno
  bash polaris/submit_december_model.sh [options] <run_name>

The run is written to
  /eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_mn_scaling/e3sm_mn_scaling/<run_name>
and <run_name> must not exist yet. With no options, this trains the December model exactly.

Options:
  -h, --help             Show this help and exit.
  -n, --dry-run          Print the qsub command instead of submitting it.
  --epochs N             Passes over the training years (default 40, two learning-rate cycles of 20 epochs).
  --seed N               Seed for the starting weights and the order of the training samples (default 1).
  --queue NAME           Polaris queue (default capacity; preemptable also works).
  --walltime HH:MM:SS    Time limit for the job (default 14:00:00; 40 epochs take about 7.7 hours).
  --channels SET         nosoil (default, 99 outputs), full (adds the two soil fields, 101 outputs),
                         or the path to your own config file, kept anywhere you can write to. Its first
                         line of settings must be the file's name followed by a colon (my_channels.yaml
                         starts with my_channels:). README section 6.4 shows how to make one.
  --hide-inputs A:B:...  Fields to hide from the network's inputs, for example TMQ:PSL.
                         A hidden field is still predicted and still counts in the loss.
  --member NAME          Your folder under members/, if it is not your user name (for example mehta5).
  --pack DIR             Training data (default: the December model's data, in the mehta5 directory).
  --venv DIR             Python environment (default: the December model's environment, in the mehta5 directory).
  --extra LIST           Any other launcher settings, as NAME=value pairs separated by commas. A setting the
                         recipe already has (for example LR=1.0E-3) replaces the recipe's value.
  --resume               Continue an existing run from its last checkpoint, for example after its job hit
                         the time limit. Pass the same options as when the run was first submitted.

Examples:
  bash polaris/submit_december_model.sh december_rerun
  bash polaris/submit_december_model.sh -n --seed 2 december_seed2
  bash polaris/submit_december_model.sh --epochs 60 --walltime 20:00:00 december_e60
  bash polaris/submit_december_model.sh --channels full --hide-inputs TMQ:PSL december_full_hide2
  bash polaris/submit_december_model.sh --channels ~/configs/my_channels.yaml december_my_channels
  bash polaris/submit_december_model.sh --extra LR=1.0E-3,MULTISTEP=3 december_lr1e-3_ms3
  bash polaris/submit_december_model.sh --resume --seed 2 december_seed2
EOF
}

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
#   MEMBER_ROOT: The directory of whoever runs the script, where the timing table goes.
#   run_name, epochs, seed, config_yaml, hide_inputs, member, pack, venv, extra: The parsed options.
# Outputs:
#   Writes the settings to standard output, as NAME=value pairs separated by commas.
#######################################
build_settings() {
  local settings=(       # one NAME=value pair per entry, joined with commas at the end
    # How the job is laid out on the machine.
    "TARGET_NODES=4"     # train on 4 nodes; the launcher first checks every GPU and names any broken node in the log
    "HPAR=1"             # do not split the globe across GPUs in latitude: each GPU holds the whole grid ...
    "WPAR=1"             # ... and the same in longitude, so all 16 GPUs simply share the batch
    "LOCAL_BATCH=2"      # 2 samples per GPU, so 16 GPUs give a global batch of 32
    "FULL=1"             # one epoch is one full pass over the training years (2015 to 2044), 1,368 updates
    "EPOCHS=${epochs}"   # number of epochs; 40 is two cycles of the learning-rate schedule below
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
    "CKPT_VERSIONS=250"  # keep every epoch's checkpoint (about 2.4 GB each), not only the last three
    "EMA=1"              # also keep a running average of the weights; these averaged weights are the ones we simulate
    "EMA_DECAY=0.9995"   # the average spans about 2,000 updates, roughly 1.5 epochs
    # The data and the channels.
    "CONFIG_YAML=${config_yaml}"   # which fields the model reads and predicts
    "PACK=${pack}"                 # the training data, including its normalisation statistics
    # The training itself.
    "AMP_MODE=none"      # train in full 32-bit precision; models trained in bfloat16 were less stable in simulations
    "MULTISTEP=5"        # each training example runs the model 5 steps (30 hours), feeding it its own predictions
    "SEED=${seed}"       # seed for the starting weights and the order of the training samples
    "Z3_HYPSO_LEVELS=15:16:17"   # the height fix: compute the heights of levels 15 to 17 from temperature
    "LOSS_ZERO_CHANNELS=Z3_l15:Z3_l16:Z3_l17"  # give those three computed heights no weight in the loss
    # The software and where the results go.
    "POLARIS_SFNO_VENV=${venv}"    # the Python environment the job runs in
    "MAKANI_H5PY_OVERLAY=${SHARED_DIR}/conda-envs/makani-h5py-overlay"  # the h5py build that environment needs
    "MAKANI_SCALING_CSV=${MEMBER_ROOT}/bench/makani_production.csv"     # your timing table for production runs
  )
  # Tell the job which member folder to write to, when it is not the user name.
  if [ -n "${member}" ]; then
    settings+=("POLARIS_MEMBER=${member}")
  fi
  # Hide inputs only when asked; the December model reads every input.
  if [ -n "${hide_inputs}" ]; then
    settings+=("INPUT_MASK_CHANNELS=${hide_inputs}")
  fi
  # Add any other launcher settings. One the recipe already has replaces the recipe's entry, so that qsub never sees
  # the same name twice.
  if [ -n "${extra}" ]; then
    local extra_pairs pair i   # the --extra settings one by one, and an index into the recipe's entries
    IFS=, read -r -a extra_pairs <<< "${extra}"
    for pair in "${extra_pairs[@]}"; do
      for i in "${!settings[@]}"; do
        if [[ "${settings[i]}" == "${pair%%=*}="* ]]; then
          unset 'settings[i]'
        fi
      done
      settings+=("${pair}")
    done
  fi
  # Join the entries with commas, which is the form qsub -v expects.
  local IFS=,
  echo "${settings[*]}"
}

#######################################
# Reads the options, checks them, builds the qsub command, and then either prints it or submits it.
# Arguments:
#   The command line: options, then the run name.
# Outputs:
#   A short summary and the qsub command (dry run), or the job id and DECEMBER_MODEL_QUEUED; an ERROR line on failure.
# Returns:
#   0 on success; the script exits with status 2 on any error.
#######################################
main() {
  # The options and their defaults. With no options, these train the December model exactly.
  epochs=40                 # passes over the training years
  seed=1                    # seed for the starting weights and the sample order
  queue=capacity            # the Polaris queue
  walltime=14:00:00         # the time limit for the job
  channels=nosoil           # the channel set: nosoil, full, or a config file name
  hide_inputs=""            # fields to hide from the inputs; empty means hide nothing
  member=""                 # the member folder; empty means let polaris_env.sh find it
  pack="${SHARED_DIR}/data/e3sm_makani_alldata_production"   # the training data
  venv="${SHARED_DIR}/conda-envs/sfno-venv"                  # the Python environment
  extra=""                  # any other launcher settings
  dry_run=0                 # 1 means print the command instead of submitting it
  resume=0                  # 1 means continue an existing run instead of starting a new one
  run_name=""               # the name of the run, the one required argument

  # Read the command line one option at a time. An option that takes a value consumes the next word as well.
  while [ $# -gt 0 ]; do
    case "$1" in
      -h|--help)    usage; exit 0 ;;
      -n|--dry-run) dry_run=1; shift ;;
      --resume)     resume=1; shift ;;
      --epochs)      epochs="${2:?--epochs needs a number}"; shift 2 ;;
      --seed)        seed="${2:?--seed needs a number}"; shift 2 ;;
      --queue)       queue="${2:?--queue needs a queue name}"; shift 2 ;;
      --walltime)    walltime="${2:?--walltime needs HH:MM:SS}"; shift 2 ;;
      --channels)    channels="${2:?--channels needs nosoil, full or a config file}"; shift 2 ;;
      --hide-inputs) hide_inputs="${2:?--hide-inputs needs field names}"; shift 2 ;;
      --member)      member="${2:?--member needs a folder name}"; shift 2 ;;
      --pack)        pack="${2:?--pack needs a directory}"; shift 2 ;;
      --venv)        venv="${2:?--venv needs a directory}"; shift 2 ;;
      --extra)       extra="${2:?--extra needs NAME=value pairs}"; shift 2 ;;
      -*)            die "UNKNOWN_OPTION $1 (run with -h for the options)" ;;
      *)             [ -z "${run_name}" ] || die "TWO_RUN_NAMES ${run_name} and $1"
                     run_name="$1"; shift ;;
    esac
  done

  # Check the values before anything is submitted, so a typo fails here and not hours later in the queue.
  [ -n "${run_name}" ] || { usage; die "NO_RUN_NAME"; }
  # A comma would split the qsub settings, and a slash would put the run in another directory.
  [[ "${run_name}" =~ ^[A-Za-z0-9._-]+$ ]] || die "BAD_RUN_NAME ${run_name} (use letters, digits, . _ - only)"
  [[ "${epochs}" =~ ^[1-9][0-9]*$ ]] || die "BAD_EPOCHS ${epochs}"
  [[ "${seed}" =~ ^[1-9][0-9]*$ ]] || die "BAD_SEED ${seed} (0 is not the default seed; use 1 or more)"
  [[ "${walltime}" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || die "BAD_WALLTIME ${walltime} (use HH:MM:SS)"
  [ -r "${pack}/metadata/data.json" ] || die "PACK_NOT_READABLE ${pack}"
  [ -x "${venv}/bin/python" ] || die "VENV_NOT_FOUND ${venv}"
  # Each --extra entry must be one NAME=value pair. The node count and the run name are fixed elsewhere: qsub asks for
  # 4 nodes below, and the run name is the argument.
  local pair           # one --extra entry
  local extra_pairs=() # all of them
  [ -z "${extra}" ] || IFS=, read -r -a extra_pairs <<< "${extra}"
  for pair in "${extra_pairs[@]}"; do
    [[ "${pair}" =~ ^[A-Z][A-Z0-9_]*=.+$ ]] || die "BAD_EXTRA '${pair}' (use NAME=value, separated by commas)"
    case "${pair%%=*}" in
      TARGET_NODES) die "EXTRA_NODES (the node count is fixed at 4; copy this script to change it)" ;;
      RUN_NUM)      die "EXTRA_RUN_NUM (the run name is the script's argument)" ;;
    esac
  done

  # The makani_sfno directory, found from this script's own location, so the script works from any directory.
  local makani_dir
  makani_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

  # Turn the channel choice into a config file. The two standard sets live in makani_sfno/polaris/ and are passed by
  # name. Your own config can live anywhere and is passed by its full path, because the job starts in another
  # directory and would not find a relative one.
  case "${channels}" in
    nosoil) config_yaml=e3sm_alldata_nosoil.yaml ;;
    full)   config_yaml=e3sm_alldata_full.yaml ;;
    *)      [ -f "${channels}" ] && [ -r "${channels}" ] \
              || die "CONFIG_NOT_FOUND ${channels} (give the path to your config file)"
            config_yaml="$(cd "$(dirname "${channels}")" && pwd)/$(basename "${channels}")" ;;
  esac
  # The launcher finds the settings under the top-level key named after the file, so check that key now rather than
  # in the queue. The standard configs always pass.
  local config_path="${config_yaml}"     # where the config file actually is
  [[ "${config_path}" == /* ]] || config_path="${makani_dir}/polaris/${config_yaml}"
  [[ "${config_path}" == *.yaml ]] || die "CONFIG_NOT_YAML ${config_path} (the file name must end in .yaml)"
  local config_key                       # the key the launcher looks for: the file name without .yaml
  config_key="$(basename "${config_path}" .yaml)"
  grep -q "^${config_key}:" "${config_path}" \
    || die "CONFIG_KEY ${config_path} (rename its top-level key to '${config_key}:', to match the file name)"

  # polaris_env.sh, at the top of the repository, finds your member folder (MEMBER_ROOT) and the other cluster paths.
  # The job runs it again, with the same POLARIS_MEMBER, so both agree on where the run goes.
  [ -z "${member}" ] || export POLARIS_MEMBER="${member}"
  # shellcheck disable=SC1091
  source "${makani_dir}/../polaris_env.sh" > /dev/null
  [ -n "${MEMBER_ROOT:-}" ] || die "MEMBER_ROOT_UNSET (pass --member <your folder under members/>)"

  # A new run needs a name that is not taken, because the launcher would resume that run instead of starting a new
  # one. A resumed run needs the opposite: a run directory with checkpoints to continue from.
  local run_dir="${MEMBER_ROOT}/runs/makani_mn_scaling/e3sm_mn_scaling/${run_name}"
  if [ "${resume}" = 1 ]; then
    compgen -G "${run_dir}/training_checkpoints/ckpt_mp0*.tar" > /dev/null \
      || die "NOTHING_TO_RESUME ${run_dir} (no checkpoints in training_checkpoints/)"
  else
    [ ! -e "${run_dir}" ] \
      || die "RUN_DIR_EXISTS ${run_dir} (choose a new name, or pass --resume to continue that run)"
  fi

  # The full list of settings for this run.
  local settings
  settings="$(build_settings)"

  # The qsub command, kept as an array so that no argument is split or reinterpreted by the shell.
  local cmd=(
    qsub
    -q "${queue}"                           # the queue
    -r y                                    # let PBS restart the job if a node fails; the run then resumes itself
    -l "select=4:system=polaris"            # 4 nodes, matching TARGET_NODES above
    -l "walltime=${walltime}"               # the time limit
    -v "${settings}"                        # the recipe, passed to the launcher as environment variables
    polaris/polaris_makani_multinode_scaling.pbs   # the launcher, which also sets the account and the filesystems
  )

  # Say what is about to happen, so the run can be checked before it waits in the queue.
  if [ "${resume}" = 1 ]; then
    echo "run:      ${run_dir} (resumed from its last checkpoint)"
  else
    echo "run:      ${run_dir}"
  fi
  echo "recipe:   December model, ${epochs} epochs, seed ${seed}, channels ${config_yaml}, hidden inputs ${hide_inputs:-none}"
  echo "changed:  ${extra:-nothing else}"
  echo "data:     ${pack}"
  echo "python:   ${venv}"
  echo "queue:    ${queue}, 4 nodes, ${walltime}"

  # In a dry run, show the command, quoted so that it can be pasted into a shell, and stop.
  if [ "${dry_run}" = 1 ]; then
    echo "DRY_RUN (not submitted); run this from ${makani_dir}:"
    printf '  %q' "${cmd[@]}"
    echo
    return 0
  fi

  # Submit from makani_sfno, because the launcher finds the code from the directory it was submitted from.
  cd "${makani_dir}"
  local qsub_output   # what qsub printed: the job id on success, the reason on failure
  qsub_output="$("${cmd[@]}" 2>&1)" || die "SUBMIT_REFUSED ${qsub_output}"
  echo "${qsub_output}"
  # A Polaris job id looks like 1234567.polaris-pbs-01...; anything else means qsub did not accept the job.
  [[ "${qsub_output}" == *".polaris-pbs"* ]] || die "SUBMIT_REFUSED ${qsub_output}"
  echo "DECEMBER_MODEL_QUEUED job=${qsub_output%%.*} run=${run_name}"
}

main "$@"
