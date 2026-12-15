#!/bin/bash
#
# Submits one simulation of a makani-SFNO checkpoint to Polaris as a PBS job: inference from an existing checkpoint,
# without an interactive session on a compute node.
#
# The job extracts the checkpoint's averaged (EMA) weights and runs the model from a starting state in the E3SM data,
# 6 hours per step, to the end date. The data end in 2049; later years repeat the 2049 forcing, so a simulation can
# run past it. The output is one NetCDF file of monthly and overall averages (README section 6.1), plus full saved
# states with --save-every. Anyone in the lighthouse-uchicago project can run it from their own clone; it reads the
# checkpoints, data and Python environment from the mehta5 directory and writes into the directory of whoever runs it.
#
# Usage:
#   cd makani_sfno
#   bash simulate/submit_simulation.sh [options] <name>
#
# Arguments:
#   name: A new name for this simulation, made of letters, digits, dots, dashes and underscores. The results go to
#     /eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_eval/simulations/<name>.
#
# Outputs:
#   A short summary, then the job id and SIMULATION_QUEUED, or a line starting with ERROR. The job has finished when
#   its log (job.log in the results directory) ends with SIMULATION_OK; the simulation is simulation.nc.

# Stop at the first failed command, treat an unset variable as an error, and fail a pipeline if any part of it fails.
set -euo pipefail

# The directory that holds the December model's runs, data and Python environment, readable by the whole project.
readonly SHARED_DIR="/eagle/projects/lighthouse-uchicago/members/mehta5"
readonly DECEMBER_RUN="ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1"
readonly FPY=1460                                                    # 6-hourly frames in a 365-day year
readonly MONTH_DAYS=(31 28 31 30 31 30 31 31 30 31 30 31)            # the data's calendar has no leap days
readonly MONTH_START=(0 31 59 90 120 151 181 212 243 273 304 334)    # days before each month

#######################################
# Prints the help text.
# Outputs:
#   Writes the usage, every option with its default, and examples to standard output.
#######################################
usage() {
  cat <<EOF
Submit one simulation of a makani-SFNO checkpoint (inference from an existing checkpoint) as a Polaris job.

Usage:
  cd makani_sfno
  bash simulate/submit_simulation.sh [options] <name>

The results go to /eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_eval/simulations/<name>.
With no options, this simulates the December model at epoch 40 from 1 October 2044 to 31 December 2049.

What to simulate:
  --run NAME|DIR         The training run: a run name, or the path to its directory
                         (default: the December model, ${DECEMBER_RUN}).
                         A name is looked up in your runs first, then in the mehta5 runs.
  --epoch N|best         Simulate the checkpoint written after epoch N (default 40), or "best": the averaged
                         weights of the epoch with the lowest validation loss (best_ckpt_ema_mp0.tar, which
                         every run trained with EMA keeps).
  --ckpt FILE            Simulate this checkpoint file instead of choosing one by epoch. A file of averaged
                         weights already (a name containing "ema", such as best_ckpt_ema_mp0.tar) is used as
                         it is.
  --raw-weights          Use the raw weights instead of their running average (EMA). Every README result used
                         the average.

When:
  --start DATE           The starting state, YYYY-MM-DD or YYYY-MM-DDTHH with HH 00, 06, 12 or 18
                         (default 2044-10-01). It is read from the E3SM data, so it must be in 2015-2049.
  --end DATE             The last state, same form (default 2049-12-31, meaning 18:00 that day). Years after
                         2049 repeat the 2049 forcing.
  --steps N              Run N 6-hour steps instead of giving --end (4 steps = 1 day).
  --score-start DATE     Where the monthly and overall averages begin (default: the next 1 January, if the
                         simulation reaches it; otherwise the step after the start).

How:
  --height-fix LEVELS    Levels whose height is computed from temperature, such as 15,16,17, or off
                         (default: what the run was trained with, from its config.json).
  --dry-air on|off|config  The dry-air correction (default on, as for the December model); config = whatever the
                         run's config says.
  --save-every N         Also save the full state every N steps (default 0, never). Each saved state is about
                         16 MB, so --save-every 4 on a year is about 6 GB.
  --zonal-mean           Also write zonal means.

The job:
  -h, --help             Show this help and exit.
  -n, --dry-run          Print the qsub command instead of submitting it.
  --queue NAME           Polaris queue (default debug, which allows 1 hour; longer simulations need
                         preemptable or capacity).
  --walltime HH:MM:SS    Time limit (default: from the number of steps, at least 01:00:00).
                         Every job is submitted restartable (-r y): after a preemption it runs again.
  --member NAME          Your folder under members/, if it is not your user name.
  --venv DIR             Python environment (default: the December model's, in the mehta5 directory).

Examples:
  bash simulate/submit_simulation.sh december_2045_2049
  bash simulate/submit_simulation.sh --run my_new_run --epoch 40 my_new_run_e40
  bash simulate/submit_simulation.sh --start 2048-01-15 --steps 56 --save-every 1 december_14day_forecast
  bash simulate/submit_simulation.sh --start 2044-10-01 --end 2074-12-31 --queue preemptable december_to_2074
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
# Turns a date into the data's position: the year, and the 6-hourly frame within it.
# Arguments:
#   A date, YYYY-MM-DD or YYYY-MM-DDTHH; the option name, for the error message; the hour to use when none is given.
# Outputs:
#   Writes "YEAR FRAME" to standard output; frame 0 is 1 January 00:00 and frame 1459 is 31 December 18:00.
#######################################
date_to_frame() {
  local text="$1" option="$2" default_hour="$3"
  [[ "${text}" =~ ^([0-9]{4})-([0-9]{2})-([0-9]{2})(T([0-9]{2}))?$ ]] \
    || die "BAD_DATE ${option} ${text} (use YYYY-MM-DD or YYYY-MM-DDTHH)"
  local year=$((10#${BASH_REMATCH[1]})) month=$((10#${BASH_REMATCH[2]})) day=$((10#${BASH_REMATCH[3]}))
  local hour="${BASH_REMATCH[5]:-${default_hour}}"
  hour=$((10#${hour}))
  [ "${month}" -ge 1 ] && [ "${month}" -le 12 ] || die "BAD_DATE ${option} ${text} (month)"
  [ "${day}" -ge 1 ] && [ "${day}" -le "${MONTH_DAYS[month - 1]}" ] \
    || die "BAD_DATE ${option} ${text} (day; the data have no 29 February)"
  case "${hour}" in 0|6|12|18) ;; *) die "BAD_DATE ${option} ${text} (hour must be 00, 06, 12 or 18)" ;; esac
  echo "${year} $(( (MONTH_START[month - 1] + day - 1) * 4 + hour / 6 ))"
}

#######################################
# Reads the options, checks them, and then either prints the qsub command or submits it.
# Arguments:
#   The command line: options, then the simulation's name.
# Outputs:
#   A short summary and the qsub command (dry run), or the job id and SIMULATION_QUEUED; ERROR on failure.
# Returns:
#   0 on success; the script exits with status 2 on any error.
#######################################
main() {
  # The options and their defaults. With no options, the December model runs from October 2044 to the end of 2049.
  local run="${DECEMBER_RUN}"      # the training run, by name or path
  local epoch=40                   # the epoch whose checkpoint is simulated
  local ckpt=""                    # an explicit checkpoint file; empty means choose by epoch
  local extract_ema=1              # 1 = the averaged (EMA) weights, 0 = the raw weights
  local start=2044-10-01           # the starting state
  local end=""                     # the last state; empty means --steps or the default end
  local steps=""                   # a number of steps instead of --end
  local score_start=""             # where the averages begin; empty means the default
  local height_fix=auto            # the height fix's levels, off, or auto (from the run's config)
  local dry_air=on                 # the dry-air correction: on, off or config
  local save_every=0               # save the full state every this many steps; 0 = never
  local zonal_mean=0               # 1 = also write zonal means
  local queue=debug                # the Polaris queue
  local walltime=""                # the time limit; empty means from the number of steps
  local member=""                  # the member folder; empty means let polaris_env.sh find it
  local venv="${SHARED_DIR}/conda-envs/sfno-venv"   # the Python environment
  local dry_run=0                  # 1 = print the command instead of submitting it
  local name=""                    # the simulation's name, the one required argument

  # Read the command line one option at a time. An option that takes a value consumes the next word as well.
  while [ $# -gt 0 ]; do
    case "$1" in
      -h|--help)          usage; exit 0 ;;
      -n|--dry-run)       dry_run=1; shift ;;
      --run)              run="${2:?--run needs a run name or directory}"; shift 2 ;;
      --epoch)            epoch="${2:?--epoch needs a number}"; shift 2 ;;
      --ckpt)             ckpt="${2:?--ckpt needs a file}"; shift 2 ;;
      --raw-weights)      extract_ema=0; shift ;;
      --start)            start="${2:?--start needs a date}"; shift 2 ;;
      --end)              end="${2:?--end needs a date}"; shift 2 ;;
      --steps)            steps="${2:?--steps needs a number}"; shift 2 ;;
      --score-start)      score_start="${2:?--score-start needs a date}"; shift 2 ;;
      --height-fix)       height_fix="${2:?--height-fix needs levels or off}"; shift 2 ;;
      --dry-air)          dry_air="${2:?--dry-air needs on, off or config}"; shift 2 ;;
      --save-every)       save_every="${2:?--save-every needs a number of steps}"; shift 2 ;;
      --zonal-mean)       zonal_mean=1; shift ;;
      --queue)            queue="${2:?--queue needs a queue name}"; shift 2 ;;
      --walltime)         walltime="${2:?--walltime needs HH:MM:SS}"; shift 2 ;;
      --member)           member="${2:?--member needs a folder name}"; shift 2 ;;
      --venv)             venv="${2:?--venv needs a directory}"; shift 2 ;;
      -*)                 die "UNKNOWN_OPTION $1 (run with -h for the options)" ;;
      *)                  [ -z "${name}" ] || die "TWO_NAMES ${name} and $1"
                          name="$1"; shift ;;
    esac
  done

  # Check the simple values first, so a typo fails here and not in the queue.
  [ -n "${name}" ] || { usage; die "NO_NAME"; }
  [[ "${name}" =~ ^[A-Za-z0-9._-]+$ ]] || die "BAD_NAME ${name} (use letters, digits, . _ - only)"
  [[ "${epoch}" =~ ^([1-9][0-9]*|best)$ ]] || die "BAD_EPOCH ${epoch} (a number, or best)"
  [[ "${height_fix}" =~ ^(auto|off)$ || "${height_fix}" =~ ^[0-9]+(,[0-9]+)*$ ]] \
    || die "BAD_HEIGHT_FIX ${height_fix} (levels such as 15,16,17, off, or auto)"
  [[ "${dry_air}" =~ ^(on|off|config)$ ]] || die "BAD_DRY_AIR ${dry_air} (on, off or config)"
  [[ "${save_every}" =~ ^[0-9]+$ ]] || die "BAD_SAVE_EVERY ${save_every}"
  [ -z "${end}" ] || [ -z "${steps}" ] || die "END_AND_STEPS (give --end or --steps, not both)"
  [ -x "${venv}/bin/python" ] || die "VENV_NOT_FOUND ${venv}"

  # The dates, as absolute 6-hourly frames: year * FPY + frame within the year.
  # date_to_frame runs in a subshell, so its ERROR line comes back as output: print it and stop.
  local sy sf ey ef pos
  pos="$(date_to_frame "${start}" --start 0)" || { echo "${pos}"; exit 2; }
  read -r sy sf <<< "${pos}"
  [ "${sy}" -ge 2015 ] && [ "${sy}" -le 2049 ] || die "START_OUTSIDE_DATA ${start} (the data hold 2015-2049)"
  local start_abs=$((sy * FPY + sf))
  local n_steps
  if [ -n "${steps}" ]; then
    [[ "${steps}" =~ ^[1-9][0-9]*$ ]] || die "BAD_STEPS ${steps}"
    n_steps="${steps}"
  else
    pos="$(date_to_frame "${end:-2049-12-31}" --end 18)" || { echo "${pos}"; exit 2; }
    read -r ey ef <<< "${pos}"
    n_steps=$((ey * FPY + ef - start_abs))
    [ "${n_steps}" -ge 1 ] || die "END_BEFORE_START ${end} is not after ${start}"
  fi
  local end_abs=$((start_abs + n_steps))
  [ $((end_abs / FPY)) -le 2200 ] || die "TOO_LONG the simulation would end after 2200"
  # The averages must begin after the start and no later than the end.
  local score_abs
  if [ -n "${score_start}" ]; then
    local qy qf
    pos="$(date_to_frame "${score_start}" --score-start 0)" || { echo "${pos}"; exit 2; }
    read -r qy qf <<< "${pos}"
    score_abs=$((qy * FPY + qf))
    [ "${score_abs}" -gt "${start_abs}" ] && [ "${score_abs}" -le "${end_abs}" ] \
      || die "BAD_SCORE_START ${score_start} (must be after the start and no later than the end)"
  elif [ $(((sy + 1) * FPY)) -le "${end_abs}" ]; then
    score_abs=$(((sy + 1) * FPY))
  else
    score_abs=$((start_abs + 1))
  fi

  # The default time limit: one simulation alone on a GPU runs at least 26 steps a second (two shared a GPU at
  # that speed in the 30-year test), plus 6 minutes to start, with half as much again in reserve, in whole hours.
  if [ -z "${walltime}" ]; then
    walltime="$(printf '%02d:00:00' $(( ((n_steps / 1560 + 6) * 3 / 2 + 59) / 60 )))"
  fi
  [[ "${walltime}" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || die "BAD_WALLTIME ${walltime} (use HH:MM:SS)"
  local wh wm ws                   # the time limit's hours, minutes and seconds
  IFS=: read -r wh wm ws <<< "${walltime}"
  if [[ "${queue}" == debug* ]] && [ $((10#${wh} * 3600 + 10#${wm} * 60 + 10#${ws})) -gt 3600 ]; then
    die "QUEUE_TOO_SHORT ${queue} allows 1 hour; ${n_steps} steps need ${walltime} (use --queue preemptable or capacity)"
  fi

  # The makani_sfno directory, found from this script's own location, so the script works from any directory.
  local makani_dir
  makani_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

  # polaris_env.sh, at the top of the repository, finds your member folder (MEMBER_ROOT).
  [ -z "${member}" ] || export POLARIS_MEMBER="${member}"
  # shellcheck disable=SC1091
  source "${makani_dir}/../polaris_env.sh" > /dev/null
  [ -n "${MEMBER_ROOT:-}" ] || die "MEMBER_ROOT_UNSET (pass --member <your folder under members/>)"

  # Find the training run: a path is used as given; a name is looked up in your runs, then in the mehta5 runs.
  local run_dir                    # the training run's directory
  if [[ "${run}" == */* ]]; then
    run_dir="$(cd "${run}" 2>/dev/null && pwd)" || die "RUN_NOT_FOUND ${run}"
  else
    run_dir="${MEMBER_ROOT}/runs/makani_mn_scaling/e3sm_mn_scaling/${run}"
    [ -d "${run_dir}" ] || run_dir="${SHARED_DIR}/runs/makani_mn_scaling/e3sm_mn_scaling/${run}"
  fi
  [ -r "${run_dir}/config.json" ] || die "RUN_NOT_FOUND ${run_dir} (no config.json)"

  # The height fix the run was trained with. A model trained with it must keep it: the rollout refuses otherwise.
  local trained_fix                # the trained levels, such as 15,16,17, or empty
  trained_fix="$(python3 -c 'import json, sys
levels = json.load(open(sys.argv[1])).get("z3_hypso_levels") or []
print(",".join(str(int(x)) for x in levels))' "${run_dir}/config.json")" || die "CONFIG_UNREADABLE ${run_dir}/config.json"
  if [ "${height_fix}" = auto ]; then
    height_fix="${trained_fix:-off}"
  elif [ -n "${trained_fix}" ] && [ "${height_fix}" != "${trained_fix}" ]; then
    die "HEIGHT_FIX_MISMATCH the run was trained with --height-fix ${trained_fix}; leave the option out to use it"
  fi

  # Whether the run was trained with EMA (config.json "ema": {"enabled": true}). Only such a run has averaged weights.
  local trained_ema                # 1 or 0
  trained_ema="$(python3 -c 'import json, sys
ema = json.load(open(sys.argv[1])).get("ema") or {}
print(1 if isinstance(ema, dict) and ema.get("enabled") else 0)' "${run_dir}/config.json")"

  # Choose the checkpoint. The file written after epoch N is numbered N-1, because the numbering starts at 0.
  local best_note=""               # for --epoch best: which epoch the averaged weights are from
  if [ -z "${ckpt}" ] && [ "${epoch}" = best ]; then
    ckpt="${run_dir}/training_checkpoints/best_ckpt_ema_mp0.tar"
    [ -r "${ckpt}" ] || die "NO_BEST_EMA ${ckpt} (the run was trained without EMA; give --epoch N --raw-weights)"
    # The training log names each new best as "saved EMA-best checkpoint @ epoch N", counting epochs from 0.
    local best_epoch
    best_epoch="$(python3 -c 'import re, sys
last = None
try:
    for line in open(sys.argv[1], errors="replace"):
        m = re.search(r"saved EMA-best checkpoint @ epoch (\d+)", line)
        if m:
            last = int(m.group(1)) + 1
except OSError:
    pass
print(last or "")' "${run_dir}/out.log")"
    best_note="the epoch with the lowest validation loss: ${best_epoch:-not found in out.log}"
  elif [ -z "${ckpt}" ]; then
    ckpt="${run_dir}/training_checkpoints/ckpt_mp0_v$((epoch - 1)).tar"
  else
    ckpt="$(cd "$(dirname "${ckpt}")" 2>/dev/null && pwd)/$(basename "${ckpt}")" || die "CKPT_NOT_FOUND ${ckpt}"
  fi
  [ -r "${ckpt}" ] || die "CKPT_NOT_FOUND ${ckpt}"
  # A file of averaged weights holds no running average to extract (best_ckpt_ema_mp0.tar, or the output of
  # extract_ema_ckpt.py): use it as it is.
  local weights_note=""            # how the weights are described in the summary
  if [[ "$(basename "${ckpt}")" == *ema*.tar ]] && [ "${extract_ema}" = 1 ]; then
    extract_ema=0
    weights_note="averaged (EMA) weights already, used as they are${best_note:+; ${best_note}}"
  fi
  if [ "${extract_ema}" = 1 ] && [ "${trained_ema}" = 0 ]; then
    die "NO_EMA the run was trained without EMA, so it has no averaged weights (add --raw-weights)"
  fi

  # Refuse a name that is already taken, so no earlier result is overwritten.
  local out_dir="${MEMBER_ROOT}/runs/makani_eval/simulations/${name}"
  [ ! -e "${out_dir}" ] || die "SIMULATION_EXISTS ${out_dir} (choose a new name)"

  # The settings the job reads, as NAME=value pairs separated by commas.
  local settings=(
    "RUN_DIR=${run_dir}"                     # the training run
    "CKPT=${ckpt}"                           # the checkpoint
    "NAME=${name}"                           # the simulation's name
    "OUT_DIR=${out_dir}"                     # where the results go
    "EXTRACT_EMA=${extract_ema}"             # the averaged weights (1) or the raw ones (0)
    "START=${sy}:${sf}"                      # the starting state, year:frame
    "N_STEPS=${n_steps}"                     # the number of 6-hour steps
    "SCORE_START=$((score_abs / FPY)):$((score_abs % FPY))"   # where the averages begin, year:frame
    "HEIGHT_FIX=${height_fix//,/:}"          # the height fix's levels, with colons (qsub -v splits on commas)
    "DRY_AIR=${dry_air}"                     # the dry-air correction
    "SNAPSHOT=${save_every}"                 # save the full state every this many steps (0 = never)
    "ZONAL_MEAN=${zonal_mean}"               # also write zonal means (1)
    "POLARIS_SFNO_VENV=${venv}"                                          # the Python environment
    "MAKANI_H5PY_OVERLAY=${SHARED_DIR}/conda-envs/makani-h5py-overlay"   # the h5py build that environment needs
  )
  [ -z "${member}" ] || settings+=("POLARIS_MEMBER=${member}")
  # qsub -v separates settings with commas, so a comma inside a path would split it.
  local s
  for s in "${settings[@]}"; do [[ "${s}" != *,* ]] || die "COMMA_IN_PATH ${s}"; done
  local joined                     # the settings joined with commas, the form qsub -v expects
  joined="$(IFS=,; echo "${settings[*]}")"

  mkdir -p "${out_dir}"
  local cmd=(
    qsub
    -q "${queue}"                                  # the queue
    -r y                                           # restartable: after a preemption PBS runs it again
    -l "walltime=${walltime}"                      # the time limit
    -o "${out_dir}/job.log"                        # the job's log, inside the results directory
    -v "${joined}"                                 # the settings above
    simulate/polaris_simulation.pbs                # the job, which also sets the account, node and filesystems
  )

  # Say what is about to happen, so the simulation can be checked before it waits in the queue.
  local months=$((n_steps / 120 + 2)) snaps=0
  [ "${save_every}" -gt 0 ] && snaps=$((n_steps / save_every + 1))
  echo "simulation: ${name} -> ${out_dir}"
  [ -n "${weights_note}" ] || weights_note="$([ "${extract_ema}" = 1 ] && echo 'averaged (EMA), extracted by the job' || echo 'raw')"
  echo "weights:    ${ckpt} (${weights_note})"
  echo "from:       ${start} (${sy} frame ${sf}), ${n_steps} steps of 6 hours ($((n_steps / 4)) days)," \
       "to $((end_abs / FPY)) frame $((end_abs % FPY))"
  echo "averages:   from $((score_abs / FPY)) frame $((score_abs % FPY))"
  echo "fixes:      height fix ${height_fix}, dry-air correction ${dry_air}"
  echo "output:     about $(( (months + snaps) * 16 / 1000 + 1 )) GB (${months} monthly maps, ${snaps} saved states)"
  echo "queue:      ${queue}, 1 node, ${walltime}, restartable"

  # In a dry run, show the command, quoted so that it can be pasted into a shell, and stop.
  if [ "${dry_run}" = 1 ]; then
    rmdir "${out_dir}"
    echo "DRY_RUN (not submitted); run this from ${makani_dir}:"
    printf '  %q' "${cmd[@]}"
    echo
    return 0
  fi

  # Submit from makani_sfno, because the job finds the code from the directory it was submitted from.
  cd "${makani_dir}"
  local qsub_output                # what qsub printed: the job id on success, the reason on failure
  qsub_output="$("${cmd[@]}" 2>&1)" || { rmdir "${out_dir}"; die "SUBMIT_REFUSED ${qsub_output}"; }
  echo "${qsub_output}"
  [[ "${qsub_output}" == *".polaris-pbs"* ]] || { rmdir "${out_dir}"; die "SUBMIT_REFUSED ${qsub_output}"; }
  echo "SIMULATION_QUEUED job=${qsub_output%%.*} name=${name} log=${out_dir}/job.log"
}

main "$@"
