#!/bin/bash
#
# Submits the 30-year test of one makani-SFNO checkpoint to Polaris, and compares the result with another model.
#
# This is the test behind every result in makani_sfno/docs/2026-12-14_experiments_overview/. The checkpoint is run 8
# times for 30 years (2045-2074) from 8 start dates, on one node. Each yearly map is compared with the 2015-2044
# climate, and the result is compared field by field with a reference model run from the same dates. By default the
# reference is the December model, our current best, whose own 30-year result is already stored, so a test needs only
# a name. Anyone in the lighthouse-uchicago project can run it from their own clone; it reads the checkpoints, data and
# Python environment from the mehta5 directory and writes into the directory of whoever runs it.
#
# Usage:
#   cd makani_sfno
#   bash thirty_year_test/submit_thirty_year_test.sh [options] <test_name>
#
# Arguments:
#   test_name: A new name for this test, made of letters, digits, dots, dashes and underscores. The results go to
#     /eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_eval/thirty_year_tests/<test_name>.
#
# Outputs:
#   A short summary, then the job id and THIRTY_YEAR_TEST_QUEUED, or a line starting with ERROR. The job has finished
#   when its log ends with THIRTY_YEAR_TEST_OK. The comparison is then in comparison/summary.md inside the results
#   directory, with its table and figures.

# Stop at the first failed command, treat an unset variable as an error, and fail a pipeline if any part of it fails.
set -euo pipefail

# The directory that holds the December model's runs, data and Python environment, readable by the whole project.
readonly SHARED_DIR="/eagle/projects/lighthouse-uchicago/members/mehta5"
# The December model's training run, and the stored 30-year results the comparisons use.
readonly DECEMBER_RUN="ez_z3diag_4n_b32_e40_scratch_fp32_nf4_seed1"
readonly STORED="${SHARED_DIR}/runs/makani_eval/longroll_2026-11-11"

#######################################
# Prints the help text.
# Outputs:
#   Writes the usage, every option with its default, and examples to standard output.
#######################################
usage() {
  cat <<EOF
Submit the 30-year test of one makani-SFNO checkpoint, and compare it with another model.

Usage:
  cd makani_sfno
  bash thirty_year_test/submit_thirty_year_test.sh [options] <test_name>

The results go to /eagle/projects/lighthouse-uchicago/members/<you>/runs/makani_eval/thirty_year_tests/<test_name>.
With no options, this tests the December model at epoch 40 and compares it with its own stored result.

What to test:
  --run NAME|DIR         The training run: a run name, or the path to its directory
                         (default: the December model, ${DECEMBER_RUN}).
                         A name is looked up in your runs first, then in the mehta5 runs.
  --epoch N              Test the checkpoint written after epoch N (default 40).
  --ckpt FILE            Test this checkpoint file instead of choosing one by epoch.
  --raw-weights          Test the raw weights instead of their running average (EMA). Every overview result
                         used the average.

How to simulate:
  --height-fix LEVELS    Levels whose height is computed from temperature (default 15,16,17), or off.
                         A model trained with the height fix must keep it.
  --dry-air on|off|config  The dry-air correction (default on); config = whatever the run's config says.
  --dates alt|std        The 8 start dates (default alt, the 15th of Oct/Jan/Apr/Jul in 2042-2044, used by the
                         December model); std = 1, 5, ..., 29 October 2044, used by the older models.
  --years N              Simulate N years from 2045 (default 30). Longer tests (up to 150) are reported at
                         several horizons instead of compared at 30 years; they need a longer queue.
  --horizons LIST        (--years above 30) the horizons to report, in years (default 30,60,75,100, cut at N).

What to compare with:
  --compare-to WHAT      december (default with alt dates), previous-best (the model before the December one),
                         none, or the results directory of another test on the same start dates. Longer tests
                         default to none; given a reference, they are compared at every horizon it reached.

The job:
  -h, --help             Show this help and exit.
  -n, --dry-run          Print the qsub command instead of submitting it.
  --queue NAME           Polaris queue (default debug; the 30-year test takes about 35 minutes). Longer tests do
                         not fit the debug queues' 1-hour limit: use preemptable or capacity.
  --walltime HH:MM:SS    Time limit (default 01:00:00 for 30 years, longer in proportion: 03:00:00 for 100).
                         Every job is submitted restartable (-r y): after a preemption it runs again and keeps
                         the simulations and scoring an earlier attempt finished.
  --keep-simulations     Keep the 8 simulation files (about 9.4 GB each). By default they are deleted once scored;
                         the yearly maps (about 0.8 GB per run) are always kept.
  --extremes             Also write daily fields and score their extremes (thirty_year_test/extremes.py): a second
                         job, polaris_extremes_score.pbs, is queued to start when this one succeeds. Results in
                         <test>/extremes/. The daily files (about 14 GB per simulation) are deleted once scored.
  --extremes-compare-to DIR  (--extremes) compare the extremes with another test's extremes directory.
  --member NAME          Your folder under members/, if it is not your user name.
  --venv DIR             Python environment (default: the December model's, in the mehta5 directory).

Examples:
  bash thirty_year_test/submit_thirty_year_test.sh december_check
  bash thirty_year_test/submit_thirty_year_test.sh --run my_new_run --epoch 40 my_new_run_e40
  bash thirty_year_test/submit_thirty_year_test.sh --run my_new_run --epoch 20 --compare-to none my_new_run_e20
  bash thirty_year_test/submit_thirty_year_test.sh --years 100 --queue preemptable december_100yr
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
# Reads the options, checks them, and then either prints the qsub command or submits it.
# Arguments:
#   The command line: options, then the test name.
# Outputs:
#   A short summary and the qsub command (dry run), or the job id and THIRTY_YEAR_TEST_QUEUED; ERROR on failure.
# Returns:
#   0 on success; the script exits with status 2 on any error.
#######################################
main() {
  # The options and their defaults. With no options, the December model at epoch 40 is tested.
  local run="${DECEMBER_RUN}"      # the training run, by name or path
  local epoch=40                   # the epoch whose checkpoint is tested
  local ckpt=""                    # an explicit checkpoint file; empty means choose by epoch
  local extract_ema=1              # 1 = test the averaged (EMA) weights, 0 = the raw weights
  local height_fix="15,16,17"      # the height fix's levels, or off
  local dry_air=on                 # the dry-air correction: on, off or config
  local dates=alt                  # the start dates: alt or std
  local compare_to=""              # what to compare with; empty means the default for the dates
  local years=30                   # years simulated from 2045
  local horizons=""                # (long tests) the horizons to report; empty means the default, cut at years
  local queue=debug                # the Polaris queue
  local walltime=""                # the job's time limit; empty means in proportion to the years
  local keep_nc=0                  # 1 = keep the simulation files
  local extremes=0                 # 1 = also score extremes (daily fields + a second job)
  local extremes_ref=none          # (--extremes) another test's extremes directory to compare with
  local member=""                  # the member folder; empty means let polaris_env.sh find it
  local venv="${SHARED_DIR}/conda-envs/sfno-venv"   # the Python environment
  local dry_run=0                  # 1 = print the command instead of submitting it
  local name=""                    # the test's name, the one required argument

  # Read the command line one option at a time. An option that takes a value consumes the next word as well.
  while [ $# -gt 0 ]; do
    case "$1" in
      -h|--help)          usage; exit 0 ;;
      -n|--dry-run)       dry_run=1; shift ;;
      --run)              run="${2:?--run needs a run name or directory}"; shift 2 ;;
      --epoch)            epoch="${2:?--epoch needs a number}"; shift 2 ;;
      --ckpt)             ckpt="${2:?--ckpt needs a file}"; shift 2 ;;
      --raw-weights)      extract_ema=0; shift ;;
      --height-fix)       height_fix="${2:?--height-fix needs levels or off}"; shift 2 ;;
      --dry-air)          dry_air="${2:?--dry-air needs on, off or config}"; shift 2 ;;
      --dates)            dates="${2:?--dates needs alt or std}"; shift 2 ;;
      --years)            years="${2:?--years needs a number}"; shift 2 ;;
      --horizons)         horizons="${2:?--horizons needs years separated by commas}"; shift 2 ;;
      --compare-to)       compare_to="${2:?--compare-to needs december, previous-best, none or a directory}"
                          shift 2 ;;
      --queue)            queue="${2:?--queue needs a queue name}"; shift 2 ;;
      --walltime)         walltime="${2:?--walltime needs HH:MM:SS}"; shift 2 ;;
      --keep-simulations) keep_nc=1; shift ;;
      --extremes)         extremes=1; shift ;;
      --extremes-compare-to) extremes_ref="${2:?--extremes-compare-to needs a directory}"; shift 2 ;;
      --member)           member="${2:?--member needs a folder name}"; shift 2 ;;
      --venv)             venv="${2:?--venv needs a directory}"; shift 2 ;;
      -*)                 die "UNKNOWN_OPTION $1 (run with -h for the options)" ;;
      *)                  [ -z "${name}" ] || die "TWO_TEST_NAMES ${name} and $1"
                          name="$1"; shift ;;
    esac
  done

  # Check the simple values first, so a typo fails here and not in the queue.
  [ -n "${name}" ] || { usage; die "NO_TEST_NAME"; }
  [[ "${name}" =~ ^[A-Za-z0-9._-]+$ ]] || die "BAD_TEST_NAME ${name} (use letters, digits, . _ - only)"
  [[ "${epoch}" =~ ^[1-9][0-9]*$ ]] || die "BAD_EPOCH ${epoch}"
  [[ "${height_fix}" == off || "${height_fix}" =~ ^[0-9]+(,[0-9]+)*$ ]] \
    || die "BAD_HEIGHT_FIX ${height_fix} (levels such as 15,16,17, or off)"
  [[ "${dry_air}" =~ ^(on|off|config)$ ]] || die "BAD_DRY_AIR ${dry_air} (on, off or config)"
  [[ "${dates}" =~ ^(alt|std)$ ]] || die "BAD_DATES ${dates} (alt or std)"
  [[ "${years}" =~ ^[0-9]+$ ]] && [ "${years}" -ge 30 ] && [ "${years}" -le 150 ] \
    || die "BAD_YEARS ${years} (30 to 150)"
  local end_year=$((2044 + years))  # the last simulated year
  # The horizons: the default ones that fit, plus the full length; each must be 10 to N years.
  if [ "${years}" -gt 30 ]; then
    if [ -z "${horizons}" ]; then
      local h
      for h in 30 60 75 100; do
        if [ "${h}" -le "${years}" ]; then horizons+="${horizons:+,}${h}"; fi
      done
      if [[ ",${horizons}," != *",${years},"* ]]; then horizons+=",${years}"; fi
    fi
    [[ "${horizons}" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "BAD_HORIZONS ${horizons} (years separated by commas)"
    local hz
    for hz in ${horizons//,/ }; do
      [ "${hz}" -ge 10 ] && [ "${hz}" -le "${years}" ] || die "BAD_HORIZONS ${hz} (each 10 to ${years})"
    done
  else
    [ -z "${horizons}" ] || die "HORIZONS_NEED_YEARS (--horizons is for --years above 30)"
  fi
  # The default time limit: the 30-year test took 33 minutes, about 1.07 minutes per simulated year plus 6, with
  # half as much again kept in reserve, rounded up to whole hours (1 hour for 30 years, 3 for 100).
  if [ -z "${walltime}" ]; then
    walltime="$(printf '%02d:00:00' $(( ((107 * years / 100 + 6) * 3 / 2 + 59) / 60 )))"
  fi
  [[ "${walltime}" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]] || die "BAD_WALLTIME ${walltime} (use HH:MM:SS)"
  local wh wm ws                   # the time limit's hours, minutes and seconds
  IFS=: read -r wh wm ws <<< "${walltime}"
  if [[ "${queue}" == debug* ]] && [ $((10#${wh} * 3600 + 10#${wm} * 60 + 10#${ws})) -gt 3600 ]; then
    die "QUEUE_TOO_SHORT ${queue} allows 1 hour; ${years} years need ${walltime} (use --queue preemptable or capacity)"
  fi
  [ -x "${venv}/bin/python" ] || die "VENV_NOT_FOUND ${venv}"
  # The scorer holds 8 simulations x all days of one field in memory (about 23 GB for 30 years) in one 1-hour job.
  [ "${extremes}" = 0 ] || [ "${years}" -eq 30 ] || die "EXTREMES_30_YEARS_ONLY (--extremes is for 30-year tests)"
  if [ "${extremes_ref}" != none ]; then
    [ "${extremes}" = 1 ] || die "EXTREMES_COMPARE_NEEDS_EXTREMES (add --extremes)"
    extremes_ref="$(cd "${extremes_ref}" 2>/dev/null && pwd)" || die "EXTREMES_COMPARE_TO_NOT_FOUND"
    [ -r "${extremes_ref}/extremes.json" ] || die "EXTREMES_COMPARE_TO_NOT_SCORED ${extremes_ref} (no extremes.json)"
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

  # Choose the checkpoint. The file written after epoch N is numbered N-1, because the numbering starts at 0.
  if [ -z "${ckpt}" ]; then
    ckpt="${run_dir}/training_checkpoints/ckpt_mp0_v$((epoch - 1)).tar"
  else
    ckpt="$(cd "$(dirname "${ckpt}")" 2>/dev/null && pwd)/$(basename "${ckpt}")" || die "CKPT_NOT_FOUND ${ckpt}"
  fi
  [ -r "${ckpt}" ] || die "CKPT_NOT_FOUND ${ckpt}"

  # Choose the reference. The stored results are in the mehta5 directory; a comparison needs the same start dates.
  if [ -z "${compare_to}" ]; then
    if [ "${years}" -gt 30 ]; then
      compare_to=none
    elif [ "${dates}" = alt ]; then
      compare_to=december
    else
      compare_to=previous-best
    fi
  fi
  local reference                  # the reference's results directory, or none
  case "${compare_to}:${dates}" in
    december:alt)      reference="${STORED}/E-eq-hooktrain-e40N" ;;
    december:std)      die "NO_DECEMBER_STD (the December model's 30-year result uses --dates alt)" ;;
    previous-best:alt) reference="${STORED}/T1Z40N" ;;
    previous-best:std) reference="${STORED}/T1Z40" ;;
    none:*)            reference=none ;;
    *)                 reference="$(cd "${compare_to}" 2>/dev/null && pwd)" || die "COMPARE_TO_NOT_FOUND ${compare_to}" ;;
  esac
  if [ "${reference}" != none ]; then
    [ -r "${reference}/results.json" ] || die "COMPARE_TO_NOT_SCORED ${reference} (no results.json)"
  fi

  # Refuse a name that is already taken, so no earlier result is overwritten.
  local out_dir="${MEMBER_ROOT}/runs/makani_eval/thirty_year_tests/${name}"
  [ ! -e "${out_dir}" ] || die "TEST_EXISTS ${out_dir} (choose a new name)"

  # The settings the job reads, as NAME=value pairs separated by commas.
  local settings=(
    "RUN_DIR=${run_dir}"                     # the training run
    "CKPT=${ckpt}"                           # the checkpoint
    "NAME=${name}"                           # the test's name
    "OUT_DIR=${out_dir}"                     # where the results go
    "EXTRACT_EMA=${extract_ema}"             # test the averaged weights (1) or the raw ones (0)
    "HEIGHT_FIX=${height_fix//,/:}"          # the height fix's levels, with colons (qsub -v splits on commas)
    "DRY_AIR=${dry_air}"                     # the dry-air correction
    "DATES=${dates}"                         # the start dates
    "COMPARE_TO=${reference}"                # the reference's results, or none
    "KEEP_NC=${keep_nc}"                     # keep the simulation files (1) or delete them once scored (0)
    "END_YEAR=${end_year}"                   # the last simulated year
    "HORIZONS=${horizons//,/:}"              # (long tests) the horizons, with colons (qsub -v splits on commas)
    "PACK=${SHARED_DIR}/data/e3sm_makani_alldata_production"            # the data that define the climate
    "POLARIS_SFNO_VENV=${venv}"                                          # the Python environment
    "EXTREMES=${extremes}"                   # also write daily fields for the extremes scorecard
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
    -r y                                           # restartable: after a preemption PBS runs it again, and it resumes
    -l "walltime=${walltime}"                      # the time limit
    -o "${out_dir}/job.log"                        # the job's log, inside the results directory
    -v "${joined}"                                 # the settings above
    thirty_year_test/polaris_thirty_year_test.pbs  # the job, which also sets the account, node and filesystems
  )

  # Say what is about to happen, so the test can be checked before it waits in the queue.
  echo "test:      ${name} -> ${out_dir}"
  echo "weights:   ${ckpt} ($([ "${extract_ema}" = 1 ] && echo 'averaged (EMA)' || echo 'raw'))"
  echo "simulate:  height fix ${height_fix}, dry-air correction ${dry_air}, start dates ${dates}"
  echo "years:     2045-${end_year} (${years})$([ "${years}" -gt 30 ] && echo ", reported at ${horizons} years")"
  echo "compare:   ${reference}"
  echo "queue:     ${queue}, 1 node, ${walltime}, restartable"
  # The extremes job: after this one succeeds, on the debug queue (CPU work, under an hour).
  local ext_cmd=()
  if [ "${extremes}" = 1 ]; then
    local ext_settings="DAILY_DIR=${out_dir}/rollout/daily,NAME=${name},OUT_DIR=${out_dir}/extremes"
    ext_settings+=",REF_DIR=${SHARED_DIR}/runs/makani_eval/extremes_ref/e3sm_2015_2044"
    ext_settings+=",PACK=${SHARED_DIR}/data/e3sm_makani_alldata_production,COMPARE_TO=${extremes_ref}"
    ext_settings+=",POLARIS_SFNO_VENV=${venv}"
    [ -z "${member}" ] || ext_settings+=",POLARIS_MEMBER=${member}"
    for s in "${out_dir}" "${extremes_ref}" "${SHARED_DIR}"; do [[ "${s}" != *,* ]] || die "COMMA_IN_PATH ${s}"; done
    ext_cmd=(qsub -q debug -r y -l walltime=01:00:00 -o "${out_dir}/extremes_job.log" -v "${ext_settings}")
    echo "extremes:  then ${out_dir}/extremes (compare: ${extremes_ref})"
  fi

  # In a dry run, show the command, quoted so that it can be pasted into a shell, and stop.
  if [ "${dry_run}" = 1 ]; then
    rmdir "${out_dir}"
    echo "DRY_RUN (not submitted); run this from ${makani_dir}:"
    printf '  %q' "${cmd[@]}"
    echo
    if [ "${extremes}" = 1 ]; then
      printf '  %q' "${ext_cmd[@]}" -W "depend=afterok:<the first job's id>" thirty_year_test/polaris_extremes_score.pbs
      echo
    fi
    return 0
  fi

  # Submit from makani_sfno, because the job finds the code from the directory it was submitted from.
  cd "${makani_dir}"
  local qsub_output                # what qsub printed: the job id on success, the reason on failure
  qsub_output="$("${cmd[@]}" 2>&1)" || { rmdir "${out_dir}"; die "SUBMIT_REFUSED ${qsub_output}"; }
  echo "${qsub_output}"
  [[ "${qsub_output}" == *".polaris-pbs"* ]] || { rmdir "${out_dir}"; die "SUBMIT_REFUSED ${qsub_output}"; }
  echo "THIRTY_YEAR_TEST_QUEUED job=${qsub_output%%.*} test=${name} log=${out_dir}/job.log"
  if [ "${extremes}" = 1 ]; then
    local ext_output
    ext_output="$("${ext_cmd[@]}" -W "depend=afterok:${qsub_output}" thirty_year_test/polaris_extremes_score.pbs 2>&1)" \
      || die "EXTREMES_SUBMIT_REFUSED ${ext_output} (submit it by hand once the test ends)"
    echo "EXTREMES_QUEUED job=${ext_output%%.*} after=${qsub_output%%.*} log=${out_dir}/extremes_job.log"
  fi
}

main "$@"
