#!/bin/bash
# unpack_results.sh <session.out> <new dir> -- unpack the results h100_session.sh printed into the job's log.
# Token: SQG_RESULTS_UNPACKED.
set -eo pipefail
LOG="${1:?log}"; D="${2:?new dir}"
[ -e "$D" ] && { echo "ERROR SQG_UNPACK_DIR_EXISTS $D"; exit 2; }
grep -q "SQG_RESULTS_END" "$LOG" || { echo "ERROR SQG_UNPACK_INCOMPLETE (no SQG_RESULTS_END in $LOG)"; exit 3; }
mkdir -p "$D"
tr -d '\r' < "$LOG" | sed -n '/^SQG_RESULTS_BEGIN$/,/^SQG_RESULTS_END$/p' | grep -v '^SQG_RESULTS_' | base64 -d | tar -xzf - -C "$D"
echo "SQG_RESULTS_UNPACKED $D files=$(find "$D" -type f | wc -l)"
