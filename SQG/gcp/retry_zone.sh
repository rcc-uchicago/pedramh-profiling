#!/bin/bash
# retry_zone.sh <checkpoint> <new dir> [tries] [minutes between tries] -- AT MOST ONE a3hg8 session (45 min, $66.37).
# Keeps asking for an H100 while the zones are full, through submit_zone.sh. Each try uses a new VM name and
# starts in the next zone of ZONES, a different region each time (Skyway then tries all the other US zones). Only
# submit_zone.sh's rc 4 (no VM was created, confirmed by the VM list) leads to another try; a session, a timeout or
# any error ends the loop. The pause matters: Skyway locks the account's shared usage file during each ~6 min zone
# scan, and other users' launches wait for it. us-west4 is not a first zone: its H100 quota was still 0 at 16:33 on
# 2026-12-01, when the other four regions stopped giving quota errors.
#   setsid --wait bash SQG/gcp/retry_zone.sh <ckpt_t0100.00.npz> <new dir> 12 25     (repo root, login node)
CK="$(realpath "${1:?checkpoint}")"; D="${2:?new dir}"; TRIES="${3:-12}"; PAUSE="${4:-25}"
[ "$PAUSE" -ge 15 ] || { echo "ERROR SQG_RETRY_PAUSE (at least 15 minutes)"; exit 2; }
mkdir "$D" || { echo "ERROR SQG_RETRY_DIR $D"; exit 2; }
ZONES=(us-central1-a us-east4-a us-east5-a us-west1-a us-central1-b us-east4-b us-west1-b us-central1-c us-east4-c)
rc=4
for i in $(seq 1 "$TRIES"); do
    z="${ZONES[$(( (i - 1) % ${#ZONES[@]} ))]}"
    n="mehta5-sqg-h100-r$i-$(date +%m%d%H%M)"
    echo "=== try $i/$TRIES $z ($n): $(date '+%F %T')"
    # SQG_VM_TYPE may list several types ("a3hg8 a3hg4"): try i asks for the ((i-1) mod count)-th.
    read -r -a TYPES <<< "${SQG_VM_TYPE:-a3hg8}"
    t="${TYPES[$(( (i - 1) % ${#TYPES[@]} ))]}"
    echo "    type $t"
    bash SQG/gcp/submit_zone.sh "$t" 00:45:00 "$n" "$CK" "$D/try$i" "$z"
    rc=$?
    echo "=== try $i rc=$rc"
    [ "$rc" = 4 ] || break
    [ "$i" = "$TRIES" ] || sleep $(( PAUSE * 60 ))
done
echo "SQG_RETRY_DONE rc=$rc tries=$i $(date '+%F %T')"
exit "$rc"
