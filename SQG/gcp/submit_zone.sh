#!/bin/bash
# submit_zone.sh <vm type> <walltime HH:MM:SS> <new vm name> <checkpoint> <new work dir> <first zone>
# As submit_session.sh, but with a chosen FIRST zone (skyway_batch has no such option; skyway_interactive does).
# Use a new VM name every time: after a failed create, Google holds the name briefly, and later zones then answer
# `alreadyExists` before any quota result. Only the first zone's answer is therefore sure to be real. If it fails,
# Skyway still tries the other US zones, and a VM created in any of them is used.
#   bash SQG/gcp/submit_zone.sh a3hg8 00:45:00 mehta5-sqg-h100-e5 <ckpt> <new dir> us-east5-a
# skyway_interactive runs no job and never stops the VM, so this script does both. The stop is an EXIT trap, and the
# VM's own shutdown timer (the walltime) is the backstop if this login-node process is killed outright.
# Exit: 0 session ran | 4 no VM created | 7 Skyway lost track of a create (any VM is stopped) | 5 the VM could not be confirmed stopped (STOP IT BY HAND) | else: error
set -o pipefail
TYPE="${1:?vm type}"; WALL="${2:?walltime}"; NAME="${3:?vm name}"; CKPT="$(realpath "${4:?checkpoint}")"
W="${5:?work dir}"; ZONE="${6:?first zone}"
[ -s "$CKPT" ] || { echo "ERROR SQG_ZONE_CKPT"; exit 2; }
[ -e "$W" ] && { echo "ERROR SQG_ZONE_DIR_EXISTS $W"; exit 2; }
mkdir -p "$W" && W="$(realpath "$W")" || exit 2
bash SQG/gcp/make_bundle.sh "$W/sqg_bundle" || exit 2
[ -s "$W/sqg_bundle/SQG/gcp/${SQG_SESSION:-h100_session.sh}" ] \
    || { echo "ERROR SQG_ZONE_SESSION_NOT_IN_BUNDLE ${SQG_SESSION:-} (SQG_BUNDLE_O12=1?)"; exit 2; }
for x in ${SQG_UPLOAD_EXTRA:-}; do [ -e "$x" ] || { echo "ERROR SQG_ZONE_UPLOAD_EXTRA_MISSING $x"; exit 2; }; done
type module >/dev/null 2>&1 || . /etc/profile >/dev/null 2>&1
module load skyway >/dev/null 2>&1
# Spot workaround (user-approved 2026-12-02): a private config root whose cloud.yaml marks a3hg8 preemptible, with
# etc/accounts linked to RCC's (same key, budget and usage file). The module resets SKYWAYROOT, so set it after.
if [ -n "${SQG_SKYWAYROOT:-}" ]; then
    [ -s "$SQG_SKYWAYROOT/etc/cloud.yaml" ] && [ -d "$SQG_SKYWAYROOT/etc/accounts" ] \
        || { echo "ERROR SQG_ZONE_SKYWAYROOT $SQG_SKYWAYROOT"; exit 2; }
    export SKYWAYROOT="$SQG_SKYWAYROOT"; echo "SKYWAYROOT=$SKYWAYROOT (private config)"
fi
[ -n "${SQG_STUB_PATH:-}" ] && PATH="$SQG_STUB_PATH:$PATH"   # tests only: fake skyway_* commands
SSH=(-i "$HOME/.ssh/skyway_gcp" -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=no
     -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30)
list() { COLUMNS=400 timeout 120 skyway_list -A rcc-gcp -u "$USER" 2>&1; }
row() { awk -v n="$NAME" '$1 == n || $2 == n' <<< "$1" | head -1; }

L="$(list)"
grep -q "Instance ID" <<< "$L" || { echo "ERROR SQG_ZONE_LIST (cannot read the VM list)"; exit 3; }
[ -z "$(row "$L")" ] || { echo "ERROR SQG_ZONE_NAME_IN_USE $NAME"; exit 3; }
grep -qw running <<< "$L" && { echo "ERROR SQG_ZONE_VM_RUNNING (one at a time)"; exit 3; }

IP=""
NONE=0
LOST=0
CP=""
cleanup() {
    rc=$?
    trap - EXIT
    trap '' INT TERM HUP
    # End the request before stopping the VM, or it could create another one. TERM is safe: Skyway's lock on the
    # shared usage file is a kernel lock, dropped when the process exits, and it writes nothing while scanning zones.
    [ -n "$CP" ] && kill -TERM "$CP" 2>/dev/null && wait "$CP" 2>/dev/null
    # A create that timed out can still turn into a VM minutes later: watch for it, and stop it when it appears.
    if [ "$LOST" = 1 ]; then
        for _ in $(seq "${SQG_LOST_POLLS:-20}"); do
            row "$(list)" | grep -qw running && break
            sleep "${SQG_LOST_SLEEP:-15}"
        done
    fi
    if [ "$NONE" = 0 ]; then                              # a VM exists, or we cannot tell: stop it, then confirm
        stopped=0
        for try in 1 2 3; do
            timeout 180 skyway_stop -A rcc-gcp "$NAME" 2>&1 | tail -2
            L="$(list)"
            if grep -q "Instance ID" <<< "$L" && ! row "$L" | grep -qwE "running|staging|provisioning|pending"; then
                echo "SQG_ZONE_VM_STOPPED (or never created): $(row "$L")"; stopped=1; break
            fi
            [ "$try" = 3 ] || sleep 10
        done
        # Skyway 2.2.0 cannot stop an A3 (Local SSD: Google wants `discard-local-ssd`, which libcloud never sends;
        # seen 2026-12-02 on a3-highgpu-1g). Fall back to a guest shutdown, as the walltime timer would, and wait for
        # the VM to leave "pending" (libcloud's name for STOPPING). Took ~40 s by hand.
        if [ "$stopped" = 0 ]; then
            GIP="${IP:-$(row "$L" | grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' | head -1)}"
            if [ -n "$GIP" ]; then
                echo "SQG_ZONE_GUEST_SHUTDOWN $GIP"
                timeout 60 ssh "${SSH[@]}" "$USER@$GIP" 'sudo shutdown -P now' < /dev/null
                for _ in $(seq "${SQG_STOP_POLLS:-18}"); do
                    sleep "${SQG_STOP_SLEEP:-10}"
                    L="$(list)"
                    if grep -q "Instance ID" <<< "$L" && ! row "$L" | grep -qwE "running|staging|provisioning|pending"; then
                        echo "SQG_ZONE_VM_STOPPED (guest shutdown): $(row "$L")"; stopped=1; break
                    fi
                done
            fi
            [ "$stopped" = 1 ] || { echo "ERROR SQG_ZONE_STOP_UNCONFIRMED $NAME: STOP IT BY HAND"; rc=5; }
        fi
        [ -n "$IP" ] && pkill -u "$USER" -f "^ssh .*-f -N -L .*@$IP\$"          # skyway_interactive's leftover tunnel
    fi
    skyway_usage -A rcc-gcp -u "$USER" 2>&1 | sed -n 1,3p
    echo "SQG_ZONE_DONE rc=$rc $(date '+%F %T')"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

echo "SQG_ZONE $TYPE $WALL $NAME first=$ZONE $(date '+%F %T')"
# "y" answers the price prompt. The login that follows gets end-of-file and returns at once.
# Watched: if Google takes over 180 s to create the VM, Skyway 2.2.0 gives up on that zone and moves on, but the VM
# can still start, billing and missing from the usage record (dry run 2026-12-01). Never use such a VM: stop it.
PYTHONUNBUFFERED=1 skyway_interactive -A rcc-gcp -J "$NAME" -c "$TYPE" -t "$WALL" -l "$ZONE" \
    < <(echo y) > "$W/create.out" 2>&1 &
CP=$!
while kill -0 "$CP" 2>/dev/null; do
    if grep -q "did not complete in" "$W/create.out"; then LOST=1; break; fi
    sleep 3
done
grep -q "did not complete in" "$W/create.out" && LOST=1
if [ "$LOST" = 1 ]; then
    echo "ERROR SQG_ZONE_CREATE_TIMEOUT: Skyway lost track of a create; ending the request and stopping any VM"
    grep -E "^Zone " "$W/create.out" | cut -c1-200
    exit 7
fi
wait "$CP"
CP=""
grep -E "^Zone |Preferred zone|Created instance|Failed to create|out of capacity|not sufficient" "$W/create.out" | cut -c1-230
L="$(list)"
grep -q "Instance ID" <<< "$L" || { echo "ERROR SQG_ZONE_LIST after the request"; exit 3; }
R="$(row "$L")"
if [ -z "$R" ] && ! grep -q "Created instance" "$W/create.out"; then
    NONE=1
    echo "SQG_ZONE_NO_VM"; exit 4
fi
IP="$(grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' <<< "$R" | head -1)"
[ -n "$IP" ] || { echo "ERROR SQG_ZONE_NO_IP $R"; exit 3; }
echo "--- upload to $IP: $(date '+%T')"
# SQG_UPLOAD_EXTRA: more files/dirs for the VM's home (e.g. the o1.2 val store); SQG_SESSION: the session script
# (default h100_session.sh; h100_o12_session.sh for o1.2, with SQG_BUNDLE_O12=1 for make_bundle.sh).
read -r -a EXTRA <<< "${SQG_UPLOAD_EXTRA:-}"
timeout 600 scp -rq "${SSH[@]}" "$W/sqg_bundle" "$CKPT" "${EXTRA[@]}" "$USER@$IP:~/" < /dev/null \
    || { echo "ERROR SQG_ZONE_UPLOAD"; exit 6; }
SESSION="${SQG_SESSION:-h100_session.sh}"
echo "--- session ($SESSION): $(date '+%T')"
ssh "${SSH[@]}" "$USER@$IP" "bash ~/sqg_bundle/SQG/gcp/$SESSION" < /dev/null > "$W/session.out" 2>&1
echo "session rc=$? (read $W/session.out; unpack_results.sh unpacks the results)"
exit 0
