#!/bin/bash
# wait_vm_ready.sh -- wait until a Skyway VM is ready: skyway_list says "running" AND an SSH login works.
#   bash SQG/gcp/wait_vm_ready.sh [--once] [vm name] [account]      (default: mehta5-sqg-env rcc-gcp)
# Checks now, then every INTERVAL s (default 600) for at most MAX_HOURS (default 6). Read-only: it never creates,
# stops or deletes a VM. Run it on the login node where skyway_alloc was started, since it looks for that process.
# Exit: 0 SQG_VM_READY | 2 SQG_VM_NOT_CREATED (request ended, no VM) | 3 SQG_VM_WAIT_TIMEOUT
#       4 SQG_VM_STOPPED (VM exists but is not running) | 5 not ready yet (--once only)
ONCE=0
[ "${1:-}" = "--once" ] && { ONCE=1; shift; }
NAME="${1:-mehta5-sqg-env}"
ACCOUNT="${2:-rcc-gcp}"
INTERVAL="${INTERVAL:-600}"
MAX_HOURS="${MAX_HOURS:-6}"
KEY="$HOME/.ssh/skyway_gcp"                              # the key Skyway makes for each user
type module >/dev/null 2>&1 || . /etc/profile >/dev/null 2>&1
module load skyway >/dev/null 2>&1
command -v skyway_list >/dev/null || { echo "ERROR SQG_VM_NO_SKYWAY (module load skyway failed)"; exit 1; }
END=$(( $(date +%s) + MAX_HOURS * 3600 ))
say() { echo "$(date '+%F %T') $*"; }

while true; do
    # Look for the request before listing, so a VM created between the two checks is still seen.
    REQ=ended
    pgrep -u "$USER" -f "^python [^ ]*skyway_alloc .*-J $NAME( |\$)" >/dev/null && REQ=running
    # With a VM listed, skyway_list prints a pandas table: too narrow a display hides the Status and Host columns
    # (hence COLUMNS), and a row number comes before the name.
    LIST="$(COLUMNS=400 timeout 120 skyway_list -A "$ACCOUNT" -u "$USER" 2>&1 | sed 's/\x1b\[[0-9;]*m//g')"
    if ! grep -q "Instance ID" <<< "$LIST"; then
        say "ERROR SQG_VM_LIST_FAILED (will retry): $(tail -1 <<< "$LIST" | cut -c1-150)"
    else
        ROW="$(awk -v n="$NAME" '$1 == n {print; next} $2 == n {sub(/^ *[0-9]+ +/, ""); print}' <<< "$LIST" | head -1)"
        STATUS="$(awk '{print tolower($3)}' <<< "$ROW")"
        IP="$(grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' <<< "$ROW" | head -1)"
        if [ -z "$ROW" ] && [ "$REQ" = ended ]; then
            say "SQG_VM_NOT_CREATED $NAME: the request has ended and no VM is listed"; exit 2
        elif [ -z "$ROW" ]; then
            say "waiting: no VM listed yet, the request is still running"
        elif [ "$STATUS" = running ] && [ -n "$IP" ]; then
            if timeout 40 ssh -n -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=no \
                   -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "$USER@$IP" true; then
                say "SQG_VM_READY $NAME $IP (request $REQ)"; exit 0
            fi
            say "waiting: $NAME is running at $IP, but SSH does not work yet"
        elif [[ "$STATUS" =~ ^(stopped|stopping|terminated|suspended)$ ]]; then
            say "SQG_VM_STOPPED $NAME status=$STATUS"; exit 4
        else
            say "waiting: $NAME status=${STATUS:-unknown} ip=${IP:-none}"
        fi
    fi
    [ "$ONCE" = 1 ] && exit 5
    [ $(( $(date +%s) + INTERVAL )) -gt "$END" ] && { say "SQG_VM_WAIT_TIMEOUT $NAME after $MAX_HOURS h"; exit 3; }
    sleep "$INTERVAL"
done
