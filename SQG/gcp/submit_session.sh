#!/bin/bash
# submit_session.sh <vm type> <walltime HH:MM:SS> <vm name> <checkpoint> <work dir> [extra skyway_batch options]
# NOT for an H100: no guard against Skyway's lost-VM bug (notes section 7); use submit_zone.sh.
# Starts ONE paid VM with `skyway_batch --wait`, uploads the bundle and checkpoint to its own disk, runs
# h100_session.sh, and stops the VM when it ends. Midway login node, repo root; keep it running until it returns.
#   bash SQG/gcp/submit_session.sh a3hg8 00:45:00 mehta5-sqg-h100 <ckpt_t0100.00.npz> <new dir>
# Skyway 2.2.0 joins the job file's lines with "; " inside single quotes: no comments at line ends, no single quotes,
# no multi-line blocks. Lines that begin with "skyway_" run on the login node, before the job.
# Afterwards: unpack_results.sh <work dir>/session.out <dir>, then check that the VM is stopped.
set -eo pipefail
TYPE="${1:?vm type}"; WALL="${2:?walltime}"; NAME="${3:?vm name}"; CKPT="$(realpath "${4:?checkpoint}")"; W="${5:?work dir}"
shift 5
[ -s "$CKPT" ] || { echo "ERROR SQG_SUBMIT_CKPT"; exit 2; }
[ -e "$W" ] && { echo "ERROR SQG_SUBMIT_DIR_EXISTS $W"; exit 2; }
mkdir -p "$W"
W="$(realpath "$W")"
bash SQG/gcp/make_bundle.sh "$W/sqg_bundle"
cat > "$W/job.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=$NAME
#SBATCH --account=rcc-gcp
#SBATCH --constraint=$TYPE
#SBATCH --time=$WALL
skyway_transfer $W/sqg_bundle $CKPT
bash ~/sqg_bundle/SQG/gcp/h100_session.sh
EOF
type module >/dev/null 2>&1 || . /etc/profile >/dev/null 2>&1
module load skyway >/dev/null 2>&1
L="$(COLUMNS=400 timeout 120 skyway_list -A rcc-gcp -u "$USER" 2>&1)"
grep -q "Instance ID" <<< "$L" || { echo "ERROR SQG_SUBMIT_LIST (cannot read the VM list)"; exit 3; }
grep -qw -- "$NAME" <<< "$L" && { echo "ERROR SQG_SUBMIT_NAME_IN_USE $NAME"; exit 3; }
grep -qw running <<< "$L" && { echo "ERROR SQG_SUBMIT_VM_RUNNING (one at a time)"; exit 3; }
echo "SQG_SUBMIT $TYPE $WALL $NAME $(date '+%F %T')"
skyway_batch --wait "$@" "$W/job.sh" < /dev/null > "$W/session.out" 2>&1 || true
echo "=== after the job: $(date '+%F %T')"
COLUMNS=400 timeout 120 skyway_list -A rcc-gcp -u "$USER" 2>&1
skyway_usage -A rcc-gcp -u "$USER" 2>&1 | sed -n 1,3p || true
echo "SQG_SUBMIT_RETURNED (read $W/session.out; make sure $NAME is stopped)"
