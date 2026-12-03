#!/bin/bash
# h100_o12_session.sh -- as h100_session.sh, but the paid VM runs o1.2 itself (run_o12_gcp.sh) instead of the solver
# timing. Needs ~/val_store/{theta.npy,attrs.json} and ~/m01.npz .. ~/m04.npz (the members' own t=100 checkpoints)
# (SQG_UPLOAD_EXTRA in submit_zone.sh) besides the checkpoint. It stops at the first problem, and always prints its
# results as base64 between SQG_RESULTS_BEGIN / _END, because the VM is stopped as soon as this ends: anything left
# only on the VM would need a restart at the full hourly price.
#   bash ~/sqg_bundle/SQG/gcp/h100_o12_session.sh        (unpack on Midway: unpack_results.sh <log> <dir>)
# The run is sized from the VM's own shutdown timer, so it ends at least 4 minutes before the walltime.
set -o pipefail
IMG=sqg_env_64311405
OUT="$HOME/sqg_out"
SRC="$HOME/sqg_bundle"
mkdir -p "$OUT"
exec > >(tee "$OUT/session.log") 2>&1
results() {
    echo "SQG_RESULTS_BEGIN"
    tar -C "$OUT" --exclude=./train --exclude=./tmp --exclude='*.npz' -czf - . | base64 -w 120
    echo "SQG_RESULTS_END"
    sleep 2                                              # let tee flush before the ssh session closes
}
trap results EXIT
step() { echo "--- $*: $(date '+%T')"; }

step preflight
bash "$SRC/SQG/gcp/vm_preflight.sh" || { echo "ERROR SQG_SESSION_PREFLIGHT"; exit 1; }
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader -i 0)"
case "$GPU" in *H100*) ;; *) echo "ERROR SQG_SESSION_NOT_H100 $GPU"; exit 1 ;; esac
CKPT="$HOME/ckpt_t0100.00.npz"
[ "$(stat -c %s "$CKPT" 2>/dev/null)" = 402853585 ] || { echo "ERROR SQG_SESSION_CKPT (missing or incomplete)"; exit 1; }

step "image from /tmp/gcs"
cp "/tmp/gcs/$USER/images/$IMG.sif" "/tmp/gcs/$USER/images/$IMG.sha256" "$HOME"/ || { echo "ERROR SQG_SESSION_IMAGE"; exit 1; }
(cd "$HOME" && sha256sum -c "$IMG.sha256") || { echo "ERROR SQG_SESSION_IMAGE_SHA"; exit 1; }

OFF="$(sed -n 's/^USEC=//p' /run/systemd/shutdown/scheduled)"
[ -n "$OFF" ] || { echo "ERROR SQG_SESSION_NO_SHUTDOWN_TIMER"; exit 1; }
MIN=$(( (OFF / 1000000 - $(date +%s)) / 60 - 4 ))
echo "minutes for the run: $MIN"
[ "$MIN" -ge 15 ] || { echo "ERROR SQG_SESSION_TOO_SHORT"; exit 1; }
[ "$MIN" -gt 38 ] && MIN=38
for f in theta.npy attrs.json; do [ -s "$HOME/val_store/$f" ] || { echo "ERROR SQG_SESSION_VAL_STORE $f"; exit 1; }; done
step "o1.2 run"
cd "$SRC" || exit 1
export SQG_O12_CKPTS="$HOME"                       # m01.npz .. m04.npz, uploaded as files (scp follows them)
bash SQG/gcp/run_o12_gcp.sh "$HOME/$IMG.sif" "$CKPT" "$HOME/val_store" "$OUT" "$MIN"
step done
