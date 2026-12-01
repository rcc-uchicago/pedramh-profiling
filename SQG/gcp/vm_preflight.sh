#!/bin/bash
# vm_preflight.sh -- read-only facts about a Skyway VM, before anything is uploaded to it. On the login node:
#   ssh -i ~/.ssh/skyway_gcp ... <user>@<ip> bash -s < SQG/gcp/vm_preflight.sh
# It writes nothing on the VM and does not list other users' files in /tmp/gcs (a bucket shared by every user's VM).
# End token: SQG_VM_PREFLIGHT_OK, or ERROR SQG_VM_<what> lines and SQG_VM_PREFLIGHT_FAILED.
F=0
err() { echo "ERROR SQG_VM_$*"; F=1; }
. /etc/os-release 2>/dev/null
echo "os=${PRETTY_NAME:-unknown} kernel=$(uname -r) cpus=$(nproc) mem_gb=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)"
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    err "NO_NVIDIA_DRIVER"
fi
if command -v apptainer >/dev/null; then apptainer --version
elif command -v singularity >/dev/null; then echo "no apptainer; $(singularity --version)"; err "NO_APPTAINER"
else err "NO_APPTAINER"; fi
command -v docker >/dev/null && docker --version
echo "home: $HOME, $(df -h --output=size,avail "$HOME" | tail -1) (size, free)"
GB="$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)"
[ "${GB:-0}" -ge 12 ] || err "LOW_DISK ${GB}G free in $HOME (need ~12: image 3.5, checkpoint 0.4 twice, outputs, caches)"
if mountpoint -q /tmp/gcs; then
    echo "gcs: mounted, type=$(findmnt -n -o FSTYPE /tmp/gcs), $([ -w /tmp/gcs ] && echo writable || echo NOT writable)"
else
    err "NO_GCS /tmp/gcs is not mounted"
fi
echo "pending shutdown: $(cat /run/systemd/shutdown/scheduled 2>/dev/null | tr '\n' ' ' || true)"
[ "$F" = 0 ] && echo SQG_VM_PREFLIGHT_OK || { echo SQG_VM_PREFLIGHT_FAILED; exit 1; }
