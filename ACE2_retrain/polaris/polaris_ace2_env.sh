#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The University of Chicago.
# SPDX-License-Identifier: Apache-2.0
#
# Environment bootstrap for ACE2 (ai2cm `fme`) on Polaris: ALCF's conda module
# plus the Slingshot fabric pins.  SOURCE it; do not execute it.
#
#     source "<repo>/ACE2_retrain/polaris/polaris_ace2_env.sh" || exit 2
#
# WHAT IT DOES
#   `module load conda; conda activate base`, then the fabric pins below.  The
#   ACE2 venv imports nothing from the base conda (pyvenv.cfg
#   include-system-site-packages=false; it ships the whole nvidia stack plus its
#   own h5py/netCDF4 wheels), but its interpreter is a symlink into that tree
#   (pyvenv.cfg home=), so the module is still load-bearing.  ACE2_ENV_SOURCE
#   records the route (`module-conda`) for the `env_source` CSV column.
#
#   This is the third sibling of polaris_makani_env.sh / polaris_ai_rossby_env.sh.
#   It is closest to the ai-rossby one, and the DELTAS ARE DELIBERATE:
#
#     * NO /soft/libraries/nccl prepend of its own, same reason as ai-rossby: the
#       venv's torch must keep the NCCL it was built against, or the
#       communication library changes silently under a scaling measurement.  The
#       conda module does prepend ALCF's NCCL 2.28.3 to LD_LIBRARY_PATH, but the
#       venv's libtorch_cuda.so carries an RPATH to its own nvidia/nccl/lib, which
#       outranks LD_LIBRARY_PATH (ldd, 2026-12-16).
#     * IT DOES pin the fabric stack (below).  ai-rossby's launcher does that
#       inline in its .pbs; ACE2 has two launchers (1-node and multi-node) that
#       must agree bit-for-bit on the transport or their rows are not comparable,
#       so the pin lives here, once.
#
# HISTORY.  From the 2026-08 Cray PE roll until ALCF fixed the modulefile on
# 2026-09-16, `module load conda` failed, and this file rebuilt the module by hand
# when it did (ACE2_ENV_SOURCE=manual-reconstruction).  That fallback was removed
# on 2026-12-16; polaris_pbs_notes.md §1 has the history.
#
# ORDER MATTERS.  polaris_env.sh comes FIRST, because MEMBER_ROOT is defined
# there and ACE2_VENV is derived from it:
#     source polaris_env.sh              # repo paths: MEMBER_ROOT, TMPDIR, wandb
#     source polaris_ace2_env.sh         # this file: interpreter + fabric
#     source "${ACE2_VENV}/bin/activate"
#
# KNOBS
#   POLARIS_ACE2_VENV=<dir>   force a specific venv (default $MEMBER_ROOT/conda-envs/fme-venv)
#   OFI_PLUGIN=<dir>          another aws-ofi-nccl build -- ITS OWN CSV, never the ladder's
#   OFI_LIBFABRIC=<dir>       another libfabric
#   PROGRESS_MODEL=           set empty to leave OFI_NCCL_PROGRESS_MODEL unset
#   NCCL_PROTO=               set empty to leave the NCCL protocol unpinned
#                             (default Simple -- load-bearing, see the block below)
#   CXI_RDZV=0                drop HPE's rendezvous block and reproduce the wedge

# Deliberately no `set -e`: this file is sourced, and killing the caller's shell
# on a probe failure would hide the diagnostics printed below.

ACE2_ENV_SOURCE="unset"
_ace2_env_fail=0

if [ -z "${MEMBER_ROOT:-}" ]; then
    echo "ERROR ACE2_ENV_NO_MEMBER_ROOT: source polaris_env.sh BEFORE this file."
    echo "  ACE2_VENV is derived from MEMBER_ROOT there; without it the caller"
    echo "  would activate an empty path and fall back to whatever python is first."
    _ace2_env_fail=1
fi

export ACE2_VENV="${POLARIS_ACE2_VENV:-${MEMBER_ROOT:-/nonexistent}/conda-envs/fme-venv}"

# ALCF's conda module.  Lmod's own message is kept and printed if it fails,
# because it names the module that could not load.  It goes through a file, not
# $(...): `module load` must run in this shell, and a command substitution is a
# subshell.
if [ -z "$(type -t module 2>/dev/null)" ]; then
    echo "ERROR ACE2_ENV_NO_MODULE_COMMAND: this shell has no 'module' command (host $(hostname), shell ${BASH:-$0})."
    echo "  Source this file from bash on a Polaris login or compute node; in a script, start it with #!/bin/bash -l."
    _ace2_env_fail=1
else
    module use /soft/modulefiles 2>/dev/null
    _ace2_msg="$(mktemp 2>/dev/null || echo /dev/null)"
    if module load conda > "${_ace2_msg}" 2>&1 && command -v conda >/dev/null 2>&1; then
        ACE2_ENV_SOURCE="module-conda"
        conda activate base
    else
        echo "ERROR ACE2_ENV_MODULE_CONDA_FAILED on $(hostname): 'module load conda' did not provide conda. Lmod said:"
        grep -v '^[[:space:]]*$' "${_ace2_msg}" 2>/dev/null | tail -4 | sed 's/^/    /' || true
        echo "  ALCF fixed this modulefile on 2026-09-16; if it fails again, the PE has rolled. The hand-built"
        echo "  replacement this file used until 2026-12-16 is in git history (polaris_pbs_notes.md §1)."
        _ace2_env_fail=1
    fi
    [ "${_ace2_msg}" = /dev/null ] || rm -f "${_ace2_msg}"
fi

export ACE2_ENV_SOURCE

# ---- the fabric stack -------------------------------------------------------
# Self-built aws-ofi-nccl v1.21.1 + cray libfabric 2.3.1 + OFI_NCCL_PROGRESS_MODEL
# =AUTO.  Every /soft plugin build >= v1.9 fails fi_domain with ENOSYS against
# libfabric 2.3.1 -- including ALCF's own 2025-09 rebuilds -- because the CXI
# provider requires auto progress and newer plugin defaults do not request it
# (jobs 7563894 on NCCL 2.28.3 and 7568618 on 2.27.5: same answer, i.e. the pin is
# provider-side and NOT NCCL-version specific, which is why it is inherited here
# rather than re-measured).
#
# ⚠ A NONEXISTENT PATH ON LD_LIBRARY_PATH IS IGNORED, NOT HONOURED.  Job 7553811
# ran against a pin whose libfabric directory no longer existed, silently used a
# different transport, and died SIGSEGV with the blame landing elsewhere.  Hence
# the hard exit.
#
# Set even for 1-NODE runs.  Intra-node NCCL never leaves NVLink so the plugin is
# not exercised there, but leaving it unset on the 1-node arm and set on the rest
# would make the baseline a different configuration from the ladder it anchors.
# 2026-09-17: was ${MEMBER_ROOT}/sw/aws-ofi-nccl-1.21.1/lib. That plugin does
# NOT bind Slingshot -- it omits FI_MR_PROV_KEY, which the CXI provider
# mandates, then silently falls back to tcp with GDR off instead of failing
# (7629082; the 128-node production run 7566145 trained that way). v1.6.0
# binds cxi. Override with -v OFI_PLUGIN=<dir> for spatial parallelism, which
# v1.6.0 cannot do -- and expect the FABRIC_NOT_SLINGSHOT guard to fire.
ACE2_OFI_PLUGIN="${OFI_PLUGIN:-/soft/libraries/aws-ofi-nccl/v1.6.0-libfabric-1.22.0/lib}"
ACE2_OFI_LIBFABRIC="${OFI_LIBFABRIC:-/opt/cray/libfabric/2.3.1/lib64}"
for _d in "${ACE2_OFI_PLUGIN}" "${ACE2_OFI_LIBFABRIC}" /soft/libraries/hwloc/lib; do
    if [ ! -d "${_d}" ]; then
        echo "ERROR ACE2_OFI_PATH_MISSING: ${_d}"
        echo "  A fabric pin that does not exist is ignored, not honoured -- the job"
        echo "  would fall back to another transport and the row would measure"
        echo "  something else. Rebuild the plugin or pass -v OFI_PLUGIN=<dir>."
        _ace2_env_fail=1
    fi
done
if [ "${_ace2_env_fail}" -eq 0 ]; then
    # libfabric first so it outranks any system copy; hwloc because libnccl-net.so
    # needs libhwloc.so.0 and nothing on the default path provides it.
    export LD_LIBRARY_PATH="${ACE2_OFI_LIBFABRIC}:${ACE2_OFI_PLUGIN}:/soft/libraries/hwloc/lib:${LD_LIBRARY_PATH}"
    # HPE Slingshot rendezvous controls (shs-ccl-docs/ccl_env.sh). Measured to
    # unwedge all_gather at 512 KB on the v1.6.0 plugin -- 7630227 vs 7629096 --
    # at a cost of ~12-18% all_reduce bandwidth. Set CXI_RDZV=0 to drop them and
    # reproduce the wedge deliberately.
    if [ "${CXI_RDZV:-1}" = "1" ]; then
        export FI_CXI_RDZV_PROTO="${FI_CXI_RDZV_PROTO:-alt_read}"
        export FI_CXI_RDZV_EAGER_SIZE="${FI_CXI_RDZV_EAGER_SIZE:-0}"
        export FI_CXI_RDZV_THRESHOLD="${FI_CXI_RDZV_THRESHOLD:-0}"
        export FI_CXI_RDZV_GET_MIN="${FI_CXI_RDZV_GET_MIN:-0}"
        export FI_CXI_DEFAULT_TX_SIZE="${FI_CXI_DEFAULT_TX_SIZE:-2048}"
        export FI_CXI_RX_MATCH_MODE="${FI_CXI_RX_MATCH_MODE:-hybrid}"
    fi
    # ---- NCCL_PROTO=Simple -- the OTHER half of the v1.6.0 switch -----------
    # ⚠ THE PLUGIN PIN ALONE IS NOT ENOUGH. With the default protocol (LL/LL128
    # for small messages) v1.6.0 DEADLOCKS DURING SETUP at >=3 nodes: measured on
    # makani's trainer three times (7553891, 7554129, 7554143) and stated
    # independently in polaris_nccl_debug_info.md §5, where every nccl-tests arm
    # that completed on cxi carried the pin. It is the classic v1.6.0-under-
    # NCCL-2.27/2.28 LL-path mismatch, and it is why makani's multi-node launcher
    # has carried `NCCL_PROTO=Simple` since 2026-08-24.
    #
    # It lives HERE rather than in one launcher because ACE2 has two that must
    # agree bit-for-bit on the transport -- the same argument as the plugin pin
    # above -- and because 2026-09-17 flipped that plugin to v1.6.0, which is what
    # makes the pin load-bearing for ACE2 at all.
    #
    # ⚠ IT IS NOT FREE and it is NOT inert at 1 node: disabling LL/LL128 is a
    # slower intra-node path. Size UNSETTLED -- the quoted ~26% (114.9 -> 144.7
    # ms/step on makani's single-node arm) is flagged in CHANGELOG 2026-09-17 as
    # conflating the pin with the tcp fallback, and on the 1.21.1/tcp stack the
    # plugin injected `simple` by itself ("Need to force simple protocol: GDR not
    # supported"). Direction: slower. Magnitude: measure it, do not quote it.
    # Either way it changes the ladder's ANCHOR as well as its rungs, deliberately
    # -- an anchor measured under a different protocol than its rungs is not an
    # anchor. Every ACE2 row taken
    # before 2026-09-17 ran without it (and over tcp), which is why those rows
    # belong in a different FILE, not merely a different column.
    #   -v NCCL_PROTO=  (empty) leaves NCCL to choose -- its own arm, not the ladder's.
    if [ -n "${NCCL_PROTO-Simple}" ]; then
        export NCCL_PROTO="${NCCL_PROTO:-Simple}"
    else
        # `qsub -v NCCL_PROTO=` exports it EMPTY, which is not the same as unset:
        # NCCL would read a defined-but-invalid protocol name. Same shape as the
        # launcher's NCCL_ALGO knob.
        unset NCCL_PROTO
    fi
    PROGRESS_MODEL="${PROGRESS_MODEL-AUTO}"
    [ -n "${PROGRESS_MODEL}" ] && export OFI_NCCL_PROGRESS_MODEL="${PROGRESS_MODEL}"
    export FI_CXI_DISABLE_HOST_REGISTER=1
    export FI_MR_CACHE_MONITOR=userfaultfd
    export FI_CXI_DEFAULT_CQ_SIZE=131072
    export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-PHB}"
    export NCCL_CROSS_NIC=1
    export NCCL_NET="AWS Libfabric"
fi
export ACE2_OFI_PLUGIN ACE2_OFI_LIBFABRIC

ace2_env_report() {
    echo "ACE2_ENV_SOURCE   = ${ACE2_ENV_SOURCE}"
    echo "python            = $(command -v python || echo '<none>')"
    echo "CUDA_HOME         = ${CUDA_HOME:-<unset>}"
    echo "ACE2_VENV         = ${ACE2_VENV:-<unset>}"
    echo "fabric plugin     = ${ACE2_OFI_PLUGIN}"
    echo "fabric libfabric  = ${ACE2_OFI_LIBFABRIC}"
    echo "OFI_NCCL_PROGRESS_MODEL = ${OFI_NCCL_PROGRESS_MODEL:-<unset>}"
    # Both are configuration of the wire, so both belong in every log header:
    # the provider guard can only say WHICH fabric, not under which protocol.
    echo "NCCL_PROTO        = ${NCCL_PROTO:-<unset -- NCCL chooses>}"
    echo "CXI rendezvous    = ${FI_CXI_RDZV_PROTO:-<unset>} (CXI_RDZV=${CXI_RDZV:-1})"
}

return ${_ace2_env_fail} 2>/dev/null || true
