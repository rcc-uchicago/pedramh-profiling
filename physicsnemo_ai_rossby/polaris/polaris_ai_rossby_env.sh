#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The University of Chicago.
# SPDX-License-Identifier: Apache-2.0
#
# Environment bootstrap for ai-rossby on Polaris: ALCF's conda module.  SOURCE
# it; do not execute it.
#
#     source "<repo>/physicsnemo_ai_rossby/polaris/polaris_ai_rossby_env.sh" || exit 2
#
# WHAT IT DOES
#   `module load conda; conda activate base`, and records the route
#   (`module-conda`) in AI_ROSSBY_ENV_SOURCE for the `env_source` CSV column.
#   The ai-rossby venv imports nothing from the base conda (pyvenv.cfg
#   include-system-site-packages=false; it ships torch 2.10.0+cu129 and the whole
#   nvidia stack as wheels), but its interpreter is a symlink into that tree
#   (pyvenv.cfg home=), so the module is still load-bearing.
#
#   It is the ai-rossby sibling of polaris_makani_env.sh, and the DELTA IS
#   DELIBERATE:
#
#     * NO /soft/libraries/nccl prepend of its own.  Prepending the system NCCL
#       would put it ahead of the NCCL the ai-rossby venv bundles
#       (nvidia/nccl/lib/libnccl.so.2), i.e. it would silently change the
#       communication library under a scaling measurement.  The whole point of §1
#       of the multi-node handoff is that every pin gets re-measured under THIS
#       venv, not inherited.  The conda module does prepend ALCF's NCCL 2.28.3 to
#       LD_LIBRARY_PATH, but the venv's libtorch_cuda.so carries an RPATH to its
#       own nvidia/nccl/lib, which outranks LD_LIBRARY_PATH (ldd, 2026-12-16).
#
# HISTORY.  polaris_sfno_e3sm.pbs and polaris_sfno_e3sm_multinode.pbs were written
# (2026-08-14) with a bare `module load conda`.  From the 2026-08 Cray PE roll
# until ALCF fixed the modulefile on 2026-09-16 that failed, and this file rebuilt
# the module by hand when it did (AI_ROSSBY_ENV_SOURCE=manual-reconstruction).
# That fallback was removed on 2026-12-16; polaris_pbs_notes.md §1 has the history.
#
# WHAT IT DOES NOT DO
#   It does not activate the venv (callers keep control of PYTHONNOUSERSITE
#   ordering).  Required order — polaris_env.sh comes FIRST, because
#   AI_ROSSBY_VENV is defined there:
#       source polaris_env.sh              # repo paths: MEMBER_ROOT, AI_ROSSBY_VENV
#       source polaris_ai_rossby_env.sh    # this file: ALCF's conda module (interpreter)
#       source "${AI_ROSSBY_VENV}/bin/activate"

# Deliberately no `set -e`: this file is sourced, and killing the caller's shell
# on a probe failure would hide the diagnostics printed below.

AI_ROSSBY_ENV_SOURCE="unset"
_ar_env_fail=0

if [ -z "${MEMBER_ROOT:-}" ]; then
    echo "ERROR AI_ROSSBY_ENV_NO_MEMBER_ROOT: source polaris_env.sh BEFORE this file."
    echo "  AI_ROSSBY_VENV is derived from MEMBER_ROOT there; without it the caller"
    echo "  would activate an empty path and fall back to whatever python is first."
    _ar_env_fail=1
fi

# ALCF's conda module.  Lmod's own message is kept and printed if it fails,
# because it names the module that could not load.  It goes through a file, not
# $(...): `module load` must run in this shell, and a command substitution is a
# subshell.
if [ -z "$(type -t module 2>/dev/null)" ]; then
    echo "ERROR AI_ROSSBY_ENV_NO_MODULE_COMMAND: this shell has no 'module' command (host $(hostname), shell ${BASH:-$0})."
    echo "  Source this file from bash on a Polaris login or compute node; in a script, start it with #!/bin/bash -l."
    _ar_env_fail=1
else
    module use /soft/modulefiles 2>/dev/null
    _ar_msg="$(mktemp 2>/dev/null || echo /dev/null)"
    if module load conda > "${_ar_msg}" 2>&1 && command -v conda >/dev/null 2>&1; then
        AI_ROSSBY_ENV_SOURCE="module-conda"
        conda activate base
    else
        echo "ERROR AI_ROSSBY_ENV_MODULE_CONDA_FAILED on $(hostname): 'module load conda' did not provide conda. Lmod said:"
        grep -v '^[[:space:]]*$' "${_ar_msg}" 2>/dev/null | tail -4 | sed 's/^/    /' || true
        echo "  ALCF fixed this modulefile on 2026-09-16; if it fails again, the PE has rolled. The hand-built"
        echo "  replacement this file used until 2026-12-16 is in git history (polaris_pbs_notes.md §1)."
        _ar_env_fail=1
    fi
    [ "${_ar_msg}" = /dev/null ] || rm -f "${_ar_msg}"
fi

export AI_ROSSBY_ENV_SOURCE

ai_rossby_env_report() {
    echo "AI_ROSSBY_ENV_SOURCE   = ${AI_ROSSBY_ENV_SOURCE}"
    echo "python                 = $(command -v python || echo '<none>')"
    echo "CUDA_HOME              = ${CUDA_HOME:-<unset>}"
    echo "AI_ROSSBY_VENV         = ${AI_ROSSBY_VENV:-<unset>}"
}

return ${_ar_env_fail} 2>/dev/null || true
