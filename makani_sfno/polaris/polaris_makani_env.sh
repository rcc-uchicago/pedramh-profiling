#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 The University of Chicago.
# SPDX-License-Identifier: Apache-2.0
#
# Environment bootstrap for Makani on Polaris: ALCF's conda module. SOURCE it; do not execute it.
#
#     source "<repo>/makani_sfno/polaris/polaris_makani_env.sh" || exit 2
#     source "${SFNO_VENV}/bin/activate"
#
# It runs `module load conda` and activates its base environment, after making sure polaris_env.sh has set the
# repository paths (MEMBER_ROOT, SFNO_VENV, caches); it sources polaris_env.sh itself when the caller has not, so it
# works from any directory. It does not activate the venv: callers keep control of PYTHONNOUSERSITE ordering.
#
# HISTORY. From the 2026-08 Cray PE roll until ALCF fixed the modulefile on 2026-09-16, `module load conda` could not
# load (its cray-hdf5-parallel/1.14.3.5 and gcc-native/14.2 pins no longer existed), and this file rebuilt the module
# by hand, added two library paths for torch 2.8.0's dangling dependencies (libcudart.so.13, libmpi_gnu_123.so.12),
# and put a PyPI h5py in front of the base h5py, which was linked against the deleted HDF5. On 2026-12-16 the fixed
# module loads cray-hdf5-parallel/1.14.3.9 and gcc-native/14, torch's libtorch_global_deps.so has no unresolved
# libraries, and the base h5py links against HDF5 1.14.3.9, so all three workarounds were removed (CHANGELOG
# 2026-12-16; the old file is in git history and tag archive/root-before-cleanup-2026-12-15). MAKANI_H5PY_OVERLAY,
# which submit scripts passed until 2026-12-16, is now ignored. polaris_pbs_notes.md §1 has the full history.

# Deliberately no `set -e`: this file is sourced, and killing the caller's shell would hide the messages below.

MAKANI_ENV_SOURCE="unset"

# polaris_env.sh sits at the top of the repository, two levels above this file. If the caller has not sourced it,
# source it here. If MEMBER_ROOT is still not an existing folder, stop: the caches and outputs are built on it.
if [ -z "${MEMBER_ROOT:-}" ]; then
    _mk_repo_env="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)/polaris_env.sh"
    # shellcheck disable=SC1090
    [ -r "${_mk_repo_env}" ] && source "${_mk_repo_env}" > /dev/null
fi
if [ -z "${MEMBER_ROOT:-}" ] || [ ! -d "${MEMBER_ROOT}" ]; then
    echo "ERROR MAKANI_ENV_NO_MEMBER_ROOT: MEMBER_ROOT '${MEMBER_ROOT:-}' is not an existing folder (after ${_mk_repo_env:-polaris_env.sh})."
    echo "  Set POLARIS_MEMBER=<your folder under members/> and source polaris_env.sh, then this file."
    return 1 2>/dev/null || exit 1
fi

# Without a `module` command (a shell that did not start as a login shell, or a host that is not Polaris) nothing
# below can work, so say that, with the host and shell.
if [ -z "$(type -t module 2>/dev/null)" ]; then
    echo "ERROR MAKANI_ENV_NO_MODULE_COMMAND: this shell has no 'module' command (host $(hostname), shell ${BASH:-$0})."
    echo "  Source this file from bash on a Polaris login or compute node; in a script, start it with #!/bin/bash -l."
    return 1 2>/dev/null || exit 1
fi

# ALCF's conda module. Lmod's own message is kept and printed if it fails, because it names the module that could
# not load. It goes through a file, not $(...): `module load` must run in this shell, and a command substitution
# is a subshell.
module use /soft/modulefiles 2>/dev/null
_mk_msg="$(mktemp 2>/dev/null || echo /dev/null)"
if module load conda > "${_mk_msg}" 2>&1 && command -v conda >/dev/null 2>&1; then
    MAKANI_ENV_SOURCE="module-conda"
    conda activate base
    [ "${_mk_msg}" = /dev/null ] || rm -f "${_mk_msg}"
else
    echo "ERROR MAKANI_ENV_MODULE_CONDA_FAILED on $(hostname): 'module load conda' did not provide conda. Lmod said:"
    grep -v '^[[:space:]]*$' "${_mk_msg}" 2>/dev/null | tail -4 | sed 's/^/    /' || true
    echo "  ALCF fixed this modulefile on 2026-09-16; if it fails again, the PE has rolled. The hand-built"
    echo "  replacement this file used until 2026-12-16 is in git history (polaris_pbs_notes.md §1)."
    [ "${_mk_msg}" = /dev/null ] || rm -f "${_mk_msg}"
    return 1 2>/dev/null || exit 1
fi

export MAKANI_ENV_SOURCE

# Prints what this environment resolved to; PBS scripts call it into their logs.
makani_env_report() {
    echo "MAKANI_ENV_SOURCE      = ${MAKANI_ENV_SOURCE}"
    echo "python                 = $(command -v python || echo '<none>')"
    echo "CUDA_HOME              = ${CUDA_HOME:-<unset>}"
    local _t _missing
    # Search sys.path rather than sysconfig's purelib: torch lives in the base conda's site-packages, not the venv's.
    # Still does NOT import torch, so it stays callable on a login node (CLAUDE.md #3).
    _t="$(python -c 'import os,sys
for d in sys.path:
    p = os.path.join(d, "torch", "lib", "libtorch_global_deps.so")
    if os.path.exists(p):
        print(p); break' 2>/dev/null)"
    if [ -n "${_t}" ] && [ -e "${_t}" ]; then
        _missing="$(ldd "${_t}" 2>/dev/null | grep -c 'not found')"
        echo "libtorch dangling libs = ${_missing}"
        if [ "${_missing}" != "0" ]; then
            ldd "${_t}" 2>/dev/null | grep 'not found' | sed 's/^/    still unresolved: /'
        fi
    else
        echo "libtorch dangling libs = <could not locate libtorch_global_deps.so>"
    fi
}

return 0 2>/dev/null || true
