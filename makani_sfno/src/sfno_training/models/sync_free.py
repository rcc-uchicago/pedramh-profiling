"""Opt-in ``no_host_sync_fwd``: take torch_harmonics' per-call host sync out of the forward.

torch_harmonics ``fft.irfft`` (installed 0.9.2, fft.py:85-86) builds its Hermitian mask on every call:
``imag_scale = torch.ones(..., device=cuda)`` then ``imag_scale[0] = 0.0``. A Python-scalar setitem on a CUDA tensor
is a pageable host-to-device copy followed by ``cudaStreamSynchronize``, so every irfft drains the GPU queue (10 per
SFNO call, 50 per training step), and it is illegal inside a CUDA-graph capture (7901154 died there).

``irfft_cached_mask`` is the installed ``irfft`` line for line, except that the mask comes from a cache keyed by
everything it depends on, built once by the identical code. Same kernels, same operand values: bitwise the stock
result and gradient. ``install()`` rebinds the name ``irfft`` where torch_harmonics looks it up at call time; it is
called by ``PlasimTrainer`` only when ``params.no_host_sync_fwd`` is set. The dry-air fix's own per-call copy is
cached in ``mass_fix.DryAirFix`` (``cache_device_weights``).
"""
from __future__ import annotations

import importlib
from typing import Optional

import torch
import torch.fft as fft

# the modules that bind ``irfft`` by name (``from torch_harmonics.fft import irfft``) or define it
_TARGETS = ("torch_harmonics.fft", "torch_harmonics.sht", "torch_harmonics.distributed.distributed_sht")
_ORIGINAL: dict = {}
_MASKS: dict = {}


def _mask(x: torch.Tensor, n: int, dim: int) -> torch.Tensor:
    key = (x.size(dim), n, dim % x.ndim, x.ndim, x.real.dtype, x.device)
    m = _MASKS.get(key)
    if m is None:
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NO_HOST_SYNC_FWD: irfft mask %s was not built before the capture" % (key,))
        # torch_harmonics/fft.py:85-91, verbatim
        imag_scale = torch.ones(x.size(dim), dtype=x.real.dtype, device=x.device)
        imag_scale[0] = 0.0
        if (n % 2 == 0) and (n // 2 < x.size(dim)):
            imag_scale[n // 2] = 0.0
        shape = [1] * x.ndim
        shape[dim] = -1
        m = _MASKS[key] = imag_scale.reshape(*shape)
    return m


def irfft_cached_mask(x: torch.Tensor, n: Optional[int] = None, dim: int = -1, **kwargs) -> torch.Tensor:
    """torch_harmonics ``fft.irfft`` with the Hermitian mask cached (see the module docstring)."""
    from torch_harmonics.utils import ensure_contiguous

    if n is None:
        n = 2 * (x.size(dim) - 1)
    imag_scale = _mask(x, n, dim)
    x = torch.complex(x.real, x.imag * imag_scale)
    x = ensure_contiguous(fft.irfft(x, n=n, dim=dim, **kwargs))
    return x


def install() -> list:
    """Rebind ``irfft`` in the torch_harmonics modules that use it. Idempotent; returns the patched module names."""
    done = []
    for name in _TARGETS:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if not hasattr(mod, "irfft"):
            continue
        _ORIGINAL.setdefault(name, mod.irfft)
        mod.irfft = irfft_cached_mask
        done.append(name)
    return done


def uninstall() -> None:
    """Restore the original ``irfft`` bindings."""
    for name, fn in _ORIGINAL.items():
        importlib.import_module(name).irfft = fn
    _ORIGINAL.clear()
