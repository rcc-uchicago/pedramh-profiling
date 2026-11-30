"""``cuda_graphs`` support: run makani's ``@torch.compile``'d spectral contractions eagerly.

makani compiles its spectral-convolution einsums (``makani/models/common/contractions.py:18-63``). Inside a CUDA-graph
capture the inductor-compiled ``_contract_lwise`` broke the capture (7901688: "operation failed due to a previous error
during capture" at its ``aten.bmm``), after the warm-up had shown no host sync left in the forward. ``install()``
rebinds each compiled ``_contract_*`` to the function it wraps, the plain ``torch.einsum``, where makani's dispatcher
``_contract_dense_pytorch`` looks it up at call time. The same math; inductor's kernels and eager einsum's may round
differently, so this is gated by the A/B weight-distance gate, not expected bitwise.
"""
from __future__ import annotations

import importlib

_MODULE = "makani.models.common.contractions"
_NAMES = ("_contract_lmwise", "_contract_lwise", "_contract_sep_lmwise", "_contract_sep_lwise",
          "_contract_lmwise_real", "_contract_lwise_real", "_contract_sep_lmwise_real", "_contract_sep_lwise_real")
_ORIGINAL: dict = {}


def _uncompiled(fn):
    """The function a ``torch.compile`` wrapper wraps, or None if ``fn`` is not one."""
    return getattr(fn, "_torchdynamo_orig_callable", None) or getattr(fn, "__wrapped__", None)


def install() -> list:
    """Rebind makani's compiled contractions to their uncompiled functions. Idempotent; returns the rebound names."""
    mod = importlib.import_module(_MODULE)
    done = []
    for name in _NAMES:
        fn = getattr(mod, name, None)
        if fn is None:
            continue
        orig = _ORIGINAL.get(name, fn)
        plain = _uncompiled(orig)
        if plain is None:
            if name in _ORIGINAL:                      # already rebound
                done.append(name)
                continue
            raise RuntimeError("cuda_graphs: %s.%s is not a torch.compile wrapper" % (_MODULE, name))
        _ORIGINAL.setdefault(name, fn)
        setattr(mod, name, plain)
        done.append(name)
    return done


def uninstall() -> None:
    """Restore the compiled contractions."""
    mod = importlib.import_module(_MODULE)
    for name, fn in _ORIGINAL.items():
        setattr(mod, name, fn)
    _ORIGINAL.clear()
