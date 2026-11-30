"""``cuda_graphs_capture_mode``: the cudaStreamCaptureMode of the CUDA graphs ``torch.cuda.make_graphed_callables``
opens (PlasimTrainer's ``cuda_graphs``, ``_capture_train_graph``).

torch 2.8's ``make_graphed_callables`` opens ``torch.cuda.graph(fwd_graph, pool=mempool)`` and the same for the
backward (torch/cuda/graphs.py:386, 410) with no ``capture_error_mode``, so both captures run in 'global' mode, in which
a capture-unsafe CUDA call from ANY thread of the process invalidates them. ``capture_mode(mode)`` swaps
``torch.cuda.graph`` for a subclass whose default ``capture_error_mode`` is ``mode`` for the duration of the block;
``mode=None`` changes nothing. A shim in our tree: the venv's torch is not edited.
"""

from __future__ import annotations

import contextlib

import torch

MODES = ("global", "thread_local", "relaxed")


def check_mode(mode):
    """``mode`` if it is ``None`` or one of :data:`MODES`; otherwise ValueError."""
    if mode is not None and mode not in MODES:
        raise ValueError("cuda_graphs_capture_mode must be one of %s, got %r" % (", ".join(MODES), mode))
    return mode


@contextlib.contextmanager
def capture_mode(mode):
    """Within the block, ``torch.cuda.graph(...)`` captures in ``mode`` unless told otherwise; ``None``: unchanged."""
    check_mode(mode)
    if mode is None:
        yield
        return
    base = torch.cuda.graph

    class _ModeGraph(base):
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode=mode):
            super().__init__(cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode)

    torch.cuda.graph = _ModeGraph
    try:
        yield
    finally:
        torch.cuda.graph = base
