"""``cuda_graphs_capture_mode``: the cudaStreamCaptureMode of the CUDA graphs ``torch.cuda.make_graphed_callables``
opens (PlasimTrainer's ``cuda_graphs``, ``_capture_train_graph``).

torch 2.8's ``make_graphed_callables`` opens ``torch.cuda.graph(fwd_graph, pool=mempool)`` and the same for the
backward (torch/cuda/graphs.py:386, 410) with no ``capture_error_mode``, so both captures run in 'global' mode, in which
a capture-unsafe CUDA call from ANY thread of the process invalidates them. ``capture_mode(mode)`` swaps
``torch.cuda.graph`` for a subclass whose default ``capture_error_mode`` is ``mode`` for the duration of the block;
``mode=None`` changes nothing. A shim in our tree: the venv's torch is not edited.

``cuda_graphs_capture_stream``: with ``stream="train"`` the subclass also defaults ``stream`` to the stream that is
current when the block is entered (the trainer's ``_train_stream``, on which DDP made the parameters' AccumulateGrad
nodes), instead of torch.cuda.graph's class-level ``default_capture_stream``. ``None`` changes nothing.

``mem_line`` / ``report_failure``: the CUDA_GRAPH_MEM and CUDA_GRAPH_SEGMENTS diagnostic lines around a capture.
"""

from __future__ import annotations

import collections
import contextlib

import torch

MODES = ("global", "thread_local", "relaxed")
STREAMS = ("train",)
SCOPES = ("module", "module_loss")


def check_scope(scope):
    """``scope`` (``cuda_graphs_scope``) if it is ``None`` or one of :data:`SCOPES`; otherwise ValueError."""
    if scope is not None and scope not in SCOPES:
        raise ValueError("cuda_graphs_scope must be one of %s, got %r" % (", ".join(SCOPES), scope))
    return scope


def check_mode(mode):
    """``mode`` if it is ``None`` or one of :data:`MODES`; otherwise ValueError."""
    if mode is not None and mode not in MODES:
        raise ValueError("cuda_graphs_capture_mode must be one of %s, got %r" % (", ".join(MODES), mode))
    return mode


def check_stream(kind):
    """``kind`` if it is ``None`` or one of :data:`STREAMS`; otherwise ValueError."""
    if kind is not None and kind not in STREAMS:
        raise ValueError("cuda_graphs_capture_stream must be one of %s, got %r" % (", ".join(STREAMS), kind))
    return kind


@contextlib.contextmanager
def capture_mode(mode, stream=None):
    """Within the block, ``torch.cuda.graph(...)`` captures in ``mode`` (``None``: torch's 'global') and, with
    ``stream="train"``, on the stream current at entry, unless told otherwise. Both ``None``: unchanged."""
    check_mode(mode)
    check_stream(stream)
    if mode is None and stream is None:
        yield
        return
    base = torch.cuda.graph
    default_mode = mode or "global"
    default_stream = torch.cuda.current_stream() if stream == "train" else None

    class _ModeGraph(base):
        def __init__(self, cuda_graph, pool=None, stream=None, capture_error_mode=default_mode):
            super().__init__(cuda_graph, pool=pool, stream=stream if stream is not None else default_stream,
                             capture_error_mode=capture_error_mode)

    torch.cuda.graph = _ModeGraph
    try:
        yield
    finally:
        torch.cuda.graph = base


class GraphedStep(torch.nn.Module):
    """``cuda_graphs_scope="module_loss"``: the module's forward and the loss as one callable, ``(inp, tar) -> loss``,
    for ``make_graphed_callables``. ``module`` is registered (its parameters are the graph's parameters);
    ``forward_fn`` (the module's original forward) and ``loss_obj`` are plain attributes."""

    def __init__(self, module, forward_fn, loss_obj):
        super().__init__()
        self.module = module
        object.__setattr__(self, "_forward_fn", forward_fn)
        object.__setattr__(self, "_loss_obj", loss_obj)

    def forward(self, inp, tar):
        return self._loss_obj(self._forward_fn(inp), tar, inp=inp)


def install_step_dispatch(module, step, forward_fn) -> None:
    """``module(inp, tar)`` in training mode runs ``step`` (the graphed forward + loss); any other call, eval mode
    included, runs ``forward_fn``, the module's original forward. Called through DDP, so DDP's forward bookkeeping
    (reducer preparation, buffer sync) still runs every step."""

    def dispatch(*args, **kwargs):
        if module.training and len(args) == 2 and not kwargs:
            return step(*args)
        return forward_fn(*args, **kwargs)

    module.forward = dispatch


def mem_line(rank: int, phase: str) -> str:
    """``CUDA_GRAPH_MEM rank= phase= alloc= reserved= free= max_alloc=`` (GiB) on the current device."""
    gib = 1024.0 ** 3
    free, _ = torch.cuda.mem_get_info()
    return "CUDA_GRAPH_MEM rank=%d phase=%s alloc=%.2f reserved=%.2f free=%.2f max_alloc=%.2f" % (
        rank, phase, torch.cuda.memory_allocated() / gib, torch.cuda.memory_reserved() / gib, free / gib,
        torch.cuda.max_memory_allocated() / gib)


def segment_lines(rank: int, snapshot=None) -> list:
    """One ``CUDA_GRAPH_SEGMENTS`` line per (stream, pool) of the caching allocator: segments, total and allocated."""
    snap = torch.cuda.memory._snapshot() if snapshot is None else snapshot
    acc = collections.OrderedDict()
    for seg in snap.get("segments", []):
        key = (seg.get("stream", -1), tuple(seg.get("segment_pool_id", ()) or ()))
        n, tot, alloc = acc.get(key, (0, 0, 0))
        acc[key] = (n + 1, tot + int(seg.get("total_size", 0)), alloc + int(seg.get("allocated_size", 0)))
    gib = 1024.0 ** 3
    return ["CUDA_GRAPH_SEGMENTS rank=%d stream=%s pool=%s n=%d total=%.2f allocated=%.2f"
            % (rank, s, list(p), n, t / gib, a / gib) for (s, p), (n, t, a) in acc.items()]


def report_failure(rank: int, path=None, out=print) -> None:
    """After a failed capture: the segment lines, and the allocator snapshot pickled to ``path`` if given."""
    try:
        snap = torch.cuda.memory._snapshot()
        for line in segment_lines(rank, snap):
            out(line, flush=True)
        if path:
            import pickle

            with open(path, "wb") as fh:
                pickle.dump(snap, fh)
            out("CUDA_GRAPH_SNAPSHOT rank=%d path=%s" % (rank, path), flush=True)
    except Exception as e:  # noqa: BLE001 -- diagnostics must not mask the capture error
        out("CUDA_GRAPH_SEGMENTS rank=%d unavailable: %s" % (rank, e), flush=True)
