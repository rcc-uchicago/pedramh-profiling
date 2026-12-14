"""Opt-in loader timing: how long the training loop waits for the train DataLoader, and where a worker spends a sample.

``loader_timing`` (config bool, default off) wraps the train DataLoader in :class:`TimedLoader`. Every ``every``
batches each rank prints one line

    LOADER_TIMING iter=<k> rank=<r> batches=<n> wait_ms=<mean> cycle_ms=<mean>

over the last ``every`` batches: ``wait`` is the time spent inside ``next()`` on the loader's iterator (the loop
blocked on data), ``cycle`` the time between two consecutive deliveries (one whole step as the host sees it). The
batches, their order and their contents are the loader's own; nothing else changes.

``loader_profile`` (config bool, default off; needs ``loader_timing``) also times each sample inside the worker and
appends ``idx,read_ms,total_ms,read_bytes`` to ``<dir>/r<rank>_w<pid>.csv``. ``read`` is the sum of the dataset's
``_read_state`` / ``_read_diagnostic`` / ``_read_forcing`` calls (h5py, file opens included); ``total - read`` is the
normalization, concatenation and tensor conversion. The wrappers are instance attributes, so the class is untouched.

Both are off by default; with ``loader_timing`` off :func:`maybe_wrap` returns the loader object itself.
"""

from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger("sfno_training.data.loader_timing")

_READS = ("_read_state", "_read_diagnostic", "_read_forcing")


def _rank() -> int:
    try:
        import torch.distributed as dist

        return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    except Exception:
        return 0


class TimedLoader:
    """A DataLoader proxy that times ``next()``. Attribute reads fall through to the wrapped loader."""

    def __init__(self, loader, every: int = 10, rank: int | None = None, out=print):
        self._loader = loader
        self._every = max(1, int(every))
        self._rank = _rank() if rank is None else int(rank)
        self._out = out
        self._iters = 0

    def __getattr__(self, name):
        # only called when normal lookup fails, i.e. for the wrapped loader's attributes
        return getattr(self.__dict__["_loader"], name)

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        self._iters += 1
        k, it = self._iters, iter(self._loader)
        n = 0
        wait = cycle = 0
        last = time.perf_counter_ns()
        while True:
            t0 = time.perf_counter_ns()
            try:
                batch = next(it)
            except StopIteration:
                return
            t1 = time.perf_counter_ns()
            n += 1
            wait += t1 - t0
            cycle += t1 - last
            last = t1
            if n % self._every == 0:
                self._out("LOADER_TIMING iter=%d rank=%d batches=%d wait_ms=%.2f cycle_ms=%.2f"
                          % (k, self._rank, n, wait / self._every * 1e-6, cycle / self._every * 1e-6), flush=True)
                wait = cycle = 0
            yield batch


def install_sample_profile(dataset, out_dir: str, rank: int) -> None:
    """Time each sample of ``dataset`` (a PlasimForcingDataset) per worker; see the module docstring."""
    os.makedirs(out_dir, exist_ok=True)
    state = {"read_ns": 0, "bytes": 0, "fh": None}

    def timed_read(fn):
        def wrapper(*a, **kw):
            t0 = time.perf_counter_ns()
            arr = fn(*a, **kw)
            state["read_ns"] += time.perf_counter_ns() - t0
            state["bytes"] += int(arr.nbytes)
            return arr
        return wrapper

    for name in _READS:
        setattr(dataset, name, timed_read(getattr(dataset, name)))
    sample = dataset.get_sample_at_index

    def timed_sample(global_idx, *a, **kw):
        state["read_ns"] = state["bytes"] = 0
        t0 = time.perf_counter_ns()
        out = sample(global_idx, *a, **kw)
        total = time.perf_counter_ns() - t0
        if state["fh"] is None:     # opened in the worker (after the fork), one file per process
            state["fh"] = open(os.path.join(out_dir, "r%d_w%d.csv" % (rank, os.getpid())), "a", buffering=1)
        state["fh"].write("%d,%.3f,%.3f,%d\n" % (int(global_idx), state["read_ns"] * 1e-6, total * 1e-6,
                                                 state["bytes"]))
        return out

    dataset.get_sample_at_index = timed_sample


def maybe_wrap(params, dataloader, dataset):
    """The train loader, wrapped when ``loader_timing`` is set (and profiled when ``loader_profile`` is too)."""
    if not params.get("loader_timing", False):
        return dataloader
    rank = _rank()
    if params.get("loader_profile", False):
        base = params.get("loader_profile_dir", None) or params.get("experiment_dir", None)
        if base:
            out_dir = os.path.join(str(base), "loader_profile")
            install_sample_profile(dataset, out_dir, rank)
            logger.info("loader_profile: per-sample worker timings to %s", out_dir)
        else:
            logger.warning("loader_profile: no loader_profile_dir or experiment_dir; worker profile off")
    every = int(params.get("print_timings_frequency", 10) or 10)
    logger.info("loader_timing: train loader wait/cycle printed every %d batches", every)
    return TimedLoader(dataloader, every=every, rank=rank)
