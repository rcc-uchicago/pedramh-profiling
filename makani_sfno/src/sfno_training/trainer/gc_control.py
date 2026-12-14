"""Opt-in ``gc_step_control``: CPython's cyclic GC moved to the step boundary of the fast epoch.

The forward allocates thousands of Python tensor objects per training step (5 rollout steps, ~430 ops each) that stay
alive until backward, so they survive the young generations. CPython's automatic collections fire on allocation
counts, so a full (generation-2) collection can land mid-forward and stall the launching thread while it is in no
CUDA call; under DDP every rank then waits at the allreduce. PanguWeather in this repo had exactly that stall
(gc_collect_main in CPU samples, forward ~7x its median; CHANGELOG plan item 6b(A)).

``StepGC(True).wrap(loader)`` turns automatic GC off for the epoch, freezes the long-lived heap (model, optimizer,
loader, modules) after step 1 so it is never traversed again, and runs ``gc.collect(1)`` at each step boundary, after
the optimizer and before the next batch is fetched, while the GPU still has the step queued. On exit, including on an
exception, it unfreezes, collects once and restores the previous GC state. ``StepGC(False).wrap(x)`` returns ``x``
itself and makes no gc call. No tensor, kernel or op order changes.
"""
from __future__ import annotations

import gc
import time


class StepGC:
    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self.steps = 0
        self.explicit_ms = 0.0
        self.max_ms = 0.0
        self.auto = 0                       # automatic collections seen while active (expected 0)
        self._was_enabled = None
        self._explicit = False

    def _callback(self, phase, info):
        if phase == "start" and not self._explicit:
            self.auto += 1

    def __enter__(self):
        if self.enabled:
            self._was_enabled = gc.isenabled()
            gc.collect()
            gc.disable()
            gc.callbacks.append(self._callback)
        return self

    def after_step(self, n: int) -> None:
        if not self.enabled:
            return
        t0 = time.perf_counter()
        self._explicit = True
        try:
            if n == 1:
                gc.collect()                # step 1's garbage first: freeze() would make it permanent
                gc.freeze()                 # only live objects (model, optimizer, loader, modules) are frozen
            else:
                gc.collect(1)
        finally:
            self._explicit = False
        dt = (time.perf_counter() - t0) * 1e3
        self.steps, self.explicit_ms, self.max_ms = n, self.explicit_ms + dt, max(self.max_ms, dt)

    def __exit__(self, *exc):
        if self.enabled:
            if self._callback in gc.callbacks:
                gc.callbacks.remove(self._callback)
            gc.unfreeze()
            gc.collect()
            if self._was_enabled:
                gc.enable()
        return False

    def wrap(self, iterable):
        """The loader for the epoch loop: itself when disabled, else a generator that does the work above."""
        if not self.enabled:
            return iterable
        return self._wrapped(iterable)

    def _wrapped(self, iterable):
        with self:
            it, n = iter(iterable), 0
            while True:
                if n:
                    self.after_step(n)
                try:
                    data = next(it)
                except StopIteration:
                    return
                n += 1
                yield data

    def summary(self) -> str:
        mean = self.explicit_ms / self.steps if self.steps else 0.0
        return ("GC_STEP_CONTROL after step %d: explicit %.2f ms/step (max %.2f), automatic collections %d"
                % (self.steps, mean, self.max_ms, self.auto))
