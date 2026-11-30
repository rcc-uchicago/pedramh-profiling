"""cuda_graphs_capture_mode (trainer/graph_capture.py) and the train loader's pin_memory knob.

* both knobs off are identity: ``capture_mode(None)`` leaves ``torch.cuda.graph`` itself, and an unset ``pin_memory``
  gives the DataLoader ``torch.cuda.is_available()`` as before (the eval loader always does);
* the mode reaches ``torch.cuda.graph`` and, on a GPU, both captures ``_capture_train_graph`` opens;
* a reproduction (GPU, each mode in its own subprocess so a broken capture cannot poison this process): a stand-in
  capture while a background thread allocates pinned memory, under 'global' and 'thread_local'. It RECORDS the outcome
  (a ``G2_REPRO`` warning in the pytest summary); it does not assert which mode passes.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
import textwrap
import types
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from helpers import load_params  # noqa: E402

from sfno_training.trainer import graph_capture  # noqa: E402

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (the job's G0)")


def test_none_is_torch_own_graph_and_bad_modes_fail():
    base = torch.cuda.graph
    with graph_capture.capture_mode(None):
        assert torch.cuda.graph is base
    assert torch.cuda.graph is base
    assert graph_capture.check_mode(None) is None
    with pytest.raises(ValueError):
        graph_capture.check_mode("local")
    with pytest.raises(ValueError):
        with graph_capture.capture_mode("Global"):
            pass
    assert torch.cuda.graph is base


@pytest.mark.parametrize("mode", graph_capture.MODES)
def test_mode_is_the_graph_default_and_is_restored(mode):
    base = torch.cuda.graph
    with pytest.raises(RuntimeError, match="boom"):
        with graph_capture.capture_mode(mode):
            assert torch.cuda.graph is not base and issubclass(torch.cuda.graph, base)
            assert inspect.signature(torch.cuda.graph.__init__).parameters["capture_error_mode"].default == mode
            raise RuntimeError("boom")
    assert torch.cuda.graph is base


def _spy_capture_begin(monkeypatch):
    seen = []
    orig = torch.cuda.CUDAGraph.capture_begin

    def spy(self, pool=None, capture_error_mode="global"):
        seen.append(capture_error_mode)
        return orig(self, pool=pool, capture_error_mode=capture_error_mode)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", spy)
    return seen


@GPU
@pytest.mark.parametrize("mode", [None, "thread_local", "relaxed"])
def test_capture_train_graph_passes_the_mode_to_both_captures(monkeypatch, mode):
    from sfno_training.trainer.plasim_trainer import _capture_train_graph

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 32)).cuda()
    x = torch.randn(4, 32, device="cuda")
    eager = model(x).detach().clone()
    seen = _spy_capture_begin(monkeypatch)
    assert _capture_train_graph(model, x, capture_mode=mode) == (4, 32)
    assert seen == [mode or "global"] * 2                       # forward graph + backward graph
    out = model(x)
    torch.testing.assert_close(out, eager)
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


class _Stop(Exception):
    pass


def _loader_kwargs(monkeypatch, params, mode):
    from sfno_training.trainer import plasim_trainer as pt

    seen = {}

    class _FakeDataset:
        lat_lon = ([0.0], [0.0])

        def __init__(self, **kw):
            pass

        def __len__(self):
            return 8

        def get_output_normalization(self):
            return None

        def get_input_normalization(self):
            return None

    def fake_loader(ds, **kw):
        seen.update(kw)
        return types.SimpleNamespace()

    monkeypatch.setattr(pt, "PlasimForcingDataset", _FakeDataset)
    monkeypatch.setattr(pt, "DataLoader", fake_loader)
    monkeypatch.setattr(pt, "init_distributed_io", lambda p: None)
    monkeypatch.setattr(pt, "get_data_normalization", lambda p: (None, None))
    pt._plasim_get_dataloader(params, params.train_data_path, device="cpu", mode=mode)
    return seen


def test_pin_memory_knob_train_loader_only(packaged_dataset: Path, monkeypatch):
    params = load_params(packaged_dataset)
    params["data_num_shards"], params["data_shard_id"] = 1, 0
    default = torch.cuda.is_available()
    assert _loader_kwargs(monkeypatch, params, "train")["pin_memory"] is default
    params["pin_memory"] = False
    assert _loader_kwargs(monkeypatch, params, "train")["pin_memory"] is False
    assert _loader_kwargs(monkeypatch, params, "eval")["pin_memory"] is default
    params["pin_memory"] = True
    assert _loader_kwargs(monkeypatch, params, "train")["pin_memory"] is default


_REPRO = textwrap.dedent("""
    import sys, threading
    import torch
    mode = sys.argv[1]
    print("REPRO_START", mode, flush=True)
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 256)).cuda()
    x = torch.randn(64, 256, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            m(x)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    stop = threading.Event()

    def pinner():                       # the DataLoader pin thread's kind of work: fresh pinned blocks, all the time
        k, keep = 0, []
        while not stop.is_set():
            k += 1
            keep.append(torch.empty((1 << 18) + 1024 * (k % 997), pin_memory=True))
            if len(keep) > 8:
                keep.clear()

    th = threading.Thread(target=pinner, daemon=True)
    th.start()
    done = 0
    try:
        for _ in range(20):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, capture_error_mode=mode):
                for _ in range(20):
                    y = m(x)
            g.replay()
            done += 1
        torch.cuda.synchronize()
        print("REPRO_CAPTURED", mode, done, flush=True)
    except Exception as e:  # noqa: BLE001 -- the outcome is the record
        msg = (str(e).strip().splitlines() or [""])[0][:200]
        print("REPRO_FAILED", mode, done, type(e).__name__, msg, flush=True)
    stop.set()
    th.join(timeout=5)
""")


@GPU
def test_repro_capture_with_a_pinning_thread(tmp_path):
    script = tmp_path / "repro.py"
    script.write_text(_REPRO)
    for mode in ("global", "thread_local"):
        try:
            p = subprocess.run([sys.executable, str(script), mode], capture_output=True, text=True, timeout=240)
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith("REPRO_")]
            outcome = "rc=%d %s" % (p.returncode, lines[-1] if lines else "no REPRO line; stderr: "
                                    + " | ".join(p.stderr.strip().splitlines()[-2:])[:200])
            started = any(ln.startswith("REPRO_START") for ln in lines)
        except subprocess.TimeoutExpired:
            outcome, started = "TIMEOUT 240 s", True
        warnings.warn("G2_REPRO mode=%s %s" % (mode, outcome))
        assert started, "the reproduction did not start under %s: %s" % (mode, outcome)
