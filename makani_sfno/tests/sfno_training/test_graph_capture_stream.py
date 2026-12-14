"""cuda_graphs_capture_stream (trainer/graph_capture.py, lever G_TRAIN_STREAM of perf_loader_graphs_2026-11-30):
capture both make_graphed_callables graphs on the trainer's own stream.

* off (``None``) is identity, a bad value fails, and an explicit ``stream=`` still wins;
* with "train", the stream current at entry is the capture stream; the stand-in trainer's graphed epoch with this lever's
  settings (thread_local, train stream, gc_step_control) is bitwise the eager fast epoch, and both captures begin on the
  trainer's ``_train_stream``;
* the failure mode it fixes, reproduced in subprocesses: parameters whose AccumulateGrad nodes were made on stream S
  (as DDP holds them), used 5 times per forward (the rollout), captured from S on torch's default capture stream vs on
  S. The outcome and the number of streams the graph pool spans are RECORDED (a G_STREAM_REPRO warning); the test
  asserts only that the "train" capture succeeds;
* the CUDA_GRAPH_MEM / CUDA_GRAPH_SEGMENTS line formats.
"""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
import warnings

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

from sfno_training.trainer import graph_capture  # noqa: E402
from sfno_training.trainer.plasim_trainer import PlasimTrainer  # noqa: E402

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (the job's G0)")


def test_stream_off_is_identity_and_bad_values_fail():
    base = torch.cuda.graph
    with graph_capture.capture_mode(None, None):
        assert torch.cuda.graph is base
    assert graph_capture.check_stream(None) is None and graph_capture.check_stream("train") == "train"
    with pytest.raises(ValueError):
        graph_capture.check_stream("side")
    with pytest.raises(ValueError):
        with graph_capture.capture_mode(None, "Train"):
            pass
    assert torch.cuda.graph is base


def test_segment_lines_group_by_stream_and_pool():
    gib = 1024 ** 3
    snap = {"segments": [
        {"stream": 0, "segment_pool_id": (0, 0), "total_size": 2 * gib, "allocated_size": gib},
        {"stream": 7, "segment_pool_id": (1, 3), "total_size": gib, "allocated_size": 0},
        {"stream": 7, "segment_pool_id": (1, 3), "total_size": gib, "allocated_size": gib // 2},
    ]}
    lines = graph_capture.segment_lines(2, snap)
    assert lines == ["CUDA_GRAPH_SEGMENTS rank=2 stream=0 pool=[0, 0] n=1 total=2.00 allocated=1.00",
                     "CUDA_GRAPH_SEGMENTS rank=2 stream=7 pool=[1, 3] n=2 total=2.00 allocated=0.50"]
    out = []
    graph_capture.report_failure(1, None, out=lambda s, flush=True: out.append(s))   # no GPU needed for the format
    assert all(s.startswith("CUDA_GRAPH_SEGMENTS rank=1 ") for s in out)


@GPU
def test_train_makes_the_current_stream_the_capture_stream():
    s, t = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(s):
        with graph_capture.capture_mode("thread_local", "train"):
            g = torch.cuda.graph(torch.cuda.CUDAGraph())
            assert g.capture_stream == s and g.capture_error_mode == "thread_local"
            assert torch.cuda.graph(torch.cuda.CUDAGraph(), stream=t).capture_stream == t
        with graph_capture.capture_mode(None, "train"):
            assert torch.cuda.graph(torch.cuda.CUDAGraph()).capture_error_mode == "global"
    line = graph_capture.mem_line(0, "pre_capture")
    assert re.match(r"^CUDA_GRAPH_MEM rank=0 phase=pre_capture alloc=[0-9.]+ reserved=[0-9.]+ free=[0-9.]+ "
                    r"max_alloc=[0-9.]+$", line), line


@GPU
def test_stand_in_epoch_on_the_train_stream_is_bitwise_eager(monkeypatch, capsys):
    from test_fast_train_step import _same, _shadows_equal, _stand_in

    seen = []
    orig = torch.cuda.CUDAGraph.capture_begin

    def spy(self, pool=None, capture_error_mode="global"):
        seen.append((torch.cuda.current_stream(), capture_error_mode))
        return orig(self, pool=pool, capture_error_mode=capture_error_mode)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", spy)
    eager, graphed = _stand_in("cuda", fast=True), _stand_in("cuda", fast=True)
    eager.params.update(gc_step_control=True)
    graphed.params.update(cuda_graphs=True, no_host_sync_fwd=True, gc_step_control=True,
                          cuda_graphs_capture_mode="thread_local", cuda_graphs_capture_stream="train")
    for _ in range(2):
        _, gb_e, logs_e = PlasimTrainer._train_one_epoch_fast(eager)
        _, gb_g, logs_g = PlasimTrainer._train_one_epoch_fast(graphed)
        assert logs_e == logs_g and gb_e == gb_g
    assert seen == [(graphed._train_stream, "thread_local")] * 2       # forward + backward, on the trainer's stream
    assert _same(eager.model, graphed.model) and _shadows_equal(eager.ema, graphed.ema)
    out = capsys.readouterr().out
    assert "CUDA_GRAPH_CAPTURED rank=0" in out and "CUDA_GRAPH_MEM rank=0 phase=post_capture" in out


def test_a_bad_capture_stream_is_refused_before_the_first_step():
    from test_fast_train_step import _stand_in

    t = _stand_in("cuda" if torch.cuda.is_available() else "cpu", fast=True)
    t.params.update(cuda_graphs=True, no_host_sync_fwd=True, cuda_graphs_capture_stream="side")
    with pytest.raises(ValueError, match="cuda_graphs_capture_stream"):
        PlasimTrainer._train_one_epoch_fast(t)
    assert t.iters == 0


_REPRO = textwrap.dedent("""
    import sys
    import torch
    from sfno_training.trainer.plasim_trainer import _capture_train_graph
    which = sys.argv[1]
    kind = None if which == "default" else "train"
    torch.manual_seed(0)

    class Roll(torch.nn.Module):                     # one block applied 5 times per forward, as the rollout does
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.GELU(), torch.nn.Linear(512, 512))

        def forward(self, x):
            for _ in range(5):
                x = x + self.block(x)
            return x

    S = torch.cuda.Stream()
    S.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(S):
        m = Roll().cuda()
        holders = [p.view_as(p).grad_fn.next_functions[0][0] for p in m.parameters()]   # DDP keeps these, made on S
        x = torch.randn(256, 512, device="cuda")
        for _ in range(2):                           # the trainer's eager steps
            m(x).sum().backward()
        torch.cuda.synchronize()
        try:
            _capture_train_graph(m, x, "thread_local", kind)
            m(x).sum().backward()
            torch.cuda.synchronize()
            res = "CAPTURED"
        except Exception as e:  # noqa: BLE001 -- the outcome is the record
            res = "FAILED %s %s" % (type(e).__name__, (str(e).strip().splitlines() or [""])[0][:160])
    pool = {seg.get("stream") for seg in torch.cuda.memory._snapshot()["segments"]
            if tuple(seg.get("segment_pool_id", (0, 0)) or (0, 0)) != (0, 0)}
    print("STREAM_REPRO", which, res, "pool_streams=%d" % len(pool), flush=True)
""")


@GPU
def test_repro_capture_stream_fork(tmp_path):
    script = tmp_path / "stream_repro.py"
    script.write_text(_REPRO)
    got = {}
    for which in ("default", "train"):
        try:
            p = subprocess.run([sys.executable, str(script), which], capture_output=True, text=True, timeout=240)
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith("STREAM_REPRO")]
            got[which] = "rc=%d %s" % (p.returncode, lines[-1] if lines else "no line; stderr: "
                                       + " | ".join(p.stderr.strip().splitlines()[-2:])[:200])
        except subprocess.TimeoutExpired:
            got[which] = "TIMEOUT 240 s"
        warnings.warn("G_STREAM_REPRO %s %s" % (which, got[which]))
    assert "STREAM_REPRO train CAPTURED" in got["train"], got
