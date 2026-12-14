"""cuda_graphs_scope="module_loss" (graph_capture.GraphedStep, lever G_LOSS_IN_GRAPH of perf_loader_graphs_2026-11-30):
the forward and the loss captured as one graph, called through DDP as ``model_train(inp, tar)``.

* unset / "module" is the current behaviour; a bad value is refused before the first step;
* the stand-in trainer's graphed epoch with this lever's settings (module_loss, thread_local, train stream,
  gc_step_control) is bitwise the eager fast epoch over 2 epochs, both captures begin on ``_train_stream``, and eval
  mode still runs the original forward;
* the failure it guards: a loss with a host sync (``.item()``) fails in the sync-checked warm-up, before any capture;
* DDP at world size 2 (subprocess, 2 GPUs, NCCL): eager DDP vs module_loss-graphed DDP from the same init and data,
  Adam, 6 steps (capture at step 3): bitwise the same parameters on both ranks, so the reducer's bookkeeping and
  allreduce hooks still fire through the graphed step.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

from sfno_training.trainer import graph_capture  # noqa: E402
from sfno_training.trainer.plasim_trainer import PlasimTrainer  # noqa: E402

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (the job's G0)")
TWO_GPUS = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs (the job's G0)")

LEVER = dict(cuda_graphs=True, no_host_sync_fwd=True, gc_step_control=True, cuda_graphs_capture_mode="thread_local",
             cuda_graphs_capture_stream="train", cuda_graphs_scope="module_loss")


def test_scope_values():
    assert graph_capture.check_scope(None) is None
    assert graph_capture.check_scope("module") == "module" and graph_capture.check_scope("module_loss") == "module_loss"
    with pytest.raises(ValueError):
        graph_capture.check_scope("step")


def test_a_bad_scope_is_refused_before_the_first_step():
    from test_fast_train_step import _stand_in

    t = _stand_in("cuda" if torch.cuda.is_available() else "cpu", fast=True)
    t.params.update(cuda_graphs=True, no_host_sync_fwd=True, cuda_graphs_scope="whole")
    with pytest.raises(ValueError, match="cuda_graphs_scope"):
        PlasimTrainer._train_one_epoch_fast(t)
    assert t.iters == 0


@GPU
def test_stand_in_module_loss_epoch_is_bitwise_eager(monkeypatch):
    from test_fast_train_step import _same, _shadows_equal, _stand_in

    seen = []
    orig = torch.cuda.CUDAGraph.capture_begin

    def spy(self, pool=None, capture_error_mode="global"):
        seen.append((torch.cuda.current_stream(), capture_error_mode))
        return orig(self, pool=pool, capture_error_mode=capture_error_mode)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "capture_begin", spy)
    eager, graphed = _stand_in("cuda", fast=True), _stand_in("cuda", fast=True)
    eager.params.update(gc_step_control=True)
    graphed.params.update(**LEVER)
    for _ in range(2):
        _, gb_e, logs_e = PlasimTrainer._train_one_epoch_fast(eager)
        _, gb_g, logs_g = PlasimTrainer._train_one_epoch_fast(graphed)
        assert logs_e == logs_g and gb_e == gb_g
    assert graphed._cuda_graph_scope == "module_loss" and graphed._cuda_graph_shape == (4, 6)
    assert seen == [(graphed._train_stream, "thread_local")] * 2
    assert _same(eager.model, graphed.model) and _shadows_equal(eager.ema, graphed.ema)
    graphed.model.eval()
    eager.model.eval()
    x = torch.randn(3, 6, device="cuda")                    # eval: the original forward, any batch size
    with torch.no_grad():
        assert torch.equal(graphed.model(x), eager.model(x))


class _SyncLoss:
    def __init__(self, inner):
        self.inner = inner

    def __call__(self, pred, tar, inp=None):
        loss = self.inner(pred, tar, inp=inp)
        loss.item()                                         # a host sync: must fail in the warm-up
        return loss


@GPU
def test_a_host_sync_in_the_loss_fails_in_the_warm_up():
    from test_fast_train_step import _stand_in

    t = _stand_in("cuda", fast=True)
    t.params.update(**LEVER)
    t.loss_obj = _SyncLoss(t.loss_obj)
    with pytest.raises(RuntimeError, match="synchroniz"):
        PlasimTrainer._train_one_epoch_fast(t)
    assert getattr(t, "_cuda_graph_shape", None) is None


_DDP2 = textwrap.dedent("""
    import copy, os, sys
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from sfno_training.trainer.plasim_trainer import _capture_train_graph


    class Roll(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 64))

        def forward(self, x):
            for _ in range(5):
                x = x + self.block(x)
            return x


    def loss_fn(pred, tar, inp=None):
        return (((pred - tar) ** 2).mean(dim=1) * (1.0 + inp.abs().mean(dim=1))).mean()


    def run(rank, init_file):
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", init_method="file://" + init_file, rank=rank, world_size=2)
        torch.manual_seed(0)
        base = Roll().cuda()
        S = torch.cuda.Stream()
        S.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(S):
            a = torch.nn.parallel.DistributedDataParallel(copy.deepcopy(base), device_ids=[rank])
            b = torch.nn.parallel.DistributedDataParallel(copy.deepcopy(base), device_ids=[rank])
            oa = torch.optim.Adam(a.parameters(), lr=1e-3)
            ob = torch.optim.Adam(b.parameters(), lr=1e-3)
            g = torch.Generator(device="cuda").manual_seed(100 + rank)       # different data per rank
            batches = [(torch.randn(32, 64, device="cuda", generator=g), torch.randn(32, 64, device="cuda", generator=g))
                       for _ in range(6)]
            for x, t in batches:
                loss_fn(a(x), t, inp=x).backward()
                oa.step()
                oa.zero_grad(set_to_none=True)
            for i, (x, t) in enumerate(batches):
                if i == 2:
                    _capture_train_graph(b, x, "thread_local", "train", scope="module_loss", tar=t, loss_obj=loss_fn)
                loss = b(x, t) if i >= 2 else loss_fn(b(x), t, inp=x)
                loss.backward()
                ob.step()
                ob.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        eq = all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
        moved = not all(torch.equal(p, q) for p, q in zip(base.parameters(), b.parameters()))
        print("DDP2 rank=%d equal=%d moved=%d" % (rank, int(eq), int(moved)), flush=True)
        dist.destroy_process_group()


    if __name__ == "__main__":
        mp.spawn(run, args=(sys.argv[1],), nprocs=2, join=True)
""")


@TWO_GPUS
def test_ddp_world_2_module_loss_is_bitwise_eager(tmp_path):
    script = tmp_path / "ddp2.py"
    script.write_text(_DDP2)
    p = subprocess.run([sys.executable, str(script), str(tmp_path / "pg_init")], capture_output=True, text=True,
                       timeout=300)
    lines = sorted(ln for ln in p.stdout.splitlines() if ln.startswith("DDP2 "))
    assert p.returncode == 0 and lines == ["DDP2 rank=0 equal=1 moved=1", "DDP2 rank=1 equal=1 moved=1"], (
        p.returncode, lines, p.stderr[-1500:])
