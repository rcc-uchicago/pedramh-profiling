"""Tests for the Tier-1 training step (perf/train-step-tier1): ``EMAModel.use_foreach``,
``PlasimTrainer._clip_grads_foreach`` and ``PlasimTrainer._train_one_epoch_fast``.

Each one is compared BITWISE with the code it replaces: the per-parameter EMA loop, makani's ``clip_grads``, and
makani's ``Trainer.train_one_epoch`` run on the same stand-in trainer. Every test runs on CPU, and again on CUDA when a
GPU is visible. The GPU run (the measurement job's G0) is the one that matters, because CPU ``_foreach`` ops fall back to
the per-tensor loop.

Needs torch + makani: run on a compute node.
"""
from __future__ import annotations

import copy
import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")
from torch import nn  # noqa: E402

from makani.utils.training import deterministic_trainer as DT  # noqa: E402
from makani.utils.training.training_helpers import clip_grads  # noqa: E402
from sfno_training.trainer.ema import EMAModel  # noqa: E402
from sfno_training.trainer.plasim_trainer import PlasimTrainer  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class Toy(nn.Module):
    """Real and complex parameters, as SFNO has (complex64 spectral weights)."""

    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(6, 8)
        self.lin2 = nn.Linear(8, 6)
        self.spec = nn.Parameter(torch.randn(4, 3, dtype=torch.complex64))

    def forward(self, x):
        h = torch.tanh(self.lin1(x))
        s = (self.spec.abs() ** 2).sum()
        return self.lin2(h) * (1.0 + 1e-3 * s)


def _toy(device, seed=0):
    torch.manual_seed(seed)
    return Toy().to(device)


def _same(a: nn.Module, b: nn.Module):
    return all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def _shadows_equal(e1: EMAModel, e2: EMAModel):
    return list(e1._shadow) == list(e2._shadow) and all(
        torch.equal(e1._shadow[k], e2._shadow[k]) for k in e1._shadow)


# ---------------------------------------------------------------------------
# EMA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_foreach_ema_is_bitwise_the_loop(device):
    m = _toy(device)
    e_loop, e_fast = EMAModel(m, decay=0.9995), EMAModel(m, decay=0.9995)
    e_fast.use_foreach = True
    g = torch.Generator(device="cpu").manual_seed(1)
    for _ in range(25):                                     # through the warmup and past it
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype).to(device) * 0.01)
        e_loop.update(m)
        e_fast.update(m)
    assert e_loop.step == e_fast.step == 25
    assert _shadows_equal(e_loop, e_fast)


@pytest.mark.parametrize("device", DEVICES)
def test_foreach_ema_refuses_an_unshadowed_param_and_rebuilds_its_cache(device):
    m = _toy(device)
    e = EMAModel(m, decay=0.99)
    e.use_foreach = True
    e.update(m)
    m.extra = nn.Parameter(torch.zeros(2, device=device))   # model surgery: a new trainable parameter
    with pytest.raises(KeyError, match="has no shadow"):
        e.update(m)


@pytest.mark.parametrize("device", DEVICES)
def test_foreach_ema_survives_a_state_dict_round_trip(device):
    m = _toy(device)
    e_loop, e_fast = EMAModel(m, decay=0.99), EMAModel(m, decay=0.99)
    e_fast.use_foreach = True
    e_loop.update(m)
    e_fast.update(m)                                        # builds the cache
    sd = copy.deepcopy(e_loop.state_dict())
    e_loop.load_state_dict(sd)
    e_fast.load_state_dict(sd)                              # copies into the cached tensors in place
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(1.01)
    e_loop.update(m)
    e_fast.update(m)
    assert _shadows_equal(e_loop, e_fast)


# ---------------------------------------------------------------------------
# gradient clipping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_norm", [1e-3, 1e3])          # clipping active / inactive
def test_foreach_clip_is_bitwise_makani_clip_grads(device, max_norm):
    a, b = _toy(device), _toy(device)
    x = torch.randn(5, 6, device=device)
    for m in (a, b):
        m(x).pow(2).sum().backward()
    na = clip_grads(a, max_norm)
    nb = PlasimTrainer._clip_grads_foreach(None, b, max_norm)
    assert torch.equal(na, nb)
    assert all(torch.equal(p.grad, q.grad) for p, q in zip(a.parameters(), b.parameters()))


# ---------------------------------------------------------------------------
# the epoch loop, on a stand-in trainer
# ---------------------------------------------------------------------------

class _Params(dict):
    __getattr__ = dict.get


class _Prep:
    def cache_unpredicted_features(self, x, y):
        return x, y

    def flatten_history(self, x):
        return x


class _NoSync:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _stand_in(device, fast, steps=9):
    t = type("StandIn", (), {})()
    t.model = _toy(device, seed=3)
    t.model_train = t.model
    t.model_train.no_sync = _NoSync
    t.preprocessor = _Prep()
    t.loss_obj = lambda pred, tar, inp=None: ((pred - tar) ** 2).mean()
    t.optimizer = torch.optim.AdamW(t.model.parameters(), lr=1e-2, betas=(0.9, 0.95))
    t.gscaler = torch.amp.GradScaler(device="cuda" if device == "cuda" else "cpu", enabled=False)
    t.ema = EMAModel(t.model, decay=0.9995)
    t.ema.use_foreach = fast
    t.optimizer.register_step_post_hook(lambda *_a, **_k: t.ema.update(t.model))
    t.max_grad_norm = 0.05                                  # clipping engages
    t.params = _Params(gradient_accumulation_steps=1, print_timings_frequency=4, dump_weights_and_grads=0,
                       experiment_dir="", num_samples_per_epoch=steps * 4)
    g = torch.Generator().manual_seed(7)
    t.train_dataloader = [(torch.randn(4, 6, generator=g), torch.randn(4, 6, generator=g)) for _ in range(steps)]
    t.epoch, t.iters = 0, 0
    t.device = torch.device(device)
    t.amp_enabled, t.amp_dtype = False, torch.float32
    t.log_to_screen = False
    t._set_train = lambda: t.model.train()
    t.logger = logging.getLogger("stand_in")
    t._clip_grads_foreach = PlasimTrainer._clip_grads_foreach.__get__(t)
    return t


@pytest.mark.parametrize("device", DEVICES)
def test_fast_epoch_is_bitwise_makanis_epoch(device):
    ref, new = _stand_in(device, fast=False), _stand_in(device, fast=True)
    for _ in range(2):                                      # two epochs: optimizer and EMA state carry over
        _, gb_r, logs_r = DT.Trainer.train_one_epoch(ref)
        _, gb_n, logs_n = PlasimTrainer._train_one_epoch_fast(new)
        assert logs_r == logs_n and gb_r == gb_n
    assert ref.iters == new.iters == 18 and ref.epoch == new.epoch == 2
    assert _same(ref.model, new.model)
    assert _shadows_equal(ref.ema, new.ema)
    assert not _same(ref.model, _toy(device, seed=3))       # it trained, so the test can fail


def test_fast_step_is_opt_in():
    t = type("T", (), {"params": _Params()})()
    assert not t.params.get("fast_train_step", False)
    assert EMAModel(_toy("cpu"), decay=0.99).use_foreach is False


# ---------------------------------------------------------------------------
# cuda_graphs: forward + backward replayed as a CUDA graph (perf_idle_2026-11-28, lever L-graph)
# ---------------------------------------------------------------------------

CUDA_ONLY = [d for d in DEVICES if d == "cuda"]


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_cuda_graphs_epoch_is_bitwise_the_fast_epoch(device):
    eager, graphed = _stand_in(device, fast=True), _stand_in(device, fast=True)
    graphed.params.update(cuda_graphs=True, no_host_sync_fwd=True)
    for _ in range(2):                                      # the graph is captured in epoch 1 and replayed in both
        _, gb_e, logs_e = PlasimTrainer._train_one_epoch_fast(eager)
        _, gb_g, logs_g = PlasimTrainer._train_one_epoch_fast(graphed)
        assert logs_e == logs_g and gb_e == gb_g
    assert graphed._cuda_graph_shape == (4, 6) and getattr(eager, "_cuda_graph_shape", None) is None
    assert graphed._train_stream is not None and graphed._train_stream != torch.cuda.default_stream()
    assert torch.cuda.current_stream() == torch.cuda.default_stream()     # the epoch hands the caller's stream back
    assert _same(eager.model, graphed.model)
    assert _shadows_equal(eager.ema, graphed.ema)
    assert not _same(eager.model, _toy(device, seed=3))
    graphed.model.eval()                                    # eval mode runs the original forward
    x = torch.randn(3, 6, device=device)                    # a batch size the graph never saw
    with torch.no_grad():
        assert torch.equal(graphed.model(x), eager.model(x))


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_cuda_graphs_refuses_a_batch_of_another_shape(device):
    t = _stand_in(device, fast=True, steps=5)
    t.params.update(cuda_graphs=True, no_host_sync_fwd=True)
    t.train_dataloader[4] = (torch.randn(3, 6), torch.randn(3, 6))   # a short last batch, after the capture
    with pytest.raises(RuntimeError, match="CUDA_GRAPHS_SHAPE"):
        PlasimTrainer._train_one_epoch_fast(t)


def test_cuda_graphs_needs_no_host_sync_fwd():
    t = _stand_in("cuda" if torch.cuda.is_available() else "cpu", fast=True)
    t.params["cuda_graphs"] = True                          # without no_host_sync_fwd
    with pytest.raises(RuntimeError, match="needs no_host_sync_fwd"):
        PlasimTrainer._train_one_epoch_fast(t)
    assert t.iters == 0                                     # refused before the first step


def test_cuda_graphs_refuses_cpu_and_is_opt_in():
    t = _stand_in("cpu", fast=True)
    t.params.update(cuda_graphs=True, no_host_sync_fwd=True)
    with pytest.raises(RuntimeError, match="cuda_graphs: needs CUDA"):
        PlasimTrainer._train_one_epoch_fast(t)
    d = _stand_in("cpu", fast=True)                         # default: no key, no capture
    assert "cuda_graphs" not in d.params
    PlasimTrainer._train_one_epoch_fast(d)
    assert getattr(d, "_cuda_graph_shape", None) is None


# ---------------------------------------------------------------------------
# seed: the same initial weights run to run (the step A/B calibration's A/A runs)
# ---------------------------------------------------------------------------

def _draws(device):
    import random

    import numpy as np
    return Toy().to(device), float(np.random.rand()), random.random()


@pytest.mark.parametrize("device", DEVICES)
def test_seed_gives_the_same_init_and_draws(device):
    from sfno_training.trainer.plasim_trainer import _apply_seed
    assert _apply_seed(_Params(seed=5)) == 5
    m1, n1, r1 = _draws(device)
    assert _apply_seed(_Params(seed="5")) == 5                # the rendered yaml may hand it over as a string
    m2, n2, r2 = _draws(device)
    assert _same(m1, m2) and n1 == n2 and r1 == r2
    if torch.cuda.is_available():
        assert torch.cuda.initial_seed() == 5
    _apply_seed(_Params(seed=6))
    m3, _, _ = _draws(device)
    assert not _same(m1, m3)                                  # the seed is what makes them equal


def test_seed_unset_touches_no_rng():
    import random

    import numpy as np
    from sfno_training.trainer.plasim_trainer import _apply_seed
    t0, n0, r0 = torch.get_rng_state(), np.random.get_state(), random.getstate()
    assert _apply_seed(_Params()) is None and _apply_seed(None) is None
    n1 = np.random.get_state()
    assert torch.equal(torch.get_rng_state(), t0) and random.getstate() == r0
    assert n1[0] == n0[0] and np.array_equal(n1[1], n0[1]) and n1[2:] == n0[2:]


# ---------------------------------------------------------------------------
# nvtx_detail: forward/loss/backward/optimizer ranges (perf_idle_2026-11-28 stage 1)
# ---------------------------------------------------------------------------

DETAIL = ("forward", "loss", "backward", "optimizer")


def _record_nvtx(monkeypatch):
    """Records every range_push name; the real push/pop still run."""
    names = []
    push = torch.cuda.nvtx.range_push

    def rec(msg):
        names.append(msg)
        return push(msg)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", rec)
    return names


@pytest.mark.parametrize("device", DEVICES)
def test_nvtx_detail_epoch_is_bitwise_the_fast_epoch(device, monkeypatch):
    names = _record_nvtx(monkeypatch)
    plain, marked = _stand_in(device, fast=True), _stand_in(device, fast=True)
    marked.params["nvtx_detail"] = True
    for _ in range(2):
        _, gb_p, logs_p = PlasimTrainer._train_one_epoch_fast(plain)
        n_plain = len(names)
        _, gb_m, logs_m = PlasimTrainer._train_one_epoch_fast(marked)
        assert logs_p == logs_m and gb_p == gb_m
        assert not any(n in DETAIL for n in names[:n_plain])                      # off: nothing new
        added = [n for n in names[n_plain:] if n in DETAIL]
        if torch.cuda.is_available():                                             # 9 steps; loss is two ranges
            assert [added.count(n) for n in DETAIL] == [9, 18, 9, 9]
        else:                                                                     # gated like "train step N"
            assert added == []
        names.clear()
    assert _same(plain.model, marked.model)
    assert _shadows_equal(plain.ema, marked.ema)
    assert not _same(plain.model, _toy(device, seed=3))


def test_nvtx_detail_is_opt_in(monkeypatch):
    names = _record_nvtx(monkeypatch)
    t = _stand_in("cuda" if torch.cuda.is_available() else "cpu", fast=True)
    assert "nvtx_detail" not in t.params
    PlasimTrainer._train_one_epoch_fast(t)
    assert not any(n in DETAIL for n in names)


# ---------------------------------------------------------------------------
# param_dump: the weights the step A/B measures distances on
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
def test_param_dump_is_bitwise_the_live_weights_and_shadows(device, tmp_path, monkeypatch):
    from sfno_training.trainer import plasim_trainer as PT
    monkeypatch.setattr(PT.comm, "get_world_rank", lambda: 0)
    t = _stand_in(device, fast=False)
    DT.Trainer.train_one_epoch(t)                           # trained, so the shadows differ from the weights
    path = tmp_path / "params.pt"
    PlasimTrainer._dump_params(t, str(path))
    d = torch.load(path, map_location="cpu")
    assert (d["epoch"], d["iters"]) == (t.epoch, t.iters)
    live = dict(t.model.named_parameters())
    assert list(d["model"]) == list(live) and list(d["ema"]) == list(t.ema._shadow)
    assert all(d["model"][k].dtype == live[k].dtype and torch.equal(d["model"][k], live[k].detach().cpu())
               for k in live)
    assert all(torch.equal(d["ema"][k], t.ema._shadow[k].cpu()) for k in t.ema._shadow)
    assert not all(torch.equal(d["model"][k], d["ema"][k]) for k in live)   # the two halves are not one copy


@pytest.mark.parametrize("device", DEVICES)
def test_step_dumps_hold_the_weights_after_exactly_k_steps(device, tmp_path, monkeypatch):
    from sfno_training.trainer import plasim_trainer as PT
    monkeypatch.setattr(PT.comm, "get_world_rank", lambda: 0)
    t = _stand_in(device, fast=False)                       # 9 steps; its EMA hook is registered first, as in __init__
    t._dump_params = PlasimTrainer._dump_params.__get__(t)  # the real trainer has it as a method
    path = str(tmp_path / "params.pt")
    PlasimTrainer._install_step_dumps(t, path, "0,1,3")
    DT.Trainer.train_one_epoch(t)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["params.pt.s0000", "params.pt.s0001", "params.pt.s0003"]
    for k in (0, 1, 3):
        ref = _stand_in(device, fast=False, steps=k)        # the same first k batches
        if k:
            DT.Trainer.train_one_epoch(ref)
        d = torch.load("%s.s%04d" % (path, k), map_location="cpu")
        assert all(torch.equal(d["model"][n], p.detach().cpu()) for n, p in ref.model.named_parameters())
        assert all(torch.equal(d["ema"][n], s.cpu()) for n, s in ref.ema._shadow.items())


def test_param_dump_only_rank_0_writes_and_default_is_off(tmp_path, monkeypatch):
    from sfno_training.trainer import plasim_trainer as PT
    monkeypatch.setattr(PT.comm, "get_world_rank", lambda: 1)
    t = _stand_in("cpu", fast=False)
    path = tmp_path / "params.pt"
    PlasimTrainer._dump_params(t, str(path))
    assert not path.exists()
    assert not _Params().get("param_dump", None)


# ---------------------------------------------------------------------------
# no_host_sync_fwd: torch_harmonics irfft + the dry-air fix without a per-call host sync (perf_fwdlaunch_2026-11-29)
# ---------------------------------------------------------------------------

def _irfft_cases(device):
    g = torch.Generator().manual_seed(11)
    for dtype in (torch.complex64, torch.complex128):
        for shape, dim, n in (((2, 3, 4, 5), -1, 8), ((2, 3, 4, 5), -1, 9), ((2, 3, 4, 4), -1, 8),
                              ((2, 3, 5, 4), -2, 8), ((2, 3, 4, 61), -1, 120)):
            x = torch.randn(shape, generator=g, dtype=dtype).to(device)
            yield x, dim, n


@pytest.mark.parametrize("device", DEVICES)
def test_irfft_cached_mask_is_bitwise_stock_irfft(device):
    from torch_harmonics import fft as th_fft
    from sfno_training.models import sync_free
    stock = sync_free._ORIGINAL.get("torch_harmonics.fft", th_fft.irfft)
    for x, dim, n in _irfft_cases(device):
        for _ in range(2):                                    # a cache miss, then a hit
            a, b = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
            ya = stock(a, n=n, dim=dim, norm="forward")
            yb = sync_free.irfft_cached_mask(b, n=n, dim=dim, norm="forward")
            assert torch.equal(ya, yb)
            ga = torch.randn_like(ya)
            ya.backward(ga)
            yb.backward(ga)
            assert torch.equal(a.grad, b.grad)


def test_irfft_shim_is_opt_in_and_uninstalls():
    from torch_harmonics import fft as th_fft
    from torch_harmonics import sht as th_sht
    from sfno_training.models import sync_free
    orig_sht, orig_fft = th_sht.irfft, th_fft.irfft
    assert orig_sht is not sync_free.irfft_cached_mask          # nothing patched by default
    done = sync_free.install()
    assert "torch_harmonics.sht" in done and th_sht.irfft is sync_free.irfft_cached_mask
    sync_free.install()                                         # idempotent: still restores the original
    sync_free.uninstall()
    assert th_sht.irfft is orig_sht and th_fft.irfft is orig_fft


@pytest.mark.parametrize("device", DEVICES)
def test_sht_round_trip_with_shim_is_bitwise_stock(device):
    import torch_harmonics as th
    from sfno_training.models import sync_free
    torch.manual_seed(2)
    sht = th.RealSHT(12, 24, lmax=12, grid="equiangular").to(device)
    isht = th.InverseRealSHT(12, 24, lmax=12, grid="equiangular").to(device)
    x = torch.randn(2, 3, 12, 24, device=device)

    def run():
        a = x.clone().requires_grad_(True)
        y = isht(sht(a))
        y.pow(2).sum().backward()
        return y.detach(), a.grad
    y0, g0 = run()
    sync_free.install()
    try:
        y1, g1 = run()
        y2, g2 = run()
    finally:
        sync_free.uninstall()
    assert torch.equal(y0, y1) and torch.equal(y1, y2) and torch.equal(g0, g1) and torch.equal(g1, g2)


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_sht_round_trip_with_shim_does_not_sync(device):
    import torch_harmonics as th
    from sfno_training.models import sync_free
    sht = th.RealSHT(12, 24, lmax=12, grid="equiangular").to(device)
    isht = th.InverseRealSHT(12, 24, lmax=12, grid="equiangular").to(device)
    x = torch.randn(2, 3, 12, 24, device=device, requires_grad=True)
    sync_free.install()
    try:
        isht(sht(x)).sum().backward()                          # warm: the mask cache and cuFFT plans
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            isht(sht(x)).sum().backward()
        finally:
            torch.cuda.set_sync_debug_mode("default")
    finally:
        sync_free.uninstall()


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_irfft_shim_captures_into_a_cuda_graph(device):
    from torch_harmonics import fft as th_fft
    from sfno_training.models import sync_free
    x = torch.randn(2, 3, 4, 61, dtype=torch.complex64, device=device)
    sync_free.irfft_cached_mask(x, n=120, norm="forward")      # warm on the default stream
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        sync_free.irfft_cached_mask(x, n=120, norm="forward")
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = sync_free.irfft_cached_mask(x, n=120, norm="forward")
    x.copy_(torch.randn_like(x))                                # new data, same buffer
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, th_fft.irfft(x, n=120, norm="forward"))


def _dry_air(cache):
    from sfno_training.models.mass_fix import DryAirFix
    return DryAirFix(channel_names=["PS", "TMQ", "T"], global_means=[1.0e5, 25.0, 280.0],
                     global_stds=[900.0, 12.0, 20.0], nlat=6, cache_device_weights=cache)


@pytest.mark.parametrize("device", DEVICES)
def test_dry_air_weight_cache_is_bitwise_and_opt_in(device):
    g = torch.Generator().manual_seed(5)
    inp = torch.randn(2, 3, 6, 8, generator=g).to(device)
    pred = torch.randn(2, 3, 6, 8, generator=g).to(device)
    from sfno_training.models.mass_fix import DryAirFix
    default = DryAirFix(channel_names=["PS", "TMQ"], global_means=[1.0e5, 25.0], global_stds=[900.0, 12.0], nlat=6)
    assert default.cache_device_weights is False                # opt-in
    plain, cached = _dry_air(False), _dry_air(True)
    for _ in range(2):                                          # a cache miss, then a hit
        assert torch.equal(plain(inp, pred), cached(inp, pred))
    assert list(cached._w_dev) == [inp.device]
    assert plain._w_dev == {}
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            cached(inp, pred)                                   # cached: no host-blocking copy
        finally:
            torch.cuda.set_sync_debug_mode("default")


class _FFTToy(Toy):
    """Toy whose forward goes through torch_harmonics' irfft, looked up at call time as sht.py does."""

    def forward(self, x):
        from torch_harmonics import sht as th_sht
        h = torch.tanh(self.lin1(x))                            # (B, 8)
        h = th_sht.irfft(torch.fft.rfft(h, dim=-1), n=8, dim=-1, norm="backward")
        s = (self.spec.abs() ** 2).sum()
        return self.lin2(h) * (1.0 + 1e-3 * s)


@pytest.mark.parametrize("device", DEVICES)
def test_fast_epoch_with_irfft_shim_is_bitwise(device):
    from sfno_training.models import sync_free

    def stand_in():
        t = _stand_in(device, fast=True)
        torch.manual_seed(3)
        t.model = t.model_train = _FFTToy().to(device)
        t.model_train.no_sync = _NoSync
        t.optimizer = torch.optim.AdamW(t.model.parameters(), lr=1e-2, betas=(0.9, 0.95))
        t.ema = EMAModel(t.model, decay=0.9995)
        t.ema.use_foreach = True
        t.optimizer.register_step_post_hook(lambda *_a, **_k: t.ema.update(t.model))
        return t
    plain, shimmed = stand_in(), stand_in()
    for _ in range(2):
        _, _, logs_p = PlasimTrainer._train_one_epoch_fast(plain)
        sync_free.install()
        try:
            _, _, logs_s = PlasimTrainer._train_one_epoch_fast(shimmed)
        finally:
            sync_free.uninstall()
        assert logs_p == logs_s
    assert _same(plain.model, shimmed.model) and _shadows_equal(plain.ema, shimmed.ema)
    assert not _same(plain.model, _toy(device, seed=3))


class _SHTRollout(nn.Module):
    """SFNO-like stand-in: a 3-step rollout of instance norm -> real SHT -> complex spectral weights -> inverse SHT
    (torch_harmonics, so its irfft), with the dry-air fix after each step, as the real multistep forward has."""

    def __init__(self, cache_dry_air):
        import torch_harmonics as th
        super().__init__()
        self.norm = nn.InstanceNorm2d(3, affine=True)
        self.lin_in = nn.Conv2d(3, 3, 1)
        self.lin_out = nn.Conv2d(3, 3, 1)
        self.sht = th.RealSHT(12, 24, lmax=12, grid="equiangular")
        self.isht = th.InverseRealSHT(12, 24, lmax=12, grid="equiangular")
        self.w = nn.Parameter(torch.randn(3, 12, 1, dtype=torch.complex64) * 0.1)
        self.fix = _dry_air(cache_dry_air)
        self.fix.w = self.fix.w.new_ones(12) / 12.0             # nlat 12 (the helper builds 6)

    def forward(self, x):
        outs = []
        for _ in range(3):
            h = self.norm(self.lin_in(x))
            y = self.isht(self.sht(h) * self.w)
            nxt = x + self.lin_out(y)
            nxt = self.fix(x, nxt)
            outs.append(nxt)
            x = nxt
        return torch.cat(outs, dim=1)


def _sht_stand_in(device, steps=6):
    t = _stand_in(device, fast=True, steps=steps)
    torch.manual_seed(4)
    t.model = t.model_train = _SHTRollout(cache_dry_air=True).to(device)
    t.model_train.no_sync = _NoSync
    t.optimizer = torch.optim.AdamW(t.model.parameters(), lr=1e-3, betas=(0.9, 0.95))
    t.ema = EMAModel(t.model, decay=0.9995)
    t.ema.use_foreach = True
    t.optimizer.register_step_post_hook(lambda *_a, **_k: t.ema.update(t.model))
    g = torch.Generator().manual_seed(9)
    t.train_dataloader = [(torch.randn(2, 3, 12, 24, generator=g), torch.randn(2, 9, 12, 24, generator=g))
                          for _ in range(steps)]
    return t


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_cuda_graphs_on_sht_rollout_is_bitwise_eager(device):
    """The lever on an SFNO-like forward: torch_harmonics SHT/ISHT + instance norm + the dry-air fix, captured after
    the shim; graphed epochs are bitwise the eager fast epochs (the shim on in both)."""
    from sfno_training.models import sync_free
    sync_free.install()
    try:
        eager, graphed = _sht_stand_in(device), _sht_stand_in(device)
        graphed.params.update(cuda_graphs=True, no_host_sync_fwd=True)
        for _ in range(2):
            _, _, logs_e = PlasimTrainer._train_one_epoch_fast(eager)
            _, _, logs_g = PlasimTrainer._train_one_epoch_fast(graphed)
            assert logs_e == logs_g
    finally:
        sync_free.uninstall()
    assert graphed._cuda_graph_shape == (2, 3, 12, 24)
    assert _same(eager.model, graphed.model) and _shadows_equal(eager.ema, graphed.ema)
    torch.manual_seed(4)
    assert not _same(eager.model, _SHTRollout(cache_dry_air=True).to(device))   # it trained


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_cuda_graphs_without_the_shim_fails_in_the_sync_checked_warm_up(device):
    """The flags set but the shim not installed and the dry-air weights uncached: the warm-up's sync check names the
    blocker before any capture starts."""
    t = _sht_stand_in(device)
    t.model.fix.cache_device_weights = False
    t.params.update(cuda_graphs=True, no_host_sync_fwd=True)
    with pytest.raises(RuntimeError, match="synchroniz"):
        PlasimTrainer._train_one_epoch_fast(t)
    assert getattr(t, "_cuda_graph_shape", None) is None
    assert torch.cuda.get_sync_debug_mode() == 0                # restored


def test_eager_contractions_are_opt_in_and_uninstall():
    from makani.models.common import contractions as C
    from sfno_training.models import graph_safe
    compiled = C._contract_lwise
    assert graph_safe._uncompiled(compiled) is not None          # makani's default: a torch.compile wrapper
    done = graph_safe.install()
    assert "_contract_lwise" in done and C._contract_lwise is graph_safe._uncompiled(compiled)
    assert graph_safe._uncompiled(C._contract_lwise) is None     # now the plain function
    graph_safe.install()                                         # idempotent
    graph_safe.uninstall()
    assert C._contract_lwise is compiled


def _contraction_inputs(device):
    g = torch.Generator().manual_seed(13)
    x = torch.randn(2, 1, 4, 6, 7, generator=g, dtype=torch.complex64).to(device)   # b g i x y
    w = torch.randn(1, 4, 5, 6, generator=g, dtype=torch.complex64).to(device)      # g i o x
    return x, w


@pytest.mark.parametrize("device", DEVICES)
def test_eager_contraction_is_the_plain_einsum(device):
    from makani.models.common import contractions as C
    from sfno_training.models import graph_safe
    x, w = _contraction_inputs(device)
    graph_safe.install()
    try:
        out = C._contract_dense_pytorch(x, w, separable=False, operator_type="dhconv", complex=True)
    finally:
        graph_safe.uninstall()
    assert torch.equal(out, torch.einsum("bgixy,giox->bgoxy", x.contiguous(), w).contiguous())


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_eager_contraction_captures_into_a_cuda_graph(device):
    from makani.models.common import contractions as C
    from sfno_training.models import graph_safe
    x, w = _contraction_inputs(device)
    graph_safe.install()
    try:
        f = lambda: C._contract_dense_pytorch(x, w, separable=False, operator_type="dhconv", complex=True)
        f()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            f()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y = f()
        x.copy_(torch.randn_like(x))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y, f())
    finally:
        graph_safe.uninstall()


# ---------------------------------------------------------------------------
# gc_step_control: the cyclic GC at the step boundary (perf_fwdlaunch_2026-11-29, round 2)
# ---------------------------------------------------------------------------

def _record_gc(monkeypatch, *names):
    """Record our calls to gc.<name> (the real function still runs). Asserting calls, not global counts: something
    else in a torch + pytest process freezes objects too (7901820 saw 375 frozen before and after a StepGC epoch)."""
    import gc
    calls = []
    for name in names:
        real = getattr(gc, name)
        monkeypatch.setattr(gc, name, lambda *a, _n=name, _r=real: calls.append(_n) or _r(*a))
    return calls


def test_step_gc_off_is_the_iterable_itself_and_calls_no_gc(monkeypatch):
    import gc
    from sfno_training.trainer.gc_control import StepGC
    calls = _record_gc(monkeypatch, "collect", "freeze", "unfreeze", "disable", "enable")
    items = [1, 2, 3]
    before = (gc.isenabled(), gc.get_threshold())
    assert StepGC(False).wrap(items) is items
    assert list(StepGC(False).wrap(items)) == items
    assert calls == [] and (gc.isenabled(), gc.get_threshold()) == before


def test_step_gc_on_disables_freezes_and_restores(monkeypatch):
    import gc
    from sfno_training.trainer.gc_control import StepGC
    calls = _record_gc(monkeypatch, "freeze", "unfreeze")
    before = gc.isenabled()
    seen = []
    sgc = StepGC(True)
    for i in sgc.wrap(range(4)):
        seen.append((i, gc.isenabled(), list(calls)))
    assert [s[0] for s in seen] == [0, 1, 2, 3]
    assert not any(s[1] for s in seen)                          # automatic GC off for the whole epoch
    assert seen[0][2] == [] and all(s[2] == ["freeze"] for s in seen[1:])   # frozen once, after step 1
    assert calls == ["freeze", "unfreeze"] and gc.isenabled() == before
    assert sgc.steps == 4 and "GC_STEP_CONTROL after step 4" in sgc.summary()


def test_step_gc_restores_on_an_exception(monkeypatch):
    import gc
    from sfno_training.trainer.gc_control import StepGC
    calls = _record_gc(monkeypatch, "freeze", "unfreeze")
    before = gc.isenabled()

    def epoch():
        for i in StepGC(True).wrap(range(5)):
            if i == 2:
                raise ValueError("boom")
    with pytest.raises(ValueError):
        epoch()
    assert calls == ["freeze", "unfreeze"] and gc.isenabled() == before


def test_step_gc_frees_a_per_step_cycle():
    import weakref
    from sfno_training.trainer.gc_control import StepGC

    class Node:
        pass
    refs = []
    for i in StepGC(True).wrap(range(4)):
        if refs:
            assert refs[-1]() is None                           # the previous step's cycle was collected
        a, b = Node(), Node()
        a.other, b.other, a.t = b, a, torch.zeros(8)            # a reference cycle holding a tensor
        refs.append(weakref.ref(a))
        del a, b


@pytest.mark.parametrize("device", DEVICES)
def test_fast_epoch_with_step_gc_is_bitwise(device):
    plain, ctl = _stand_in(device, fast=True), _stand_in(device, fast=True)
    ctl.params["gc_step_control"] = True
    for _ in range(2):
        _, gb_p, logs_p = PlasimTrainer._train_one_epoch_fast(plain)
        _, gb_c, logs_c = PlasimTrainer._train_one_epoch_fast(ctl)
        assert logs_p == logs_c and gb_p == gb_c
    assert _same(plain.model, ctl.model) and _shadows_equal(plain.ema, ctl.ema)
    assert not _same(plain.model, _toy(device, seed=3))


@pytest.mark.parametrize("device", CUDA_ONLY)
def test_zz_stock_irfft_refuses_capture(device):
    """The bug the shim fixes, reproduced: the stock irfft cannot be captured (7901154). Last in the file, because a
    failed capture is the one thing here that could disturb later CUDA tests."""
    from torch_harmonics import fft as th_fft
    x = torch.randn(2, 3, 4, 61, dtype=torch.complex64, device=device)
    th_fft.irfft(x, n=120, norm="forward")
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with pytest.raises((RuntimeError, getattr(torch, "AcceleratorError", RuntimeError))):
        with torch.cuda.graph(g):
            th_fft.irfft(x, n=120, norm="forward")
