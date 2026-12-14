"""Unit tests for sfno_training.probes.bprime_probe on toy problems with known answers (CPU)."""

import math
import types

import numpy as np
import pytest
import torch

from sfno_training.probes import bprime_probe as bp


def _quadratic(n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    evals = torch.tensor([9.0, 4.0, 2.5, 1.0, 0.5, 0.1], dtype=torch.float64)[:n]
    A = (q * evals) @ q.T
    theta = torch.nn.Parameter(torch.randn(n, generator=g, dtype=torch.float64))

    def grad_fn():
        theta.grad = None
        (0.5 * theta @ A @ theta).backward()
        return [theta.grad]

    return A, theta, grad_fn


def test_fd_hvp_matches_exact_and_restores():
    A, theta, grad_fn = _quadratic()
    theta0 = [theta.detach().clone()]
    w = [torch.randn(6, dtype=torch.float64)]
    hw = bp.fd_hvp(grad_fn, [theta], theta0, w, h=1e-3)
    assert torch.allclose(hw[0], A @ w[0], rtol=1e-8, atol=1e-10)
    assert torch.equal(theta.detach(), theta0[0])


def test_power_iteration_plain_and_preconditioned():
    A, theta, grad_fn = _quadratic()
    theta0 = [theta.detach().clone()]

    def hvp(w):
        return bp.fd_hvp(grad_fn, [theta], theta0, w, h=1e-3)

    lams, _ = bp.power_iteration(hvp, None, [torch.randn(6, dtype=torch.float64)], 200)
    assert lams[-1] == pytest.approx(9.0, rel=1e-6)
    d = torch.tensor([1.0, 0.5, 2.0, 1.5, 0.7, 1.2], dtype=torch.float64)
    M = torch.diag(d) @ A @ torch.diag(d)
    want = float(torch.linalg.eigvalsh(M).abs().max())
    lams, u = bp.power_iteration(hvp, [d], [torch.randn(6, dtype=torch.float64)], 400)
    assert lams[-1] == pytest.approx(want, rel=1e-6)
    assert bp.rayleigh(hvp, [d], u) == pytest.approx(want, rel=1e-6)


def test_preconditioner_formula_real_and_complex():
    pr = torch.nn.Parameter(torch.randn(4, 3))
    pc = torch.nn.Parameter(torch.randn(5, dtype=torch.complex64))
    opt = torch.optim.AdamW([pr, pc], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    for k in range(3):
        opt.zero_grad()
        (pr.square().sum() * (k + 1) + (pc.abs() ** 2).sum()).backward()
        opt.step()
    D = bp.adam_sqrt_inv_preconditioner(opt, [pr, pc])
    for p, d in zip([pr, pc], D):
        st = opt.state[p]
        bc2 = 1 - 0.95 ** float(st["step"])
        v = bp._rv(st["exp_avg_sq"])
        assert d.shape == bp._rv(p.data).shape
        assert torch.allclose(d, (v / bc2).sqrt().add(1e-8).rsqrt())


def _toy_opt(with_scheduler=True):
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-1, betas=(0.9, 0.95))
    if with_scheduler:   # production wraps optimizer.step through the LR scheduler first
        torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20)
    fired = []
    opt.register_step_post_hook(lambda *a, **k: fired.append(1))
    return lin, opt, fired


@pytest.mark.parametrize("gnorm,skip", [(1e3, True), (float("nan"), True), (float("inf"), True), (1.0, False)])
def test_guarded_step_skips_everything_or_nothing(gnorm, skip):
    lin, opt, fired = _toy_opt()
    state = bp.GuardState(tau=100.0)
    seen = []
    opt.step = bp.make_guarded_step(opt.step, state, on_skip=seen.append)
    lin(torch.ones(1, 3)).sum().backward()
    before = [p.detach().clone() for p in lin.parameters()]
    state.last_gnorm = gnorm
    opt.step()
    changed = any(not torch.equal(b, p.detach()) for b, p in zip(before, lin.parameters()))
    assert changed is (not skip)
    assert (len(opt.state) == 0) is skip           # Adam moments untouched on a skipped step
    assert (len(fired) == 0) is skip               # post-step hooks (the EMA update) did not run
    assert state.n_skipped == int(skip) and len(seen) == int(skip)


class _ToyLoss(torch.nn.Module):
    """Mimics LossHandler: loss_fn[0] returns per-sample per-channel terms; forward a weighted mean."""

    def __init__(self, nch):
        super().__init__()
        self.loss_fn = [lambda p, t, w: ((p - t) ** 2).mean(dim=(-1, -2))]
        self.w = torch.ones(nch) / nch

    def forward(self, pred, tar, inp=None):
        return (self.loss_fn[0](pred, tar, None) * self.w).sum(dim=1).mean()


def _fake_trainer(n_samples=10, bs=2):
    ds = list(range(n_samples))
    return types.SimpleNamespace(
        iters=100, start_epoch=0, train_sampler=None,
        train_dataloader=types.SimpleNamespace(dataset=ds),
        params=types.SimpleNamespace(batch_size=bs),
        optimizer=types.SimpleNamespace(param_groups=[{"lr": 2e-3}]))


def test_recorder_hook_events_and_dump(tmp_path):
    tr = _fake_trainer()
    guard = bp.GuardState(tau=100.0)
    rec = bp.StepRecorder(tr, str(tmp_path), guard)
    loss = _ToyLoss(nch=6)
    loss.register_forward_hook(rec.loss_hook, with_kwargs=True)
    pred = torch.randn(2, 6, 4, 4, requires_grad=True)
    tar = torch.randn(2, 6, 4, 4)
    for s in (1, 2, 3):
        tr.iters = 100 + s
        out = loss(pred, tar, inp=pred)
        rec.on_gnorm(1e4 if s == 2 else 0.5)
        if guard.should_skip():
            rec.on_skip(guard.last_gnorm)
        out.backward()
    with torch.no_grad():                       # validation-style calls are not recorded
        loss(pred, tar)
    loss.eval()
    loss(pred, tar, inp=pred)
    rec.dump()
    z = np.load(tmp_path / "r_rank00.npz")
    assert list(z["step"]) == [1, 2, 3]
    assert list(z["skipped"]) == [0, 1, 0]
    assert z["terms"].shape == (3, 2, 6)
    assert z["ids"].tolist() == [[0, 1], [2, 3], [4, 5]]
    ref =((pred - tar) ** 2).mean(dim=(-1, -2)).detach().numpy()
    np.testing.assert_allclose(z["terms"][0], ref, rtol=1e-6)
    assert z["loss"][0] == pytest.approx(float((ref * (1 / 6)).sum(axis=1).mean()), rel=1e-6)
    assert (tmp_path / "event_rank00_step00002.npz").exists()
    assert z["lr"][0] == pytest.approx(2e-3)


def test_set_params_complex_round_trip():
    p = torch.nn.Parameter(torch.randn(3, dtype=torch.complex64))
    t0 = [bp._rv(p.data).clone()]
    w = [torch.ones_like(t0[0])]
    bp.set_params([p], t0, w, 0.5)
    assert torch.allclose(bp._rv(p.data), t0[0] + 0.5)
    bp.set_params([p], t0)
    assert torch.equal(bp._rv(p.data), t0[0])


def test_install_is_noop_without_env(monkeypatch):
    monkeypatch.delenv(bp.ENV_DIR, raising=False)
    tr = _fake_trainer()
    before = dict(vars(tr))
    assert bp.install(tr) is None
    assert vars(tr) == before


# ---- addendum 1 (probe HZ): loss-weight variants and the H-only exit ------------------------------------------
def test_parse_variants():
    v = bp.parse_variants("full; z3low_off=-Z3_l13,Z3_l14 ;only=+PS")
    assert v == [("full", None, []), ("z3low_off", "-", ["Z3_l13", "Z3_l14"]), ("only", "+", ["PS"])]
    assert bp.parse_variants("") == []
    for bad in ("x=*PS", "x=-", "x=+"):
        with pytest.raises(ValueError):
            bp.parse_variants(bad)


def test_variant_weights_zero_keep_and_untouched():
    names = ["PS", "T", "Z3_l13", "Z3_l17"]
    orig = torch.tensor([[0.4, 0.1, 0.3, 0.2]])
    keep = orig.clone()
    assert torch.equal(bp.variant_weights(orig, names, None, []), orig)
    assert torch.equal(bp.variant_weights(orig, names, "-", ["Z3_l13", "Z3_l17"]), torch.tensor([[0.4, 0.1, 0.0, 0.0]]))
    assert torch.equal(bp.variant_weights(orig, names, "+", ["Z3_l13", "Z3_l17"]), torch.tensor([[0.0, 0.0, 0.3, 0.2]]))
    assert torch.equal(orig, keep)
    with pytest.raises(ValueError):
        bp.variant_weights(orig, names, "-", ["NOPE"])


def test_hessian_is_additive_over_channel_weight_variants():
    """The premise of HZ: with the loss a weighted channel sum, H_full = H_off + H_only (here exactly, on quadratics)."""
    torch.manual_seed(0)
    n, nch = 5, 4
    A = [(lambda m: m @ m.T)(torch.randn(n, n, dtype=torch.float64)) for _ in range(nch)]
    theta = torch.nn.Parameter(torch.randn(n, dtype=torch.float64))
    cw = torch.tensor([[0.4, 0.1, 0.3, 0.2]], dtype=torch.float64)
    names = ["PS", "T", "Z3_l13", "Z3_l17"]

    def grad_fn():
        theta.grad = None
        sum(cw[0, c] * 0.5 * theta @ A[c] @ theta for c in range(nch)).backward()
        return [theta.grad]

    theta0 = [theta.detach().clone()]
    w = [torch.randn(n, dtype=torch.float64)]
    orig = cw.clone()
    out = {}
    for name, op, chans in bp.parse_variants("full;off=-Z3_l13,Z3_l17;only=+Z3_l13,Z3_l17"):
        cw.copy_(bp.variant_weights(orig, names, op, chans))
        out[name] = bp.fd_hvp(grad_fn, [theta], theta0, w, h=1e-3)[0]
        cw.copy_(orig)
    assert torch.allclose(out["full"], out["off"] + out["only"], rtol=1e-9, atol=1e-10)
    assert torch.equal(cw, orig)


class _Params(dict):
    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        setattr(self, k, v)


def test_apply_h_only_trains_nothing():
    tr = types.SimpleNamespace(start_epoch=23, params=_Params(max_epochs=24))
    bp.apply_h_only(tr)
    assert tr.params["max_epochs"] == 23 and tr.params.max_epochs == 23
    assert list(range(tr.start_epoch, tr.params.max_epochs)) == []


def test_fetch_batch_keeps_the_first_samples():
    """H uses each rank's first sample of the step's pair (prereg amendment 1)."""
    ds = [(torch.full((2,), float(i)), torch.full((1,), float(i))) for i in range(10)]
    tr = types.SimpleNamespace(params=types.SimpleNamespace(batch_size=2), device="cpu",
                               train_dataloader=types.SimpleNamespace(dataset=ds))
    idx = [9, 8, 7, 6, 5, 4]
    gdata, ids = bp._fetch_batch(tr, idx, 2)
    assert ids == [7, 6] and gdata[0].shape == (2, 2)
    gdata, ids = bp._fetch_batch(tr, idx, 2, keep=1)
    assert ids == [7] and gdata[0].shape == (1, 2) and float(gdata[1][0, 0]) == 7.0


def test_grad_fn_is_freed_by_refcount_alone():
    """The H gradient closure must not be a reference cycle: its batch has to be freed without gc (G0 7854478)."""
    import gc
    import weakref

    class _Batch:
        pass

    batch = _Batch()
    ref = weakref.ref(batch)
    model = torch.nn.Linear(2, 1)
    tr = types.SimpleNamespace(
        model_train=model, amp_enabled=False, amp_dtype=torch.float32,
        preprocessor=types.SimpleNamespace(cache_unpredicted_features=lambda *g: (torch.ones(1, 2), torch.ones(1, 1)),
                                           flatten_history=lambda x: x),
        loss_obj=lambda pred, tar, inp=None: ((pred - tar) ** 2).mean())
    fn = bp._make_grad_fn(tr, list(model.parameters()), [batch])
    fn()
    assert fn.holder["loss"] >= 0.0
    gc.disable()
    try:
        del fn, batch
        assert ref() is None, "the closure kept its batch alive without gc"
    finally:
        gc.enable()
