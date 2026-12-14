"""Probes of B′'s e24 divergence (prereg: runs/makani_eval/bprime_2026-11-14/prereg_probes_divergence_2026-11-16.md).

Off unless ``BPRIME_PROBE_DIR`` is set. ``install(trainer)`` runs after the trainer is built and its checkpoint
restored, and before ``trainer.train()``:

H  Adam-preconditioned sharpness at the restored state. The largest eigenvalue of D H D, with
   D = (sqrt(v_hat) + eps)^(-1/2) from the restored Adam state, by power iteration on a central
   finite-difference Hessian-vector product. The same is done for H alone. The parameters are restored
   bit-exactly afterwards, and the optimizer and EMA are never touched.
R  Per-step recording during training, on every rank:
   - the rank-local loss;
   - the per-sample, per-channel, per-lead squared-error terms;
   - the pre-clip global grad norm, the LR and the dataset indices.
   Plus a skip guard: a step whose pre-clip grad norm exceeds tau, or is non-finite, does not reach
   optimizer.step(). Its weights, Adam moments and EMA are left untouched, and it is logged as an event.

Knobs (environment):
- BPRIME_PROBE_DIR: output dir, the on switch.
- BPRIME_PROBE_TAU: default 100.
- BPRIME_PROBE_H_STEPS: e24 step indices of the global batches for H, default "1,447"; "" disables H.
- BPRIME_PROBE_H_ITERS: default 20.
- BPRIME_PROBE_H_RMS: the starting RMS parameter perturbation, default 1e-5.
- BPRIME_PROBE_ETA_REF: a second LR to report eta*lambda at, default 1.3306e-5 (e23's).
- BPRIME_PROBE_ARM: a label.
- BPRIME_PROBE_H_VARIANTS: loss-weight variants for H (addendum 1, probe HZ), e.g.
  'full;z3low_off=-Z3_l13,Z3_l14'. Unset means H as in the base prereg.
- BPRIME_PROBE_H_ONLY: 1 means stop after H. No epoch is trained and no R hooks are installed.
- BPRIME_PROBE_H_SAMPLES_PER_RANK: samples per rank in H's batches, default 1 (two plus the probe's vectors
  overflow the A100; prereg amendment 1).
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist

ENV_DIR = "BPRIME_PROBE_DIR"
H_SNR_TARGET = 20.0
H_RMS_MAX = 1e-3

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------------------------
# helpers, unit-tested on toy problems (tests/probes/test_bprime_probe.py)
# ---------------------------------------------------------------------------------------------------------------
def _rv(t: torch.Tensor) -> torch.Tensor:
    """Real view: Adam treats a complex parameter as pairs of reals, and so does the probe."""
    return torch.view_as_real(t) if t.is_complex() else t


def _dot(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> float:
    return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))


def _norm(a: Sequence[torch.Tensor]) -> float:
    return math.sqrt(_dot(a, a))


def adam_sqrt_inv_preconditioner(optimizer: torch.optim.Optimizer, params: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    """D = (sqrt(v_hat) + eps)^(-1/2) per parameter (real views), v_hat = exp_avg_sq / (1 - beta2^step).

    D H D has the eigenvalues of diag(sqrt(v_hat) + eps)^-1 H, the operator in Adam's stability condition.
    """
    gmap = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    out = []
    for p in params:
        st = optimizer.state[p]
        g = gmap[id(p)]
        bc2 = 1.0 - g["betas"][1] ** float(st["step"])
        v = _rv(st["exp_avg_sq"]).float()
        out.append(v.div(bc2).sqrt().add(g["eps"]).rsqrt())
    return out


def set_params(params: Sequence[torch.Tensor], theta0: Sequence[torch.Tensor],
               w: Optional[Sequence[torch.Tensor]] = None, h: float = 0.0) -> None:
    """theta = theta0 + h w, written into the parameters' real views."""
    with torch.no_grad():
        for i, (p, t0) in enumerate(zip(params, theta0)):
            pv = _rv(p.data)
            pv.copy_(t0)
            if w is not None and h != 0.0:
                pv.add_(w[i], alpha=h)


def fd_hvp(grad_fn: Callable[[], List[torch.Tensor]], params: Sequence[torch.Tensor],
           theta0: Sequence[torch.Tensor], w: Sequence[torch.Tensor], h: float) -> List[torch.Tensor]:
    """(g(theta0 + h w) - g(theta0 - h w)) / (2h). The parameters are back at theta0 on return."""
    set_params(params, theta0, w, -h)
    gm = [x.detach().clone() for x in grad_fn()]
    set_params(params, theta0, w, +h)
    gp = grad_fn()
    for a, b in zip(gm, gp):
        a.sub_(b).mul_(-0.5 / h)
    set_params(params, theta0)
    return gm


def power_iteration(hvp: Callable[[Sequence[torch.Tensor]], List[torch.Tensor]],
                    D: Optional[Sequence[torch.Tensor]], u: List[torch.Tensor], iters: int):
    """Largest-magnitude eigenvalue of A = D H D (or of H when D is None).

    Returns (Rayleigh quotients per iteration, final unit vector). ``u`` is overwritten.
    """
    n = _norm(u)
    for x in u:
        x.div_(n)
    lams = []
    for _ in range(iters):
        w = u if D is None else [d * x for d, x in zip(D, u)]
        Au = hvp(w)
        if D is not None:
            for a, d in zip(Au, D):
                a.mul_(d)
        lams.append(_dot(u, Au))
        n = _norm(Au)
        for x, a in zip(u, Au):
            x.copy_(a).div_(n)
        del Au, w
    return lams, u


def rayleigh(hvp, D, u) -> float:
    w = u if D is None else [d * x for d, x in zip(D, u)]
    Au = hvp(w)
    if D is not None:
        for a, d in zip(Au, D):
            a.mul_(d)
    return _dot(u, Au) / _dot(u, u)


class GuardState:
    """What the skip guard needs to know about the current step."""

    def __init__(self, tau: float):
        self.tau = float(tau)
        self.last_gnorm: Optional[float] = None
        self.skipped_last = False
        self.n_skipped = 0

    def should_skip(self) -> bool:
        n = self.last_gnorm
        return n is not None and (not math.isfinite(n) or n > self.tau)


def make_guarded_step(orig_step: Callable, state: GuardState, on_skip: Optional[Callable[[float], None]] = None):
    """Wrap optimizer.step: skip it (no weights, moments or post-step hooks) when the guard trips."""

    def step(*args, **kwargs):
        if state.should_skip():
            state.skipped_last = True
            state.n_skipped += 1
            if on_skip is not None:
                on_skip(state.last_gnorm)
            return None
        state.skipped_last = False
        return orig_step(*args, **kwargs)

    return step


# ---------------------------------------------------------------------------------------------------------------
# trainer integration
# ---------------------------------------------------------------------------------------------------------------
def _world():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _epoch_indices(trainer) -> List[int]:
    """This rank's sample order for the epoch about to run (the sampler is seeded by (seed, epoch) only)."""
    sampler = trainer.train_sampler
    if sampler is None:
        return list(range(len(trainer.train_dataloader.dataset)))
    sampler.set_epoch(trainer.start_epoch)
    return [int(i) for i in iter(sampler)]


def _fetch_batch(trainer, idx: List[int], step: int, keep: Optional[int] = None):
    """This rank's samples of the epoch's ``step``-th batch, optionally only its first ``keep``. H keeps 1:
    two samples plus the probe's vectors overflow a 40 GB A100 (G0 7854392; prereg amendment 1)."""
    bs = int(trainer.params.batch_size)
    ids = idx[(step - 1) * bs: step * bs][:keep]
    ds = trainer.train_dataloader.dataset
    data = torch.utils.data.default_collate([ds[i] for i in ids])
    return [x.to(trainer.device) for x in data], ids


def _make_grad_fn(trainer, params, gdata):
    # The last loss lives in a holder dict, not on grad_fn itself. A function that names itself in its own body
    # is a reference cycle, which refcounting never frees, so it kept this batch's GPU tensors alive into training
    # (G0 7854478 ran out of memory at e24 step 11).
    holder = {"loss": float("nan")}

    def grad_fn():
        trainer.model_train.zero_grad(set_to_none=True)
        inp, tar = trainer.preprocessor.cache_unpredicted_features(*gdata)
        inp = trainer.preprocessor.flatten_history(inp)
        tar = trainer.preprocessor.flatten_history(tar)
        with torch.amp.autocast(device_type="cuda", enabled=trainer.amp_enabled, dtype=trainer.amp_dtype):
            pred = trainer.model_train(inp)
            loss = trainer.loss_obj(pred, tar, inp=inp)
        loss.backward()
        holder["loss"] = float(loss.detach())
        return [_rv(p.grad) for p in params]

    grad_fn.holder = holder
    return grad_fn


def parse_variants(spec: str):
    """'full;z3low_off=-Z3_l13,Z3_l14;ps_only=+PS' -> [(name, op, channels)]: op '-' zeroes the listed channels'
    loss weights, '+' keeps only them, None (a bare name) leaves the weights alone."""
    out = []
    for item in [x.strip() for x in (spec or "").split(";") if x.strip()]:
        if "=" not in item:
            out.append((item, None, []))
            continue
        name, rhs = item.split("=", 1)
        op, chans = rhs[:1], [c.strip() for c in rhs[1:].split(",") if c.strip()]
        if op not in ("+", "-") or not chans:
            raise ValueError("bad loss variant %r (want name=-ch,ch or name=+ch,ch)" % item)
        out.append((name.strip(), op, chans))
    return out


def variant_weights(orig: torch.Tensor, names: Sequence[str], op, chans) -> torch.Tensor:
    """The channel-weight tensor of one loss variant (last dim = channels, in ``names`` order); orig untouched."""
    w = orig.clone()
    if op is None:
        return w
    idx = [list(names).index(c) for c in chans]
    if op == "-":
        w[..., idx] = 0
    else:
        keep = torch.zeros_like(w)
        keep[..., idx] = 1
        w = w * keep
    return w


def _noise_floor(gfn):
    g1 = [x.detach().clone() for x in gfn()]
    loss0 = gfn.holder["loss"]
    g2 = gfn()
    gnorm = _norm(g2)
    for a, b in zip(g1, g2):
        a.sub_(b)
    return loss0, gnorm, _norm(g1)


def _measure(gfn, params, theta0, DD, n_el, noise, rms0, iters, seed):
    """lambda_max of D H D (DD given) or of H (DD None), by power iteration, with the validity numbers."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    u = [torch.randn(t.shape, generator=gen, dtype=t.dtype).to(t.device) for t in theta0]
    rms = rms0
    while True:   # raise the perturbation until the difference clears the noise floor
        cur = {"rms": rms}

        def hvp(w, _cur=cur):
            h = _cur["rms"] * math.sqrt(n_el) / max(_norm(w), 1e-30)
            return fd_hvp(gfn, params, theta0, w, h)

        w0 = u if DD is None else [d * x for d, x in zip(DD, u)]
        h0 = rms * math.sqrt(n_el) / max(_norm(w0), 1e-30)
        hw = hvp(w0)
        snr = (2.0 * h0 * _norm(hw) / noise) if noise > 0 else float("inf")
        del hw, w0
        if snr >= H_SNR_TARGET or rms >= H_RMS_MAX:
            break
        rms *= 10.0
    lams, u = power_iteration(hvp, DD, u, iters)
    lam = lams[-1]
    tail = lams[-3:]
    conv = (max(tail) - min(tail)) / max(abs(lam), 1e-30) if len(tail) == 3 else float("inf")
    cur["rms"] = rms * 10.0
    lam10 = rayleigh(hvp, DD, u)
    cur["rms"] = rms
    lin = lam10 / lam if lam != 0 else float("nan")
    valid = (snr >= 10.0) and (0.7 <= lin <= 1.3) and (conv <= 0.10)
    del u
    return {"lambda": lam, "history": lams, "rms": rms, "snr": snr, "linearity": lin, "conv": conv,
            "valid": bool(valid)}


def run_sharpness(trainer, steps: Sequence[int], iters: int, rms0: float, eta_ref: float, out_dir: str,
                  variants=None) -> dict:
    """Probe H. With ``variants`` (addendum 1, probe HZ) only the preconditioned operator is measured, once per
    loss variant, all with the same Adam preconditioner; the loss's channel weights are restored exactly."""
    rank, _ = _world()
    t0 = time.time()
    mem0 = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    trainer._set_train()
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    D = adam_sqrt_inv_preconditioner(trainer.optimizer, params)
    theta0 = [_rv(p.data).detach().clone() for p in params]
    n_el = sum(t.numel() for t in theta0)
    g0 = trainer.optimizer.param_groups[0]
    eta, beta1 = float(g0["lr"]), float(g0["betas"][0])
    adam_thr = (2.0 + 2.0 * beta1) / (1.0 - beta1)
    idx = _epoch_indices(trainer)
    res = {"arm": os.environ.get("BPRIME_PROBE_ARM", "?"), "eta": eta, "eta_ref": eta_ref, "beta1": beta1,
           "adam_threshold": adam_thr, "n_elements": n_el, "iters": iters, "batches": [],
           "variants_spec": [list(v[:2]) + [v[2]] for v in (variants or [])],
           "samples_per_rank": int(os.environ.get("BPRIME_PROBE_H_SAMPLES_PER_RANK", "1"))}
    cw = trainer.loss_obj.channel_weights
    orig_w = cw.detach().clone()
    names = list(trainer.params.channel_names)
    for s in steps:
        gdata, ids = _fetch_batch(trainer, idx, s, keep=int(os.environ.get("BPRIME_PROBE_H_SAMPLES_PER_RANK", "1")))
        gfn = _make_grad_fn(trainer, params, gdata)
        loss0, gnorm, noise = _noise_floor(gfn)
        brec = {"step": s, "ids_rank": ids, "loss": loss0, "gnorm": gnorm, "noise": noise}
        if variants:
            brec["variants"] = {}
            for vi, (vname, op, chans) in enumerate(variants):
                vw = variant_weights(orig_w, names, op, chans)
                with torch.no_grad():
                    cw.copy_(vw)
                try:
                    vloss, vgnorm, vnoise = _noise_floor(gfn)
                    k = _measure(gfn, params, theta0, D, n_el, vnoise, rms0, iters, seed=1000 + 7 * s + 2 + vi)
                finally:
                    with torch.no_grad():
                        cw.copy_(orig_w)
                k.update(loss=vloss, gnorm=vgnorm, noise=vnoise, weight_sum=float(vw.sum()),
                         eta_lambda=eta * k["lambda"], eta_ref_lambda=eta_ref * k["lambda"])
                brec["variants"][vname] = k
                if rank == 0:
                    print("BPRIME_PROBE_H arm=%s step=%d kind=pre:%s lambda=%.6g eta_lambda=%.6g snr=%.3g lin=%.3f "
                          "conv=%.3f rms=%.1e weight_sum=%.4f valid=%s" % (
                              res["arm"], s, vname, k["lambda"], eta * k["lambda"], k["snr"], k["linearity"],
                              k["conv"], k["rms"], k["weight_sum"], k["valid"]), flush=True)
        else:
            for kind, DD in (("pre", D), ("plain", None)):
                k = _measure(gfn, params, theta0, DD, n_el, noise, rms0, iters,
                             seed=1000 + 7 * s + (0 if kind == "pre" else 1))
                if kind == "pre":
                    k.update(eta_lambda=eta * k["lambda"], eta_ref_lambda=eta_ref * k["lambda"])
                else:
                    k.update(two_over_eta=2.0 / eta, two_over_eta_ref=2.0 / eta_ref)
                brec[kind] = k
                if rank == 0:
                    print("BPRIME_PROBE_H arm=%s step=%d kind=%s lambda=%.6g eta_lambda=%.6g snr=%.3g lin=%.3f "
                          "conv=%.3f rms=%.1e valid=%s" % (res["arm"], s, kind, k["lambda"], eta * k["lambda"],
                                                         k["snr"], k["linearity"], k["conv"], k["rms"], k["valid"]),
                          flush=True)
        res["batches"].append(brec)
        del gdata, gfn
    # restore, bit-exact
    set_params(params, theta0)
    trainer.model_train.zero_grad(set_to_none=True)
    bad = max(float((_rv(p.data) - t).abs().max()) for p, t in zip(params, theta0))
    del theta0, D
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    mem1 = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    res["mem_allocated_before_after_mb"] = [mem0 / 2 ** 20, mem1 / 2 ** 20]
    if rank == 0:
        print("BPRIME_PROBE_MEM before_h_mb=%.0f after_h_mb=%.0f leak_mb=%.0f" % (
            mem0 / 2 ** 20, mem1 / 2 ** 20, (mem1 - mem0) / 2 ** 20), flush=True)
    if bad != 0.0:
        raise RuntimeError("ERROR BPRIME_PROBE_RESTORE max_abs_diff=%g" % bad)
    if not torch.equal(cw, orig_w):
        raise RuntimeError("ERROR BPRIME_PROBE_WEIGHTS_RESTORE")
    res["restore_max_abs_diff"] = bad
    res["seconds"] = time.time() - t0
    if rank == 0:
        with open(os.path.join(out_dir, "h_results.json"), "w") as f:
            json.dump(res, f, indent=1)
        print("BPRIME_PROBE_H_DONE arm=%s restore_exact=1 seconds=%.0f" % (res["arm"], res["seconds"]), flush=True)
    return res


def apply_h_only(trainer) -> None:
    """End the run after H: makani's loop is range(start_epoch, max_epochs), so this trains nothing."""
    trainer.params["max_epochs"] = int(trainer.start_epoch)
    rank, _ = _world()
    if rank == 0:
        print("BPRIME_PROBE_H_ONLY max_epochs=%d (no training)" % int(trainer.start_epoch), flush=True)

class StepRecorder:
    """Per-step R record on one rank; dumped to <dir>/r_rank<NN>.npz when training ends."""

    def __init__(self, trainer, out_dir: str, guard: GuardState):
        self.trainer = trainer
        self.out_dir = out_dir
        self.guard = guard
        self.rank, _ = _world()
        self.base_iters = int(trainer.iters)
        self.bs = int(trainer.params.batch_size)
        self.idx = _epoch_indices(trainer)
        self.step, self.lr, self.loss, self.gnorm, self.skipped, self.ids, self.terms = [], [], [], [], [], [], []

    def _cur_step(self) -> int:
        return int(self.trainer.iters) - self.base_iters

    def loss_hook(self, module, args, kwargs, output):
        if not (module.training and torch.is_grad_enabled() and "inp" in kwargs):
            return
        pred, tar = args[0], args[1]
        with torch.no_grad():
            terms = module.loss_fn[0](pred.detach(), tar.detach(), None)
        s = self._cur_step()
        self.step.append(s)
        self.lr.append(float(self.trainer.optimizer.param_groups[0]["lr"]))
        self.loss.append(float(output.detach()))
        self.gnorm.append(float("nan"))
        self.skipped.append(0)
        self.ids.append(self.idx[(s - 1) * self.bs: s * self.bs] if s >= 1 else [-1] * self.bs)
        self.terms.append(terms.float().cpu().numpy())

    def on_gnorm(self, n: float) -> None:
        self.guard.last_gnorm = n
        if self.gnorm:
            self.gnorm[-1] = n

    def on_skip(self, n: float) -> None:
        if self.skipped:
            self.skipped[-1] = 1
        s = self.step[-1] if self.step else -1
        np.savez(os.path.join(self.out_dir, "event_rank%02d_step%05d.npz" % (self.rank, s)),
                 step=s, gnorm=n, loss=self.loss[-1] if self.loss else np.nan,
                 ids=np.asarray(self.ids[-1] if self.ids else []), terms=self.terms[-1] if self.terms else np.zeros(0))
        if self.rank == 0:
            print("BPRIME_PROBE_SKIP step=%d gnorm=%.6g rank0_loss=%.6g" % (s, n, self.loss[-1] if self.loss else float("nan")),
                  flush=True)

    def dump(self) -> None:
        path = os.path.join(self.out_dir, "r_rank%02d.npz" % self.rank)
        np.savez_compressed(path, step=np.asarray(self.step), lr=np.asarray(self.lr), loss=np.asarray(self.loss),
                            gnorm=np.asarray(self.gnorm), skipped=np.asarray(self.skipped),
                            ids=np.asarray(self.ids, dtype=np.int64),
                            terms=np.stack(self.terms) if self.terms else np.zeros((0,)))
        if self.rank == 0:
            print("BPRIME_PROBE_R_DONE steps=%d skipped=%d max_gnorm=%.6g" % (
                len(self.step), self.guard.n_skipped,
                max([g for g in self.gnorm if math.isfinite(g)] or [float("nan")])), flush=True)


def install(trainer) -> None:
    out_dir = os.environ.get(ENV_DIR)
    if not out_dir:
        return
    rank, world = _world()
    os.makedirs(out_dir, exist_ok=True)
    tau = float(os.environ.get("BPRIME_PROBE_TAU", "100"))
    steps_env = os.environ.get("BPRIME_PROBE_H_STEPS", "1,447")
    h_steps = [int(s) for s in steps_env.split(",") if s.strip()]
    iters = int(os.environ.get("BPRIME_PROBE_H_ITERS", "20"))
    rms0 = float(os.environ.get("BPRIME_PROBE_H_RMS", "1e-5"))
    eta_ref = float(os.environ.get("BPRIME_PROBE_ETA_REF", "1.3306e-5"))
    if rank == 0:
        meta = {"arm": os.environ.get("BPRIME_PROBE_ARM", "?"), "tau": tau, "h_steps": h_steps, "h_iters": iters,
                "h_rms0": rms0, "eta_ref": eta_ref, "world": world, "iters_at_start": int(trainer.iters),
                "start_epoch": int(trainer.start_epoch), "lr_at_start": float(trainer.optimizer.param_groups[0]["lr"]),
                "local_batch": int(trainer.params.batch_size), "channel_names": list(trainer.params.channel_names),
                "n_future": int(trainer.params.n_future)}
        with open(os.path.join(out_dir, "probe_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print("BPRIME_PROBE_INSTALL arm=%s world=%d start_epoch=%d iters=%d lr=%.6g tau=%g h_steps=%s" % (
            meta["arm"], world, meta["start_epoch"], meta["iters_at_start"], meta["lr_at_start"], tau, h_steps), flush=True)

    variants = parse_variants(os.environ.get("BPRIME_PROBE_H_VARIANTS", ""))
    if h_steps:
        run_sharpness(trainer, h_steps, iters, rms0, eta_ref, out_dir, variants=variants)
    if os.environ.get("BPRIME_PROBE_H_ONLY", "0") == "1":
        apply_h_only(trainer)
        return

    guard = GuardState(tau)
    rec = StepRecorder(trainer, out_dir, guard)
    trainer.loss_obj.register_forward_hook(rec.loss_hook, with_kwargs=True)

    import makani.utils.training.deterministic_trainer as dt
    orig_clip = dt.clip_grads

    def clip_grads(model, max_grad_norm, *a, **k):
        n = orig_clip(model, max_grad_norm, *a, **k)
        rec.on_gnorm(float(n))
        return n

    dt.clip_grads = clip_grads
    trainer.optimizer.step = make_guarded_step(trainer.optimizer.step, guard, on_skip=rec.on_skip)

    orig_train = trainer.train

    def train(*a, **k):
        try:
            return orig_train(*a, **k)
        finally:
            rec.dump()

    trainer.train = train
