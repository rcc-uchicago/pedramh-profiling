"""PlasimTrainer + monkey-patch installer for the PlaSim → Makani contract.

Wires three pieces into stock Makani **without editing core**:

1. ``_install_plasim_patches()`` — rebinds four module attributes:
     - ``makani.models.model_registry.SingleStepWrapper`` → ``PlasimSingleStepWrapper``
     - ``makani.models.model_registry.MultiStepWrapper``  → ``PlasimMultiStepWrapper``
     - ``makani.utils.training.deterministic_trainer.get_dataloader`` → ``_plasim_get_dataloader``
     - ``makani.utils.training.deterministic_trainer.sync_params`` → ``_serialized_sync_params``
       (multi-node model-parallel setup deadlock/IMA; see the function's docstring)

   These are ``from X import Y`` module-scope bindings in their importers,
   which are mutable Python module attributes. Rebinding takes effect on
   subsequent accesses. The integration test guards against any upstream
   import-form change.

2. ``_plasim_get_dataloader(params, files_pattern, device, mode)`` —
   constructs a :class:`~sfno_training.data.PlasimForcingDataset`,
   wraps it in a torch ``DataLoader`` (with optional ``DistributedSampler``),
   attaches the stock-compat attrs (``lat_lon``, ``get_output_normalization``,
   ``get_input_normalization``) and returns ``(dataloader, dataset, sampler)``.
   Hard-fails on ``mode == "inference"`` — inference is out of scope until
   the follow-up ``src/sfno_inference/`` PR ships.

3. ``PlasimTrainer(Trainer)`` — calls ``_install_plasim_patches()`` BEFORE
   ``super().__init__()``. Overrides ``_set_data_shapes`` to override
   ``params.N_in_channels = 58`` after stock population, with hard
   asserts on every aux-feature flag that would inject extra channels.

See docs/sfno_training_implementation_plan.md §6 for the full spec.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import inspect
import os
import time
import types
from collections import OrderedDict
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

# Import installs the Python 3.12 timedelta shim before any MultifilesDataset
# instantiation reads /timestamp.
from sfno_training import compat  # noqa: F401  side-effect: shim install

from sfno_training.data import PlasimForcingDataset
from sfno_training.models import PlasimMultiStepWrapper, PlasimSingleStepWrapper
from sfno_training.trainer.ema import EMAModel
from sfno_training.trainer import wandb_diagnostics

from makani.models import model_registry
from makani.utils import comm
from makani.utils.dataloader import init_distributed_io
from makani.utils.dataloaders.data_helpers import get_climatology, get_data_normalization
from makani.utils.driver import Driver
from makani.utils.metric import MetricsHandler
from makani.utils.training import deterministic_trainer
from makani.utils.training import ensemble_trainer
from makani.utils.training.deterministic_trainer import Trainer
from makani.utils.training.ensemble_trainer import EnsembleTrainer

logger = logging.getLogger("sfno_training.trainer")

# makani main's trainers pass dataloader_state= to save_checkpoint (4693db4); the pin's do not
_DRIVER_SAVE_TAKES_DATALOADER_STATE = (
    "dataloader_state" in inspect.signature(Driver.save_checkpoint).parameters
)


def _apply_seed(params) -> Optional[int]:
    """Opt-in config key ``seed`` (int, default unset): seed torch (CPU + every CUDA device), numpy and random before
    the model is built, so two runs start from the same weights. makani seeds nothing (its model init is unseeded),
    which made the step A/B calibration's runs start apart (7900799: F = 1.403 at step 0). Unset touches no RNG."""
    seed = params.get("seed", None) if params is not None else None
    if seed is None:
        return None
    import random

    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    logger.info("seed=%d: torch, numpy and random seeded before the model build", seed)
    return seed


def _resolve_z3_hypso_training(params) -> Optional[list]:
    """Opt-in config key ``z3_hypso_levels`` in TRAINING: the preprocessor's Z3HypsoFix replaces Z3 at those levels
    with the hydrostatic value from the predicted T at every step of the training rollout, through the same
    ``history_denormalize(target=True)`` slot the trained-in dry-air fix uses (makani ``MultiStepWrapper._forward_train``).
    The fix needs ``z3_hypso_lev_hpa``; ``climate_rollout.py`` sets it from the pack's level table at inference, and
    this does the same from the training pack, before the model (and so the preprocessor) is built. Unset: no-op.
    DIAGNOSTIC ARM ONLY (it changes what the model computes): retrain/e-z3diag, HANDOFF_2026-11-30 §5d."""
    levels = params.get("z3_hypso_levels", None) if params is not None else None
    if not levels:
        return None
    if params.get("z3_hypso_lev_hpa", None) is None:
        from pathlib import Path

        from sfno_training.models.z3_hypso_fix import pack_level_hpa

        tdp = params.get("train_data_path")
        pack = Path(tdp[0] if isinstance(tdp, (list, tuple)) else tdp).parent
        params["z3_hypso_lev_hpa"] = pack_level_hpa(pack)
    logger.info("z3_hypso_levels=%s in training: Z3 replaced by D1(T) at every training step (lev_hpa from the pack)",
                list(levels))
    return list(levels)


def _apply_loss_zero_channels(loss_obj, params) -> Optional[list]:
    """Opt-in config key ``loss_zero_channels`` (channel names): give those channels loss weight 0 and leave every
    other channel's weight exactly as it was. Only for a single loss term with constant weights (1/N each, makani
    ``_compute_channel_weighting_helper``), so the other channels keep 1/N and the loss scale does not change. Used to
    make hook-replaced channels purely diagnostic. Unset: no-op, the buffer is untouched."""
    names = params.get("loss_zero_channels", None) if params is not None else None
    if not names:
        return None
    chn = list(params.channel_names)
    cw = loss_obj.channel_weights
    if len(getattr(loss_obj, "loss_fn", ())) > 1:
        return _apply_loss_zero_channels_per_term(loss_obj, names, chn)
    if cw.dim() != 2 or cw.shape[0] != 1 or cw.shape[1] != len(chn):
        raise ValueError(f"LOSS_ZERO_CHANNELS: channel_weights {tuple(cw.shape)} is not one loss term over "
                         f"{len(chn)} channels")
    if not torch.equal(cw[0], torch.full_like(cw[0], cw[0, 0].item())):
        raise ValueError("LOSS_ZERO_CHANNELS: needs constant channel weights; refusing to zero within another scheme")
    missing = [n for n in names if n not in chn]
    if missing:
        raise ValueError(f"LOSS_ZERO_CHANNELS: {missing} not in channel_names")
    idx = [chn.index(n) for n in names]
    with torch.no_grad():
        cw[0, idx] = 0.0
    logger.info("loss_zero_channels=%s: loss weight 0; the other %d channels keep %.8g", list(names),
                len(chn) - len(idx), float(cw[0, [i for i in range(len(chn)) if i not in idx][0]]))
    return idx


def _loss_term_widths(loss_obj) -> list:
    """Width of each loss term's block in ``loss_obj.channel_weights`` (makani loss.py concatenates one block per
    term, ``loss_fn.n_channels`` wide). Raises if the blocks do not add up to the buffer."""
    widths = [int(lfn.n_channels) for lfn in loss_obj.loss_fn]
    if sum(widths) != loss_obj.channel_weights.shape[-1]:
        raise ValueError(f"LOSS_TERMS: term widths {widths} do not add up to channel_weights "
                         f"{tuple(loss_obj.channel_weights.shape)}")
    return widths


def _apply_loss_zero_channels_per_term(loss_obj, names, chn) -> list:
    """``loss_zero_channels`` for several loss terms (e.g. ensemble_crps + ensemble_spectral_crps): zero those channels
    in EVERY term's block, each block keeping its own constant weight for the other channels. Same rules as the one-term
    case: every term spans exactly ``channel_names`` and has constant weights, else refuse. Before this path existed a
    multi-term loss here was refused, so nothing that ran before changes."""
    _patch_spectral_loss_n_channels()   # the widths below read n_channels
    cw = loss_obj.channel_weights
    if cw.dim() != 2 or cw.shape[0] != 1:
        raise ValueError(f"LOSS_ZERO_CHANNELS: channel_weights {tuple(cw.shape)} is not one row")
    for k, lfn in enumerate(loss_obj.loss_fn):
        if list(getattr(lfn, "channel_names", [])) != chn or int(lfn.n_channels) != len(chn):
            raise ValueError(f"LOSS_ZERO_CHANNELS: loss term {k} ({type(lfn).__name__}) does not span channel_names "
                             "one weight per channel")
    missing = [n for n in names if n not in chn]
    if missing:
        raise ValueError(f"LOSS_ZERO_CHANNELS: {missing} not in channel_names")
    idx = [chn.index(n) for n in names]
    widths = _loss_term_widths(loss_obj)
    with torch.no_grad():
        offset = 0
        for k, width in enumerate(widths):
            block = cw[0, offset:offset + width]
            if not torch.equal(block, torch.full_like(block, block[0].item())):
                raise ValueError(f"LOSS_ZERO_CHANNELS: loss term {k} needs constant channel weights; refusing to zero "
                                 "within another scheme")
            block[idx] = 0.0
            offset += width
    logger.info("loss_zero_channels=%s: loss weight 0 in each of %d loss terms; the other %d channels keep their "
                "term's weight", list(names), len(widths), len(chn) - len(idx))
    return idx


def _realign_multistep_loss_terms(loss_obj, losses_cfg) -> Optional[list]:
    """Make a multi-term multistep loss weight each term's values by that term's own weights. Returns the per-term
    scale factors it moved out of the weight buffer, or ``None`` when nothing needed changing.

    makani ``LossHandler.forward`` (loss.py) concatenates the term outputs term-major,
    ``[term0 step0..stepN | term1 step0..stepN]``, but tiles the channel weights step-major,
    ``torch.tile(channel_weights, (1, n_future + 1))`` = ``[term0 term1 | term0 term1 | ...]``, and repeats the multistep
    weight per ``sum(term widths)``. With ``n_future`` 4 and the recipe's ``relative_weight`` on the spectral term,
    term 0's steps 1 and 3 would get the spectral weight and term 1's steps 0, 2 and 4 the grid weight.

    The layouts agree when every term's block is the same, so: each block is divided by its term's ``relative_weight``
    (loss.py multiplies it in last), the results must agree (to 1e-6; else refuse), every block is set to term 0's base
    block, and a forward hook multiplies each term's output by its ``relative_weight``. The loss is then
    ``sum_t r_t sum_s sum_c w[c] m[s] L_t[s, c]``, what the yaml says. Per-channel weights that differ between terms or a
    non-uniform multistep weight cannot be fixed this way and are refused."""
    lfns = list(getattr(loss_obj, "loss_fn", ()))
    if len(lfns) < 2 or int(loss_obj.n_future) == 0:
        return None
    if len(losses_cfg) != len(lfns):
        raise ValueError(f"LOSS_TERMS: {len(losses_cfg)} configured losses but {len(lfns)} loss terms")
    msw = loss_obj.multistep_weight
    if not torch.equal(msw, torch.full_like(msw, msw.flatten()[0].item())):
        raise ValueError("LOSS_TERM_WEIGHTS_MISALIGNED: with several loss terms makani repeats the multistep weight per "
                         "sum(term widths), not per term; use multistep weight_type constant")
    widths = _loss_term_widths(loss_obj)
    if len(set(widths)) != 1:
        raise ValueError(f"LOSS_TERM_WEIGHTS_MISALIGNED: loss terms of different widths {widths}")
    rel = [float(cfg.get("relative_weight", 1.0)) for cfg in losses_cfg]
    if any(r <= 0.0 for r in rel):
        raise ValueError(f"LOSS_TERM_WEIGHTS_MISALIGNED: relative_weight must be > 0, got {rel}")
    cw = loss_obj.channel_weights
    blocks = torch.split(cw[0], widths)
    base = blocks[0] / rel[0]
    for k, (block, r) in enumerate(zip(blocks, rel)):
        if not torch.allclose(block / r, base, rtol=1e-6, atol=0.0):
            raise ValueError(f"LOSS_TERM_WEIGHTS_MISALIGNED: loss term {k}'s channel weights are not term 0's times "
                             "its relative_weight; makani's multistep tiling cannot weight them per term")
    with torch.no_grad():
        for k in range(len(widths)):
            cw[0, k * widths[0]:(k + 1) * widths[0]] = base
    for lfn, r in zip(lfns, rel):
        if r != 1.0:
            lfn.register_forward_hook(lambda _m, _a, out, _r=r: out * _r)
    logger.info("LOSS_TERMS_REALIGNED terms=%d relative_weights=%s: one weight block per term, relative weight applied "
                "to each term's output (makani tiles the weights step-major)", len(lfns), rel)
    return rel


def _patch_spectral_loss_n_channels() -> bool:
    """makani c9704308 ``SpectralBaseLoss.n_channels`` returns ``len(self.n_channels)`` (base_loss.py), which recurses
    forever. ``LossHandler.forward`` reads it on every call with ``n_future > 0``, so ``ensemble_spectral_crps`` dies with
    a RecursionError on the first multistep step. Rebind it to one value per channel (what ``SpectralCRPSLoss`` returns,
    ``(B, C)``), only if the installed source still has the bug. Returns whether it patched."""
    from makani.utils.losses import base_loss

    cls = base_loss.SpectralBaseLoss
    prop = cls.__dict__.get("n_channels")
    if not isinstance(prop, property):
        return False
    try:
        src = inspect.getsource(prop.fget)
    except (OSError, TypeError):
        return False
    if "len(self.n_channels)" not in src:
        return False
    cls.n_channels = property(lambda self: len(self.channel_names))
    logger.info("SPECTRAL_LOSS_N_CHANNELS_PATCHED: makani SpectralBaseLoss.n_channels -> len(channel_names)")
    return True


def _unwrap_model(model):
    """The module inside DDP / torch.compile wrappers."""
    while hasattr(model, "module") or hasattr(model, "_orig_mod"):
        model = getattr(model, "module", None) or getattr(model, "_orig_mod")
    return model


def _load_ensemble_warm_start(model, path: str, n_noise_chan: int, use_ema: bool = True) -> dict:
    """``warm_start_ensemble_from``: load a deterministic checkpoint's weights into the (ensemble) model.

    Reads ``model_state`` from the legacy checkpoint at ``path``; with ``use_ema`` and an ``ema_state`` in the file, the
    EMA shadow replaces each trainable parameter it covers (``models.warmstart.ema_model_state``, the substitution
    ``EMAModel.export_model_state`` makes). If the model has more input channels than the source (concatenated noise
    channels, ``n_noise_chan``), the input layers are widened with zero weights (``models.warmstart``
    ``expand_input_channels``, checked by its ``check_expansion``), so the model computes exactly the source model
    whatever the noise. Every shape must then match and every key be present; the only
    keys allowed to be missing are a learnable noise's own parameters (``preprocessor.input_noise.*``), which keep their
    init. Weights only: the caller's optimizer and scheduler stay fresh. Model parallelism is not supported."""
    if comm.get_size("model") > 1:
        raise NotImplementedError("WARM_START_ENSEMBLE: model parallelism is not supported; load with model size 1")
    fname = path.format(mp_rank=0) if "{mp_rank}" in path else path
    ckpt = torch.load(fname, map_location="cpu", weights_only=False)
    state = OrderedDict(ckpt["model_state"])
    for prefix in ("module.", "_orig_mod."):
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, prefix)
    from sfno_training.models.warmstart import check_expansion, ema_model_state, expand_input_channels

    ema_state = ckpt.get("ema_state") if use_ema else None
    if ema_state is not None:
        state = ema_model_state(state, ema_state)
    del ckpt

    target_model = _unwrap_model(model)
    target = target_model.state_dict()

    def _mismatched(sd):
        return [k for k in target if k in sd and tuple(sd[k].shape) != tuple(target[k].shape)]

    expanded = 0
    bad = _mismatched(state)
    if bad:
        if n_noise_chan <= 0:
            raise RuntimeError(f"WARM_START_ENSEMBLE: shapes differ for {bad[:4]} and the config adds no noise channels")
        source = state
        state = expand_input_channels(source, n_noise_chan)
        problems = check_expansion(source, state, n_noise_chan)
        if problems:
            raise RuntimeError(f"WARM_START_ENSEMBLE: expansion not exact: {problems[:4]}")
        expanded = n_noise_chan
        bad = _mismatched(state)
        if bad:
            raise RuntimeError(f"WARM_START_ENSEMBLE: after adding {n_noise_chan} input channels, shapes still differ "
                               f"for {[(k, tuple(state[k].shape), tuple(target[k].shape)) for k in bad[:4]]}")
    missing = [k for k in target if k not in state]
    unexpected = [k for k in state if k not in target]
    if unexpected or [k for k in missing if not k.startswith("preprocessor.input_noise.")]:
        raise RuntimeError(f"WARM_START_ENSEMBLE: missing keys {missing[:6]}, unexpected keys {unexpected[:6]}")
    with torch.no_grad():
        target_model.load_state_dict(state, strict=False)
    return {"path": fname, "ema": ema_state is not None, "expanded_input_channels": expanded,
            "n_tensors": len(state), "kept_init": missing}


# cuda_graphs: eager steps before the capture (cuFFT plans, cuBLAS handles and DDP's bucket rebuild happen on them).
_CUDA_GRAPH_EAGER_STEPS = 2


def _capture_train_graph(model_train, inp: torch.Tensor, capture_mode=None, capture_stream=None,
                         rank: int = 0, snapshot_path=None, scope=None, tar=None, loss_obj=None) -> tuple:
    """``cuda_graphs``: replace the forward of the module inside DDP with a CUDA-graphed forward + backward
    (``torch.cuda.make_graphed_callables``). The loss, DDP's gradient allreduce (single bucket, after backward, as
    eager), clipping, the optimizer and the EMA stay eager. Eval mode runs the original forward (makani checks the
    training flag per call). Returns the captured input shape; the caller refuses any other. ``capture_mode``
    (``cuda_graphs_capture_mode``, trainer/graph_capture.py) sets both captures' cudaStreamCaptureMode, and
    ``capture_stream="train"`` (``cuda_graphs_capture_stream``) captures both on the caller's current stream; ``None``
    is torch's own call. A failed capture prints the allocator's segment lines (and pickles its snapshot to
    ``snapshot_path``) before re-raising. ``scope="module_loss"`` (``cuda_graphs_scope``) graphs the forward AND
    ``loss_obj(pred, tar, inp=inp)`` as one ``(inp, tar) -> loss`` callable (graph_capture.GraphedStep), and makes the
    module's training call ``module(inp, tar)`` run it; ``None``/"module" graph the module alone, as before.

    The warm-up runs once on a side stream, then ``empty_cache`` returns its blocks, so the graph's private pool is
    not allocated on top of them. The warm-up's forward rewrites the preprocessor's forcing cache in place
    (``append_history``): the caller must re-cache the batch before the first replay."""
    from sfno_training.trainer import graph_capture

    module = model_train.module if isinstance(model_train, torch.nn.parallel.DistributedDataParallel) else model_train
    static_inp = inp.detach().clone()
    params = [p for p in module.parameters() if p.requires_grad]
    if graph_capture.check_scope(scope) == "module_loss":
        if tar is None or loss_obj is None:
            raise ValueError("cuda_graphs_scope module_loss needs tar and loss_obj")
        forward_fn = module.forward
        target = graph_capture.GraphedStep(module, forward_fn, loss_obj)
        sample = (static_inp, tar.detach().clone())
    else:
        target, sample = module, (static_inp,)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    # The warm-up runs exactly what will be captured, with host syncs made errors: a remaining capture blocker then
    # fails here with a Python stack naming it, not as an opaque "operation failed during capture" (7901154).
    sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.stream(side):
            out = target(*sample)
            torch.autograd.grad(out, params, grad_outputs=torch.ones_like(out))
    finally:
        torch.cuda.set_sync_debug_mode(sync_mode)
    torch.cuda.current_stream().wait_stream(side)
    del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    with graph_capture.capture_mode(capture_mode, capture_stream):
        try:
            torch.cuda.make_graphed_callables(target, sample, num_warmup_iters=0)
        except Exception:
            graph_capture.report_failure(rank, snapshot_path)
            raise
    if target is not module:
        graph_capture.install_step_dispatch(module, target, forward_fn)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return tuple(static_inp.shape)


@contextlib.contextmanager
def _nvtx_detail(name: str, on: bool):
    """An NVTX range named ``name`` if ``on``, else nothing (``nvtx_detail``, PlasimTrainer._train_one_epoch_fast)."""
    if not on:
        yield
        return
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


# ---------------------------------------------------------------------------
# Sample limits
# ---------------------------------------------------------------------------
def _sample_limit(params, mode: str) -> Optional[int]:
    if mode == "train":
        value = params.get("n_train_samples_per_epoch", params.get("n_train_samples", None))
    elif mode == "eval":
        value = params.get("n_eval_samples_per_epoch", params.get("n_eval_samples", None))
    else:
        value = None
    if value is None:
        return None
    value = int(value)
    return value if value > 0 else None


# ---------------------------------------------------------------------------
# Sampler factory (factored out for unit-testability — P1 §"Tests")
# ---------------------------------------------------------------------------
def _make_train_eval_sampler(
    loader_dataset,
    mode: str,
    num_replicas: int,
    rank: int,
    seed: int = 0,
) -> Optional[DistributedSampler]:
    """Construct the DistributedSampler for train/eval, or ``None`` for the
    single-rank fast path.

    ``drop_last=True`` is set explicitly so the sampler trims the tail to a
    multiple of ``num_replicas`` instead of padding-by-duplicating. The
    DataLoader's ``drop_last=True`` is then a no-op except on the genuine
    final partial batch — symmetric across both ends.

    ``seed`` is the shuffle seed. 0 is torch's own default, so every run without
    a config ``seed`` keeps the data order it always had.
    """
    if num_replicas <= 1:
        return None
    return DistributedSampler(
        loader_dataset,
        shuffle=(mode == "train"),
        num_replicas=num_replicas,
        rank=rank,
        drop_last=True,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Custom dataloader
# ---------------------------------------------------------------------------
def _plasim_channel_indices(params, n_state: int, n_target: int):
    """Pack-relative ``(in_channels, out_channels)`` for PlasimForcingDataset.

    Stock ``parse_dataset_metadata`` maps each ``params.channel_names`` entry to
    its index in the pack's ``coords.channel`` and stores that as
    ``params.out_channels`` -- the list the loss, the climatology and the model
    package already use to index the full-width normalization arrays. The
    dataset must read with the SAME list, or a channel subset (port F: drop two
    state channels without repacking) normalizes channel k with channel j's
    stats. For a full-width config the list is ``range(n_target)``, exactly the
    old behaviour.

    The dataset reads the diagnostic from ``/fields_diagnostic`` whole and drops
    the last ``out_channels`` entry when reading ``/fields_state``
    (plasim_forcing_dataset.py:320), so the diagnostic must be the pack's LAST
    channel and the last entry of ``channel_names``. Asserted, not assumed.
    """
    out_channels = params.get("out_channels", None)
    if out_channels is None:
        return list(range(n_state)), list(range(n_target))
    out_channels = [int(c) for c in out_channels]
    if len(out_channels) != n_target:
        raise ValueError(
            f"CHANNEL_SUBSET_MISMATCH: len(channel_names)={len(out_channels)} but "
            f"n_state_channels + n_diagnostic_channels = {n_target}"
        )
    n_data = len(params.get("data_channel_names", None) or range(max(out_channels) + 1))
    n_diag = n_target - n_state
    if out_channels[n_state:] != list(range(n_data - n_diag, n_data)):
        raise ValueError(
            f"CHANNEL_SUBSET_MISMATCH: the diagnostic must be the last entry of "
            f"channel_names and the pack's last channel; got out_channels[{n_state}:]="
            f"{out_channels[n_state:]} for a {n_data}-channel pack"
        )
    if out_channels != list(range(n_target)):
        dropped = sorted(set(range(n_data)) - set(out_channels))
        logger.info(
            "CHANNEL_SUBSET in=%d out=%d of a %d-channel pack; dropped pack idx %s",
            n_state, n_target, n_data, dropped,
        )
    return out_channels[:n_state], out_channels


def _plasim_get_dataloader(params, files_pattern, device, mode: str = "train"):
    """Drop-in replacement for ``makani.utils.dataloader.get_dataloader``.

    Mirrors the stock multifiles branch but instantiates
    :class:`PlasimForcingDataset`, slices the 53-channel target stats into
    52-channel input stats, and reads forcing stats from
    ``params.forcing_global_means_path`` / ``forcing_global_stds_path``.

    Inference mode is rejected outright (plan §"Hard gate on full
    emulator rollout"): stock ``Inferencer._inference_indexlist`` has no
    slot for our 6 forcing channels and would silently produce
    physically-wrong predictions.
    """
    init_distributed_io(params)

    assert mode != "inference", (
        "PlaSim inference is out of scope until src/sfno_inference/ ships "
        "(see docs/sfno_training_implementation_plan.md §'Hard gate on full "
        "emulator rollout')."
    )

    bias, scale = get_data_normalization(params)
    forcing_bias = np.load(params.forcing_global_means_path).astype(np.float32)
    forcing_scale = np.load(params.forcing_global_stds_path).astype(np.float32)

    n_future = (
        params.get("valid_autoreg_steps") if (mode == "eval") else params.get("n_future", 0)
    )

    # NB: stock parse_dataset_metadata sets params.in_channels = params.out_channels =
    # list(range(53)) (the full 53-channel target space). PlasimForcingDataset reads
    # /fields_state (52 channels) via in_channels and (state ‖ diagnostic) (53 channels)
    # via out_channels — so we slice in_channels to the first n_state_channels.
    n_state = params.get("n_state_channels", 52)
    n_target = params.get("n_state_channels", 52) + params.get("n_diagnostic_channels", 1)
    in_channels, out_channels = _plasim_channel_indices(params, n_state, n_target)

    dataset = PlasimForcingDataset(
        location=files_pattern,
        dt=params.get("dt"),
        in_channels=in_channels,
        out_channels=out_channels,
        n_history=params.get("n_history", 0),
        n_future=n_future,
        diagnostic_dataset_path=params.get("diagnostic_h5_path", "fields_diagnostic"),
        forcing_dataset_path=params.get("forcing_h5_path", "forcing"),
        n_forcing_channels=params.get("n_forcing_channels", 6),
        forcing_bias=forcing_bias,
        forcing_scale=forcing_scale,
        add_zenith=params.get("add_zenith", False),
        data_grid_type=params.get("data_grid_type", "equiangular"),
        model_grid_type=params.get("model_grid_type", "equiangular"),
        bias=bias,
        scale=scale,
        crop_size=(params.get("crop_size_x", None), params.get("crop_size_y", None)),
        crop_anchor=(params.get("crop_anchor_x", 0), params.get("crop_anchor_y", 0)),
        subsampling_factor=params.get("subsampling_factor", 1),
        return_timestamp=False,
        return_target=True,
        relative_timestamp=True,
        file_suffix=params.get("dataset_file_suffix", "h5"),
        enable_s3=params.get("enable_s3", False),
        io_grid=params.get("io_grid", [1, 1, 1]),
        io_rank=params.get("io_rank", [0, 0, 0]),
        # Opt-in, train loader only: whole-frame state reads, channel pick in numpy (same values).
        state_slice_read=(mode == "train") and bool(params.get("loader_state_slice", False)),
    )

    if mode in ("train", "eval"):
        limit = _sample_limit(params, mode)
        loader_dataset = (
            Subset(dataset, range(min(limit, len(dataset)))) if limit is not None else dataset
        )
        sampler = _make_train_eval_sampler(
            loader_dataset,
            mode=mode,
            num_replicas=params.data_num_shards,
            rank=params.data_shard_id,
            seed=int(params.get("seed", None) or 0),
        )
        # Phase-1 P2 DataLoader knobs (default-on; both kwargs require
        # num_workers > 0, so guard the workerless path).
        # Opt-in, train loader only: config pin_memory False turns pinning off (unset: as before).
        pin = params.get("pin_memory", None) if mode == "train" else None
        loader_kwargs = dict(
            batch_size=int(params.batch_size),
            num_workers=params.num_data_workers,
            shuffle=((sampler is None) and (mode == "train")),
            sampler=sampler,
            drop_last=True,
            pin_memory=torch.cuda.is_available() if pin is None else (bool(pin) and torch.cuda.is_available()),
        )
        if params.num_data_workers > 0:
            loader_kwargs["persistent_workers"] = bool(
                params.get("persistent_workers", True)
            )
            loader_kwargs["prefetch_factor"] = int(params.get("prefetch_factor", 4))
        dataloader = DataLoader(loader_dataset, **loader_kwargs)
    else:
        sampler = None
        dataloader = types.SimpleNamespace()

    # Stock-compat attrs (Trainer reads these directly off the dataloader).
    dataloader.lat_lon = dataset.lat_lon
    dataloader.get_output_normalization = dataset.get_output_normalization
    dataloader.get_input_normalization = dataset.get_input_normalization

    # Opt-in: time the training loop's wait on the train loader (data/loader_timing.py); off returns it unchanged.
    if mode == "train":
        from sfno_training.data import loader_timing

        dataloader = loader_timing.maybe_wrap(params, dataloader, dataset)

    return dataloader, dataset, sampler


def _serialized_sync_params(model, mode="broadcast"):
    """``makani.mpu.helpers.sync_params`` with NO cross-communicator overlap.

    Stock ``sync_params`` interleaves per-parameter broadcasts across DIFFERENT
    process groups — ``data`` first, then each group in ``param.is_shared_mp``
    (helpers.py:82-90). With model parallelism off, every non-``data`` group is
    size 1 and it degenerates to a single-communicator storm, which is fine.
    With ``h/w > 1`` on MULTIPLE NODES the alternation deadlocks: NCCL forbids
    un-ordered concurrent collectives on different communicators, and the lazy
    per-communicator connection setup makes launch order rank-dependent.
    Measured on Polaris (2026-08-24, 4 nodes × 4 A100, h=2 w=2): IMA inside
    NCCL transport.cc with GDRDMA on (job 7554253), a watchdog-timeout hang on
    these very broadcasts with it off (7554367) — while the SAME config trains
    clean on one node (7554351), where every group is NVLink and nothing is
    lazy. Upstream knows something is off here: the call site carries
    ``# DEBUG: this also needs to be fixed in NCCL``
    (deterministic_trainer.py:142).

    Semantics are byte-identical to stock — same groups, same order, same
    roots, same complex-view handling; ``mode="mean"`` still delegates. The
    only delta is a ``torch.cuda.synchronize()`` after each broadcast, so no
    two communicators ever have kernels in flight at once. Setup-time only —
    the training step never runs through here.
    """
    if mode != "broadcast":
        from makani.mpu.helpers import sync_params as _stock_sync_params
        return _stock_sync_params(model, mode=mode)

    with torch.no_grad():
        for param in model.parameters():
            if not hasattr(param, "is_shared_mp"):
                param.is_shared_mp = ["model"]
            for group in ["data"] + list(param.is_shared_mp):
                if comm.get_size(group) < 2:
                    continue
                buf = (
                    torch.view_as_real(param).clone()
                    if param.is_complex()
                    else param.clone()
                )
                dist.broadcast(
                    buf, src=comm.get_root(group), group=comm.get_group(group)
                )
                torch.cuda.synchronize()
                param.copy_(
                    torch.view_as_complex(buf) if param.is_complex() else buf
                )
    if dist.is_initialized():
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Patch installer
# ---------------------------------------------------------------------------
_PATCHES_INSTALLED: bool = False


def _install_plasim_patches() -> None:
    """Rebind the Makani module attributes. Idempotent.

    ``ensemble_trainer`` is patched alongside ``deterministic_trainer`` because
    it performs the SAME module-scope imports —
    ``from makani.utils.dataloader import get_dataloader`` (:38) and
    ``from makani.mpu.helpers import sync_params`` (:50) — so a rebind on one
    module does nothing for the other. Missing this would give an ensemble run
    stock Makani's dataloader, which has no slot for our 7 forcing channels and
    would train on silently wrong inputs rather than failing.
    """
    global _PATCHES_INSTALLED
    if _PATCHES_INSTALLED:
        return

    model_registry.SingleStepWrapper = PlasimSingleStepWrapper
    model_registry.MultiStepWrapper = PlasimMultiStepWrapper
    deterministic_trainer.get_dataloader = _plasim_get_dataloader
    deterministic_trainer.sync_params = _serialized_sync_params
    ensemble_trainer.get_dataloader = _plasim_get_dataloader
    ensemble_trainer.sync_params = _serialized_sync_params
    # makani main compiles the loss terms by default; keep them eager (identity on the pin)
    for module in (deterministic_trainer, ensemble_trainer):
        module.LossHandler = compat.loss_handler_compile_off(module.LossHandler)

    _PATCHES_INSTALLED = True
    logger.info("installed PlaSim trainer patches (deterministic + ensemble)")


# ---------------------------------------------------------------------------
# Trainer subclass
# ---------------------------------------------------------------------------
class PlasimTrainer(Trainer):
    """Stock :class:`Trainer` with two delta points:

    1. ``__init__`` calls :func:`_install_plasim_patches` BEFORE
       ``super().__init__()`` so the wrapper-class lookup at model build
       time and the dataloader factory call both resolve to PlaSim
       implementations.

    2. ``_set_data_shapes`` overrides ``params.N_in_channels`` to the
       locked 58 (= 52 state + 6 forcing) after the stock population,
       and hard-asserts every aux-feature flag that would otherwise
       inject extra channels — anything else is a config-drift bug.
    """

    EXPECTED_N_IN_CHANNELS: int = 58

    def __init__(
        self,
        params=None,
        world_rank: int = 0,
        device: Optional[str] = None,
    ):
        # Order matters: patches must land BEFORE super().__init__ runs the
        # dataloader factory and constructs the model wrapper.
        _install_plasim_patches()

        # makani pin c970430 bug: utils/driver.py assigns `self.logger` ONLY when
        # log_to_screen is truthy (which makani disables on non-zero ranks), but
        # utils/training/deterministic_trainer.py then calls
        #   self.logger.info("No channels to visualize, skipping visualization.")
        # UNCONDITIONALLY whenever init_visualizer() returns None — which it does for
        # any config without visualization channels (e.g. our e3sm_smoke). Every
        # non-zero rank therefore dies inside super().__init__ with
        #   AttributeError: 'PlasimTrainer' object has no attribute 'logger'.
        # Guarantee the attribute on ALL ranks; driver re-assigns it on rank 0.
        self.logger = logging.getLogger()

        # Opt-in: the same initial weights run to run (``seed``; makani's init is unseeded). Before the model build.
        _apply_seed(params)

        # Opt-in: Z3HypsoFix inside the training rollout (z3_hypso_levels); its levels' pressures from the pack, before
        # the model (and its preprocessor) is built.
        z3_train_levels = _resolve_z3_hypso_training(params)

        # Opt-in: torch_harmonics' irfft without its per-call host sync (models/sync_free.py); the dry-air fix's
        # weight copy is cached by the preprocessor from the same key. Bitwise the stock forward.
        if params is not None and params.get("no_host_sync_fwd", False):
            from sfno_training.models import sync_free

            logger.info("no_host_sync_fwd: irfft mask cached in %s", ", ".join(sync_free.install()))

        # cuda_graphs: makani's torch.compile'd contractions break the capture (7901688); run them eagerly for the
        # whole run, so the eager warm-up steps and the replays use the same kernels (models/graph_safe.py).
        if params is not None and params.get("cuda_graphs", False):
            from sfno_training.models import graph_safe

            logger.info("cuda_graphs: makani contractions run eagerly: %s", ", ".join(graph_safe.install()))

        # cuda_graphs: build everything, DDP included, on a dedicated (non-default) stream. DDP holds the parameters'
        # AccumulateGrad nodes from construction, and each node keeps the stream it was made on; on the legacy default
        # stream they make a backward capture fail ("legacy stream depend on a capturing blocking stream", 7901127).
        # The fast epoch runs on the same stream. Same kernels, another stream.
        self._train_stream = None
        if params is not None and params.get("cuda_graphs", False) and torch.cuda.is_available():
            self._train_stream = torch.cuda.Stream()
            self._train_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._train_stream) if self._train_stream is not None else contextlib.nullcontext():
            super().__init__(params, world_rank, device)
        if self._train_stream is not None:
            torch.cuda.current_stream().wait_stream(self._train_stream)

        if world_rank == 0:
            self._record_loss_channel_weights()

        # Stock's MetricsHandler built ZERO handles on this dataset; rebuild it
        # on the dataset's own channel names. Must run after super().__init__
        # (which constructs the one being replaced) and before the first
        # validation.
        self._rebuild_metrics_for_dataset_channels()

        # Opt-in: hook-replaced channels made purely diagnostic (loss weight 0, the rest unchanged), and proof that the
        # training wrapper really carries the Z3 hook when z3_hypso_levels is set.
        _apply_loss_zero_channels(self.loss_obj, self.params)
        if z3_train_levels:
            wrapper = self.model
            while hasattr(wrapper, "module") or hasattr(wrapper, "_orig_mod"):
                wrapper = getattr(wrapper, "module", None) or getattr(wrapper, "_orig_mod")
            hook = getattr(getattr(wrapper, "preprocessor", None), "z3_hypso_fix", None)
            if hook is None or list(hook.levels) != sorted(z3_train_levels):
                raise RuntimeError(f"Z3_HYPSO_TRAIN: z3_hypso_levels={z3_train_levels} but the training wrapper's "
                                   f"preprocessor carries {getattr(hook, 'levels', None)}")
            logger.info("Z3_HYPSO_TRAIN_ACTIVE levels=%s lev_hpa=%s", list(hook.levels),
                        ",".join("%g" % x for x in self.params.get("z3_hypso_lev_hpa")))
        # Opt-in: proof that the training wrapper really masks the input_mask_channels (models/input_mask.py).
        mask_names = self.params.get("input_mask_channels", None) if self.params is not None else None
        if mask_names:
            wrapper = self.model
            while hasattr(wrapper, "module") or hasattr(wrapper, "_orig_mod"):
                wrapper = getattr(wrapper, "module", None) or getattr(wrapper, "_orig_mod")
            mask = getattr(getattr(wrapper, "preprocessor", None), "input_mask", None)
            if mask is None or sorted(mask.names) != sorted(set(mask_names)):
                raise RuntimeError(f"INPUT_MASK_TRAIN: input_mask_channels={list(mask_names)} but the training "
                                   f"wrapper's preprocessor masks {getattr(mask, 'names', None)}")
            logger.info("INPUT_MASK_ACTIVE channels=%s input_index=%s (time-mean fill; still predicted and scored)",
                        mask.names, mask.idx)

        # Pangu-parity per-iteration wandb diagnostics (metrics contract:
        # wandb_metrics_report.md / ai_rossby_finegrained_wandb_handoff.md).
        # log_to_wandb is already rank-0-gated by train_plasim, and every
        # bench/scaling render forces it False, so the profiling path never
        # executes this -- CLAUDE.md #10.
        if self.log_to_wandb:
            wandb_diagnostics.install(self)

        # ---- Warm-start load (plan: 2026-05-14_v11_clip_warmstart_continuation_plan §4.1) ----
        # Must run AFTER super().__init__ (so self.model exists with the
        # fresh-random init that the stock path produced because
        # params.pretrained=False) and BEFORE EMAModel(...) is constructed
        # below — so the EMA shadow seeds from the loaded weights, not
        # from random init. Explicit optimizer=None / scheduler=None /
        # counters=None bypasses the stock pretrained branch which would
        # restore them by default (driver.py:137,
        # deterministic_trainer.py:237). Resume takes precedence; the
        # `params.resuming` flag is the authority (set in
        # src/sfno_training/train_plasim.py:232-237).
        pretrained_ckpt = (
            self.params.get("pretrained_checkpoint_path")
            if self.params is not None
            else None
        )
        if (not self.params.resuming) and pretrained_ckpt:
            Driver.restore_from_checkpoint(
                checkpoint_path=str(pretrained_ckpt),
                model=self.model,
                loss=None,
                optimizer=None,
                scheduler=None,
                counters=None,
                checkpoint_mode="legacy",
                strict=True,
            )
            if getattr(self, "log_to_screen", False):
                logger.info(
                    "warm-start: loaded weights from %s, "
                    "optimizer/scheduler/counters NOT restored",
                    pretrained_ckpt,
                )

        # Opt-in ``warm_start_ensemble_from`` (unset: nothing runs): a deterministic checkpoint's weights, its EMA shadow
        # by default (``warm_start_ensemble_ema: false`` takes the raw weights), widened with zero-weight noise input
        # channels when the config concatenates noise. Same slot and rules as the warm start above: after the model
        # exists, before the EMA seeds from it, fresh optimizer and scheduler, skipped on resume.
        warm_ens = self.params.get("warm_start_ensemble_from", None) if self.params is not None else None
        if (not self.params.resuming) and warm_ens:
            if pretrained_ckpt or self.params.get("pretrained", False):
                raise ValueError("WARM_START_ENSEMBLE: set warm_start_ensemble_from OR pretrained_checkpoint_path, "
                                 "not both")
            info = _load_ensemble_warm_start(
                self.model, str(warm_ens), int(self.params.get("n_noise_chan", 0) or 0),
                use_ema=bool(self.params.get("warm_start_ensemble_ema", True)))
            if getattr(self, "log_to_screen", False):
                logger.info("WARM_START_ENSEMBLE_OK path=%s ema=%d expanded_input_channels=%d tensors=%d kept_init=%s; "
                            "optimizer/scheduler/counters fresh", info["path"], int(info["ema"]),
                            info["expanded_input_channels"], info["n_tensors"], info["kept_init"] or "none")

        # ---- EMA setup (plan §7.2(a)) ----
        ema_cfg = self.params.get("ema", {}) or {} if self.params is not None else {}
        self.ema_enabled = bool(ema_cfg.get("enabled", False))
        self.ema: Optional[EMAModel] = None
        self.best_ema_loss: float = float("inf")

        # Validate the EMA-period knob at init time so a misconfig surfaces
        # before the first epoch starts. period == 1 is the default and
        # reproduces pre-P4 behaviour.
        ema_validation_period = int(self.params.get("ema_validation_period", 1))
        assert ema_validation_period >= 1, (
            "ema_validation_period must be >= 1 "
            f"(got {ema_validation_period})"
        )
        self._ema_validation_period: int = ema_validation_period

        if self.ema_enabled:
            # Goal #7: legacy save AND legacy load only. Flexible save lacks
            # gather/scatter for EMA shadows, and flexible load leaves
            # per-rank EMA files unrecoverable for the current MP topology.
            flex_save = self.params.save_checkpoint == "flexible"
            flex_load = self.params.load_checkpoint == "flexible"
            if flex_save or flex_load:
                raise NotImplementedError(
                    "ema.enabled=True is currently scoped to legacy save AND load "
                    f"(got save_checkpoint={self.params.save_checkpoint!r}, "
                    f"load_checkpoint={self.params.load_checkpoint!r}). "
                    "Flexible-mode EMA support requires gather/scatter of EMA "
                    "shadows on save and a flex-aware EMA restore path; deferred "
                    "to a follow-up. Either switch both to 'legacy' or set "
                    "ema.enabled: false."
                )

            self.ema = EMAModel(
                self.model,
                decay=float(ema_cfg.get("decay", 0.999)),
                warmup=bool(ema_cfg.get("warmup", True)),
            )
            # Optimizer post-step hook: fires only on actual optimizer.step()
            # invocations, so GradScaler-skipped batches do not trigger an
            # EMA update (plan §3.3).
            self.optimizer.register_step_post_hook(
                lambda *_args, **_kwargs: self.ema.update(self.model)
            )
            # Tier-1 step (train_one_epoch below): the same EMA arithmetic, batched.
            self.ema.use_foreach = bool(self.params.get("fast_train_step", False))
            if self.log_to_screen:
                logger.info(
                    "EMA enabled: decay=%s, warmup=%s, shadowed_params=%d",
                    self.ema.decay_max,
                    self.ema.warmup,
                    len(self.ema._shadow),
                )
            # Resume: super().__init__ already loaded model_state and set
            # self.checkpoint_version_current; pull ema_* from the SAME version.
            self._maybe_restore_ema_state()

    # ---- Tier-1 training step (perf/train-step-tier1) ------------------------
    #
    # ``fast_train_step`` (config bool, default off) swaps makani's
    # ``Trainer.train_one_epoch`` for ``_train_one_epoch_fast``: the same loop,
    # the same arithmetic, minus the host stalls that leave the GPU idle:
    #   - the batch goes to the GPU with ``non_blocking=True`` (the loader pins
    #     memory; a blocking copy waits for every queued kernel first);
    #   - ``loss.item()`` / ``grad_norm.item()`` run only on print steps, not every
    #     step (each one waits for the whole forward/backward to finish);
    #   - the gradient-clip scaling is one ``_foreach_mul_`` per dtype group
    #     instead of one kernel per parameter (the norm itself is makani's,
    #     unchanged);
    #   - the EMA update is batched the same way (``EMAModel.use_foreach``).
    # Off, makani's loop runs untouched. ``param_hash`` (config bool) prints a
    # sha256 of the weights and EMA shadows after every epoch, on both paths, so a
    # job can show the two paths train bitwise identically. ``param_dump`` (config
    # path, default unset) also saves those tensors, so a job can measure HOW FAR two
    # runs differ when the base itself is not bitwise reproducible.
    # ``param_dump_steps`` ("0,1,5,...") instead saves them after those optimizer
    # steps, to ``<param_dump>.s<step>`` (step 0 = before the first step): after 100
    # steps two runs' weights are uncorrelated (7891026), so the gate needs a step
    # count where the runs still agree.
    # ``nvtx_detail`` (config bool, default off; fast path only) adds the NVTX ranges ``forward``, ``loss``,
    # ``backward`` and ``optimizer`` inside each ``train step N`` (idle attribution, perf_idle_2026-11-28 stage 1).
    # ``optimizer`` holds unscale, clipping, the step with its EMA hook, the scaler update and zero_grad. Host-side
    # markers only: the arithmetic is unchanged, and off emits nothing new.
    # ``cuda_graphs`` (config bool, default off; fast path only, fp32, no gradient accumulation) replays forward +
    # backward as one CUDA graph from step _CUDA_GRAPH_EAGER_STEPS + 1 on (``_capture_train_graph``): the same
    # kernels, launched without the Python between them (perf_idle_2026-11-28: 6.5% of the step idles in forward).
    # With it on, __init__ and the fast epoch run on a dedicated stream (see __init__ for why).
    def train_one_epoch(self, profiler=None):
        dump, dump_steps = self.params.get("param_dump", None), self.params.get("param_dump_steps", None)
        if dump and dump_steps and not getattr(self, "_step_dumps_installed", False):
            self._install_step_dumps(dump, dump_steps)
        if self.params.get("fast_train_step", False):
            out = self._train_one_epoch_fast(profiler)
        else:
            out = super().train_one_epoch(profiler)
        if self.params.get("param_hash", False):
            self._log_param_hash()
        if dump and not dump_steps:
            self._dump_params(dump)
        return out

    def _install_step_dumps(self, path, steps) -> None:
        """Dump after each listed optimizer step. The hook is registered after the EMA's (in __init__), so each dump
        holds that step's EMA update too."""
        wanted = {int(s) for s in str(steps).split(",") if s.strip()}
        self._step_dumps_installed, self._dump_count = True, 0
        if 0 in wanted:
            self._dump_params("%s.s%04d" % (path, 0))

        def _after_step(*_args, **_kwargs):
            self._dump_count += 1
            if self._dump_count in wanted:
                self._dump_params("%s.s%04d" % (path, self._dump_count))
        self.optimizer.register_step_post_hook(_after_step)

    def _dump_params(self, path) -> None:
        """Rank 0 saves the weights and EMA shadows (exact copies on the CPU, the dtype unchanged) to ``path``, in the
        same order ``_log_param_hash`` hashes them. Each epoch overwrites the file, so it holds the last epoch."""
        if comm.get_world_rank() != 0:
            return
        ema = getattr(self, "ema", None)
        out = {"epoch": self.epoch, "iters": self.iters,
               "model": {n: p.detach().cpu().clone() for n, p in self.model.named_parameters()},
               "ema": ({n: s.detach().cpu().clone() for n, s in ema._shadow.items()} if ema is not None else {})}
        torch.save(out, path)
        print(f"PARAM_DUMP epoch={self.epoch} iters={self.iters} path={path}", flush=True)

    def _log_param_hash(self) -> None:
        import hashlib

        if comm.get_world_rank() != 0:
            return
        h_model, h_ema = hashlib.sha256(), hashlib.sha256()
        for name, p in self.model.named_parameters():
            h_model.update(name.encode())
            h_model.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        ema = getattr(self, "ema", None)
        if ema is not None:
            for name, s in ema._shadow.items():
                h_ema.update(name.encode())
                h_ema.update(s.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        print(f"PARAM_HASH epoch={self.epoch} iters={self.iters} model={h_model.hexdigest()[:24]} "
              f"ema={h_ema.hexdigest()[:24] if ema is not None else 'none'}", flush=True)

    def _clip_grads_foreach(self, model, max_grad_norm):
        """makani ``clip_grads`` (training_helpers.py:100-115) with the per-parameter ``grad.mul_(clip_factor)`` loop
        as one ``_foreach_mul_`` per (dtype, device) group. The norm is makani's own function, unchanged."""
        from makani.utils.training import training_helpers

        with torch.no_grad():
            total_gnorm = training_helpers._compute_total_grad_norm(model, norm_type=2.0, verbose=False)
            clip_factor = max_grad_norm / (total_gnorm + 1e-6)
            clip_factor = torch.clamp(clip_factor, max=1.0)
            groups: dict = {}
            for param in model.parameters():
                if param.grad is None:
                    continue
                groups.setdefault((param.grad.dtype, param.grad.device), []).append(param.grad)
            for grads in groups.values():
                torch._foreach_mul_(grads, clip_factor)
        return total_gnorm

    def _train_one_epoch_fast(self, profiler=None):
        """The fast epoch (``_fast_epoch_body``); with ``cuda_graphs`` on CUDA, run on the trainer's dedicated stream
        (made in ``__init__``, or here for a trainer built without it), synced with the caller's stream both ways."""
        if not (self.params.get("cuda_graphs", False) and torch.cuda.is_available()):
            return PlasimTrainer._fast_epoch_body(self, profiler)
        stream = getattr(self, "_train_stream", None)
        if stream is None:
            stream = self._train_stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            out = PlasimTrainer._fast_epoch_body(self, profiler)
        torch.cuda.current_stream().wait_stream(stream)
        return out

    def _fast_epoch_body(self, profiler=None):
        """makani ``Trainer.train_one_epoch`` (deterministic_trainer.py:445-575), with the changes listed above. Every
        other line, including the NVTX range names (a cross-project contract), is the same."""
        from tqdm import tqdm
        from torch import amp

        self.epoch += 1
        total_data_bytes = 0
        self._set_train()

        accumulated_loss = torch.zeros((2), dtype=torch.float32, device=self.device, requires_grad=False)
        if self.max_grad_norm > 0.0:
            accumulated_grad_norm = torch.zeros((2), dtype=torch.float32, device=self.device, requires_grad=False)
        else:
            accumulated_grad_norm = None

        train_steps = 0
        train_start = time.perf_counter_ns()
        self.model_train.zero_grad(set_to_none=True)
        progress_bar = tqdm(self.train_dataloader, desc=f"Training progress epoch {self.epoch}", disable=not self.log_to_screen)
        print_every = int(self.params.print_timings_frequency or 0)
        detail = torch.cuda.is_available() and bool(self.params.get("nvtx_detail", False))
        graphs = bool(self.params.get("cuda_graphs", False))
        if graphs and (self.amp_enabled or self.gscaler.is_enabled() or self.params["gradient_accumulation_steps"] != 1):
            raise RuntimeError("cuda_graphs: needs fp32 (no AMP, no GradScaler) and gradient_accumulation_steps 1")
        if graphs and not self.params.get("no_host_sync_fwd", False):
            raise RuntimeError("cuda_graphs: needs no_host_sync_fwd (torch_harmonics fft.py:86 and mass_fix.py:107 "
                               "make host syncs that block the capture)")
        if graphs:
            from sfno_training.trainer import graph_capture

            capture_mode = graph_capture.check_mode(self.params.get("cuda_graphs_capture_mode", None) or None)
            capture_stream = graph_capture.check_stream(self.params.get("cuda_graphs_capture_stream", None) or None)
            scope = graph_capture.check_scope(self.params.get("cuda_graphs_scope", None) or None)
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            exp_dir = self.params.get("experiment_dir", None)
            snapshot_path = os.path.join(str(exp_dir), "cuda_graph_fail_r%d.pickle" % rank) if exp_dir else None
        # gc_step_control: the cyclic GC at the step boundary instead of mid-forward (trainer/gc_control.py);
        # off, wrap() returns progress_bar itself.
        from sfno_training.trainer.gc_control import StepGC

        sgc = StepGC(bool(self.params.get("gc_step_control", False)))
        for data in sgc.wrap(progress_bar):

            train_steps += 1
            self.iters += 1

            if torch.cuda.is_available():
                torch.cuda.nvtx.range_push(f"train step {train_steps}")
            if graphs and train_steps == _CUDA_GRAPH_EAGER_STEPS and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()    # CUDA_GRAPH_MEM pre_capture max_alloc = the last eager step's peak

            gdata = [x.to(self.device, non_blocking=True) for x in data]

            inp, tar = self.preprocessor.cache_unpredicted_features(*gdata)
            inp = self.preprocessor.flatten_history(inp)
            tar = self.preprocessor.flatten_history(tar)

            if graphs:
                shape = getattr(self, "_cuda_graph_shape", None)
                if shape is None and train_steps > _CUDA_GRAPH_EAGER_STEPS:
                    if not inp.is_cuda:
                        raise RuntimeError("cuda_graphs: needs CUDA tensors, got %s" % inp.device)
                    print(graph_capture.mem_line(rank, "pre_capture"), flush=True)   # max_alloc: since eager step 2
                    self._cuda_graph_shape = shape = _capture_train_graph(
                        self.model_train, inp, capture_mode, capture_stream, rank=rank, snapshot_path=snapshot_path,
                        scope=scope, tar=tar, loss_obj=self.loss_obj)
                    self._cuda_graph_scope = scope
                    print("CUDA_GRAPH_CAPTURED rank=%d" % rank, flush=True)    # every rank (the G2 readout counts them)
                    print(graph_capture.mem_line(rank, "post_capture"), flush=True)
                    self.preprocessor.cache_unpredicted_features(*gdata)    # the warm-up rewrote the forcing cache
                if shape is not None and tuple(inp.shape) != shape:
                    raise RuntimeError("CUDA_GRAPHS_SHAPE batch %s != captured %s" % (tuple(inp.shape), shape))

            total_data_bytes += inp.nbytes + tar.nbytes

            do_update = (train_steps % self.params["gradient_accumulation_steps"] == 0)
            loss_scaling_fact = 1.0
            if self.params["gradient_accumulation_steps"] > 1:
                loss_scaling_fact = 1.0 / np.float32(self.params["gradient_accumulation_steps"])

            with amp.autocast(device_type="cuda", enabled=self.amp_enabled, dtype=self.amp_dtype):
                if do_update and graphs and getattr(self, "_cuda_graph_scope", None) == "module_loss":
                    with _nvtx_detail("forward", detail):     # cuda_graphs_scope module_loss: forward + loss, one graph
                        loss = self.model_train(inp, tar)
                elif do_update:
                    with _nvtx_detail("forward", detail):
                        pred = self.model_train(inp)
                    with _nvtx_detail("loss", detail):
                        loss = self.loss_obj(pred, tar, inp=inp)
                else:
                    with self.model_train.no_sync():
                        with _nvtx_detail("forward", detail):
                            pred = self.model_train(inp)
                        with _nvtx_detail("loss", detail):
                            loss = self.loss_obj(pred, tar, inp=inp)
                with _nvtx_detail("loss", detail):
                    loss = loss * loss_scaling_fact

            with _nvtx_detail("backward", detail):
                self.gscaler.scale(loss).backward()

            accumulated_loss[0] += loss.detach().clone() * inp.shape[0]
            accumulated_loss[1] += inp.shape[0]

            print_step = (print_every > 0) and (self.iters % print_every == 0) and self.log_to_screen
            grad_norm = None
            if do_update:
                with _nvtx_detail("optimizer", detail):
                    if self.max_grad_norm > 0.0:
                        self.gscaler.unscale_(self.optimizer)
                        grad_norm = self._clip_grads_foreach(self.model_train, self.max_grad_norm)
                        accumulated_grad_norm[0] += grad_norm.detach()
                        accumulated_grad_norm[1] += 1.0

                    self.gscaler.step(self.optimizer)
                    self.gscaler.update()
                    self.model_train.zero_grad(set_to_none=True)

            if print_step:
                pbar_postfix = {"loss": loss.item()}
                if grad_norm is not None:
                    pbar_postfix["grad norm"] = grad_norm.item()
                running_train_time = time.perf_counter_ns() - train_start
                print("\n")
                print(f"Average step time after step {self.iters}: {running_train_time / float(train_steps) * 10**(-6):.1f} ms")
                print(
                    f"Average effective io rate after step {self.iters}: {total_data_bytes * float(comm.get_world_size()) / (float(running_train_time) * 10**(-9) * 1024. * 1024. * 1024.):.2f} GB/s"
                )
                print(f"Current loss {pbar_postfix['loss']}")
                if sgc.enabled:
                    print(sgc.summary())
                print("\n")
                progress_bar.set_postfix(**pbar_postfix)

            if (self.params.dump_weights_and_grads > 0) and ((self.iters - 1) % self.params.dump_weights_and_grads == 0):
                weights_and_grads_path = self.params["experiment_dir"]
                if self.log_to_screen:
                    self.logger.info(f"Dumping weights and gradients to {weights_and_grads_path}")
                self.dump_weights_and_grads(weights_and_grads_path, self.model, step=(self.epoch * self.params.num_samples_per_epoch + self.iters))

            if torch.cuda.is_available():
                torch.cuda.nvtx.range_pop()

            if profiler is not None:
                profiler.step()

        if dist.is_initialized():
            dist.all_reduce(accumulated_loss, op=dist.ReduceOp.SUM, group=comm.get_group("data"))

        train_loss = accumulated_loss[0] / (accumulated_loss[1] * loss_scaling_fact)
        logs = {"loss": train_loss.item()}
        logs["train_steps"] = train_steps
        if accumulated_grad_norm is not None:
            grad_norm = accumulated_grad_norm[0] / accumulated_grad_norm[1]
            logs["gradient norm"] = grad_norm.item()

        if dist.is_initialized():
            dist.barrier(device_ids=[self.device.index])

        train_end = time.perf_counter_ns()
        train_time = (train_end - train_start) * 10 ** (-9)
        total_data_gb = (total_data_bytes / (1024.0 * 1024.0 * 1024.0)) * float(comm.get_world_size())

        return train_time, total_data_gb, logs

    # ---- Per-lead validation metrics on E3SM channel names ------------------
    #
    # 🐛 Stock makani computes NO per-lead metric on this dataset, and it fails
    # silently. `deterministic_trainer.py:168-176` builds `MetricsHandler` with
    # its ERA5 defaults (u10m, t2m, sp, sst, u500, z500, q500, q50);
    # `MetricsHandler.__init__` intersects those with `params.channel_names`
    # (`metric.py:305-311`) and constructs a handle ONLY if the survivors are
    # non-empty (`if self.l1_var_names:` at `:361`, same shape for rmse/acc/
    # crps/spread/ssr). Our 101-channel E3SM ALLDATA contract names its channels
    # PS, TREFHT, U10, RHREFHT, PSL, TMQ, T_l00.. — the intersection is EMPTY,
    # so zero handles are built and `finalize()`'s loop over `metric_handles`
    # (`:672`) iterates nothing.
    #
    # Measured consequence (jobs 7598662/3/4): scoring one checkpoint at
    # `valid_autoreg_steps` 3 / 10 / 20 returned byte-identical
    # 0.012838906608521938 while validation time scaled 17.3 → 41.9 → 74.4 s.
    # The rollouts genuinely ran; `validation loss` is a SINGLE-STEP scalar and
    # always was, so it cannot see the multi-step skill a rollout fine-tune
    # (C1) trades single-step accuracy for.
    #
    # ⚠ ALL channels is deliberate, and it is not a science decision.
    # Choosing a headline subset of the 101 — which variables represent this
    # model's skill — belongs to the science owner. Picking eight here to make
    # the code run would bake that call into an instrumentation patch. Measuring
    # every channel is the ABSENCE of a choice and leaves the selection open;
    # it is also cheap, because the buffers are (leads × channels) f32 —
    # 21 × 101 × 4 B = 8.5 KiB per handle — and the metric is a lat-weighted
    # reduction whose cost is negligible against a forward pass.
    def _record_loss_channel_weights(self) -> None:
        """Log and save the per-channel loss weights makani actually built.

        The config can say anything; ``loss_obj.channel_weights`` is what the loss
        multiplies by (makani loss.py: an explicit list is used as given, "constant"
        is ones/C). Writes ``<experiment_dir>/loss_channel_weights.json`` so a run
        can be checked against the list it was meant to train with (B′, 2026-11-14).
        """
        loss_obj = getattr(self, "loss_obj", None)
        if loss_obj is None or not hasattr(loss_obj, "channel_weights"):
            return
        import hashlib
        import json

        chw = loss_obj.channel_weights.detach().flatten().cpu()
        names = list(self.params.get("channel_names", []) or [])
        vals = chw.double().tolist()
        top = int(chw.argmax())
        sha = hashlib.sha256(chw.to(torch.float32).numpy().tobytes()).hexdigest()[:16]
        logging.info(
            "LOSS_CHANNEL_WEIGHTS n=%d sum=%.9f min=%.6g max=%.6g top=%s sha256_f32=%s",
            len(vals), sum(vals), min(vals), max(vals),
            names[top] if top < len(names) else top, sha,
        )
        record = {"channel_names": names, "weights": vals, "sha256_f32": sha}
        # Several loss terms (the ensemble recipe): "weights" is one block per term, in this order.
        terms = list(getattr(loss_obj, "loss_fn", ()))
        if len(terms) > 1:
            record["loss_terms"] = [str(cfg.get("type")) for cfg in (self.params.get("losses", None) or [])]
            record["loss_term_classes"] = [type(t).__name__ for t in terms]
            logging.info("LOSS_CHANNEL_WEIGHTS terms=%d (%s): one block of weights per term, as makani built them",
                         len(terms), ",".join(record["loss_terms"]))
        out_dir = self.params.get("experiment_dir", None)
        if out_dir:
            with open(os.path.join(out_dir, "loss_channel_weights.json"), "w") as f:
                json.dump(record, f, indent=1)

    def _probabilistic_metric_var_names(self, metric_var_names) -> list:
        """Channels for the CRPS / spread / spread-skill-ratio handles: none without an ensemble dimension."""
        return []

    def _rebuild_metrics_for_dataset_channels(self) -> None:
        """Replace stock's empty ``MetricsHandler`` with one on our channels."""
        params = self.params
        channel_names = list(params.channel_names)

        # Default: every channel the dataset emits. A config-side list is
        # honoured, but every name must exist — silently dropping unknown names
        # is precisely the defect this method exists to remove, so it is an
        # assertion, not a filter.
        requested = params.get("metric_var_names", None)
        metric_var_names = channel_names if requested is None else [str(c) for c in requested]
        missing = [c for c in metric_var_names if c not in channel_names]
        assert not missing, (
            f"metric_var_names holds {len(missing)} name(s) absent from the dataset's "
            f"channel_names: {missing[:8]}"
        )

        rollout_length = int(params.get("valid_autoreg_steps", 0)) + 1
        clim = torch.from_numpy(get_climatology(params)).to(torch.float32)

        self.metrics = MetricsHandler(
            params=params,
            climatology=clim,
            num_rollout_steps=rollout_length,
            device=self.device,
            l1_var_names=metric_var_names,
            rmse_var_names=metric_var_names,
            acc_var_names=metric_var_names,
            # Probabilistic metrics need an ensemble dimension the deterministic
            # trainer does not have — left empty exactly as stock does
            # (PlasimEnsembleTrainer returns the channels here).
            crps_var_names=self._probabilistic_metric_var_names(metric_var_names),
            spread_var_names=self._probabilistic_metric_var_names(metric_var_names),
            ssr_var_names=self._probabilistic_metric_var_names(metric_var_names),
        )
        self.metrics.initialize_buffers()

        # An empty handle list IS the bug. Never let it pass quietly again.
        assert self.metrics.metric_handles, (
            "MetricsHandler built no metric handles — per-lead metrics would be silently "
            f"absent (channel_names[:4]={channel_names[:4]})"
        )

        if getattr(self, "log_to_screen", False):
            logger.info(
                "per-lead metrics: %d handles over %d channels x %d leads (%d h each)",
                len(self.metrics.metric_handles),
                len(metric_var_names),
                rollout_length,
                self.metrics.dtxdh,
            )

    def _save_per_lead_metrics(self, epoch: int) -> None:
        """Write the (lead time × channel) metric curves to HDF5, rank 0 only.

        The full curve exists ONLY inside the handles
        (``MetricRollout.rollout_curve_cpu``, shape ``(leads, channels)``).
        ``MetricsHandler.finalize`` promotes just two slices of it into
        ``valid_logs["metrics"]`` — lead 0 and the last lead
        (``metric.py:694-704``) — and the only code that writes the whole curve
        is ``MetricsHandler.save``, which stock calls from the Inferencer alone
        (``inferencer.py:490``). This fork gates inference off, so on the
        training/validation path the curve was computed and dropped.

        ``save`` attaches ``lead_time`` (hours) and ``channel`` dimension
        scales, so the file is self-describing. ~25 KiB per epoch at 101
        channels × 21 leads × 3 metrics. Wrapped: a diagnostic must never be
        able to kill a multi-day run.
        """
        self._per_lead_metrics_path = None
        if not bool(self.params.get("save_per_lead_metrics", True)):
            return
        # One writer. Data rank 0 alone is not enough under model parallelism:
        # every model rank of data group 0 has it, and at h2w4 all eight raced
        # on this file (7669001). The curve is the same on every model rank
        # (makani gathers h/w before scoring) and save() holds no collective.
        if getattr(self, "data_parallel_rank", 0) != 0 or comm.get_rank("model") != 0:
            return
        try:
            scores_dir = os.path.join(self.params["experiment_dir"], "scores")
            os.makedirs(scores_dir, exist_ok=True)
            path = os.path.join(scores_dir, f"metrics_ep{int(epoch):04d}.h5")
            self.metrics.save(path)
            self._per_lead_metrics_path = path
        except Exception:  # noqa: BLE001 - diagnostic only
            logging.warning("per-lead metric save failed", exc_info=True)

    def _set_data_shapes(self, params, dataset):
        # Stock population first — sets img_*, N_in_channels=52, etc.
        super()._set_data_shapes(params, dataset)

        # Hard-assert the aux-feature flags off — any of these would inject
        # extra channels via Driver._set_data_shapes (driver.py:178-219) and
        # break the locked 58-channel input contract.
        assert params.n_history == 0, (
            "PlasimTrainer requires n_history == 0 (the 58-channel override "
            f"only holds at history=0); got params.n_history={params.n_history}"
        )
        assert params.history_normalization_mode == "none", (
            "PlasimTrainer requires history_normalization_mode == 'none' "
            "(stock history-normalization would compute stats on the "
            "58-channel post-concat input and try to denormalize a 53-channel "
            f"target with the first 53 input stats); got "
            f"{params.history_normalization_mode!r}"
        )
        assert not params.get("add_zenith", False), (
            "PlasimTrainer requires add_zenith=False — solar insolation is "
            "already in /forcing[rsdt]"
        )
        # input_noise: perturb-mode adds noise in place via
        # preprocessor._append_channels (line 255-258) and leaves n_noise_chan=0;
        # used by group-recipe clones that match upstream's epsilon_factor=0.05
        # input perturbation. concatenate-mode (the ensemble/CRPS recipe)
        # appends input_noise.n_channels noise fields AFTER the forcing
        # channels (_append_channels cats them onto the unpredicted features),
        # and Driver._set_data_shapes (driver.py:186-193) has already put that
        # count in params.n_noise_chan; the override below adds it. The mode
        # must be explicit: Driver reads input_noise["mode"] unguarded.
        _input_noise = params.get("input_noise")
        if _input_noise is not None:
            assert _input_noise.get("mode") in ("perturb", "concatenate"), (
                "PlasimTrainer requires input_noise.mode 'perturb' or "
                "'concatenate' when set; got mode="
                f"{_input_noise.get('mode')!r}"
            )
        assert not params.get("add_grid", False), (
            "PlasimTrainer requires add_grid=False — would inject 2+ static channels"
        )
        assert not params.get("add_orography", False), (
            "PlasimTrainer requires add_orography=False — orography is already "
            "available via /forcing[sg]"
        )
        assert not params.get("add_landmask", False), (
            "PlasimTrainer requires add_landmask=False — land/sea info is "
            "already in /forcing[lsm]"
        )
        assert not params.get("add_soiltype", False), (
            "PlasimTrainer requires add_soiltype=False — would inject 8 static channels"
        )

        # Override N_in_channels to the locked 58. The model is built right
        # after this in Trainer.__init__ at deterministic_trainer.py:132,
        # so the model_registry partial sees the right inp_chans.
        n_state = params.get("n_state_channels", 52)
        n_forcing = params.get("n_forcing_channels", 6)
        # 0 unless input_noise.mode is concatenate (Driver sets it on every run).
        n_noise = int(params.get("n_noise_chan", 0) or 0)
        params.N_in_channels = n_state + n_forcing + n_noise

        if n_state + n_forcing != self.EXPECTED_N_IN_CHANNELS:
            logger.warning(
                "PlasimTrainer: N_in_channels=%d (n_state=%d + n_forcing=%d), "
                "expected %d — verify this is intentional",
                n_state + n_forcing,
                n_state,
                n_forcing,
                self.EXPECTED_N_IN_CHANNELS,
            )
        if n_noise:
            logger.info("PlasimTrainer: N_in_channels=%d = %d state + %d forcing + %d concatenated noise channels",
                        params.N_in_channels, n_state, n_forcing, n_noise)

    # ------------------------------------------------------------------
    # EMA — resume, save, validation, EMA-best emission (plan §7.2)
    # ------------------------------------------------------------------
    def _maybe_restore_ema_state(self) -> None:
        """Restore ``ema_state`` / ``ema_step`` / ``ema_best_loss`` from the
        per-rank legacy checkpoint that ``super().__init__`` just loaded.

        Resume contract (plan §4.4):
        - Skipped when not resuming (fresh-start: live params are the seed).
        - Read at ``checkpoint_version=self.checkpoint_version_current`` —
          v1 hard-coded 0 and would silently pair the latest raw weights
          with a stale shadow after rotation.
        - ``ema_config`` mismatch raises unless ``allow_config_change=True``.
        """
        if not self.params.resuming:
            return
        if self.ema is None:
            return

        path = self.params.checkpoint_path.format(
            checkpoint_version=self.checkpoint_version_current,
            mp_rank=comm.get_rank("model"),
        )
        if not os.path.isfile(path):
            logger.warning(
                "EMA resume: checkpoint file %s not found (version=%d). "
                "Keeping fresh-seeded EMA shadow.",
                path,
                self.checkpoint_version_current,
            )
            return

        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        # YParams attribute access is top-level only; nested blocks remain
        # dict-like, so access via dict .get().
        ema_cfg = self.params.get("ema", {}) or {}
        allow_config_change = bool(ema_cfg.get("allow_config_change", False))

        ckpt_ema_cfg = ckpt.get("ema_config")
        current_cfg = {
            "decay": float(self.ema.decay_max),
            "warmup": bool(self.ema.warmup),
            "version": int(EMAModel.CONFIG_VERSION),
        }
        if ckpt_ema_cfg is None:
            logger.warning(
                "EMA resume: checkpoint %s has no ema_config — treating as "
                "pre-EMA checkpoint. Shadow stays freshly seeded; effective "
                "re-warmup from t=0.",
                path,
            )
        else:
            differing = [
                k for k in ("decay", "warmup", "version")
                if ckpt_ema_cfg.get(k) != current_cfg.get(k)
            ]
            if differing:
                msg = (
                    "EMA resume: ema_config mismatch on keys "
                    f"{differing}: checkpoint={ckpt_ema_cfg}, "
                    f"current={current_cfg}"
                )
                if allow_config_change:
                    logger.warning(
                        "%s — accepting because ema.allow_config_change=True. "
                        "Shadow may carry stale dynamics until decay catches up.",
                        msg,
                    )
                else:
                    raise RuntimeError(
                        f"{msg}. Either revert the config change or set "
                        "ema.allow_config_change: true in the YAML."
                    )

        ema_state = ckpt.get("ema_state")
        if ema_state is not None:
            self.ema.load_state_dict(ema_state, strict=True)
        else:
            logger.warning(
                "EMA resume: checkpoint %s missing ema_state — keeping fresh "
                "shadow (effective re-warmup).",
                path,
            )

        ema_step = ckpt.get("ema_step")
        if ema_step is not None:
            self.ema.step = int(ema_step)
        else:
            logger.warning("EMA resume: checkpoint %s missing ema_step.", path)

        ema_best_loss = ckpt.get("ema_best_loss")
        if ema_best_loss is not None:
            self.best_ema_loss = float(ema_best_loss)
        else:
            logger.warning(
                "EMA resume: checkpoint %s missing ema_best_loss — leaving at "
                "+inf (first post-resume epoch may overwrite EMA-best).",
                path,
            )

        if self.log_to_screen:
            logger.info(
                "EMA resume: loaded shadow from %s (step=%d, best_ema_loss=%s).",
                path,
                self.ema.step,
                self.best_ema_loss,
            )

    def save_checkpoint(
        self,
        checkpoint_path,
        model,
        loss=None,
        optimizer=None,
        scheduler=None,
        counters=None,
        dataloader_state=None,
        checkpoint_mode: str = "legacy",
    ) -> None:
        """Override stock ``Driver.save_checkpoint`` to append EMA keys.

        ``dataloader_state`` is what makani main's trainer passes; it is ``None`` for our
        torch DataLoader and is forwarded only to a ``Driver.save_checkpoint`` that takes it.

        Defers to ``Driver.save_checkpoint`` first (writes the canonical
        legacy file), then — on data-parallel rank 0 within the current
        MP rank — reopens the file and appends ``ema_state``, ``ema_step``,
        ``ema_config``, ``ema_best_loss``. Read-then-rewrite costs one
        extra ~O(model size) of disk I/O per epoch; cheaper than
        duplicating ``_save_checkpoint_legacy`` internals.
        """
        extra = {}
        if _DRIVER_SAVE_TAKES_DATALOADER_STATE:
            extra["dataloader_state"] = dataloader_state
        elif dataloader_state is not None:
            raise ValueError("dataloader_state given, but this makani's Driver.save_checkpoint cannot store it")
        Driver.save_checkpoint(
            checkpoint_path,
            model,
            loss=loss,
            optimizer=optimizer,
            scheduler=scheduler,
            counters=counters,
            checkpoint_mode=checkpoint_mode,
            **extra,
        )

        if not self.ema_enabled:
            return

        # Defense in depth — __init__ should have prevented this.
        if checkpoint_mode == "flexible":
            raise NotImplementedError(
                "EMA + flexible-mode save is not supported (see plan §3.5, "
                "goal #7). The __init__ guard should have rejected this."
            )

        if self.data_parallel_rank != 0:
            return

        checkpoint_fname = checkpoint_path.format(mp_rank=comm.get_rank("model"))
        if not os.path.isfile(checkpoint_fname):
            logger.warning(
                "EMA save: stock checkpoint %s not found after Driver.save_checkpoint; "
                "skipping ema_* append.",
                checkpoint_fname,
            )
            return

        # Explicit weights_only=False matches stock's load semantics
        # (driver.py:388, 453) and silences PyTorch ≥ 2.4's default-flip warning.
        ckpt = torch.load(checkpoint_fname, map_location="cpu", weights_only=False)
        ckpt["ema_state"] = self.ema.state_dict()
        ckpt["ema_step"] = int(self.ema.step)
        ckpt["ema_config"] = {
            "decay": float(self.ema.decay_max),
            "warmup": bool(self.ema.warmup),
            "version": int(EMAModel.CONFIG_VERSION),
        }
        ckpt["ema_best_loss"] = float(self.best_ema_loss)
        torch.save(ckpt, checkpoint_fname)

    def _should_run_ema_validation(self, epoch: int) -> bool:
        """Decide whether the EMA validation pass runs this epoch.

        Always runs when ``ema_validation_period == 1`` (default;
        behaviour-equivalent to pre-P4). With period K > 1, runs on
        epochs satisfying ``epoch % K == 0`` and unconditionally on the
        final epoch (``max_epochs - 1``) so the post-training EMA-best
        checkpoint never lags by more than K-1 epochs.
        """
        if not self.ema_enabled:
            return False
        period = self._ema_validation_period
        if period == 1:
            return True
        if (epoch % period) == 0:
            return True
        max_epochs = int(self.params.max_epochs)
        return epoch == (max_epochs - 1)

    def validate_one_epoch(self, epoch, profiler=None):
        """Two-pass validation: raw weights + EMA weights.

        Pass 2 runs on **all ranks** — ``validate_one_epoch`` contains
        ``dist.barrier`` and metric all-reduces; subset-rank execution
        would deadlock. Visualization is suppressed on the EMA pass by
        stashing ``params.log_video=0`` (restored in ``finally``).

        With ``ema_validation_period > 1`` the EMA pass is skipped on
        non-EMA epochs: the raw validation tuple is returned unchanged,
        ``params.log_video`` is not touched, the best-EMA checkpoint
        path is bypassed, and the four EMA metric keys
        (``validation loss ema``, ``ema decay effective``, ``ema step``,
        ``ema best loss``) are absent from ``valid_logs["metrics"]`` for
        that epoch. Makani's screen logger and wandb upload at
        ``deterministic_trainer.py:709,731`` iterate the metrics dict
        dynamically, so missing keys are tolerated downstream.
        """
        raw = super().validate_one_epoch(epoch, profiler=profiler)
        valid_time, viz_time, valid_logs = raw

        # Dump the lead-time curves for the RAW pass here — the EMA pass below
        # reuses the same handler and zeroes these buffers.
        self._save_per_lead_metrics(epoch)

        if not self._should_run_ema_validation(epoch):
            return valid_time, viz_time, valid_logs

        ema_t0 = time.perf_counter()
        saved_log_video = self.params.get("log_video", 0)
        try:
            self.params["log_video"] = 0  # falsifies visualize_data predicate
            with self.ema.applied_to(self.model):
                _, _, valid_logs_ema = super().validate_one_epoch(epoch, profiler=None)
        finally:
            self.params["log_video"] = saved_log_video
        ema_t = time.perf_counter() - ema_t0

        # Routing per plan §6: EMA scalars go in valid_logs["metrics"] so they
        # print on screen even when log_to_wandb=False. ["base"]["validation
        # loss"] stays raw (drives the stock raw-best save flow at
        # deterministic_trainer.py:404-406 — must not be overwritten).
        ema_loss = valid_logs_ema["base"]["validation loss"]
        metrics = valid_logs.setdefault("metrics", {})
        metrics["validation loss ema"] = ema_loss
        for k, v in valid_logs_ema.get("metrics", {}).items():
            metrics[f"{k} ema"] = v

        # Rank-gated EMA-best write — file write only on data_parallel_rank 0,
        # but EMA validation ran on all ranks above.
        if (self.data_parallel_rank == 0) and (ema_loss < self.best_ema_loss):
            self._save_best_ema_checkpoint(epoch, float(ema_loss))
            self.best_ema_loss = float(ema_loss)

        # Populate the remaining §6 metrics AFTER the EMA-best update so that
        # "ema best loss" reflects the just-written value when an improvement
        # happened this epoch.
        metrics["ema decay effective"] = float(self.ema.decay_t)
        metrics["ema step"] = int(self.ema.step)
        metrics["ema best loss"] = float(self.best_ema_loss)

        return valid_time + ema_t, viz_time, valid_logs

    def log_epoch(self, train_logs, valid_logs, timing_logs):
        """Inject ``samples/sec`` into both timing/train logs before deferring.

        ``samples/sec = per_rank_batch * world_size / (training step time / 1000)``.
        Writing the key into ``timing_logs`` makes Makani's screen logger emit
        it — its loop iterates ``timing_logs.keys()`` dynamically at
        ``deterministic_trainer.py:712-713``. Writing the same key into
        ``train_logs`` puts it on wandb via Makani's
        ``wandb.log(train_logs, step=self.epoch)`` at ``:733`` (which fires
        before the ``commit=True`` at ``:738``), so no extra ``wandb.log``
        call is needed from this override. See
        docs/2026-05-05_ddp_throughput_fix_plan.md §I0.

        Backfill keys: when ``--skip_validation`` is set, the upstream
        training loop (deterministic_trainer.py:374-376) initializes
        ``valid_logs = {"base": {}, "metrics": {}}``, but
        ``log_epoch`` reads ``valid_logs["base"]["validation steps"]``
        (line 709) and ``["validation loss"]`` (line 724) unconditionally
        on the rank-0 screen path. Without backfill, rank 0 raises
        ``KeyError`` mid-print and the other ranks block on the next
        AllReduce until NCCL times out (10 min). Insert sentinel values
        so the upstream printer remains a pure formatting path.
        """
        step_time_ms = float(timing_logs.get("training step time [ms]", 0.0) or 0.0)
        if step_time_ms > 0.0:
            per_rank_bs = int(self.params.batch_size)
            world_size = int(self.params.get("world_size", comm.get_world_size()))
            samples_per_sec = per_rank_bs * world_size / (step_time_ms / 1000.0)
        else:
            samples_per_sec = 0.0
        timing_logs["samples/sec"] = samples_per_sec
        train_logs["samples/sec"] = samples_per_sec

        # Peak memory. Makani's own `memory footprint [GB]` is NOT a peak: it is
        # `(total - free)` sampled at epoch end, after the step's transients are
        # freed (training_helpers.py:22-27 computes `max_memory_allocated` too,
        # but deterministic_trainer.py:703 discards it). That understates the
        # real requirement by an amount that GROWS with batch size, which is why
        # batch 64 OOM'd (job 7580362) after batch 32/48 reported a comfortable
        # 16.04/18.97 GB. Two keys, because neither alone answers "will it fit":
        #   peak torch memory  -- allocator high-water REserved, the part that
        #                         scales with batch/n_future
        #   non-torch memory   -- CUDA context + cuFFT/cuDNN workspaces + NCCL
        #                         buffers (~7.7 GB at the 7580362 OOM); roughly
        #                         constant, so an epoch-end sample is fine
        # Their sum is the card occupancy to compare against 39.49 GiB.
        # Wrapped: a diagnostic must never be able to kill a multi-day run.
        try:
            if torch.cuda.is_available():
                gb = 1024.0**3
                peak_torch_gb = torch.cuda.max_memory_reserved(self.device) / gb
                free_mem, total_mem = torch.cuda.mem_get_info(device=self.device)
                non_torch_gb = (
                    (total_mem - free_mem) - torch.cuda.memory_reserved(self.device)
                ) / gb
                timing_logs["peak torch memory [GB]"] = peak_torch_gb
                timing_logs["non-torch memory [GB]"] = non_torch_gb
                train_logs["peak torch memory [GB]"] = peak_torch_gb
                train_logs["non-torch memory [GB]"] = non_torch_gb
                # Reset so each epoch reports ITS OWN peak, not a running max --
                # take the max over epochs when sizing. Epoch 0 is the outlier
                # (allocator still growing), so it is the one to size against.
                torch.cuda.reset_peak_memory_stats(self.device)
        except Exception:  # noqa: BLE001 - diagnostic only
            logging.warning("peak-memory logging failed", exc_info=True)

        base = valid_logs.setdefault("base", {})
        base.setdefault("validation steps", 0)
        base.setdefault("validation loss", float("nan"))
        valid_logs.setdefault("metrics", {})

        # Per-lead metrics to the SCREEN log — a SUMMARY, not the whole curve.
        #
        # `validation loss` is NOT lead-time resolved: scoring the same
        # checkpoint at valid_autoreg_steps 3, 10 and 20 returned byte-identical
        # 0.01284 while validation TIME scaled 17.3 -> 41.9 -> 74.4 s, so the
        # rollout really ran and the scalar simply does not reflect it
        # (jobs 7598662/3/4). The cause was channel-name selection upstream of
        # all logging, now fixed in _rebuild_metrics_for_dataset_channels.
        #
        # `finalize()` promotes only two slices of each curve into
        # `valid_logs["metrics"]` — lead 0 and the last lead, per metric per
        # channel — which at 101 channels is ~600 keys, i.e. ~150k lines over a
        # 243-epoch run. So the FULL curve goes to HDF5 (_save_per_lead_metrics)
        # and one line goes here. Set `log_per_lead_metrics: true` to print all
        # of them (useful on a one-epoch scorecard job, not in production).
        try:
            _m = {k: v for k, v in valid_logs["metrics"].items() if np.isscalar(v)}
            if _m and self.log_to_screen:
                if bool(self.params.get("log_per_lead_metrics", False)):
                    self.logger.info("Per-lead validation metrics:")
                    for _k in sorted(_m):
                        self.logger.info("    %s: %s" % (_k, _m[_k]))
                else:
                    self.logger.info(
                        "Per-lead validation metrics: %d scalars, %d handles x %d channels "
                        "x %d leads; full curve -> %s",
                        len(_m),
                        len(self.metrics.metric_handles),
                        len(self.metrics.rmse_var_names),
                        self.metrics.num_rollout_steps,
                        getattr(self, "_per_lead_metrics_path", None) or "NOT WRITTEN",
                    )
        except Exception:  # noqa: BLE001 - diagnostic only
            logging.warning("per-lead metric logging failed", exc_info=True)

        result = super().log_epoch(train_logs, valid_logs, timing_logs)

        # Flat epoch keys for the cross-project contract (`valid_loss` /
        # `train_loss` epoch marks + learning rate), logged WITHOUT `step=`.
        # Context: makani's native epoch logging uses `step=self.epoch`
        # (deterministic_trainer.py:725-731, :386), which wandb DROPS as
        # out-of-order once the per-iteration diagnostics advance the auto
        # step counter into the thousands. This block re-logs that content
        # flat so nothing is lost; the makani-named epoch panels are replaced
        # by these, not silently missing.
        if self.log_to_wandb:
            import wandb

            flat = {
                "train_loss_epoch": float(train_logs.get("loss", float("nan"))),
                "valid_loss": float(base.get("validation loss", float("nan"))),
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "epoch": int(self.epoch),
            }
            flat.update({k: v for k, v in train_logs.items() if np.isscalar(v)})
            flat.update({k: v for k, v in base.items() if np.isscalar(v)})
            flat.update(
                {k: v for k, v in valid_logs["metrics"].items() if np.isscalar(v)}
            )
            wandb.log(flat)
        return result

    def _save_best_ema_checkpoint(self, epoch: int, ema_loss: float) -> None:
        """Emit ``best_ckpt_ema_mp{mp_rank}.tar`` (plan §7.2(e)).

        ``model_state`` is the FULL canonical state_dict with EMA values
        substituted only where we have a shadow — so
        ``Driver.restore_from_checkpoint(..., strict=True)`` succeeds at
        inference time without an inference-side change.
        """
        # Two-step path derivation:
        #   1. Insert _ema before _mp{mp_rank} on the raw template.
        #   2. Format with mp_rank=comm.get_rank("model").
        raw_template = self.params.best_checkpoint_path  # ".../best_ckpt_mp{mp_rank}.tar"
        ema_template = raw_template.replace("_mp{mp_rank}", "_ema_mp{mp_rank}")
        path = ema_template.format(mp_rank=comm.get_rank("model"))

        store_dict: "OrderedDict" = OrderedDict()
        store_dict["model_state"] = self.ema.export_model_state(self.model)

        if self.loss_obj is not None:
            store_dict["loss_state_dict"] = self.loss_obj.state_dict()

        comm_names = comm.get_model_comm_names()
        comm_dict: "OrderedDict" = OrderedDict()
        for cname in comm_names:
            comm_dict[cname] = {
                "size": comm.get_size(cname),
                "rank": comm.get_rank(cname),
            }
        store_dict["comm_grid"] = comm_dict

        store_dict["iters"] = int(self.iters)
        store_dict["epoch"] = int(self.epoch)

        with torch.no_grad():
            torch.save(store_dict, path)

        if self.log_to_screen:
            logger.info(
                "saved EMA-best checkpoint @ epoch %d to %s, val/loss_ema=%.4e",
                epoch,
                path,
                ema_loss,
            )


# ---------------------------------------------------------------------------
# Ensemble variant — CRPS / probabilistic training on the same data contract
# ---------------------------------------------------------------------------
class PlasimEnsembleTrainer(PlasimTrainer, EnsembleTrainer):
    """:class:`PlasimTrainer`'s overrides, on Makani's **ensemble** trainer.

    Cooperative multiple inheritance does most of the work, because of three facts, each verified:

    1. ``EnsembleTrainer`` **subclasses** ``Trainer`` (``ensemble_trainer.py:60``), the same base ``PlasimTrainer``
       extends.
    2. ``PlasimTrainer`` calls ``super()`` **exclusively** — never ``Trainer.method(self, ...)``. So its ``super()``
       calls follow the MRO of whatever class it is mixed into.
    3. Python's C3 linearisation gives ``PlasimEnsembleTrainer -> PlasimTrainer -> EnsembleTrainer -> Trainer``.

    ⇒ Every ``super()`` inside ``PlasimTrainer`` — ``__init__``, ``_set_data_shapes``, ``train_one_epoch``,
    ``validate_one_epoch``, ``log_epoch`` — resolves to **EnsembleTrainer**, so the PlaSim/E3SM contract (107→101
    channels, forcing feedback, the rebuilt per-lead metrics, the EMA pass, the warm start) is layered on top of the
    ensemble loop and CRPS instead of on the deterministic path.

    What the MRO does not give, this class adds:

    - **Refuses ``fast_train_step`` and ``cuda_graphs``** (ValueError at init). Both run ``_fast_epoch_body``, one
      forward per batch: with them on, ``PlasimTrainer.train_one_epoch`` never reaches
      ``EnsembleTrainer.train_one_epoch`` and the ensemble is silently bypassed. Ensemble runs train in makani's own
      ensemble loop instead. Making the fast body ensemble-aware would put a branch into the deterministic hot path
      that its bitwise gate (tier-1, 11-30) never covered, and a CUDA graph cannot hold the members' noise draws; the
      cost is the per-step ``loss.item()`` sync makani's loop keeps, small against E forward rollouts.
    - **Refuses no noise** (``input_noise`` unset): the members would be identical, the spread 0 and the CRPS the
      absolute error. ``type: dummy`` (zero noise) is allowed for equivalence tests, with a warning.
    - **The forcing cache per member** (``_ensemble_step``): makani's ``_forward_train`` rollout rewrites the
      preprocessor's ``unpredicted_inp_train`` in place (``append_history``, preprocessor.py:209-217), so in makani's
      ``_ensemble_step`` member 2 onward would start from the forcing of lead ``n_future - 1``. Each member now starts
      from the batch's forcing.
    - **Loss terms**: ``_patch_spectral_loss_n_channels`` (makani's spectral term cannot report its width) and
      ``_realign_multistep_loss_terms`` (makani's multistep tiling weights a second term with the first's weights).
    - ``optimizer`` / ``scheduler`` alias makani's ``model_optimizer`` / ``model_scheduler``: ``EnsembleTrainer``
      names them so, and the EMA hook, the step dumps and ``log_epoch`` use the deterministic names.
    - CRPS, spread and spread-skill ratio in the per-lead validation metrics, on every channel.
    - Per epoch: ``train ensemble spread`` (member std, correction 1, mean over batch, channels of all leads and grid;
      normalized units; over this rank's members) and ``train loss <type>`` per loss term (the terms sum to the
      training loss), in the train logs, wandb and one ``ENSEMBLE_EPOCH`` screen line.

    ⚠ ``_install_plasim_patches`` MUST rebind ``ensemble_trainer``'s module-scope ``get_dataloader``/``sync_params``
    as well — it does. Without that this class would silently train on stock Makani's dataloader, which drops our 7
    forcing channels.

    ⚠ ``local_ensemble_size`` is NOT set by makani's deterministic entrypoint; ``train_stochastic.py:89`` sets it and
    ``train.py`` does not. Our ``train_plasim.py`` therefore sets it explicitly. ``comm.init`` already creates the
    ``ensemble`` data-parallel group at size 1 by default (``comm.py:117-118``), so with no ensemble parallelism
    ``local_ensemble_size == ensemble_size``.
    """

    def __init__(
        self,
        params=None,
        world_rank: int = 0,
        device: Optional[str] = None,
    ):
        self._check_ensemble_params(params)
        _patch_spectral_loss_n_channels()
        self._ens_acc: Optional[torch.Tensor] = None
        self._loss_term_outs: list = []
        super().__init__(params, world_rank, device)

        losses_cfg = list(self.params.get("losses", None) or [])
        self._loss_term_rel = _realign_multistep_loss_terms(self.loss_obj, losses_cfg)
        n_terms = len(self.loss_obj.loss_fn)
        names = [str(cfg.get("type")) for cfg in losses_cfg] if len(losses_cfg) == n_terms else []
        names = names or [f"term{k}" for k in range(n_terms)]
        self._loss_term_names = [n if names.count(n) == 1 else f"{n}_{k}" for k, n in enumerate(names)]
        # After the realignment's relative-weight hooks, so the captured outputs carry them.
        self._loss_term_outs = [None] * n_terms
        for k, lfn in enumerate(self.loss_obj.loss_fn):
            lfn.register_forward_hook(functools.partial(self._capture_loss_term, k))
        self._loss_parts_ok = not any(
            bool(getattr(self.loss_obj, flag, False))
            for flag in ("uncertainty_weighting", "balanced_weighting", "randomized_loss_weights"))

        noise = self.params.get("input_noise", None) or {}
        if self.log_to_screen:
            logger.info(
                "ENSEMBLE_TRAINER_READY ensemble_size=%d local=%d noise=%s/%s n_noise_chan=%d losses=%s parts=%s",
                int(self.params.ensemble_size), int(self.params.local_ensemble_size), noise.get("type"),
                noise.get("mode"), int(self.params.get("n_noise_chan", 0) or 0), ",".join(self._loss_term_names),
                "on" if self._loss_parts_ok else "off (dynamic loss weighting)")

    @staticmethod
    def _check_ensemble_params(params) -> None:
        """Refuse, before anything is built, every ensemble config that would train something other than an ensemble."""
        if params is None:
            raise ValueError("ENSEMBLE_CONFIG: PlasimEnsembleTrainer needs params")
        ens = int(params.get("ensemble_size", 1) or 1)
        local = int(params.get("local_ensemble_size", 0) or 0)
        if ens < 2 or local < 1:
            raise ValueError(f"ENSEMBLE_CONFIG: ensemble_size={ens} local_ensemble_size={local}; needs ensemble_size >= 2 "
                             "and local_ensemble_size set (train_plasim.py sets it)")
        for key in ("fast_train_step", "cuda_graphs"):
            if params.get(key, False):
                raise ValueError(f"ENSEMBLE_{key.upper()}: {key} runs the deterministic one-forward epoch "
                                 "(_fast_epoch_body) and would bypass the ensemble loop; set "
                                 f"{key}: false for ensemble_size > 1")
        noise = params.get("input_noise", None)
        if noise is None:
            raise ValueError("ENSEMBLE_NO_NOISE: ensemble_size > 1 without input_noise; every member would compute the "
                             "same forecast (spread 0, CRPS = absolute error)")
        if noise.get("type") == "dummy":
            logger.warning("ENSEMBLE_DUMMY_NOISE: input_noise type dummy emits zeros; the members are identical "
                           "(equivalence tests only)")
        losses = params.get("losses", None) or []
        types = [str(cfg.get("type")) for cfg in losses] or [str(params.get("loss", None))]
        if not any(t.startswith("ensemble_") for t in types):
            raise ValueError(f"ENSEMBLE_LOSS: losses {types} hold no ensemble_* term; a deterministic loss scores only "
                             "the ensemble mean")

    # EnsembleTrainer builds model_optimizer / model_scheduler; PlasimTrainer's EMA hook, step dumps and log_epoch
    # use the deterministic names. Aliases, not copies, so a restore or an LR change is seen by both.
    @property
    def optimizer(self):
        return self.model_optimizer

    @optimizer.setter
    def optimizer(self, value):
        self.model_optimizer = value

    @property
    def scheduler(self):
        return self.model_scheduler

    @scheduler.setter
    def scheduler(self, value):
        self.model_scheduler = value

    def _probabilistic_metric_var_names(self, metric_var_names) -> list:
        return list(metric_var_names)

    def _capture_loss_term(self, k, _module, _args, output) -> None:
        self._loss_term_outs[k] = output.detach()

    def _ensemble_step(self, inp: torch.Tensor, tar: torch.Tensor):
        """makani ``EnsembleTrainer._ensemble_step`` (ensemble_trainer.py:445-458), with each member starting from the
        batch's forcing (see the class docstring). Each member's forward draws its own noise (``update_state`` and
        ``replace_state`` default True in the wrapper's ``forward``)."""
        cache = self.preprocessor.unpredicted_inp_train if self.preprocessor.training else None
        snapshot = cache.clone() if cache is not None else None
        predlist = []
        for member in range(self.params.local_ensemble_size):
            if member > 0 and snapshot is not None:
                cache.copy_(snapshot)
            predlist.append(self.model_train(inp))
        pred = torch.stack(predlist, dim=1)
        self._loss_term_outs = [None] * len(self._loss_term_outs)
        loss = self.loss_obj(pred, tar, inp=inp)
        if self._ens_acc is not None:
            self._accumulate_ensemble_stats(pred)
        return pred, loss

    @torch.no_grad()
    def _accumulate_ensemble_stats(self, pred: torch.Tensor) -> None:
        """Add this step's member spread and loss parts to the epoch accumulator, on the device (no host sync)."""
        acc = self._ens_acc
        if pred.shape[1] > 1:
            acc[0] += pred.detach().float().std(dim=1).mean()
        parts = self._loss_parts()
        if parts is not None:
            acc[1:1 + parts.numel()] += parts
        acc[-1] += 1.0

    def _loss_parts(self) -> Optional[torch.Tensor]:
        """Each loss term's share of the last ``loss_obj`` call: makani ``LossHandler.forward``'s weighted sum
        (loss.py: channel weights, tiled and times the multistep weight in training) split by term, so the parts add up
        to the loss. ``None`` under dynamic loss weighting, which this does not reproduce."""
        outs = self._loss_term_outs
        if not self._loss_parts_ok or not outs or any(o is None for o in outs):
            return None
        lo = self.loss_obj
        chw = lo.channel_weights
        if lo.training:
            if lo.n_future > 0:
                chw = torch.tile(chw, (1, lo.n_future + 1))
            chw = chw * lo.multistep_weight
        values = torch.cat(outs, dim=-1)
        if values.shape[-1] != chw.shape[-1]:
            return None
        weighted = torch.split(chw * values, [o.shape[-1] for o in outs], dim=-1)
        return torch.stack([w.sum(dim=1).mean(dim=0) for w in weighted])

    def train_one_epoch(self, profiler=None):
        """``PlasimTrainer.train_one_epoch`` -> ``EnsembleTrainer.train_one_epoch`` (fast_train_step is refused at
        init), plus the epoch's ensemble spread and loss parts in the train logs."""
        self._ens_acc = torch.zeros(len(self._loss_term_outs) + 2, dtype=torch.float32, device=self.device)
        try:
            train_time, total_data_gb, logs = super().train_one_epoch(profiler)
            acc = self._ens_acc
        finally:
            self._ens_acc = None
        if dist.is_initialized():
            dist.all_reduce(acc, op=dist.ReduceOp.SUM, group=comm.get_group("data"))
        steps = float(acc[-1].item())
        parts = ""
        if steps > 0:
            logs["train ensemble spread"] = float(acc[0].item()) / steps
            if self._loss_parts_ok:
                for k, name in enumerate(self._loss_term_names):
                    logs[f"train loss {name}"] = float(acc[1 + k].item()) / steps
                parts = " ".join(f"{n}={logs[f'train loss {n}']:.6g}" for n in self._loss_term_names)
        if self.log_to_screen:
            logger.info("ENSEMBLE_EPOCH epoch=%d members=%d loss=%.6g spread=%.6g %s", self.epoch,
                        int(self.params.local_ensemble_size), float(logs.get("loss", float("nan"))),
                        float(logs.get("train ensemble spread", float("nan"))), parts)
        return train_time, total_data_gb, logs
