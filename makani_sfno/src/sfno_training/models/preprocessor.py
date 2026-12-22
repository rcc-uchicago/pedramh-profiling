"""PlasimPreprocessor — strip the diagnostic channel(s) from ``pred``
before the autoregressive feedback copy.

Covers two in-scope rollout call sites (inference is explicitly out of
scope per docs/sfno_training_implementation_plan.md §"Hard gate on full
emulator rollout"):

  - ``makani.models.stepper.MultiStepWrapper._forward_train`` at
    ``makani/makani/models/stepper.py:112`` -- training rollout.
  - ``makani.utils.training.deterministic_trainer.Trainer.validate_one_epoch``
    at ``makani/makani/utils/training/deterministic_trainer.py:661`` --
    validation rollout (shares the wrapper's preprocessor instance via
    ``self.preprocessor = self.model.preprocessor``).
"""

from __future__ import annotations

import numpy as np
import torch
from makani.models.preprocessor import Preprocessor2D


def _pget(params, key, default=None):
    """``params.get`` for makani ParamsBase / dict, ``getattr`` otherwise."""
    get = getattr(params, "get", None)
    if callable(get):
        try:
            return get(key, default)
        except TypeError:
            pass
    return getattr(params, key, default)


def _build_dry_air_fix(params):
    from sfno_training.models.mass_fix import DryAirFix

    for key in ("h_parallel_size", "w_parallel_size"):
        if int(_pget(params, key, 1) or 1) != 1:
            raise ValueError(f"DRY_AIR_FIX: {key}={_pget(params, key)}; the global mean "
                             "needs a spatial all-reduce, not implemented")
    out_channels = _pget(params, "out_channels", None)
    return DryAirFix(
        channel_names=list(params.channel_names),
        global_means=np.load(params.global_means_path),
        global_stds=np.load(params.global_stds_path),
        nlat=int(_pget(params, "img_crop_shape_x", None) or params.img_shape_x),
        # a channel-subset run (ports F, G) keeps the pack's full-width stats
        stats_index=None if out_channels is None else list(out_channels),
        # opt-in: no host-blocking weight copy per call (sync_free.py)
        cache_device_weights=bool(_pget(params, "no_host_sync_fwd", False)),
    )


def _build_soil_moisture_fix(params):
    from sfno_training.models.soil_moisture_fix import SoilMoistureFix

    # Pointwise correction, no spatial reduction -- unlike the dry-air fix, no
    # h/w_parallel_size restriction is needed.
    out_channels = _pget(params, "out_channels", None)
    return SoilMoistureFix(
        channel_names=list(params.channel_names),
        global_means=np.load(params.global_means_path),
        global_stds=np.load(params.global_stds_path),
        stats_index=None if out_channels is None else list(out_channels),
    )


def _build_z3_hypso_fix(params):
    from sfno_training.models.z3_hypso_fix import Z3HypsoFix

    # Pointwise per column, no spatial reduction -- no h/w_parallel_size restriction.
    # z3_hypso_lev_hpa is set by the caller (scripts/climate_rollout.py reads the pack's level table).
    out_channels = _pget(params, "out_channels", None)
    return Z3HypsoFix(
        channel_names=list(params.channel_names),
        global_means=np.load(params.global_means_path),
        global_stds=np.load(params.global_stds_path),
        time_means=np.load(params.time_means_path),
        lev_hpa=list(_pget(params, "z3_hypso_lev_hpa")),
        levels=list(_pget(params, "z3_hypso_levels")),
        stats_index=None if out_channels is None else list(out_channels),
    )


def _build_input_mask(params):
    from sfno_training.models.input_mask import InputMask

    # The model input is the state channels then the forcings only without history (eval forces n_history 0).
    if int(_pget(params, "n_history", 0) or 0) != 0:
        raise ValueError(f"INPUT_MASK: n_history={_pget(params, 'n_history')}; only n_history 0 is supported")
    out_channels = _pget(params, "out_channels", None)
    return InputMask(
        channel_names=list(params.channel_names),
        n_state=int(params.n_state_channels),
        names=list(_pget(params, "input_mask_channels")),
        global_means=np.load(params.global_means_path),
        global_stds=np.load(params.global_stds_path),
        time_means=np.load(params.time_means_path),
        stats_index=None if out_channels is None else list(out_channels),
    )


class PlasimPreprocessor(Preprocessor2D):
    """Auto-strip diagnostic channels from ``pred`` before feedback.

    ``params.n_state_channels``      -- state-feedback channels (52 in the v9 contract).
    ``params.n_diagnostic_channels`` -- loss-only channels (1 in the v9 contract).

    :meth:`append_history` strips the diagnostic tail. The optional dry-air and
    soil-moisture fixes share two pass-through hooks (:meth:`append_unpredicted_features`,
    :meth:`history_denormalize`) that do nothing unless ``conserve_dry_air`` or
    ``conserve_soil_moisture`` is on. The hydrostatic Z3 replacement (``z3_hypso_levels``)
    runs last in :meth:`history_denormalize` and needs no cached input. The input mask
    (``input_mask_channels``) runs in :meth:`append_unpredicted_features`, after the fixes have
    cached the input, so the network never reads those channels. All other behavior
    (forcing caching, history_normalize, ...) is inherited unchanged.

    Ensemble members. makani's input noise (``params.input_noise``, off unless set) is what makes
    members differ; it is built and appended by the inherited ``Preprocessor2D`` code. Every fix
    here works per batch row (the dry-air global mean is one number per row, the Z3 replacement
    and the input mask are pointwise), so members never mix whether a trainer runs them one call
    each (makani ``EnsembleTrainer._ensemble_step``) or folds them into the batch dimension. The
    noise hooks below (:meth:`seed_noise`, the batch-size match in
    :meth:`append_unpredicted_features`, :meth:`set_internal_state`) do nothing without
    ``input_noise``.
    """

    def __init__(self, params):
        super().__init__(params)
        self.n_state_channels = params.n_state_channels
        self.n_full_out_channels = (
            params.n_state_channels + params.n_diagnostic_channels
        )
        # Dry-air mass fix (models/mass_fix.py) and frozen-soil-moisture fix
        # (models/soil_moisture_fix.py). DIAGNOSTIC ARMS ONLY: each off unless its
        # own params flag is true; with both off nothing below runs and the step
        # is bitwise unchanged.
        self.dry_air_fix = None
        self.soil_moisture_fix = None
        self._fix_inp_state = None
        if bool(_pget(params, "conserve_dry_air", False)):
            self.dry_air_fix = _build_dry_air_fix(params)
        if bool(_pget(params, "conserve_soil_moisture", False)):
            self.soil_moisture_fix = _build_soil_moisture_fix(params)
        # Hydrostatic near-surface Z3 (models/z3_hypso_fix.py, T1). DIAGNOSTIC ARM ONLY; off unless
        # params.z3_hypso_levels is a non-empty list. It reads only the prediction, so it needs no cached input.
        self.z3_hypso_fix = None
        if _pget(params, "z3_hypso_levels", None):
            self.z3_hypso_fix = _build_z3_hypso_fix(params)
        # Input mask (models/input_mask.py, EZ-fluxdiag). DIAGNOSTIC ARM ONLY; off unless
        # params.input_mask_channels is a non-empty list.
        self.input_mask = None
        if _pget(params, "input_mask_channels", None):
            self.input_mask = _build_input_mask(params)

    # --- state-fix hooks -----------------------------------------------------
    # makani's stepper calls, once per predicted step and in this order,
    #   append_unpredicted_features(inp)  ->  model  ->  history_denormalize(yn, target=True)
    # (stepper.py:34/50, :82/100, :125/143; no other callers). The first hook
    # remembers the step's input state; the second corrects the prediction.
    # getattr: instances built without __init__ (the climate-driver tests do this)
    # must behave exactly as before either fix existed.
    def append_unpredicted_features(self, inp, target=False):
        if not target and (getattr(self, "dry_air_fix", None) is not None
                            or getattr(self, "soil_moisture_fix", None) is not None):
            self._fix_inp_state = inp[:, : self.n_state_channels]
        # After the state fixes cache the input: they read the real state (PS, TMQ, soil), never a masked slot.
        input_mask = getattr(self, "input_mask", None)
        if not target and input_mask is not None:
            inp = input_mask(inp)
        # Ensemble noise only. makani sizes the noise state by params.batch_size and concatenates
        # it to the input as is, so a batch of another size (members folded into the batch, a short
        # last batch) fails in torch.cat.
        noise = getattr(self, "input_noise", None)
        if noise is not None and noise.state.shape[0] != inp.shape[0]:
            self._resize_noise(inp.shape[0])
        return super().append_unpredicted_features(inp, target=target)

    # --- ensemble-noise hooks (inert without params.input_noise) -------------------------------
    def _resize_noise(self, batch_size):
        """Redraw the noise at ``batch_size`` rows: a stationary draw, as at the start of a rollout.

        A batch-size change only happens between rollouts, so restarting the noise process there
        is the same as makani's ``update_internal_state(replace_state=True)`` at a rollout start.
        ``inference_mode(False)``: the new buffer must stay a normal tensor, because makani updates
        it in place in training, which refuses an inference tensor.
        """
        with torch.inference_mode(False):
            self.input_noise.update(replace_state=True, batch_size=int(batch_size))

    def set_internal_state(self, state):
        """makani's ``set_internal_state``, also for a tensor state of another batch size.

        Stock ``copy_`` into the current buffer fails when the saved state has a different batch
        size (ensemble validation saves one state per member, see :meth:`_resize_noise`); replace
        the buffer instead. Same-shape states take the stock path unchanged.
        """
        noise = getattr(self, "input_noise", None)
        if noise is not None and torch.is_tensor(state) and state.shape != noise.state.shape:
            with torch.inference_mode(False), torch.no_grad():
                noise.state = state.detach().clone()
            return
        return super().set_internal_state(state)

    def seed_noise(self, seed, batch_size=None):
        """Re-seed the input-noise generators with ``seed`` and zero the noise state, at ``batch_size`` rows.

        Pass the batch size the rollout will use. Without it the state keeps its current size, and a
        rollout of another size resizes it at the first forward (:meth:`_resize_noise`), which takes an
        extra draw from the generator only on the first seeded run: two runs with the same seed then
        differ (12-20 review; tests/sfno_training/test_ensemble_noise_hooks.py).

        One ensemble member per process (``scripts/climate_rollout.py --member-seed``): makani seeds
        every process with ``333 + rank`` terms (``Preprocessor2D.__init__``), which is the same
        for every single-rank rollout, so the members would be identical. makani's ``set_rng``
        puts the GPU generator on ``cuda:<local rank>``; it is rebuilt here on the noise buffer's
        own device, which ``torch.Generator`` sampling requires. Raises without ``input_noise``.
        """
        noise = getattr(self, "input_noise", None)
        if noise is None:
            raise RuntimeError("MEMBER_SEED: the model has no input_noise, so it has no members to seed")
        seed = int(seed)
        noise.set_rng(seed=seed)
        device = noise.state.device
        if device.type == "cuda":
            noise.rng_gpu = torch.Generator(device=device)
            noise.rng_gpu.manual_seed(seed)
        noise.reset(batch_size=batch_size)

    def history_denormalize(self, xn, target=False):
        x = super().history_denormalize(xn, target=target)
        dry_air_fix = getattr(self, "dry_air_fix", None)
        soil_moisture_fix = getattr(self, "soil_moisture_fix", None)
        if target and (dry_air_fix is not None or soil_moisture_fix is not None):
            if self._fix_inp_state is None:
                raise RuntimeError("STATE_FIX: prediction without a cached input state")
            if dry_air_fix is not None:
                x = dry_air_fix(self._fix_inp_state, x)
            if soil_moisture_fix is not None:
                x = soil_moisture_fix(self._fix_inp_state, x)
            self._fix_inp_state = None
        # After the state fixes above: the Z3 replacement reads only T, which they leave unchanged.
        z3_hypso_fix = getattr(self, "z3_hypso_fix", None)
        if target and z3_hypso_fix is not None:
            x = z3_hypso_fix(x)
        return x

    def append_history(self, x1, x2, step, update_state=True):
        # Hard-fail on any shape drift -- plan §2 + Codex round 1 fix #4.
        # x2 must be either:
        #   - n_state_channels      (already-stripped state-only tensor; pass through)
        #   - n_full_out_channels   (full pred from model; strip diagnostic tail)
        # Anything else is a bug somewhere upstream and must crash loudly.
        assert x2.dim() == 4, (
            f"PlasimPreprocessor.append_history expected x2 4D (B, C, H, W), "
            f"got {x2.dim()}D shape {tuple(x2.shape)}"
        )
        assert x2.shape[1] in (self.n_state_channels, self.n_full_out_channels), (
            f"PlasimPreprocessor.append_history: x2 channels must be "
            f"{self.n_state_channels} or {self.n_full_out_channels}, "
            f"got {x2.shape[1]}"
        )
        if x2.shape[1] == self.n_full_out_channels:
            x2 = x2[:, : self.n_state_channels, ...]
        return super().append_history(x1, x2, step, update_state=update_state)
