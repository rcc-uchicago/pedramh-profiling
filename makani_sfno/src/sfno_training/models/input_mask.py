"""Input mask — the network never reads the named state channels. Before every model call (training, validation and
rollouts) their input slot is overwritten with the channel's per-cell time mean, in z-space. They are still predicted
and still scored, so they act as diagnostics without changing the channel layout or ``n_diagnostic_channels``
(EZ-fluxdiag, ``runs/makani_eval/ez_fluxdiag_2026-12-04/PREREG.md``).

⚠ DIAGNOSTIC ARM ONLY. This changes what the model computes. It is off unless ``params.input_mask_channels`` is a
non-empty list.

The fill is the pack's 2015-2044 time mean (``stats/time_means.npy``), which carries no information about the current
state. The prediction for a masked channel is still appended to the history as usual, and the next model call masks
it again, so a masked channel's own prediction never feeds back. Only state channels can be masked, and only with
``n_history`` 0, where the model input is the state channels in ``channel_names`` order followed by the forcings.
"""
from __future__ import annotations

import numpy as np
import torch

from sfno_training.models.mass_fix import _stats_rows


class InputMask:
    """Callable ``inp_z -> inp_z`` with the masked channels' input slots set to their z-space time mean.

    ``inp_z`` ``(B, C_in, H, W)``: the step's input, z-space, state channels first (``channel_names[:n_state]``).
    """

    def __init__(self, *, channel_names, n_state, names, global_means, global_stds, time_means, stats_index=None):
        all_names = list(channel_names)
        state = all_names[: int(n_state)]
        names = list(dict.fromkeys(names))
        if not names:
            raise ValueError("INPUT_MASK: no channels to mask")
        missing = [n for n in names if n not in state]
        if missing:
            raise ValueError(f"INPUT_MASK: {missing} are not state channels; only fed-back channels can be masked")
        self.names = sorted(names, key=state.index)
        self.idx = [state.index(n) for n in self.names]

        mu = np.asarray(global_means, dtype=np.float64).reshape(-1)
        sd = np.asarray(global_stds, dtype=np.float64).reshape(-1)
        if mu.size != sd.size:
            raise ValueError(f"INPUT_MASK: means have {mu.size} channels, stds {sd.size}")
        try:
            rows = _stats_rows(len(all_names), mu.size, stats_index)
        except ValueError as exc:      # _stats_rows words its refusals for the dry-air fix
            raise ValueError(f"INPUT_MASK: {exc}") from None
        tm = np.asarray(time_means, dtype=np.float64)
        if tm.ndim == 4:
            if tm.shape[0] != 1:
                raise ValueError(f"INPUT_MASK: time means of shape {tm.shape}")
            tm = tm[0]
        if tm.ndim != 3 or tm.shape[0] != mu.size:
            raise ValueError(f"INPUT_MASK: time means of shape {tm.shape} for {mu.size}-channel stats")
        r = [rows[i] for i in self.idx]
        if not (np.isfinite(sd[r]).all() and (sd[r] > 0).all()):
            raise ValueError("INPUT_MASK: a masked channel's global std is not finite and positive")
        fill = (tm[r] - mu[r][:, None, None]) / sd[r][:, None, None]          # (L, H, W)
        if not np.isfinite(fill).all():
            raise ValueError("INPUT_MASK: a masked channel's time mean is not finite")
        self.fill = torch.as_tensor(fill, dtype=torch.float64)
        self._on = {}                                                         # (device, dtype) -> fill, moved once

    def __call__(self, inp_z: torch.Tensor) -> torch.Tensor:
        if tuple(inp_z.shape[-2:]) != tuple(self.fill.shape[-2:]):
            raise ValueError(f"INPUT_MASK: grid {tuple(inp_z.shape[-2:])} != time means "
                             f"{tuple(self.fill.shape[-2:])}")
        key = (str(inp_z.device), inp_z.dtype)
        if key not in self._on:
            self._on[key] = self.fill.to(device=inp_z.device, dtype=inp_z.dtype)
        out = inp_z.clone()
        out[:, self.idx] = self._on[key].unsqueeze(0).expand(inp_z.shape[0], -1, -1, -1)
        return out
