"""Hydrostatic near-surface Z3 — replace the model's Z3 at chosen levels with the value computed from the same
prediction's temperature column (T1, ``runs/makani_eval/longroll_2026-11-11/prereg_E2_T1_2026-11-13.md``).

⚠ DIAGNOSTIC ARM ONLY. This changes what the model computes (CLAUDE.md "science is jesswan's"). It is off unless
``params.z3_hypso_levels`` is a non-empty list, and it may not become a default without jesswan's sign-off.

The formula is D1 of the long-roll study (``runs/makani_eval/longroll_2026-11-11/z3_hypso.py``), unchanged:

    Z3_j  <-  C_Z3_j + Σ_k M_jk (T_k - C_T_k)

``M`` is the (R/g)-weighted trapezoid in ln σ from the surface (σ = 1, which carries T_l17) up to level ``j``, with
σ_k = lev_k / 1000 hPa from the pack's level table, and ``C`` is the pack's 2015-2044 time mean
(``stats/time_means.npy``). The per-cell offset ``C_Z3_j - M_j · C_T`` comes from training years only. The
replacement uses only the prediction's own T: no cached input, no spatial reduction (pointwise per column, like
``SoilMoistureFix``), so no ``h/w_parallel_size`` restriction.

D1 is exact physics only at the σ-like levels near the surface; at hybrid levels it omits the PS term. T1 uses
l15-l17, where its 6-hourly error is below the model's own (prereg).

Physical values are computed in float64; the replaced channels are written back in z-space in the prediction's
dtype, promoted to at least float32. All other channels come back unchanged after that promotion.
"""
from __future__ import annotations

import numpy as np
import torch

from sfno_training.models.mass_fix import _stats_rows

R_OVER_G = 287.05 / 9.80665   # m/K, the study's constant (z3_hypso.R_OVER_G)
NLEV = 18


def thickness_weights(lev_hpa) -> np.ndarray:
    """(18, 18) matrix ``M`` with dZ_j = M[j] · T, T = (T_l00 .. T_l17), in m per K.

    Verbatim ``z3_hypso.thickness_weights``: the trapezoid in ln σ from level ``j`` down to the surface node
    (σ = 1), which carries T_l17.
    """
    ls = np.append(np.log(np.asarray(lev_hpa, np.float64) / 1000.0), 0.0)
    w = np.zeros((NLEV, NLEV + 1))
    for j in range(NLEV):
        for k in range(j, NLEV):
            d = ls[k + 1] - ls[k]
            w[j, k] += d / 2
            w[j, k + 1] += d / 2
    w[:, NLEV - 1] += w[:, NLEV]      # the surface node carries T_l17
    return R_OVER_G * w[:, :NLEV]


def pack_level_hpa(pack) -> list:
    """The pack's 18 level pressures (hPa) from ``<pack>/metadata/data.json``: ``scripts/climate_rollout.py``'s
    ``pack_level_hpa``, repeated here so training resolves the hook's levels the same way the rollouts do
    (``test_z3_hypso_training.py`` checks the two agree)."""
    import json
    from pathlib import Path

    meta = json.loads((Path(pack) / "metadata" / "data.json").read_text())
    if "sigma" not in meta["attrs"].get("level_coordinate", ""):
        raise ValueError(f"Z3_HYPSO: level_coordinate {meta['attrs'].get('level_coordinate')!r} is not sigma-like")
    table = sorted(meta["attrs"]["level_table"], key=lambda e: int(e["index"]))
    return [float(e["exact_dataset_suffix"]) for e in table]


def check_levels(lev_hpa) -> np.ndarray:
    """The pack's 18 level pressures (hPa), checked as ``z3_hypso.level_table`` does."""
    lev = np.asarray(lev_hpa, np.float64).reshape(-1)
    if lev.shape != (NLEV,) or not np.all(np.diff(lev) > 0) or not 900.0 <= lev[-1] <= 1000.0:
        raise ValueError(f"Z3_HYPSO_FIX: level table {lev} is not 18 increasing levels ending in 900-1000 hPa")
    return lev


class Z3HypsoFix:
    """Callable ``pred_z -> pred_z`` with Z3 at ``levels`` replaced by D1 of the prediction's own T column.

    ``pred_z`` ``(B, C_out, H, W)``: the prediction, z-space, in ``channel_names`` order.

    Pointwise per column and per batch row, so ensemble members folded into the batch dimension
    are corrected independently.
    """

    def __init__(self, *, channel_names, global_means, global_stds, time_means, lev_hpa, levels,
                 stats_index=None):
        """``channel_names``: the model's output channels, in tensor order. ``time_means``: the pack's time-mean
        file, ``(1, C, H, W)`` or ``(C, H, W)``, as wide as the stats. ``stats_index``: the run's ``out_channels``
        (same rule as ``DryAirFix``)."""
        names = list(channel_names)
        levels = sorted({int(j) for j in levels})
        if not levels or levels[0] < 0 or levels[-1] >= NLEV:
            raise ValueError(f"Z3_HYPSO_FIX: levels {levels} not in 0..{NLEV - 1}")
        t_names = [f"T_l{k:02d}" for k in range(NLEV)]
        z_names = [f"Z3_l{j:02d}" for j in levels]
        for n in t_names + z_names:
            if n not in names:
                raise ValueError(f"Z3_HYPSO_FIX: channel {n} not in channel_names")
        self.levels = levels
        self.i_t = [names.index(n) for n in t_names]
        self.i_z = [names.index(n) for n in z_names]

        mu = np.asarray(global_means, dtype=np.float64).reshape(-1)
        sd = np.asarray(global_stds, dtype=np.float64).reshape(-1)
        if mu.size != sd.size:
            raise ValueError(f"Z3_HYPSO_FIX: means have {mu.size} channels, stds {sd.size}")
        try:
            rows = _stats_rows(len(names), mu.size, stats_index)
        except ValueError as exc:      # _stats_rows words its refusals for the dry-air fix
            raise ValueError(f"Z3_HYPSO_FIX: {exc}") from None
        tm = np.asarray(time_means, dtype=np.float64)
        if tm.ndim == 4:
            if tm.shape[0] != 1:
                raise ValueError(f"Z3_HYPSO_FIX: time means of shape {tm.shape}")
            tm = tm[0]
        if tm.ndim != 3 or tm.shape[0] != mu.size:
            raise ValueError(f"Z3_HYPSO_FIX: time means of shape {tm.shape} for {mu.size}-channel stats")

        M = thickness_weights(check_levels(lev_hpa))[levels]          # (L, 18)
        rt = [rows[i] for i in self.i_t]
        rz = [rows[i] for i in self.i_z]
        c_t = tm[rt]                                                    # (18, H, W)
        offset = tm[rz] - np.einsum("jk,khw->jhw", M, c_t)              # (L, H, W): C_Z3 - M · C_T
        sd_t, sd_z = sd[rt], sd[rz]
        if not (np.isfinite(sd_t).all() and (sd_t > 0).all() and np.isfinite(sd_z).all() and (sd_z > 0).all()):
            raise ValueError("Z3_HYPSO_FIX: a T or Z3 global std is not finite and positive")
        self.M = torch.as_tensor(M, dtype=torch.float64)
        self.offset = torch.as_tensor(offset, dtype=torch.float64)
        self.mu_t = torch.as_tensor(mu[rt], dtype=torch.float64)
        self.sd_t = torch.as_tensor(sd_t, dtype=torch.float64)
        self.mu_z = torch.as_tensor(mu[rz], dtype=torch.float64)
        self.sd_z = torch.as_tensor(sd_z, dtype=torch.float64)
        self._on = {}                                                   # device -> the tensors above, moved once

    def _tensors(self, device):
        key = str(device)
        if key not in self._on:
            self._on[key] = tuple(t.to(device) for t in (self.M, self.offset, self.mu_t, self.sd_t,
                                                         self.mu_z, self.sd_z))
        return self._on[key]

    def __call__(self, pred_z: torch.Tensor) -> torch.Tensor:
        if tuple(pred_z.shape[-2:]) != tuple(self.offset.shape[-2:]):
            raise ValueError(f"Z3_HYPSO_FIX: grid {tuple(pred_z.shape[-2:])} != time means "
                             f"{tuple(self.offset.shape[-2:])}")
        M, offset, mu_t, sd_t, mu_z, sd_z = self._tensors(pred_z.device)
        t = pred_z[:, self.i_t].to(torch.float64) * sd_t[None, :, None, None] + mu_t[None, :, None, None]
        z = torch.einsum("jk,bkhw->bjhw", M, t) + offset[None]
        out_dtype = torch.promote_types(pred_z.dtype, torch.float32)
        out = pred_z.to(out_dtype).clone()
        out[:, self.i_z] = ((z - mu_z[None, :, None, None]) / sd_z[None, :, None, None]).to(out_dtype)
        return out
