"""Hydrostatic near-surface Z3 — replace the model's Z3 at chosen levels with the value computed from the same
prediction's temperature column (T1, ``runs/makani_eval/longroll_2026-11-11/prereg_E2_T1_2026-11-13.md``), or, in
the D2 mode, from its temperature, humidity and surface pressure (T2, ``prereg_T2_2026-11-17.md``).

⚠ DIAGNOSTIC ARM ONLY. This changes what the model computes (CLAUDE.md "science is jesswan's"). It is off unless
``params.z3_hypso_levels`` is a non-empty list, and it may not become a default without jesswan's sign-off.

The default formula is D1 of the long-roll study (``runs/makani_eval/longroll_2026-11-11/z3_hypso.py``), unchanged:

    Z3_j  <-  C_Z3_j + Σ_k M_jk (T_k - C_T_k)

``M`` is the (R/g)-weighted trapezoid in ln σ from the surface (σ = 1, which carries T_l17) up to level ``j``, with
σ_k = lev_k / 1000 hPa from the pack's level table, and ``C`` is the pack's 2015-2044 time mean
(``stats/time_means.npy``). The per-cell offset ``C_Z3_j - M_j · C_T`` comes from training years only. The
replacement uses only the prediction's own T: no cached input, no spatial reduction (pointwise per column, like
``SoilMoistureFix``), so no ``h/w_parallel_size`` restriction.

D1 is exact physics only at the σ-like levels near the surface; at hybrid levels it omits the PS term. T1 uses
l15-l17, where its 6-hourly error is below the model's own (prereg).

The D2 mode (``d2_stats`` given) adds the two terms D1 leaves out, as ``d2_6h.assemble`` in
``runs/makani_eval/z3_shortcuts_2026-11-17/`` does, unchanged:

    Z3_j  <-  D1_j + r̄_j + (m_j - m̄_j) + f_j (x - x̄)
    m_j = Σ_k M_jk · 0.608 · T_k · q_k,   q_k = max(RELHUM_k, 0) / 100 · qsat(T_k, σ_k · PS)   (moisture, Tv)
    x   = (R/g) · T_l17 · ln(PS / C_PS)                                                      (hybrid PS term)

``r̄``, ``m̄``, ``x̄`` (per cell) and ``f_j`` are that study's training-year fit (``d2_train_stats.npz``). D2 reads the
prediction's own RELHUM and PS, the PS after any dry-air fix, so it couples Z3 to the predicted PS.

The mixed mode (``d2_levels``, a proper subset of ``levels``; T2c, ``prereg_addendum_2026-11-19.md``) adds the D2
terms at ``d2_levels`` only and leaves D1 at the other levels. Without ``d2_levels``, D2 covers every level, and that
path is T2's code unchanged.

Physical values are computed in float64; the replaced channels are written back in z-space in the prediction's
dtype, promoted to at least float32. All other channels come back unchanged after that promotion.
"""
from __future__ import annotations

import numpy as np
import torch

from sfno_training.models.mass_fix import _stats_rows

R_OVER_G = 287.05 / 9.80665   # m/K, the study's constant (z3_hypso.R_OVER_G)
NLEV = 18
ZVIR = 0.608                  # z3_shortcuts.ZVIR: E3SM zvir = rh2o / rair - 1
EPS_W = 0.622                 # z3_shortcuts.EPS_W: E3SM epsilo = mwh2o / mwdry
D2_KEYS = ("xbar", "mbar", "rbar", "f")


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


def check_levels(lev_hpa) -> np.ndarray:
    """The pack's 18 level pressures (hPa), checked as ``z3_hypso.level_table`` does."""
    lev = np.asarray(lev_hpa, np.float64).reshape(-1)
    if lev.shape != (NLEV,) or not np.all(np.diff(lev) > 0) or not 900.0 <= lev[-1] <= 1000.0:
        raise ValueError(f"Z3_HYPSO_FIX: level table {lev} is not 18 increasing levels ending in 900-1000 hPa")
    return lev


def qsat(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Saturation specific humidity [kg/kg] at T [K], p [Pa]: ``z3_shortcuts.qsat`` (E3SM's form, Bolton's e_s,
    capped at p/2)."""
    tc = t - 273.15
    es = torch.minimum(611.2 * torch.exp(17.67 * tc / (tc + 243.5)), 0.5 * p)
    return EPS_W * es / (p - (1.0 - EPS_W) * es)


class Z3HypsoFix:
    """Callable ``pred_z -> pred_z`` with Z3 at ``levels`` replaced by D1 (or D2) of the prediction's own column.

    ``pred_z`` ``(B, C_out, H, W)``: the prediction, z-space, in ``channel_names`` order.
    """

    def __init__(self, *, channel_names, global_means, global_stds, time_means, lev_hpa, levels,
                 stats_index=None, d2_stats=None, d2_levels=None):
        """``channel_names``: the model's output channels, in tensor order. ``time_means``: the pack's time-mean
        file, ``(1, C, H, W)`` or ``(C, H, W)``, as wide as the stats. ``stats_index``: the run's ``out_channels``
        (same rule as ``DryAirFix``). ``d2_stats``: a mapping with ``xbar`` (H, W), ``mbar`` and ``rbar``
        (18, H, W) and ``f`` (18,); given, the fix computes D2 instead of D1. ``d2_levels`` (needs ``d2_stats``):
        the levels that get D2; the rest of ``levels`` keep D1. Omitted, or equal to ``levels``, means all."""
        names = list(channel_names)
        levels = sorted({int(j) for j in levels})
        if not levels or levels[0] < 0 or levels[-1] >= NLEV:
            raise ValueError(f"Z3_HYPSO_FIX: levels {levels} not in 0..{NLEV - 1}")
        if d2_levels is not None:
            if d2_stats is None:
                raise ValueError("Z3_HYPSO_FIX: d2_levels needs d2_stats")
            d2_levels = sorted({int(j) for j in d2_levels})
            if not d2_levels or not set(d2_levels) <= set(levels):
                raise ValueError(f"Z3_HYPSO_FIX: d2_levels {d2_levels} is not a non-empty subset of levels {levels}")
        t_names = [f"T_l{k:02d}" for k in range(NLEV)]
        z_names = [f"Z3_l{j:02d}" for j in levels]
        rh_names = [f"RELHUM_l{k:02d}" for k in range(NLEV)] + ["PS"] if d2_stats is not None else []
        for n in t_names + z_names + rh_names:
            if n not in names:
                raise ValueError(f"Z3_HYPSO_FIX: channel {n} not in channel_names")
        self.levels = levels
        self.d2_levels = [] if d2_stats is None else (levels if d2_levels is None else d2_levels)
        self.mode = "D1" if d2_stats is None else ("D2" if self.d2_levels == levels else "D1+D2")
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

        lev = check_levels(lev_hpa)
        M = thickness_weights(lev)[levels]                              # (L, 18)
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
        self._d2_pos = [levels.index(j) for j in self.d2_levels]        # rows of z that get the D2 terms
        self._d2 = None if d2_stats is None else self._d2_setup(names, mu, sd, rows, tm, lev, d2_stats)
        self._d2_on = {}

    def _d2_setup(self, names, mu, sd, rows, tm, lev, d2_stats):
        """D2's extra channels, climatological PS and training-year terms, checked and held in float64."""
        missing = [k for k in D2_KEYS if k not in d2_stats]
        if missing:
            raise ValueError(f"Z3_HYPSO_FIX: d2_stats lacks {missing}")
        st = {k: np.asarray(d2_stats[k], dtype=np.float64) for k in D2_KEYS}
        grid = tm.shape[1:]
        want = {"xbar": grid, "mbar": (NLEV,) + grid, "rbar": (NLEV,) + grid, "f": (NLEV,)}
        for k, shape in want.items():
            if st[k].shape != shape:
                raise ValueError(f"Z3_HYPSO_FIX: d2_stats {k} of shape {st[k].shape}, want {shape}")
            if not np.isfinite(st[k]).all():
                raise ValueError(f"Z3_HYPSO_FIX: d2_stats {k} is not finite")
        self.i_rh = [names.index(f"RELHUM_l{k:02d}") for k in range(NLEV)]
        self.i_ps = names.index("PS")
        rrh, rps = [rows[i] for i in self.i_rh], rows[self.i_ps]
        c_ps = tm[rps]
        if not (np.isfinite(c_ps).all() and (c_ps > 0).all()):
            raise ValueError("Z3_HYPSO_FIX: the time-mean PS is not finite and positive")
        if not (np.isfinite(sd[rrh]).all() and (sd[rrh] > 0).all() and np.isfinite(sd[rps]) and sd[rps] > 0):
            raise ValueError("Z3_HYPSO_FIX: a RELHUM or PS global std is not finite and positive")
        lv = self.d2_levels                                             # == self.levels unless mixed
        out = {"sig": lev / 1000.0, "c_ps": c_ps, "rbar": st["rbar"][lv], "mbar": st["mbar"][lv],
               "xbar": st["xbar"], "f": st["f"][lv], "mu_rh": mu[rrh], "sd_rh": sd[rrh],
               "mu_ps": np.float64(mu[rps]), "sd_ps": np.float64(sd[rps])}
        if self.mode == "D1+D2":
            out["M2"] = self.M.numpy()[self._d2_pos]                    # the thickness rows of the D2 levels
        return out

    def _tensors(self, device):
        key = str(device)
        if key not in self._on:
            self._on[key] = tuple(t.to(device) for t in (self.M, self.offset, self.mu_t, self.sd_t,
                                                         self.mu_z, self.sd_z))
        return self._on[key]

    def _d2_tensors(self, device):
        key = str(device)
        if key not in self._d2_on:
            self._d2_on[key] = {k: torch.as_tensor(v, dtype=torch.float64).to(device) for k, v in self._d2.items()}
        return self._d2_on[key]

    def __call__(self, pred_z: torch.Tensor) -> torch.Tensor:
        if tuple(pred_z.shape[-2:]) != tuple(self.offset.shape[-2:]):
            raise ValueError(f"Z3_HYPSO_FIX: grid {tuple(pred_z.shape[-2:])} != time means "
                             f"{tuple(self.offset.shape[-2:])}")
        M, offset, mu_t, sd_t, mu_z, sd_z = self._tensors(pred_z.device)
        t = pred_z[:, self.i_t].to(torch.float64) * sd_t[None, :, None, None] + mu_t[None, :, None, None]
        z = torch.einsum("jk,bkhw->bjhw", M, t) + offset[None]
        if self._d2 is not None:
            # the summation order of d2_6h.assemble: D1 + r̄, then + (m - m̄), then + f (x - x̄)
            d = self._d2_tensors(pred_z.device)
            rh = pred_z[:, self.i_rh].to(torch.float64) * d["sd_rh"][None, :, None, None] \
                + d["mu_rh"][None, :, None, None]
            ps = pred_z[:, self.i_ps].to(torch.float64) * d["sd_ps"] + d["mu_ps"]          # (B, H, W)
            q = torch.clamp(rh, min=0.0) / 100.0 * qsat(t, d["sig"][None, :, None, None] * ps[:, None])
            mixed = self.mode == "D1+D2"
            m = torch.einsum("jk,bkhw->bjhw", d["M2"] if mixed else M, ZVIR * t * q)
            x = R_OVER_G * t[:, NLEV - 1] * torch.log(ps / d["c_ps"][None])
            zd = z[:, self._d2_pos] if mixed else z
            zd = zd + d["rbar"][None]
            zd = zd + (m - d["mbar"][None])
            zd = zd + d["f"][None, :, None, None] * (x - d["xbar"][None])[:, None]
            if mixed:
                z[:, self._d2_pos] = zd                                 # the D1 rows stay as computed above
            else:
                z = zd
        out_dtype = torch.promote_types(pred_z.dtype, torch.float32)
        out = pred_z.to(out_dtype).clone()
        out[:, self.i_z] = ((z - mu_z[None, :, None, None]) / sd_z[None, :, None, None]).to(out_dtype)
        return out
