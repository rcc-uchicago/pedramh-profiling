"""stitch.py — a two-model rollout. A donor model's prediction at chosen levels replaces the primary model's, every step
(STITCH, ``runs/makani_eval/stitch_2026-11-24/prereg.md``).

⚠ DIAGNOSTIC ARM ONLY. This changes what the emulator computes (CLAUDE.md "science is jesswan's"). It is off unless
``climate_rollout.py`` gets ``--donor-ckpt``, and it may not become a default without jesswan's sign-off.

One step of :class:`StitchWrapper`, on the state ``x`` both models share:

    y   = primary(x)                    # incl. its own dry-air fix and Z3 hook, if configured
    y_d = donor(x)
    y[:, idx] <- y_d[:, idx]            # idx: every ``<VAR>_lNN`` channel with NN in the donor levels

and ``y`` is fed back to both. The rollout loop (``climate_driver.stream_rollout``) talks to one preprocessor.
:class:`TwinPreprocessor` gives it the primary's, and repeats the two state-changing calls (the forcing cache and
``append_history``) on the donor's, checking after each call that the two forcing caches are equal.

The primary's Z3 hook runs inside ``primary(x)``, before the splice. That equals "splice, then hook" only if the hook
neither reads nor writes a donor channel; :func:`check_hook_disjoint` refuses otherwise. The same holds for the
dry-air fix, which reads and writes PS and TMQ only.
"""
from __future__ import annotations

import re

import numpy as np
import torch

LEVEL_RE = re.compile(r"^(?P<var>[A-Za-z0-9]+)_l(?P<lev>\d{2})$")

# eval_params keys that must agree between the two runs: the stitched state lives in one z-space, on one grid,
# with one forcing layout, under one autocast.
COMPAT_KEYS = (
    "channel_names", "in_channels", "out_channels", "n_state_channels", "n_diagnostic_channels",
    "n_forcing_channels", "N_in_channels", "N_out_channels", "n_history", "n_future",
    "img_shape_x", "img_shape_y", "img_crop_shape_x", "img_crop_shape_y",
    "history_normalization_mode", "normalization", "add_zenith", "add_grid", "amp_enabled", "amp_dtype",
)
# .npy files that must hold the same array. Compared by content: load_eval_params points the stats at each run
# directory's own copy, so the two paths always differ.
COMPAT_ARRAY_KEYS = (
    "global_means_path", "global_stds_path", "time_means_path", "forcing_means_path", "forcing_stds_path",
    "forcing_global_means_path", "forcing_global_stds_path",
)


class StitchError(RuntimeError):
    pass


def _pget(params, key, default=None):
    get = getattr(params, "get", None)
    if callable(get):
        try:
            return get(key, default)
        except TypeError:
            pass
    return getattr(params, key, default)


def parse_levels(text: str) -> list[int]:
    """``"0-4"`` or ``"0,1,2,3,4"`` -> ``[0, 1, 2, 3, 4]``. Refuses empty, repeated or out-of-range levels."""
    text = text.strip()
    if not text:
        raise ValueError("STITCH: empty --donor-levels")
    if re.fullmatch(r"\d+-\d+", text):
        a, b = (int(s) for s in text.split("-"))
        levels = list(range(a, b + 1))
    else:
        levels = [int(s) for s in text.split(",")]
    if not levels or len(set(levels)) != len(levels) or min(levels) < 0 or max(levels) > 99:
        raise ValueError(f"STITCH: --donor-levels {text!r}: want distinct levels in 0..99")
    return sorted(levels)


def donor_channel_index(channel_names, levels) -> tuple[list[int], list[str]]:
    """Indices and names of every ``<VAR>_lNN`` channel with ``NN`` in ``levels``, in tensor order.

    Refuses a level that some profile variable lacks, so a channel list with a hole cannot pass silently.
    """
    names = list(channel_names)
    by_var: dict[str, set[int]] = {}
    for n in names:
        m = LEVEL_RE.match(n)
        if m:
            by_var.setdefault(m["var"], set()).add(int(m["lev"]))
    if not by_var:
        raise StitchError("STITCH: no <VAR>_lNN channels in channel_names")
    want = set(levels)
    for var, have in sorted(by_var.items()):
        if not want <= have:
            raise StitchError(f"STITCH: {var} lacks levels {sorted(want - have)}")
    idx = [i for i, n in enumerate(names) if LEVEL_RE.match(n) and int(LEVEL_RE.match(n)["lev"]) in want]
    if len(idx) != len(by_var) * len(want):
        raise StitchError(f"STITCH: {len(idx)} channels for {len(by_var)} variables x {len(want)} levels")
    return idx, [names[i] for i in idx]


def check_compatible(primary_params, donor_params) -> None:
    """Refuse a donor whose run differs from the primary's in anything the shared state depends on."""
    bad = []
    for k in COMPAT_KEYS:
        a, b = _pget(primary_params, k), _pget(donor_params, k)
        if a != b:
            bad.append(f"{k}: {str(a)[:60]} != {str(b)[:60]}")
    for k in COMPAT_ARRAY_KEYS:
        a, b = _pget(primary_params, k), _pget(donor_params, k)
        if not a and not b:
            continue
        if not a or not b:
            bad.append(f"{k}: set for one run only")
        elif not np.array_equal(np.load(a), np.load(b)):
            bad.append(f"{k}: contents differ")
    if bad:
        raise StitchError("STITCH_INCOMPATIBLE " + "; ".join(bad))


def check_hook_disjoint(z3_hypso_fix, idx) -> None:
    """The primary's Z3 hook commutes with the splice: it writes no donor channel and gives zero weight to every
    donor T channel."""
    if z3_hypso_fix is None:
        return
    donor = set(int(i) for i in idx)
    if donor & set(z3_hypso_fix.i_z):
        raise StitchError("STITCH_HOOK_OVERLAP: the Z3 hook writes a donor channel")
    M = z3_hypso_fix.M.detach().cpu().numpy()
    for col, i_t in enumerate(z3_hypso_fix.i_t):
        if i_t in donor and np.any(M[:, col] != 0):
            raise StitchError(f"STITCH_HOOK_OVERLAP: the Z3 hook reads donor channel {i_t}")


def check_dry_air_disjoint(dry_air_fix, idx) -> None:
    if dry_air_fix is None:
        return
    if {dry_air_fix.i_ps, dry_air_fix.i_q} & set(int(i) for i in idx):
        raise StitchError("STITCH_DRYAIR_OVERLAP: PS or TMQ is a donor channel")


def _same_cache(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and torch.equal(a, b)


class TwinPreprocessor:
    """The primary's preprocessor, as seen by the rollout loop, with the donor's kept in step.

    Every attribute read goes to the primary's. ``cache_unpredicted_features`` and ``append_history``, the two calls
    that change preprocessor state, also go to the donor's, and the two forcing caches must then be equal.
    """

    def __init__(self, primary, donor):
        object.__setattr__(self, "primary", primary)
        object.__setattr__(self, "donor", donor)

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def __setattr__(self, name, value):
        raise StitchError(f"STITCH: TwinPreprocessor.{name} is read-only")

    def _check(self, where, target=True):
        """The input-forcing cache, and (``target``) the chunk's target-forcing cache, are equal in both."""
        p, d = self.primary, self.donor
        if p.training or d.training:
            raise StitchError(f"STITCH_TRAINING_MODE at {where}")
        same = _same_cache(p.unpredicted_inp_eval, d.unpredicted_inp_eval)
        if target:
            same = same and _same_cache(p.unpredicted_tar_eval, d.unpredicted_tar_eval)
        if not same:
            raise StitchError(f"STITCH_CACHE_DIVERGED at {where}")

    def cache_unpredicted_features(self, x, y, xz=None, yz=None):
        self.donor.cache_unpredicted_features(x, y, xz, yz)
        out = self.primary.cache_unpredicted_features(x, y, xz, yz)
        self._check("cache_unpredicted_features")
        return out

    def append_history(self, x1, x2, step, update_state=True):
        # append_history copies one target frame into the input cache and leaves the target cache alone
        self.donor.append_history(x1, x2, step, update_state=update_state)
        out = self.primary.append_history(x1, x2, step, update_state=update_state)
        self._check("append_history", target=False)
        return out


class StitchWrapper(torch.nn.Module):
    """``primary``'s prediction with ``donor``'s at channels ``idx`` (see the module docstring)."""

    def __init__(self, primary, donor, idx):
        super().__init__()
        if primary is donor:
            raise StitchError("STITCH: primary and donor are the same object; build two wrappers")
        if primary.preprocessor is donor.preprocessor:
            raise StitchError("STITCH: primary and donor share a preprocessor")
        self.primary = primary
        self.donor = donor
        self.register_buffer("idx", torch.as_tensor(list(idx), dtype=torch.long), persistent=False)
        if self.idx.numel() == 0 or len(set(self.idx.tolist())) != self.idx.numel():
            raise StitchError("STITCH: donor channel index is empty or repeated")
        check_hook_disjoint(getattr(primary.preprocessor, "z3_hypso_fix", None), self.idx.tolist())
        check_dry_air_disjoint(getattr(primary.preprocessor, "dry_air_fix", None), self.idx.tolist())
        self.preprocessor = TwinPreprocessor(primary.preprocessor, donor.preprocessor)

    def forward(self, inp):
        y = self.primary(inp)
        y_d = self.donor(inp)
        if y_d.shape != y.shape:
            raise StitchError(f"STITCH: donor prediction {tuple(y_d.shape)} != primary {tuple(y.shape)}")
        idx = self.idx.to(y.device)
        out = y.clone()
        out[:, idx] = y_d[:, idx].to(out.dtype)
        return out
