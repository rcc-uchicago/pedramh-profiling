"""Warm start of a noise-conditioned (ensemble) fine-tune from a deterministic checkpoint.

The ensemble fine-tune makes members differ with makani's own input noise in ``concatenate`` mode
(``params.input_noise``, built in makani's ``Preprocessor2D.__init__``): every model call appends ``n_channels``
channels of spherical noise to the input, so the SFNO is built with ``N_in_channels = n_state + n_forcing +
n_channels`` (makani ``Driver._set_data_shapes``, ``params.n_noise_chan``). A deterministic checkpoint has no
weights for those channels.

:func:`expand_input_channels` adds them with ZERO weights. The makani SFNO reads its input in exactly two layers,
both pointwise and linear in the input (makani ``SphericalFourierNeuralOperatorNet``):

  - ``encoder.fwd.0`` -- the first 1x1 conv of the ``EncoderDecoder`` encoder;
  - ``residual_transform`` -- the big-skip 1x1 conv that ``forward`` applies to the raw input.

With zero weights on the new channels, both layers return the same values whatever the noise is, so the expanded
model reproduces the source model for any noise draw (not only zero noise). Training then grows those weights from
zero.

The new channels are appended LAST. That matches makani's layout only with ``n_history == 0`` and no static
features (``Preprocessor2D._append_channels`` builds ``[state | forcing | noise]`` per history step and
``add_static_features`` appends after it). ``PlasimTrainer._set_data_shapes`` asserts both, so for our runs the
noise is always the last ``n_channels`` input columns.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Iterable, Mapping, Optional, Sequence, Union

import torch

# State-dict key suffixes of the makani SFNO layers that read the model input (see the module docstring).
INPUT_LAYER_SUFFIXES = ("encoder.fwd.0.weight", "residual_transform.weight")

# Top-level checkpoint entries widening invalidates: the optimizer moments of the input layers keep the old
# width, so restoring them into the widened model fails (or, worse, misaligns). Everything else is carried over.
DROPPED_CHECKPOINT_KEYS = ("optimizer_state_dict",)


def _matches(key: str, suffix: str) -> bool:
    """``key`` is ``suffix`` or ends with ``.<suffix>`` (so a ``decoder.`` key never matches ``encoder.``)."""
    return key == suffix or key.endswith("." + suffix)


def _copy_metadata(src: Mapping, dst: "OrderedDict") -> "OrderedDict":
    """Carry ``state_dict._metadata`` over; ``load_state_dict`` reads module versions from it."""
    meta = getattr(src, "_metadata", None)
    if meta is not None:
        dst._metadata = type(meta)(meta)
    return dst


def input_layer_keys(state_dict: Mapping[str, torch.Tensor],
                     layer_hint: Union[None, str, Sequence[str]] = None) -> tuple[list[str], int]:
    """The keys of the input-reading weights in ``state_dict`` and their shared input width.

    ``layer_hint``: a key or key suffix, or a list of them; each must match. Default: the makani SFNO's
    :data:`INPUT_LAYER_SUFFIXES` when the encoder key is there (``residual_transform`` is absent when ``big_skip``
    is off); for any other model, the first weight with an input dimension in state-dict order, which is module
    registration order -- right for a plain encoder-first network, so pass ``layer_hint`` for anything else.
    Refuses weights that disagree on the input width: they all read the same input.
    """
    if layer_hint is None:
        keys = [k for k in state_dict if any(_matches(k, h) for h in INPUT_LAYER_SUFFIXES)]
        if not any(_matches(k, INPUT_LAYER_SUFFIXES[0]) for k in keys):
            first = next((k for k, v in state_dict.items() if torch.is_tensor(v) and v.dim() >= 2), None)
            if first is None:
                raise KeyError("WARMSTART: no weight with an input dimension in the state dict")
            keys = [first]
    else:
        hints: Iterable[str] = (layer_hint,) if isinstance(layer_hint, str) else tuple(layer_hint)
        wanted = set()
        for h in hints:
            # an exact key names one layer; anything else is a suffix
            hit = [h] if h in state_dict else [k for k in state_dict if _matches(k, h)]
            if not hit:
                raise KeyError(f"WARMSTART: no state-dict key is or ends with {h!r}")
            wanted.update(hit)
        keys = [k for k in state_dict if k in wanted]
    widths = {}
    for k in keys:
        w = state_dict[k]
        if not torch.is_tensor(w) or w.dim() < 2:
            raise ValueError(f"WARMSTART: {k} is not a weight with an input dimension: "
                             f"{getattr(w, 'shape', type(w))}")
        widths[k] = int(w.shape[1])
    if len(set(widths.values())) != 1:
        raise ValueError(f"WARMSTART: the input layers disagree on the input width: {widths}")
    return keys, next(iter(widths.values()))


def expand_input_channels(state_dict: Mapping[str, torch.Tensor], n_new_channels: int,
                          layer_hint: Union[None, str, Sequence[str]] = None) -> "OrderedDict[str, torch.Tensor]":
    """A copy of ``state_dict`` whose input layers read ``n_new_channels`` more channels, with zero weights.

    Only the input-layer weights are new tensors (the source's columns, then zeros); every other entry is the
    source's own tensor, and ``state_dict`` itself is not modified. Works for the model state and for the EMA
    shadow alike (both are keyed ``model.<module>...``). ``n_new_channels == 0`` returns a plain copy.
    """
    n = int(n_new_channels)
    if n < 0:
        raise ValueError(f"WARMSTART: n_new_channels={n_new_channels} must be >= 0")
    out = _copy_metadata(state_dict, OrderedDict(state_dict))
    if n == 0:
        return out
    keys, _ = input_layer_keys(state_dict, layer_hint)
    for k in keys:
        w = state_dict[k]
        zeros = w.new_zeros((w.shape[0], n, *w.shape[2:]))
        out[k] = torch.cat([w.detach(), zeros], dim=1)
    return out


def check_expansion(src: Mapping[str, torch.Tensor], out: Mapping[str, torch.Tensor], n_new_channels: int,
                    layer_hint: Union[None, str, Sequence[str]] = None) -> list[str]:
    """Exact structural check of :func:`expand_input_channels`; returns the problems found (empty = exact).

    Each input layer must hold the source's columns bit for bit followed by exact zeros, and every other entry
    must equal the source bit for bit. That is what makes the expanded model equal the source for any noise.
    """
    problems = []
    if set(src) != set(out):
        problems.append(f"key sets differ: only in src {sorted(set(src) - set(out))[:5]}, "
                        f"only in out {sorted(set(out) - set(src))[:5]}")
    keys, width = input_layer_keys(src, layer_hint)
    n = int(n_new_channels)
    for k in src:
        if k not in out:
            continue
        a, b = src[k], out[k]
        if k in keys:
            if tuple(b.shape) != (a.shape[0], width + n, *a.shape[2:]):
                problems.append(f"{k}: shape {tuple(b.shape)}, expected {(a.shape[0], width + n, *a.shape[2:])}")
            elif not torch.equal(b[:, :width], a):
                problems.append(f"{k}: source columns changed")
            elif n and bool((b[:, width:] != 0).any()):
                problems.append(f"{k}: new columns are not all zero")
        elif torch.is_tensor(a) and not (torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)):
            problems.append(f"{k}: changed")
    return problems


def ema_model_state(model_state: Mapping[str, torch.Tensor],
                    ema_state: Mapping[str, torch.Tensor]) -> "OrderedDict[str, torch.Tensor]":
    """``model_state`` with every EMA-shadowed entry replaced by its shadow, cast to the model's dtype.

    The same substitution ``EMAModel.export_model_state`` (``trainer/ema.py``) makes for ``best_ckpt_ema``: the
    shadow covers the trainable parameters, buffers come from ``model_state``. Refuses a shadow key the model
    state lacks, or a shape mismatch.
    """
    out = _copy_metadata(model_state, OrderedDict(model_state))
    for k, v in ema_state.items():
        if k not in model_state:
            raise KeyError(f"WARMSTART: EMA key {k!r} is not in model_state")
        ref = model_state[k]
        if tuple(v.shape) != tuple(ref.shape):
            raise ValueError(f"WARMSTART: EMA {k} has shape {tuple(v.shape)}, model {tuple(ref.shape)}")
        out[k] = v.detach().to(dtype=ref.dtype).clone()
    return out


def build_warmstart_checkpoint(ckpt: Mapping, n_new_channels: int, *, use_ema: bool = False,
                               layer_hint: Union[None, str, Sequence[str]] = None,
                               source: Optional[str] = None) -> dict:
    """The source checkpoint with its input layers widened, for the fine-tune's ``pretrained_checkpoint_path``.

    ``use_ema``: start from the EMA weights (``ckpt["ema_state"]`` substituted into ``model_state``) instead of
    the raw ones. Any ``ema_state`` is widened at the same keys as the model, so the file stays self-consistent.
    Every other top-level entry (``comm_grid``, which makani validates on load, counters, scheduler, loss and
    ``ema_*`` bookkeeping) is carried over unchanged; only :data:`DROPPED_CHECKPOINT_KEYS` are removed.
    PlasimTrainer's warm start reads ``model_state`` alone (``PlasimTrainer.__init__`` restores with
    optimizer/scheduler/counters ``None``). makani's stock ``pretrained`` path would also restore the scheduler and
    counters unless ``load_scheduler``/``load_counters`` are false. ``warmstart_ensemble`` records what was done.
    """
    if "model_state" not in ckpt:
        raise KeyError("WARMSTART: checkpoint has no model_state")
    model_state = ckpt["model_state"]
    ema_state = ckpt.get("ema_state")
    if use_ema:
        if ema_state is None:
            raise KeyError("WARMSTART: use_ema but the checkpoint has no ema_state")
        model_state = ema_model_state(model_state, ema_state)
    keys, width = input_layer_keys(model_state, layer_hint)
    out = {k: v for k, v in ckpt.items() if k not in DROPPED_CHECKPOINT_KEYS}
    out["model_state"] = expand_input_channels(model_state, n_new_channels, keys)
    if ema_state is not None:
        out["ema_state"] = expand_input_channels(ema_state, n_new_channels, keys)
    out["warmstart_ensemble"] = {
        "source": source,
        "use_ema": bool(use_ema),
        "n_new_channels": int(n_new_channels),
        "input_width": [width, width + int(n_new_channels)],
        "expanded_keys": keys,
        "dropped_keys": [k for k in DROPPED_CHECKPOINT_KEYS if k in ckpt],
    }
    return out
