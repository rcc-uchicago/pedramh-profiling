"""Tests for the ensemble (CRPS fine-tune) side of the model package: PlasimPreprocessor's input-noise hooks
(``seed_noise``, the batch-size match, ``set_internal_state``), per-row independence of the dry-air and Z3 fixes
when members are folded into the batch, the noise-aware input contract of ``checkpoint_loader``, and the
checkpoint-level parts of ``models/warmstart.py`` (``tests/test_warmstart_expand.py`` covers the expansion itself
and the script).

Needs torch + makani: run on a compute node, never the login node.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

import torch.nn as nn  # noqa: E402
from makani.models.preprocessor import Preprocessor2D  # noqa: E402

from helpers import load_params  # noqa: E402

from sfno_inference.checkpoint_loader import concat_noise_channels  # noqa: E402
from sfno_training.models import PlasimSingleStepWrapper  # noqa: E402
from sfno_training.models import mass_fix as M  # noqa: E402
from sfno_training.models import warmstart as WS  # noqa: E402
from sfno_training.models import z3_hypso_fix as Z  # noqa: E402

NOISE = {"type": "white", "mode": "concatenate", "n_channels": 2}


# ---------------------------------------------------------------------------
# PlasimPreprocessor noise hooks
# ---------------------------------------------------------------------------

def _wrapper(packaged_dataset: Path, noise=NOISE, batch_size=2):
    """A real PlasimPreprocessor (inside a single-step wrapper) with makani's input noise, and a 1x1-conv model."""
    params = load_params(packaged_dataset)
    params["batch_size"] = batch_size
    params["model_grid_type"] = params.get("model_grid_type", "equiangular")
    if noise is not None:
        params["input_noise"] = dict(noise)
    k = 0 if noise is None else noise["n_channels"]
    n_in = params.n_state_channels + params.n_forcing_channels + k
    n_out = params.n_state_channels + params.n_diagnostic_channels
    torch.manual_seed(0)
    return PlasimSingleStepWrapper(params, lambda: nn.Conv2d(n_in, n_out, kernel_size=1)), params


def _cache(pp, params, B, seed=0):
    """Fill the eval forcing cache for a batch of ``B``; returns the state input ``(B, n_state, H, W)``."""
    H, W = params.img_shape_x, params.img_shape_y
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, params.n_state_channels, H, W, generator=g)
    xz = torch.randn(B, 1, params.n_forcing_channels, H, W, generator=g)
    yz = torch.randn(B, 1, params.n_forcing_channels, H, W, generator=g)
    pp.cache_unpredicted_features(x, None, xz, yz)
    return x


def test_seed_noise_reproduces_a_member_and_separates_members(packaged_dataset: Path):
    w, _ = _wrapper(packaged_dataset)
    pp = w.preprocessor.eval()

    def draw(seed):
        pp.seed_noise(seed)
        pp.update_internal_state(replace_state=True)
        return pp.input_noise().clone()

    a, b, c = draw(7), draw(7), draw(8)
    assert float(a.abs().max()) > 0
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)


def test_noise_follows_a_batch_of_another_size(packaged_dataset: Path):
    """makani sizes the noise by params.batch_size; a folded or short batch must still concatenate."""
    w, params = _wrapper(packaged_dataset, batch_size=2)
    pp = w.preprocessor.eval()
    x = _cache(pp, params, B=3)
    pp.update_internal_state(replace_state=True)          # still 2 rows
    out = pp.append_unpredicted_features(x)
    ns, nf = params.n_state_channels, params.n_forcing_channels
    assert out.shape == (3, ns + nf + 2, params.img_shape_x, params.img_shape_y)
    assert pp.input_noise.state.shape[0] == 3
    assert torch.equal(out[:, :ns], x)
    noise = out[:, ns + nf:]
    assert not torch.allclose(noise[0], noise[1])           # every row (member) draws its own noise


def test_set_internal_state_accepts_another_batch_size(packaged_dataset: Path):
    w, _ = _wrapper(packaged_dataset, batch_size=2)
    pp = w.preprocessor
    shape = tuple(pp.input_noise.state.shape)
    s3 = torch.randn(3, *shape[1:])
    pp.set_internal_state(s3)
    assert torch.equal(pp.input_noise.state, s3)
    s3b = torch.randn(3, *shape[1:])                         # same shape: the stock copy_ path
    pp.set_internal_state(s3b)
    assert torch.equal(pp.input_noise.state, s3b)


def test_member_seed_makes_the_forward_reproducible(packaged_dataset: Path):
    w, params = _wrapper(packaged_dataset)
    w.eval()
    x = _cache(w.preprocessor, params, B=1)                  # batch 1 against params.batch_size 2

    def run(seed):
        w.preprocessor.seed_noise(seed, batch_size=x.shape[0])   # the rollout's batch, as climate_rollout passes
        with torch.no_grad():
            return w(x.clone())

    assert torch.equal(run(5), run(5))
    assert not torch.allclose(run(5), run(6))


def test_noise_hooks_are_inert_without_input_noise(packaged_dataset: Path):
    w, params = _wrapper(packaged_dataset, noise=None)
    pp = w.preprocessor.eval()
    x = _cache(pp, params, B=2)
    out = pp.append_unpredicted_features(x)
    ref = Preprocessor2D.append_unpredicted_features(pp, x)
    assert torch.equal(out, ref)
    assert out.shape[1] == params.n_state_channels + params.n_forcing_channels
    assert pp.set_internal_state(torch.zeros(1)) is None   # stock: nothing to set
    with pytest.raises(RuntimeError, match="MEMBER_SEED"):
        pp.seed_noise(1)


# ---------------------------------------------------------------------------
# fixes are per batch row: members folded into the batch never mix
# ---------------------------------------------------------------------------

def test_dry_air_fix_never_mixes_rows():
    names = ["PS", "T", "TMQ", "U", "PRECT"]
    H, W = 6, 12
    fix = M.DryAirFix(channel_names=names, global_means=np.array([98000.0, 280.0, 25.0, 0.0, 1e-5]),
                      global_stds=np.array([5000.0, 20.0, 15.0, 10.0, 1e-5]), nlat=H)
    g = torch.Generator().manual_seed(0)
    inp = torch.randn(4, 4, H, W, generator=g, dtype=torch.float64)
    pred = torch.cat([inp, torch.zeros(4, 1, H, W, dtype=torch.float64)], 1)
    pred = pred + 0.1 * torch.randn(pred.shape, generator=g, dtype=torch.float64)
    out_a = fix(inp, pred)
    pred_b = pred.clone()
    pred_b[2, 0] += 5.0                                      # a large mass change in member 2 only
    out_b = fix(inp, pred_b)
    keep = [0, 1, 3]
    assert torch.equal(out_a[keep], out_b[keep])
    rows = torch.cat([fix(inp[i:i + 1], pred[i:i + 1]) for i in range(4)])
    torch.testing.assert_close(out_a, rows, rtol=0, atol=1e-12)


def test_z3_fix_never_mixes_rows():
    nl = Z.NLEV
    names = [f"T_l{k:02d}" for k in range(nl)] + [f"Z3_l{k:02d}" for k in range(nl)] + ["PRECT"]
    H, W = 4, 8
    mu = np.concatenate([250.0 + 2.0 * np.arange(nl), np.linspace(40000.0, 300.0, nl), [1e-5]])
    sd = np.concatenate([np.full(nl, 10.0), np.full(nl, 500.0), [1e-5]])
    tm = mu[:, None, None] + 0.5 * sd[:, None, None] * np.random.default_rng(0).normal(size=(len(names), H, W))
    lev = [4.715, 10.655, 19.235, 28.8, 50.1, 69.6, 96.5, 145.0, 201.0, 256.7, 302.2, 386.0, 492.5,
           608.6, 713.7, 849.7, 925.5, 998.496]
    fix = Z.Z3HypsoFix(channel_names=names, global_means=mu, global_stds=sd, time_means=tm,
                       lev_hpa=lev, levels=[15, 16, 17])
    g = torch.Generator().manual_seed(1)
    pred = torch.randn(3, len(names), H, W, generator=g)
    out_a = fix(pred)
    pred_b = pred.clone()
    pred_b[1, :nl] += 3.0                                    # warm member 1's whole T column
    out_b = fix(pred_b)
    assert torch.equal(out_a[[0, 2]], out_b[[0, 2]])
    assert not torch.equal(out_a[1], out_b[1])


# ---------------------------------------------------------------------------
# checkpoint_loader: the input contract counts concatenated noise
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec, n", [
    (None, 0),
    ({}, 0),
    ({"type": "white", "mode": "perturb"}, 0),
    ({"type": "white"}, 1),                                  # mode defaults to concatenate, n_channels to 1
    ({"type": "diffusion", "mode": "concatenate", "n_channels": 4}, 4),
])
def test_concat_noise_channels(spec, n):
    assert concat_noise_channels(SimpleNamespace(input_noise=spec)) == n
    assert concat_noise_channels({"input_noise": spec}) == n


# ---------------------------------------------------------------------------
# warmstart: checkpoint-level behaviour
# ---------------------------------------------------------------------------

def _sfno_like_ckpt():
    """makani-SFNO key layout (``model.`` wrapper prefix) with a decoder that also has an ``encoder``-like name."""
    g = torch.Generator().manual_seed(0)
    ms = OrderedDict([
        ("model.encoder.fwd.0.weight", torch.randn(8, 5, 1, 1, generator=g)),
        ("model.encoder.fwd.0.bias", torch.randn(8, generator=g)),
        ("model.encoder.fwd.2.weight", torch.randn(8, 8, 1, 1, generator=g)),
        ("model.decoder.fwd.0.weight", torch.randn(8, 8, 1, 1, generator=g)),
        ("model.residual_transform.weight", torch.randn(4, 5, 1, 1, generator=g)),
    ])
    ema = OrderedDict((k, (0.5 * v).to(torch.float64)) for k, v in ms.items())
    return {"model_state": ms, "ema_state": ema, "optimizer_state_dict": {"state": {}}, "scheduler_state_dict": {"x": 1},
            "iters": 4567, "epoch": 39, "ema_step": 99, "comm_grid": {"model": {"size": 1, "rank": 0}}}


def test_build_drops_only_the_optimizer_and_widens_both_dicts():
    ck = _sfno_like_ckpt()
    out = WS.build_warmstart_checkpoint(ck, 3, source="src.tar")
    assert "optimizer_state_dict" not in out
    for key in ("scheduler_state_dict", "iters", "epoch", "ema_step", "comm_grid"):
        assert out[key] == ck[key], key
    info = out["warmstart_ensemble"]
    assert info["expanded_keys"] == ["model.encoder.fwd.0.weight", "model.residual_transform.weight"]
    assert info["input_width"] == [5, 8] and info["dropped_keys"] == ["optimizer_state_dict"]
    for name in ("model_state", "ema_state"):
        assert WS.check_expansion(ck[name], out[name], 3, info["expanded_keys"]) == [], name
    assert out["model_state"]["model.decoder.fwd.0.weight"] is ck["model_state"]["model.decoder.fwd.0.weight"]


def test_use_ema_starts_from_the_shadow_in_the_model_dtype():
    ck = _sfno_like_ckpt()
    out = WS.build_warmstart_checkpoint(ck, 2, use_ema=True)
    w = out["model_state"]["model.encoder.fwd.0.weight"]
    assert w.dtype == torch.float32
    assert torch.equal(w[:, :5], ck["ema_state"]["model.encoder.fwd.0.weight"].to(torch.float32))
    assert torch.equal(out["model_state"]["model.encoder.fwd.0.bias"],
                       ck["ema_state"]["model.encoder.fwd.0.bias"].to(torch.float32))
    with pytest.raises(KeyError, match="ema_state"):
        WS.build_warmstart_checkpoint({"model_state": ck["model_state"]}, 2, use_ema=True)


def test_check_expansion_is_red_on_seeded_faults():
    ck = _sfno_like_ckpt()
    keys = ["model.encoder.fwd.0.weight", "model.residual_transform.weight"]
    out = WS.expand_input_channels(ck["model_state"], 2)
    assert WS.check_expansion(ck["model_state"], out, 2, keys) == []
    bad = OrderedDict(out)
    bad["model.encoder.fwd.0.weight"] = out["model.encoder.fwd.0.weight"].clone()
    bad["model.encoder.fwd.0.weight"][0, -1] = 1e-3
    assert any("not all zero" in p for p in WS.check_expansion(ck["model_state"], bad, 2, keys))
    bad = OrderedDict(out)
    bad["model.decoder.fwd.0.weight"] = out["model.decoder.fwd.0.weight"] + 1e-6
    assert any("changed" in p for p in WS.check_expansion(ck["model_state"], bad, 2, keys))


def test_exact_key_hint_does_not_catch_a_suffix_twin():
    sd = OrderedDict([("fwd.0.weight", torch.randn(6, 5, 1, 1)), ("decoder.fwd.0.weight", torch.randn(6, 5, 1, 1))])
    out = WS.expand_input_channels(sd, 2, layer_hint="fwd.0.weight")
    assert out["fwd.0.weight"].shape == (6, 7, 1, 1)
    assert out["decoder.fwd.0.weight"] is sd["decoder.fwd.0.weight"]
