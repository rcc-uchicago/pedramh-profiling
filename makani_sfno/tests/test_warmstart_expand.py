"""Tests for ``sfno_training.models.warmstart.expand_input_channels`` and the
``scripts/warmstart_ensemble_ckpt.py`` wrapper (ensemble warm start from the
deterministic December model).

Contract under test: ``expand_input_channels(state_dict, n_new_channels,
layer_hint=None) -> state_dict`` returns a COPY whose input layer(s) accept
``n_new_channels`` extra input channels with ZERO weights, so the widened model
fed zero noise reproduces the source model exactly (the warm-start equivalence
gate, tolerance 1e-6). Checked on a stand-in 1x1-conv MLP, on an EMA shadow dict,
and on a tiny real makani SFNO. The SFNO case matters: with ``big_skip`` (makani's
default, and the December model's) TWO layers consume the input channels -- the
encoder's first conv and ``residual_transform`` -- so expanding only "the first
layer" cannot load strictly and this test fails.

Run on a compute node (``pytest tests/test_warmstart_expand.py``); skips cleanly
without torch/makani.
"""

from __future__ import annotations

import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

_M = Path(__file__).resolve().parents[1]
if str(_M / "src") not in sys.path:
    sys.path.insert(0, str(_M / "src"))

from sfno_training.models.warmstart import expand_input_channels  # noqa: E402

TOL = 1e-6     # the WARMSTART_EQUIV_OK tolerance (interface contract)


# ---------------------------------------------------------------------------
# stand-in model: 1x1 convs like makani's EncoderDecoder (nchw)
# ---------------------------------------------------------------------------
class _Toy(nn.Module):
    """conv(Cin->hid, bias) -> GELU -> conv(hid->Cout, no bias): the encoder shape."""

    def __init__(self, cin: int, hid: int, cout: int):
        super().__init__()
        self.fwd = nn.Sequential(nn.Conv2d(cin, hid, 1, bias=True), nn.GELU(), nn.Conv2d(hid, cout, 1, bias=False))

    def forward(self, x):
        return self.fwd(x)


class _ToyWithLeadingBuffer(_Toy):
    """A non-weight entry comes FIRST in the state_dict, so 'first key' is not the input layer."""

    def __init__(self, cin, hid, cout):
        nn.Module.__init__(self)
        self.register_buffer("lead_stat", torch.arange(3, dtype=torch.float32))
        self.fwd = nn.Sequential(nn.Conv2d(cin, hid, 1, bias=True), nn.GELU(), nn.Conv2d(hid, cout, 1, bias=False))


def _clone_sd(sd):
    return OrderedDict((k, v.detach().clone()) for k, v in sd.items())


def _assert_dict_equal(a, b):
    assert list(a.keys()) == list(b.keys())
    for k in a:
        assert torch.equal(a[k], b[k]), k


def _grown_keys(src, out, k):
    """Keys whose dim 1 grew by exactly k; every other key must be byte-identical."""
    grown = []
    for key, v in src.items():
        w = out[key]
        if w.shape == v.shape:
            assert torch.equal(w, v), f"{key}: untouched key changed"
        else:
            assert w.dim() >= 2 and w.shape[1] == v.shape[1] + k and w.shape[0] == v.shape[0] \
                and w.shape[2:] == v.shape[2:], f"{key}: {tuple(v.shape)} -> {tuple(w.shape)}"
            grown.append(key)
    return grown


def test_expansion_is_a_zero_padded_copy():
    cin, hid, cout, k = 5, 7, 4, 3
    torch.manual_seed(0)
    sd = _Toy(cin, hid, cout).state_dict()
    before = _clone_sd(sd)

    out = expand_input_channels(sd, k)

    _assert_dict_equal(sd, before)                       # input not mutated
    assert out is not sd
    assert set(out.keys()) == set(sd.keys())
    grown = _grown_keys(sd, out, k)
    assert grown == ["fwd.0.weight"], grown
    w0, w1 = sd["fwd.0.weight"], out["fwd.0.weight"]
    assert torch.equal(w1[:, :cin], w0)
    assert torch.equal(w1[:, cin:], torch.zeros_like(w1[:, cin:]))
    assert w1.dtype == w0.dtype and w1.device == w0.device


def test_expanded_model_with_zero_noise_matches_the_source():
    cin, hid, cout, k = 5, 7, 4, 2
    torch.manual_seed(1)
    src = _Toy(cin, hid, cout).eval()
    dst = _Toy(cin + k, hid, cout).eval()
    dst.load_state_dict(expand_input_channels(src.state_dict(), k), strict=True)

    x = torch.randn(2, cin, 8, 16)
    with torch.no_grad():
        y_src = src(x)
        y_dst = dst(torch.cat([x, torch.zeros(2, k, 8, 16)], dim=1))
        # zero weights make the new channels invisible at init: identical even with noise
        y_noise = dst(torch.cat([x, torch.randn(2, k, 8, 16)], dim=1))
    for y in (y_dst, y_noise):
        err = float((y - y_src).abs().max())
        assert err <= TOL, f"max |expanded - source| = {err:.3e} > {TOL}"


def test_layer_hint_selects_the_input_layer_when_it_is_not_first():
    cin, hid, cout, k = 4, 6, 3, 2
    torch.manual_seed(2)
    sd = _ToyWithLeadingBuffer(cin, hid, cout).state_dict()
    assert next(iter(sd)) == "lead_stat"

    out = expand_input_channels(sd, k, layer_hint="fwd.0.weight")
    assert _grown_keys(sd, out, k) == ["fwd.0.weight"]
    assert torch.equal(out["lead_stat"], sd["lead_stat"])

    with pytest.raises((KeyError, ValueError)):
        expand_input_channels(sd, k, layer_hint="does.not.exist")


def test_zero_new_channels_is_the_identity():
    torch.manual_seed(3)
    sd = _Toy(3, 4, 2).state_dict()
    out = expand_input_channels(sd, 0)
    _assert_dict_equal(out, sd)


def test_ema_shadow_dict_expands_like_the_model_state():
    """Our EMAModel.state_dict() holds the trainable tensors under the same (prefix-
    stripped) keys, possibly in fp32; the EMA weights must widen the same way so
    ``best_ckpt_ema`` / ``ema_state`` stay loadable next to the widened model."""
    cin, hid, cout, k = 5, 7, 4, 2
    torch.manual_seed(4)
    model = _Toy(cin, hid, cout)
    model_sd = model.state_dict()
    ema_sd = OrderedDict((n, p.detach().clone().float() * 0.5) for n, p in model.named_parameters())

    out_model = expand_input_channels(model_sd, k)
    out_ema = expand_input_channels(ema_sd, k)
    assert _grown_keys(ema_sd, out_ema, k) == ["fwd.0.weight"]
    for key in ema_sd:
        assert out_ema[key].shape == out_model[key].shape, key
    assert torch.equal(out_ema["fwd.0.weight"][:, cin:], torch.zeros(hid, k, 1, 1))


# ---------------------------------------------------------------------------
# the real thing: a tiny makani SFNO (big_skip default) on the CPU
# ---------------------------------------------------------------------------
def _tiny_sfno(inp_chans: int, out_chans: int):
    pytest.importorskip("makani")
    pytest.importorskip("torch_harmonics")
    from makani.models.networks.sfnonet import SphericalFourierNeuralOperatorNet

    return SphericalFourierNeuralOperatorNet(
        inp_shape=(16, 32), out_shape=(16, 32), scale_factor=1,
        inp_chans=inp_chans, out_chans=out_chans, embed_dim=8, num_layers=1,
        model_grid_type="equiangular", sht_grid_type="equiangular",
        use_mlp=True, mlp_ratio=1.0, pos_embed="none", normalization_layer="instance_norm",
    ).eval()


def test_real_sfno_expands_every_input_consuming_layer():
    """big_skip (the December model's default) means the encoder's first conv AND
    ``residual_transform`` both have ``inp_chans`` input channels; both must widen or the
    widened SFNO cannot load strictly."""
    cin, cout, k = 5, 4, 3
    torch.manual_seed(5)
    src = _tiny_sfno(cin, cout)
    sd = src.state_dict()
    out = expand_input_channels(sd, k)

    grown = _grown_keys(sd, out, k)
    expected = sorted(key for key, v in sd.items() if v.dim() == 4 and v.shape[1] == cin)
    assert sorted(grown) == expected, f"grown={sorted(grown)} expected={expected}"
    assert "residual_transform.weight" in grown
    for key in grown:
        assert torch.equal(out[key][:, cin:], torch.zeros_like(out[key][:, cin:])), key


def test_real_sfno_widened_with_zero_noise_matches_the_source():
    cin, cout, k = 5, 4, 3
    torch.manual_seed(6)
    src = _tiny_sfno(cin, cout)
    dst = _tiny_sfno(cin + k, cout)
    missing, unexpected = dst.load_state_dict(expand_input_channels(src.state_dict(), k), strict=True)
    assert not missing and not unexpected

    x = torch.randn(2, cin, 16, 32)
    with torch.no_grad():
        y_src = src(x)
        y_dst = dst(torch.cat([x, torch.zeros(2, k, 16, 32)], dim=1))
    err = float((y_dst - y_src).abs().max())
    rel = err / (float(y_src.abs().max()) + 1e-12)
    assert torch.isfinite(y_dst).all()
    assert err <= TOL, f"max |widened - source| = {err:.3e} (rel {rel:.3e}) > {TOL}"


# ---------------------------------------------------------------------------
# the CLI wrapper on a makani-format checkpoint
# ---------------------------------------------------------------------------
_SCRIPT = _M / "scripts" / "warmstart_ensemble_ckpt.py"


def _run_script(*args):
    return subprocess.run([sys.executable, str(_SCRIPT), *map(str, args)],
                          capture_output=True, text=True, timeout=600)


def test_script_widens_model_state_and_ema_state(tmp_path: Path):
    """``warmstart_ensemble_ckpt.py --src --out --n-noise-chan K --ema`` on a checkpoint in
    makani's legacy layout (``model_state`` + counters) plus our ``ema_state``: both
    dicts widen, counters survive, the source file is untouched."""
    assert _SCRIPT.is_file(), f"missing {_SCRIPT} (WP2 deliverable)"
    cin, hid, cout, k = 5, 7, 4, 2
    torch.manual_seed(7)
    model = _Toy(cin, hid, cout)
    ckpt = {
        "model_state": _clone_sd(model.state_dict()),
        "ema_state": OrderedDict((n, p.detach().clone().float()) for n, p in model.named_parameters()),
        "ema_step": 123,
        "iters": 4567,
        "epoch": 39,
    }
    src_path, out_path = tmp_path / "src_mp0.tar", tmp_path / "out_mp0.tar"
    torch.save(ckpt, src_path)
    src_bytes = src_path.read_bytes()

    proc = _run_script("--src", src_path, "--out", out_path, "--n-noise-chan", k, "--ema")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out_path.is_file()
    assert src_path.read_bytes() == src_bytes, "the source checkpoint was modified"

    out = torch.load(out_path, map_location="cpu", weights_only=False)
    assert _grown_keys(ckpt["model_state"], out["model_state"], k) == ["fwd.0.weight"]
    assert _grown_keys(ckpt["ema_state"], out["ema_state"], k) == ["fwd.0.weight"]
    for key in ("ema_step", "iters", "epoch"):
        assert out.get(key) == ckpt[key], key

    dst = _Toy(cin + k, hid, cout).eval()
    dst.load_state_dict(out["model_state"], strict=True)
    x = torch.randn(1, cin, 8, 16)
    with torch.no_grad():
        err = float((dst(torch.cat([x, torch.zeros(1, k, 8, 16)], 1)) - model.eval()(x)).abs().max())
    assert err <= TOL, err


def test_script_without_ema_flag_leaves_ema_state_alone_or_absent(tmp_path: Path):
    """Without ``--ema`` the model widens; any ``ema_state`` must either be dropped or
    left as-is -- never half-widened into something neither model can load."""
    assert _SCRIPT.is_file(), f"missing {_SCRIPT} (WP2 deliverable)"
    cin, hid, cout, k = 5, 7, 4, 2
    torch.manual_seed(8)
    model = _Toy(cin, hid, cout)
    ckpt = {"model_state": _clone_sd(model.state_dict()),
            "ema_state": OrderedDict((n, p.detach().clone()) for n, p in model.named_parameters())}
    src_path, out_path = tmp_path / "src.tar", tmp_path / "out.tar"
    torch.save(ckpt, src_path)

    proc = _run_script("--src", src_path, "--out", out_path, "--n-noise-chan", k)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = torch.load(out_path, map_location="cpu", weights_only=False)
    assert _grown_keys(ckpt["model_state"], out["model_state"], k) == ["fwd.0.weight"]
    ema = out.get("ema_state")
    if ema is not None:
        shapes = {kk: tuple(v.shape) for kk, v in ema.items()}
        orig = {kk: tuple(v.shape) for kk, v in ckpt["ema_state"].items()}
        wide = {kk: tuple(out["model_state"][kk].shape) for kk in ckpt["ema_state"]}
        assert shapes in (orig, wide), "ema_state is neither the original nor the widened layout"
