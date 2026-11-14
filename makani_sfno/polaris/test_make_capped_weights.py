"""Tests for make_capped_weights (architect review §3; B′ power-2 list, 2026-11-14)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from make_capped_weights import capped_weights, changed_lines, emit_config  # noqa: E402


def test_equal_ratios_reproduce_makani_constant():
    # makani 'constant' = ones / C; equal r must give exactly that
    w = capped_weights([2.0, 4.0, 8.0], [1.0, 2.0, 4.0], 30)
    np.testing.assert_allclose(w, np.full(3, 1 / 3))


def test_cap_bounds_the_slow_channel_and_prect_is_not_deleted():
    # Z3_l17-like (sigma/delta ~9518), PRECT-like (~1.04, tiny PHYSICAL delta), fast (0.73)
    sigma = [0.271, 8.3e-8 * 1.044, 307.0]
    delta = [0.271 / 9518, 8.3e-8, 422.0]
    w = capped_weights(sigma, delta, 30)
    rel = w / w.min()
    assert rel[0] == pytest.approx(30.0)          # capped, not 9518
    assert rel[1] == pytest.approx(1.044, rel=1e-3)  # PRECT keeps ~1x -- no physical clamp
    assert w.sum() == pytest.approx(1.0)


def test_degenerate_delta_fails_loud():
    with pytest.raises(ValueError, match="DEGENERATE_DELTA"):
        capped_weights([1.0], [0.0], 30)


def test_power_default_is_the_original_rule():
    sigma, delta = [9353.14, 8.30657e-8, 307.162], [242.287, 8.04124e-8, 421.457]
    np.testing.assert_array_equal(capped_weights(sigma, delta, 30), capped_weights(sigma, delta, 30, power=1.0))


def test_power_two_squares_the_ratio_and_floors_at_one():
    # PS, PRECT, FSNT at the pack's values (11-12 review): squared 1490, 1.07, 0.53
    sigma, delta = [9353.14, 8.30657e-8, 307.162], [242.287, 8.04124e-8, 421.457]
    w = capped_weights(sigma, delta, 1e9, power=2)
    raw = np.array([(9353.14 / 242.287) ** 2, (8.30657e-8 / 8.04124e-8) ** 2, 1.0])  # FSNT floored
    np.testing.assert_allclose(w, raw / raw.sum(), rtol=1e-12)
    assert raw[0] == pytest.approx(1490.2, abs=0.1)
    assert raw[1] == pytest.approx(1.067, abs=1e-3)


def test_cap_at_a_named_channel_puts_slower_channels_at_the_cap():
    # PS-like 38.6, Z3_l17-like 9044, a 3.0 channel: cap = PS's own squared ratio
    sigma, delta = [38.6, 9044.0, 3.0], [1.0, 1.0, 1.0]
    cap = 38.6 ** 2
    w = capped_weights(sigma, delta, cap, power=2)
    assert w[0] == pytest.approx(w[1])                       # Z3_l17 sits AT PS's weight
    assert w[0] / w[2] == pytest.approx(cap / 9.0)
    assert w.sum() == pytest.approx(1.0)


BASE = """### a header comment that must survive
e3sm_toy:
    channel_names: ["PS","PRECT","FSNT"]
    losses:
    -   type: "l2"
        channel_weights: "constant"
        temp_diff_normalization: !!bool False
        parameters:
            squared: !!bool True
    lr: 1.0E-3
"""


def test_emit_config_changes_exactly_root_key_and_weight_line():
    w = np.array([0.5, 0.25, 0.25])
    head = "### generated\n"
    out = emit_config(BASE, "e3sm_toy", "e3sm_toy_bprime", w, header=head)
    assert changed_lines(BASE, out, head) == [2, 6]
    got = yaml.safe_load(out)["e3sm_toy_bprime"]
    assert got["losses"][0]["channel_weights"] == [[0.5, 0.25, 0.25]]   # nested, exact
    assert got["losses"][0]["temp_diff_normalization"] is False
    assert got["lr"] == pytest.approx(1e-3)


def test_emit_config_round_trips_float_weights_exactly():
    w = capped_weights([9353.14, 8.30657e-8, 307.162], [242.287, 8.04124e-8, 421.457], 1e9, power=2)
    out = emit_config(BASE, "e3sm_toy", "x", w)
    back = np.asarray(yaml.safe_load(out)["x"]["losses"][0]["channel_weights"][0], float)
    np.testing.assert_array_equal(back, w)


@pytest.mark.parametrize("text, err", [
    (BASE.replace('"constant"', '"auto"'), "CONSTANT_LINE_NOT_UNIQUE"),
    (BASE + "e3sm_toy:\n    lr: 1\n", "ROOT_KEY_NOT_UNIQUE"),
])
def test_emit_config_refuses_ambiguous_bases(text, err):
    with pytest.raises(ValueError, match=err):
        emit_config(text, "e3sm_toy", "y", [1.0, 1.0, 1.0])


def _toy_pack(root: pathlib.Path):
    (root / "metadata").mkdir(parents=True)
    (root / "stats").mkdir()
    # pack order differs from config order on purpose: the script must index by name
    names = ["FSNT", "PS", "SOIL", "PRECT"]
    (root / "metadata" / "data.json").write_text(json.dumps({"coords": {"channel": names}}))
    np.save(root / "stats" / "global_stds.npy", np.array([[307.162, 9353.14, 1.0, 8.30657e-8]], dtype=np.float32))
    np.save(root / "stats" / "time_diff_stds.npy", np.array([421.457, 242.287, 1.0, 8.04124e-8], dtype=np.float32))


def test_cli_end_to_end_power2_cap_ps(tmp_path):
    pack = tmp_path / "pack"
    _toy_pack(pack)
    cfg = tmp_path / "e3sm_toy.yaml"
    cfg.write_text(BASE)
    out_cfg = tmp_path / "cfgs" / "e3sm_toy_bprime.yaml"
    r = subprocess.run([sys.executable, str(HERE / "make_capped_weights.py"), "--pack", str(pack),
                        "--config", str(cfg), "--root-key", "e3sm_toy", "--power", "2",
                        "--cap-channel", "PS", "--out", str(tmp_path / "w"), "--emit-config", str(out_cfg)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "CAPPED_WEIGHTS_CONFIG_OK" in r.stdout and "CAPPED_WEIGHTS_OK" in r.stdout
    lw = np.asarray(yaml.safe_load(out_cfg.read_text())["e3sm_toy_bprime"]["losses"][0]["channel_weights"][0])
    s = np.array([9353.14, 8.30657e-8, 307.162], dtype=np.float32).astype(float)
    d = np.array([242.287, 8.04124e-8, 421.457], dtype=np.float32).astype(float)
    raw = np.clip((s / d) ** 2, 1.0, (s[0] / d[0]) ** 2)
    np.testing.assert_allclose(lw, raw / raw.sum(), rtol=1e-12)   # config order PS, PRECT, FSNT


def test_cli_cap_channel_lands_exactly_on_the_cap(tmp_path):
    # A Z3_l17-like channel far above PS: it must be clipped to PS's own weight bit for bit, and PS must
    # sit exactly at the cap (the float64 promotion is what makes these equal).
    pack = tmp_path / "pack"
    (pack / "metadata").mkdir(parents=True)
    (pack / "stats").mkdir()
    (pack / "metadata" / "data.json").write_text(json.dumps({"coords": {"channel": ["PS", "PRECT", "FSNT", "Z3L17"]}}))
    np.save(pack / "stats" / "global_stds.npy", np.array([9353.14, 8.30657e-8, 307.162, 815.558], dtype=np.float32))
    np.save(pack / "stats" / "time_diff_stds.npy", np.array([242.287, 8.04124e-8, 421.457, 0.090182], dtype=np.float32))
    cfg = tmp_path / "e3sm_toy.yaml"
    cfg.write_text(BASE.replace('["PS","PRECT","FSNT"]', '["PS","PRECT","FSNT","Z3L17"]'))
    out_cfg = tmp_path / "e3sm_toy_bprime.yaml"
    r = subprocess.run([sys.executable, str(HERE / "make_capped_weights.py"), "--pack", str(pack),
                        "--config", str(cfg), "--root-key", "e3sm_toy", "--power", "2",
                        "--cap-channel", "PS", "--out", str(tmp_path / "w"), "--emit-config", str(out_cfg)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 channels at the cap: ['PS', 'Z3L17']" in r.stdout and "1 at the floor" in r.stdout
    lw = yaml.safe_load(out_cfg.read_text())["e3sm_toy_bprime"]["losses"][0]["channel_weights"][0]
    s = np.load(pack / "stats" / "global_stds.npy").astype(np.float64)
    d = np.load(pack / "stats" / "time_diff_stds.npy").astype(np.float64)
    raw = (s / d) ** 2
    want = np.clip(raw, 1.0, raw[0])
    want = want / want.sum()
    np.testing.assert_array_equal(np.asarray(lw), want)       # bitwise, not approx
    assert lw[0] == lw[3]


def test_cli_refuses_unknown_channel(tmp_path):
    pack = tmp_path / "pack"
    _toy_pack(pack)
    cfg = tmp_path / "e3sm_toy.yaml"
    cfg.write_text(BASE.replace('"FSNT"]', '"NOPE"]'))
    r = subprocess.run([sys.executable, str(HERE / "make_capped_weights.py"), "--pack", str(pack),
                        "--config", str(cfg), "--root-key", "e3sm_toy", "--power", "2",
                        "--cap-channel", "PS", "--out", str(tmp_path / "w")], capture_output=True, text=True)
    assert r.returncode == 2 and "CHANNEL_ORDER_MISMATCH" in r.stdout
