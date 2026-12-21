"""Tests for ensemble-member rollouts: ``climate_driver.stream_rollout(stochastic=...)`` and
``scripts/climate_rollout.py --member-seed``.

Off (the default) must call the wrapper exactly as before (``wrapper(inpt)``) and give bitwise the same
predictions; on, the noise is drawn as in training (a stationary draw at lead 1, the noise process's own update
after). The script refuses a noise model without a seed and a seed without a noise model, before any setup.

Reuses ``test_climate_driver``'s tiny real pack and model stand-ins. Needs torch + makani + h5py + netCDF4: run
on a compute node, never the login node.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")
pytest.importorskip("h5py")
pytest.importorskip("netCDF4")

from sfno_inference import climate_driver as cd  # noqa: E402
from test_climate_driver import MixWrapper, _dataset, _eval_params, pack, yd  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import climate_rollout as CR  # noqa: E402

FPY = cd.FRAMES_PER_YEAR


class KwWrapper(MixWrapper):
    """MixWrapper that also accepts and records the stepper's noise keywords."""

    def __init__(self):
        super().__init__()
        self.kwargs = []

    def forward(self, inp, **kwargs):
        self.kwargs.append(kwargs)
        return super().forward(inp)


def _run(wrapper, pack, yd, *, stochastic, n=5, chunk=2):
    preds = []

    def on_step(k, pred):
        preds.append(pred)
        return True

    kw = {} if stochastic is None else {"stochastic": stochastic}
    cd.stream_rollout(wrapper=wrapper, dataset=_dataset(yd, pack), ic_global_idx=FPY + 100, n_steps=n,
                      chunk_len=chunk, eval_params=_eval_params(pack), device="cpu", on_step=on_step, **kw)
    return torch.cat(preds, 0)


def test_stochastic_off_is_the_plain_call(pack, yd):
    w = KwWrapper()
    got = _run(w, pack, yd, stochastic=False)
    assert w.kwargs == [{}] * 5
    ref = _run(MixWrapper(), pack, yd, stochastic=None)      # the call as it was before the flag existed
    assert torch.equal(got, ref)


def test_stochastic_on_replaces_the_noise_only_at_lead_1(pack, yd):
    w = KwWrapper()
    _run(w, pack, yd, stochastic=True, n=5, chunk=2)         # crosses two chunk boundaries
    assert w.kwargs[0] == {"update_state": True, "replace_state": True}
    assert w.kwargs[1:] == [{"update_state": True, "replace_state": False}] * 4


def _run_dir(tmp_path, *, noise):
    """Minimal run dir that load_eval_params accepts: config.json + run-dir stats."""
    d = tmp_path / ("noise" if noise else "det")
    d.mkdir()
    k = 2 if noise else 0
    cfg = {"n_state_channels": 5, "n_diagnostic_channels": 1, "n_forcing_channels": 3,
           "N_in_channels": 8 + k, "N_out_channels": 6, "train_data_path": str(tmp_path / "pack" / "train")}
    if noise:
        cfg["input_noise"] = {"type": "white", "mode": "concatenate", "n_channels": k}
    (d / "config.json").write_text(json.dumps(cfg))
    np.save(d / "global_means.npy", np.zeros(6))
    np.save(d / "global_stds.npy", np.ones(6))
    return d


def _argv(run_dir, tmp_path, *extra):
    return ["--run-dir", str(run_dir), "--ckpt", str(tmp_path / "missing.tar"), "--start", "2044", "100",
            "--n-steps", "4", "--member-id", "m00", "--out", str(tmp_path / "m00.nc"), "--device", "cpu", *extra]


def test_noise_model_without_member_seed_is_refused(tmp_path):
    with pytest.raises(ValueError, match="MEMBER_SEED_REQUIRED"):
        CR.main(_argv(_run_dir(tmp_path, noise=True), tmp_path))


def test_member_seed_on_a_deterministic_model_is_refused(tmp_path):
    with pytest.raises(ValueError, match="MEMBER_SEED: --member-seed given"):
        CR.main(_argv(_run_dir(tmp_path, noise=False), tmp_path, "--member-seed", "3"))
