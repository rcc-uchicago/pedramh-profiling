"""Tests for training with the Z3 hook in the loop (branch retrain/e-z3diag, HANDOFF_2026-11-30 §5d-§5e):

- ``PlasimTrainer._resolve_z3_hypso_training``: the hook's level pressures come from the training pack, exactly as
  ``scripts/climate_rollout.py`` reads them for rollouts; unset is a no-op.
- ``PlasimTrainer._apply_loss_zero_channels``: zero loss weight on the named channels, every other weight bitwise
  unchanged; unset is a no-op; refusals.
- Zero weight makes the hooked channels purely diagnostic: the gradient reaching T is exactly what T's own loss gives.
- The preprocessor applies the hook in training mode, and makani's training rollout still calls the slot it sits in.

Needs torch + makani: run on a compute node (the smoke job's G0).
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

from makani.models.stepper import MultiStepWrapper  # noqa: E402
from makani.utils.losses.base_loss import _compute_channel_weighting_helper  # noqa: E402

from sfno_training.models import z3_hypso_fix as Z  # noqa: E402
from sfno_training.trainer import plasim_trainer as PT  # noqa: E402

import test_z3_hypso_fix as T  # noqa: E402  (synthetic channels, stats and the stub_base fixture)
from test_z3_hypso_fix import stub_base  # noqa: E402,F401  (fixture, used by name)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import climate_rollout as CR  # noqa: E402


class _Params(dict):
    """makani ParamsBase-like: get / [] / attribute access."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as exc:
            raise AttributeError(k) from exc


def _pack(tmp_path, coord="terrain-following (sigma-like), NOT isobaric"):
    pack = tmp_path / "pack"
    (pack / "metadata").mkdir(parents=True)
    (pack / "train").mkdir()
    table = [{"index": k, "exact_dataset_suffix": str(T.LEV[k])} for k in range(Z.NLEV)][::-1]
    (pack / "metadata" / "data.json").write_text(json.dumps({"attrs": {"level_coordinate": coord,
                                                                         "level_table": table}}))
    return pack


# --- level pressures ---------------------------------------------------------------------------------------------

def test_levels_resolved_from_the_pack_like_the_rollouts(tmp_path):
    pack = _pack(tmp_path)
    prm = _Params(z3_hypso_levels=[15, 16, 17], train_data_path=str(pack / "train"))
    assert PT._resolve_z3_hypso_training(prm) == [15, 16, 17]
    assert prm["z3_hypso_lev_hpa"] == CR.pack_level_hpa(pack) == Z.pack_level_hpa(pack)
    np.testing.assert_array_equal(prm["z3_hypso_lev_hpa"], T.LEV)


def test_explicit_lev_hpa_is_kept(tmp_path):
    prm = _Params(z3_hypso_levels=[15], z3_hypso_lev_hpa=[1.0] * 18, train_data_path=str(tmp_path / "nowhere"))
    PT._resolve_z3_hypso_training(prm)
    assert prm["z3_hypso_lev_hpa"] == [1.0] * 18


def test_unset_is_a_noop():
    for prm in (_Params(), _Params(z3_hypso_levels=[]), None):
        assert PT._resolve_z3_hypso_training(prm) is None
    prm = _Params()
    PT._resolve_z3_hypso_training(prm)
    assert prm == {}


def test_isobaric_pack_refused(tmp_path):
    pack = _pack(tmp_path, coord="isobaric")
    with pytest.raises(ValueError, match="sigma-like"):
        PT._resolve_z3_hypso_training(_Params(z3_hypso_levels=[15], train_data_path=str(pack / "train")))


# --- loss weights ------------------------------------------------------------------------------------------------

NAMES99 = [f"c{i:02d}" for i in range(96)] + ["Z3_l15", "Z3_l16", "Z3_l17"]


class _Loss:
    def __init__(self, names, kind="constant"):
        self.channel_weights = _compute_channel_weighting_helper(names, kind).reshape(1, -1)


def test_zero_channels_only_those_and_rest_bitwise_unchanged():
    lo = _Loss(NAMES99)
    before = lo.channel_weights.clone()
    torch.testing.assert_close(before, torch.full((1, 99), 1.0 / 99.0), rtol=0, atol=0)   # makani constant = 1/N
    idx = PT._apply_loss_zero_channels(lo, _Params(loss_zero_channels=["Z3_l15", "Z3_l16", "Z3_l17"],
                                                   channel_names=NAMES99))
    assert idx == [96, 97, 98]
    assert torch.equal(lo.channel_weights[0, idx], torch.zeros(3))
    keep = [i for i in range(99) if i not in idx]
    assert torch.equal(lo.channel_weights[0, keep], before[0, keep])


def test_zero_channels_unset_is_a_noop():
    lo = _Loss(NAMES99)
    buf, before = lo.channel_weights, lo.channel_weights.clone()
    for prm in (_Params(channel_names=NAMES99), _Params(loss_zero_channels=[], channel_names=NAMES99), None):
        assert PT._apply_loss_zero_channels(lo, prm) is None
    assert lo.channel_weights is buf and torch.equal(buf, before)


def test_zero_channels_refusals():
    prm = _Params(loss_zero_channels=["Z3_l99"], channel_names=NAMES99)
    with pytest.raises(ValueError, match="not in channel_names"):
        PT._apply_loss_zero_channels(_Loss(NAMES99), prm)
    lo = _Loss(NAMES99)
    lo.channel_weights[0, 3] = 0.5
    with pytest.raises(ValueError, match="constant"):
        PT._apply_loss_zero_channels(lo, _Params(loss_zero_channels=["Z3_l15"], channel_names=NAMES99))
    lo = _Loss(NAMES99)
    lo.channel_weights = torch.cat([lo.channel_weights, lo.channel_weights], dim=1)   # two loss terms
    with pytest.raises(ValueError, match="one loss term"):
        PT._apply_loss_zero_channels(lo, _Params(loss_zero_channels=["Z3_l15"], channel_names=NAMES99))


# --- the hook in training: diagnostic channels ------------------------------------------------------------------

def _weighted_sq(x, w):
    return (w[None, :, None, None] * x ** 2).sum()


def test_zero_weight_makes_hooked_channels_diagnostic():
    f = T._fix()
    iz = [T.I_Z[j] for j in T.LEVELS]
    w0 = torch.ones(len(T.NAMES), dtype=torch.float64)
    w0[iz] = 0.0

    pred = T._pred(21).requires_grad_(True)
    _weighted_sq(f(pred), w0).backward()
    g_hook = pred.grad.clone()

    ref = T._pred(21).requires_grad_(True)
    _weighted_sq(ref, w0).backward()

    # the model's own Z3_l15-17 output gets no gradient (it is overwritten), and the gradient reaching every other
    # channel, T included, is exactly what the unhooked loss gives: no extra objective on T
    assert torch.equal(g_hook[:, iz], torch.zeros_like(g_hook[:, iz]))
    keep = [i for i in range(len(T.NAMES)) if i not in iz]
    torch.testing.assert_close(g_hook[:, keep], ref.grad[:, keep], rtol=0, atol=0)

    # control: with the hooked channels scored (option (b), not used), T does get extra gradient
    pred_b = T._pred(21).requires_grad_(True)
    _weighted_sq(f(pred_b), torch.ones(len(T.NAMES), dtype=torch.float64)).backward()
    assert not torch.allclose(pred_b.grad[:, T.I_T], ref.grad[:, T.I_T])


def test_preprocessor_applies_the_hook_in_training_mode(stub_base):
    f = T._fix()
    pp = T._pp(z3_fix=f)
    pp.train()
    pred = T._pred(22)
    out = pp.history_denormalize(pred, target=True)
    assert torch.equal(out, f(pred))      # f itself is checked against an independent D1 in test_z3_hypso_fix.py


def test_makani_training_rollout_calls_the_hook_slot():
    # The hook only reaches training because makani's multistep training loop sends every step's prediction through
    # preprocessor.history_denormalize(..., target=True) and feeds that state forward. Guard against an upstream change.
    src = inspect.getsource(MultiStepWrapper._forward_train).replace(" ", "")
    assert "pred=self.preprocessor.history_denormalize(predn,target=True)" in src
    assert "self.preprocessor.append_history(inpt,pred," in src
