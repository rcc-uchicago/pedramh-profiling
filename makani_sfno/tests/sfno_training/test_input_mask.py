"""Tests for the input mask (src/sfno_training/models/input_mask.py) and its wiring into PlasimPreprocessor
(EZ-fluxdiag, runs/makani_eval/ez_fluxdiag_2026-12-04/PREREG.md):

- the masked channels' input slots become their z-space time mean, and every other channel is bitwise unchanged;
- off (unset, or a preprocessor built without __init__) is a pass-through: the same object comes back;
- targets are never masked, and the state fixes cache the real (unmasked) input;
- no gradient flows through a masked slot;
- makani calls the slot before every model call, in the training rollout and in eval;
- refusals: non-state channels, unknown names, n_history != 0, a wrong grid.

Needs torch + makani: run on a compute node (the smoke job's G0).
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

from makani.models.stepper import MultiStepWrapper, SingleStepWrapper  # noqa: E402

from sfno_training.models import input_mask as IM  # noqa: E402
from sfno_training.models import mass_fix as D  # noqa: E402
from sfno_training.models import preprocessor as P  # noqa: E402

import test_z3_hypso_fix as T  # noqa: E402  (synthetic channels, stats and the stub_base fixture)
from test_z3_hypso_fix import stub_base  # noqa: E402,F401  (fixture, used by name)

NAMES, MU, SD, TM, H, W = T.NAMES, T.MU, T.SD, T.TM, T.H, T.W
N_STATE = len(NAMES) - 1                    # PRECT is the diagnostic tail
MASK = ["TMQ", "PS"]                        # deliberately out of order: the mask sorts by state position


def _mask(names=MASK, **kw):
    kw.setdefault("global_means", MU)
    kw.setdefault("global_stds", SD)
    kw.setdefault("time_means", TM)
    return IM.InputMask(channel_names=NAMES, n_state=N_STATE, names=names, **kw)


def _inp(seed=21, B=2, C=N_STATE):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, C, H, W, generator=g, dtype=torch.float32)


def _want_fill(name):
    j = NAMES.index(name)
    return torch.as_tensor((TM[0][j] - MU[j]) / SD[j], dtype=torch.float32)


def test_masked_slots_become_the_time_mean_and_the_rest_is_bitwise():
    m = _mask()
    assert m.names == ["PS", "TMQ"] and m.idx == [0, NAMES.index("TMQ")]
    inp = _inp()
    before = inp.clone()
    out = m(inp)
    assert torch.equal(inp, before)                                  # the input is not modified in place
    for name in MASK:
        j = NAMES.index(name)
        for b in range(inp.shape[0]):
            assert torch.allclose(out[b, j], _want_fill(name), rtol=0, atol=1e-6)
    keep = [j for j in range(inp.shape[1]) if j not in m.idx]
    assert torch.equal(out[:, keep], inp[:, keep])
    assert out.dtype == inp.dtype


def test_forcing_channels_after_the_state_are_untouched():
    m = _mask()
    inp = _inp(C=N_STATE + 3)                                        # 3 forcing channels appended
    out = m(inp)
    assert torch.equal(out[:, N_STATE:], inp[:, N_STATE:])


def test_wider_stats_are_read_through_out_channels():
    extra = 2                                                        # a pack with 2 channels the run drops
    width = len(NAMES) + extra
    rows = list(range(extra, width))                                 # the run's out_channels into the wide file
    mu = np.concatenate([np.full(extra, 7.0), MU])
    sd = np.concatenate([np.full(extra, 3.0), SD])
    tm = np.concatenate([np.full((1, extra, H, W), 9.0), TM], axis=1)
    wide = _mask(global_means=mu, global_stds=sd, time_means=tm, stats_index=rows)
    inp = _inp(22)
    assert torch.equal(wide(inp), _mask()(inp))
    with pytest.raises(ValueError, match="INPUT_MASK"):
        _mask(global_means=mu, global_stds=sd, time_means=tm)         # wider stats and no index: refused


def test_no_gradient_through_a_masked_slot():
    m = _mask()
    inp = _inp(23).requires_grad_(True)
    m(inp).sum().backward()
    g = inp.grad
    assert torch.count_nonzero(g[:, m.idx]) == 0
    keep = [j for j in range(inp.shape[1]) if j not in m.idx]
    assert torch.equal(g[:, keep], torch.ones_like(g[:, keep]))


@pytest.mark.parametrize("names, match", [
    (["PRECT"], "not state channels"),                               # the diagnostic tail is never an input
    (["NOPE"], "not state channels"),
    ([], "no channels"),
])
def test_refusals(names, match):
    with pytest.raises(ValueError, match=match):
        _mask(names=names)


def test_wrong_grid_is_refused():
    with pytest.raises(ValueError, match="grid"):
        _mask()(torch.zeros(1, N_STATE, H + 1, W))


# ---------------------------------------------------------------------------
# PlasimPreprocessor wiring (stock Preprocessor2D methods stubbed to identity)
# ---------------------------------------------------------------------------

def _pp(mask=None, dry_fix=None, set_attr=True):
    pp = P.PlasimPreprocessor.__new__(P.PlasimPreprocessor)
    torch.nn.Module.__init__(pp)
    pp.n_state_channels = N_STATE
    pp.n_full_out_channels = len(NAMES)
    pp.dry_air_fix = dry_fix
    pp.soil_moisture_fix = None
    pp.z3_hypso_fix = None
    if set_attr:
        pp.input_mask = mask
    pp._fix_inp_state = None
    return pp


def test_preprocessor_off_is_a_pass_through(stub_base):
    for pp in (_pp(), _pp(set_attr=False)):          # built without __init__ too (climate-driver tests do this)
        inp = _inp(24)
        assert pp.append_unpredicted_features(inp) is inp


def test_preprocessor_masks_inputs_but_not_targets(stub_base):
    m = _mask()
    pp = _pp(mask=m)
    inp = _inp(25)
    assert torch.equal(pp.append_unpredicted_features(inp), m(inp))
    assert pp.append_unpredicted_features(inp, target=True) is inp


def test_state_fixes_cache_the_unmasked_input(stub_base):
    dry = D.DryAirFix(channel_names=NAMES, global_means=MU, global_stds=SD, nlat=H)
    pp = _pp(mask=_mask(), dry_fix=dry)
    inp = _inp(26)
    out = pp.append_unpredicted_features(inp)
    assert torch.equal(pp._fix_inp_state, inp[:, :N_STATE])        # the dry-air fix reads the real PS and TMQ
    assert not torch.equal(out[:, 0], inp[:, 0])                    # while the network sees the masked PS


def test_build_from_params(tmp_path):
    np.save(tmp_path / "m.npy", MU.reshape(1, -1, 1, 1))
    np.save(tmp_path / "s.npy", SD.reshape(1, -1, 1, 1))
    np.save(tmp_path / "t.npy", TM)
    kw = dict(channel_names=NAMES, n_state_channels=N_STATE, global_means_path=str(tmp_path / "m.npy"),
              global_stds_path=str(tmp_path / "s.npy"), time_means_path=str(tmp_path / "t.npy"),
              input_mask_channels=MASK)
    m = P._build_input_mask(SimpleNamespace(n_history=0, **kw))
    inp = _inp(27)
    assert m.names == ["PS", "TMQ"] and torch.equal(m(inp), _mask()(inp))
    with pytest.raises(ValueError, match="n_history"):
        P._build_input_mask(SimpleNamespace(n_history=1, **kw))
    assert not P._pget(SimpleNamespace(), "input_mask_channels", None)
    assert not P._pget({"input_mask_channels": []}, "input_mask_channels", None)


def test_makani_calls_the_slot_before_every_model_call():
    """The mask sits in append_unpredicted_features; every makani forward must call it on the step's input before
    the model, including each step of the training rollout (where the fed-back prediction is re-masked)."""
    train = inspect.getsource(MultiStepWrapper._forward_train)
    assert "append_unpredicted_features(inpt)" in train
    assert train.index("append_unpredicted_features(inpt)") < train.index("self.model(")
    assert train.index("for step in range") < train.index("append_unpredicted_features(inpt)")
    for fn in (MultiStepWrapper._forward_eval, SingleStepWrapper.forward):
        src = inspect.getsource(fn)
        assert "append_unpredicted_features(inp)" in src
        assert src.index("append_unpredicted_features(inp)") < src.index("self.model(")
