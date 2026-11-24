"""Tests for the two-model rollout (src/sfno_inference/stitch.py) and its climate_rollout.py switch. DIAGNOSTIC feature;
see the module docstring.

The rollout tests drive the real ``climate_driver.stream_rollout`` on the tiny pack of ``test_climate_driver.py``,
with its real-preprocessor stand-in models, so the forcing cache and ``append_history`` are the real ones. Each guard
test seeds the fault it exists for and asserts it is caught.

Needs torch + makani + h5py + netCDF4: run on a compute node (the stitch job's G0).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import test_climate_driver as T  # noqa: E402
from test_climate_driver import pack, yd  # noqa: E402,F401  -- fixtures

import climate_rollout as CR  # noqa: E402
from sfno_inference import climate_driver as cd  # noqa: E402
from sfno_inference import stitch as st  # noqa: E402
from sfno_training.models import z3_hypso_fix as Z  # noqa: E402

FPY = T.FPY
IC_ACROSS = FPY + 1440            # 2044 frame 1440: a 50-step roll crosses into 2045


class RecWrapper(T.MixWrapper):
    """MixWrapper that also records the state it was given."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.inputs = []

    def forward(self, inp):
        self.inputs.append(inp.detach().clone())
        return super().forward(inp)


def _roll(wrapper, pack, yd, ic, n, chunk=7):
    preds = []

    def on_step(k, pred):
        preds.append(pred)
        return True

    cd.stream_rollout(wrapper=wrapper, dataset=T._dataset(yd, pack), ic_global_idx=ic, n_steps=n,
                      chunk_len=chunk, eval_params=T._eval_params(pack), device="cpu", on_step=on_step)
    return torch.cat(preds, 0)


# ---------------------------------------------------------------------------
# channel selection and refusals
# ---------------------------------------------------------------------------

def test_parse_levels():
    assert st.parse_levels("0-4") == [0, 1, 2, 3, 4]
    assert st.parse_levels("3,0") == [0, 3]
    for bad in ("", "1,1", "-1", "4-2"):
        with pytest.raises(ValueError):
            st.parse_levels(bad)


def test_donor_channel_index_picks_every_variable_at_the_levels():
    names = ["PS", "TMQ"] + [f"{v}_l{k:02d}" for v in ("T", "U") for k in range(7)] + ["PRECT"]
    idx, got = st.donor_channel_index(names, [0, 1, 2, 3, 4])
    assert got == [f"{v}_l{k:02d}" for v in ("T", "U") for k in range(5)]
    assert [names[i] for i in idx] == got


def test_production_channel_list_gives_25():
    names = (["PS", "TREFHT", "U10", "RHREFHT", "PSL", "TMQ", "FSNT", "FSNTOA"]
             + [f"{v}_l{k:02d}" for v in ("T", "U", "V", "Z3", "RELHUM") for k in range(18)] + ["PRECT"])
    idx, got = st.donor_channel_index(names, st.parse_levels("0-4"))
    assert len(idx) == 25 and set(n.split("_l")[0] for n in got) == {"T", "U", "V", "Z3", "RELHUM"}
    assert not {"PS", "TMQ", "PRECT"} & set(got)


def test_donor_channel_index_refuses_a_hole():
    names = ["T_l00", "T_l01", "U_l00"]
    with pytest.raises(st.StitchError, match="U lacks levels"):
        st.donor_channel_index(names, [0, 1])
    with pytest.raises(st.StitchError, match="no <VAR>_lNN"):
        st.donor_channel_index(["PS", "TMQ"], [0])


def _params(**kw):
    base = dict(channel_names=["a", "b"], n_state_channels=1, amp_enabled=False, amp_dtype=torch.float32,
                global_means_path=None, global_stds_path=None)
    base.update(kw)
    return SimpleNamespace(**base)


def test_check_compatible(tmp_path):
    st.check_compatible(_params(), _params())
    with pytest.raises(st.StitchError, match="channel_names"):
        st.check_compatible(_params(), _params(channel_names=["a", "c"]))
    with pytest.raises(st.StitchError, match="amp_dtype"):
        st.check_compatible(_params(), _params(amp_dtype=torch.bfloat16))
    p, q, r = tmp_path / "m.npy", tmp_path / "copy.npy", tmp_path / "other.npy"
    np.save(p, np.arange(3.0))
    np.save(q, np.arange(3.0))
    np.save(r, np.arange(3.0) + 1e-7)
    st.check_compatible(_params(global_means_path=str(p)), _params(global_means_path=str(p)))
    # load_eval_params points each run at its own copy: equal contents under two paths are compatible
    st.check_compatible(_params(global_means_path=str(p)), _params(global_means_path=str(q)))
    with pytest.raises(st.StitchError, match="global_means_path: contents differ"):
        st.check_compatible(_params(global_means_path=str(p)), _params(global_means_path=str(r)))
    with pytest.raises(st.StitchError, match="global_means_path: set for one run only"):
        st.check_compatible(_params(global_means_path=str(p)), _params())


def test_real_hook_l15_17_gives_no_weight_to_l00_04():
    lev = np.array([4.715, 10.655, 19.235, 28.8, 50.1, 69.6, 96.5, 145.0, 201.0, 256.7, 302.2, 386.0, 492.5,
                    608.6, 713.7, 849.7, 925.5, 998.496])
    M = Z.thickness_weights(lev)[[15, 16, 17]]
    assert np.all(M[:, :15] == 0)
    # the trapezoid runs from level j down to the surface: Z3_l15 reads T_l15-17, Z3_l16 T_l16-17, Z3_l17 T_l17
    assert np.array_equal(M[:, 15:] != 0, np.triu(np.ones((3, 3), bool)))


def test_hook_overlap_is_refused():
    fix = SimpleNamespace(i_z=[5], i_t=[0, 1], M=torch.tensor([[0.0, 1.0]]))
    st.check_hook_disjoint(fix, [0])                      # T at index 0 has zero weight
    with pytest.raises(st.StitchError, match="reads donor channel 1"):
        st.check_hook_disjoint(fix, [1])
    with pytest.raises(st.StitchError, match="writes a donor channel"):
        st.check_hook_disjoint(fix, [5])
    st.check_hook_disjoint(None, [5])


def test_dry_air_overlap_is_refused():
    fix = SimpleNamespace(i_ps=0, i_q=4)
    st.check_dry_air_disjoint(fix, [1, 2])
    with pytest.raises(st.StitchError, match="PS or TMQ"):
        st.check_dry_air_disjoint(fix, [4])


def test_same_object_or_shared_preprocessor_is_refused():
    a = T.MixWrapper()
    with pytest.raises(st.StitchError, match="same object"):
        st.StitchWrapper(a, a, [1])
    b = T.MixWrapper(seed=1)
    b.preprocessor = a.preprocessor
    with pytest.raises(st.StitchError, match="share a preprocessor"):
        st.StitchWrapper(a, b, [1])


def test_twin_delegates_reads_and_refuses_writes():
    a, b = T.MixWrapper(), T.MixWrapper(seed=1)
    w = st.StitchWrapper(a, b, [1])
    assert w.preprocessor.n_state_channels == a.preprocessor.n_state_channels
    assert w.preprocessor.training is False
    with pytest.raises(st.StitchError, match="read-only"):
        w.preprocessor.n_state_channels = 3


# ---------------------------------------------------------------------------
# the rollout
# ---------------------------------------------------------------------------

def test_identical_donor_is_bitwise_the_plain_rollout(pack, yd):
    ref = _roll(T.MixWrapper(seed=0), pack, yd, IC_ACROSS, 50)
    got = _roll(st.StitchWrapper(T.MixWrapper(seed=0), T.MixWrapper(seed=0), [0, 2, 5]), pack, yd, IC_ACROSS, 50)
    assert T._mismatch_steps(got, ref) == []


def test_step_one_is_the_donor_at_idx_and_the_primary_elsewhere(pack, yd):
    idx = [1, 3, 5]
    rest = [c for c in range(T.C_OUT) if c not in idx]
    p1 = _roll(T.MixWrapper(seed=0), pack, yd, FPY + 100, 1)
    d1 = _roll(T.MixWrapper(seed=1), pack, yd, FPY + 100, 1)
    s1 = _roll(st.StitchWrapper(T.MixWrapper(seed=0), T.MixWrapper(seed=1), idx), pack, yd, FPY + 100, 1)
    assert torch.equal(s1[:, idx], d1[:, idx]) and torch.equal(s1[:, rest], p1[:, rest])
    assert not torch.equal(p1[:, idx], d1[:, idx])        # the two models differ, so the test can fail


def test_both_models_get_the_stitched_state_and_the_same_forcing(pack, yd):
    prim, don = RecWrapper(seed=0), RecWrapper(seed=1)
    preds = _roll(st.StitchWrapper(prim, don, [1, 3]), pack, yd, IC_ACROSS, 50)
    assert len(prim.inputs) == len(don.inputs) == 50
    for k in range(1, 50):
        fed = preds[k - 1: k, : T.CS]                       # the stitched prediction, diagnostic tail stripped
        assert torch.equal(prim.inputs[k], fed) and torch.equal(don.inputs[k], fed)
    assert all(torch.equal(a, b) for a, b in zip(prim.seen_forcing, don.seen_forcing))
    plain = _roll(T.MixWrapper(seed=0), pack, yd, IC_ACROSS, 50)
    assert T._mismatch_steps(preds, plain)[:1] == [1]        # the splice is live from step 1


def test_seeded_donor_cache_fault_is_refused(pack, yd, monkeypatch):
    don = T.MixWrapper(seed=1)
    real = don.preprocessor.cache_unpredicted_features

    def shifted(x, y, xz=None, yz=None):
        return real(x, y, None if xz is None else xz + 1.0, yz)

    monkeypatch.setattr(don.preprocessor, "cache_unpredicted_features", shifted)
    with pytest.raises(st.StitchError, match="STITCH_CACHE_DIVERGED at cache_unpredicted_features"):
        _roll(st.StitchWrapper(T.MixWrapper(seed=0), don, [1]), pack, yd, FPY + 100, 5)


def test_seeded_skipped_donor_append_history_is_refused(pack, yd, monkeypatch):
    don = T.MixWrapper(seed=1)
    real = don.preprocessor.append_history
    monkeypatch.setattr(don.preprocessor, "append_history",
                        lambda x1, x2, step, update_state=True: real(x1, x2, step, update_state=False))
    with pytest.raises(st.StitchError, match="STITCH_CACHE_DIVERGED at append_history"):
        _roll(st.StitchWrapper(T.MixWrapper(seed=0), don, [1]), pack, yd, FPY + 100, 5)


# ---------------------------------------------------------------------------
# climate_rollout.py switch
# ---------------------------------------------------------------------------

def _args(**kw):
    a = dict(donor_run_dir=Path("/nonexistent"), donor_ckpt=Path("/nonexistent.tar"), donor_levels="0-4",
             donor_dry_air_fix="config", amp="config")
    a.update(kw)
    return SimpleNamespace(**a)


def test_build_stitch_needs_all_three_donor_args():
    for k in ("donor_run_dir", "donor_ckpt", "donor_levels"):
        with pytest.raises(ValueError, match="go together"):
            CR.build_stitch(_args(**{k: None if k != "donor_levels" else ""}), None, None, [], None, "cpu")


def test_build_stitch_refuses_an_amp_override():
    with pytest.raises(ValueError, match="--amp override"):
        CR.build_stitch(_args(amp="bf16"), None, None, [], None, "cpu")


def test_donor_flags_default_off():
    a = CR._parse_args(["--run-dir", "r", "--ckpt", "c", "--start", "2044", "0", "--n-steps", "1",
                        "--member-id", "m", "--out", "o.nc"])
    assert a.donor_run_dir is None and a.donor_ckpt is None and a.donor_levels == ""
