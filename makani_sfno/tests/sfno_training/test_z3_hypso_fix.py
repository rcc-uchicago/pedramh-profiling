"""Tests for the hydrostatic near-surface Z3 replacement (src/sfno_training/models/z3_hypso_fix.py), its wiring into
PlasimPreprocessor, and the climate_rollout.py helpers that switch it on. DIAGNOSTIC feature; see the module
docstring.

Needs torch + makani: run on a compute node (the T1 job's G0).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("makani")

from sfno_training.models import mass_fix as D  # noqa: E402
from sfno_training.models import preprocessor as P  # noqa: E402
from sfno_training.models import z3_hypso_fix as Z  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import climate_rollout as CR  # noqa: E402

NL = Z.NLEV
T_NAMES = [f"T_l{k:02d}" for k in range(NL)]
Z_NAMES = [f"Z3_l{k:02d}" for k in range(NL)]
NAMES = ["PS"] + T_NAMES + Z_NAMES + ["TMQ", "PRECT"]          # 39 state-like + diagnostic tail
H, W = 6, 12
LEV = np.array([4.715, 10.655, 19.235, 28.8, 50.1, 69.6, 96.5, 145.0, 201.0, 256.7, 302.2, 386.0, 492.5,
                608.6, 713.7, 849.7, 925.5, 998.496])
LEVELS = [15, 16, 17]
I_T = [NAMES.index(n) for n in T_NAMES]
I_Z = [NAMES.index(n) for n in Z_NAMES]


def _stats(seed=0):
    rng = np.random.default_rng(seed)
    mu = np.zeros(len(NAMES))
    sd = np.ones(len(NAMES))
    mu[0], sd[0] = 98000.0, 9000.0
    mu[I_T], sd[I_T] = 250.0 + 2.0 * np.arange(NL), 10.0 + rng.random(NL)
    mu[I_Z], sd[I_Z] = np.linspace(40000.0, 300.0, NL), 500.0 + 100.0 * rng.random(NL)
    mu[-2:], sd[-2:] = (25.0, 1e-5), (15.0, 1e-5)
    tm = mu[:, None, None] + 0.5 * sd[:, None, None] * rng.normal(size=(len(NAMES), H, W))
    return mu, sd, tm[None]                                       # time means as stored: (1, C, H, W)


MU, SD, TM = _stats()


def _fix(levels=LEVELS, **kw):
    kw.setdefault("global_means", MU)
    kw.setdefault("global_stds", SD)
    kw.setdefault("time_means", TM)
    return Z.Z3HypsoFix(channel_names=NAMES, lev_hpa=LEV, levels=levels, **kw)


def _z(phys):
    return (phys - MU[None, :, None, None]) / SD[None, :, None, None]


def _phys(z):
    return z * SD[None, :, None, None] + MU[None, :, None, None]


def _pred(seed=1, B=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, len(NAMES), H, W, generator=g, dtype=torch.float64)


def _numpy_d1(phys_t, levels):
    """Independent reference: Z3_j = C_Z3_j + (R/g) ∫ (T - C_T) d ln σ, trapezoid written as a per-cell loop."""
    ls = np.append(np.log(LEV / 1000.0), 0.0)
    c_t, c_z = TM[0][I_T], TM[0][I_Z]
    out = np.empty((phys_t.shape[0], len(levels), H, W))
    for b in range(phys_t.shape[0]):
        dt = phys_t[b] - c_t
        dt_nodes = np.concatenate([dt, dt[-1:]])                  # surface node carries T_l17
        for n, j in enumerate(levels):
            s = np.zeros((H, W))
            for k in range(j, NL):
                s += 0.5 * (dt_nodes[k] + dt_nodes[k + 1]) * (ls[k + 1] - ls[k])
            out[b, n] = c_z[j] + Z.R_OVER_G * s
    return out


def test_weights_match_isothermal_closed_form():
    # a column-uniform anomaly dT raises Z3_j by (R/g) dT (-ln sigma_j)
    M = Z.thickness_weights(LEV)
    np.testing.assert_allclose(M.sum(axis=1), Z.R_OVER_G * -np.log(LEV / 1000.0), rtol=1e-12)
    assert M.shape == (NL, NL) and np.allclose(np.tril(M, -1), 0.0)


def test_anchor_returns_the_climatological_z3():
    phys = np.broadcast_to(TM[0], (2, len(NAMES), H, W)).copy()
    out = _fix()(torch.as_tensor(_z(phys)))
    got = _phys(out.numpy())[:, [I_Z[j] for j in LEVELS]]
    np.testing.assert_allclose(got, TM[0][[I_Z[j] for j in LEVELS]][None].repeat(2, 0), rtol=1e-12, atol=1e-9)


def test_matches_independent_reference():
    pred = _pred(2)
    out = _fix()(pred)
    want = _numpy_d1(_phys(pred.numpy())[:, I_T], LEVELS)
    got = _phys(out.numpy())[:, [I_Z[j] for j in LEVELS]]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-8)


def test_all_levels_match_reference():
    pred = _pred(3)
    levels = list(range(NL))
    want = _numpy_d1(_phys(pred.numpy())[:, I_T], levels)
    got = _phys(_fix(levels)(pred).numpy())[:, I_Z]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-8)


def test_only_the_chosen_z3_channels_change():
    pred = _pred(4).float()
    out = _fix()(pred)
    changed = [I_Z[j] for j in LEVELS]
    keep = [i for i in range(len(NAMES)) if i not in changed]
    assert torch.equal(out[:, keep], pred[:, keep])               # bitwise, incl. the other Z3 levels and T
    assert not torch.equal(out[:, changed], pred[:, changed])


def test_is_linear_in_t():
    f = _fix()
    a, b = _pred(5), _pred(6)
    c = _z(TM[0][None].repeat(2, 0))                              # the anchor in z-space
    za = _phys(f(a).numpy()) - _phys(f(torch.as_tensor(c)).numpy())
    zb = _phys(f(b).numpy()) - _phys(f(torch.as_tensor(c)).numpy())
    ab = a + b - torch.as_tensor(c)
    zab = _phys(f(ab).numpy()) - _phys(f(torch.as_tensor(c)).numpy())
    sel = [I_Z[j] for j in LEVELS]
    np.testing.assert_allclose(zab[:, sel], za[:, sel] + zb[:, sel], rtol=1e-9, atol=1e-6)


def test_dtypes():
    pred = _pred(7)
    assert _fix()(pred.to(torch.bfloat16)).dtype == torch.float32
    assert _fix()(pred.float()).dtype == torch.float32
    assert _fix()(pred).dtype == torch.float64


def test_time_means_accepted_with_or_without_leading_axis():
    pred = _pred(8)
    assert torch.equal(_fix(time_means=TM)(pred), _fix(time_means=TM[0])(pred))


def test_refusals():
    with pytest.raises(ValueError, match="levels"):
        _fix(levels=[18])
    with pytest.raises(ValueError, match="levels"):
        _fix(levels=[])
    with pytest.raises(ValueError, match="Z3_l17"):
        Z.Z3HypsoFix(channel_names=NAMES[:-3] + ["TMQ", "PRECT"], global_means=MU[:-1], global_stds=SD[:-1],
                     time_means=TM[:, :-1], lev_hpa=LEV, levels=LEVELS)
    with pytest.raises(ValueError, match="level table"):
        Z.Z3HypsoFix(channel_names=NAMES, global_means=MU, global_stds=SD, time_means=TM,
                     lev_hpa=LEV[::-1], levels=LEVELS)
    with pytest.raises(ValueError, match="time means"):
        _fix(time_means=TM[:, :-1])
    with pytest.raises(ValueError, match="means have"):
        _fix(global_stds=SD[:-1])
    with pytest.raises(ValueError, match="grid"):
        _fix()(torch.zeros(1, len(NAMES), H + 1, W, dtype=torch.float64))


# ---------------------------------------------------------------------------
# channel-subset runs: full-width stats and time means, indexed by out_channels
# ---------------------------------------------------------------------------

def test_stats_width_refusal_is_tagged_for_this_fix():
    wide = np.concatenate([MU, [0.0]])
    with pytest.raises(ValueError, match="^Z3_HYPSO_FIX: .*no out_channels"):
        _fix(global_means=wide, global_stds=np.concatenate([SD, [1.0]]))


def test_subset_stats_are_read_by_out_channels():
    extra = 3
    rng = np.random.default_rng(9)
    wide_mu = np.concatenate([rng.random(extra), MU])
    wide_sd = np.concatenate([1.0 + rng.random(extra), SD])
    wide_tm = np.concatenate([rng.random((1, extra, H, W)), TM], axis=1)
    out_ch = list(range(extra, extra + len(NAMES)))
    f = _fix(global_means=wide_mu, global_stds=wide_sd, time_means=wide_tm, stats_index=out_ch)
    pred = _pred(10)
    assert torch.equal(f(pred), _fix()(pred))


# ---------------------------------------------------------------------------
# PlasimPreprocessor wiring (stock Preprocessor2D methods stubbed to identity)
# ---------------------------------------------------------------------------

@pytest.fixture
def stub_base(monkeypatch):
    base = P.Preprocessor2D
    monkeypatch.setattr(base, "append_unpredicted_features", lambda self, inp, target=False: inp)
    monkeypatch.setattr(base, "history_denormalize", lambda self, xn, target=False: xn)


def _pp(dry_fix=None, z3_fix=None, set_z3_attr=True):
    pp = P.PlasimPreprocessor.__new__(P.PlasimPreprocessor)
    torch.nn.Module.__init__(pp)
    pp.n_state_channels = len(NAMES) - 1
    pp.n_full_out_channels = len(NAMES)
    pp.dry_air_fix = dry_fix
    pp.soil_moisture_fix = None
    if set_z3_attr:
        pp.z3_hypso_fix = z3_fix
    pp._fix_inp_state = None
    return pp


def test_preprocessor_flag_off_is_a_pass_through(stub_base):
    for pp in (_pp(), _pp(set_z3_attr=False)):       # built without __init__ too (climate-driver tests do this)
        inp, pred = _pred(11)[:, :-1], _pred(12)
        assert pp.append_unpredicted_features(inp) is inp
        assert pp.history_denormalize(pred, target=True) is pred   # bitwise: the same object
        assert pp._fix_inp_state is None


def test_preprocessor_applies_the_fix_on_targets_only(stub_base):
    f = _fix()
    pp = _pp(z3_fix=f)
    pred = _pred(13)
    assert torch.equal(pp.history_denormalize(pred, target=True), f(pred))
    assert pp.history_denormalize(pred, target=False) is pred


def test_preprocessor_composes_with_the_dry_air_fix(stub_base):
    dry = D.DryAirFix(channel_names=NAMES, global_means=MU, global_stds=SD, nlat=H)
    f = _fix()
    pp = _pp(dry_fix=dry, z3_fix=f)
    inp, pred = _pred(14)[:, :-1], _pred(15)
    pp.append_unpredicted_features(inp)
    out = pp.history_denormalize(pred, target=True)
    want = f(dry(inp, pred))
    assert torch.equal(out, want)
    assert torch.equal(out[:, 0], dry(inp, pred)[:, 0])          # dry-air PS unchanged by the Z3 fix
    assert pp._fix_inp_state is None


def test_build_from_params(tmp_path):
    np.save(tmp_path / "m.npy", MU.reshape(1, -1, 1, 1))
    np.save(tmp_path / "s.npy", SD.reshape(1, -1, 1, 1))
    np.save(tmp_path / "t.npy", TM)
    prm = SimpleNamespace(channel_names=NAMES, global_means_path=str(tmp_path / "m.npy"),
                          global_stds_path=str(tmp_path / "s.npy"), time_means_path=str(tmp_path / "t.npy"),
                          z3_hypso_levels=LEVELS, z3_hypso_lev_hpa=list(LEV))
    f = P._build_z3_hypso_fix(prm)
    assert f.levels == LEVELS and f.i_z == [I_Z[j] for j in LEVELS]
    pred = _pred(16)
    assert torch.equal(f(pred), _fix()(pred))
    assert not P._pget(SimpleNamespace(), "z3_hypso_levels", None)
    assert not P._pget({"z3_hypso_levels": []}, "z3_hypso_levels", None)


# ---------------------------------------------------------------------------
# climate_rollout.py helpers
# ---------------------------------------------------------------------------

def test_parse_levels():
    assert CR.parse_z3_hypso_levels("") == []
    assert CR.parse_z3_hypso_levels(" ") == []
    assert CR.parse_z3_hypso_levels("17,15,16") == [15, 16, 17]
    for bad in ("18", "-1", "15,15", "a"):
        with pytest.raises(ValueError):
            CR.parse_z3_hypso_levels(bad)


def test_pack_level_hpa(tmp_path):
    table = [{"index": k, "exact_dataset_suffix": str(LEV[k])} for k in range(NL)][::-1]
    (tmp_path / "metadata").mkdir()
    meta = {"attrs": {"level_coordinate": "sigma-like, NOT isobaric", "level_table": table}}
    (tmp_path / "metadata" / "data.json").write_text(json.dumps(meta))
    assert CR.pack_level_hpa(tmp_path) == [float(x) for x in LEV]
    meta["attrs"]["level_coordinate"] = "pressure"
    (tmp_path / "metadata" / "data.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="sigma"):
        CR.pack_level_hpa(tmp_path)


# ---------------------------------------------------------------------------
# D2 mode (T2): + moisture (virtual T) and the hybrid PS term, with training-year offsets
# ---------------------------------------------------------------------------

RH_NAMES = [f"RELHUM_l{k:02d}" for k in range(NL)]
NAMES2 = ["PS"] + T_NAMES + Z_NAMES + RH_NAMES + ["TMQ", "PRECT"]
I2_T = [NAMES2.index(n) for n in T_NAMES]
I2_Z = [NAMES2.index(n) for n in Z_NAMES]
I2_RH = [NAMES2.index(n) for n in RH_NAMES]
LEVELS2 = [13, 14, 15, 16, 17]


def _stats2(seed=20):
    rng = np.random.default_rng(seed)
    mu = np.zeros(len(NAMES2))
    sd = np.ones(len(NAMES2))
    mu[0], sd[0] = 98000.0, 9000.0
    mu[I2_T], sd[I2_T] = 220.0 + 4.0 * np.arange(NL), 10.0 + rng.random(NL)
    mu[I2_Z], sd[I2_Z] = np.linspace(40000.0, 300.0, NL), 500.0 + 100.0 * rng.random(NL)
    mu[I2_RH], sd[I2_RH] = 50.0, 30.0
    mu[-2:], sd[-2:] = (25.0, 1e-5), (15.0, 1e-5)
    tm = mu[:, None, None] + 0.3 * sd[:, None, None] * rng.normal(size=(len(NAMES2), H, W))
    st = {"xbar": 0.5 * rng.normal(size=(H, W)), "mbar": 40.0 + rng.normal(size=(NL, H, W)),
          "rbar": rng.normal(size=(NL, H, W)), "f": np.linspace(0.85, 3e-4, NL)}
    return mu, sd, tm[None], st


MU2, SD2, TM2, ST2 = _stats2()


def _fix2(levels=LEVELS2, d2=True, **kw):
    kw.setdefault("global_means", MU2)
    kw.setdefault("global_stds", SD2)
    kw.setdefault("time_means", TM2)
    kw.setdefault("d2_stats", ST2 if d2 else None)
    return Z.Z3HypsoFix(channel_names=NAMES2, lev_hpa=LEV, levels=levels, **kw)


def _phys2(z):
    return z * SD2[None, :, None, None] + MU2[None, :, None, None]


def _z2(phys):
    return (phys - MU2[None, :, None, None]) / SD2[None, :, None, None]


def _pred2(seed=21, B=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, len(NAMES2), H, W, generator=g, dtype=torch.float64)


def _numpy_trap(field, j):
    """(R/g) ∫ field d ln σ from level j down to the surface node (which carries level 17), as a per-cell loop."""
    ls = np.append(np.log(LEV / 1000.0), 0.0)
    nodes = np.concatenate([field, field[-1:]])
    s = np.zeros(field.shape[1:])
    for k in range(j, NL):
        s += 0.5 * (nodes[k] + nodes[k + 1]) * (ls[k + 1] - ls[k])
    return Z.R_OVER_G * s


def _numpy_qsat(T, p):
    es = np.minimum(611.2 * np.exp(17.67 * (T - 273.15) / (T - 273.15 + 243.5)), 0.5 * p)
    return 0.622 * es / (p - 0.378 * es)


def _numpy_d2(phys, levels, st=ST2):
    """Independent reference for d2_6h.assemble: D1 + r̄ + (m - m̄) + f (x - x̄), written out per level."""
    tm = TM2[0]
    out = np.empty((phys.shape[0], len(levels), H, W))
    for b in range(phys.shape[0]):
        T, RH, PS = phys[b, I2_T], phys[b, I2_RH], phys[b, 0]
        q = np.clip(RH, 0.0, None) / 100.0 * _numpy_qsat(T, (LEV / 1000.0)[:, None, None] * PS[None])
        x = Z.R_OVER_G * T[NL - 1] * np.log(PS / tm[0])
        for n, j in enumerate(levels):
            d1 = tm[I2_Z[j]] + _numpy_trap(T - tm[I2_T], j)
            m = _numpy_trap(0.608 * T * q, j)
            out[b, n] = d1 + st["rbar"][j] + (m - st["mbar"][j]) + st["f"][j] * (x - st["xbar"])
    return out


def test_qsat_known_values():
    t = torch.tensor([273.15, 400.0], dtype=torch.float64)
    p = torch.tensor([1.0e5, 1.0e3], dtype=torch.float64)
    q = Z.qsat(t, p).numpy()
    np.testing.assert_allclose(q[0], 0.622 * 611.2 / (1.0e5 - 0.378 * 611.2), rtol=1e-14)
    np.testing.assert_allclose(q[1], 0.622 * 500.0 / (1.0e3 - 0.378 * 500.0), rtol=1e-14)    # e_s capped at p/2


def test_mode_attribute():
    assert _fix().mode == "D1"
    assert _fix2(d2=False).mode == "D1"
    assert _fix2().mode == "D2"


def test_d2_matches_independent_reference():
    pred = _pred2(22)
    want = _numpy_d2(_phys2(pred.numpy()), LEVELS2)
    got = _phys2(_fix2()(pred).numpy())[:, [I2_Z[j] for j in LEVELS2]]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-8)


def test_d2_all_levels_match_reference():
    pred = _pred2(23)
    levels = list(range(NL))
    want = _numpy_d2(_phys2(pred.numpy()), levels)
    got = _phys2(_fix2(levels)(pred).numpy())[:, I2_Z]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-8)


def test_d2_reduces_to_d1_when_dry_at_climatological_ps_with_zero_terms():
    st0 = {k: np.zeros_like(v) for k, v in ST2.items()}
    phys = _phys2(_pred2(24).numpy())
    phys[:, I2_RH] = 0.0                                          # q = 0, so m = 0
    phys[:, 0] = TM2[0][0]                                        # PS = C_PS, so x = 0
    pred = torch.as_tensor(_z2(phys))
    d2 = Z.Z3HypsoFix(channel_names=NAMES2, global_means=MU2, global_stds=SD2, time_means=TM2, lev_hpa=LEV,
                      levels=LEVELS2, d2_stats=st0)(pred)
    d1 = _fix2(d2=False)(pred)
    np.testing.assert_allclose(_phys2(d2.numpy()), _phys2(d1.numpy()), rtol=0.0, atol=1e-9)


def test_d2_negative_relhum_counts_as_dry():
    phys = _phys2(_pred2(25).numpy())
    neg, zero = phys.copy(), phys.copy()
    neg[:, I2_RH] = -np.abs(neg[:, I2_RH]) - 1.0
    zero[:, I2_RH] = 0.0
    f = _fix2()
    sel = [I2_Z[j] for j in LEVELS2]
    np.testing.assert_allclose(_phys2(f(torch.as_tensor(_z2(neg))).numpy())[:, sel],
                               _phys2(f(torch.as_tensor(_z2(zero))).numpy())[:, sel], rtol=1e-13, atol=1e-9)


def test_d2_only_the_chosen_z3_channels_change():
    pred = _pred2(26).float()
    out = _fix2()(pred)
    changed = [I2_Z[j] for j in LEVELS2]
    keep = [i for i in range(len(NAMES2)) if i not in changed]
    assert torch.equal(out[:, keep], pred[:, keep])               # bitwise: T, RELHUM, PS and the other Z3 levels
    assert not torch.equal(out[:, changed], pred[:, changed])
    assert out.dtype == torch.float32


def test_d2_refusals():
    with pytest.raises(ValueError, match="RELHUM_l00"):
        Z.Z3HypsoFix(channel_names=NAMES, global_means=MU, global_stds=SD, time_means=TM, lev_hpa=LEV,
                     levels=LEVELS, d2_stats=ST2)
    for k in Z.D2_KEYS:
        with pytest.raises(ValueError, match="lacks"):
            _fix2(d2=False, d2_stats={kk: v for kk, v in ST2.items() if kk != k})
    bad_shapes = {"xbar": np.zeros((H + 1, W)), "mbar": np.zeros((NL - 1, H, W)), "rbar": np.zeros((NL, H, W + 1)),
                  "f": np.zeros(NL - 1)}
    for k, v in bad_shapes.items():
        with pytest.raises(ValueError, match=f"d2_stats {k} of shape"):
            _fix2(d2=False, d2_stats={**ST2, k: v})
    nan = ST2["f"].copy()
    nan[3] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        _fix2(d2=False, d2_stats={**ST2, "f": nan})
    tm_bad = TM2.copy()
    tm_bad[0, 0, 0, 0] = 0.0
    with pytest.raises(ValueError, match="time-mean PS"):
        _fix2(time_means=tm_bad)


def test_d2_build_from_params(tmp_path):
    np.save(tmp_path / "m.npy", MU2.reshape(1, -1, 1, 1))
    np.save(tmp_path / "s.npy", SD2.reshape(1, -1, 1, 1))
    np.save(tmp_path / "t.npy", TM2)
    np.savez(tmp_path / "d2.npz", n=np.int64(7), **ST2)
    prm = SimpleNamespace(channel_names=NAMES2, global_means_path=str(tmp_path / "m.npy"),
                          global_stds_path=str(tmp_path / "s.npy"), time_means_path=str(tmp_path / "t.npy"),
                          z3_hypso_levels=LEVELS2, z3_hypso_lev_hpa=list(LEV),
                          z3_hypso_d2_stats=str(tmp_path / "d2.npz"))
    f = P._build_z3_hypso_fix(prm)
    assert f.mode == "D2" and f.levels == LEVELS2
    pred = _pred2(27)
    assert torch.equal(f(pred), _fix2()(pred))
    prm.z3_hypso_d2_stats = None
    assert P._build_z3_hypso_fix(prm).mode == "D1"


def test_d2_preprocessor_composes_with_the_dry_air_fix(stub_base):
    dry = D.DryAirFix(channel_names=NAMES2, global_means=MU2, global_stds=SD2, nlat=H)
    f = _fix2()
    pp = _pp(dry_fix=dry, z3_fix=f)
    pp.n_state_channels = len(NAMES2) - 1
    pp.n_full_out_channels = len(NAMES2)
    inp, pred = _pred2(28)[:, :-1], _pred2(29)
    pp.append_unpredicted_features(inp)
    out = pp.history_denormalize(pred, target=True)
    fixed = dry(inp, pred)
    assert torch.equal(out, f(fixed))                             # D2 reads the dry-air-fixed PS
    assert torch.equal(out[:, 0], fixed[:, 0])


# ---------------------------------------------------------------------------
# mixed mode (T2c): D2 at d2_levels only, D1 at the other hooked levels
# ---------------------------------------------------------------------------

D2_LEVELS3 = [13, 14]
D1_LEVELS3 = [15, 16, 17]


def _numpy_d1_2(phys, levels):
    """D1 on the D2 fixture's stats: C_Z3 + (R/g) ∫ (T - C_T) d ln σ, per level."""
    tm = TM2[0]
    out = np.empty((phys.shape[0], len(levels), H, W))
    for b in range(phys.shape[0]):
        for n, j in enumerate(levels):
            out[b, n] = tm[I2_Z[j]] + _numpy_trap(phys[b, I2_T] - tm[I2_T], j)
    return out


def test_mixed_mode_attribute():
    f = _fix2(d2_levels=D2_LEVELS3)
    assert f.mode == "D1+D2" and f.levels == LEVELS2 and f.d2_levels == D2_LEVELS3
    assert _fix2(d2_levels=LEVELS2).mode == "D2"                     # all levels named = plain D2
    assert _fix2().d2_levels == LEVELS2 and _fix2(d2=False).d2_levels == []


def test_mixed_matches_independent_references():
    pred = _pred2(30)
    phys = _phys2(pred.numpy())
    got = _phys2(_fix2(d2_levels=D2_LEVELS3)(pred).numpy())
    np.testing.assert_allclose(got[:, [I2_Z[j] for j in D2_LEVELS3]], _numpy_d2(phys, D2_LEVELS3),
                               rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(got[:, [I2_Z[j] for j in D1_LEVELS3]], _numpy_d1_2(phys, D1_LEVELS3),
                               rtol=1e-12, atol=1e-8)


def test_mixed_rows_equal_the_single_mode_fixes():
    pred = _pred2(31)
    mixed = _phys2(_fix2(d2_levels=D2_LEVELS3)(pred).numpy())
    d2 = _phys2(_fix2(levels=D2_LEVELS3)(pred).numpy())               # T2-style D2, l13-14 only
    d1 = _phys2(_fix2(levels=D1_LEVELS3, d2=False)(pred).numpy())     # T1's D1, l15-17
    i2, i1 = [I2_Z[j] for j in D2_LEVELS3], [I2_Z[j] for j in D1_LEVELS3]
    np.testing.assert_allclose(mixed[:, i2], d2[:, i2], rtol=1e-13, atol=1e-9)
    np.testing.assert_allclose(mixed[:, i1], d1[:, i1], rtol=1e-13, atol=1e-9)


def test_d2_levels_equal_to_levels_is_t2_bitwise():
    pred = _pred2(32)
    assert torch.equal(_fix2(d2_levels=LEVELS2)(pred), _fix2()(pred))


def test_mixed_only_the_chosen_z3_channels_change():
    pred = _pred2(33).float()
    out = _fix2(d2_levels=D2_LEVELS3)(pred)
    changed = [I2_Z[j] for j in LEVELS2]
    keep = [i for i in range(len(NAMES2)) if i not in changed]
    assert torch.equal(out[:, keep], pred[:, keep])
    assert not torch.equal(out[:, changed], pred[:, changed])
    assert out.dtype == torch.float32


def test_mixed_refusals():
    with pytest.raises(ValueError, match="d2_levels needs d2_stats"):
        _fix2(d2=False, d2_levels=D2_LEVELS3)
    with pytest.raises(ValueError, match="not a non-empty subset"):
        _fix2(d2_levels=[12, 13])
    with pytest.raises(ValueError, match="not a non-empty subset"):
        _fix2(d2_levels=[])


def test_mixed_build_from_params(tmp_path):
    np.save(tmp_path / "m.npy", MU2.reshape(1, -1, 1, 1))
    np.save(tmp_path / "s.npy", SD2.reshape(1, -1, 1, 1))
    np.save(tmp_path / "t.npy", TM2)
    np.savez(tmp_path / "d2.npz", n=np.int64(7), **ST2)
    prm = SimpleNamespace(channel_names=NAMES2, global_means_path=str(tmp_path / "m.npy"),
                          global_stds_path=str(tmp_path / "s.npy"), time_means_path=str(tmp_path / "t.npy"),
                          z3_hypso_levels=LEVELS2, z3_hypso_lev_hpa=list(LEV),
                          z3_hypso_d2_stats=str(tmp_path / "d2.npz"), z3_hypso_d2_levels=D2_LEVELS3)
    f = P._build_z3_hypso_fix(prm)
    assert f.mode == "D1+D2" and f.d2_levels == D2_LEVELS3
    pred = _pred2(34)
    assert torch.equal(f(pred), _fix2(d2_levels=D2_LEVELS3)(pred))
    prm.z3_hypso_d2_levels = None
    assert P._build_z3_hypso_fix(prm).mode == "D2"


def test_mixed_preprocessor_composes_with_the_dry_air_fix(stub_base):
    dry = D.DryAirFix(channel_names=NAMES2, global_means=MU2, global_stds=SD2, nlat=H)
    f = _fix2(d2_levels=D2_LEVELS3)
    pp = _pp(dry_fix=dry, z3_fix=f)
    pp.n_state_channels = len(NAMES2) - 1
    pp.n_full_out_channels = len(NAMES2)
    inp, pred = _pred2(35)[:, :-1], _pred2(36)
    pp.append_unpredicted_features(inp)
    out = pp.history_denormalize(pred, target=True)
    fixed = dry(inp, pred)
    assert torch.equal(out, f(fixed))                             # D2 at l13-14 reads the dry-air-fixed PS
    assert torch.equal(out[:, 0], fixed[:, 0])
