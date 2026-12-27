"""CRPS / ensemble training checks for the makani SFNO fork (``sfno_training``).

Covers the probabilistic fine-tune recipe (FourCastNet-3 style: CRPS + spectral
CRPS over a noise-perturbed ensemble) at three levels:

1. makani's own ``CRPSLoss`` / ``SpectralCRPSLoss`` on small synthetic tensors
   in OUR layout ``(batch, ensemble, channels, lat, lon)``: identical members give
   the area-weighted absolute error, a perfect ensemble scores 0, spread lowers the
   score for an uncertain truth, the fair estimator matches the Gaussian closed
   form, and the spectral loss runs on the 1-degree 180x360 grid.
2. makani's ``LossHandler`` built from the yaml keys the recipe uses
   (``losses: [{type: ensemble_crps, ...}, {type: ensemble_spectral_crps,
   relative_weight: ...}]``), including the multistep (``n_future > 0``) path the
   December model trains with.
3. ``train_plasim.main``'s trainer selection: ``ensemble_size`` 1 (or absent) ->
   ``PlasimTrainer``; ``> 1`` -> ``PlasimEnsembleTrainer`` with
   ``local_ensemble_size`` set. No data loader is built: the trainer classes are
   replaced by recording fakes and the metadata parse is stubbed.
4. ``scripts/crps_smoke_check.py``'s log parser and verdicts (pure Python).

Run on a compute node: ``pytest tests/test_crps_ensemble.py``. Every torch/makani
test skips cleanly (not fails) when those packages are missing; the parser tests
run anywhere.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_M = Path(__file__).resolve().parents[1]
for _p in (_M / "src", _M / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

GRID = "equiangular"          # E3SM is equiangular (polaris/e3sm_alldata_*.yaml)
ONE_DEGREE = (180, 360)       # the production grid


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tl():
    """torch + makani loss symbols; skips the test (not the module) when absent."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("makani")
    from makani.utils.loss import _LOSS_REGISTRY, LossHandler
    from makani.utils.losses.crps_loss import CRPSLoss, SpectralCRPSLoss

    return SimpleNamespace(
        torch=torch,
        CRPSLoss=CRPSLoss,
        SpectralCRPSLoss=SpectralCRPSLoss,
        LossHandler=LossHandler,
        registry=_LOSS_REGISTRY,
    )


def _names(c: int) -> list[str]:
    return [f"c{i}" for i in range(c)]


def _crps(tl, h: int, w: int, c: int, **kw):
    """CRPSLoss the way LossHandler builds it: full-image crop, our grid."""
    return tl.CRPSLoss(
        img_shape=(h, w), crop_shape=(h, w), crop_offset=(0, 0),
        channel_names=_names(c), grid_type=GRID, **kw,
    )


def _spectral(tl, h: int, w: int, c: int, **kw):
    return tl.SpectralCRPSLoss(
        img_shape=(h, w), crop_shape=(h, w), crop_offset=(0, 0),
        channel_names=_names(c), grid_type=GRID, **kw,
    )


def _area_mean_abs(loss, a, b):
    """Area-weighted mean |a-b| per (batch, channel), with the loss's own quadrature."""
    qw = loss.quadrature.quad_weight.to(a.dtype)        # (1, 1, H, W), sums to 1
    return ((a - b).abs() * qw).sum(dim=(-2, -1))


# ---------------------------------------------------------------------------
# 1. CRPSLoss on (B, E, C, H, W)
# ---------------------------------------------------------------------------
def test_quadrature_is_a_normalized_latitude_weighting(tl):
    """The spatial reduction is an AREA mean: weights sum to 1 and vary with latitude."""
    loss = _crps(tl, 8, 16, 1)
    qw = loss.quadrature.quad_weight
    assert qw.shape == (1, 1, 8, 16)
    assert abs(float(qw.sum()) - 1.0) < 1e-6
    per_lat = qw[0, 0, :, 0]
    assert float(per_lat.max()) > 2.0 * float(per_lat.min()), "weights look uniform, not cos-lat"


@pytest.mark.parametrize("crps_type", ["skillspread", "naive skillspread", "cdf", "probability weighted moment"])
def test_identical_members_give_the_area_weighted_abs_error(tl, crps_type):
    """E copies of one forecast carry no spread, so CRPS collapses to the (area-weighted) L1."""
    torch = tl.torch
    g = torch.Generator().manual_seed(0)
    B, E, C, H, W = 2, 4, 3, 8, 16
    obs = torch.randn(B, C, H, W, generator=g)
    fc = torch.randn(B, C, H, W, generator=g)
    loss = _crps(tl, H, W, C, crps_type=crps_type)

    got = loss(fc.unsqueeze(1).expand(B, E, C, H, W).contiguous(), obs)
    want = _area_mean_abs(loss, fc, obs)
    assert got.shape == (B, C)
    assert torch.allclose(got, want, atol=1e-6, rtol=1e-5), (
        f"{crps_type}: max |got-want| = {float((got - want).abs().max()):.3e}"
    )


def test_single_member_is_the_abs_error_fast_path(tl):
    """E == 1 takes makani's shortcut and is plain MAE -- the reason ``ensemble_size: 1``
    with an ``ensemble_crps`` loss is a mis-configuration, not CRPS (wiring test)."""
    torch = tl.torch
    g = torch.Generator().manual_seed(1)
    B, C, H, W = 2, 2, 8, 16
    obs, fc = torch.randn(B, C, H, W, generator=g), torch.randn(B, C, H, W, generator=g)
    loss = _crps(tl, H, W, C)
    got = loss(fc.unsqueeze(1), obs)
    assert torch.allclose(got, _area_mean_abs(loss, fc, obs), atol=1e-6)


@pytest.mark.parametrize("crps_type", ["skillspread", "cdf"])
def test_perfect_ensemble_scores_zero(tl, crps_type):
    torch = tl.torch
    g = torch.Generator().manual_seed(2)
    B, E, C, H, W = 1, 3, 2, 8, 16
    obs = torch.randn(B, C, H, W, generator=g)
    loss = _crps(tl, H, W, C, crps_type=crps_type)
    got = loss(obs.unsqueeze(1).expand(B, E, C, H, W).contiguous(), obs)
    assert float(got.abs().max()) < 1e-6


def test_spread_lowers_crps_for_an_uncertain_truth(tl):
    """Truth ~ N(0,1) per point. A collapsed ensemble at the mean scores E|y| = sqrt(2/pi)
    ~ 0.798; a calibrated 16-member ensemble (members ~ N(0,1), independent of the truth)
    scores the fair-CRPS expectation E|X-y| - E|X-X'|/2 = 2/sqrt(pi) - 1/sqrt(pi)
    = 1/sqrt(pi) ~ 0.564. Both closed forms are checked to 0.05 (2 x 2 x 16 x 32
    points averaged), and the calibrated ensemble must beat the point forecast (the true
    ratio is sqrt(2) ~ 1.41, so > 1.3x)."""
    torch = tl.torch
    g = torch.Generator().manual_seed(3)
    B, E, C, H, W = 2, 16, 2, 16, 32
    obs = torch.randn(B, C, H, W, generator=g)
    loss = _crps(tl, H, W, C, crps_type="skillspread", alpha=1.0)     # alpha=1: fair CRPS

    collapsed = torch.zeros(B, E, C, H, W)
    calibrated = torch.randn(B, E, C, H, W, generator=g)
    s_collapsed = float(loss(collapsed, obs).mean())
    s_calibrated = float(loss(calibrated, obs).mean())

    assert abs(s_collapsed - math.sqrt(2.0 / math.pi)) < 0.05, s_collapsed
    assert abs(s_calibrated - 1.0 / math.sqrt(math.pi)) < 0.05, s_calibrated
    assert s_collapsed > 1.3 * s_calibrated


def test_crps_is_differentiable_wrt_the_members(tl):
    """The loss must back-propagate into every member (the noise-channel weights only
    move through this gradient; a detached kernel would freeze the ensemble)."""
    torch = tl.torch
    g = torch.Generator().manual_seed(4)
    B, E, C, H, W = 1, 4, 2, 8, 16
    obs = torch.randn(B, C, H, W, generator=g)
    fc = torch.randn(B, E, C, H, W, generator=g).requires_grad_(True)
    loss = _crps(tl, H, W, C)
    loss(fc, obs).sum().backward()
    assert fc.grad is not None
    assert torch.isfinite(fc.grad).all()
    per_member = fc.grad.abs().flatten(2).sum(-1)       # (B, E)
    assert bool((per_member > 0).all()), "a member received no gradient"


# ---------------------------------------------------------------------------
# 1b. SpectralCRPSLoss
# ---------------------------------------------------------------------------
def _spectral_abs(loss, x):
    """|SHT(x)| / sqrt(4 pi), the quantity makani scores when ``absolute=True``."""
    return (loss.sht(x.float()) / math.sqrt(4.0 * math.pi)).abs()


def test_spectral_identical_members_give_the_lm_weighted_abs_error(tl):
    torch = tl.torch
    g = torch.Generator().manual_seed(5)
    B, E, C, H, W = 2, 3, 2, 16, 32
    obs = torch.randn(B, C, H, W, generator=g)
    fc = torch.randn(B, C, H, W, generator=g)
    loss = _spectral(tl, H, W, C)

    got = loss(fc.unsqueeze(1).expand(B, E, C, H, W).contiguous(), obs)
    want = ((_spectral_abs(loss, fc) - _spectral_abs(loss, obs)).abs() * loss.lm_weights).sum(dim=(-2, -1))
    assert got.shape == (B, C)
    assert torch.allclose(got, want, atol=1e-6, rtol=1e-5)


def test_spectral_perfect_ensemble_scores_zero(tl):
    torch = tl.torch
    g = torch.Generator().manual_seed(6)
    B, E, C, H, W = 1, 2, 2, 16, 32
    obs = torch.randn(B, C, H, W, generator=g)
    loss = _spectral(tl, H, W, C)
    assert float(loss(obs.unsqueeze(1).expand(B, E, C, H, W).contiguous(), obs).abs().max()) < 1e-6


def test_spectral_spread_lowers_the_score(tl):
    """Members drawn from the truth's distribution beat a zero (collapsed) forecast on
    the |coefficient| CRPS: 0.5 E|X-X'| <= E|X| with strict inequality for a
    non-degenerate spectrum."""
    torch = tl.torch
    g = torch.Generator().manual_seed(7)
    B, E, C, H, W = 2, 16, 2, 16, 32
    obs = torch.randn(B, C, H, W, generator=g)
    loss = _spectral(tl, H, W, C)
    s_collapsed = float(loss(torch.zeros(B, E, C, H, W), obs).mean())
    s_spread = float(loss(torch.randn(B, E, C, H, W, generator=g), obs).mean())
    assert s_spread < 0.75 * s_collapsed, (s_spread, s_collapsed)


def test_spectral_crps_runs_on_the_one_degree_grid(tl):
    """The production shape (180 x 360 equiangular, default lmax = bandlimit): finite, (B, C)."""
    torch = tl.torch
    g = torch.Generator().manual_seed(8)
    H, W = ONE_DEGREE
    B, E, C = 1, 2, 1
    loss = _spectral(tl, H, W, C)
    got = loss(torch.randn(B, E, C, H, W, generator=g), torch.randn(B, C, H, W, generator=g))
    assert got.shape == (B, C)
    assert torch.isfinite(got).all()


# ---------------------------------------------------------------------------
# 2. LossHandler from the recipe's yaml keys
# ---------------------------------------------------------------------------
def test_registry_has_the_recipe_loss_types(tl):
    for key in ("ensemble_crps", "ensemble_spectral_crps"):
        assert key in tl.registry, f"{key!r} missing from makani's loss registry"


def _handler_params(*, n_future: int, channels: int, h: int, w: int, losses: list):
    """A ParamsBase carrying exactly what ``LossHandler.__init__`` reads (normalization
    unset -> unit bias/scale), the same attribute/``get`` semantics as a YParams."""
    from makani.utils.YParams import ParamsBase

    p = ParamsBase()
    p.update_params({
        "n_future": n_future,
        "n_history": 0,
        "img_shape_x_resampled": h,
        "img_shape_y_resampled": w,
        "img_crop_offset_x": 0,
        "img_crop_offset_y": 0,
        "channel_names": _names(channels),
        "out_channels": list(range(channels)),
        "model_grid_type": GRID,
        "losses": losses,
    })
    return p


RECIPE_LOSSES = [
    {"type": "ensemble_crps", "channel_weights": "constant",
     "parameters": {"crps_type": "skillspread", "alpha": 1.0}},
    {"type": "ensemble_spectral_crps", "channel_weights": "constant", "relative_weight": 0.1,
     "parameters": {"crps_type": "skillspread", "absolute": True}},
]


def test_loss_handler_composes_grid_and_spectral_crps(tl):
    """Single-step: handler(pred5d, tar) == mean_b sum_i w_i . L_i(b), with ``constant``
    weights = 1/C per channel and ``relative_weight`` scaling the spectral block."""
    torch = tl.torch
    g = torch.Generator().manual_seed(9)
    B, E, C, H, W = 2, 4, 3, 16, 32
    handler = tl.LossHandler(_handler_params(n_future=0, channels=C, h=H, w=W, losses=RECIPE_LOSSES))
    handler.train()
    assert isinstance(handler.loss_fn[0], tl.CRPSLoss)
    assert isinstance(handler.loss_fn[1], tl.SpectralCRPSLoss)

    chw = handler.channel_weights.flatten()
    assert chw.shape == (2 * C,)
    assert torch.allclose(chw[:C], torch.full((C,), 1.0 / C))
    assert torch.allclose(chw[C:], torch.full((C,), 0.1 / C))

    pred = torch.randn(B, E, C, H, W, generator=g)
    tar = torch.randn(B, C, H, W, generator=g)
    got = handler(pred, tar)
    want = (handler.loss_fn[0](pred, tar) * chw[:C] + handler.loss_fn[1](pred, tar) * chw[C:]).sum(1).mean()
    assert got.ndim == 0 and torch.isfinite(got)
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6)


def test_spectral_crps_reports_its_channel_count(tl):
    """``LossHandler.forward`` reads ``loss.n_channels`` whenever n_future > 0 (the
    December recipe). It must be the channel count, not raise -- on a stock
    ``SpectralBaseLoss`` the property is ``len(self.n_channels)`` and recurses, so the fork
    patches it (``_patch_spectral_loss_n_channels``, applied by the ensemble trainer)."""
    trainer = pytest.importorskip("sfno_training.trainer")
    trainer._patch_spectral_loss_n_channels()
    C = 3
    loss = _spectral(tl, 16, 32, C)
    assert loss.n_channels == C


def test_loss_handler_multistep_weights_each_loss_by_its_own_weights(tl):
    """The December recipe is multistep (n_future 4). With n_future > 0 the handler sees
    (n_future+1)*C channels per loss and must weight loss i's channels by w_i at EVERY
    step (uniform multistep weight 1/(n_future+1)). Passing = the two-term recipe means
    what the yaml says at every lead; failing = the grid/spectral weights are swapped at
    some leads, or ``SpectralCRPSLoss.n_channels`` cannot be evaluated.

    Stock makani fails both ways, so this runs the handler the way the ensemble trainer does:
    with the fork's ``_patch_spectral_loss_n_channels`` and ``_realign_multistep_loss_terms``.
    The raw per-term losses are taken before the realignment, which moves ``relative_weight``
    into a forward hook on the term."""
    trainer = pytest.importorskip("sfno_training.trainer")
    trainer._patch_spectral_loss_n_channels()
    torch = tl.torch
    g = torch.Generator().manual_seed(10)
    B, E, C, H, W, n_future = 2, 3, 2, 16, 32, 1
    S = n_future + 1
    handler = tl.LossHandler(_handler_params(n_future=n_future, channels=C, h=H, w=W, losses=RECIPE_LOSSES))
    handler.train()

    pred = torch.randn(B, E, S * C, H, W, generator=g)
    tar = torch.randn(B, S * C, H, W, generator=g)
    w_grid, w_spec = 1.0 / C, 0.1 / C
    l_grid = handler.loss_fn[0](pred, tar)          # (B, S*C), step-major, raw
    l_spec = handler.loss_fn[1](pred, tar)
    trainer._realign_multistep_loss_terms(handler, RECIPE_LOSSES)
    got = handler(pred, tar)
    want = ((l_grid * w_grid).sum(1) + (l_spec * w_spec).sum(1)) / S
    want = want.mean()
    assert torch.isfinite(got)
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-6), (
        f"handler={float(got):.6f} expected={float(want):.6f}: per-loss channel weights are "
        "not applied per lead for a two-term multistep loss"
    )


def test_recipe_loss_parameters_are_real_constructor_arguments(tl):
    """makani's loss constructors swallow unknown kwargs (``**kwargs``), so a misspelt
    ``parameters`` key is silently ignored. Every key in polaris/e3sm_alldata_crps.yaml's
    loss ``parameters`` must be a named argument of the loss it configures."""
    yaml = pytest.importorskip("yaml")
    cfg_path = _M / "polaris" / "e3sm_alldata_crps.yaml"
    if not cfg_path.is_file():
        pytest.skip(f"{cfg_path} not present")
    cfg = yaml.safe_load(cfg_path.read_text())
    sections = [v for v in cfg.values() if isinstance(v, dict) and "losses" in v]
    assert sections, "no section with `losses`"
    for sec in sections:
        for loss in sec["losses"]:
            handle = tl.registry[loss["type"]]
            cls = handle.func if hasattr(handle, "func") else handle
            named = {
                n for n, p in inspect.signature(cls.__init__).parameters.items()
                if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            }
            unknown = set((loss.get("parameters") or {}).keys()) - named
            assert not unknown, f"{loss['type']}: parameters {sorted(unknown)} are not arguments of {cls.__name__}"


# ---------------------------------------------------------------------------
# 3. trainer selection in train_plasim.main (no data loader)
# ---------------------------------------------------------------------------
class _FakeTrainer:
    """Records the constructor call and makes ``train()`` a no-op."""

    calls: list = []

    def __init__(self, params, world_rank, *a, **k):
        type(self).calls.append((params, world_rank))

    def train(self, *a, **k):
        return None


class _FakeDet(_FakeTrainer):
    calls = []


class _FakeEns(_FakeTrainer):
    calls = []


def _run_main_with(monkeypatch, tmp_path: Path, *, ensemble_size):
    """Drive ``train_plasim.main`` end to end with the trainers faked and the dataset
    metadata parse stubbed. Returns (det_calls, ens_calls)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("makani")
    pytest.importorskip("ruamel.yaml")
    import sfno_training.probes.bprime_probe as bprime_probe
    from sfno_training import train_plasim

    lines = [
        "selection_test:",
        f"    exp_dir: '{tmp_path / 'runs'}'",
        "    batch_size: 1",
        "    log_to_wandb: false",
        "    log_to_screen: false",
        f"    metadata_json_path: '{tmp_path / 'unused.json'}'",
    ]
    if ensemble_size is not None:
        lines.append(f"    ensemble_size: {int(ensemble_size)}")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("\n".join(lines) + "\n")

    for name in ("WORLD_SIZE", "SLURM_NTASKS", "SLURM_NPROCS", "OMPI_COMM_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", [
        "train_plasim", "--yaml_config", str(cfg), "--config", "selection_test",
        "--run_num", "0", "--disable_ddp",
    ])
    monkeypatch.setattr(train_plasim.compat, "parse_dataset_metadata_scoped",
                        lambda path, params=None: (params, None))
    for fn in ("config_logger", "log_to_file", "log_versions"):
        monkeypatch.setattr(train_plasim.logging_utils, fn, lambda *a, **k: None)
    monkeypatch.setattr(bprime_probe, "install", lambda trainer: None)
    if torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "set_device", lambda *a, **k: None)
    _FakeDet.calls, _FakeEns.calls = [], []
    monkeypatch.setattr(train_plasim, "PlasimTrainer", _FakeDet)
    monkeypatch.setattr(train_plasim, "PlasimEnsembleTrainer", _FakeEns)

    train_plasim.main()
    return _FakeDet.calls, _FakeEns.calls


@pytest.mark.parametrize("ensemble_size", [None, 1])
def test_main_selects_the_deterministic_trainer_by_default(monkeypatch, tmp_path, ensemble_size):
    det, ens = _run_main_with(monkeypatch, tmp_path, ensemble_size=ensemble_size)
    assert len(det) == 1 and not ens, "ensemble_size <= 1 must build PlasimTrainer only"
    params, rank = det[0]
    assert rank == 0
    assert params["local_ensemble_size"] == 1


def test_main_selects_the_ensemble_trainer_for_ensemble_size_gt_1(monkeypatch, tmp_path):
    det, ens = _run_main_with(monkeypatch, tmp_path, ensemble_size=4)
    assert len(ens) == 1 and not det, "ensemble_size > 1 must build PlasimEnsembleTrainer only"
    params, _ = ens[0]
    # no ensemble parallelism in a single-rank run -> local == global
    assert params["local_ensemble_size"] == 4
    assert int(params["ensemble_size"]) == 4


def test_ensemble_trainer_mro_is_intact():
    pytest.importorskip("torch")
    pytest.importorskip("makani")
    from makani.utils.training.ensemble_trainer import EnsembleTrainer

    from sfno_training.trainer import PlasimEnsembleTrainer, PlasimTrainer

    mro = PlasimEnsembleTrainer.__mro__
    assert mro.index(PlasimTrainer) < mro.index(EnsembleTrainer), "PlasimTrainer overrides must win"


def test_fast_train_step_cannot_bypass_the_ensemble_loop():
    """KNOWN BLOCKER guard: the December recipe sets ``fast_train_step: true`` and
    ``PlasimTrainer.train_one_epoch`` then runs ``_fast_epoch_body`` -- a deterministic
    single-forward loop -- instead of ``EnsembleTrainer.train_one_epoch``. On
    ``PlasimEnsembleTrainer`` the resolved ``train_one_epoch`` must not be the
    deterministic fast path unless that path itself does the ensemble forward
    (``_ensemble_step`` or ``local_ensemble_size`` in its source)."""
    pytest.importorskip("torch")
    pytest.importorskip("makani")
    from sfno_training.trainer import PlasimEnsembleTrainer, PlasimTrainer

    src = inspect.getsource(PlasimTrainer)
    ens_src = inspect.getsource(PlasimEnsembleTrainer)
    overrides_epoch = "def train_one_epoch" in ens_src or "def _fast_epoch_body" in ens_src \
        or "def _train_one_epoch_fast" in ens_src
    fast_body_is_ensemble_aware = "_ensemble_step" in src or "local_ensemble_size" in src
    assert overrides_epoch or fast_body_is_ensemble_aware, (
        "PlasimEnsembleTrainer inherits PlasimTrainer.train_one_epoch, whose fast_train_step "
        "branch is a single-member loop: with ensemble_size > 1 and fast_train_step true the "
        "CRPS ensemble would be silently bypassed. Either override the epoch on the ensemble "
        "class or make the fast body ensemble-aware."
    )


# ---------------------------------------------------------------------------
# 4. scripts/crps_smoke_check.py (pure Python; no torch needed)
# ---------------------------------------------------------------------------
def _smoke_mod():
    if importlib.util.find_spec("crps_smoke_check") is None:
        pytest.skip("scripts/crps_smoke_check.py not on sys.path")
    import crps_smoke_check

    return crps_smoke_check


def test_smoke_check_accepts_a_healthy_log():
    sc = _smoke_mod()
    text = "\n".join([
        "2026-12-20 10:00:00,000 - root - INFO - ENSEMBLE mode: ensemble_size=4",
        "CRPS_STEP step=1 loss=0.812345 spread=0.000000",
        "CRPS_STEP step=2 loss=0.790001 spread=0.012000",
        "CRPS_STEP step=3 loss=0.771000 spread=0.031000",
        "Current loss 0.771000",
    ])
    ok, reason = sc.check_smoke(text, min_steps=3, spread_from_step=2)
    assert ok, reason


@pytest.mark.parametrize("bad, needle", [
    (["CRPS_STEP step=1 loss=nan spread=0.1", "CRPS_STEP step=2 loss=0.5 spread=0.1"], "finite"),
    (["CRPS_STEP step=1 loss=0.5 spread=0.0", "CRPS_STEP step=2 loss=0.4 spread=0.0"], "spread"),
    (["CRPS_STEP step=1 loss=0.5 spread=0.1"], "steps"),
    (["nothing here"], "no"),
])
def test_smoke_check_rejects_bad_logs(bad, needle):
    sc = _smoke_mod()
    ok, reason = sc.check_smoke("\n".join(bad), min_steps=2, spread_from_step=2)
    assert not ok
    assert needle.lower() in reason.lower(), reason


def test_smoke_check_parses_makani_fallback_lines():
    """Without CRPS_STEP lines the makani prints (``Current loss``, epoch ``training
    loss:``) still give loss records, so a half-instrumented run is readable."""
    sc = _smoke_mod()
    text = "\n".join([
        "Average step time after step 10: 480.1 ms",
        "Current loss 0.91",
        "Average step time after step 20: 470.0 ms",
        "Current loss 0.88",
        "2026-12-20 - root - INFO -     training loss:    0.8700",
        "2026-12-20 - root - INFO -     validation spread TREFHT(6):  0.0310",
    ])
    recs = sc.parse_step_records(text)
    steps = [r for r in recs if r.loss is not None and r.source != "epoch"]
    assert [r.step for r in steps] == [10, 20]
    assert [r.loss for r in steps] == [0.91, 0.88]
    epoch = [r for r in recs if r.source == "epoch"]
    assert len(epoch) == 1 and epoch[0].loss == 0.87
    spreads = [r.spread for r in recs if r.spread is not None]
    assert spreads == [0.031]


def test_equiv_check_compares_loss_sequences():
    sc = _smoke_mod()
    ref = "\n".join(f"CRPS_STEP step={i} loss={0.5 + i * 1e-3:.6f} spread=0.0" for i in range(1, 4))
    same = ref
    off = ref.replace("0.502000", "0.512000")
    ok, reason = sc.check_equiv_losses(ref, same, rtol=1e-6, atol=0.0)
    assert ok, reason
    ok, reason = sc.check_equiv_losses(ref, off, rtol=1e-6, atol=0.0)
    assert not ok and "step=2" in reason, reason
    ok, reason = sc.check_equiv_losses(ref, ref + "\nCRPS_STEP step=4 loss=0.6 spread=0", rtol=1e-6, atol=0.0)
    assert not ok and "count" in reason.lower(), reason


def test_param_hash_lines_are_compared_informationally():
    sc = _smoke_mod()
    a = "PARAM_HASH epoch=1 iters=10 model=abc ema=def"
    b = "PARAM_HASH epoch=1 iters=10 model=abc ema=xyz"
    assert sc.param_hashes(a) == [("1", "abc", "def")]
    assert sc.param_hashes_match(a, a) is True
    assert sc.param_hashes_match(a, b) is False
    assert sc.param_hashes_match(a, "") is None
