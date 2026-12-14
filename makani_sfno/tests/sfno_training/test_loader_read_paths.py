"""loader_state_slice (PlasimForcingDataset(state_slice_read=True)): each /fields_state frame read whole with plain
slices, the channels picked in numpy, gives the stock fancy-index read's samples bitwise.

Checked on the synthetic pack (every index, incl. the samples that span year files; full width, a two-channel subset,
an unsorted channel list), through a DistributedSampler DataLoader with worker processes (two epochs), the trainer's
wiring (train loader only, off by default), and on the real pack (SFNO_REAL_PACK, set by the A/B job's G0): the
production nosoil channel lists over >= 34 indices incl. year-file boundaries. With SFNO_REAL_PACK set, a missing
input FAILS the real-pack test; it skips only when the variable is unset.
"""

from __future__ import annotations

import json
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helpers import build_dataset, load_params  # noqa: E402

N_FUTURE = 4                 # G4D's recipe: 1 input + 5 target frames per sample


def _bits(t):
    return t.contiguous().view(torch.int32)


def _assert_same(a_sample, b_sample, where=""):
    assert len(a_sample) == len(b_sample), where
    for k, (a, b) in enumerate(zip(a_sample, b_sample)):
        assert a.dtype == b.dtype == torch.float32, (where, k)
        assert a.shape == b.shape, (where, k, a.shape, b.shape)
        assert a.is_contiguous() == b.is_contiguous(), (where, k)
        assert torch.equal(_bits(a), _bits(b)), (where, k)


def _channel_cases(params):
    n = params.n_state_channels
    sub = [c for c in range(n) if c not in (3, 7)]
    unsorted = list(reversed(sub[:10])) + sub[10:]
    return {
        "full": (None, None),
        "subset": (sub, sub + [n]),
        "unsorted": (unsorted, unsorted + [n]),
    }


def test_default_is_off(packaged_dataset: Path):
    params = load_params(packaged_dataset)
    assert build_dataset(params, packaged_dataset).state_slice_read is False
    assert build_dataset(params, packaged_dataset, state_slice_read=True).state_slice_read is True


@pytest.mark.parametrize("case", ["full", "subset", "unsorted"])
def test_every_index_bitwise(packaged_dataset: Path, case):
    params = load_params(packaged_dataset)
    ic, oc = _channel_cases(params)[case]
    stock = build_dataset(params, packaged_dataset, n_future=N_FUTURE, in_channels=ic, out_channels=oc)
    fast = build_dataset(params, packaged_dataset, n_future=N_FUTURE, in_channels=ic, out_channels=oc,
                         state_slice_read=True)
    files_of = lambda i: {stock._get_indices(i + off)[0] for off in range(N_FUTURE + 2)}  # noqa: E731
    spanning = [i for i in range(len(stock)) if len(files_of(i)) > 1]
    assert len(stock) == len(fast) and spanning, "the synthetic pack must have samples that span year files"
    for i in range(len(stock)):
        _assert_same(stock[i], fast[i], where=(case, i))


def test_distributed_loader_batches_bitwise(packaged_dataset: Path):
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    params = load_params(packaged_dataset)
    ic, oc = _channel_cases(params)["subset"]
    loaders = []
    for flag in (False, True):
        ds = build_dataset(params, packaged_dataset, n_future=N_FUTURE, in_channels=ic, out_channels=oc,
                           state_slice_read=flag)
        sampler = DistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=0, drop_last=True)
        loaders.append((sampler, DataLoader(ds, batch_size=2, sampler=sampler, num_workers=2, drop_last=True,
                                            persistent_workers=True, prefetch_factor=2)))
    for epoch in (0, 1):
        for sampler, _ in loaders:
            sampler.set_epoch(epoch)
        n = 0
        for ba, bb in zip(loaders[0][1], loaders[1][1]):
            _assert_same(ba, bb, where=("epoch", epoch, "batch", n))
            n += 1
        assert n == len(loaders[0][1]) == len(loaders[1][1]) and n >= 4


class _Stop(Exception):
    pass


def _dataset_kwargs(monkeypatch, params, mode):
    from sfno_training.trainer import plasim_trainer as pt

    seen = {}

    def fake(**kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(pt, "PlasimForcingDataset", fake)
    monkeypatch.setattr(pt, "init_distributed_io", lambda p: None)
    monkeypatch.setattr(pt, "get_data_normalization", lambda p: (None, None))
    with pytest.raises(_Stop):
        pt._plasim_get_dataloader(params, params.train_data_path, device="cpu", mode=mode)
    return seen


def test_trainer_wiring_train_loader_only(packaged_dataset: Path, monkeypatch):
    params = load_params(packaged_dataset)
    assert _dataset_kwargs(monkeypatch, params, "train")["state_slice_read"] is False
    params["loader_state_slice"] = True
    assert _dataset_kwargs(monkeypatch, params, "train")["state_slice_read"] is True
    assert _dataset_kwargs(monkeypatch, params, "eval")["state_slice_read"] is False


REAL = os.environ.get("SFNO_REAL_PACK", "")


@pytest.mark.skipif(not REAL, reason="SFNO_REAL_PACK unset (the A/B job's G0 sets it)")
def test_real_pack_bitwise():
    import h5py

    from sfno_training.data import PlasimForcingDataset

    root = Path(REAL)
    for p in ("metadata/data.json", "stats/global_means.npy", "stats/global_stds.npy",
              "stats/forcing_global_means.npy", "stats/forcing_global_stds.npy", "train"):
        assert (root / p).exists(), "SFNO_REAL_PACK=%s lacks %s" % (REAL, p)
    meta = json.loads((root / "metadata" / "data.json").read_text())
    coords = meta["coords"]
    names, n_state = coords["channel"], len(coords["channel_state"])      # coords hold name lists, not counts
    assert coords["channel_state"] == names[:n_state] and coords["channel_diagnostic"] == names[n_state:]
    dropped = {"SOILWATER_10CM", "TSOI_10CM"}       # the production nosoil config (G4D)
    keep = [i for i in range(n_state) if names[i] not in dropped] + list(range(n_state, len(names)))
    assert len(keep) == len(names) - 2 and keep[-1] == len(names) - 1

    def make(flag):
        return PlasimForcingDataset(
            location=str(root / "train"), dt=1, in_channels=keep[:-1], out_channels=keep,
            n_forcing_channels=len(coords["channel_forcing"]), n_history=0, n_future=N_FUTURE,
            diagnostic_dataset_path=meta.get("diagnostic_h5_path", "fields_diagnostic"),
            forcing_dataset_path=meta.get("forcing_h5_path", "forcing"),
            relative_timestamp=True, data_grid_type="equiangular", model_grid_type="equiangular",
            bias=np.load(root / "stats" / "global_means.npy"), scale=np.load(root / "stats" / "global_stds.npy"),
            forcing_bias=np.load(root / "stats" / "forcing_global_means.npy"),
            forcing_scale=np.load(root / "stats" / "forcing_global_stds.npy"),
            state_slice_read=flag,
        )

    stock, fast = make(False), make(True)
    assert len(stock) == len(fast) > 0
    starts = np.cumsum([0] + list(stock.n_samples_file))[1:-1]      # first global index of files 2..n
    assert len(starts) >= 2, "the real pack must have >= 3 year files"
    idx = {0, 1, len(stock) - 1}
    for b in (int(starts[0]), int(starts[1]), int(starts[-1])):
        idx.update(range(b - N_FUTURE - 2, b + 1))                 # b-6 .. b: the 5 spanning samples and both sides
    rng = random.Random(20261130)
    while len(idx) < 34:
        idx.add(rng.randrange(len(stock)))
    idx = sorted(i for i in idx if 0 <= i < len(stock))
    spanning = [i for i in idx if stock._get_indices(i)[0] != stock._get_indices(i + N_FUTURE + 1)[0]]
    assert len(idx) >= 34 and len(spanning) >= 15, (len(idx), len(spanning))

    t_stock = t_fast = 0.0
    for k, i in enumerate(idx):
        order = (stock, fast) if k % 2 == 0 else (fast, stock)     # alternate who reads first (cache, info only)
        out = {}
        for ds in order:
            t0 = time.perf_counter()
            out[ds is fast] = ds[i]
            dt = time.perf_counter() - t0
            if ds is fast:
                t_fast += dt
            else:
                t_stock += dt
        _assert_same(out[False], out[True], where=("real", i))
    warnings.warn("STATE_SLICE_REAL_INFO hdf5=%s n=%d spanning=%d stock_ms_per_sample=%.1f slice_ms_per_sample=%.1f"
                  % (h5py.version.hdf5_version, len(idx), len(spanning), 1e3 * t_stock / len(idx),
                     1e3 * t_fast / len(idx)))
