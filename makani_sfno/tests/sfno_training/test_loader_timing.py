"""loader_timing / loader_profile (sfno_training/data/loader_timing.py): off is the loader itself; on, the batches and
samples are the loader's own, bitwise, and the timing lines / worker CSVs are written."""

from __future__ import annotations

import glob
import re
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from helpers import build_dataset, load_params  # noqa: E402

from sfno_training.data import loader_timing  # noqa: E402

LINE = re.compile(r"^LOADER_TIMING iter=(\d+) rank=(\d+) batches=(\d+) wait_ms=([0-9.]+) cycle_ms=([0-9.]+)$")


class _Loader:
    """A stand-in loader: a list, a length and the attributes the trainer reads."""

    def __init__(self, items, delay=0.0):
        self.items, self.delay = items, delay
        self.lat_lon = ([0.0], [0.0])
        self.sampler = "the-sampler"

    def __iter__(self):
        for x in self.items:
            if self.delay:
                time.sleep(self.delay)
            yield x

    def __len__(self):
        return len(self.items)


def test_off_returns_the_loader_itself():
    loader = _Loader([1, 2, 3])
    for params in ({}, {"loader_timing": False}, {"loader_profile": True}):
        assert loader_timing.maybe_wrap(params, loader, dataset=None) is loader


def test_proxy_keeps_order_length_and_attributes():
    lines = []
    loader = _Loader(list(range(25)))
    timed = loader_timing.TimedLoader(loader, every=10, rank=3, out=lambda s, flush=True: lines.append(s))
    assert list(timed) == list(range(25))
    assert len(timed) == 25 and timed.lat_lon == loader.lat_lon and timed.sampler == "the-sampler"
    assert [LINE.match(s).group(1, 2, 3) for s in lines] == [("1", "3", "10"), ("1", "3", "20")]
    lines.clear()
    assert list(timed) == list(range(25))                 # a second epoch is iteration 2
    assert LINE.match(lines[0]).group(1) == "2"


def test_wait_is_the_time_in_next():
    lines = []
    timed = loader_timing.TimedLoader(_Loader(list(range(10)), delay=0.02), every=10, rank=0,
                                      out=lambda s, flush=True: lines.append(s))
    for _ in timed:
        time.sleep(0.01)                                   # the "step": counted in cycle, not in wait
    wait, cycle = (float(v) for v in LINE.match(lines[0]).group(4, 5))
    assert 18.0 <= wait <= 60.0 and cycle >= wait + 8.0


def test_profile_is_bitwise_and_writes_worker_csvs(packaged_dataset: Path, tmp_path):
    params = load_params(packaged_dataset)
    plain = build_dataset(params, packaged_dataset, n_future=2)
    prof = build_dataset(params, packaged_dataset, n_future=2)
    out = tmp_path / "prof"
    loader_timing.install_sample_profile(prof, str(out), rank=5)
    n = min(len(plain), 6)
    for i in range(n):
        for a, b in zip(plain[i], prof[i]):
            assert a.dtype == b.dtype and torch.equal(a, b)
    rows = [r.split(",") for f in glob.glob(str(out / "r5_w*.csv")) for r in open(f).read().split()]
    assert len(rows) == n
    for idx, read_ms, total_ms, nbytes in rows:
        assert 0.0 <= float(read_ms) <= float(total_ms) and int(nbytes) > 0

    # through a real DataLoader with worker processes: one CSV per worker, every sample once, same batches
    out2 = tmp_path / "prof2"
    prof2 = build_dataset(params, packaged_dataset, n_future=2)
    loader_timing.install_sample_profile(prof2, str(out2), rank=0)
    m = min(len(plain), 8)
    sub = torch.utils.data.Subset
    dl_plain = torch.utils.data.DataLoader(sub(plain, range(m)), batch_size=2, num_workers=0)
    dl_prof = torch.utils.data.DataLoader(sub(prof2, range(m)), batch_size=2, num_workers=2, persistent_workers=True)
    timed = loader_timing.TimedLoader(dl_prof, every=1, rank=0, out=lambda s, flush=True: None)
    batches = 0
    for ba, bb in zip(dl_plain, timed):
        batches += 1
        for a, b in zip(ba, bb):
            assert torch.equal(a, b)
    assert batches == (m + 1) // 2
    del timed, dl_prof
    files = glob.glob(str(out2 / "r0_w*.csv"))
    seen = sorted(int(r.split(",")[0]) for f in files for r in open(f).read().split())
    assert 1 <= len(files) <= 2 and seen == list(range(m))


def test_maybe_wrap_profiles_under_the_experiment_dir(packaged_dataset: Path, tmp_path):
    params = load_params(packaged_dataset)
    ds = build_dataset(params, packaged_dataset, n_future=0)
    cfg = {"loader_timing": True, "loader_profile": True, "experiment_dir": str(tmp_path), "print_timings_frequency": 2}
    timed = loader_timing.maybe_wrap(cfg, _Loader([ds[0], ds[1]]), ds)
    assert isinstance(timed, loader_timing.TimedLoader) and timed._every == 2
    ds[0]
    assert glob.glob(str(tmp_path / "loader_profile" / "r0_w*.csv"))
    np.testing.assert_array_equal(ds[0][0].numpy(), build_dataset(params, packaged_dataset, n_future=0)[0][0].numpy())
