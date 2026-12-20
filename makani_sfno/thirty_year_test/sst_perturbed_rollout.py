#!/usr/bin/env python3
"""Runs thirty_year_rollout.py with the sea-surface temperature raised or lowered over the open ocean.

This tests whether a model responds to its forcing. The offset is SST_OFFSET_K kelvin, read from the environment,
weighted by the open-ocean fraction, (1 - land fraction) x (1 - sea-ice fraction), so land and sea ice are untouched.
A cooling never takes the SST below -1.8 °C, the freezing point of sea water and the value the data uses over land.
Everything else (sea ice, sunlight, the starting state, the model) is exactly as in the 30-year test.

The change is made where the forcing is read from the files (PlasimForcingDataset._read_forcing, in physical units
before normalisation), which serves both the starting forcing and every later step. One consequence: the
forcing_direct_match check printed at each change of file compares with the unperturbed file and so reads False.

SST_MODE (optional) changes the ocean's seasonal cycle instead, for the SST input test (sst_ablation.py):
  offset       (the default) only the offset above;
  annual       SST and sea ice replaced by their annual mean at each point: an ocean without a seasonal cycle;
  shift6       SST and sea ice taken from half a year (730 frames) later: an ocean in the opposite season.
These read one year's SST and sea ice once (the forcing is identical in every year of this data set), then apply
SST_OFFSET_K on top (use 0).

It takes the same arguments as thirty_year_rollout.py, prints one SST_PERTURB line on the first read, and ends with
CLIMATE_ROLLOUT_OK like it. The test job uses it when SST_OFFSET_K is set (polaris_thirty_year_test.pbs).

    SST_OFFSET_K=2 python -m torch.distributed.run --standalone --nproc_per_node=1 \\
        thirty_year_test/sst_perturbed_rollout.py --run-dir RUN --ckpt CKPT --start 2044 780 --n-steps 7979 ...
    python thirty_year_test/sst_perturbed_rollout.py --selftest     # prints SST_PERTURB_SELFTEST_OK
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FREEZE_C = -1.8                # °C: the coldest SST the change may produce (the data's own fill value)
FRAMES_PER_YEAR = 1460
HALF_YEAR = 730
MODES = ("offset", "annual", "shift6")


def seasonal_ocean(arr, frames, names, mode, year_sst, year_ice):
    """Replaces the SST and sea-ice channels by an altered seasonal cycle.

    Args:
        arr: Forcing in physical units, shape (time, channels, lat, lon).
        frames: The frame of the year (0-1459) of each row of arr.
        names: The forcing channel names, in the order of arr's channel axis.
        mode: "offset" (no change here), "annual" (annual means) or "shift6" (half a year later).
        year_sst, year_ice: One whole year of the SST and sea-ice channels, shape (1460, lat, lon).

    Returns:
        A new array with only the SST and sea-ice channels changed.
    """
    out = np.array(arr, copy=True)
    if mode == "offset":
        return out
    i_sst, i_ice = names.index("sst"), names.index("ice")
    if mode == "annual":
        out[:, i_sst] = year_sst.mean(axis=0)
        out[:, i_ice] = year_ice.mean(axis=0)
    elif mode == "shift6":
        idx = (np.asarray(frames) + HALF_YEAR) % FRAMES_PER_YEAR
        out[:, i_sst] = year_sst[idx]
        out[:, i_ice] = year_ice[idx]
    else:
        raise ValueError("SST_MODE %r is not one of %s" % (mode, MODES))
    return out


def perturb_sst(arr, names, offset_k):
    """Adds offset_k to the SST over open ocean.

    Args:
        arr: Forcing in physical units, shape (time, channels, lat, lon); SST in °C, land and sea ice as fractions.
        names: The forcing channel names, in the order of arr's channel axis.
        offset_k: Kelvin to add (negative to cool).

    Returns:
        A new array with only the SST channel changed.
    """
    i_sst, i_lsm, i_ice = names.index("sst"), names.index("lsm"), names.index("ice")
    out = np.array(arr, copy=True)
    weight = (1.0 - np.clip(out[:, i_lsm], 0.0, 1.0)) * (1.0 - np.clip(out[:, i_ice], 0.0, 1.0))
    sst = out[:, i_sst]
    out[:, i_sst] = np.maximum(sst + offset_k * weight, np.minimum(sst, FREEZE_C))
    return out


def selftest():
    names = ["lsm", "topo", "glacier", "natveg", "sst", "solin", "ice"]
    a = np.zeros((2, 7, 2, 3), np.float32)
    a[:, 0] = [[1, 0, 0], [0, 0, 0.5]]            # land, ocean, ocean / ocean, ocean, half land
    a[:, 4] = [[-1.8, 20, 0.5], [-1.8, 10, 25]]   # SST, °C
    a[:, 6] = [[0, 0, 0], [1, 0.5, 0]]            # sea ice
    a[:, 5] = 300.0
    w = perturb_sst(a, names, 2.0)
    assert np.allclose(w[:, 4], [[-1.8, 22, 2.5], [-1.8, 11, 26]]), w[0, 4]
    c = perturb_sst(a, names, -2.0)
    assert np.allclose(c[:, 4], [[-1.8, 18, -1.5], [-1.8, 9, 24]]), c[0, 4]
    c3 = perturb_sst(a, names, -3.0)
    assert np.isclose(c3[0, 4, 0, 2], -1.8)       # clipped at freezing, not below
    for k in (0, 1, 2, 3, 5, 6):
        assert np.array_equal(w[:, k], a[:, k]) and np.array_equal(c[:, k], a[:, k])
    assert np.array_equal(perturb_sst(a, names, 0.0), a)
    # the seasonal modes: a year whose SST at frame f is f / 100, and sea ice f / 1000
    ys = np.broadcast_to((np.arange(FRAMES_PER_YEAR, dtype=np.float32) / 100)[:, None, None], (1460, 2, 3)).copy()
    yi = ys / 10
    frames = [0, 729, 1459]
    b = np.zeros((3, 7, 2, 3), np.float32)
    b[:, 5] = 300.0
    an = seasonal_ocean(b, frames, names, "annual", ys, yi)
    assert np.allclose(an[:, 4], ys.mean()) and np.allclose(an[:, 6], yi.mean())
    sh = seasonal_ocean(b, frames, names, "shift6", ys, yi)
    assert np.allclose(sh[:, 4, 0, 0], [7.30, 14.59, 7.29]) and np.allclose(sh[:, 6, 0, 0], [0.730, 1.459, 0.729])
    for k in (0, 1, 2, 3, 5):
        assert np.array_equal(an[:, k], b[:, k]) and np.array_equal(sh[:, k], b[:, k])
    assert np.array_equal(seasonal_ocean(b, frames, names, "offset", ys, yi), b)
    print("SST_PERTURB_SELFTEST_OK")
    return 0


def install(offset_k, names, mode="offset"):
    """Wraps PlasimForcingDataset._read_forcing so every forcing read carries the SST change."""
    from sfno_training.data import plasim_forcing_dataset as pfd
    if mode not in MODES:
        raise ValueError("SST_MODE %r is not one of %s" % (mode, MODES))
    original = pfd.PlasimForcingDataset._read_forcing
    state = {"said": False, "year": None}

    def load_year(self):
        """One whole year of SST and sea ice, from the first data file, cropped like every other read."""
        import h5py
        sx, ex, sy, ey = self._crop_bounds()
        with h5py.File(os.path.realpath(self.files_paths[0]), "r") as f:
            d = f[self.forcing_dataset_path]
            if d.shape[0] < FRAMES_PER_YEAR:
                raise ValueError("SST_PERTURB_YEAR: %s has %d frames" % (self.files_paths[0], d.shape[0]))
            return (np.asarray(d[:FRAMES_PER_YEAR, names.index("sst"), sx:ex, sy:ey], np.float32),
                    np.asarray(d[:FRAMES_PER_YEAR, names.index("ice"), sx:ex, sy:ey], np.float32))

    def read_forcing(self, global_idx, offset_start, offset_end):
        arr = original(self, global_idx, offset_start, offset_end)
        if arr.shape[1] != len(names):
            raise ValueError("SST_PERTURB_CHANNELS: forcing has %d channels, config names %d"
                             % (arr.shape[1], len(names)))
        out = arr
        if mode != "offset":
            if state["year"] is None:
                state["year"] = load_year(self)
            frames = [self._get_indices(global_idx + self.dt * off)[1] for off in range(offset_start, offset_end)]
            out = seasonal_ocean(out, frames, names, mode, *state["year"])
        out = perturb_sst(out, names, offset_k)
        if not state["said"]:
            i = names.index("sst")
            changed = float(np.mean(out[:, i] != arr[:, i]))
            print("SST_PERTURB offset_k=%+g mode=%s changed_fraction=%.3f mean_change_k=%+.3f mean_abs_change_k=%.3f"
                  % (offset_k, mode, changed, float(np.mean(out[:, i] - arr[:, i])),
                     float(np.mean(np.abs(out[:, i] - arr[:, i])))), flush=True)
            state["said"] = True
        return out.astype(arr.dtype, copy=False)

    pfd.PlasimForcingDataset._read_forcing = read_forcing


def main():
    if "--selftest" in sys.argv:
        return selftest()
    offset = os.environ.get("SST_OFFSET_K", "")
    if not offset:
        print("ERROR SST_PERTURB_NO_OFFSET: set SST_OFFSET_K")
        return 2
    mode = os.environ.get("SST_MODE", "") or "offset"
    run_dir = Path(sys.argv[sys.argv.index("--run-dir") + 1])
    names = list(json.load(open(run_dir / "config.json"))["forcing_channel_names"])
    import thirty_year_rollout as tyr          # sets up the paths and the 2049 repeat, as in the 30-year test
    install(float(offset), names, mode)
    return tyr.climate_rollout.main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find, then the traceback
        print("ERROR CLIMATE_ROLLOUT_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
