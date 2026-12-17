#!/usr/bin/env python3
"""Runs thirty_year_rollout.py with the sea-surface temperature raised or lowered over the open ocean.

This tests whether a model responds to its forcing. The offset is SST_OFFSET_K kelvin, read from the environment,
weighted by the open-ocean fraction, (1 - land fraction) x (1 - sea-ice fraction), so land and sea ice are untouched.
A cooling never takes the SST below -1.8 °C, the freezing point of sea water and the value the data uses over land.
Everything else (sea ice, sunlight, the starting state, the model) is exactly as in the 30-year test.

The change is made where the forcing is read from the files (PlasimForcingDataset._read_forcing, in physical units
before normalisation), which serves both the starting forcing and every later step. One consequence: the
forcing_direct_match check printed at each change of file compares with the unperturbed file and so reads False.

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
    print("SST_PERTURB_SELFTEST_OK")
    return 0


def install(offset_k, names):
    """Wraps PlasimForcingDataset._read_forcing so every forcing read carries the SST change."""
    from sfno_training.data import plasim_forcing_dataset as pfd
    original = pfd.PlasimForcingDataset._read_forcing
    state = {"said": False}

    def read_forcing(self, global_idx, offset_start, offset_end):
        arr = original(self, global_idx, offset_start, offset_end)
        if arr.shape[1] != len(names):
            raise ValueError("SST_PERTURB_CHANNELS: forcing has %d channels, config names %d"
                             % (arr.shape[1], len(names)))
        out = perturb_sst(arr, names, offset_k)
        if not state["said"]:
            i = names.index("sst")
            changed = float(np.mean(out[:, i] != arr[:, i]))
            print("SST_PERTURB offset_k=%+g changed_fraction=%.3f mean_change_k=%+.3f"
                  % (offset_k, changed, float(np.mean(out[:, i] - arr[:, i]))), flush=True)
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
    run_dir = Path(sys.argv[sys.argv.index("--run-dir") + 1])
    names = list(json.load(open(run_dir / "config.json"))["forcing_channel_names"])
    import thirty_year_rollout as tyr          # sets up the paths and the 2049 repeat, as in the 30-year test
    install(float(offset), names)
    return tyr.climate_rollout.main()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find, then the traceback
        print("ERROR CLIMATE_ROLLOUT_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
