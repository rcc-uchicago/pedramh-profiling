#!/usr/bin/env python3
"""Runs one simulation past the end of the data, by repeating the last year's forcing.

This is scripts/climate_rollout.py, unchanged, with one difference: the data end at 2049, and here every later year
reads the 2049 file. The 30-year test therefore runs 2045-2074 with the 2049 forcing (sea-surface temperature, sea
ice and incoming sunlight) repeating every year from 2050 on. That is exact for this data set, because those fields
are identical in every year at the same day of the year, and the land-sea mask and topography never change. Only the
forcing and the starting state are read from the files; the simulation never sees the true state after it starts.

It takes the same arguments and prints the same success line (CLIMATE_ROLLOUT_OK) as climate_rollout.py, plus one
LONGROLL_PERPETUAL line when it maps later years onto 2049. Launch it the same way:

    python -m torch.distributed.run --standalone --nproc_per_node=1 thirty_year_test/thirty_year_rollout.py \\
        --run-dir RUN --ckpt CKPT --start 2044 1092 --n-steps 44167 --score-start 2045 0 --member-id m00 --out m00.nc

The logic is that of runs/makani_eval/longroll_2026-11-11/longroll_rollout.py, which ran every 30-year simulation in
the experiments overview.
"""
import os
import sys
from pathlib import Path

# The makani_sfno directory: from the environment if set, otherwise the parent of this file's directory.
MAKANI_ROOT = Path(os.environ.get("MAKANI_ROOT") or Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(MAKANI_ROOT / "src"))        # the fork's own code (sfno_inference)
sys.path.insert(0, str(MAKANI_ROOT / "scripts"))    # climate_rollout.py

import climate_rollout  # noqa: E402
from sfno_inference import climate_driver  # noqa: E402

LAST_YEAR = int(os.environ.get("LONGROLL_LAST_YEAR", "2049"))   # the last year with its own data file
_locate_year_files = climate_driver.locate_year_files            # the original lookup, kept for the real years


def locate_year_files_perpetual(pack, years, splits=climate_driver.PACK_SPLITS):
    """Finds each year's data file, using LAST_YEAR's file for every later year.

    Args:
        pack: The training-data directory.
        years: The years the simulation needs.
        splits: The data splits to search, as in climate_driver.locate_year_files.

    Returns:
        A dict from year to data file.
    """
    real = [y for y in years if y <= LAST_YEAR]
    extra = [y for y in years if y > LAST_YEAR]
    found = _locate_year_files(pack, real, splits) if real else {}
    if extra:
        source = _locate_year_files(pack, [LAST_YEAR], splits)[LAST_YEAR]
        for y in extra:
            found[y] = source
        print("LONGROLL_PERPETUAL last_pack_year=%d mapped=%d..%d -> %s"
              % (LAST_YEAR, extra[0], extra[-1], source), flush=True)
    return found


# climate_rollout.main() looks the function up on the module each time it is called, so replacing it here is enough.
climate_driver.locate_year_files = locate_year_files_perpetual


def install_daily_writer(argv):
    """With --daily-out PATH, also writes the simulation's daily fields for the extremes scorecard (extremes.py).

    The option is taken out of argv before climate_rollout reads it. run_member calls the driver's stream_rollout
    by name, so wrapping it here lets the daily writer see every lead the driver keeps (after the driver's own
    checks), without changing what the driver computes or writes. Without the option nothing is replaced.

    Args:
        argv: The command line; --daily-out and its value are removed in place.
    """
    if "--daily-out" not in argv:
        return
    i = argv.index("--daily-out")
    path = argv[i + 1]
    del argv[i:i + 2]
    s = argv.index("--start")
    start = (int(argv[s + 1]), int(argv[s + 2]))
    if "--score-start" in argv:                   # climate_rollout's default: 1 January of the year after the start
        c = argv.index("--score-start")
        score_start = (int(argv[c + 1]), int(argv[c + 2]))
    else:
        score_start = (start[0] + 1, 0)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from extremes import DailyWriter

    original = climate_driver.stream_rollout

    def stream_rollout_with_daily(**kw):
        names = list(kw["eval_params"].channel_names)
        bias, scale = kw["out_bias"], kw["out_scale"]
        if bias is None or scale is None or len(names) != bias.shape[1]:
            raise RuntimeError("DAILY_SETUP: need out_bias/out_scale and %d channel names" % len(names))
        on_step = kw["on_step"]
        state = {"writer": None}

        def on_step_with_daily(k, pred):
            keep = on_step(k, pred)
            if state["writer"] is None:
                state["writer"] = DailyWriter(path, channel_names=names, start=start, score_start=score_start,
                                              H=pred.shape[-2], W=pred.shape[-1])
            if keep:
                state["writer"].update(k, pred, bias, scale)
            return keep

        kw["on_step"] = on_step_with_daily
        try:
            info = original(**kw)
        except BaseException:
            if state["writer"] is not None:
                state["writer"].abort()
            raise
        if state["writer"] is not None:
            done = not info.stopped_early and info.n_steps_run >= kw["n_steps"]
            state["writer"].finish("complete" if done else "truncated", attrs={"cmdline": " ".join(argv[1:])})
        return info

    climate_driver.stream_rollout = stream_rollout_with_daily


def install_spectra_writer(argv):
    """With --spectra-out PATH, also measures the simulation's spatial power spectra while it runs (spectra.py).

    Works like install_daily_writer: the option is removed from argv, and stream_rollout is wrapped so that the writer
    reads the driver's own copy of each kept prediction. Without the option nothing is replaced.

    Args:
        argv: The command line; --spectra-out and its value are removed in place.
    """
    if "--spectra-out" not in argv:
        return
    i = argv.index("--spectra-out")
    path = argv[i + 1]
    del argv[i:i + 2]
    s = argv.index("--start")
    start = (int(argv[s + 1]), int(argv[s + 2]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from spectra import SpectraWriter

    original = climate_driver.stream_rollout

    def stream_rollout_with_spectra(**kw):
        names, scale = list(kw["eval_params"].channel_names), kw["out_scale"]
        if scale is None or len(names) != scale.shape[1]:
            raise RuntimeError("SPECTRA_SETUP: need out_scale and %d channel names" % len(names))
        on_step = kw["on_step"]
        state = {"writer": None}

        def on_step_with_spectra(k, pred):
            keep = on_step(k, pred)
            if state["writer"] is None:
                state["writer"] = SpectraWriter(path, channel_names=names, start=start, H=pred.shape[-2],
                                                W=pred.shape[-1], device=pred.device)
            if keep:
                state["writer"].update(k, pred, scale)
            return keep

        kw["on_step"] = on_step_with_spectra
        info = original(**kw)
        if state["writer"] is not None:
            done = not info.stopped_early and info.n_steps_run >= kw["n_steps"]
            state["writer"].finish("complete" if done else "truncated")
        return info

    climate_driver.stream_rollout = stream_rollout_with_spectra


install_daily_writer(sys.argv)
install_spectra_writer(sys.argv)

if __name__ == "__main__":
    try:
        sys.exit(climate_rollout.main())
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find, then the traceback
        print("ERROR CLIMATE_ROLLOUT_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
