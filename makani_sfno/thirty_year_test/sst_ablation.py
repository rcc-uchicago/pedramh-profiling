#!/usr/bin/env python3
"""Does the model use the ocean? The SST input test (sst_ablation_2026-12-19/PREREG.md).

The ocean the model sees is altered in two ways (sst_perturbed_rollout.py, SST_MODE): "annual", an ocean without a
seasonal cycle, and "shift6", an ocean half a year out of phase. Each is compared with the real ocean ("ctrl"):
  S1. 3-day forecasts from the 16 held-out start dates: RMSE(arm) / RMSE(ctrl) per field at 6, 24 and 72 h;
  S2. 8 runs to the end of 2049: how far the air over the open ocean follows the imposed SST change, as the slope of
      the monthly change in 2-m temperature on the monthly change in SST, paired run by run with ctrl, 2046-2049.

Usage (on a compute node, in the makani Python environment):
    python sst_ablation.py --selftest
    python sst_ablation.py --analyse --out-dir DIR --tests-dir DIR --run-dir RUN

Outputs: <out-dir>/ablation.json and summary.md, then SST_ABLATION_OK; any failure prints a line starting with ERROR.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_stability as ls  # noqa: E402
import overfitting as ov  # noqa: E402
import score_thirty_year as sty  # noqa: E402
import sst_perturbed_rollout as spr  # noqa: E402

ARMS = ("annual", "shift6")
HELD = (2048, 2049)
FRAMES = (56, 236, 416, 596, 780, 960, 1148, 1328)
YEARS = (2046, 2049)
TEST_NAME = "sst_abl_dec_e40_%s"
KEY = ("TREFHT", "TMQ", "PRECT", "T_l17")
USES_MEDIAN, USES_TREFHT = 1.05, 1.10
FOLLOWS, WEAK = 0.7, 0.3
O4_SLOPE = 0.48 / 2.0
MONTH_EDGES = np.cumsum((0,) + tuple(4 * d for d in (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)))


def month_means(year_field):
    """Calendar-month means of one year of 6-hourly maps (1460, lat, lon) -> (12, lat, lon)."""
    return np.stack([year_field[MONTH_EDGES[m]:MONTH_EDGES[m + 1]].mean(axis=0) for m in range(12)])


def imposed_change(year_sst, year_ice, mode):
    """The monthly SST change an arm imposes: (12, lat, lon), in K."""
    names = ["sst", "ice"]
    arr = np.stack([year_sst, year_ice], axis=1)
    alt = spr.seasonal_ocean(arr, list(range(len(year_sst))), names, mode, year_sst, year_ice)
    return month_means(alt[:, 0].astype(np.float64)) - month_means(year_sst.astype(np.float64))


def slope(dT, dS, w2):
    """Σ w ΔT ΔS / Σ w ΔS² over months and points; dT, dS (months, lat, lon); w2 (lat, lon), zero off the mask."""
    return float((dT * dS * w2).sum() / (dS * dS * w2).sum())


def read_monthly(path, field):
    """One run's monthly maps of one field for 2046-2049: dict (year, month) -> map."""
    import netCDF4
    out = {}
    with netCDF4.Dataset(path) as ds:
        ch = [str(c) for c in ds["channel"][:]]
        i = ch.index(field)
        yrs = np.asarray(ds["month_year"][:])
        mon = np.asarray(ds["month_index"][:])
        cnt = np.asarray(ds["month_count"][:])
        full = np.diff(MONTH_EDGES)                         # 6-hourly frames in each month
        for k in range(len(yrs)):
            y, m0 = int(yrs[k]), int(mon[k]) - 1                # the driver numbers months 1-12
            if YEARS[0] <= y <= YEARS[1] and int(cnt[k]) == int(full[m0]):
                out[(y, m0)] = np.ma.filled(ds["monthly_mean"][k, i], np.nan).astype(np.float64)
    return out


def s2(tests_dir, mask_w, dS, runs=8):
    """S2 for each arm: per-run slopes, their mean and interval, and (annual) the seasonal-amplitude ratio."""
    res = {}
    ctrl = [read_monthly(Path(tests_dir) / (TEST_NAME % "ctrl") / "rollout" /
                         ("member_%s%02d.nc" % (TEST_NAME % "ctrl", r)), "TREFHT") for r in range(runs)]
    for arm in ARMS:
        slopes, amp = [], []
        for r in range(runs):
            alt = read_monthly(Path(tests_dir) / (TEST_NAME % arm) / "rollout" /
                               ("member_%s%02d.nc" % (TEST_NAME % arm, r)), "TREFHT")
            keys = sorted(set(ctrl[r]) & set(alt))
            if len(keys) != 12 * (YEARS[1] - YEARS[0] + 1):
                raise ValueError("MONTHS run %d arm %s: %d of %d" % (r, arm, len(keys), 12 * (YEARS[1] - YEARS[0] + 1)))
            dT = np.stack([alt[k] - ctrl[r][k] for k in keys])
            dSk = np.stack([dS[arm][m] for _, m in keys])
            slopes.append(slope(dT, dSk, mask_w))
            if arm == "annual":
                cyc_a = np.stack([np.mean([alt[(y, m)] for y in range(YEARS[0], YEARS[1] + 1)], 0) for m in range(12)])
                cyc_c = np.stack([np.mean([ctrl[r][(y, m)] for y in range(YEARS[0], YEARS[1] + 1)], 0)
                                  for m in range(12)])
                amp.append(float(((cyc_a.max(0) - cyc_a.min(0)) * mask_w).sum()
                                 / ((cyc_c.max(0) - cyc_c.min(0)) * mask_w).sum()))
        s = ls.across_runs(slopes)
        cls = "FOLLOWS" if s["mean"] >= FOLLOWS else "WEAK" if s["mean"] >= WEAK else "IGNORES"
        res[arm] = {"slope": s, "per_run": slopes, "verdict": cls}
        if amp:
            res[arm]["seasonal_amplitude_ratio"] = {"median": float(np.median(amp)), "per_run": amp}
    return res


def s1(out_dir, names, pack):
    """S1: RMSE(arm) / RMSE(ctrl) per field at 6, 24 and 72 h, mean over the 16 held-out starts."""
    state, diag, _, lat = ov.pack_layout(pack)
    err = {}
    for arm in ("ctrl",) + ARMS:
        jobs = [(str(Path(out_dir) / "nc" / ("member_%s_%d_%04d.nc" % (arm, y, f))), str(ov.year_file(pack, y)), f,
                 names, state, diag, lat) for y in HELD for f in FRAMES]
        with ProcessPoolExecutor(max_workers=8) as ex:
            err[arm] = np.stack(list(ex.map(ov.score_forecast, jobs))).mean(axis=0)     # (leads, fields)
    res = {}
    for arm in ARMS:
        ratio = err[arm] / err["ctrl"]
        leads = {l: {"median_ratio": float(np.median(ratio[j])),
                     "key": {c: float(ratio[j, names.index(c)]) for c in KEY}} for j, l in enumerate(ov.LEADS)}
        uses = leads["72 h"]["median_ratio"] >= USES_MEDIAN or leads["72 h"]["key"]["TREFHT"] >= USES_TREFHT
        res[arm] = {"leads": leads, "verdict": "USES_SST" if uses else "IGNORES_SST"}
    return res


def run_analyse(out_dir, tests_dir, run_dir, pack):
    out_dir = Path(out_dir)
    names = list(json.load(open(Path(run_dir) / "config.json"))["channel_names"])
    forc_names = list(json.load(open(Path(run_dir) / "config.json"))["forcing_channel_names"])
    import h5py
    state, diag, forc, lat = ov.pack_layout(pack)
    with h5py.File(ov.year_file(pack, 2049), "r") as f:
        d = f["forcing"]
        year_sst = np.asarray(d[:spr.FRAMES_PER_YEAR, forc.index("sst")], np.float32)
        year_ice = np.asarray(d[:spr.FRAMES_PER_YEAR, forc.index("ice")], np.float32)
    if forc != forc_names:
        raise ValueError("FORCING_NAMES pack %s, run %s" % (forc, forc_names))
    lsm = np.load(Path(pack) / "stats" / "forcing_time_means.npy")[0][forc.index("lsm")]
    mask = (lsm < 0.5) & (year_ice.mean(0) < 0.15)
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones_like(lsm)
    mask_w = np.where(mask, w, 0.0)
    mask_w = mask_w / mask_w.sum()
    dS = {arm: imposed_change(year_sst, year_ice, arm) for arm in ARMS}
    res = {"S1": s1(out_dir, names, pack), "S2": s2(tests_dir, mask_w, dS),
           "imposed_rms_change_k": {arm: float(np.sqrt((dS[arm] ** 2 * mask_w).sum() / 12)) for arm in ARMS},
           "open_ocean_fraction": float((np.where(mask, w, 0).sum()) / w.sum()), "o4_slope": O4_SLOPE}
    json.dump(res, open(out_dir / "ablation.json", "w"), indent=1, default=float)
    lines = []
    for arm in ARMS:
        a, b = res["S1"][arm], res["S2"][arm]
        lines.append("ABLATION %s: S1 %s (72 h median ratio %.3f, TREFHT %.3f; 24 h %.3f); S2 %s slope %.3f [%.3f, %.3f]%s;"
                     " imposed rms SST change %.2f K" % (
                         arm, a["verdict"], a["leads"]["72 h"]["median_ratio"], a["leads"]["72 h"]["key"]["TREFHT"],
                         a["leads"]["24 h"]["median_ratio"], b["verdict"], b["slope"]["mean"], b["slope"]["ci95"][0],
                         b["slope"]["ci95"][1],
                         (" seasonal amplitude ratio %.2f" % b["seasonal_amplitude_ratio"]["median"])
                         if "seasonal_amplitude_ratio" in b else "", res["imposed_rms_change_k"][arm]))
    open(out_dir / "summary.md", "w").write("# SST input test (PREREG.md)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("SST_ABLATION_OK " + " ".join("S1_%s=%s S2_%s=%s" % (a, res["S1"][a]["verdict"], a, res["S2"][a]["verdict"])
                                         for a in ARMS))
    return 0


def selftest():
    rng = np.random.default_rng(5)
    H, W = 4, 6
    lat = np.linspace(60, -60, H)
    ys = (np.sin(2 * np.pi * np.arange(1460) / 1460)[:, None, None] * 5 + 15 + np.zeros((1460, H, W))).astype(np.float32)
    yi = np.zeros_like(ys)
    dS = imposed_change(ys, yi, "annual")
    # the planted cycle peaks in April (month 3) and bottoms out in October (month 9)
    assert dS.shape == (12, H, W) and abs(dS.mean()) < 0.05 and dS[3].mean() < -3 and dS[9].mean() > 3
    d6 = imposed_change(ys, yi, "shift6")
    assert np.allclose(d6, -2 * month_means(ys.astype(np.float64)) + 30, atol=0.2)
    w2 = np.cos(np.deg2rad(lat))[:, None] * np.ones((H, W))
    w2 /= w2.sum()
    dT = 0.8 * dS + 0.01 * rng.standard_normal(dS.shape)
    assert abs(slope(dT, dS, w2) - 0.8) < 0.01
    print("SST_ABLATION_SELFTEST_OK")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--analyse", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--tests-dir", type=Path)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--pack", type=Path, default=sty.DEFAULT_PACK)
    a = p.parse_args(argv)
    try:
        if a.selftest:
            return selftest()
        if a.analyse:
            return run_analyse(a.out_dir, a.tests_dir, a.run_dir, a.pack)
        p.error("choose --selftest or --analyse")
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find
        print("ERROR SST_ABLATION %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300] if str(exc) else ""))
        raise
    return 1


if __name__ == "__main__":
    sys.exit(main())
