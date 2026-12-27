#!/usr/bin/env python3
"""The extremes scorecard: tails, block extremes and spells of a 30-year test, against E3SM.

The 30-year test (score_thirty_year.py) scores yearly-mean maps, which say nothing about extremes. This adds daily
fields and scores their extremes. Pre-registration: makani_sfno/docs/2026-12-22_extremes_scorecard_prereg.md.

Daily fields, built the same way for the model and for E3SM from the four 6-hourly samples of each 365-day-calendar
day (frames 4d .. 4d+3):
    TX  daily maximum of TREFHT (K)          TN  daily minimum of TREFHT (K)
    PR  daily mean of PRECT (mm/day)         WX  daily maximum of U10 (m/s)
    PN  daily minimum of PSL (hPa)

For each field, per grid cell, the scorecard computes:
    two tail quantiles of all days: q99 and q99.9 for TX/PR/WX, q1 and q0.1 for TN/PN;
    the mean of the yearly extreme (TXx, TNn, Rx1day, WXx, PNn);
    the 20-year return level of the yearly extreme (GEV fitted by L-moments).
It also computes two spells: HW, the longest yearly run of days with TX above E3SM's local 90th percentile, and CDD,
the longest yearly run of days with PR below 1 mm/day. That is 22 metrics.

Each metric map of the model (all simulations pooled) is compared with E3SM 2015-2044:
    R = (area-weighted RMS of model minus E3SM) / floor, where floor is E3SM's own sampling noise. The floor is the
        area-weighted RMS of (odd years minus even years) of E3SM, scaled to the model's and E3SM's sample sizes.
        CONSISTENT R <= 1.5, BIASED 1.5 < R <= 3, POOR R > 3.
The tail-width index of a field, TI, is the area-weighted median over cells of the model's tail width divided by
E3SM's: (q99.9 - q50) for upper tails, (q50 - q0.1) for lower tails. DAMPED TI < 0.9, OK 0.9-1.1, INFLATED > 1.1.
The same numbers are reported for 12 regions (six latitude bands x land/ocean).

Modes (on a compute node, in the makani Python environment):
    python extremes.py --selftest
    python extremes.py --build-ref --pack PACK --ref-dir DIR        # E3SM daily fields 2015-2044, once
    python extremes.py --check-daily FILE [--expect-days N]          # one simulation's daily file
    python extremes.py --score --daily-dir DIR --name NAME --ref-dir DIR --out-dir DIR [--delete-daily]
    python extremes.py --compare --test-dir DIR --reference-dir DIR --out-dir DIR

The daily files come from thirty_year_rollout.py --daily-out (DailyWriter below), which the 30-year test passes when
EXTREMES=1. Success lines: EXTREMES_SELFTEST_OK, EXTREMES_REF_OK, EXTREMES_DAILY_OK, EXTREMES_OK, EXTREMES_COMPARE_OK.
Any failure prints one line starting with ERROR.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

FRAMES_PER_DAY = 4                           # 6-hourly frames
DAYS_PER_YEAR = 365                          # the data's noleap calendar
REF_YEARS = tuple(range(2015, 2045))         # E3SM years the extremes are measured against (the training years)
# field -> (model/pack channel, daily reduction, unit factor from the pack's units, unit, tail side)
FIELDS = {
    "TX": ("TREFHT", "max", 1.0, "K", "upper"),
    "TN": ("TREFHT", "min", 1.0, "K", "lower"),
    "PR": ("PRECT", "mean", 86400.0 * 1000.0, "mm/day", "upper"),
    "WX": ("U10", "max", 1.0, "m/s", "upper"),
    "PN": ("PSL", "min", 0.01, "hPa", "lower"),
}
QUANTILES = {"upper": (0.99, 0.999), "lower": (0.01, 0.001)}
BLOCK_NAME = {"TX": "TXx", "TN": "TNn", "PR": "Rx1day", "WX": "WXx", "PN": "PNn"}
RETURN_PERIOD = 20                           # years, for the return level
HOT_QUANTILE = 0.90                          # HW: days above E3SM's local 90th percentile of TX
DRY_MM = 1.0                                 # CDD: days below 1 mm/day
R_CLASSES = ((1.5, "CONSISTENT"), (3.0, "BIASED"), (math.inf, "POOR"))
TI_BAND = (0.9, 1.1)
TI_MIN_WIDTH = {"TX": 1e-3, "TN": 1e-3, "PR": 1.0, "WX": 1e-3, "PN": 1e-3}   # cells with a narrower E3SM tail skipped
GATED = ("TX_q99.9", "TN_q0.1", "PR_q99.9")  # the CRPS plan's T4 metrics
LAT_BANDS = ((-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 90))


def _err(msg):
    print("ERROR " + msg, flush=True)
    return 1


# ---------------------------------------------------------------------------------------------------------------------
# Daily fields
# ---------------------------------------------------------------------------------------------------------------------

def daily_from_6h(x, how):
    """Reduces 6-hourly frames (4*n_days, ...) to daily values (n_days, ...) by max, min or mean."""
    n = x.shape[0] // FRAMES_PER_DAY
    if n * FRAMES_PER_DAY != x.shape[0]:
        raise ValueError("DAILY_FRAMES %d frames is not whole days" % x.shape[0])
    y = x.reshape((n, FRAMES_PER_DAY) + x.shape[1:])
    return {"max": y.max(axis=1), "min": y.min(axis=1), "mean": y.mean(axis=1)}[how]


class DailyWriter:
    """Writes one simulation's daily fields (FIELDS) while it runs, from the scored leads only.

    The rollout calls update(k, pred_z) for every lead k it keeps; pred_z is the normalised prediction (1, C, H, W),
    turned into physical units with the run's out_bias/out_scale exactly as the driver does for its monthly means. A
    day is written when its fourth frame (frame % 4 == 3) arrives; days whose first frame is before the scoring start
    are skipped, so the file holds whole scored days only. The file is written as <path>.partial and renamed by
    finish().
    """

    def __init__(self, path, *, channel_names, start, score_start, H, W, frames_per_year=1460):
        import netCDF4

        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        names = list(channel_names)
        self.idx = {}
        for f, (ch, _, _, _, _) in FIELDS.items():
            if ch not in names:
                raise ValueError("DAILY_CHANNEL_MISSING %s (for %s) not in the run's output channels" % (ch, f))
            self.idx[f] = names.index(ch)
        self.start, self.score_start, self.fpy = tuple(start), tuple(score_start), frames_per_year
        self.acc = None
        self.n_days = 0
        ds = netCDF4.Dataset(self.partial, "w", format="NETCDF4")
        ds.createDimension("day", None)
        ds.createDimension("lat", H)
        ds.createDimension("lon", W)
        ds.createVariable("lat", "f8", ("lat",))[:] = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
        ds.createVariable("lon", "f8", ("lon",))[:] = (np.arange(W) + 0.5) * 360.0 / W
        for f, (ch, how, _, unit, _) in FIELDS.items():
            v = ds.createVariable(f, "f4", ("day", "lat", "lon"), chunksizes=(1, H, W))
            v.units = unit
            v.description = "daily %s of %s from the four 6-hourly frames" % (how, ch)
        ds.createVariable("day_year", "i4", ("day",))
        ds.createVariable("day_of_year", "i4", ("day",))
        self.ds = ds

    def update(self, k, pred_z, out_bias, out_scale):
        a = self.start[1] + k
        year, frame = self.start[0] + a // self.fpy, a % self.fpy
        if (year, frame) < self.score_start:
            return
        slot = frame % FRAMES_PER_DAY
        if slot == 0:
            self.acc = {}
        elif self.acc is None:                   # the scored span began mid-day; wait for the next whole day
            return
        phys = {}
        for f, c in self.idx.items():
            phys[f] = pred_z[0, c].float() * out_scale[0, c, 0, 0] + out_bias[0, c, 0, 0]
        for f, x in phys.items():
            how = FIELDS[f][1]
            if slot == 0:
                self.acc[f] = x.clone()
            elif how == "max":
                self.acc[f] = self.acc[f].maximum(x)
            elif how == "min":
                self.acc[f] = self.acc[f].minimum(x)
            else:
                self.acc[f] = self.acc[f] + x
        if slot == FRAMES_PER_DAY - 1:
            i = self.n_days
            for f, x in self.acc.items():
                if FIELDS[f][1] == "mean":
                    x = x / FRAMES_PER_DAY
                self.ds[f][i] = (x.double().cpu().numpy() * FIELDS[f][2]).astype(np.float32)
            self.ds["day_year"][i] = year
            self.ds["day_of_year"][i] = frame // FRAMES_PER_DAY
            self.n_days += 1
            self.acc = None

    def finish(self, status, attrs=None):
        self.ds.setncatts(dict(attrs or {}, status=status, n_days=self.n_days,
                               start_year=self.start[0], start_frame=self.start[1],
                               score_start_year=self.score_start[0], score_start_frame=self.score_start[1]))
        self.ds.close()
        os.replace(self.partial, self.path)
        print("EXTREMES_DAILY_WRITTEN days=%d status=%s path=%s" % (self.n_days, status, self.path), flush=True)

    def abort(self):
        try:
            self.ds.close()
        except Exception:  # noqa: BLE001
            pass


def read_daily(path, field):
    """Reads one field of a daily file: (n_days, H, W) float32, and its attributes."""
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        return np.asarray(ds[field][:], dtype=np.float32), {k: ds.getncattr(k) for k in ds.ncattrs()}


def check_daily(path, expect_days=None):
    """Checks one daily file: complete, whole years (or expect_days), every value finite."""
    import netCDF4

    path = Path(path)
    if not path.is_file():
        return _err("EXTREMES_DAILY_MISSING %s" % path)
    with netCDF4.Dataset(path) as ds:
        n, status = int(ds.getncattr("n_days")), ds.getncattr("status")
        bad = [f for f in FIELDS if not np.isfinite(np.asarray(ds[f][:])).all()]
    if status != "complete":
        return _err("EXTREMES_DAILY_INCOMPLETE %s status=%s days=%d" % (path.name, status, n))
    if expect_days is not None and n != expect_days:
        return _err("EXTREMES_DAILY_DAYS %s has %d days, want %d" % (path.name, n, expect_days))
    if bad:
        return _err("EXTREMES_DAILY_NONFINITE %s fields %s" % (path.name, ",".join(bad)))
    print("EXTREMES_DAILY_OK %s days=%d" % (path.name, n))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# E3SM reference: the same daily fields from the training pack, 2015-2044
# ---------------------------------------------------------------------------------------------------------------------

def _ref_year(job):
    """Builds one year of E3SM daily fields; returns (year, seconds)."""
    import h5py

    year, path, state_names, ref_dir = job
    t0 = time.time()
    # The pack's chunks hold all 100 state channels of a frame (25.9 MB). With h5py's default 1 MiB chunk cache,
    # smaller than a chunk, HDF5 reads only the selected channels' bytes; a cache larger than a chunk would read
    # every chunk whole, about 25x the data. The three state channels are read in one pass.
    chans = sorted({ch for ch, _, _, _, _ in FIELDS.values() if ch != "PRECT"}, key=state_names.index)
    with h5py.File(path, "r") as f:
        block = np.asarray(f["fields_state"][:, [state_names.index(c) for c in chans]], dtype=np.float32)
        out = {c: block[:, i] for i, c in enumerate(chans)}
        out["PRECT"] = np.asarray(f["fields_diagnostic"][:, 0], dtype=np.float32)
    for fld, (ch, how, factor, _, _) in FIELDS.items():
        d = (daily_from_6h(out[ch].astype(np.float64), how) * factor).astype(np.float32)
        if d.shape[0] != DAYS_PER_YEAR or not np.isfinite(d).all():
            raise ValueError("REF_YEAR %d %s shape %s finite=%s" % (year, fld, d.shape, np.isfinite(d).all()))
        np.save(Path(ref_dir) / ("%s_%d.npy" % (fld, year)), d)
    return year, time.time() - t0


def build_ref(pack, ref_dir, workers=10):
    """Writes <ref_dir>/<FIELD>_<year>.npy for 2015-2044, lsm.npy, lat.npy and ref.json."""
    import h5py

    pack, ref_dir = Path(pack), Path(ref_dir)
    meta = json.load(open(pack / "metadata" / "data.json"))
    state_names = list(meta["coords"]["channel_state"])
    lat = np.asarray(meta["coords"]["lat"], dtype=np.float64)
    files = {y: pack / "train" / ("%d.h5" % y) for y in REF_YEARS}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        return _err("EXTREMES_REF_PACK_MISSING %s" % missing[:3])
    ref_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(files[REF_YEARS[0]], "r") as f:
        forcing_names = list(meta["coords"]["channel_forcing"])
        lsm = np.asarray(f["forcing"][0, forcing_names.index("lsm")], dtype=np.float32)
        layout = {k: (str(f[k].shape), str(f[k].chunks)) for k in ("fields_state", "fields_diagnostic")}
    np.save(ref_dir / "lsm.npy", lsm)
    np.save(ref_dir / "lat.npy", lat)
    print("pack layout (shape, chunks): %s" % layout, flush=True)
    t0 = time.time()
    done = [y for y in REF_YEARS if all((ref_dir / ("%s_%d.npy" % (f, y))).is_file() for f in FIELDS)]
    if done:
        print("ref years already built (kept): %d" % len(done), flush=True)
    jobs = [(y, str(files[y]), state_names, str(ref_dir)) for y in REF_YEARS if y not in done]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for year, s in ex.map(_ref_year, jobs):
            print("ref year %d: %.0f s" % (year, s), flush=True)
    json.dump({"pack": str(pack), "years": list(REF_YEARS), "fields": {k: list(v) for k, v in FIELDS.items()},
               "sampling": "daily max/min/mean of the four 6-hourly frames 4d..4d+3 of each noleap day",
               "lsm_land": ">= 0.5", "seconds": round(time.time() - t0, 1)},
              open(ref_dir / "ref.json", "w"), indent=1)
    print("EXTREMES_REF_OK dir=%s years=%d-%d (%.0f s)" % (ref_dir, REF_YEARS[0], REF_YEARS[-1], time.time() - t0))
    return 0


def load_ref(ref_dir, field, years=REF_YEARS):
    """E3SM daily values of one field for the given years: (len(years)*365, H, W) float32."""
    return np.concatenate([np.load(Path(ref_dir) / ("%s_%d.npy" % (field, y))) for y in years], axis=0)


# ---------------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------------

def longest_run(mask):
    """Longest run of True along axis 1 of (n_years, n_days, ...), per year: (n_years, ...)."""
    cur = np.zeros((mask.shape[0],) + mask.shape[2:], dtype=np.int32)
    best = np.zeros_like(cur)
    for d in range(mask.shape[1]):
        cur = np.where(mask[:, d], cur + 1, 0)
        np.maximum(best, cur, out=best)
    return best


def gev_return_level(maxima, period=RETURN_PERIOD):
    """Return level of yearly maxima (n, ...) for `period` years, by a GEV fitted with L-moments (Hosking 1990).

    Hosking's shape k (scipy's c) comes from his approximation k = 7.8590 z + 2.9554 z^2, z = 2/(3 + t3) - ln 2 / ln 3,
    which is accurate for -0.5 <= k <= 0.5. Outside that range the value is not a GEV fit; k is clipped to (-0.9, 0.9)
    only to keep Gamma(1 + k) finite. A sample with no spread returns its value.
    """
    from scipy.special import gamma

    x = np.sort(np.asarray(maxima, dtype=np.float64), axis=0)
    n = x.shape[0]
    j = np.arange(1, n + 1, dtype=np.float64).reshape((n,) + (1,) * (x.ndim - 1))
    b0 = x.mean(axis=0)
    b1 = ((j - 1) / (n - 1) * x).mean(axis=0)
    b2 = ((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x).mean(axis=0)
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    flat = l2 <= 1e-12 * np.maximum(np.abs(l1), 1.0)
    l2s = np.where(flat, 1.0, l2)
    t3 = l3 / l2s
    z = 2.0 / (3.0 + t3) - math.log(2) / math.log(3)
    k = np.clip(7.8590 * z + 2.9554 * z * z, -0.9, 0.9)
    gum = np.abs(k) < 1e-6
    ks = np.where(gum, 1.0, k)
    alpha = np.where(gum, l2s / math.log(2), l2s * ks / ((1 - 2.0 ** (-ks)) * gamma(1 + ks)))
    xi = np.where(gum, l1 - 0.5772156649015329 * alpha, l1 - alpha * (1 - gamma(1 + ks)) / ks)
    y = -math.log(1.0 - 1.0 / period)
    rl = np.where(gum, xi - alpha * math.log(y), xi + alpha / ks * (1 - y ** ks))
    return np.where(flat, l1, rl)


def metric_maps(field, daily, hot_threshold=None):
    """All metric maps of one field from whole years of daily values (n_years*365, H, W).

    Returns ({metric: map}, {"q50": map, "tail": map}) where tail is the outer quantile used by the tail index.
    """
    side = FIELDS[field][4]
    qs = QUANTILES[side]
    q = np.quantile(daily, (0.5,) + qs, axis=0)
    out = {"%s_q%s" % (field, _qname(p)): q[i + 1] for i, p in enumerate(qs)}
    years = daily.reshape((-1, DAYS_PER_YEAR) + daily.shape[1:])
    ext = years.max(axis=1) if side == "upper" else years.min(axis=1)
    out["%s_mean" % BLOCK_NAME[field]] = ext.mean(axis=0)
    out["%s_RL%d" % (BLOCK_NAME[field], RETURN_PERIOD)] = (gev_return_level(ext) if side == "upper"
                                                          else -gev_return_level(-ext))
    if field == "TX" and hot_threshold is not None:
        out["HW_longest"] = longest_run(years > hot_threshold).mean(axis=0)
    if field == "PR":
        out["CDD_longest"] = longest_run(years < DRY_MM).mean(axis=0)
    return out, {"q50": q[0], "tail": q[len(qs)]}


def _qname(p):
    return ("%g" % (100 * p))


def area_weights(lat):
    w = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64)))
    return w / w.sum()


def wrms(d, w, mask=None):
    """Area-weighted RMS of a (H, W) map, over mask (default: all cells)."""
    ww = np.broadcast_to(w[:, None], d.shape)
    m = np.isfinite(d) if mask is None else (mask & np.isfinite(d))
    return float(np.sqrt(np.sum(ww[m] * d[m] ** 2) / np.sum(ww[m])))


def wmean(d, w, mask=None):
    ww = np.broadcast_to(w[:, None], d.shape)
    m = np.isfinite(d) if mask is None else (mask & np.isfinite(d))
    return float(np.sum(ww[m] * d[m]) / np.sum(ww[m]))


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def tail_index(field, model_q, ref_q, w):
    """Area-weighted median over cells of model tail width / reference tail width."""
    upper = FIELDS[field][4] == "upper"
    wm = model_q["tail"] - model_q["q50"] if upper else model_q["q50"] - model_q["tail"]
    wr = ref_q["tail"] - ref_q["q50"] if upper else ref_q["q50"] - ref_q["tail"]
    ok = np.isfinite(wm) & np.isfinite(wr) & (wr > TI_MIN_WIDTH[field])
    ww = np.broadcast_to(w[:, None], wr.shape)
    return wmedian((wm[ok] / wr[ok]).ravel(), ww[ok].ravel())


def r_class(r):
    return next(c for lim, c in R_CLASSES if r <= lim)


def ti_class(t):
    return "DAMPED" if t < TI_BAND[0] else ("INFLATED" if t > TI_BAND[1] else "OK")


def regions(lat, lsm):
    """The 12 pre-registered regions: six latitude bands x land (lsm >= 0.5) / ocean; empty ones dropped."""
    la = np.broadcast_to(np.asarray(lat)[:, None], lsm.shape)
    out = {}
    for lo, hi in LAT_BANDS:
        band = (la >= lo) & (la < hi) if hi < 90 else (la >= lo)
        for kind, m in (("land", lsm >= 0.5), ("ocean", lsm < 0.5)):
            if (band & m).any():
                out["%s..%s %s" % (_lat(lo), _lat(hi), kind)] = band & m
    return out


def _lat(v):
    return "EQ" if v == 0 else ("%d%s" % (abs(v), "N" if v > 0 else "S"))


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------

def score_arrays(model, ref_all, ref_odd, ref_even, lat, lsm, n_model_years):
    """Scores model daily fields against E3SM. All inputs are {field: (n_years*365, H, W)} arrays.

    Returns the results dict (metrics, tail indices, regions) and the maps {metric: (model, e3sm)}.
    """
    w = area_weights(lat)
    regs = regions(lat, lsm)
    n_ref = ref_all[next(iter(ref_all))].shape[0] // DAYS_PER_YEAR
    n_half = ref_odd[next(iter(ref_odd))].shape[0] // DAYS_PER_YEAR
    # var(model - E3SM) = c (1/n_model + 1/n_ref); var(odd - even) = c (2/n_half), with c the per-year variance.
    scale = math.sqrt((1.0 / n_model_years + 1.0 / n_ref) / (2.0 / n_half))
    hot = np.quantile(ref_all["TX"], HOT_QUANTILE, axis=0) if "TX" in ref_all else None
    metrics, tis, maps, region_out = {}, {}, {}, {r: {} for r in regs}
    for field in FIELDS:
        if field not in model:
            continue
        mm, mq = metric_maps(field, model[field], hot)
        em, eq = metric_maps(field, ref_all[field], hot)
        am, aq = metric_maps(field, ref_odd[field], hot)
        bm, bq = metric_maps(field, ref_even[field], hot)
        for name in mm:
            d, noise = mm[name] - em[name], am[name] - bm[name]
            floor = wrms(noise, w) * scale
            r = wrms(d, w) / floor if floor > 0 else math.inf
            units = "days" if name.endswith("_longest") else FIELDS[field][3]     # spells are counted in days
            metrics[name] = {"field": field, "units": units, "R": r, "class": r_class(r),
                             "rms_error": wrms(d, w), "floor": floor, "mean_bias": wmean(d, w),
                             "model_mean": wmean(mm[name], w), "e3sm_mean": wmean(em[name], w)}
            maps[name] = (mm[name].astype(np.float32), em[name].astype(np.float32))
            for rn, rm in regs.items():
                rf = wrms(noise, w, rm) * scale
                region_out[rn][name] = {"R": (wrms(d, w, rm) / rf) if rf > 0 else math.inf,
                                        "mean_bias": wmean(d, w, rm)}
        ti = tail_index(field, mq, eq, w)
        tis[field] = {"TI": ti, "class": ti_class(ti), "TI_null_odd_vs_even": tail_index(field, aq, bq, w)}
    return {"metrics": metrics, "tail_index": tis, "regions": region_out, "floor_scale": scale,
            "n_model_years": n_model_years, "n_ref_years": n_ref}, maps


def extremes_ready(res):
    """The CRPS plan's T4b: the three gated metrics CONSISTENT and TI of TX, TN, PR inside the band."""
    m, t = res["metrics"], res["tail_index"]
    ok = all(m[g]["class"] == "CONSISTENT" for g in GATED if g in m) and \
        all(t[f]["class"] == "OK" for f in ("TX", "TN", "PR") if f in t)
    return "YES" if ok else "NO"


def run_score(daily_dir, name, ref_dir, out_dir, delete_daily=False):
    daily_dir, ref_dir, out_dir = Path(daily_dir), Path(ref_dir), Path(out_dir)
    files = sorted(daily_dir.glob("%s??_daily.nc" % name))
    if not files:
        return _err("EXTREMES_NO_DAILY %s/%s??_daily.nc" % (daily_dir, name))
    if not (ref_dir / "ref.json").is_file():
        return _err("EXTREMES_NO_REF %s (run --build-ref)" % ref_dir)
    lat, lsm = np.load(ref_dir / "lat.npy"), np.load(ref_dir / "lsm.npy")
    out_dir.mkdir(parents=True, exist_ok=True)
    import netCDF4

    used, skipped = [], []
    for f in files:
        with netCDF4.Dataset(f) as ds:
            n, status = int(ds.getncattr("n_days")), ds.getncattr("status")
        (used if status == "complete" and n % DAYS_PER_YEAR == 0 and n > 0 else skipped).append((f, n, status))
    if len(used) < 4:
        return _err("EXTREMES_TOO_FEW_RUNS %d complete daily files (need 4): skipped %s"
                    % (len(used), [(p.name, n, s) for p, n, s in skipped]))
    n_days = {n for _, n, _ in used}
    if len(n_days) != 1:
        return _err("EXTREMES_UNEQUAL_RUNS day counts %s" % sorted(n_days))
    n_model_years = len(used) * (n_days.pop() // DAYS_PER_YEAR)
    print("runs: %d complete (%d member-years), %d skipped %s" % (len(used), n_model_years, len(skipped),
                                                                  [p.name for p, _, _ in skipped]), flush=True)
    odd = [y for y in REF_YEARS if y % 2 == 1]
    even = [y for y in REF_YEARS if y % 2 == 0]
    t0 = time.time()
    results = {"metrics": {}, "tail_index": {}, "regions": {}}
    all_maps = {}
    part = out_dir / "partial"
    part.mkdir(parents=True, exist_ok=True)
    for field in FIELDS:
        pj, pm = part / ("%s.json" % field), part / ("%s_maps.npz" % field)
        if pj.is_file() and pm.is_file():            # scored by an earlier attempt of this job
            res = json.load(open(pj))
            with np.load(pm) as z:
                maps = {k: (z[k + "__model"], z[k + "__e3sm"]) for k in res["metrics"]}
            for k in ("metrics", "tail_index"):
                results[k].update(res[k])
            for rn, v in res["regions"].items():
                results["regions"].setdefault(rn, {}).update(v)
            all_maps.update(maps)
            for k in ("floor_scale", "n_model_years", "n_ref_years"):
                results[k] = res[k]
            print("  %s kept from an earlier attempt" % field, flush=True)
            continue
        model = {field: np.concatenate([read_daily(p, field)[0] for p, _, _ in used], axis=0)}
        if not np.isfinite(model[field]).all():
            return _err("EXTREMES_NONFINITE model %s" % field)
        ref = {field: load_ref(ref_dir, field)}
        res, maps = score_arrays(model, ref, {field: load_ref(ref_dir, field, odd)},
                                 {field: load_ref(ref_dir, field, even)}, lat, lsm, n_model_years)
        for k in ("metrics", "tail_index"):
            results[k].update(res[k])
        for rn, v in res["regions"].items():
            results["regions"].setdefault(rn, {}).update(v)
        all_maps.update(maps)
        results["floor_scale"], results["n_model_years"], results["n_ref_years"] = (
            res["floor_scale"], res["n_model_years"], res["n_ref_years"])
        json.dump(res, open(pj, "w"), default=float)
        np.savez(pm, **{"%s__model" % k: v[0] for k, v in maps.items()},
                 **{"%s__e3sm" % k: v[1] for k, v in maps.items()})
        print("  %s scored (%.0f s)" % (field, time.time() - t0), flush=True)
        del model, ref
    results.update(name=name, daily_dir=str(daily_dir), ref_dir=str(ref_dir),
                   runs=[p.name for p, _, _ in used], skipped=[p.name for p, _, _ in skipped],
                   extremes_ready=extremes_ready(results), prereg="docs/2026-12-22_extremes_scorecard_prereg.md")
    json.dump(results, open(out_dir / "extremes.json", "w"), indent=1, default=float)
    np.savez_compressed(out_dir / "extremes_maps.npz", lat=lat, lsm=lsm,
                        **{"%s__model" % k: v[0] for k, v in all_maps.items()},
                        **{"%s__e3sm" % k: v[1] for k, v in all_maps.items()})
    write_summary(out_dir / "summary.md", results)
    try:
        figure(out_dir / "extremes_gated.png", all_maps, lat)
    except Exception as exc:  # noqa: BLE001 -- the numbers are written; a figure failure is reported, not fatal
        print("figure skipped: %s" % exc)
    for name_, m in results["metrics"].items():
        print("metric %-14s R %6.2f %-10s bias %+9.3f %s" % (name_, m["R"], m["class"], m["mean_bias"], m["units"]))
    for f, t in results["tail_index"].items():
        print("tail %s TI %.3f %s (E3SM odd vs even %.3f)" % (f, t["TI"], t["class"], t["TI_null_odd_vs_even"]))
    counts = {c: sum(m["class"] == c for m in results["metrics"].values()) for _, c in R_CLASSES}
    if delete_daily:
        for p, _, _ in used + skipped:
            p.unlink()
    print("EXTREMES_OK name=%s consistent=%d biased=%d poor=%d extremes_ready=%s out=%s (%.0f s)"
          % (name, counts["CONSISTENT"], counts["BIASED"], counts["POOR"], results["extremes_ready"], out_dir,
             time.time() - t0))
    return 0


def write_summary(path, res):
    L = ["# Extremes scorecard: %s" % res["name"], "",
         "%d simulations (%d member-years) against E3SM %d-%d (%d years). R = RMS(model - E3SM) / E3SM sampling "
         "noise; CONSISTENT <= 1.5 < BIASED <= 3 < POOR. Pre-registration: `%s`."
         % (len(res["runs"]), res["n_model_years"], REF_YEARS[0], REF_YEARS[-1], res["n_ref_years"], res["prereg"]),
         "", "| metric | units | model mean | E3SM mean | mean bias | R | class |", "|---|---|---|---|---|---|---|"]
    for k, m in res["metrics"].items():
        L.append("| %s | %s | %.3f | %.3f | %+.3f | %.2f | %s |" % (k, m["units"], m["model_mean"], m["e3sm_mean"],
                                                                   m["mean_bias"], m["R"], m["class"]))
    L += ["", "| field | tail index | class | E3SM odd vs even |", "|---|---|---|---|"]
    for f, t in res["tail_index"].items():
        L.append("| %s | %.3f | %s | %.3f |" % (f, t["TI"], t["class"], t["TI_null_odd_vs_even"]))
    L += ["", "Extremes-ready (CRPS plan T4b: %s CONSISTENT and TI of TX, TN, PR in [0.9, 1.1]): **%s**"
          % (", ".join(GATED), res["extremes_ready"]), "", "## R by region", ""]
    names = list(res["metrics"])
    L.append("| region | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for rn, v in res["regions"].items():
        L.append("| %s | " % rn + " | ".join("%.1f" % v[n]["R"] if n in v else "" for n in names) + " |")
    open(path, "w").write("\n".join(L) + "\n")


def figure(path, maps, lat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [g for g in GATED if g in maps]
    fig, ax = plt.subplots(len(names), 2, figsize=(11, 2.8 * len(names)), squeeze=False)
    for i, n in enumerate(names):
        m, e = maps[n]
        a = ax[i, 0].imshow(e, extent=(0, 360, lat[-1], lat[0]), aspect="auto", cmap="viridis")
        ax[i, 0].set_title("E3SM %s" % n)
        fig.colorbar(a, ax=ax[i, 0])
        d = m - e
        v = float(np.nanpercentile(np.abs(d), 99)) or 1.0
        b = ax[i, 1].imshow(d, extent=(0, 360, lat[-1], lat[0]), aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
        ax[i, 1].set_title("model - E3SM, %s" % n)
        fig.colorbar(b, ax=ax[i, 1])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_compare(test_dir, ref_dir, out_dir):
    t = json.load(open(Path(test_dir) / "extremes.json"))
    r = json.load(open(Path(ref_dir) / "extremes.json"))
    rows = []
    for k, m in t["metrics"].items():
        if k in r["metrics"]:
            rows.append((k, m["R"], r["metrics"][k]["R"]))
    rt = {k: (a, b) for k, a, b in rows}
    missing = [g for g in GATED if g not in rt]
    if missing:
        return _err("EXTREMES_COMPARE_MISSING gated metrics %s not in both extremes.json" % missing)
    t4a = all(rt[g][0] <= rt[g][1] for g in GATED)
    out = {"test": t["name"], "reference": r["name"],
           "by_metric": {k: {"R_test": a, "R_reference": b, "R_ratio": a / b if b else math.inf} for k, a, b in rows},
           "tail_index": {f: {"test": t["tail_index"][f]["TI"], "reference": r["tail_index"][f]["TI"]}
                          for f in t["tail_index"] if f in r["tail_index"]},
           "T4a": "PASS" if t4a else "FAIL", "T4b": "PASS" if t["extremes_ready"] == "YES" else "FAIL",
           "lower_R": sum(a < b for _, a, b in rows), "higher_R": sum(a > b for _, a, b in rows)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(out_dir) / "extremes_comparison.json", "w"), indent=1)
    for k, a, b in rows:
        print("compare %-14s R %6.2f vs %6.2f" % (k, a, b))
    print("EXTREMES_COMPARE_OK test=%s reference=%s T4a=%s T4b=%s lower_R=%d higher_R=%d"
          % (out["test"], out["reference"], out["T4a"], out["T4b"], out["lower_R"], out["higher_R"]))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------------

def selftest():
    """Checks every piece on synthetic data with known answers."""
    rng = np.random.default_rng(20261222)
    # daily reductions
    x = rng.normal(size=(8, 2, 3))
    assert np.array_equal(daily_from_6h(x, "max")[1], x[4:8].max(axis=0))
    assert np.allclose(daily_from_6h(x, "mean")[0], x[:4].mean(axis=0))
    # longest run, against a direct count
    m = rng.random((3, 40, 2)) < 0.6
    lr = longest_run(m)
    for y in range(3):
        for c in range(2):
            best = cur = 0
            for v in m[y, :, c]:
                cur = cur + 1 if v else 0
                best = max(best, cur)
            assert lr[y, c] == best
    # GEV return level against the true quantile, for three shapes (scipy's c = Hosking's k)
    from scipy.stats import genextreme

    for c in (-0.2, 0.0, 0.15):
        s = genextreme.rvs(c, loc=10, scale=2, size=(20000, 1), random_state=rng)
        true = genextreme.ppf(1 - 1 / RETURN_PERIOD, c, loc=10, scale=2)
        got = float(gev_return_level(s)[0])
        assert abs(got - true) / abs(true) < 0.02, (c, got, true)
    assert float(gev_return_level(np.full((30, 1), 3.0))[0]) == 3.0
    for c in (-0.2, 0.0, 0.15):                       # the block sizes used (30 years): mean over 2000 samples
        s = genextreme.rvs(c, loc=10, scale=2, size=(30, 2000), random_state=rng)
        true = genextreme.ppf(1 - 1 / RETURN_PERIOD, c, loc=10, scale=2)
        got = float(gev_return_level(s).mean())
        assert abs(got - true) / abs(true) < 0.08, ("n=30", c, got, true)
    # tail index and R: a model drawn from E3SM's own distribution scores R ~ 1 and TI ~ 1; a damped one does not
    H, W, ny = 6, 12, 30
    lat = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
    lsm = (rng.random((H, W)) < 0.3).astype(np.float32)
    loc = rng.normal(280, 10, size=(H, W))

    def draw(n_years, damp=1.0):
        out = {}
        for f in FIELDS:
            g = rng.gumbel(size=(n_years * DAYS_PER_YEAR, H, W)) * damp
            out[f] = (np.abs(g) * 5 if f == "PR" else loc + 3 * g).astype(np.float32)
        return out

    ref = draw(ny)
    odd = {f: v.reshape(ny, DAYS_PER_YEAR, H, W)[1::2].reshape(-1, H, W) for f, v in ref.items()}
    even = {f: v.reshape(ny, DAYS_PER_YEAR, H, W)[0::2].reshape(-1, H, W) for f, v in ref.items()}
    same, _ = score_arrays(draw(4 * ny), ref, odd, even, lat, lsm, 4 * ny)
    rs = [m["R"] for m in same["metrics"].values()]
    assert 0.5 < float(np.median(rs)) < 1.6, rs
    print("null R by metric: " + " ".join("%s=%.2f" % (k, m["R"]) for k, m in same["metrics"].items()))
    assert all(0.3 < r < 3.0 for r in rs), {k: m["R"] for k, m in same["metrics"].items()}
    assert all(abs(t["TI"] - 1) < 0.1 for t in same["tail_index"].values()), same["tail_index"]
    assert len(same["metrics"]) == 22 and len(same["regions"]) >= 6
    assert same["metrics"]["HW_longest"]["units"] == "days" == same["metrics"]["CDD_longest"]["units"]
    damped, _ = score_arrays(draw(4 * ny, damp=0.6), ref, odd, even, lat, lsm, 4 * ny)
    assert all(t["class"] == "DAMPED" for t in damped["tail_index"].values()), damped["tail_index"]
    assert damped["metrics"]["TX_q99.9"]["R"] > 3 * same["metrics"]["TX_q99.9"]["R"]
    assert extremes_ready(damped) == "NO"
    # the writer, fed synthetic normalised predictions, writes what daily_from_6h computes from the same frames
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        names = ["PS", "TREFHT", "U10", "PSL", "PRECT"]
        C = len(names)
        bias = torch.tensor([1e5, 280.0, 5.0, 1e5, 3e-5]).reshape(1, C, 1, 1)
        scale = torch.tensor([1e3, 10.0, 3.0, 1e3, 3e-5]).reshape(1, C, 1, 1)
        start, score_start, n_steps = (2049, 1450), (2050, 0), 30       # scoring starts at step 10; 5 whole days
        frames = torch.randn(n_steps + 1, 1, C, H, W)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t_daily.nc"
            w = DailyWriter(p, channel_names=names, start=start, score_start=score_start, H=H, W=W)
            for k in range(1, n_steps + 1):
                w.update(k, frames[k], bias, scale)
            w.finish("complete")
            got, attrs = read_daily(p, "PR")
            assert attrs["n_days"] == 5 and got.shape == (5, H, W), (attrs, got.shape)
            phys = (frames[10:30, 0] * scale[0] + bias[0]).double().numpy()        # steps 10..29 = days 0..4
            want = daily_from_6h(phys[:, 4], "mean") * FIELDS["PR"][2]
            assert np.allclose(got, want, rtol=1e-5, atol=1e-4), float(np.abs(got - want).max())
            tn, _ = read_daily(p, "TN")
            assert np.allclose(tn, daily_from_6h(phys[:, 1], "min"), rtol=1e-6)
            assert check_daily(p, expect_days=5) == 0
    print("EXTREMES_SELFTEST_OK writer=%s" % ("checked" if torch is not None else "SKIPPED (no torch)"))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--build-ref", action="store_true")
    p.add_argument("--check-daily", help="a daily file to check")
    p.add_argument("--expect-days", type=int)
    p.add_argument("--score", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--pack", default="/eagle/projects/lighthouse-uchicago/members/mehta5/data/"
                                     "e3sm_makani_alldata_production")
    p.add_argument("--ref-dir")
    p.add_argument("--daily-dir")
    p.add_argument("--name")
    p.add_argument("--out-dir")
    p.add_argument("--test-dir")
    p.add_argument("--reference-dir")
    p.add_argument("--delete-daily", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args(argv)
    try:
        if a.selftest:
            return selftest()
        if a.build_ref:
            return build_ref(a.pack, a.ref_dir, a.workers)
        if a.check_daily:
            return check_daily(a.check_daily, a.expect_days)
        if a.score:
            return run_score(a.daily_dir, a.name, a.ref_dir, a.out_dir, a.delete_daily)
        if a.compare:
            return run_compare(a.test_dir, a.reference_dir, a.out_dir)
    except Exception as exc:  # noqa: BLE001 -- one greppable line, then the traceback
        print("ERROR EXTREMES_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300] if str(exc) else ""))
        raise
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
