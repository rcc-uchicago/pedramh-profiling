#!/usr/bin/env python3
"""Is a model overfitting? Four tests that look behind a long test's "no drift".

A model that never drifts may have learned a stable climate, or it may simply sit on the climate it was trained on.
The 30-year and 100-year scores cannot tell these apart, because they measure the distance from the 2015-2044 climate,
which is also the training period. This script runs four tests, with the rules of the pre-registration that
accompanies each analysis (runs/makani_eval/thirty_year_tests/overfitting_2026-12-16/PREREG.md):

  O0. the forcing check: whether the model's forcing differs between years at all;
  O1. training years against held-out years: 3-day forecasts from start dates in training years and in the test
      years 2048-2049, scored against E3SM; a model that memorised its training data does clearly better on it;
  O2. the climate in the held-out years: each run's 2045-2049 mean against E3SM's 2045-2049 climate and against the
      training climate, measured against how far E3SM's own held-out climate is from its training climate;
  O3. the 100-year stability scored against E3SM's held-out climate instead of the training climate;
  O4. the response to a warmer and a cooler ocean (sst_perturbed_rollout.py), against what uniform-warming
      experiments give.

Usage (on a compute node, in the makani Python environment):
    python overfitting.py --selftest
    python overfitting.py --truth --out-dir DIR
    python overfitting.py --analyse --out-dir DIR --gap-dir DIR --model december=DIR --model sd=DIR \\
        --sst december_p2=DIR:december:2 --sst december_m2=DIR:december:-2 --sst sd_p2=DIR:sd:2

Outputs:
    --truth writes <out-dir>/truth/truth_annual_2045_2049.npy and truth_meta.json, then prints OVERFITTING_TRUTH_OK.
    --analyse writes <out-dir>/overfitting.json, overfitting_by_field.csv, summary.md and figures, then prints
    OVERFITTING_OK. Any failure prints one line starting with ERROR.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_stability as ls  # noqa: E402
import score_thirty_year as sty  # noqa: E402

TRUTH_YEARS = tuple(range(2045, 2050))     # L: E3SM's held-out climate (validation and test years)
HELD_YEARS = (2045, 2049)                  # O2: the runs' years compared with L
GAP_TRAIN = (2018, 2026, 2034, 2042)       # O1: training years with start dates
GAP_HELD = (2048, 2049)                    # O1: test years with start dates
GAP_NULL = ((2018, 2034), (2026, 2042))    # O1: two halves of the training years, for scale
GAP_FRAMES = (56, 236, 416, 596, 780, 960, 1148, 1328)
GAP_STEPS = 12                             # 3-day forecasts
LEADS = {"6 h": 1, "24 h": 4, "72 h": 12}  # lead name -> step
N_BOOT, SEED = 2000, 0
GAP_OVERFIT, GAP_FLOOR, GAP_OK = 1.10, 1.05, 1.05
PINNED_RATIO, HELD_OK = 0.5, 1.25
SST_YEARS = (2046, 2049)                   # O4: analysed years (>= 1.4 years after each start)
EXPECT = {"TREFHT": (1.5, 3.0), "TMQ": (8.0, 20.0), "PRECT": (1.0, 10.0), "AMP": 1.2}   # O4, for +2 K
PINNED_K = 0.5
SYM = (0.5, 2.0)
TROPICS = 30.0
SPLITS = ("train", "valid", "test")


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------------

def year_file(pack, year):
    """The data file of one year, from whichever split holds it."""
    for s in SPLITS:
        p = Path(pack) / s / ("%d.h5" % year)
        if p.exists():
            return p
    raise FileNotFoundError("YEAR_FILE %d not in %s" % (year, pack))


def pack_layout(pack):
    """Returns (state names, diagnostic names, forcing names, latitudes) from the pack's metadata."""
    meta = json.load(open(Path(pack) / "metadata" / "data.json"))
    c = meta["coords"]
    state, diag, forc = list(c["channel_state"]), list(c["channel_diagnostic"]), list(c["channel_forcing"])
    if list(c["channel"]) != state + diag:
        raise ValueError("PACK_CHANNELS channel != channel_state + channel_diagnostic")
    return state, diag, forc, np.asarray(c["lat"], np.float64)


def global_mean(field, w):
    """Area-weighted global mean of (..., lat, lon) with normalised latitude weights w."""
    return field.mean(axis=-1) @ w


def tropics_mean(field, lat):
    sel = np.abs(lat) <= TROPICS
    w = np.cos(np.deg2rad(lat[sel]))
    return field[..., sel, :].mean(axis=-1) @ (w / w.sum())


# ---------------------------------------------------------------------------------------------------------------------
# --truth: E3SM's yearly mean maps for 2045-2049 and the forcing check
# ---------------------------------------------------------------------------------------------------------------------

def year_mean(job):
    """Mean of every 6-hourly frame of one year file: (state + diagnostic channels, lat, lon), float64."""
    path, chunk = job
    import h5py
    with h5py.File(path, "r") as f:
        st, dg = f["fields_state"], f["fields_diagnostic"]
        n = st.shape[0]
        if dg.shape[0] != n:
            raise ValueError("FRAMES %s: state %d, diagnostic %d" % (path, n, dg.shape[0]))
        acc = np.zeros((st.shape[1] + dg.shape[1],) + st.shape[2:], np.float64)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            acc[:st.shape[1]] += np.asarray(st[a:b], np.float64).sum(axis=0)
            acc[st.shape[1]:] += np.asarray(dg[a:b], np.float64).sum(axis=0)
    return acc / n, n


def forcing_check(pack, years=(2015, 2049), frames=(0, 700, 1400)):
    """The largest |forcing(year 0) - forcing(year 1)| at the given frames, over all channels and points."""
    import h5py
    with h5py.File(year_file(pack, years[0]), "r") as f0, h5py.File(year_file(pack, years[1]), "r") as f1:
        diffs = [float(np.max(np.abs(np.asarray(f0["forcing"][k], np.float64) - np.asarray(f1["forcing"][k],
                                                                                         np.float64))))
                 for k in frames]
    return {"years": list(years), "frames": list(frames), "max_abs_diff": max(diffs), "per_frame": diffs}


def run_truth(out_dir, pack, chunk=20, workers=5):
    tdir = Path(out_dir) / "truth"
    tdir.mkdir(parents=True, exist_ok=True)
    out, meta_path = tdir / "truth_annual_2045_2049.npy", tdir / "truth_meta.json"
    if out.exists() and meta_path.exists():
        print("OVERFITTING_TRUTH_OK kept=%s" % out)
        return 0
    state, diag, _, lat = pack_layout(pack)
    files = [str(year_file(pack, y)) for y in TRUTH_YEARS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(year_mean, [(f, chunk) for f in files]))
    maps = np.stack([r[0] for r in res])
    if maps.shape[1] != len(state) + len(diag) or not np.isfinite(maps).all():
        raise ValueError("TRUTH_MAPS shape %s or not finite" % (maps.shape,))
    meta = {"years": list(TRUTH_YEARS), "n_frames": [int(r[1]) for r in res], "names": state + diag,
            "files": files, "forcing_check": forcing_check(pack)}
    np.save(str(out) + ".partial.npy", maps.astype(np.float32))
    os.replace(str(out) + ".partial.npy", out)
    json.dump(meta, open(meta_path, "w"), indent=1)
    print("OVERFITTING_TRUTH_OK years=%d-%d frames=%s forcing_max_diff=%g out=%s" % (
        TRUTH_YEARS[0], TRUTH_YEARS[-1], meta["n_frames"], meta["forcing_check"]["max_abs_diff"], out))
    return 0


def load_truth(out_dir, names):
    """L (E3SM's 2045-2049 mean map), the five yearly maps and the forcing check, for the given fields."""
    tdir = Path(out_dir) / "truth"
    meta = json.load(open(tdir / "truth_meta.json"))
    maps = np.load(tdir / "truth_annual_2045_2049.npy")
    idx = [meta["names"].index(c) for c in names]
    yearly = maps[:, idx].astype(np.float64)
    return yearly.mean(axis=0), yearly, meta


# ---------------------------------------------------------------------------------------------------------------------
# O1: training years against held-out years
# ---------------------------------------------------------------------------------------------------------------------

def gap_tag(model, year, frame):
    return "%s_%d_%04d" % (model, year, frame)


def score_forecast(job):
    """Errors of one 3-day forecast against E3SM at the pre-registered leads: (leads, fields)."""
    nc_path, h5_path, frame, names, state, diag, lat = job
    import h5py
    import netCDF4
    w = sty.swp.area_weights(lat)
    with netCDF4.Dataset(nc_path) as ds:
        ch = [str(c) for c in ds["channel"][:]]
        steps = list(np.asarray(ds["snapshot_step"][:]).astype(int))
        kinds = [str(k) for k in ds["snapshot_kind"][:]]
        order = [ch.index(c) for c in names]
        preds = {}
        for s in LEADS.values():
            if s not in steps or kinds[steps.index(s)] != "periodic":
                raise ValueError("SNAPSHOT %s: no periodic snapshot at step %d" % (nc_path, s))
            preds[s] = np.ma.filled(ds["snapshot"][steps.index(s)], np.nan)[order].astype(np.float64)
    s_idx = [state.index(c) for c in names if c in state]
    d_idx = [diag.index(c) for c in names if c in diag]
    pos_s = [i for i, c in enumerate(names) if c in state]
    pos_d = [i for i, c in enumerate(names) if c in diag]
    err = np.full((len(LEADS), len(names)), np.nan)
    with h5py.File(h5_path, "r") as f:
        for j, s in enumerate(LEADS.values()):
            truth = np.empty((len(names),) + preds[s].shape[1:], np.float64)
            truth[pos_s] = np.asarray(f["fields_state"][frame + s], np.float64)[s_idx]
            if pos_d:
                truth[pos_d] = np.asarray(f["fields_diagnostic"][frame + s], np.float64)[d_idx]
            err[j] = sty.swp.pattern_rmse(preds[s], truth, w)
    return err


def score_gap(gap_dir, model, names, pack, workers=8):
    """Errors of all of a model's forecasts: dict year -> (frames, leads, fields); cached in gap_scores_<model>.npz."""
    cache = Path(gap_dir) / ("gap_scores_%s.npz" % model)
    years = GAP_TRAIN + GAP_HELD
    if cache.exists():
        z = np.load(cache)
        return {y: z["y%d" % y] for y in years}
    state, diag, _, lat = pack_layout(pack)
    jobs, keys = [], []
    for y in years:
        for fr in GAP_FRAMES:
            nc = Path(gap_dir) / "nc" / ("member_%s.nc" % gap_tag(model, y, fr))
            if not nc.exists():
                raise FileNotFoundError("GAP_FORECAST_MISSING %s" % nc)
            jobs.append((str(nc), str(year_file(pack, y)), fr, names, state, diag, lat))
            keys.append(y)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        errs = list(ex.map(score_forecast, jobs))
    out = {y: np.stack([e for k, e in zip(keys, errs) if k == y]) for y in years}
    np.savez(cache, **{"y%d" % y: v for y, v in out.items()})
    return out


def ratio_median(held, train):
    """Median over fields of mean error (held) / mean error (train); inputs (starts, fields)."""
    return float(np.median(held.mean(axis=0) / train.mean(axis=0)))


def gap_stats(held, train, rng):
    """For each lead: the median ratio and its bootstrap 95% interval. held/train: (starts, leads, fields)."""
    out = {}
    for j, lead in enumerate(LEADS):
        h, t = held[:, j], train[:, j]
        med = ratio_median(h, t)
        boot = np.empty(N_BOOT)
        for b in range(N_BOOT):
            boot[b] = ratio_median(h[rng.integers(0, len(h), len(h))], t[rng.integers(0, len(t), len(t))])
        out[lead] = {"median_ratio": med, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "per_field": (h.mean(axis=0) / t.mean(axis=0)).tolist()}
    return out


def gap_verdict(st):
    if any(v["median_ratio"] >= GAP_OVERFIT and v["ci95"][0] > GAP_FLOOR for v in st.values()):
        return "OVERFIT"
    if all(v["median_ratio"] <= GAP_OK for v in st.values()):
        return "GENERALIZES"
    return "INCONCLUSIVE"


def o1(gap, rng):
    stack = lambda ys: np.concatenate([gap[y] for y in ys])  # noqa: E731
    held, train = stack(GAP_HELD), stack(GAP_TRAIN)
    st = gap_stats(held, train, rng)
    null = gap_stats(stack(GAP_NULL[1]), stack(GAP_NULL[0]), rng)
    return {"starts_held": int(len(held)), "starts_train": int(len(train)), "leads": st, "null": null,
            "train_error_median": {lead: float(np.median(train[:, j].mean(axis=0))) for j, lead in enumerate(LEADS)},
            "verdict": gap_verdict(st)}


# ---------------------------------------------------------------------------------------------------------------------
# O2 and O3: the 100-year runs against E3SM's held-out climate; O4's baselines
# ---------------------------------------------------------------------------------------------------------------------

def read_long_run(job):
    """One 100-year run: yearly error vs L and vs C, its 2045-2049 mean map and its 2046-2049 mean map."""
    path, ref_npy, lat, years = job
    ref = np.load(ref_npy)          # (2, fields, lat, lon): L, C
    w = sty.swp.area_weights(lat)
    a = np.load(path, mmap_mode="r")
    err = np.full((2, a.shape[0], a.shape[1]), np.nan)
    for y in range(a.shape[0]):
        mp = np.asarray(a[y], np.float64)
        if np.isfinite(mp).all():
            err[0, y] = sty.swp.pattern_rmse(mp, ref[0], w)
            err[1, y] = sty.swp.pattern_rmse(mp, ref[1], w)
    yrs = np.asarray(years)
    held = (yrs >= HELD_YEARS[0]) & (yrs <= HELD_YEARS[1])
    sst = (yrs >= SST_YEARS[0]) & (yrs <= SST_YEARS[1])
    return err, np.asarray(a[held], np.float64).mean(axis=0), np.asarray(a[sst], np.float64).mean(axis=0)


def annual_files(test_dir):
    res = json.load(open(Path(test_dir) / "results.json"))
    files = sorted((Path(test_dir) / "annual").glob("annual_%s??.npy" % res["arm"]))
    if not files:
        raise ValueError("NO_ANNUAL_FILES %s" % test_dir)
    return res, files


def load_long(test_dir, L, C, lat):
    res, files = annual_files(test_dir)
    names, years = list(res["channels"]), list(res["years"])
    with tempfile.TemporaryDirectory() as tmp:
        ref_npy = os.path.join(tmp, "ref.npy")
        np.save(ref_npy, np.stack([L, C]))
        with ProcessPoolExecutor(max_workers=len(files)) as ex:
            out = list(ex.map(read_long_run, [(str(f), ref_npy, lat, years) for f in files]))
    return {"names": names, "years": np.asarray(years), "err_L": np.stack([o[0][0] for o in out]),
            "err_C": np.stack([o[0][1] for o in out]), "held_mean": np.stack([o[1] for o in out]),
            "sst_base": np.stack([o[2] for o in out]), "runs": [f.stem for f in files]}


def o2(long, L, C, yearly, w):
    M = long["held_mean"]                                                   # (runs, fields, lat, lon)
    e_held = np.median(np.stack([sty.swp.pattern_rmse(m, L, w) for m in M]), axis=0)
    e_train = np.median(np.stack([sty.swp.pattern_rmse(m, C, w) for m in M]), axis=0)
    d = sty.swp.pattern_rmse(L, C, w)
    n = np.sqrt((yearly.var(axis=0, ddof=1) / len(yearly)).mean(axis=-1) @ w)
    ok = d > 0
    r_train_d = float(np.median(e_train[ok] / d[ok]))
    r_held_train = float(np.median(e_held / e_train))
    verdict = ("PINNED" if r_train_d < PINNED_RATIO else "GENERALIZES" if r_held_train <= HELD_OK else "INCONCLUSIVE")
    return {"e_held": e_held.tolist(), "e_train": e_train.tolist(), "d": d.tolist(), "n": n.tolist(),
            "median_train_over_d": r_train_d, "median_held_over_train": r_held_train,
            "fields_d_mostly_noise": int(np.sum(d ** 2 < 2 * n ** 2)), "verdict": verdict}


def o3(long):
    yrs, names = long["years"], long["names"]
    drift = yrs >= ls.BASE[0]
    base = (yrs >= ls.BASE[0]) & (yrs <= ls.BASE[1])
    rows = []
    for i in range(len(names)):
        e = long["err_L"][:, :, i]
        rel = ls.run_slopes(e, yrs, drift) / np.nanmean(e[:, base], axis=1) * 100.0 * 100.0
        rows.append(ls.across_runs(rel))
    ls.classify(rows, ls.DELTA_ERR)
    counts = {k: sum(r["cls"] == k for r in rows) for k in ("STABLE", "DRIFTING UP", "DRIFTING DOWN", "INCONCLUSIVE")}
    drifting = [names[i] for i, r in enumerate(rows) if r["cls"].startswith("DRIFTING")]
    levels = {}
    for h in (30, 60, 75, 100):
        sel = (yrs >= 2044 + h - 9) & (yrs <= 2044 + h)
        if sel.sum() == 10:
            eL = np.nanmedian(np.nanmean(long["err_L"][:, sel], axis=1), axis=0)
            eC = np.nanmedian(np.nanmean(long["err_C"][:, sel], axis=1), axis=0)
            levels[str(h)] = float(np.median(eL / eC))
    return {"rows": rows, "counts": counts, "drifting": drifting, "level_L_over_C": levels,
            "verdict": "ROBUST" if not drifting else "CHANGED"}


# ---------------------------------------------------------------------------------------------------------------------
# O4: the response to a warmer and a cooler ocean
# ---------------------------------------------------------------------------------------------------------------------

def sst_mean_maps(test_dir):
    """Each run's 2046-2049 mean map of a short SST-changed test, and the number of runs that finished."""
    res, files = annual_files(test_dir)
    yrs = np.asarray(res["years"])
    sel = (yrs >= SST_YEARS[0]) & (yrs <= SST_YEARS[1])
    maps = np.stack([np.asarray(np.load(f, mmap_mode="r")[sel], np.float64).mean(axis=0) for f in files])
    return maps, list(res["channels"]), int(res["R1_survival"]["complete"]), len(files)


def response(pert, base, names, lat, land):
    """Per-run responses (pert - base) of the pre-registered quantities, and their summaries across runs."""
    w = sty.swp.area_weights(lat)
    i = {c: names.index(c) for c in ("TREFHT", "TMQ", "PRECT", "T_l10", "T_l17")}
    d = pert - base
    per = {"TREFHT": global_mean(d[:, i["TREFHT"]], w),
           "TMQ": 100.0 * global_mean(d[:, i["TMQ"]], w) / global_mean(base[:, i["TMQ"]], w),
           "PRECT": 100.0 * global_mean(d[:, i["PRECT"]], w) / global_mean(base[:, i["PRECT"]], w),
           "T_l10_tropics": tropics_mean(d[:, i["T_l10"]], lat), "T_l17_tropics": tropics_mean(d[:, i["T_l17"]], lat)}
    lw = land.mean(axis=-1) * w
    ow = (1.0 - land).mean(axis=-1) * w
    per["TREFHT_land"] = (d[:, i["TREFHT"]] * land).mean(axis=-1) @ w / lw.sum()
    per["TREFHT_ocean"] = (d[:, i["TREFHT"]] * (1.0 - land)).mean(axis=-1) @ w / ow.sum()
    summ = {k: ls.across_runs(v) for k, v in per.items()}
    amp = float(np.mean(per["T_l10_tropics"]) / np.mean(per["T_l17_tropics"])) if np.mean(
        per["T_l17_tropics"]) != 0 else None
    return {"per_run": {k: [float(x) for x in v] for k, v in per.items()}, "summary": summ, "amp": amp,
            "global_mean_change_by_field": {c: float(np.mean(global_mean(d[:, k], w))) for k, c in enumerate(names)}}


def sst_verdict(offset, r, plus=None):
    t = r["summary"]["TREFHT"]["mean"]
    if offset > 0:
        if t < PINNED_K:
            return "PINNED"
        ok = (EXPECT["TREFHT"][0] <= t <= EXPECT["TREFHT"][1]
              and EXPECT["TMQ"][0] <= r["summary"]["TMQ"]["mean"] <= EXPECT["TMQ"][1]
              and EXPECT["PRECT"][0] <= r["summary"]["PRECT"]["mean"] <= EXPECT["PRECT"][1]
              and r["amp"] is not None and r["amp"] > EXPECT["AMP"])
        return "RESPONDS" if ok else "UNPHYSICAL"
    if abs(t) < PINNED_K:
        return "PINNED"
    if plus is None or plus == 0:
        return "ASYMMETRIC"
    q = -t / plus
    return "SYMMETRIC" if SYM[0] <= q <= SYM[1] else "ASYMMETRIC"


# ---------------------------------------------------------------------------------------------------------------------
# Figures, table, summary
# ---------------------------------------------------------------------------------------------------------------------

def figures(out, res, names):
    plt = ls._plt()
    # O1: the gap ratio against lead
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = np.arange(len(LEADS))
    for k, (m, r) in enumerate(res["O1"].items()):
        med = [r["leads"][l]["median_ratio"] for l in LEADS]
        lo = [r["leads"][l]["ci95"][0] for l in LEADS]
        hi = [r["leads"][l]["ci95"][1] for l in LEADS]
        ax.errorbar(xs + 0.08 * k, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], marker="o", capsize=4,
                    label="%s: held-out / training" % res["label"][m])
        nm = [r["null"][l]["median_ratio"] for l in LEADS]
        ax.plot(xs + 0.08 * k, nm, ls=":", marker="x", color="grey", label="%s: training / training (null)"
                % res["label"][m] if k == 0 else None)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.95, GAP_OK, color="#9a9893", alpha=0.25)
    ax.axhline(GAP_OVERFIT, color="#e34948", ls="--", lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(list(LEADS))
    ax.set_ylabel("forecast error, median over 99 fields (ratio)")
    ax.set_title("Training years against held-out years")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "overfitting_gap.png", dpi=130)
    plt.close(fig)
    # O4: the response to the ocean change
    arms = list(res["O4"])
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (key, unit, lo_hi) in zip(axs, (("TREFHT", "K", EXPECT["TREFHT"]), ("TMQ", "%", EXPECT["TMQ"]),
                                            ("PRECT", "%", EXPECT["PRECT"]), ("AMP", "ratio", (EXPECT["AMP"], None)))):
        vals, errs = [], []
        for a in arms:
            r = res["O4"][a]
            if key == "AMP":
                vals.append(r["amp"] if r["amp"] is not None else np.nan)
                errs.append(0.0)
            else:
                s = r["summary"][key]
                vals.append(s["mean"])
                errs.append(s["ci95"][1] - s["mean"] if s["ci95"] else 0.0)
        ax.bar(range(len(arms)), vals, yerr=errs, color=["#e34948" if res["O4"][a]["offset"] > 0 else "#2a78d6"
                                                         for a in arms], capsize=4)
        if lo_hi[1] is not None:
            ax.axhspan(lo_hi[0], lo_hi[1], color="#9a9893", alpha=0.3)
            ax.axhspan(-lo_hi[1], -lo_hi[0], color="#9a9893", alpha=0.15)
        else:
            ax.axhline(lo_hi[0], color="#9a9893", ls="--")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([res["O4"][a]["short"] for a in arms], fontsize=7)
        ax.set_title({"TREFHT": "2-m temperature (K)", "TMQ": "column water vapour (%)",
                      "PRECT": "precipitation (%)", "AMP": "tropical warming, level 10 / level 17"}[key], fontsize=9)
    fig.suptitle("Response to the ocean changed by ±2 K (grey: expected range for +2 K)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(Path(out) / "overfitting_ocean_response.png", dpi=130)
    plt.close(fig)
    # O2: how far each field sits from the training climate, against E3SM's own 5-year difference
    fig, ax = plt.subplots(figsize=(13, 3.8))
    for m, r in res["O2"].items():
        ratio = np.asarray(r["e_train"]) / np.asarray(r["d"])
        ax.plot(range(len(names)), ratio, marker="o", ms=3, lw=0.6, label=res["label"][m])
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhline(PINNED_RATIO, color="#e34948", ls="--", lw=1, label="pinned below this")
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=5)
    ax.set_ylabel("model–training climate distance /\nE3SM's own held-out distance")
    ax.set_title("The climate in the held-out years, 2045–2049")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "overfitting_heldout_climate.png", dpi=130)
    plt.close(fig)


def write_csv(path, res, names):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "field", "gap_ratio_6h", "gap_ratio_24h", "gap_ratio_72h", "error_vs_heldout",
                     "error_vs_training", "e3sm_heldout_vs_training", "e3sm_5yr_noise", "drift_vs_heldout_mean",
                     "drift_vs_heldout_ci95_lo", "drift_vs_heldout_ci95_hi", "drift_vs_heldout_class"])
        for m in res["O2"]:
            g, c2, c3 = res["O1"][m]["leads"], res["O2"][m], res["O3"][m]["rows"]
            for i, c in enumerate(names):
                r3 = c3[i]
                wr.writerow([m, c] + ["%.4f" % g[l]["per_field"][i] for l in LEADS]
                            + ["%.5g" % c2[k][i] for k in ("e_held", "e_train", "d", "n")]
                            + ["" if r3["mean"] is None else "%.2f" % r3["mean"],
                               "" if r3["ci95"] is None else "%.2f" % r3["ci95"][0],
                               "" if r3["ci95"] is None else "%.2f" % r3["ci95"][1], r3["cls"]])


def write_summary(path, res):
    L = ["# Overfitting tests (pre-registered: PREREG.md)", ""]
    fc = res["O0"]
    L.append("O0 forcing: largest |forcing(2015) - forcing(2049)| = %g" % fc["max_abs_diff"])
    for m in res["O1"]:
        g = res["O1"][m]
        L.append("O1 %s: %s; " % (m, g["verdict"]) + "; ".join(
            "%s %.3f [%.3f, %.3f] (null %.3f)" % (l, g["leads"][l]["median_ratio"], g["leads"][l]["ci95"][0],
                                                  g["leads"][l]["ci95"][1], g["null"][l]["median_ratio"])
            for l in LEADS))
    for m in res["O2"]:
        r = res["O2"][m]
        L.append("O2 %s: %s; median error-vs-training / E3SM difference %.2f; held-out / training %.3f"
                 % (m, r["verdict"], r["median_train_over_d"], r["median_held_over_train"]))
    for m in res["O3"]:
        r = res["O3"][m]
        L.append("O3 %s: %s; %s; level L/C %s" % (m, r["verdict"], r["counts"], r["level_L_over_C"]))
    for a, r in res["O4"].items():
        s = r["summary"]
        L.append("O4 %s (%+g K, %d/%d runs): %s; TREFHT %+.2f K, TMQ %+.1f%%, PRECT %+.1f%%, amp %s" % (
            a, r["offset"], r["complete"], r["n_runs"], r["verdict"], s["TREFHT"]["mean"], s["TMQ"]["mean"],
            s["PRECT"]["mean"], "%.2f" % r["amp"] if r["amp"] is not None else "n/a"))
    open(path, "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# --analyse
# ---------------------------------------------------------------------------------------------------------------------

LABEL = {"december": "December model", "sd": "four surface variables hidden"}


def run_analyse(out_dir, gap_dir, models, ssts, pack):
    out_dir = Path(out_dir)
    state, diag, forc, lat = pack_layout(pack)
    w = sty.swp.area_weights(lat)
    rng = np.random.default_rng(SEED)
    res = {"label": {m: LABEL.get(m, m) for m in models}, "O1": {}, "O2": {}, "O3": {}, "O4": {}}
    longs, names = {}, None
    for m, d in models.items():
        r0, _ = annual_files(d)
        nm = list(r0["channels"])
        if names is None:
            names = nm
        elif nm != names:
            raise ValueError("FIELDS %s differs from the first model" % m)
        L, yearly, meta = load_truth(out_dir, names)
        C = sty.climate(names, pack)
        res["O0"] = meta["forcing_check"]
        longs[m] = load_long(d, L, C, lat)
        res["O1"][m] = o1(score_gap(gap_dir, m, names, pack), rng)
        res["O2"][m] = o2(longs[m], L, C, yearly, w)
        res["O3"][m] = o3(longs[m])
    tm = np.load(Path(pack) / "stats" / "forcing_time_means.npy")[0]
    land = (tm[forc.index("lsm")] > 0.5).astype(np.float64)
    plus = {}
    for a, (d, m, off) in ssts.items():
        maps, nm, complete, n_runs = sst_mean_maps(d)
        if nm != names:
            raise ValueError("FIELDS %s differs from the models" % a)
        base = longs[m]["sst_base"]
        if len(maps) != len(base):
            raise ValueError("RUNS %s: %d runs, baseline %d" % (a, len(maps), len(base)))
        r = response(maps, base, names, lat, land)
        r.update(offset=off, model=m, complete=complete, n_runs=n_runs, dir=str(d),
                 short="%s %+g K" % ("SD" if m == "sd" else "Dec", off))
        if off > 0:
            plus[m] = r["summary"]["TREFHT"]["mean"]
        res["O4"][a] = r
    for a, r in res["O4"].items():
        r["verdict"] = sst_verdict(r["offset"], r, plus.get(r["model"]))
    res["names"] = names
    res["rules"] = {"gap": [GAP_OVERFIT, GAP_FLOOR, GAP_OK], "pinned_ratio": PINNED_RATIO, "held_ok": HELD_OK,
                    "expect_plus2": EXPECT, "pinned_k": PINNED_K, "symmetric": SYM, "leads": LEADS,
                    "gap_years": {"train": GAP_TRAIN, "held": GAP_HELD, "null": GAP_NULL}, "frames": GAP_FRAMES}
    json.dump(res, open(out_dir / "overfitting.json", "w"), indent=1, default=float)
    write_csv(out_dir / "overfitting_by_field.csv", res, names)
    write_summary(out_dir / "summary.md", res)
    figures(out_dir, res, names)
    print(open(out_dir / "summary.md").read().strip())
    tok = " ".join(["O1_%s=%s" % (m, res["O1"][m]["verdict"]) for m in models]
                   + ["O2_%s=%s" % (m, res["O2"][m]["verdict"]) for m in models]
                   + ["O3_%s=%s" % (m, res["O3"][m]["verdict"]) for m in models]
                   + ["O4_%s=%s" % (a, r["verdict"]) for a, r in res["O4"].items()])
    print("OVERFITTING_OK %s" % tok)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# --score-gap and --sweep: the same tests across checkpoints (overfitting_sweep_2026-12-17/PREREG.md)
# ---------------------------------------------------------------------------------------------------------------------

SWEEP_O1 = tuple(range(4, 41, 4))          # O1 epochs; the checkpoint of epoch e is ckpt_mp0_v(e-1)
SWEEP_O4 = (8, 24, 32)                     # O4 epochs; epoch 40 comes from the 2026-12-16 tests
SWEEP_MODELS = {"december": ("dec", "december_100yr", "overfit_dec_sst_p2"),
                "sd": ("sd", "sd_seed1_e40_100yr", "overfit_sd_sst_p2")}   # short name, epoch-40 control and +2 K
LR_RESTART = 24


def sweep_label(model, epoch):
    return "%s_v%02d" % (model, epoch - 1)


def spearman(x, y):
    rank = lambda a: np.argsort(np.argsort(np.asarray(a, np.float64)))  # noqa: E731
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def run_score_gap(gap_dir, label, run_dir, pack):
    """Scores one checkpoint's 48 forecasts into gap_scores_<label>.npz, so the forecast files can be deleted."""
    names = list(json.load(open(Path(run_dir) / "config.json"))["channel_names"])
    g = score_gap(gap_dir, label, names, pack)
    print("GAP_SCORED label=%s starts=%d" % (label, sum(len(v) for v in g.values())))
    return 0


def load_gap(gap_dir, label):
    z = np.load(Path(gap_dir) / ("gap_scores_%s.npz" % label))
    return {y: z["y%d" % y] for y in GAP_TRAIN + GAP_HELD}


def sweep_figure(out, res):
    plt = ls._plt()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axs[0]
    for k, m in enumerate(SWEEP_MODELS):
        for lead, ls_ in (("72 h", "-"), ("24 h", "--")):
            med = [res["O1"][m][str(e)]["leads"][lead]["median_ratio"] for e in SWEEP_O1]
            lo = [res["O1"][m][str(e)]["leads"][lead]["ci95"][0] for e in SWEEP_O1]
            hi = [res["O1"][m][str(e)]["leads"][lead]["ci95"][1] for e in SWEEP_O1]
            x = np.asarray(SWEEP_O1) + 0.3 * k
            ax.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], ls=ls_, marker="o", ms=4,
                        capsize=3, color="C%d" % k, label="%s, %s" % (LABEL[m], lead))
    nul = [res["O1"]["december"][str(e)]["null"]["72 h"]["median_ratio"] for e in SWEEP_O1]
    ax.plot(SWEEP_O1, nul, ls=":", marker="x", color="grey", label="training / training, 72 h (December)")
    ax.axhspan(0.95, GAP_OK, color="#9a9893", alpha=0.25)
    ax.axhline(GAP_OVERFIT, color="#e34948", ls="--", lw=1)
    ax.axvline(LR_RESTART, color="k", lw=0.6, ls=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel("forecast error, held-out / training\n(median over 99 fields)")
    ax.set_title("Training years against held-out years, by checkpoint")
    ax.legend(fontsize=7)
    ax = axs[1]
    for k, m in enumerate(SWEEP_MODELS):
        eps = sorted(int(e) for e in res["O4"][m])
        s = [res["O4"][m][str(e)]["summary"]["TREFHT"] for e in eps]
        mean = [v["mean"] for v in s]
        err = [v["ci95"][1] - v["mean"] for v in s]
        ax.errorbar(np.asarray(eps) + 0.3 * k, mean, yerr=err, marker="o", capsize=3, color="C%d" % k, label=LABEL[m])
    ax.axhspan(EXPECT["TREFHT"][0], EXPECT["TREFHT"][1], color="#9a9893", alpha=0.3, label="expected for +2 K")
    ax.axhline(PINNED_K, color="#e34948", ls="--", lw=1, label="pinned below this")
    ax.axvline(LR_RESTART, color="k", lw=0.6, ls=":")
    ax.set_xlabel("epoch")
    ax.set_ylabel("2-m temperature change (K)")
    ax.set_title("Response to a 2 K warmer ocean, by checkpoint")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "overfitting_sweep.png", dpi=130)
    plt.close(fig)


def run_sweep(out_dir, gap_dir, tests_dir, pack):
    out_dir, tests_dir = Path(out_dir), Path(tests_dir)
    _, _, forc, lat = pack_layout(pack)
    tm = np.load(Path(pack) / "stats" / "forcing_time_means.npy")[0]
    land = (tm[forc.index("lsm")] > 0.5).astype(np.float64)
    rng = np.random.default_rng(SEED)
    prev = json.load(open(tests_dir / "overfitting_2026-12-16" / "overfitting.json"))
    res = {"label": LABEL, "O1": {}, "O1_summary": {}, "O4": {}, "repro_e40": {}}
    for m, (short, base100, p2_40) in SWEEP_MODELS.items():
        res["O1"][m] = {str(e): o1(load_gap(gap_dir, sweep_label(m, e)), rng) for e in SWEEP_O1}
        r72 = [res["O1"][m][str(e)]["leads"]["72 h"]["median_ratio"] for e in SWEEP_O1]
        cls = [res["O1"][m][str(e)]["verdict"] for e in SWEEP_O1]
        res["O1_summary"][m] = {"spearman_72h_vs_epoch": spearman(SWEEP_O1, r72),
                                "earliest_overfit": next((e for e, c in zip(SWEEP_O1, cls) if c == "OVERFIT"), None),
                                "all_overfit": all(c == "OVERFIT" for c in cls),
                                "not_overfit": [e for e, c in zip(SWEEP_O1, cls) if c != "OVERFIT"]}
        res["repro_e40"][m] = {l: [prev["O1"][m]["leads"][l]["median_ratio"],
                                   res["O1"][m]["40"]["leads"][l]["median_ratio"]] for l in LEADS}
        res["O4"][m] = {}
        for e in SWEEP_O4 + (40,):
            if e == 40:
                pert, ctrl = tests_dir / p2_40, tests_dir / base100
            else:
                pert = tests_dir / ("overfit_sweep_%s_e%02d_sst_p2" % (short, e))
                ctrl = tests_dir / ("overfit_sweep_%s_e%02d_ctrl" % (short, e))
            mp, names, cp, n = sst_mean_maps(pert)
            mc, names_c, cc, _ = sst_mean_maps(ctrl)
            if names != names_c or len(mp) != len(mc):
                raise ValueError("SWEEP_PAIR %s / %s do not match" % (pert, ctrl))
            r = response(mp, mc, names, lat, land)
            r.pop("global_mean_change_by_field")
            r.update(verdict=sst_verdict(2, r), complete=cp, control_complete=cc, n_runs=n, pert=str(pert),
                     control=str(ctrl))
            res["O4"][m][str(e)] = r
    for m in res["O1"]:
        for e in res["O1"][m].values():
            for v in e["leads"].values():
                v.pop("per_field", None)
            for v in e["null"].values():
                v.pop("per_field", None)
    json.dump(res, open(out_dir / "sweep.json", "w"), indent=1, default=float)
    with open(out_dir / "sweep_by_checkpoint.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "epoch", "ratio_6h", "ratio_24h", "ratio_72h", "ratio_72h_ci95_lo", "ratio_72h_ci95_hi",
                     "O1_class", "trefht_plus2k", "tmq_plus2k_pct", "prect_plus2k_pct", "amp_plus2k", "O4_class"])
        for m in SWEEP_MODELS:
            for e in sorted(set(SWEEP_O1) | set(SWEEP_O4)):
                g = res["O1"][m].get(str(e))
                s = res["O4"][m].get(str(e))
                wr.writerow([m, e] + (["%.4f" % g["leads"][l]["median_ratio"] for l in LEADS]
                                      + ["%.4f" % x for x in g["leads"]["72 h"]["ci95"]] + [g["verdict"]]
                                      if g else [""] * 6)
                            + (["%.3f" % s["summary"]["TREFHT"]["mean"], "%.2f" % s["summary"]["TMQ"]["mean"],
                                "%.2f" % s["summary"]["PRECT"]["mean"], "%.3f" % s["amp"], s["verdict"]]
                               if s else [""] * 5))
    sweep_figure(out_dir, res)
    lines = []
    for m in SWEEP_MODELS:
        su = res["O1_summary"][m]
        lines.append("SWEEP O1 %s: %s; 72 h ratio by epoch %s; spearman %.2f; earliest OVERFIT %s; not OVERFIT %s" % (
            m, "ALL_OVERFIT" if su["all_overfit"] else "MIXED",
            " ".join("%d:%.3f" % (e, res["O1"][m][str(e)]["leads"]["72 h"]["median_ratio"]) for e in SWEEP_O1),
            su["spearman_72h_vs_epoch"], su["earliest_overfit"], su["not_overfit"]))
        lines.append("SWEEP O4 %s: %s" % (m, " ".join("%s:%+.2fK(%s)" % (e, r["summary"]["TREFHT"]["mean"], r["verdict"])
                                                      for e, r in res["O4"][m].items())))
        lines.append("SWEEP repro e40 %s: %s" % (m, " ".join("%s %.4f->%.4f" % (l, a, b)
                                                            for l, (a, b) in res["repro_e40"][m].items())))
    open(out_dir / "summary.md", "w").write("# Overfitting across checkpoints (PREREG.md)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("OVERFITTING_SWEEP_OK " + " ".join(
        "%s=%s" % (m, "ALL_OVERFIT" if res["O1_summary"][m]["all_overfit"] else "MIXED") for m in SWEEP_MODELS))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------------

def selftest():
    rng = np.random.default_rng(1)
    # O1: equal errors generalise; errors 30% larger on held-out starts overfit
    train = 1.0 + 0.05 * rng.standard_normal((32, 3, 99))
    held = 1.0 + 0.05 * rng.standard_normal((16, 3, 99))
    assert gap_verdict(gap_stats(held, train, np.random.default_rng(0))) == "GENERALIZES"
    assert gap_verdict(gap_stats(1.3 * held, train, np.random.default_rng(0))) == "OVERFIT"
    assert gap_verdict(gap_stats(1.07 * held, train, np.random.default_rng(0))) == "INCONCLUSIVE"
    # O2: a model on the training climate is pinned; one with a large bias generalises
    H, W = 6, 8
    lat = np.linspace(75, -75, H)
    w = sty.swp.area_weights(lat)
    C = rng.standard_normal((4, H, W))
    yearly = C + 0.3 + 0.2 * rng.standard_normal((5, 4, H, W))
    L = yearly.mean(axis=0)
    pinned = {"held_mean": np.stack([C + 0.01 * rng.standard_normal(C.shape) for _ in range(8)])}
    assert o2(pinned, L, C, yearly, w)["verdict"] == "PINNED"
    biased = {"held_mean": np.stack([C + 2.0 + 0.1 * rng.standard_normal(C.shape) for _ in range(8)])}
    assert o2(biased, L, C, yearly, w)["verdict"] == "GENERALIZES"
    # O4: a physical response, a pinned one, and the symmetry rule
    names = ["TREFHT", "TMQ", "PRECT", "T_l10", "T_l17"]
    base = np.ones((8, 5, H, W)) * np.array([288.0, 25.0, 3e-8, 230.0, 288.0])[None, :, None, None]
    land = np.zeros((H, W))
    land[:, :3] = 1.0
    noise = 1e-4 * base * rng.standard_normal(base.shape)          # small against each field's own size
    good = base + np.array([2.2, 3.5, 1.2e-9, 3.6, 2.0])[None, :, None, None] + noise
    r = response(good, base, names, lat, land)
    assert abs(r["summary"]["TREFHT"]["mean"] - 2.2) < 0.02 and abs(r["summary"]["TMQ"]["mean"] - 14.0) < 0.2
    assert abs(r["summary"]["PRECT"]["mean"] - 4.0) < 0.1 and abs(r["amp"] - 1.8) < 0.05
    assert sst_verdict(2, r) == "RESPONDS"
    flat = base + noise
    assert sst_verdict(2, response(flat, base, names, lat, land)) == "PINNED"
    cool = base - np.array([2.0, 3.0, 1e-9, 3.3, 1.9])[None, :, None, None]
    assert sst_verdict(-2, response(cool, base, names, lat, land), plus=2.2) == "SYMMETRIC"
    # O3: flat errors are robust
    yrs = np.arange(2045, 2145)
    long = {"years": yrs, "names": ["A", "B"], "err_L": 1.0 + 0.01 * rng.standard_normal((8, 100, 2)),
            "err_C": 1.0 + 0.01 * rng.standard_normal((8, 100, 2))}
    assert o3(long)["verdict"] == "ROBUST"
    long["err_L"][:, :, 1] += np.linspace(0, 1, 100)[None]
    assert o3(long)["drifting"] == ["B"]
    # Sweep helpers
    assert sweep_label("december", 4) == "december_v03" and sweep_label("sd", 40) == "sd_v39"
    assert abs(spearman([1, 2, 3, 4], [1, 3, 2, 5]) - 0.8) < 1e-9 and spearman([1, 2, 3], [3, 2, 1]) == -1.0
    # Readers: a tiny pack and a tiny forecast file
    import h5py
    import netCDF4
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp) / "pack"
        for s in SPLITS:
            (pack / s).mkdir(parents=True)
        (pack / "metadata").mkdir()
        st_names, dg_names = ["PS", "TREFHT", "SOILWATER_10CM"], ["PRECT"]
        json.dump({"coords": {"channel": st_names + dg_names, "channel_state": st_names, "channel_diagnostic":
                              dg_names, "channel_forcing": ["lsm", "sst"], "lat": lat.tolist()}},
                  open(pack / "metadata" / "data.json", "w"))
        T = 30
        st = rng.standard_normal((T, 3, H, W)).astype(np.float32)
        dg = rng.standard_normal((T, 1, H, W)).astype(np.float32)
        for y, split in ((2015, "train"), (2049, "test")):
            with h5py.File(pack / split / ("%d.h5" % y), "w") as f:
                f["fields_state"], f["fields_diagnostic"] = st, dg
                f["forcing"] = np.ones((1500, 2, H, W), np.float32)
        m, n = year_mean((str(pack / "test" / "2049.h5"), 7))
        assert n == T and np.allclose(m[:3], st.astype(np.float64).mean(0)) and np.allclose(m[3], dg[:, 0].mean(0))
        assert forcing_check(pack)["max_abs_diff"] == 0.0
        names2 = ["TREFHT", "PS", "PRECT"]
        nc = Path(tmp) / "f.nc"
        with netCDF4.Dataset(nc, "w") as ds:
            for dname, size in (("channel", 3), ("lat", H), ("lon", W), ("snapshot", None)):
                ds.createDimension(dname, size)
            v = ds.createVariable("channel", str, ("channel",))
            v[:] = np.array(names2, dtype=object)
            snap = ds.createVariable("snapshot", "f4", ("snapshot", "channel", "lat", "lon"))
            ds.createVariable("snapshot_step", "i4", ("snapshot",))
            ds.createVariable("snapshot_kind", str, ("snapshot",))
            for k in range(1, GAP_STEPS + 1):
                truth = np.stack([st[5 + k, 1], st[5 + k, 0], dg[5 + k, 0]])
                snap[k - 1] = truth + (1.0 if k == 4 else 0.0)
                ds["snapshot_step"][k - 1] = k
                ds["snapshot_kind"][k - 1] = "periodic"
        e = score_forecast((str(nc), str(pack / "test" / "2049.h5"), 5, names2, st_names, dg_names, lat))
        assert np.allclose(e[0], 0, atol=1e-6) and np.allclose(e[1], 1.0, atol=1e-5) and np.allclose(e[2], 0, atol=1e-6)
    print("OVERFITTING_SELFTEST_OK")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--truth", action="store_true")
    p.add_argument("--analyse", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--gap-dir", type=Path)
    p.add_argument("--model", action="append", default=[], help="LABEL=DIR of a scored 100-year test")
    p.add_argument("--sst", action="append", default=[], help="NAME=DIR:MODEL:OFFSET_K of a scored SST-changed test")
    p.add_argument("--pack", type=Path, default=sty.DEFAULT_PACK)
    p.add_argument("--score-gap", action="store_true", help="score one checkpoint's forecasts (--label, --run-dir)")
    p.add_argument("--label")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--sweep", action="store_true", help="the checkpoint sweep (--out-dir, --gap-dir, --tests-dir)")
    p.add_argument("--tests-dir", type=Path)
    a = p.parse_args(argv)
    try:
        if a.selftest:
            return selftest()
        if a.score_gap:
            return run_score_gap(a.gap_dir, a.label, a.run_dir, a.pack)
        if a.sweep:
            return run_sweep(a.out_dir, a.gap_dir, a.tests_dir, a.pack)
        if a.truth:
            return run_truth(a.out_dir, a.pack)
        if a.analyse:
            models = dict(s.split("=", 1) for s in a.model)
            ssts = {}
            for s in a.sst:
                name, rest = s.split("=", 1)
                d, m, off = rest.rsplit(":", 2)
                ssts[name] = (d, m, float(off))
            return run_analyse(a.out_dir, a.gap_dir, models, ssts, a.pack)
        p.error("choose --selftest, --truth or --analyse")
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find
        print("ERROR OVERFITTING %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300] if str(exc) else ""))
        raise
    return 1


if __name__ == "__main__":
    sys.exit(main())
