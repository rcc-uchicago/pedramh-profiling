#!/usr/bin/env python3
"""Scores a 30-year makani-SFNO test and compares it with another model, field by field.

This is the test every model in makani_sfno/docs/2026-12-14_experiments_overview/ went through. A model is run 8
times for 30 years (2045 to 2074), each run from a different start date. From 2050 on, the 2049 forcing repeats every
year. For each year of each run we average the maps, and measure how far that yearly map is from the 2015-2044
climate of the training data (an area-weighted root-mean-square difference). That gives one error per field per year,
and lower is better.

Two models are compared by pairing their runs start date by start date and comparing their errors over the final
decade, 2065-2074. A field counts as better or worse only if the 95% confidence interval of the change excludes zero.
The single summary number is the median change across all fields. A run is called unstable if any field drifts more
than three standard deviations away from the climate.

The arithmetic is copied from the scripts that produced every result in the overview (longroll_analyze.read_member,
longroll_compare.paired and member_E, all_experiments.summary), so the numbers here are the same numbers.

Usage (on a compute node, in the makani Python environment):
    python score_thirty_year.py --selftest
    python score_thirty_year.py --annual --rollout-dir DIR --name NAME --out-dir DIR [--delete-nc] [--last-year Y]
    python score_thirty_year.py --compare --test-dir DIR --reference-dir DIR --out-dir DIR

Outputs:
    --annual writes <out-dir>/annual/annual_<name>NN.npy (the yearly maps, one file per run) and
    <out-dir>/results.json, then prints THIRTY_YEAR_ANNUAL_OK.
    --compare writes <out-dir>/comparison.json, comparison_by_field.csv, summary.md and two figures, then prints
    THIRTY_YEAR_COMPARE_OK.
    Any failure prints one line starting with ERROR.
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One thread per process: the scoring runs eight processes at once, and the login nodes cap the number of threads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent                     # makani_sfno/thirty_year_test/
sys.path.insert(0, str(HERE.parent / "polaris"))           # for score_window_protocol, which holds the area weights
import score_window_protocol as swp  # noqa: E402

# The December model's training data; its statistics define the 2015-2044 climate the errors are measured against.
DEFAULT_PACK = Path("/eagle/projects/lighthouse-uchicago/members/mehta5/data/e3sm_makani_alldata_production")
N_RUNS = 8                                  # runs per test, one per start date
FRAMES_PER_YEAR = 1460                      # 6-hourly frames in a 365-day year
YEARS = tuple(range(2045, 2075))            # the scored years; --last-year extends them for longer simulations
FINAL_DECADE = (2065, 2074)                 # the span every verdict is based on
FIRST_YEARS = (2045, 2049)                  # the span when the forcing is still real, reported for information
MIN_RUNS = 4                                # fewer complete runs than this and no confidence interval is given
REPRO_TOL = 1e-3                            # how closely recomputed errors must match a results.json
T975 = {3: 3.182446305284263, 4: 2.776445105197799, 5: 2.570581835636314, 6: 2.446911851144969,
        7: 2.364624251592785}               # two-sided 95% t quantiles, by degrees of freedom
# Display units for the fields whose native units read badly (the same as every earlier results.json).
UNIT = {"PRECT": (86400.0 * 1000.0, "mm/day"), "PS": (0.01, "hPa"), "TREFHT": (1.0, "K"), "T_l17": (1.0, "K"),
        "U_l17": (1.0, "m/s"), "Z3_l12": (1.0, "m"), "TMQ": (1.0, "kg/m2")}
KEY_FIELDS = ("PS", "TREFHT", "PRECT", "T_l17", "U_l17", "Z3_l12")   # the fields drawn year by year
SURFACE_NAMES = {"PS": "surface pressure", "PSL": "sea-level pressure", "TREFHT": "2-m temperature",
                 "RHREFHT": "2-m relative humidity", "U10": "10-m wind speed", "TMQ": "column water vapour",
                 "FSNT": "net solar flux at model top", "FSNTOA": "net solar flux at top of atmosphere",
                 "PRECT": "precipitation", "SOILWATER_10CM": "soil water, top 10 cm",
                 "TSOI_10CM": "soil temperature, top 10 cm"}
LEVEL_NAMES = {"T": "temperature", "U": "east-west wind", "V": "north-south wind", "RELHUM": "relative humidity",
               "Z3": "height"}


def set_last_year(last_year):
    """Scores the years 2045 to last_year instead of 2045 to 2074, for simulations longer or shorter than 30 years.

    --annual then writes one yearly map per year up to last_year. --compare stays on 2045-2074, the span its verdicts
    and stored references use; horizons.py compares longer simulations. The short forcing-response runs of
    overfitting.py end in 2049.

    Args:
        last_year: The last simulated year, 2045 or later.
    """
    global YEARS
    if last_year < 2045:
        raise ValueError("LAST_YEAR %d is before 2045" % last_year)
    YEARS = tuple(range(2045, last_year + 1))


def field_name(code):
    """Returns a readable name for a field code.

    Args:
        code: A field code such as "PS" or "T_l17".

    Returns:
        A name such as "surface pressure" or "temperature, level 17 (next to the ground)".
    """
    if code in SURFACE_NAMES:
        return SURFACE_NAMES[code]
    var, _, level = code.rpartition("_l")
    if var in LEVEL_NAMES and level.isdigit():
        where = {0: " (model top)", 17: " (next to the ground)"}.get(int(level), "")
        return "%s, level %d%s" % (LEVEL_NAMES[var], int(level), where)
    return code


# ---------------------------------------------------------------------------------------------------------------------
# Statistics (copied from longroll_analyze.py and longroll_compare.py)
# ---------------------------------------------------------------------------------------------------------------------

def mean_ci(values):
    """Returns the mean and the two-sided 95% t interval across runs.

    Args:
        values: One number per run; non-finite values (runs that did not finish the span) are left out.

    Returns:
        A tuple (number of runs used, mean, [low, high]). The mean and interval are None when fewer than MIN_RUNS
        values are finite.
    """
    s = np.asarray([v for v in values if np.isfinite(v)], np.float64)
    if s.size < MIN_RUNS:
        return int(s.size), None, None
    m = float(s.mean())
    half = T975[s.size - 1] * float(s.std(ddof=1)) / np.sqrt(s.size)
    return int(s.size), m, [m - half, m + half]


def paired(err_test, err_ref, years_selected):
    """Compares one field between two models, pairing their runs start date by start date.

    Args:
        err_test: The test model's errors, shape (runs, years).
        err_ref: The reference model's errors, same shape and run order.
        years_selected: Boolean mask over YEARS for the span compared.

    Returns:
        A dict with the number of pairs, the mean relative change (test / reference - 1), its 95% interval, the
        verdict (LOWER = better, HIGHER = worse, NS = no clear change, INSUFFICIENT = too few complete runs), and
        the median error level of each model over the span.
    """
    def level(err):
        return np.array([np.mean(err[m, years_selected]) if np.isfinite(err[m, years_selected]).all() else np.nan
                         for m in range(err.shape[0])])
    lt, lr = level(err_test), level(err_ref)
    n, mean, ci = mean_ci(lt / lr - 1.0)
    if ci is None:
        cls = "INSUFFICIENT"
    elif ci[1] < 0:
        cls = "LOWER"
    elif ci[0] > 0:
        cls = "HIGHER"
    else:
        cls = "NS"
    return {"n": n, "mean": mean, "ci": ci, "cls": cls, "level_test_median": float(np.nanmedian(lt)),
            "level_ref_median": float(np.nanmedian(lr))}


# ---------------------------------------------------------------------------------------------------------------------
# The climate the errors are measured against
# ---------------------------------------------------------------------------------------------------------------------

def latitudes(pack):
    """Returns the training data's latitudes, which set the area weights.

    Args:
        pack: The training-data directory.

    Returns:
        A float64 array of latitudes in degrees, north to south.
    """
    meta = json.load(open(Path(pack) / "metadata" / "data.json"))
    return np.asarray(meta["coords"]["lat"], np.float64)


def climate(names, pack):
    """Returns the 2015-2044 climate of the training data for the given fields.

    Args:
        names: Field codes, in the order wanted.
        pack: The training-data directory; its stats/time_means.npy holds the climate.

    Returns:
        An array of shape (fields, lat, lon), float64.
    """
    meta = json.load(open(Path(pack) / "metadata" / "data.json"))
    pack_names = list(meta["coords"]["channel"])
    missing = [n for n in names if n not in pack_names]
    if missing:
        raise ValueError("FIELDS_NOT_IN_PACK %s" % missing[:5])
    means = np.load(Path(pack) / "stats" / "time_means.npy")[0]
    return means[[pack_names.index(n) for n in names]].astype(np.float64)


# ---------------------------------------------------------------------------------------------------------------------
# --annual: simulations to yearly maps (read_member is copied from longroll_analyze.py, reduced to what is used here)
# ---------------------------------------------------------------------------------------------------------------------

def read_run(job):
    """Turns one run's NetCDF file into yearly mean maps and yearly errors.

    The simulation writes monthly means with a count of 6-hourly steps per month. A yearly mean is the
    count-weighted mean of that year's months, which is exactly the mean over every step of the year.

    Args:
        job: A tuple (NetCDF path, output .npy path, climate .npy path, latitudes).

    Returns:
        A dict with the run's file name, field names, steps per year, yearly errors (years, fields), the steps at
        which each field first passed 3 and 10 standard deviations, how long it survived if it stopped early, and
        its status attributes.
    """
    path, out_npy, clim_npy, lat = job
    import netCDF4
    clim = np.load(clim_npy)
    w = swp.area_weights(lat)
    y_index = {y: j for j, y in enumerate(YEARS)}
    with netCDF4.Dataset(path) as ds:
        names = [str(c) for c in ds["channel"][:]]
        month_year = np.asarray(ds["month_year"][:]).astype(np.int64)
        count = np.asarray(ds["month_count"][:], dtype=np.float64)
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
        first_bad = np.asarray(ds["first_bad_step"][:]).astype(np.int64)
        valid_year = np.asarray(ds["valid_year"][:]).astype(np.int64)
        valid_frame = np.asarray(ds["valid_frame"][:]).astype(np.int64)
        n_ch, H, W = len(names), ds.dimensions["lat"].size, ds.dimensions["lon"].size
        if clim.shape != (n_ch, H, W):
            raise ValueError("CLIMATE_SHAPE %s vs (%d, %d, %d)" % (clim.shape, n_ch, H, W))
        partial = out_npy + ".partial"
        annual = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(YEARS), n_ch, H, W))
        n_year = np.zeros(len(YEARS), np.int64)
        err = np.full((len(YEARS), n_ch), np.nan)
        state = {"year": None, "acc": None, "sel": []}

        def close_year():
            y = state["year"]
            if y is None or y not in y_index:
                return
            n = count[np.asarray(state["sel"], np.int64)].sum()
            mean = state["acc"] / n
            j = y_index[y]
            annual[j] = mean.astype(np.float32)
            n_year[j] = int(n)
            err[j] = swp.pattern_rmse(mean, clim, w)

        for k in range(month_year.size):
            if count[k] <= 0:
                continue
            y = int(month_year[k])
            m = np.ma.filled(ds["monthly_mean"][k], np.nan).astype(np.float64)
            if y != state["year"]:
                close_year()
                state["year"], state["acc"], state["sel"] = y, None, []
            state["acc"] = m * count[k] if state["acc"] is None else state["acc"] + m * count[k]
            state["sel"].append(k)
        close_year()
    for j in range(len(YEARS)):
        if n_year[j] == 0:
            annual[j] = np.nan
    annual.flush()
    del annual
    os.replace(partial, out_npy)
    trunc = int(attrs.get("truncated_at_step", -1))
    survived = None
    if trunc > 0:
        survived = float((valid_year[trunc - 1] - YEARS[0]) + valid_frame[trunc - 1] / float(FRAMES_PER_YEAR))
    meta = {}
    for k in ("status", "n_steps_run", "truncated_at_step", "truncated_channel", "s_per_step", "dry_air_fix"):
        v = attrs.get(k)
        meta[k] = v.item() if hasattr(v, "item") else v
    return {"run": os.path.basename(path), "names": names, "n_year": n_year, "err": err, "first_bad": first_bad,
            "survived_years": survived, "meta": meta}


def run_annual(rollout_dir, name, out_dir, pack, delete_nc):
    """Scores the 8 runs of one test and writes the yearly maps and results.json.

    Args:
        rollout_dir: The directory holding member_<name>00.nc ... member_<name>07.nc.
        name: The test's name, as used in the file names.
        out_dir: Where annual/ and results.json are written.
        pack: The training-data directory that defines the climate.
        delete_nc: Whether to delete the NetCDF files (about 9.4 GB each) once every yearly map reads back.

    Returns:
        0 on success, 1 on failure.
    """
    rollout_dir, out_dir = Path(rollout_dir), Path(out_dir)
    adir = out_dir / "annual"
    adir.mkdir(parents=True, exist_ok=True)
    files = sorted(rollout_dir.glob("member_%s??.nc" % name))
    if len(files) != N_RUNS:
        print("ERROR THIRTY_YEAR_RUNS found %d run files member_%s??.nc in %s, want %d" % (len(files), name,
                                                                                        rollout_dir, N_RUNS))
        return 1
    import netCDF4
    with netCDF4.Dataset(files[0]) as ds:
        names = [str(c) for c in ds["channel"][:]]
        lat = np.asarray(ds["lat"][:], np.float64)
    if lat.shape != latitudes(pack).shape or not np.allclose(lat, latitudes(pack)):
        print("ERROR THIRTY_YEAR_GRID the runs' latitudes differ from the training data's")
        return 1
    clim = climate(names, pack)
    clim_npy = adir / "climate.npy"
    np.save(clim_npy, clim)
    jobs = [(str(f), str(adir / ("annual_%s.npy" % f.stem.replace("member_", ""))), str(clim_npy), lat)
            for f in files]
    with ProcessPoolExecutor(max_workers=N_RUNS) as ex:
        out = list(ex.map(read_run, jobs))
    os.remove(clim_npy)
    if any(o["names"] != names for o in out):
        print("ERROR THIRTY_YEAR_FIELDS the runs do not all carry the same fields")
        return 1
    full = np.stack([o["n_year"] == FRAMES_PER_YEAR for o in out])
    err = np.stack([np.where(full[m][:, None], o["err"], np.nan) for m, o in enumerate(out)])
    unit = np.array([UNIT.get(c, (1.0,))[0] for c in names])
    survival = []
    for o in out:
        fb = o["first_bad"]
        survival.append({"member": o["run"], "status": o["meta"]["status"], "n_steps_run": o["meta"]["n_steps_run"],
                         "truncated_at_step": o["meta"]["truncated_at_step"],
                         "truncated_channel": o["meta"]["truncated_channel"], "survived_years": o["survived_years"],
                         "channels_past_3x": [int((fb[m, 0] > 0).sum()) for m in range(fb.shape[0])],
                         "channels_past_10x": [int((fb[m, 1] > 0).sum()) for m in range(fb.shape[0])],
                         "s_per_step": o["meta"]["s_per_step"], "dry_air_fix": o["meta"]["dry_air_fix"]})
    res = {"arm": name, "channels": names, "years": list(YEARS), "members": [o["run"] for o in out],
           "R1_survival": {"complete": sum(s["status"] == "complete" for s in survival), "members": survival},
           "annual_rmse_median": {c: (np.nanmedian(err[:, :, i], axis=0) * unit[i]).tolist()
                                  for i, c in enumerate(names)}}
    json.dump(res, open(out_dir / "results.json", "w"), indent=1)
    afiles = [Path(j[1]) for j in jobs]
    readable = all(np.load(f, mmap_mode="r").shape == (len(YEARS),) + clim.shape for f in afiles)
    if delete_nc and readable:
        for f in files:
            os.remove(f)
    unstable = sum(max(s["channels_past_3x"]) > 0 for s in survival)
    print("THIRTY_YEAR_ANNUAL_OK name=%s complete=%d/%d unstable=%d fields=%d netcdf=%s out=%s" % (
        name, res["R1_survival"]["complete"], N_RUNS, unstable, len(names),
        "deleted" if delete_nc and readable else "kept", out_dir))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# --compare: one test against a reference test
# ---------------------------------------------------------------------------------------------------------------------

def load_test(test_dir, pack):
    """Loads a scored test: its runs' yearly errors against the climate, recomputed from the yearly maps.

    Works on both this script's results.json and the older ones in the overview (which list the fields as the keys
    of R2_growth instead of under "channels").

    Args:
        test_dir: A directory with results.json and annual/annual_<name>NN.npy.
        pack: The training-data directory that defines the climate.

    Returns:
        A tuple (results dict, run names, field names, errors of shape (runs, years, fields), the largest relative
        difference between the recomputed and the stored median errors).
    """
    test_dir = Path(test_dir)
    res = json.load(open(test_dir / "results.json"))
    name = res.get("arm", "G4D16")
    names = list(res.get("channels") or res["R2_growth"].keys())
    files = sorted((test_dir / "annual").glob("annual_%s??.npy" % name))
    if len(files) != N_RUNS:
        raise ValueError("RUNS %d yearly-map files for %s in %s" % (len(files), name, test_dir))
    runs = [f.stem.replace("annual_", "") for f in files]
    surv = {s["member"]: s for s in res["R1_survival"]["members"]}
    clim = climate(names, pack)
    w = swp.area_weights(latitudes(pack))
    err = np.full((N_RUNS, len(YEARS), len(names)), np.nan)
    for m, (f, r) in enumerate(zip(files, runs)):
        s = surv["member_%s.nc" % r]
        n_full = len(YEARS) if s["status"] == "complete" else int(
            min(max(np.floor(s["survived_years"] or 0.0), 0), len(YEARS)))
        a = np.load(f, mmap_mode="r")
        if a.shape[1:] != clim.shape or a.shape[0] != len(YEARS):
            raise ValueError("ANNUAL_SHAPE %s %s" % (f, a.shape))
        for y in range(n_full):
            mp = np.asarray(a[y], np.float64)
            if np.isfinite(mp).all():
                err[m, y] = swp.pattern_rmse(mp, clim, w)
    unit = np.array([UNIT.get(c, (1.0,))[0] for c in names])
    ref = np.array([res["annual_rmse_median"][c] for c in names]).T
    mine = np.nanmedian(err, axis=0) * unit[None]
    ok = np.isfinite(ref) & (np.abs(ref) > 0)
    repro = float(np.max(np.abs(mine[ok] - ref[ok]) / np.abs(ref[ok])))
    return res, runs, names, err, repro


def run_compare(test_dir, ref_dir, out_dir, pack):
    """Compares a test with a reference test, writes the tables and figures, and prints the summary.

    Args:
        test_dir: The scored test to judge.
        ref_dir: The scored reference test, run on the same start dates.
        out_dir: Where the comparison is written.
        pack: The training-data directory that defines the climate.

    Returns:
        0 on success, 1 on failure.
    """
    if YEARS != tuple(range(2045, 2075)):
        print("ERROR THIRTY_YEAR_COMPARE_SPAN --compare covers 2045-2074 only; use horizons.py for longer simulations")
        return 1
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_t, runs_t, names_t, err_t, rep_t = load_test(test_dir, pack)
    res_r, runs_r, names_r, err_r, rep_r = load_test(ref_dir, pack)
    if [r[-2:] for r in runs_t] != [r[-2:] for r in runs_r]:
        print("ERROR THIRTY_YEAR_PAIRING runs %s vs %s" % (runs_t, runs_r))
        return 1
    if max(rep_t, rep_r) > REPRO_TOL:
        print("ERROR THIRTY_YEAR_REPRO recomputed errors differ from results.json by %.1e (test) %.1e (reference)"
              % (rep_t, rep_r))
        return 1
    # Compare on the fields both models predict, so models with different field sets can still be compared.
    names = [c for c in names_t if c in names_r]
    it, ir = [names_t.index(c) for c in names], [names_r.index(c) for c in names]
    yrs = np.asarray(YEARS)
    spans = {"final_decade_2065_2074": FINAL_DECADE, "first_years_2045_2049": FIRST_YEARS}
    pairs = {}
    for key, (y0, y1) in spans.items():
        sel = (yrs >= y0) & (yrs <= y1)
        pairs[key] = {c: paired(err_t[:, :, i], err_r[:, :, j], sel) for c, i, j in zip(names, it, ir)}
    final = pairs["final_decade_2065_2074"]
    change = np.array([v["mean"] if v["mean"] is not None else np.nan for v in final.values()])
    cls = [v["cls"] for v in final.values()]
    unstable = {k: sum(max(s.get("channels_past_3x") or [0]) > 0 for s in r["R1_survival"]["members"])
                for k, r in (("test", res_t), ("reference", res_r))}
    summary = {"test": res_t.get("arm"), "reference": res_r.get("arm"), "fields_compared": len(names),
               "fields_only_in_test": [c for c in names_t if c not in names_r],
               "fields_only_in_reference": [c for c in names_r if c not in names_t],
               "median_change_percent": float(np.nanmedian(change)) * 100, "better": cls.count("LOWER"),
               "worse": cls.count("HIGHER"), "no_clear_change": cls.count("NS"),
               "too_few_runs": cls.count("INSUFFICIENT"), "unstable_runs": unstable,
               "complete_runs": {"test": res_t["R1_survival"]["complete"],
                                 "reference": res_r["R1_survival"]["complete"]}}
    json.dump({"summary": summary, "by_field": pairs}, open(out_dir / "comparison.json", "w"), indent=1)
    write_table(out_dir / "comparison_by_field.csv", names, pairs)
    figures(out_dir, summary, names, final, err_t, err_r, names_t, names_r)
    write_summary(out_dir / "summary.md", summary, names, final, test_dir, ref_dir)
    print("test %s vs reference %s, final decade 2065-2074, %d fields: median change %+.2f%%, better %d, worse %d, "
          "no clear change %d; unstable runs %d (test) %d (reference)" % (
              summary["test"], summary["reference"], len(names), summary["median_change_percent"],
              summary["better"], summary["worse"], summary["no_clear_change"], unstable["test"],
              unstable["reference"]))
    print("THIRTY_YEAR_COMPARE_OK out=%s" % out_dir)
    return 0


VERDICT = {"LOWER": "better", "HIGHER": "worse", "NS": "no clear change", "INSUFFICIENT": "too few complete runs"}


def write_table(path, names, pairs):
    """Writes one row per field: both models' errors, the change, its interval and the verdict, for both spans."""
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["field", "name", "unit", "span", "reference error", "test error", "change %", "95% CI low %",
                     "95% CI high %", "verdict"])
        for key, by in pairs.items():
            for c in names:
                v = by[c]
                sc, un = UNIT.get(c, (1.0, "native"))
                ci = v["ci"] or [np.nan, np.nan]
                wr.writerow([c, field_name(c), un, key, "%.6g" % (v["level_ref_median"] * sc),
                             "%.6g" % (v["level_test_median"] * sc),
                             "" if v["mean"] is None else "%+.2f" % (100 * v["mean"]),
                             "%+.2f" % (100 * ci[0]), "%+.2f" % (100 * ci[1]), VERDICT[v["cls"]]])


def figures(out_dir, summary, names, final, err_t, err_r, names_t, names_r):
    """Draws the change in every field, and the yearly error of the key fields for both models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, red, grey = "#2a78d6", "#e34948", "#9a9893"

    order = sorted(names, key=lambda c: (final[c]["mean"] if final[c]["mean"] is not None else 0.0))
    fig, ax = plt.subplots(figsize=(8, max(6, 0.17 * len(order) + 1.5)))
    for k, c in enumerate(order):
        v = final[c]
        if v["mean"] is None:
            continue
        col = {"LOWER": blue, "HIGHER": red}.get(v["cls"], grey)
        ax.barh(k, 100 * v["mean"], color=col, height=0.7)
        ax.plot([100 * v["ci"][0], 100 * v["ci"][1]], [k, k], color="#222222", linewidth=0.6)
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6)
    ax.set_ylim(-1, len(order))
    ax.set_xlabel("change in final-decade error, test vs reference (%)   |   left of 0 = test is better")
    ax.set_title("%s compared with %s, final decade 2065-2074\nmedian change %+.1f%%: %d better, %d worse, "
                 "%d no clear change" % (summary["test"], summary["reference"], summary["median_change_percent"],
                                         summary["better"], summary["worse"], summary["no_clear_change"]),
                 fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (blue, red, grey)]
    ax.legend(handles, ["better (95% interval below 0)", "worse (95% interval above 0)", "no clear change"],
              loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "change_by_field.png", dpi=150)
    plt.close(fig)

    keys = [c for c in KEY_FIELDS if c in names]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    yrs = np.asarray(YEARS)
    for ax, c in zip(axes.flat, keys):
        sc, un = UNIT.get(c, (1.0, "native units"))
        for err, nm, col, lab in ((err_r, names_r, grey, summary["reference"]), (err_t, names_t, blue,
                                                                                 summary["test"])):
            e = err[:, :, nm.index(c)] * sc
            ax.fill_between(yrs, np.nanmin(e, axis=0), np.nanmax(e, axis=0), color=col, alpha=0.18, linewidth=0)
            ax.plot(yrs, np.nanmedian(e, axis=0), color=col, linewidth=1.6, label=lab)
        ax.axvspan(FINAL_DECADE[0] - 0.5, FINAL_DECADE[1] + 0.5, color="#f0efec", zorder=0)
        ax.set_title("%s (%s)" % (field_name(c), c), fontsize=9)
        ax.set_ylabel("yearly error (%s)" % un, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Yearly error against the 2015-2044 climate: median of the 8 runs (line) and their range (band); "
                 "the shaded years are the final decade", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "key_fields_by_year.png", dpi=150)
    plt.close(fig)


def write_summary(path, s, names, final, test_dir, ref_dir):
    """Writes a short plain-language summary with the figures and a table of every field."""
    lines = [
        "# 30-Year Test: %s Compared With %s" % (s["test"], s["reference"]), "",
        "Test: `%s`  " % test_dir, "Reference: `%s`" % ref_dir, "",
        "Both models were run 8 times for 30 years from the same start dates. Each yearly map was compared with the "
        "2015-2044 climate, and the two models' errors were paired run by run over the final decade, 2065-2074. A "
        "field is better or worse only if the 95% confidence interval of the change excludes zero.", "",
        "| | test | reference |", "|---|---|---|",
        "| runs that finished 30 years | %d of 8 | %d of 8 |" % (s["complete_runs"]["test"],
                                                              s["complete_runs"]["reference"]),
        "| unstable runs (a field past 3 standard deviations) | %d | %d |" % (s["unstable_runs"]["test"],
                                                                         s["unstable_runs"]["reference"]), "",
        "**Median change across the %d fields: %+.1f%%** (negative means the test model is closer to the climate). "
        "Better: %d. Worse: %d. No clear change: %d." % (s["fields_compared"], s["median_change_percent"],
                                                         s["better"], s["worse"], s["no_clear_change"]), "",
    ]
    if s["fields_only_in_test"] or s["fields_only_in_reference"]:
        lines += ["Fields left out because only one model predicts them: %s." % ", ".join(
            s["fields_only_in_test"] + s["fields_only_in_reference"]), ""]
    lines += ["![Change in every field](change_by_field.png)", "",
              "*The change in each field's final-decade error, test against reference. Blue fields are clearly "
              "better, red clearly worse, grey show no clear change. The black lines are 95% confidence "
              "intervals.*", "",
              "![Key fields year by year](key_fields_by_year.png)", "",
              "*The yearly error of six key fields for both models: the median of the 8 runs and their range. The "
              "shaded years are the final decade the verdict uses.*", "",
              "| field | name | reference error | test error | change | verdict |", "|---|---|---|---|---|---|"]
    for c in sorted(names, key=lambda c: (final[c]["mean"] if final[c]["mean"] is not None else 0.0)):
        v = final[c]
        sc, un = UNIT.get(c, (1.0, ""))
        chg = "" if v["mean"] is None else "%+.1f%% [%+.1f, %+.1f]" % (100 * v["mean"], 100 * v["ci"][0],
                                                                     100 * v["ci"][1])
        lines.append("| `%s` | %s | %.4g %s | %.4g %s | %s | %s |" % (c, field_name(c), v["level_ref_median"] * sc,
                                                                     un, v["level_test_median"] * sc, un, chg,
                                                                     VERDICT[v["cls"]]))
    open(path, "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# --selftest: synthetic runs through both modes
# ---------------------------------------------------------------------------------------------------------------------

def _write_run(path, names, data, counts, lat, lon, status="complete"):
    """Writes a synthetic run file with the variables read_run reads, one value per month."""
    import netCDF4
    months = [(y, m) for y in YEARS for m in range(1, 13)]
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("channel", len(names))
        ds.createDimension("lat", len(lat))
        ds.createDimension("lon", len(lon))
        ds.createDimension("month", None)
        ds.createDimension("step", None)
        ds.createDimension("metric", 2)
        ds.createDimension("threshold", 2)
        ds.createVariable("channel", str, ("channel",))[:] = np.array(list(names), dtype=object)
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        mm = ds.createVariable("monthly_mean", "f4", ("month", "channel", "lat", "lon"))
        for v in ("month_year", "month_index", "month_count"):
            ds.createVariable(v, "i4", ("month",))
        for i, (y, m) in enumerate(months):
            mm[i] = data[i]
            ds["month_year"][i] = y
            ds["month_index"][i] = m
            ds["month_count"][i] = counts[i]
        ds.createVariable("first_bad_step", "i4", ("metric", "threshold", "channel"))[:] = -1
        ds.createVariable("valid_year", "i4", ("step",))[:3] = np.array([YEARS[0]] * 3)
        ds.createVariable("valid_frame", "i4", ("step",))[:3] = np.arange(3)
        ds.setncattr("status", status)
        ds.setncattr("truncated_at_step", -1)


def selftest():
    """Checks both modes on synthetic data where the answers are known.

    A model is compared with itself (every field must show no clear change and a change of exactly zero), and a
    model whose departures from the climate are 20% smaller is compared with the original (every field better).

    Returns:
        0 when every check passes; an AssertionError otherwise.
    """
    rng = np.random.default_rng(20261214)
    names = ["PS", "T_l17"]
    H, W = 4, 8
    lat, lon = np.linspace(89.5, -89.5, H), np.arange(W) * 45.0
    n_months = 12 * len(YEARS)
    counts = np.array([{2: 112}.get(m % 12, 124) for m in range(n_months)])
    counts = (counts * FRAMES_PER_YEAR / counts[:12].sum()).astype(np.int64)
    counts[11::12] += FRAMES_PER_YEAR - counts[:12].sum()
    assert counts[:12].sum() == FRAMES_PER_YEAR
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pack = d / "pack"
        (pack / "metadata").mkdir(parents=True)
        (pack / "stats").mkdir()
        clim = 100.0 + rng.normal(size=(len(names), H, W))
        json.dump({"coords": {"channel": names, "lat": lat.tolist()}}, open(pack / "metadata" / "data.json", "w"))
        np.save(pack / "stats" / "time_means.npy", clim[None].astype(np.float32))
        for test, shrink in (("A", 1.0), ("B", 0.8)):
            rr = d / ("roll_" + test)
            rr.mkdir()
            for m in range(N_RUNS):
                dev = rng.normal(0.0, 1.0, size=(n_months, len(names), H, W)) + 0.5 * (m % 3)
                data = (clim[None].astype(np.float32) + shrink * dev).astype(np.float32)
                _write_run(rr / ("member_%s%02d.nc" % (test, m)), names, data, counts, lat, lon)
            assert run_annual(rr, test, d / ("out_" + test), pack, delete_nc=True) == 0
            assert not list(rr.glob("*.nc")), "the run files should be deleted once the maps read back"
        a = np.load(d / "out_A" / "annual" / "annual_A00.npy")
        assert a.shape == (len(YEARS), len(names), H, W) and np.isfinite(a).all()
        assert run_compare(d / "out_A", d / "out_A", d / "cmp_AA", pack) == 0
        same = json.load(open(d / "cmp_AA" / "comparison.json"))
        assert same["summary"]["no_clear_change"] == len(names), same["summary"]
        assert abs(same["summary"]["median_change_percent"]) < 1e-12
        assert run_compare(d / "out_B", d / "out_A", d / "cmp_BA", pack) == 0
        better = json.load(open(d / "cmp_BA" / "comparison.json"))
        assert better["summary"]["better"] == len(names), better["summary"]
        for f in ("comparison_by_field.csv", "summary.md", "change_by_field.png", "key_fields_by_year.png"):
            assert (d / "cmp_BA" / f).is_file(), f
    assert field_name("T_l17") == "temperature, level 17 (next to the ground)" and field_name("PS") == \
        "surface pressure"
    print("THIRTY_YEAR_SELFTEST_OK")
    return 0


def main(argv=None):
    """Reads the command line and runs one mode."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--selftest", action="store_true", help="check both modes on synthetic data")
    p.add_argument("--annual", action="store_true", help="turn a test's run files into yearly maps")
    p.add_argument("--compare", action="store_true", help="compare a scored test with a reference test")
    p.add_argument("--rollout-dir", help="(--annual) the directory with the run files")
    p.add_argument("--name", help="(--annual) the test's name, as in member_<name>NN.nc")
    p.add_argument("--delete-nc", action="store_true", help="(--annual) delete the run files once scored")
    p.add_argument("--test-dir", help="(--compare) the scored test")
    p.add_argument("--reference-dir", help="(--compare) the scored reference test, on the same start dates")
    p.add_argument("--out-dir", help="where the outputs go")
    p.add_argument("--pack", default=str(DEFAULT_PACK), help="the training data that defines the climate")
    p.add_argument("--last-year", type=int, default=2074,
                   help="(--annual) the last simulated year, for simulations longer than 30 years (default 2074)")
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    set_last_year(a.last_year)
    if a.annual and a.rollout_dir and a.name and a.out_dir:
        return run_annual(a.rollout_dir, a.name, a.out_dir, a.pack, a.delete_nc)
    if a.compare and a.test_dir and a.reference_dir and a.out_dir:
        return run_compare(a.test_dir, a.reference_dir, a.out_dir, a.pack)
    p.error("give --selftest, or --annual --rollout-dir --name --out-dir, or --compare --test-dir "
            "--reference-dir --out-dir")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find, then the traceback
        print("ERROR THIRTY_YEAR_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
