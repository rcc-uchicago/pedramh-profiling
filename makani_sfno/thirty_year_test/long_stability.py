#!/usr/bin/env python3
"""Long-horizon stability of long tests: drift, the onset of instability, and early warning, with intervals.

The 30-year test says whether a model's climate stays close to E3SM's; this script asks whether it stays put. It reads
the yearly maps of long tests (submit_thirty_year_test.sh --years N, or any scored test) and, for every field:

  A. survival: the runs that finished, with an exact 95% interval on the probability of finishing;
  B. error drift: the slope of the yearly error (the 30-year test's error) over the repeated-forcing years, in % of its
     first-decade level per century, with a 95% interval; STABLE when the 90% interval lies within ±5 % per century;
  C. climate drift: the slope of the annual global mean, in units of E3SM's interannual standard deviation (σ) per
     century; STABLE when the 90% interval lies within ±1 σ per century;
  D. onset of instability: the first year from 2060 starting 3 years in a row more than 3 σ from the run's own
     2050-2059 level, and the largest such departure; which fields go first;
  E. early warning: whether the year-to-year variance and lag-1 autocorrelation of the global mean rise over time;
  F. two models compared run by run;
  G. a positive control (a model known to drift) that the method must flag.

Every statistic is computed per run and then across runs (n = the number of runs), with two-sided t-intervals and a
Benjamini-Hochberg correction across fields. The rules are those of the pre-registration that accompanies each
analysis (runs/makani_eval/thirty_year_tests/stability_100yr_2026-12-16/PREREG.md).

Usage (on a compute node, in the makani Python environment):
    python long_stability.py --selftest
    python long_stability.py --model december=DIR --model sd=DIR --control bp16=DIR --compare december,sd \\
        --truth TRUTH_GM.npz --out-dir DIR

Outputs:
    <out-dir>/stability.json, stability_by_field.csv, summary.md and figures, then LONG_STABILITY_OK.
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

# One thread per process: the reading runs one process per run, and the login nodes cap the number of threads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_thirty_year as sty  # noqa: E402

BASE = (2050, 2059)            # the first decade of repeated forcing: each run's own reference level
ONSET_FROM = 2060              # onsets are looked for from here
Z_ONSET = 3.0                  # σ away from the base level ...
ONSET_RUN = 3                  # ... for this many years in a row
DELTA_ERR = 5.0                # error drift counted as stable within ± this, % per century (90% interval)
DELTA_CLIM = 1.0               # climate drift counted as stable within ± this, σ per century (90% interval)
FDR_Q = 0.05                   # Benjamini-Hochberg level
WINDOW = 20                    # years in the early-warning moving window
TRUTH_YEARS = (2015, 2044)     # the years that define E3SM's interannual σ
KEY = ("PS", "TREFHT", "TMQ", "T_l17", "U_l03", "Z3_l12")   # the fields drawn year by year
CONTROL_FIELDS = ("TREFHT", "TMQ", "T_l17")                 # the positive control's known drift
CLASS_COLOR = {"STABLE": "#9a9893", "DRIFTING UP": "#e34948", "DRIFTING DOWN": "#2a78d6",
               "INCONCLUSIVE": "#e8a33d"}


# ---------------------------------------------------------------------------------------------------------------------
# Reading: yearly error and yearly global mean of every run
# ---------------------------------------------------------------------------------------------------------------------

def read_run(job):
    """Returns one run's yearly error (the 30-year test's) and yearly cos(lat)-weighted global mean, per field.

    Args:
        job: A tuple (yearly-map .npy path, climate .npy path, latitudes).

    Returns:
        Two arrays of shape (years, fields): the error and the global mean; NaN for a year whose map is not finite.
    """
    path, clim_npy, lat = job
    clim = np.load(clim_npy)
    w_area = sty.swp.area_weights(lat)
    w_cos = np.cos(np.deg2rad(np.asarray(lat, np.float64)))
    w_cos = w_cos / w_cos.sum()
    a = np.load(path, mmap_mode="r")
    err = np.full((a.shape[0], a.shape[1]), np.nan)
    gm = np.full((a.shape[0], a.shape[1]), np.nan)
    for y in range(a.shape[0]):
        mp = np.asarray(a[y], np.float64)
        if not np.isfinite(mp).all():
            continue
        err[y] = sty.swp.pattern_rmse(mp, clim, w_area)
        gm[y] = mp.mean(axis=-1) @ w_cos
    return err, gm


def load_model(label, test_dir, pack):
    """Reads a scored test: its runs' yearly errors and global means, checked against its results.json.

    Args:
        label: A short name for the model.
        test_dir: A directory with results.json and annual/annual_<name>NN.npy.
        pack: The training-data directory that defines the climate.

    Returns:
        A dict with the label, years, field names, run names, err and gm (runs, years, fields), and survival counts.
    """
    test_dir = Path(test_dir)
    res = json.load(open(test_dir / "results.json"))
    name = res.get("arm", "G4D16")
    names = list(res.get("channels") or res["R2_growth"].keys())
    years = np.asarray(res.get("years") or list(range(2045, 2075)))
    files = sorted((test_dir / "annual").glob("annual_%s??.npy" % name))
    if not files:
        raise ValueError("NO_ANNUAL_FILES %s" % test_dir)
    clim = sty.climate(names, pack)
    lat = sty.latitudes(pack)
    with tempfile.TemporaryDirectory() as tmp:
        clim_npy = os.path.join(tmp, "climate.npy")
        np.save(clim_npy, clim)
        with ProcessPoolExecutor(max_workers=len(files)) as ex:
            out = list(ex.map(read_run, [(str(f), clim_npy, lat) for f in files]))
    err = np.stack([o[0] for o in out])
    gm = np.stack([o[1] for o in out])
    if err.shape[1] != years.size:
        raise ValueError("YEARS %s: %d yearly maps, %d years in results.json" % (test_dir, err.shape[1], years.size))
    # The recomputed errors must reproduce the stored medians: same maps, same arithmetic.
    unit = np.array([sty.UNIT.get(c, (1.0,))[0] for c in names])
    ref = np.array([res["annual_rmse_median"][c] for c in names]).T
    mine = np.nanmedian(err, axis=0) * unit[None]
    ok = np.isfinite(ref) & (np.abs(ref) > 0)
    repro = float(np.max(np.abs(mine[ok] - ref[ok]) / np.abs(ref[ok])))
    if repro > sty.REPRO_TOL:
        raise ValueError("REPRO %s: recomputed errors differ from results.json by %.1e" % (test_dir, repro))
    members = res["R1_survival"]["members"]
    return {"label": label, "dir": str(test_dir), "years": years, "names": names,
            "runs": [f.stem.replace("annual_", "") for f in files], "err": err, "gm": gm,
            "complete": int(res["R1_survival"]["complete"]), "n_runs": len(members), "repro": repro}


def truth_sigma(truth_npz, names):
    """Returns E3SM's 2015-2044 mean and detrended interannual σ of each field's annual global mean (NaN if absent)."""
    z = np.load(truth_npz, allow_pickle=True)
    yrs = np.asarray(z["years"])
    sel = (yrs >= TRUTH_YEARS[0]) & (yrs <= TRUTH_YEARS[1])
    tn = [str(c) for c in z["channel_names"]]
    gm = np.asarray(z["annual_global_mean"], np.float64)[sel]
    t = yrs[sel].astype(np.float64)
    mean, sigma = np.full(len(names), np.nan), np.full(len(names), np.nan)
    for i, c in enumerate(names):
        if c not in tn:
            continue
        s = gm[:, tn.index(c)]
        resid = s - np.polyval(np.polyfit(t, s, 1), t)
        mean[i], sigma[i] = s.mean(), resid.std(ddof=1)
    return mean, sigma


# ---------------------------------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------------------------------

def run_slopes(series, years, sel):
    """Least-squares slope per run (units per year) over the selected years; NaN for a run with a missing year."""
    out = np.full(series.shape[0], np.nan)
    for r in range(series.shape[0]):
        s = series[r, sel]
        if np.isfinite(s).all():
            out[r] = np.polyfit(years[sel].astype(np.float64), s, 1)[0]
    return out


def across_runs(values):
    """Mean, standard error, 95% and 90% t-intervals and the two-sided t-test p-value across runs."""
    v = np.asarray([x for x in values if np.isfinite(x)], np.float64)
    n = v.size
    if n < 3:
        return {"n": int(n), "mean": None, "se": None, "ci95": None, "ci90": None, "p": None}
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(n))
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    p = float(stats.ttest_1samp(v, 0.0).pvalue) if se > 0 else (0.0 if m != 0 else 1.0)
    return {"n": int(n), "mean": m, "se": se, "ci95": [m - t95 * se, m + t95 * se], "ci90": [m - t90 * se, m + t90 * se],
            "p": p}


def bh(pvalues):
    """Benjamini-Hochberg adjusted p-values (q-values); None stays None."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    q = [None] * len(pvalues)
    if not idx:
        return q
    p = np.array([pvalues[i] for i in idx])
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    for k, j in enumerate(order):
        q[idx[j]] = float(min(ranked[k], 1.0))
    return q


def classify(rows, delta):
    """Adds q and the class (STABLE, DRIFTING UP/DOWN, INCONCLUSIVE) to each field's summary, as pre-registered."""
    for row, q in zip(rows, bh([r["p"] for r in rows])):
        row["q"] = q
        if row["mean"] is None:
            row["cls"] = "INCONCLUSIVE"
        elif -delta < row["ci90"][0] and row["ci90"][1] < delta:
            row["cls"] = "STABLE"
        elif q is not None and q < FDR_Q and (row["ci95"][0] > 0 or row["ci95"][1] < 0):
            row["cls"] = "DRIFTING UP" if row["mean"] > 0 else "DRIFTING DOWN"
        else:
            row["cls"] = "INCONCLUSIVE"
    return rows


def onset_year(z, years):
    """First year from ONSET_FROM starting ONSET_RUN consecutive years with |z| > Z_ONSET, or None."""
    big = (np.abs(z) > Z_ONSET) & np.isfinite(z)
    for k in range(len(years) - ONSET_RUN + 1):
        if years[k] >= ONSET_FROM and big[k:k + ONSET_RUN].all():
            return int(years[k])
    return None


def early_warning(series, years, sel):
    """Kendall's τ, per run, of the 20-year moving variance and lag-1 autocorrelation of the detrended series."""
    tv, ta = [], []
    for r in range(series.shape[0]):
        s = series[r, sel]
        t = years[sel].astype(np.float64)
        if not np.isfinite(s).all() or len(s) < 2 * WINDOW:
            continue
        x = s - np.polyval(np.polyfit(t, s, 1), t)
        var = [x[k:k + WINDOW].var(ddof=1) for k in range(len(x) - WINDOW + 1)]
        ac = [np.corrcoef(x[k:k + WINDOW - 1], x[k + 1:k + WINDOW])[0, 1] for k in range(len(x) - WINDOW + 1)]
        tv.append(stats.kendalltau(np.arange(len(var)), var)[0])
        ta.append(stats.kendalltau(np.arange(len(ac)), ac)[0])
    return np.array(tv), np.array(ta)


def wilcoxon_greater(taus):
    """One-sided Wilcoxon signed-rank p-value for median τ > 0 (None with fewer than 5 runs)."""
    taus = taus[np.isfinite(taus)]
    if taus.size < 5 or np.all(taus == 0):
        return None
    return float(stats.wilcoxon(taus, alternative="greater").pvalue)


def clopper_pearson(k, n):
    """Exact two-sided 95% interval on a proportion k/n."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def analyse(model, t_mean, t_sigma):
    """Analyses A-E for one model. Returns a dict of per-field rows and summaries."""
    yrs, names = model["years"], model["names"]
    drift = yrs >= BASE[0]
    base = (yrs >= BASE[0]) & (yrs <= BASE[1])
    last = yrs >= yrs[-1] - 9
    err, gm = model["err"], model["gm"]
    rows_b, rows_c, fields = [], [], []
    for i, c in enumerate(names):
        e = err[:, :, i]
        base_e = np.nanmean(e[:, base], axis=1)
        rel = run_slopes(e, yrs, drift) / base_e * 100.0 * 100.0        # % of base error per century
        rows_b.append(across_runs(rel))
        sig = t_sigma[i]
        g = gm[:, :, i]
        clim_slope = run_slopes(g, yrs, drift) * 100.0 / sig if np.isfinite(sig) and sig > 0 else np.full(len(e), np.nan)
        rows_c.append(across_runs(clim_slope))
        base_g = np.nanmean(g[:, base], axis=1)
        z = (g - base_g[:, None]) / sig if np.isfinite(sig) and sig > 0 else np.full_like(g, np.nan)
        onsets = [onset_year(z[r], yrs) for r in range(len(g))]
        maxz = [float(np.nanmax(np.abs(z[r, drift]))) if np.isfinite(z[r, drift]).any() else None for r in range(len(g))]
        tv, ta = early_warning(g, yrs, drift)
        # Descriptive, not pre-registered: the run's own year-to-year σ (detrended, drift window) in units of E3SM's.
        iav = []
        for r in range(len(g)):
            s = g[r, drift]
            if np.isfinite(s).all() and np.isfinite(sig) and sig > 0:
                t = yrs[drift].astype(np.float64)
                iav.append(float((s - np.polyval(np.polyfit(t, s, 1), t)).std(ddof=1) / sig))
        fields.append({
            "field": c, "name": sty.field_name(c), "sigma_iav": float(sig) if np.isfinite(sig) else None,
            "per_run_error_drift": [float(x) for x in rel], "per_run_climate_drift": [float(x) for x in clim_slope],
            "offset_base_sigma": float(np.nanmedian((base_g - t_mean[i]) / sig)) if np.isfinite(sig) else None,
            "offset_final_sigma": float(np.nanmedian((np.nanmean(g[:, last], axis=1) - t_mean[i]) / sig))
            if np.isfinite(sig) else None,
            "onsets": onsets, "runs_with_onset": sum(o is not None for o in onsets),
            "median_onset": float(np.median([o for o in onsets if o is not None])) if any(onsets) else None,
            "median_max_z": float(np.median([m for m in maxz if m is not None])) if any(m is not None for m in maxz)
            else None,
            "iav_ratio_runs": iav, "iav_ratio_median": float(np.median(iav)) if iav else None,
            "tau_var": [float(x) for x in tv], "tau_ac": [float(x) for x in ta],
            "p_var": wilcoxon_greater(tv), "p_ac": wilcoxon_greater(ta)})
    classify(rows_b, DELTA_ERR)
    classify(rows_c, DELTA_CLIM)
    for f, q in zip(fields, bh([f["p_var"] for f in fields])):
        f["q_var"], f["rising_var"] = q, q is not None and q < FDR_Q
    for f, q in zip(fields, bh([f["p_ac"] for f in fields])):
        f["q_ac"], f["rising_ac"] = q, q is not None and q < FDR_Q
    for f, b, cc in zip(fields, rows_b, rows_c):
        f["error_drift"], f["climate_drift"] = b, cc
    first = sorted([f for f in fields if f["runs_with_onset"]], key=lambda f: (-f["runs_with_onset"], f["median_onset"]))
    watch = sorted([f for f in fields if f["median_max_z"] is not None], key=lambda f: -f["median_max_z"])[:10]
    return {"label": model["label"], "dir": model["dir"], "years": [int(yrs[0]), int(yrs[-1])],
            "runs": model["runs"], "repro": model["repro"],
            "survival": {"complete": model["complete"], "runs": model["n_runs"],
                         "ci95": clopper_pearson(model["complete"], model["n_runs"])},
            "fields": fields, "first_to_go": [f["field"] for f in first[:10]],
            "watch_list": [f["field"] for f in watch],
            "counts_error": {k: sum(f["error_drift"]["cls"] == k for f in fields) for k in CLASS_COLOR},
            "counts_climate": {k: sum(f["climate_drift"]["cls"] == k for f in fields) for k in CLASS_COLOR},
            "rising_var": [f["field"] for f in fields if f["rising_var"]],
            "rising_ac": [f["field"] for f in fields if f["rising_ac"]],
            "median_error_drift": float(np.nanmedian([f["error_drift"]["mean"] if f["error_drift"]["mean"] is not None
                                                      else np.nan for f in fields]))}


def compare(a, b):
    """Analysis F: model b against model a, paired run by run (same start dates).

    Error drift: b − a (lower is better). Climate drift: |b| − |a| (closer to no drift is better).
    """
    if [r[-2:] for r in a["runs"]] != [r[-2:] for r in b["runs"]]:
        raise ValueError("PAIRING runs %s vs %s" % (a["runs"], b["runs"]))
    fa = {f["field"]: f for f in a["fields"]}
    rows = []
    for fb in b["fields"]:
        f0 = fa.get(fb["field"])
        if f0 is None:
            continue
        de = np.array(fb["per_run_error_drift"]) - np.array(f0["per_run_error_drift"])
        dc = np.abs(fb["per_run_climate_drift"]) - np.abs(f0["per_run_climate_drift"])
        re_, rc = across_runs(de), across_runs(dc)
        for r in (re_, rc):
            r["cls"] = ("INSUFFICIENT" if r["mean"] is None else "BETTER" if r["ci95"][1] < 0
                        else "WORSE" if r["ci95"][0] > 0 else "NO CLEAR DIFFERENCE")
        rows.append({"field": fb["field"], "error": re_, "climate": rc})
    summ = {}
    for key in ("error", "climate"):
        cl = [r[key]["cls"] for r in rows]
        summ[key] = {"better": cl.count("BETTER"), "worse": cl.count("WORSE"),
                     "no_clear_difference": cl.count("NO CLEAR DIFFERENCE"),
                     "median_difference": float(np.nanmedian([r[key]["mean"] if r[key]["mean"] is not None
                                                              else np.nan for r in rows]))}
    return {"a": a["label"], "b": b["label"], "summary": summ, "by_field": rows}


def control_check(ctrl):
    """Analysis G: the control must show climate drift up in its known fields and an onset in ≥4 runs in one."""
    f = {x["field"]: x for x in ctrl["fields"]}
    drift_ok = all(c in f and f[c]["climate_drift"]["cls"] == "DRIFTING UP" for c in CONTROL_FIELDS)
    onset_ok = any(c in f and f[c]["runs_with_onset"] >= 4 for c in CONTROL_FIELDS)
    return {"pass": bool(drift_ok and onset_ok), "climate_drift_up": drift_ok, "onset_in_4_runs": onset_ok,
            "detail": {c: {"climate": f[c]["climate_drift"]["cls"], "runs_with_onset": f[c]["runs_with_onset"]}
                       for c in CONTROL_FIELDS if c in f}}


# ---------------------------------------------------------------------------------------------------------------------
# Figures and the written summary
# ---------------------------------------------------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_drift(out, an, key, delta, unit, fname, title):
    """One panel per model: every field's drift with its 95% interval, coloured by class, the ±δ band shaded."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(an), figsize=(5.2 * len(an), max(6, 0.17 * len(an[0]["fields"]) + 1.5)),
                             sharey=False)
    axes = np.atleast_1d(axes)
    for ax, a in zip(axes, an):
        rows = [f for f in a["fields"] if f[key]["mean"] is not None]
        rows.sort(key=lambda f: f[key]["mean"])
        for k, f in enumerate(rows):
            r = f[key]
            ax.barh(k, r["mean"], color=CLASS_COLOR[r["cls"]], height=0.7)
            ax.plot(r["ci95"], [k, k], color="#222222", linewidth=0.6)
        ax.axvspan(-delta, delta, color="#f0efec", zorder=0)
        ax.axvline(0, color="#222222", linewidth=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f["field"] for f in rows], fontsize=5)
        ax.set_ylim(-1, len(rows))
        c = a["counts_error" if key == "error_drift" else "counts_climate"]
        ax.set_title("%s: %d stable, %d up, %d down, %d inconclusive" % (
            a["label"], c["STABLE"], c["DRIFTING UP"], c["DRIFTING DOWN"], c["INCONCLUSIVE"]), fontsize=8)
        ax.set_xlabel(unit, fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in CLASS_COLOR.values()]
    axes[-1].legend(handles, [k.lower() for k in CLASS_COLOR], loc="lower right", fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def fig_global_means(out, model, a, t_mean, t_sigma, fname):
    """Key fields' annual global mean in every run, against E3SM's 2015-2044 mean ±2 and ±3 σ."""
    plt = _plt()
    names, yrs, gm = model["names"], model["years"], model["gm"]
    keys = [c for c in KEY if c in names]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for ax, c in zip(axes.flat, keys):
        i = names.index(c)
        sc, un = sty.UNIT.get(c, (1.0, "native units"))
        m, s = t_mean[i], t_sigma[i]
        if np.isfinite(m) and np.isfinite(s):
            ax.axhspan((m - 3 * s) * sc, (m + 3 * s) * sc, color="#f0efec", zorder=0)
            ax.axhspan((m - 2 * s) * sc, (m + 2 * s) * sc, color="#e1dfd9", zorder=0)
            ax.axhline(m * sc, color="#9a9893", linewidth=0.8)
        for r in range(gm.shape[0]):
            ax.plot(yrs, gm[r, :, i] * sc, color="#2a78d6", linewidth=0.5, alpha=0.5)
        ax.plot(yrs, np.nanmedian(gm[:, :, i], axis=0) * sc, color="#174a8b", linewidth=1.6)
        ax.axvspan(BASE[0] - 0.5, BASE[1] + 0.5, color="#fbe7c6", alpha=0.5, zorder=0)
        ax.set_title("%s (%s)" % (sty.field_name(c), c), fontsize=9)
        ax.set_ylabel("annual global mean (%s)" % un, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.ticklabel_format(axis="y", useOffset=False)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.suptitle("%s: annual global mean of each run (thin) and their median (thick); grey bands = E3SM 2015-2044 "
                 "mean ±2 and ±3 σ; orange = the base decade" % a["label"], fontsize=9)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def fig_maxz(out, an, fname):
    """Largest |z| reached by every field in every run, with the runs that had an onset marked."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(an), figsize=(3.2 * len(an) + 1, max(6, 0.12 * len(an[0]["fields"]) + 1.5)))
    axes = np.atleast_1d(axes)
    im = None
    for ax, a in zip(axes, an):
        names = [f["field"] for f in a["fields"]]
        mz = np.full((len(names), len(a["runs"])), np.nan)
        # Each field's largest |z| per run, stored by report() as _maxz_runs; onsets are marked as dots below.
        for k, f in enumerate(a["fields"]):
            mz[k, :] = f.get("_maxz_runs", [np.nan] * len(a["runs"]))
        im = ax.imshow(mz, aspect="auto", cmap="magma_r", vmin=0, vmax=6, interpolation="nearest")
        for k, f in enumerate(a["fields"]):
            for r, o in enumerate(f["onsets"]):
                if o is not None:
                    ax.plot(r, k, marker="o", color="#2a78d6", markersize=2.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=4)
        ax.set_xticks(range(len(a["runs"])))
        ax.set_xticklabels([r[-2:] for r in a["runs"]], fontsize=6)
        ax.set_title(a["label"], fontsize=8)
        ax.set_xlabel("run", fontsize=7)
    fig.colorbar(im, ax=list(axes), shrink=0.6, label="largest |z| after 2050 (σ from the run's 2050-2059 level)")
    fig.suptitle("How far each field moved from its own early level; dots = onset (3 years in a row beyond 3 σ)",
                 fontsize=9)
    fig.savefig(out / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_early_warning(out, model, a, fname):
    """Key fields' 20-year moving variance and lag-1 autocorrelation of the detrended global mean."""
    plt = _plt()
    names, yrs, gm = model["names"], model["years"], model["gm"]
    keys = [c for c in KEY if c in names]
    drift = yrs >= BASE[0]
    fig, axes = plt.subplots(2, len(keys), figsize=(2.6 * len(keys), 5), sharex=True)
    for j, c in enumerate(keys):
        i = names.index(c)
        var_all, ac_all = [], []
        for r in range(gm.shape[0]):
            s = gm[r, drift, i]
            t = yrs[drift].astype(np.float64)
            if not np.isfinite(s).all() or len(s) < 2 * WINDOW:
                continue
            x = s - np.polyval(np.polyfit(t, s, 1), t)
            var_all.append([x[k:k + WINDOW].var(ddof=1) for k in range(len(x) - WINDOW + 1)])
            ac_all.append([np.corrcoef(x[k:k + WINDOW - 1], x[k + 1:k + WINDOW])[0, 1]
                           for k in range(len(x) - WINDOW + 1)])
        if not var_all:
            continue
        ends = yrs[drift][WINDOW - 1:]
        for row, data, lab in ((0, np.array(var_all), "variance"), (1, np.array(ac_all), "lag-1 autocorr.")):
            ax = axes[row, j]
            ax.fill_between(ends, np.nanmin(data, 0), np.nanmax(data, 0), color="#2a78d6", alpha=0.18, linewidth=0)
            ax.plot(ends, np.nanmedian(data, 0), color="#2a78d6", linewidth=1.4)
            ax.tick_params(labelsize=6)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8)
            if row == 0:
                f = next(x for x in a["fields"] if x["field"] == c)
                ax.set_title("%s%s" % (c, "  (rising)" if f["rising_var"] else ""), fontsize=8)
    fig.suptitle("%s: 20-year moving variance and lag-1 autocorrelation of the detrended annual global mean "
                 "(median of runs and range), by window end year" % a["label"], fontsize=9)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def fig_compare(out, cmp_, fname):
    """Model b minus model a, field by field, for error drift and climate drift, with 95% intervals."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, max(6, 0.17 * len(cmp_["by_field"]) + 1.5)))
    for ax, key, lab in ((axes[0], "error", "error drift, %s − %s (%% per century; left = %s drifts less)"),
                         (axes[1], "climate", "|climate drift|, %s − %s (σ per century; left = %s drifts less)")):
        rows = [r for r in cmp_["by_field"] if r[key]["mean"] is not None]
        rows.sort(key=lambda r: r[key]["mean"])
        for k, r in enumerate(rows):
            col = {"BETTER": "#2a78d6", "WORSE": "#e34948"}.get(r[key]["cls"], "#9a9893")
            ax.barh(k, r[key]["mean"], color=col, height=0.7)
            ax.plot(r[key]["ci95"], [k, k], color="#222222", linewidth=0.6)
        ax.axvline(0, color="#222222", linewidth=0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r["field"] for r in rows], fontsize=5)
        ax.set_ylim(-1, len(rows))
        s = cmp_["summary"][key]
        ax.set_title("%d better, %d worse, %d no clear difference" % (s["better"], s["worse"], s["no_clear_difference"]),
                     fontsize=8)
        ax.set_xlabel(lab % (cmp_["b"], cmp_["a"], cmp_["b"]), fontsize=7)
    fig.suptitle("%s compared with %s, run by run" % (cmp_["b"], cmp_["a"]), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / fname, dpi=150)
    plt.close(fig)


def write_csv(path, an):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "field", "name", "error_drift_pct_per_century", "error_se", "error_ci95_lo", "error_ci95_hi",
                    "error_class", "climate_drift_sigma_per_century", "climate_se", "climate_ci95_lo",
                    "climate_ci95_hi", "climate_class", "runs_with_onset", "median_onset", "median_max_z",
                    "offset_final_sigma", "iav_ratio_median", "rising_variance", "rising_autocorrelation"])
        for a in an:
            for f in a["fields"]:
                e, c = f["error_drift"], f["climate_drift"]

                def g(r, k, i=None):
                    v = r[k] if i is None else (r[k][i] if r[k] else None)
                    return "" if v is None else "%.4g" % v
                w.writerow([a["label"], f["field"], f["name"], g(e, "mean"), g(e, "se"), g(e, "ci95", 0),
                            g(e, "ci95", 1), e["cls"], g(c, "mean"), g(c, "se"), g(c, "ci95", 0), g(c, "ci95", 1),
                            c["cls"], f["runs_with_onset"], "" if f["median_onset"] is None else int(f["median_onset"]),
                            "" if f["median_max_z"] is None else "%.2f" % f["median_max_z"],
                            "" if f["offset_final_sigma"] is None else "%.2f" % f["offset_final_sigma"],
                            "" if f["iav_ratio_median"] is None else "%.2f" % f["iav_ratio_median"],
                            int(f["rising_var"]), int(f["rising_ac"])])


def write_summary(path, an, ctrl_an, ctrl, cmp_):
    def pct(lo, hi):
        return "%.0f-%.0f%%" % (100 * lo, 100 * hi)
    L = ["# Long-Horizon Stability of the 100-Year Runs", "",
         "Rules: `PREREG.md` in this folder, written before the numbers. Each run is one unit (8 runs per model); "
         "intervals are two-sided t-intervals across runs, and field counts are corrected for testing 99 fields "
         "(Benjamini-Hochberg, q = 0.05). Error drift is in %% of a run's 2050-2059 error per century (stable within "
         "±%g); climate drift is the annual global mean's slope in units of E3SM's interannual σ per century (stable "
         "within ±%g); an onset is 3 years in a row more than %g σ from the run's own 2050-2059 level." % (
             DELTA_ERR, DELTA_CLIM, Z_ONSET), ""]
    if ctrl is not None:
        L += ["## The method's own check (positive control: %s)" % ctrl_an["label"], "",
              ("**PASS:** the method flags the control's known drift — %s." if ctrl["pass"] else
               "**FAIL:** the method does not flag the control's known drift (%s), so it is not sensitive enough to "
               "call the other models stable; read the rest with that in mind.") % ", ".join(
                  "%s climate %s, onset in %d/%d runs" % (c, d["climate"].lower(), d["runs_with_onset"],
                                                         len(ctrl_an["runs"])) for c, d in ctrl["detail"].items()), ""]
    L += ["## Summary", "",
          "| | runs finished | error drift: stable / up / down / inconclusive | median error drift | climate drift: "
          "stable / up / down / inconclusive | fields with an onset | rising variance |", "|---|---|---|---|---|---|---|"]
    for a in an + ([ctrl_an] if ctrl_an else []):
        s, ce, cc = a["survival"], a["counts_error"], a["counts_climate"]
        L.append("| %s | %d of %d (95%% interval on finishing: %s) | %d / %d / %d / %d | %+.1f%% per century | "
                 "%d / %d / %d / %d | %d | %d |" % (
                     a["label"], s["complete"], s["runs"], pct(*s["ci95"]), ce["STABLE"], ce["DRIFTING UP"],
                     ce["DRIFTING DOWN"], ce["INCONCLUSIVE"], a["median_error_drift"], cc["STABLE"],
                     cc["DRIFTING UP"], cc["DRIFTING DOWN"], cc["INCONCLUSIVE"],
                     sum(f["runs_with_onset"] > 0 for f in a["fields"]), len(a["rising_var"])))
    L += ["", "![Error drift](error_drift_by_field.png)", "",
          "*Each field's error drift with its 95% interval, coloured by class; the shaded band is the stable range.*",
          "", "![Climate drift](climate_drift_by_field.png)", "",
          "*Each field's climate drift (annual global mean) with its 95% interval.*", ""]
    for a in an + ([ctrl_an] if ctrl_an else []):
        L += ["## %s" % a["label"], "", "![Key fields](global_mean_by_year_%s.png)" % a["label"], ""]
        if a["first_to_go"]:
            L.append("**When stability stops, and which fields go first:** %s." % "; ".join(
                "%s (%d runs, median onset %d)" % (f["field"], f["runs_with_onset"], f["median_onset"])
                for f in a["fields"] if f["field"] in a["first_to_go"][:6]))
        else:
            L.append("**No field reached an onset in any run** (censored at %d). The fields that moved furthest "
                     "from their early level (median largest |z|): %s." % (a["years"][1], ", ".join(
                         "%s %.1f σ" % (f["field"], f["median_max_z"]) for f in a["fields"]
                         if f["field"] in a["watch_list"][:6])))
        drifting = [f for f in a["fields"] if f["climate_drift"]["cls"].startswith("DRIFTING")]
        if drifting:
            L.append("Climate drifting: %s." % ", ".join("%s %+.2f σ/century [%+.2f, %+.2f]" % (
                f["field"], f["climate_drift"]["mean"], *f["climate_drift"]["ci95"]) for f in drifting[:12]))
        if a["rising_var"] or a["rising_ac"]:
            L.append("Early warning: rising variance in %s; rising autocorrelation in %s." % (
                ", ".join(a["rising_var"]) or "none", ", ".join(a["rising_ac"]) or "none"))
        elif a["years"][1] - BASE[0] + 1 >= 2 * WINDOW:
            L.append("Early warning: no field shows rising variance or autocorrelation.")
        L.append("")
    if cmp_:
        s = cmp_["summary"]
        L += ["## %s compared with %s" % (cmp_["b"], cmp_["a"]), "", "![Comparison](compare_%s_vs_%s.png)" % (
            cmp_["b"], cmp_["a"]), "",
              "Error drift: %s better on %d fields, worse on %d, no clear difference on %d (median difference %+.2f%% "
              "per century). |Climate drift|: better on %d, worse on %d, no clear difference on %d." % (
                  cmp_["b"], s["error"]["better"], s["error"]["worse"], s["error"]["no_clear_difference"],
                  s["error"]["median_difference"], s["climate"]["better"], s["climate"]["worse"],
                  s["climate"]["no_clear_difference"]), ""]
    L += ["Every field, with standard errors and intervals: `stability_by_field.csv`. Largest departure per field "
          "and run: `max_z_heatmap.png`. Early-warning trends of the key fields: `early_warning_<model>.png`."]
    open(path, "w").write("\n".join(L) + "\n")


def report(models, control, pairs, truth, pack, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded = {lab: load_model(lab, d, pack) for lab, d in models + ([control] if control else [])}
    any_model = next(iter(loaded.values()))
    t_mean, t_sigma = truth_sigma(truth, any_model["names"])
    analyses = {}
    for lab, m in loaded.items():
        tm, ts = truth_sigma(truth, m["names"]) if m["names"] != any_model["names"] else (t_mean, t_sigma)
        a = analyse(m, tm, ts)
        drift = m["years"] >= BASE[0]
        base = (m["years"] >= BASE[0]) & (m["years"] <= BASE[1])
        for k, f in enumerate(a["fields"]):
            g = m["gm"][:, :, k]
            z = (g - np.nanmean(g[:, base], axis=1)[:, None]) / ts[k] if np.isfinite(ts[k]) else np.full_like(g, np.nan)
            f["_maxz_runs"] = [float(np.nanmax(np.abs(z[r, drift]))) if np.isfinite(z[r, drift]).any() else np.nan
                               for r in range(len(g))]
        analyses[lab] = a
        print("%s: runs %d/%d; error drift %s; climate drift %s; onsets in %d fields; repro %.1e" % (
            lab, a["survival"]["complete"], a["survival"]["runs"], a["counts_error"], a["counts_climate"],
            sum(f["runs_with_onset"] > 0 for f in a["fields"]), a["repro"]))
    main = [analyses[lab] for lab, _ in models]
    ctrl_an = analyses[control[0]] if control else None
    ctrl = control_check(ctrl_an) if control else None
    if ctrl:
        print("control %s: %s %s" % (control[0], "PASS" if ctrl["pass"] else "FAIL", ctrl["detail"]))
    cmp_ = compare(analyses[pairs[0]], analyses[pairs[1]]) if pairs else None
    if cmp_:
        print("compare %s vs %s: error %s; climate %s" % (cmp_["b"], cmp_["a"], cmp_["summary"]["error"],
                                                          cmp_["summary"]["climate"]))
    shown = main + ([ctrl_an] if ctrl_an else [])
    # The drift figures show the models on one scale; the control drifts by orders of magnitude more and would
    # flatten them, so it appears in its own global-mean figure and in the heatmap instead.
    fig_drift(out, main, "error_drift", DELTA_ERR, "error drift (% of 2050-2059 error per century)",
              "error_drift_by_field.png", "Error drift per field, 95% intervals; shaded = stable range")
    fig_drift(out, main, "climate_drift", DELTA_CLIM, "climate drift (σ per century)",
              "climate_drift_by_field.png", "Drift of the annual global mean per field, 95% intervals")
    for a in shown:
        fig_global_means(out, loaded[a["label"]], a, *truth_sigma(truth, loaded[a["label"]]["names"]),
                         "global_mean_by_year_%s.png" % a["label"])
        if a["years"][1] - BASE[0] + 1 >= 2 * WINDOW:
            fig_early_warning(out, loaded[a["label"]], a, "early_warning_%s.png" % a["label"])
    fig_maxz(out, shown, "max_z_heatmap.png")
    if cmp_:
        fig_compare(out, cmp_, "compare_%s_vs_%s.png" % (cmp_["b"], cmp_["a"]))
    write_csv(out / "stability_by_field.csv", shown)
    write_summary(out / "summary.md", main, ctrl_an, ctrl, cmp_)
    for a in shown:
        for f in a["fields"]:
            f["_maxz_runs"] = [None if not np.isfinite(x) else x for x in f["_maxz_runs"]]
    json.dump({"models": main, "control": ctrl_an, "control_check": ctrl, "comparison": cmp_,
               "rules": {"base": BASE, "onset_from": ONSET_FROM, "z_onset": Z_ONSET, "onset_run": ONSET_RUN,
                         "delta_error_pct_per_century": DELTA_ERR, "delta_climate_sigma_per_century": DELTA_CLIM,
                         "fdr_q": FDR_Q, "window": WINDOW}},
              open(out / "stability.json", "w"), indent=1)
    print("LONG_STABILITY_OK out=%s" % out)
    return 0


def selftest():
    """Synthetic runs with known behaviour: a flat field must be STABLE with no onset, a drifting field DRIFTING UP
    with onsets, and a field whose noise grows must show rising variance; a model compared with itself must show
    no difference."""
    rng = np.random.default_rng(20261216)
    yrs = np.arange(2045, 2145)
    R, names = 8, ["PS", "TREFHT", "TMQ"]
    gm = np.zeros((R, yrs.size, 3))
    err = np.zeros((R, yrs.size, 3))
    for r in range(R):
        gm[r, :, 0] = 100 + rng.normal(0, 1, yrs.size)                                      # flat
        gm[r, :, 1] = 100 + 0.08 * (yrs - 2045) + rng.normal(0, 1, yrs.size)               # 8 σ per century
        gm[r, :, 2] = 100 + rng.normal(0, 1, yrs.size) * (0.3 + 2.0 * (yrs - 2045) / 100)  # growing noise
        err[r, :, 0] = 1 + rng.normal(0, 0.01, yrs.size)
        err[r, :, 1] = 1 + 0.004 * (yrs - 2045) + rng.normal(0, 0.01, yrs.size)            # +40 % per century
        err[r, :, 2] = 1 + rng.normal(0, 0.01, yrs.size)
    model = {"label": "synthetic", "dir": "-", "years": yrs, "names": names, "runs": ["s%02d" % r for r in range(R)],
             "err": err, "gm": gm, "complete": R, "n_runs": R, "repro": 0.0}
    a = analyse(model, np.full(3, 100.0), np.ones(3))
    f = {x["field"]: x for x in a["fields"]}
    assert f["PS"]["error_drift"]["cls"] == "STABLE" and f["PS"]["climate_drift"]["cls"] == "STABLE", f["PS"]
    assert f["PS"]["runs_with_onset"] == 0
    assert f["TREFHT"]["error_drift"]["cls"] == "DRIFTING UP" and f["TREFHT"]["climate_drift"]["cls"] == "DRIFTING UP"
    assert f["TREFHT"]["runs_with_onset"] == R and a["first_to_go"][0] == "TREFHT"
    assert f["TMQ"]["rising_var"] and not f["PS"]["rising_var"], (f["TMQ"]["q_var"], f["PS"]["q_var"])
    assert a["survival"]["ci95"][0] > 0.6 and a["survival"]["ci95"][1] == 1.0
    c = compare(a, a)
    assert c["summary"]["error"]["better"] == 0 and c["summary"]["error"]["worse"] == 0
    ctrl = control_check({"fields": [dict(f["TREFHT"], field=k) for k in CONTROL_FIELDS], "runs": a["runs"]})
    assert ctrl["pass"]
    with tempfile.TemporaryDirectory() as d:
        a["years"] = [2045, 2144]
        for x in a["fields"]:
            x["_maxz_runs"] = [1.0] * R
        fig_drift(Path(d), [a], "error_drift", DELTA_ERR, "x", "e.png", "t")
        fig_maxz(Path(d), [a], "m.png")
        fig_compare(Path(d), c, "c.png")
        write_csv(Path(d) / "s.csv", [a])
        write_summary(Path(d) / "s.md", [a], None, None, c)
        assert all((Path(d) / n).is_file() for n in ("e.png", "m.png", "c.png", "s.csv", "s.md"))
    print("LONG_STABILITY_SELFTEST_OK")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--model", action="append", default=[], help="label=test_dir (repeatable)")
    p.add_argument("--control", default=None, help="label=test_dir of a model known to drift")
    p.add_argument("--compare", default=None, help="labelA,labelB: B compared with A, run by run")
    p.add_argument("--truth", default=None, help="E3SM annual global means (truth_annual_global_means.py output)")
    p.add_argument("--pack", default=str(sty.DEFAULT_PACK))
    p.add_argument("--out-dir", default=None)
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.model and a.truth and a.out_dir):
        p.error("give --selftest, or --model (one or more), --truth and --out-dir")
    models = [tuple(m.split("=", 1)) for m in a.model]
    control = tuple(a.control.split("=", 1)) if a.control else None
    pairs = a.compare.split(",") if a.compare else None
    return report(models, control, pairs, a.truth, a.pack, a.out_dir)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find, then the traceback
        print("ERROR LONG_STABILITY_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
