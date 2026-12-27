#!/usr/bin/env python3
"""Forecast skill on held-out years: RMSE, anomaly correlation (ACC) and two baselines, for several checkpoints.

How good are a model's forecasts on years it never trained on, and how do they compare with the same forecasts on
training years and with simple baselines? This scores 10-day forecasts from the start dates of overfitting.py (16 in
the test years 2048-2049, 32 in training years) at days 1, 3, 5 and 10 against E3SM:
  - RMSE, area-weighted;
  - ACC against a monthly E3SM climatology of the training years;
  - the same for persistence (the starting state) and RMSE for the climatology itself;
and applies the rules of the pre-registration that accompanies each analysis
(runs/makani_eval/thirty_year_tests/forecast_skill_2026-12-19/PREREG.md).

Usage (on a compute node, in the makani Python environment):
    python forecast_skill.py --selftest
    python forecast_skill.py --clim --out-dir DIR
    python forecast_skill.py --score --out-dir DIR --label LABEL --run-dir RUN
    python forecast_skill.py --analyse --out-dir DIR --labels L1,L2,... [--pair A:B]    # also compare A with B

Outputs: clim/clim_monthly.npy; scores/skill_<label>.npz; skill.json, skill_key_fields.csv, summary.md and two figures;
tokens FORECAST_SKILL_CLIM_OK, FORECAST_SKILL_SCORED, FORECAST_SKILL_OK, or a line starting with ERROR.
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
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_stability as ls  # noqa: E402
import overfitting as ov  # noqa: E402
import score_thirty_year as sty  # noqa: E402

CLIM_YEARS = tuple(range(2016, 2044, 3))   # 2016, 2019, ..., 2043: 10 training years
TRAIN_YEARS = (2018, 2026, 2034, 2042)
HELD_YEARS = (2048, 2049)
FRAMES = (56, 236, 416, 596, 780, 960, 1148, 1328)
N_STEPS, SNAP_EVERY = 40, 4
LEADS = {"day 1": 4, "day 3": 12, "day 5": 20, "day 10": 40}
METRICS = ("rmse", "rmse_persistence", "rmse_climatology", "acc", "acc_persistence")
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
MONTH_EDGES = np.cumsum((0,) + tuple(4 * d for d in MONTH_DAYS))      # 6-hourly frames, 365-day calendar
KEY = (("Z3_l12", "500 hPa height", "m", 1.0), ("T_l15", "850 hPa temperature", "K", 1.0),
       ("U_l15", "850 hPa east-west wind", "m/s", 1.0), ("TREFHT", "2-m temperature", "K", 1.0),
       ("PSL", "sea-level pressure", "hPa", 0.01), ("TMQ", "column water vapour", "kg/m2", 1.0),
       ("PRECT", "precipitation", "mm/day", 8.64e7))
USEFUL_ACC = 0.6
REF, MAIN, SD = "prevbest_e40", "dec_e40", "sd_e40"
NAMES_LABEL = {"dec_e08": "December model, epoch 8", "dec_e20": "December model, epoch 20",
               "dec_e40": "December model, epoch 40", "sd_e08": "four surface variables hidden, epoch 8",
               "sd_e20": "four surface variables hidden, epoch 20", "sd_e40": "four surface variables hidden, epoch 40",
               "prevbest_e40": "previous best (November), epoch 40", "oct_e16": "October pick, epoch 16",
               "octE_e15": "mid-October pick (dry-air fix in simulation), epoch 15"}


def month_of(frame):
    return int(np.searchsorted(MONTH_EDGES, frame, side="right") - 1)


def acc(f, o, c, w):
    """Area-weighted anomaly correlation per field: f, o, c (fields, lat, lon); w normalised latitude weights."""
    a, b = f - c, o - c
    num = (a * b).mean(axis=-1) @ w
    den = np.sqrt(((a * a).mean(axis=-1) @ w) * ((b * b).mean(axis=-1) @ w))
    return num / np.where(den > 0, den, np.nan)


# ---------------------------------------------------------------------------------------------------------------------
# --clim
# ---------------------------------------------------------------------------------------------------------------------

def year_months(job):
    """Sum and count of every 6-hourly frame of one year, by month: saved as (12, channels, lat, lon) float64."""
    path, out, chunk = job
    import h5py
    with h5py.File(path, "r") as f:
        st, dg = f["fields_state"], f["fields_diagnostic"]
        n = st.shape[0]
        acc_ = np.zeros((12, st.shape[1] + dg.shape[1]) + st.shape[2:], np.float64)
        cnt = np.zeros(12, np.int64)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            s = np.asarray(st[a:b], np.float64)
            d = np.asarray(dg[a:b], np.float64)
            for k in range(b - a):
                m = month_of(a + k)
                acc_[m, :st.shape[1]] += s[k]
                acc_[m, st.shape[1]:] += d[k]
                cnt[m] += 1
    np.save(out, acc_)
    return cnt


def run_clim(out_dir, pack, workers=10):
    cdir = Path(out_dir) / "clim"
    cdir.mkdir(parents=True, exist_ok=True)
    out = cdir / "clim_monthly.npy"
    if out.exists():
        print("FORECAST_SKILL_CLIM_OK kept=%s" % out)
        return 0
    state, diag, _, _ = ov.pack_layout(pack)
    jobs = [(str(ov.year_file(pack, y)), str(cdir / ("part_%d.npy" % y)), 20) for y in CLIM_YEARS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        counts = list(ex.map(year_months, jobs))
    total = None
    for j in jobs:
        part = np.load(j[1])
        total = part if total is None else total + part
        os.remove(j[1])
    cnt = np.sum(counts, axis=0)
    clim = total / cnt[:, None, None, None]
    if clim.shape[1] != len(state) + len(diag) or not np.isfinite(clim).all():
        raise ValueError("CLIM shape %s or not finite" % (clim.shape,))
    np.save(str(out) + ".partial.npy", clim.astype(np.float32))
    os.replace(str(out) + ".partial.npy", out)
    json.dump({"years": list(CLIM_YEARS), "frames_per_month": cnt.tolist(), "names": state + diag},
              open(cdir / "clim_meta.json", "w"), indent=1)
    print("FORECAST_SKILL_CLIM_OK years=%s frames_per_month=%s" % (list(CLIM_YEARS), cnt.tolist()))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# --score
# ---------------------------------------------------------------------------------------------------------------------

def score_one(job):
    """Scores of one forecast against E3SM: (leads, fields, metrics)."""
    nc_path, h5_path, frame, names, state, diag, lat, clim_npy, clim_names = job
    import h5py
    import netCDF4
    w = sty.swp.area_weights(lat)
    clim = np.load(clim_npy, mmap_mode="r")
    ci = [clim_names.index(c) for c in names]
    with netCDF4.Dataset(nc_path) as ds:
        ch = [str(c) for c in ds["channel"][:]]
        steps = list(np.asarray(ds["snapshot_step"][:]).astype(int))
        order = [ch.index(c) for c in names]
        preds = {}
        for s in LEADS.values():
            if s not in steps:
                raise ValueError("SNAPSHOT %s: no snapshot at step %d" % (nc_path, s))
            preds[s] = np.ma.filled(ds["snapshot"][steps.index(s)], np.nan)[order].astype(np.float64)
    s_idx = [state.index(c) for c in names if c in state]
    d_idx = [diag.index(c) for c in names if c in diag]
    pos_s = [i for i, c in enumerate(names) if c in state]
    pos_d = [i for i, c in enumerate(names) if c in diag]

    def truth_at(f, k):
        t = np.empty((len(names),) + preds[LEADS["day 1"]].shape[1:], np.float64)
        t[pos_s] = np.asarray(f["fields_state"][k], np.float64)[s_idx]
        if pos_d:
            t[pos_d] = np.asarray(f["fields_diagnostic"][k], np.float64)[d_idx]
        return t

    out = np.full((len(LEADS), len(names), len(METRICS)), np.nan)
    with h5py.File(h5_path, "r") as f:
        pers = truth_at(f, frame)
        for j, s in enumerate(LEADS.values()):
            o = truth_at(f, frame + s)
            c = np.asarray(clim[month_of(frame + s)], np.float64)[ci]
            p = preds[s]
            out[j, :, 0] = sty.swp.pattern_rmse(p, o, w)
            out[j, :, 1] = sty.swp.pattern_rmse(pers, o, w)
            out[j, :, 2] = sty.swp.pattern_rmse(c, o, w)
            out[j, :, 3] = acc(p, o, c, w)
            out[j, :, 4] = acc(pers, o, c, w)
    return out


def run_score(out_dir, label, run_dir, pack, workers=8):
    out_dir = Path(out_dir)
    sdir = out_dir / "scores"
    sdir.mkdir(parents=True, exist_ok=True)
    cache = sdir / ("skill_%s.npz" % label)
    if cache.exists():
        print("FORECAST_SKILL_SCORED label=%s kept" % label)
        return 0
    names = list(json.load(open(Path(run_dir) / "config.json"))["channel_names"])
    state, diag, _, lat = ov.pack_layout(pack)
    clim_names = json.load(open(out_dir / "clim" / "clim_meta.json"))["names"]
    clim_npy = str(out_dir / "clim" / "clim_monthly.npy")
    jobs, keys = [], []
    for y in TRAIN_YEARS + HELD_YEARS:
        for fr in FRAMES:
            nc = out_dir / "nc" / ("member_%s_%d_%04d.nc" % (label, y, fr))
            if not nc.exists():
                raise FileNotFoundError("FORECAST_MISSING %s" % nc)
            jobs.append((str(nc), str(ov.year_file(pack, y)), fr, names, state, diag, lat, clim_npy, clim_names))
            keys.append(y)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(score_one, jobs))
    data = {"y%d" % y: np.stack([r for k, r in zip(keys, res) if k == y]) for y in TRAIN_YEARS + HELD_YEARS}
    np.savez(cache, names=np.array(names), **data)
    print("FORECAST_SKILL_SCORED label=%s starts=%d" % (label, len(res)))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# --analyse
# ---------------------------------------------------------------------------------------------------------------------

def load(out_dir, label):
    z = np.load(Path(out_dir) / "scores" / ("skill_%s.npz" % label))
    held = np.concatenate([z["y%d" % y] for y in HELD_YEARS])
    train = np.concatenate([z["y%d" % y] for y in TRAIN_YEARS])
    return [str(n) for n in z["names"]], held, train          # (starts, leads, fields, metrics)


def summarise(names, held, train, rng):
    m = {k: i for i, k in enumerate(METRICS)}
    out = {"leads": {}}
    for j, lead in enumerate(LEADS):
        h, t = held[:, j], train[:, j]
        hr = h[:, :, m["rmse"]].mean(0)
        out["leads"][lead] = {
            "median_rmse_over_persistence": float(np.median(hr / h[:, :, m["rmse_persistence"]].mean(0))),
            "median_rmse_over_climatology": float(np.median(hr / h[:, :, m["rmse_climatology"]].mean(0))),
            "median_acc": float(np.nanmedian(np.nanmean(h[:, :, m["acc"]], 0))),
            "median_acc_persistence": float(np.nanmedian(np.nanmean(h[:, :, m["acc_persistence"]], 0))),
            "key": {c: {"rmse_held": float(hr[names.index(c)] * u), "rmse_train": float(t[:, names.index(c), 0].mean() * u),
                        "acc_held": float(np.nanmean(h[:, names.index(c), m["acc"]])),
                        "acc_train": float(np.nanmean(t[:, names.index(c), m["acc"]])),
                        "rmse_persistence_held": float(h[:, names.index(c), 1].mean() * u),
                        "rmse_climatology_held": float(h[:, names.index(c), 2].mean() * u),
                        "acc_persistence_held": float(np.nanmean(h[:, names.index(c), m["acc_persistence"]]))}
                    for c, _, _, u in KEY}}
    for j, lead in enumerate(LEADS):           # the gap of overfitting.py (O1), at this script's leads
        hh, tt = held[:, j, :, 0], train[:, j, :, 0]
        boot = np.empty(ov.N_BOOT)
        for b in range(ov.N_BOOT):
            boot[b] = ov.ratio_median(hh[rng.integers(0, len(hh), len(hh))], tt[rng.integers(0, len(tt), len(tt))])
        out["leads"][lead]["gap"] = {"median_ratio": ov.ratio_median(hh, tt),
                                     "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    L5, L1, L3 = out["leads"]["day 5"], out["leads"]["day 1"], out["leads"]["day 3"]
    out["R1"] = "USEFUL" if L5["key"]["Z3_l12"]["acc_held"] >= USEFUL_ACC else "NOT_USEFUL"
    out["R2"] = ("BEATS_BASELINES" if all(out["leads"][l]["median_rmse_over_persistence"] < 1
                                           for l in ("day 1", "day 3", "day 5"))
                 and L1["median_rmse_over_climatology"] < 1 and L3["median_rmse_over_climatology"] < 1
                 else "DOES_NOT_BEAT")
    return out


def gap_difference(a_h, a_t, b_h, b_t, lead_j, rng):
    """Bootstrap of (median gap ratio of a) - (that of b) at one lead, resampling starts jointly (paired)."""
    d0 = ov.ratio_median(a_h[:, lead_j, :, 0], a_t[:, lead_j, :, 0]) - ov.ratio_median(b_h[:, lead_j, :, 0],
                                                                                         b_t[:, lead_j, :, 0])
    boot = np.empty(ov.N_BOOT)
    for k in range(ov.N_BOOT):
        ih = rng.integers(0, len(a_h), len(a_h))
        it = rng.integers(0, len(a_t), len(a_t))
        boot[k] = (ov.ratio_median(a_h[ih, lead_j, :, 0], a_t[it, lead_j, :, 0])
                   - ov.ratio_median(b_h[ih, lead_j, :, 0], b_t[it, lead_j, :, 0]))
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {"difference": float(d0), "ci95": [lo, hi], "class": "LARGER" if lo > 0 else "SMALLER" if hi < 0 else "SAME"}


def paired(a_h, b_h, names):
    """Fields better / worse for a against b on the held-out starts, at days 3 and 5, for RMSE and ACC (BH q=0.05)."""
    out = {}
    for lead in ("day 3", "day 5"):
        j = list(LEADS).index(lead)
        for metric, k, sign in (("rmse", 0, -1), ("acc", 3, 1)):
            d = a_h[:, j, :, k] - b_h[:, j, :, k]
            p = [float(stats.ttest_rel(a_h[:, j, i, k], b_h[:, j, i, k]).pvalue) if np.nanstd(d[:, i]) > 0 else 1.0
                 for i in range(len(names))]
            q = ls.bh(p)
            mean = np.nanmean(d, 0)
            better = [names[i] for i in range(len(names)) if q[i] < ov.ls.FDR_Q and sign * mean[i] > 0]
            worse = [names[i] for i in range(len(names)) if q[i] < ov.ls.FDR_Q and sign * mean[i] < 0]
            rel = (np.nanmean(a_h[:, j, :, k], 0) / np.nanmean(b_h[:, j, :, k], 0) - 1) if metric == "rmse" else mean
            out["%s %s" % (metric, lead)] = {"better": len(better), "worse": len(worse),
                                             "no_clear_difference": len(names) - len(better) - len(worse),
                                             "better_fields": better, "worse_fields": worse,
                                             "median_change": float(np.nanmedian(rel))}
    return out


def figures(out, res, labels):
    plt = ls._plt()
    days = [int(l.split()[1]) for l in LEADS]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (c, nm, _, _) in zip(axs, [KEY[0], KEY[1], KEY[3], KEY[6]]):
        for k, lab in enumerate(labels):
            v = [res["checkpoints"][lab]["leads"][l]["key"][c]["acc_held"] for l in LEADS]
            ax.plot(days, v, marker="o", ms=3, color="C%d" % (k % 10), label=lab)
        v = [res["checkpoints"][MAIN]["leads"][l]["key"][c]["acc_persistence_held"] for l in LEADS]
        ax.plot(days, v, ls="--", color="k", label="persistence")
        ax.axhline(USEFUL_ACC, color="#e34948", ls=":", lw=1)
        ax.set_title(nm, fontsize=9)
        ax.set_xlabel("lead (days)")
        ax.set_ylim(-0.2, 1.0)
    axs[0].set_ylabel("anomaly correlation, held-out years")
    axs[-1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(Path(out) / "skill_acc.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, lab in enumerate(labels):
        g = [res["checkpoints"][lab]["leads"][l]["gap"]["median_ratio"] for l in LEADS]
        ax.plot(days, g, marker="o", color="C%d" % (k % 10), label=lab)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlabel("lead (days)")
    ax.set_ylabel("forecast error, held-out / training\n(median over 99 fields)")
    ax.set_title("Training years against held-out years, by checkpoint")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(Path(out) / "skill_gap.png", dpi=130)
    plt.close(fig)


def run_analyse(out_dir, labels, pair=None):
    out_dir = Path(out_dir)
    rng = np.random.default_rng(ov.SEED)
    res = {"labels": NAMES_LABEL, "checkpoints": {}, "leads": LEADS, "key": [k[0] for k in KEY]}
    data = {}
    for lab in labels:
        names, h, t = load(out_dir, lab)
        data[lab] = (names, h, t)
        res["checkpoints"][lab] = summarise(names, h, t, rng)
    names = data[MAIN][0]
    if REF in data:
        res["R3"] = gap_difference(data[MAIN][1], data[MAIN][2], data[REF][1], data[REF][2], 1, rng)
        res["R4_dec_vs_prevbest"] = paired(data[MAIN][1], data[REF][1], names)
    if SD in data:
        res["R4_sd_vs_dec"] = paired(data[SD][1], data[MAIN][1], names)
    if pair:
        a, b = pair
        res["pair"] = {"labels": [a, b], "held": paired(data[a][1], data[b][1], names),
                       "gap": {lead: gap_difference(data[a][1], data[a][2], data[b][1], data[b][2], j, rng)
                               for j, lead in enumerate(LEADS)}}
    json.dump(res, open(out_dir / "skill.json", "w"), indent=1, default=float)
    with open(out_dir / "skill_key_fields.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["checkpoint", "lead", "field", "rmse_held", "rmse_train", "acc_held", "acc_train",
                     "rmse_persistence_held", "rmse_climatology_held", "acc_persistence_held", "units"])
        for lab in labels:
            for lead in LEADS:
                for c, _, u, _ in KEY:
                    k = res["checkpoints"][lab]["leads"][lead]["key"][c]
                    wr.writerow([lab, lead, c] + ["%.4g" % k[x] for x in ("rmse_held", "rmse_train", "acc_held",
                                                                           "acc_train", "rmse_persistence_held",
                                                                           "rmse_climatology_held",
                                                                           "acc_persistence_held")] + [u])
    figures(out_dir, res, labels)
    lines = []
    for lab in labels:
        r = res["checkpoints"][lab]
        L = r["leads"]
        lines.append("SKILL %s: R1 %s (Z500 ACC day 5 %.3f) R2 %s; gap day 1/3/5/10 %s; median ACC day 5 %.3f" % (
            lab, r["R1"], L["day 5"]["key"]["Z3_l12"]["acc_held"], r["R2"],
            "/".join("%.3f" % L[l]["gap"]["median_ratio"] for l in LEADS), L["day 5"]["median_acc"]))
    if "R3" in res:
        lines.append("SKILL R3 gap(dec_e40) - gap(prevbest_e40) at day 3: %+.3f [%+.3f, %+.3f] %s" % (
            res["R3"]["difference"], res["R3"]["ci95"][0], res["R3"]["ci95"][1], res["R3"]["class"]))
        for k, v in res["R4_dec_vs_prevbest"].items():
            lines.append("SKILL R4 dec_e40 vs prevbest_e40 %s: better %d worse %d same %d (median change %+.4f)" % (
                k, v["better"], v["worse"], v["no_clear_difference"], v["median_change"]))
    if pair:
        for lead, g in res["pair"]["gap"].items():
            lines.append("SKILL PAIR gap(%s) - gap(%s) at %s: %+.3f [%+.3f, %+.3f] %s" % (
                a, b, lead, g["difference"], g["ci95"][0], g["ci95"][1], g["class"]))
        for k, v in res["pair"]["held"].items():
            lines.append("SKILL PAIR %s vs %s, held-out %s: better %d worse %d same %d (median change %+.4f)" % (
                a, b, k, v["better"], v["worse"], v["no_clear_difference"], v["median_change"]))
    open(out_dir / "summary.md", "w").write("# Forecast skill on held-out years (PREREG.md)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print("FORECAST_SKILL_OK " + " ".join("%s=%s/%s" % (l, res["checkpoints"][l]["R1"], res["checkpoints"][l]["R2"])
                                          for l in labels) + (" R3=%s" % res["R3"]["class"] if "R3" in res else ""))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------------

def selftest():
    rng = np.random.default_rng(3)
    assert month_of(0) == 0 and month_of(123) == 0 and month_of(124) == 1 and month_of(1459) == 11
    H, W = 6, 8
    lat = np.linspace(75, -75, H)
    w = sty.swp.area_weights(lat)
    c = rng.standard_normal((2, H, W))
    o = c + rng.standard_normal((2, H, W))
    assert np.allclose(acc(o, o, c, w), 1.0) and np.allclose(acc(2 * c - o, o, c, w), -1.0)
    # the readers on a tiny pack and forecast
    import h5py
    import netCDF4
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp) / "pack"
        for s in ov.SPLITS:
            (pack / s).mkdir(parents=True)
        (pack / "metadata").mkdir()
        st_names, dg_names = ["PS", "TREFHT"], ["PRECT"]
        json.dump({"coords": {"channel": st_names + dg_names, "channel_state": st_names, "channel_diagnostic": dg_names,
                              "channel_forcing": ["lsm"], "lat": lat.tolist()}}, open(pack / "metadata" / "data.json", "w"))
        T = 1460
        st = (np.arange(T, dtype=np.float32)[:, None, None, None] * np.ones((1, 2, H, W), np.float32))
        dg = np.ones((T, 1, H, W), np.float32)
        with h5py.File(pack / "test" / "2049.h5", "w") as f:
            f["fields_state"], f["fields_diagnostic"] = st, dg
        cnt = year_months((str(pack / "test" / "2049.h5"), str(Path(tmp) / "part.npy"), 97))
        part = np.load(Path(tmp) / "part.npy")
        assert cnt.tolist() == [4 * d for d in MONTH_DAYS]
        assert np.isclose(part[0, 0, 0, 0] / cnt[0], np.arange(124).mean())
        clim = (part / cnt[:, None, None, None]).astype(np.float32)
        clim_npy = str(Path(tmp) / "clim.npy")
        np.save(clim_npy, clim)
        names = ["TREFHT", "PS", "PRECT"]
        nc = Path(tmp) / "f.nc"
        frame = 100
        with netCDF4.Dataset(nc, "w") as ds:
            for dname, size in (("channel", 3), ("lat", H), ("lon", W), ("snapshot", None)):
                ds.createDimension(dname, size)
            v = ds.createVariable("channel", str, ("channel",))
            v[:] = np.array(names, dtype=object)
            snap = ds.createVariable("snapshot", "f4", ("snapshot", "channel", "lat", "lon"))
            ds.createVariable("snapshot_step", "i4", ("snapshot",))
            for i, k in enumerate(range(SNAP_EVERY, N_STEPS + 1, SNAP_EVERY)):
                truth = np.stack([st[frame + k, 1], st[frame + k, 0], dg[frame + k, 0]])
                snap[i] = truth + (2.0 if k == 12 else 0.0)
                ds["snapshot_step"][i] = k
        r = score_one((str(nc), str(pack / "test" / "2049.h5"), frame, names, st_names, dg_names, lat, clim_npy,
                       st_names + dg_names))
        assert np.allclose(r[0, :, 0], 0, atol=1e-5) and np.allclose(r[1, :, 0], 2.0, atol=1e-4)
        assert np.allclose(r[0, :2, 1], 4.0, atol=1e-4)                      # persistence: 4 frames later, +4
        assert np.allclose(r[3, :2, 1], 40.0, atol=1e-3)
    # the rules on synthetic scores
    names = [k[0] for k in KEY] + ["X%d" % i for i in range(92)]
    held = np.ones((16, 4, len(names), len(METRICS)))
    held[:, :, :, 1] = 2.0
    held[:, :, :, 2] = 1.5
    held[:, :, :, 3] = 0.8
    train = held[np.r_[0:16, 0:16]] * 0.9
    s = summarise(names, held, train, np.random.default_rng(0))
    assert s["R1"] == "USEFUL" and s["R2"] == "BEATS_BASELINES"
    assert abs(s["leads"]["day 3"]["gap"]["median_ratio"] - 1 / 0.9) < 1e-6
    held2 = held.copy()
    held2[:, :, :, 3] = 0.5
    held2[:, :, :, 0] = 3.0
    assert summarise(names, held2, train, np.random.default_rng(0))["R1"] == "NOT_USEFUL"
    assert summarise(names, held2, train, np.random.default_rng(0))["R2"] == "DOES_NOT_BEAT"
    g = gap_difference(held * 1.2, train, held, train, 1, np.random.default_rng(0))
    assert g["class"] == "LARGER"
    a = held + 0.01 * rng.standard_normal(held.shape)
    b = a.copy()
    b[:, :, 0, 0] += 0.5
    pr = paired(a, b, names)
    assert pr["rmse day 3"]["better"] == 1 and pr["rmse day 3"]["better_fields"] == [names[0]]
    print("FORECAST_SKILL_SELFTEST_OK")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--clim", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--analyse", action="store_true")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--label")
    p.add_argument("--labels")
    p.add_argument("--pair", help="A:B, two of the labels: also compare A with B")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--pack", type=Path, default=sty.DEFAULT_PACK)
    a = p.parse_args(argv)
    try:
        if a.selftest:
            return selftest()
        if a.clim:
            return run_clim(a.out_dir, a.pack)
        if a.score:
            return run_score(a.out_dir, a.label, a.run_dir, a.pack)
        if a.analyse:
            return run_analyse(a.out_dir, a.labels.split(","), a.pair.split(":") if a.pair else None)
        p.error("choose --selftest, --clim, --score or --analyse")
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find
        print("ERROR FORECAST_SKILL %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300] if str(exc) else ""))
        raise
    return 1


if __name__ == "__main__":
    sys.exit(main())
