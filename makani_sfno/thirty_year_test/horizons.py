#!/usr/bin/env python3
"""Reports how a long simulation's errors change from 30 years to 60, 75 and 100 years, and compares two models.

A long test runs the same 8 simulations as the 30-year test, from the same start dates, but further: to 2144 for
100 years. From 2050 on the 2049 forcing repeats every year, so a model whose climate holds should keep the same
errors. A horizon of H years is the decade that ends H years after 2044: 30 years is 2065-2074, the 30-year test's
final decade; 60 is 2095-2104; 75 is 2110-2119; 100 is 2135-2144.

At each horizon this reports, for every field, its error (the same yearly error as the 30-year test, against the
2015-2044 climate, averaged over the decade) and how it changed since the 30-year decade. Each run is compared with
itself, and a field counts as growing or shrinking only if the 95% confidence interval of the change excludes zero.
Given a reference model, the two are also compared at each horizon, run by run, exactly as score_thirty_year.py
compares them at 30 years; horizons both tests reached are compared, so a 30-year test can be a reference for the
30-year horizon only.

Usage (on a compute node, in the makani Python environment):
    python horizons.py --selftest
    python horizons.py --test-dir DIR [--reference-dir DIR] --horizons 30,60,75,100 --out-dir DIR

Outputs:
    <out-dir>/horizons.json, horizons.md and horizons_key_fields.png, one summary line per horizon, then HORIZONS_OK.
    Any failure prints one line starting with ERROR.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

# One thread per process, as in score_thirty_year.py.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_thirty_year as sty  # noqa: E402

BASE = 30                                   # the horizon every change is measured from: the 30-year test's decade
TREND = {"GROWING": "growing", "SHRINKING": "shrinking", "NS": "no clear change",
         "INSUFFICIENT": "too few complete runs"}


def span(horizon):
    """Returns the first and last year of a horizon's decade, for example (2095, 2104) for 60 years."""
    return 2044 + horizon - 9, 2044 + horizon


def run_levels(err, sel):
    """Returns each run's mean error over the selected years, or NaN for a run that did not complete them all.

    Args:
        err: One field's errors, shape (runs, years).
        sel: Boolean mask over the years.
    """
    return np.array([np.mean(err[m, sel]) if np.isfinite(err[m, sel]).all() else np.nan
                     for m in range(err.shape[0])])


def growth(err, sel, sel_base):
    """Compares one field's error at a horizon with its error at the 30-year decade, each run against itself.

    Args:
        err: One field's errors, shape (runs, years).
        sel: Boolean mask over the years of the horizon's decade.
        sel_base: Boolean mask over the years of the 30-year decade.

    Returns:
        A dict with the number of runs, the mean relative change, its 95% interval, the verdict (GROWING,
        SHRINKING, NS or INSUFFICIENT) and the median error over the horizon's decade.
    """
    lv, lb = run_levels(err, sel), run_levels(err, sel_base)
    n, mean, ci = sty.mean_ci(lv / lb - 1.0)
    if ci is None:
        cls = "INSUFFICIENT"
    elif ci[0] > 0:
        cls = "GROWING"
    elif ci[1] < 0:
        cls = "SHRINKING"
    else:
        cls = "NS"
    return {"n": n, "mean": mean, "ci": ci, "cls": cls, "level_median": float(np.nanmedian(lv))}


def load(test_dir, pack):
    """Loads a scored test of any length, recomputing its errors from the yearly maps.

    Args:
        test_dir: A directory with results.json and annual/, written by score_thirty_year.py --annual.
        pack: The training-data directory that defines the climate.

    Returns:
        A tuple (results dict, run names, field names, errors of shape (runs, years, fields), last year).
    """
    res = json.load(open(Path(test_dir) / "results.json"))
    years = res.get("years") or list(range(2045, 2075))
    if years[0] != 2045 or years != list(range(2045, years[-1] + 1)):
        raise ValueError("YEARS %s..%s in %s" % (years[0], years[-1], test_dir))
    sty.set_last_year(years[-1])
    _, runs, names, err, repro = sty.load_test(test_dir, pack)
    if repro > sty.REPRO_TOL:
        raise ValueError("REPRO recomputed errors differ from %s/results.json by %.1e" % (test_dir, repro))
    return res, runs, names, err, years[-1]


def report(test_dir, ref_dir, horizons, out_dir, pack):
    """Writes the horizon report of one long test, compared with a reference test when one is given.

    Args:
        test_dir: The scored long test.
        ref_dir: A scored reference test on the same start dates, or None.
        horizons: The horizons to report, in years (each at least 10).
        out_dir: Where horizons.json, horizons.md and the figure go.
        pack: The training-data directory that defines the climate.

    Returns:
        0 on success, 1 on failure.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_t, runs_t, names_t, err_t, last_t = load(test_dir, pack)
    horizons = sorted(set(horizons) | {BASE})
    bad = [h for h in horizons if h < 10 or span(h)[1] > last_t]
    if bad:
        print("ERROR HORIZONS_BEYOND %s (the test ends in %d)" % (bad, last_t))
        return 1
    yrs_t = np.arange(2045, last_t + 1)

    def mask(h, yrs):
        return (yrs >= span(h)[0]) & (yrs <= span(h)[1])

    ref = None
    if ref_dir:
        res_r, runs_r, names_r, err_r, last_r = load(ref_dir, pack)
        if [r[-2:] for r in runs_t] != [r[-2:] for r in runs_r]:
            print("ERROR HORIZONS_PAIRING runs %s vs %s" % (runs_t, runs_r))
            return 1
        names_c = [c for c in names_t if c in names_r]
        n_common = min(last_t, last_r) - 2044
        ref = {"res": res_r, "names": names_r, "err": err_r, "last": last_r, "common": names_c, "n": n_common}

    out = {}
    for h in horizons:
        sel, sel_b = mask(h, yrs_t), mask(BASE, yrs_t)
        g = {c: growth(err_t[:, :, i], sel, sel_b) for i, c in enumerate(names_t)}
        cls = [v["cls"] for v in g.values()]
        change = np.array([v["mean"] if v["mean"] is not None else np.nan for v in g.values()])
        entry = {"years": list(span(h)),
                 "runs_covering": int(np.isfinite(err_t[:, sel, :]).all(axis=(1, 2)).sum()),
                 "median_change_since_30_percent": float(np.nanmedian(change)) * 100 if np.isfinite(change).any()
                 else None,
                 "growing": cls.count("GROWING"), "shrinking": cls.count("SHRINKING"),
                 "no_clear_change": cls.count("NS"), "too_few_runs": cls.count("INSUFFICIENT"), "by_field": g}
        if ref is not None and span(h)[1] <= 2044 + ref["n"]:
            yc = np.arange(2045, 2045 + ref["n"])
            selc = mask(h, yc)
            pairs = {c: sty.paired(err_t[:, :ref["n"], names_t.index(c)], ref["err"][:, :ref["n"], ref["names"].index(c)],
                                   selc) for c in ref["common"]}
            pc = [v["cls"] for v in pairs.values()]
            pchange = np.array([v["mean"] if v["mean"] is not None else np.nan for v in pairs.values()])
            entry["vs_reference"] = {
                "median_change_percent": float(np.nanmedian(pchange)) * 100 if np.isfinite(pchange).any() else None,
                "better": pc.count("LOWER"), "worse": pc.count("HIGHER"), "no_clear_change": pc.count("NS"),
                "too_few_runs": pc.count("INSUFFICIENT"), "by_field": pairs}
        out[h] = entry

    surv = res_t["R1_survival"]
    stability = {"complete": surv["complete"], "runs": sty.N_RUNS,
                 "survived_years": [s["survived_years"] for s in surv["members"]],
                 "unstable": sum(max(s.get("channels_past_3x") or [0]) > 0 for s in surv["members"])}
    summary = {"test": res_t.get("arm"), "test_dir": str(test_dir), "last_year": last_t,
               "reference": ref["res"].get("arm") if ref else None, "reference_dir": str(ref_dir) if ref else None,
               "stability": stability}
    json.dump({"summary": summary, "horizons": {str(h): v for h, v in out.items()}},
              open(out_dir / "horizons.json", "w"), indent=1)
    figure(out_dir, summary, names_t, err_t, yrs_t, horizons, ref)
    write_md(out_dir / "horizons.md", summary, names_t, out, horizons, ref)

    for h in horizons:
        e = out[h]
        line = "horizon %d years (%d-%d): runs %d/%d" % (h, e["years"][0], e["years"][1], e["runs_covering"],
                                                         sty.N_RUNS)
        if h != BASE and e["median_change_since_30_percent"] is not None:
            line += ", median change since the 30-year decade %+.2f%%, growing %d, shrinking %d, no clear change %d" % (
                e["median_change_since_30_percent"], e["growing"], e["shrinking"], e["no_clear_change"])
        if "vs_reference" in e and e["vs_reference"]["median_change_percent"] is not None:
            v = e["vs_reference"]
            line += "; vs %s: median change %+.2f%%, better %d, worse %d, no clear change %d" % (
                summary["reference"], v["median_change_percent"], v["better"], v["worse"], v["no_clear_change"])
        print(line)
    print("stability: %d/%d runs finished %d years, %d unstable" % (stability["complete"], sty.N_RUNS,
                                                                     last_t - 2044, stability["unstable"]))
    print("HORIZONS_OK out=%s" % out_dir)
    return 0


def figure(out_dir, summary, names, err, yrs, horizons, ref):
    """Draws the key fields' yearly errors over the whole simulation, with each horizon's decade shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, grey = "#2a78d6", "#9a9893"
    keys = [c for c in sty.KEY_FIELDS if c in names]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for ax, c in zip(axes.flat, keys):
        sc, un = sty.UNIT.get(c, (1.0, "native units"))
        series = [(err, names, yrs, blue, summary["test"])]
        if ref is not None and c in ref["names"]:
            series.insert(0, (ref["err"], ref["names"], np.arange(2045, ref["last"] + 1), grey, summary["reference"]))
        for e_all, nm, yy, col, lab in series:
            e = e_all[:, :, nm.index(c)] * sc
            ax.fill_between(yy, np.nanmin(e, axis=0), np.nanmax(e, axis=0), color=col, alpha=0.18, linewidth=0)
            ax.plot(yy, np.nanmedian(e, axis=0), color=col, linewidth=1.4, label=lab)
        for h in horizons:
            ax.axvspan(span(h)[0] - 0.5, span(h)[1] + 0.5, color="#f0efec", zorder=0)
        ax.set_title("%s (%s)" % (sty.field_name(c), c), fontsize=9)
        ax.set_ylabel("yearly error (%s)" % un, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Yearly error against the 2015-2044 climate: median of the 8 runs (line) and their range (band); "
                 "the shaded decades are the horizons %s years" % ", ".join(str(h) for h in horizons), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "horizons_key_fields.png", dpi=150)
    plt.close(fig)


def write_md(path, s, names, out, horizons, ref):
    """Writes the plain-language horizon report: stability, one row per horizon, key fields, every field."""
    st = s["stability"]
    last_h = horizons[-1]
    title = "# Long Simulation: %s, %d Years" % (s["test"], s["last_year"] - 2044)
    if ref is not None:
        title += ", Compared With %s" % s["reference"]
    lines = [title, "", "Test: `%s`  " % s["test_dir"]]
    if ref is not None:
        lines.append("Reference: `%s`  " % s["reference_dir"])
    lines += [
        "", "The model was run 8 times from the 30-year test's start dates, to %d. From 2050 on the 2049 forcing "
        "repeats every year, so a model whose climate holds keeps the same errors. Each horizon is the decade that ends "
        "that many years after 2044 (30 years = 2065-2074). A field's change since the 30-year decade compares each run "
        "with itself; it counts as growing or shrinking only if the 95%% confidence interval excludes zero."
        % s["last_year"], "",
        "**Stability:** %d of %d runs finished all %d years; %d unstable (a field past 3 standard deviations)."
        % (st["complete"], st["runs"], s["last_year"] - 2044, st["unstable"]), ""]
    head = "| horizon | years | runs | median change since 30 years | growing | shrinking | no clear change |"
    rule = "|---|---|---|---|---|---|---|"
    if ref is not None:
        head += " vs %s: median change | better | worse | no clear change |" % s["reference"]
        rule += "---|---|---|---|"
    lines += [head, rule]
    def pct(x):
        return "n/a (too few complete runs)" if x is None else "%+.1f%%" % x

    for h in horizons:
        e = out[h]
        row = "| %d years | %d-%d | %d/%d | %s | %s | %s | %s |" % (
            h, e["years"][0], e["years"][1], e["runs_covering"], sty.N_RUNS,
            "(the base)" if h == BASE else pct(e["median_change_since_30_percent"]),
            "" if h == BASE else e["growing"], "" if h == BASE else e["shrinking"],
            "" if h == BASE else e["no_clear_change"])
        if ref is not None:
            v = e.get("vs_reference")
            row += (" not reached by the reference | | | |" if v is None else
                    " %s | %d | %d | %d |" % (pct(v["median_change_percent"]), v["better"], v["worse"],
                                              v["no_clear_change"]))
        lines.append(row)
    lines += ["", "![Key fields over the whole simulation](horizons_key_fields.png)", "",
              "*The yearly error of six key fields: the median of the 8 runs and their range. The shaded decades are "
              "the horizons.*", "", "**Key fields, decade error at each horizon:**", "",
              "| field | " + " | ".join("%d years" % h for h in horizons) + " |",
              "|---|" + "---|" * len(horizons)]
    for c in [k for k in sty.KEY_FIELDS if k in names]:
        sc, un = sty.UNIT.get(c, (1.0, ""))
        lines.append("| %s (`%s`) | " % (sty.field_name(c), c) + " | ".join(
            "%.4g %s" % (out[h]["by_field"][c]["level_median"] * sc, un) for h in horizons) + " |")
    g = out[last_h]["by_field"]
    order = sorted(names, key=lambda c: -(g[c]["mean"] if g[c]["mean"] is not None else 0.0))
    lines += ["", "**Every field, %d years against 30 years** (sorted, most growth first):" % last_h, "",
              "| field | name | error 2065-2074 | error %d-%d | change | verdict |" % span(last_h),
              "|---|---|---|---|---|---|"]
    for c in order:
        sc, un = sty.UNIT.get(c, (1.0, ""))
        v = g[c]
        chg = "" if v["mean"] is None else "%+.1f%% [%+.1f, %+.1f]" % (100 * v["mean"], 100 * v["ci"][0],
                                                                     100 * v["ci"][1])
        lines.append("| `%s` | %s | %.4g %s | %.4g %s | %s | %s |" % (
            c, sty.field_name(c), out[BASE]["by_field"][c]["level_median"] * sc, un, v["level_median"] * sc, un, chg,
            TREND[v["cls"]]))
    open(path, "w").write("\n".join(lines) + "\n")


def selftest():
    """Checks the report on synthetic 100-year tests where the answers are known.

    A model whose departures from the climate grow every year must show every field growing at 60, 75 and 100 years;
    the change at the 30-year horizon must be exactly zero; a model compared with itself must show no change at every
    horizon; a model with 20% smaller departures must be better at every horizon; and a 30-year reference must be
    compared at the 30-year horizon only.

    Returns:
        0 when every check passes; an AssertionError otherwise.
    """
    rng = np.random.default_rng(20261215)
    names = ["PS", "T_l17"]
    H, W = 4, 8
    lat, lon = np.linspace(89.5, -89.5, H), np.arange(W) * 45.0
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        pack = d / "pack"
        (pack / "metadata").mkdir(parents=True)
        (pack / "stats").mkdir()
        clim = 100.0 + rng.normal(size=(len(names), H, W))
        json.dump({"coords": {"channel": names, "lat": lat.tolist()}}, open(pack / "metadata" / "data.json", "w"))
        np.save(pack / "stats" / "time_means.npy", clim[None].astype(np.float32))

        def make(test, last, scale):
            sty.set_last_year(last)
            n_months = 12 * len(sty.YEARS)
            counts = np.array([{2: 112}.get(m % 12, 124) for m in range(n_months)])
            counts = (counts * sty.FRAMES_PER_YEAR / counts[:12].sum()).astype(np.int64)
            counts[11::12] += sty.FRAMES_PER_YEAR - counts[:12].sum()
            rr = d / ("roll_" + test)
            rr.mkdir()
            for m in range(sty.N_RUNS):
                dev = rng.normal(0.0, 1.0, size=(n_months, len(names), H, W)) + 0.5 * (m % 3)
                f = scale(np.arange(n_months) // 12)[:, None, None, None]
                data = (clim[None].astype(np.float32) + f * dev).astype(np.float32)
                sty._write_run(rr / ("member_%s%02d.nc" % (test, m)), names, data, counts, lat, lon)
            assert sty.run_annual(rr, test, d / ("out_" + test), pack, delete_nc=True) == 0
            return d / ("out_" + test)

        flat = make("A", 2144, lambda y: np.ones_like(y, dtype=np.float64))
        small = make("B", 2144, lambda y: 0.8 * np.ones_like(y, dtype=np.float64))
        grow = make("G", 2144, lambda y: 1.0 + y / 20.0)
        short = make("S", 2074, lambda y: np.ones_like(y, dtype=np.float64))
        hz = [30, 60, 75, 100]

        assert report(grow, None, hz, d / "rep_G", pack) == 0
        rg = json.load(open(d / "rep_G" / "horizons.json"))["horizons"]
        for h in ("60", "75", "100"):
            assert rg[h]["growing"] == len(names), rg[h]
        assert all(v["mean"] == 0.0 for v in rg["30"]["by_field"].values()), rg["30"]
        assert rg["100"]["runs_covering"] == sty.N_RUNS

        assert report(flat, flat, hz, d / "rep_AA", pack) == 0
        ra = json.load(open(d / "rep_AA" / "horizons.json"))["horizons"]
        for h in map(str, hz):
            v = ra[h]["vs_reference"]
            assert v["no_clear_change"] == len(names) and abs(v["median_change_percent"]) < 1e-12, v

        assert report(small, flat, hz, d / "rep_BA", pack) == 0
        rb = json.load(open(d / "rep_BA" / "horizons.json"))["horizons"]
        for h in map(str, hz):
            assert rb[h]["vs_reference"]["better"] == len(names), rb[h]["vs_reference"]

        assert report(flat, short, hz, d / "rep_AS", pack) == 0
        rs = json.load(open(d / "rep_AS" / "horizons.json"))["horizons"]
        assert "vs_reference" in rs["30"] and all("vs_reference" not in rs[h] for h in ("60", "75", "100"))
        for f in ("horizons.json", "horizons.md", "horizons_key_fields.png"):
            assert (d / "rep_BA" / f).is_file(), f
        assert report(short, None, hz, d / "rep_S", pack) == 1, "horizons past the end must be refused"
    print("HORIZONS_SELFTEST_OK")
    return 0


def main(argv=None):
    """Reads the command line and runs the report or the self-test."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--selftest", action="store_true", help="check the report on synthetic tests")
    p.add_argument("--test-dir", help="the scored long test")
    p.add_argument("--reference-dir", default=None, help="a scored reference test on the same start dates")
    p.add_argument("--horizons", default="30,60,75,100", help="horizons in years, separated by commas")
    p.add_argument("--out-dir", help="where the report goes")
    p.add_argument("--pack", default=str(sty.DEFAULT_PACK), help="the training data that defines the climate")
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.test_dir and a.out_dir:
        return report(a.test_dir, a.reference_dir, [int(h) for h in a.horizons.split(",")], a.out_dir, a.pack)
    p.error("give --selftest, or --test-dir and --out-dir")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one line that grep can find, then the traceback
        print("ERROR HORIZONS_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
