#!/usr/bin/env python3
"""ez_figures.py — figures and tables for the EZ-fluxdiag analysis (the user, 2026-12-14). Descriptive only.

    ez_figures.py --out-dir <analysis dir>          PASS = EZ_FIGURES_OK

Reads the six rolls' annual maps through longroll_compare.load_arm (the same code path as the readout's compare
step), so every per-member annual pattern RMSE here is the one the verdict used. Two gates:
  F0  each arm's recomputed member-median annual RMSE reproduces its results.json (longroll_compare.repro <= 1e-3)
  F1  the paired final-decade change recomputed here equals analysis/compare/<arm>_vs_<base>/results.json (<= 1e-9)
Outputs (readable run names, runs/makani_eval/NAMES.md):
  figures/annual_rmse_e40_newdates.png, figures/annual_rmse_e15.png   12 channels, member median + min-max band
  figures/paired_change_final_decade.png                             99 channels x 4 comparisons, 95% CI
  figures/z3_by_level.png                                            Z3 error by level; l15-l17 computed from T
  tables/paired_change_final_decade.{csv,md}                         every channel, every comparison
  tables/annual_rmse_headline.{csv,md}                               member-median level per arm, two spans
  tables/annual_rmse_<arm>.npz                                       (members, years, channels), display units
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

S = Path("/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_eval/longroll_2026-11-11")
sys.path.insert(0, str(S))
import longroll_analyze as la  # noqa: E402
import longroll_compare as lc  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# old directory label -> readable name (NAMES.md scheme; the mask is the -<extra> suffix)
ARMS = {
    "E-eq-hooktrain-e40N": "E-eq-hooktrain-e40-newdates",
    "E-eq-hooktrain-sfcdiag-e40N": "E-eq-hooktrain-e40-newdates-sfcmask",
    "E-eq-hooktrain-fluxdiag-e40N": "E-eq-hooktrain-e40-newdates-fluxmask",
    "E-eq-hooktrain-e15": "E-eq-hooktrain-e15",
    "E-eq-hooktrain-sfcdiag-e15": "E-eq-hooktrain-e15-sfcmask",
    "E-eq-hooktrain-fluxdiag-e15": "E-eq-hooktrain-e15-fluxmask",
}
# plain-language labels used in every figure and table (the code names are explained in the read-out's glossary)
ROLE_LABEL = {"control": "Baseline", "sfcmask": "Surface inputs hidden", "fluxmask": "Flux inputs hidden"}
CKPT_LABEL = {"e40_newdates": "epoch 40, alternative start dates", "e15": "epoch 15, standard start dates"}
Z3_DIAG = ("Z3_l15", "Z3_l16", "Z3_l17")      # computed from temperature at every step in all three runs


def label(arm):
    return ROLE_LABEL[role(arm)]


def ckpt(arm):
    return "e40_newdates" if arm.endswith("e40N") else "e15"


GROUPS = {"e40_newdates": ["E-eq-hooktrain-e40N", "E-eq-hooktrain-sfcdiag-e40N", "E-eq-hooktrain-fluxdiag-e40N"],
          "e15": ["E-eq-hooktrain-e15", "E-eq-hooktrain-sfcdiag-e15", "E-eq-hooktrain-fluxdiag-e15"]}
PAIRS = [("E-eq-hooktrain-sfcdiag-e40N", "E-eq-hooktrain-e40N"), ("E-eq-hooktrain-fluxdiag-e40N", "E-eq-hooktrain-e40N"),
         ("E-eq-hooktrain-sfcdiag-e15", "E-eq-hooktrain-e15"), ("E-eq-hooktrain-fluxdiag-e15", "E-eq-hooktrain-e15")]
PANELS = ["PS", "Z3_l12", "T_l17", "U_l17", "PRECT", "TREFHT", "RHREFHT", "PSL", "TMQ", "FSNT", "FSNTOA", "U_l04"]
MASKED = {"sfcmask": {"TMQ", "PSL", "TREFHT", "RHREFHT"}, "fluxmask": {"FSNT", "FSNTOA"}}
SPAN = la.FINAL                                     # final decade 2065-74, as the compare step

# dataviz reference palette, categorical slots 1-3 (validated all-pairs in light mode); one colour per mask role
COLOR = {"control": "#2a78d6", "sfcmask": "#eb6834", "fluxmask": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def role(arm):
    return "sfcmask" if "sfcdiag" in arm else "fluxmask" if "fluxdiag" in arm else "control"


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def load_all():
    tw = np.load(la.PAPERSTYLE / "truth_windows.npz")
    names = [str(c) for c in tw["channel_names"]]
    w = la.swp.area_weights(np.asarray(tw["lat"], np.float64))
    meta = json.load(open(la.PACK / "metadata" / "data.json"))
    pack = list(meta["coords"]["channel"])
    C = np.load(la.PACK / "stats" / "time_means.npy")[0][[pack.index(n) for n in names]].astype(np.float64)
    E, rep = {}, {}
    for arm in ARMS:
        res, mem, e = lc.load_arm(arm, S / arm, C, w)
        rep[arm] = lc.repro(res, e, names)
        E[arm] = (mem, e)
        print("loaded %s (%s) F0 repro %.1e" % (arm, ARMS[arm], rep[arm]), flush=True)
    return names, E, rep


def fig_series(names, E, group, path):
    sc = lc.scale(names)
    yrs = np.asarray(la.YEARS)
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True)
    for ax, ch in zip(axes.flat, PANELS):
        i = names.index(ch)
        for arm in GROUPS[group]:
            e = E[arm][1][:, :, i] * sc[i]
            med = np.nanmedian(e, axis=0)
            c = COLOR[role(arm)]
            ax.fill_between(yrs, np.nanmin(e, axis=0), np.nanmax(e, axis=0), color=c, alpha=0.12, linewidth=0)
            ax.plot(yrs, med, color=c, linewidth=1.6, label="%s  (%s)" % (label(arm), ARMS[arm]))
        unit = la.UNIT.get(ch, (1.0, "pack units"))[1]
        tag = "  (hidden input in 'Surface inputs hidden')" if ch in MASKED["sfcmask"] else \
              "  (hidden input in 'Flux inputs hidden')" if ch in MASKED["fluxmask"] else ""
        ax.set_title(ch + tag, fontsize=9, color=INK, loc="left")
        ax.set_ylabel(unit, fontsize=8, color=INK2)
        ax.axvspan(SPAN[0], SPAN[1] + 1, color="#f1f0ec", zorder=0)
        style(ax)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.962), ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Error of each year's average map vs the 2015-2044 climate, 30-year rollouts, %s. Lower is "
                 "better. Line = median of 8 rollouts, band = their range; grey = final decade used in Figure 3"
                 % CKPT_LABEL[group], fontsize=10, color=INK, y=0.992)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def paired_all(names, E):
    yrs = np.asarray(la.YEARS)
    sel = (yrs >= SPAN[0]) & (yrs <= SPAN[1])
    return {(a, b): [lc.paired(E[a][1][:, :, i], E[b][1][:, :, i], sel) for i in range(len(names))] for a, b in PAIRS}


def check_against_compare(names, P, out_dir):
    worst = 0.0
    for (a, b), rows in P.items():
        ref = json.load(open(out_dir / "compare" / ("%s_vs_%s" % (a, b)) / "results.json"))["paired"]["final_2065_2074"]
        for c, r in zip(names, rows):
            worst = max(worst, abs(r["mean"] - ref[c]["mean"]))
            if r["cls"] != ref[c]["cls"]:
                raise ValueError("F1 class %s %s %s vs %s" % (a, c, r["cls"], ref[c]["cls"]))
    return worst


def fig_paired(names, P, path):
    x = np.arange(len(names))
    var = [n.split("_l")[0] for n in names]
    fig, axes = plt.subplots(len(PAIRS), 1, figsize=(17, 13), sharex=True)
    for ax, (a, b) in zip(axes, PAIRS):
        rows = P[(a, b)]
        c = COLOR[role(a)]
        m = np.array([r["mean"] for r in rows]) * 100
        lo = np.array([r["ci"][0] if r["ci"] else np.nan for r in rows]) * 100
        hi = np.array([r["ci"][1] if r["ci"] else np.nan for r in rows]) * 100
        sig = np.array([r["cls"] in ("LOWER", "HIGHER") for r in rows])
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.vlines(x, lo, hi, color=c, linewidth=1.0, alpha=0.7)
        ax.scatter(x[sig], m[sig], s=22, color=c, zorder=3, label="significant (95% CI excludes 0)")
        ax.scatter(x[~sig], m[~sig], s=22, facecolor="white", edgecolor=c, linewidth=1.0, zorder=3,
                   label="not significant")
        top = [j for j in np.argsort(-np.abs(np.where(sig, m, 0)))[:5] if sig[j]]
        for r, j in enumerate(sorted(top)):          # alternate above/below along x so neighbours don't collide
            ax.annotate(names[j], (x[j], m[j]), xytext=(5, 6 if r % 2 == 0 else -12), textcoords="offset points",
                        fontsize=7, color=INK)
        n_lo, n_hi = int(sum(r["cls"] == "LOWER" for r in rows)), int(sum(r["cls"] == "HIGHER" for r in rows))
        ax.set_title("%s vs Baseline, %s:  %d channels better, %d worse, %d no clear change (median %+.1f%%)"
                     % (label(a), CKPT_LABEL[ckpt(a)], n_lo, n_hi, len(rows) - n_lo - n_hi, float(np.median(m))),
                     fontsize=9.5, color=INK, loc="left")
        ax.set_ylabel("change in error, %", fontsize=8, color=INK2)
        for k in range(1, len(names)):
            if var[k] != var[k - 1]:
                ax.axvline(k - 0.5, color=GRID, linewidth=0.8, zorder=0)
        style(ax)
    starts = [0] + [k for k in range(1, len(names)) if var[k] != var[k - 1]] + [len(names)]
    axes[-1].set_xticks([(starts[k] + starts[k + 1] - 1) / 2 for k in range(len(starts) - 1)])
    axes[-1].set_xticklabels([var[s] for s in starts[:-1]], rotation=60, fontsize=7.5, ha="right")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", linestyle="", color=INK2, markersize=5),
                Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, markersize=5)],
               ["filled = clear change (95% CI excludes 0)", "hollow = no clear change"],
               loc="upper center", bbox_to_anchor=(0.5, 0.982), ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Change in each channel's 30-year error vs Baseline, final decade 2065-74 (8 rollouts paired by "
                 "start date, 95% CI). Below 0 = better than Baseline. Within each variable, levels run l00 (top) to "
                 "l17 (surface).", fontsize=10, color=INK, y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_z3(names, E, path):
    """Final-decade Z3 error at every level, l00 (top) to l17 (surface); l15-l17 are computed, not learned."""
    sc = lc.scale(names)
    yrs = np.asarray(la.YEARS)
    sel = (yrs >= SPAN[0]) & (yrs <= SPAN[1])
    lev = [n for n in names if n.startswith("Z3_l")]
    k = np.arange(len(lev))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, g in zip(axes, GROUPS):
        ax.axvspan(len(lev) - 3.5, len(lev) - 0.5, color="#f1f0ec", zorder=0)
        ax.text(len(lev) - 2, 0.97, "computed from\ntemperature\n(not learned)", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=INK2)
        for arm in GROUPS[g]:
            e = E[arm][1]
            v = [float(np.nanmedian(np.nanmean(e[:, sel, names.index(n)], axis=1)) * sc[names.index(n)]) for n in lev]
            ax.plot(k, v, color=COLOR[role(arm)], linewidth=1.6, marker="o", markersize=4, label=label(arm))
        ax.set_xticks(k)
        ax.set_xticklabels([n.replace("Z3_", "") for n in lev], fontsize=7.5)
        ax.set_yscale("log")
        ax.set_title(CKPT_LABEL[g], fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("Z3 level (l00 = model top, l17 = nearest the surface)", fontsize=8, color=INK2)
        style(ax)
    axes[0].set_ylabel("final-decade error, m (log scale)", fontsize=8, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Geopotential height (Z3) error by level, 2065-74, median of 8 rollouts. In all three runs Z3_l15-l17 "
                 "are not predicted by the network: they are recomputed from temperature at every step (hydrostatic).",
                 fontsize=9.5, color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


VERDICT = {"LOWER": "better", "HIGHER": "worse", "NS": "no clear change", "INSUFFICIENT": "too few members"}


def write_tables(names, E, P, tdir):
    cols = ["channel"]
    for a, b in PAIRS:
        k = "%s, %s" % (label(a), CKPT_LABEL[ckpt(a)])
        cols += [k + ": change %", k + ": CI lo %", k + ": CI hi %", k + ": class"]
    rows = []
    for i, c in enumerate(names):
        r = [c]
        for pr in PAIRS:
            t = P[pr][i]
            r += ["%+.2f" % (100 * t["mean"]), "%+.2f" % (100 * t["ci"][0]) if t["ci"] else "",
                  "%+.2f" % (100 * t["ci"][1]) if t["ci"] else "", VERDICT[t["cls"]]]
        rows.append(r)
    with open(tdir / "paired_change_final_decade.csv", "w", newline="") as f:
        csv.writer(f).writerows([cols] + rows)
    md = ["# Change in each channel's 30-year error vs Baseline, final decade 2065-74, all 99 channels", "",
          "Each cell: mean change over 8 rollouts paired by start date, [95% CI], and the verdict. Negative = better "
          "than Baseline. Z3_l15-l17 are computed from temperature in all three runs (not learned).", "",
          "| channel | " + " | ".join("%s<br>%s" % (label(a), CKPT_LABEL[ckpt(a)]) for a, _ in PAIRS) + " |",
          "|---|" + "---|" * len(PAIRS)]
    for i, c in enumerate(names):
        cells = []
        for pr in PAIRS:
            t = P[pr][i]
            ci = "[%+.1f, %+.1f]" % (100 * t["ci"][0], 100 * t["ci"][1]) if t["ci"] else ""
            cells.append("%+.1f%% %s %s" % (100 * t["mean"], ci, VERDICT[t["cls"]]))
        md.append("| %s%s | %s |" % (c, " (from T)" if c in Z3_DIAG else "", " | ".join(cells)))
    open(tdir / "paired_change_final_decade.md", "w").write("\n".join(md) + "\n")

    sc = lc.scale(names)
    yrs = np.asarray(la.YEARS)
    spans = {"2045-49": (2045, 2049), "2065-74": SPAN}
    head = ["PS", "Z3_l12", "TREFHT", "RHREFHT", "PSL", "TMQ", "PRECT", "FSNT", "FSNTOA", "T_l17", "U_l17", "U_l04"]
    hrows, mdl = [], ["# 30-year error by run: median over 8 rollouts of the yearly-map error vs the 2015-2044 "
                      "climate (lower is better)", "",
                      "| run | checkpoint | years | " + " | ".join("%s (%s)" % (c, la.UNIT.get(c, (1, "pack"))[1]) for c in head)
                      + " |", "|---|---|---|" + "---|" * len(head)]
    for arm in ARMS:
        e = E[arm][1]
        for sp, (y0, y1) in spans.items():
            sel = (yrs >= y0) & (yrs <= y1)
            lv = [float(np.nanmedian(np.nanmean(e[:, sel, names.index(c)], axis=1)) * sc[names.index(c)])
                  for c in head]
            hrows.append([label(arm), CKPT_LABEL[ckpt(arm)], ARMS[arm], sp] + ["%.4g" % v for v in lv])
            mdl.append("| %s | %s | %s | %s |" % (label(arm), CKPT_LABEL[ckpt(arm)], sp,
                                                   " | ".join("%.3g" % v for v in lv)))
        np.savez_compressed(tdir / ("annual_rmse_%s.npz" % ARMS[arm]), rmse=e * sc[None, None], years=yrs,
                            channels=np.array(names), members=np.array(E[arm][0]))
    with open(tdir / "annual_rmse_headline.csv", "w", newline="") as f:
        csv.writer(f).writerows([["run", "checkpoint", "code name", "years"] + head] + hrows)
    open(tdir / "annual_rmse_headline.md", "w").write("\n".join(mdl) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    out = Path(p.parse_args().out_dir)
    fdir, tdir = out / "figures", out / "tables"
    fdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    names, E, rep = load_all()
    bad = {a: v for a, v in rep.items() if not v <= lc.REPRO_TOL}
    if bad:
        print("ERROR EZ_FIGURES_F0 repro %s" % bad)
        return 1
    P = paired_all(names, E)
    worst = check_against_compare(names, P, out)
    print("F0 repro max %.1e | F1 paired vs compare max abs %.1e" % (max(rep.values()), worst))
    if worst > 1e-9:
        print("ERROR EZ_FIGURES_F1 %.3e" % worst)
        return 1
    for g in GROUPS:
        fig_series(names, E, g, fdir / ("annual_rmse_%s.png" % g))
    fig_paired(names, P, fdir / "paired_change_final_decade.png")
    fig_z3(names, E, fdir / "z3_by_level.png")
    write_tables(names, E, P, tdir)
    print("EZ_FIGURES_OK out=%s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
