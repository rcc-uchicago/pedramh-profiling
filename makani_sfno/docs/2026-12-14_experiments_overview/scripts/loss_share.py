#!/usr/bin/env python3
"""loss_share.py — how much each of the 99 fields counts in the training loss under equal weights (descriptive).

    loss_share.py --out-dir <dir>          PASS = LOSS_SHARE_OK

Source: the 11-05 Z3 information study, experiment E1 (job 7824590), which measured each output field's share of the
training loss for the first 30-year baseline (dry-air constraint in training, no height fix, epoch 16), averaged over
its 5-step training forecasts: z3_information_2026-11-05/out_7824590/e1/results.json, loss.share_by_channel. Gate L0:
the shares sum to 1 within 1e-9 and reproduce loss.share_by_group (PS, T, RELHUM, wind) within 1e-9.
Writes tables/loss_share_by_field.{md,csv} and figures/loss_share_by_field.png.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SRC = Path("/eagle/projects/lighthouse-uchicago/members/mehta5/runs/makani_eval/z3_information_2026-11-05/"
           "out_7824590/e1/results.json")
SURFACE = [("PS", "surface pressure"), ("PSL", "sea-level pressure"), ("TREFHT", "2-m temperature"),
           ("RHREFHT", "2-m relative humidity"), ("U10", "10-m wind speed"), ("TMQ", "column water vapour"),
           ("FSNT", "net solar flux, model top"), ("FSNTOA", "net solar flux, top of atmosphere"),
           ("PRECT", "precipitation")]
VARS = [("U", "east-west wind"), ("V", "north-south wind"), ("RELHUM", "relative humidity"), ("T", "temperature"),
        ("Z3", "geopotential height")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"U": "#2a78d6", "V": "#2a78d6", "RELHUM": "#1baf7a", "T": "#eb6834", "Z3": "#52514e"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out-dir", required=True)
    out = Path(a.parse_args().out_dir)
    r = json.load(open(SRC))
    sh = r["loss"]["share_by_channel"]
    grp = r["loss"]["share_by_group"]
    tot = sum(sh.values())
    lv = lambda v: [sh["%s_l%02d" % (v, k)] for k in range(18)]
    checks = {"sum": abs(tot - 1), "PS": abs(sh["PS"] - grp["PS"]), "T": abs(sum(lv("T")) - grp["T"]),
              "RELHUM": abs(sum(lv("RELHUM")) - grp["RELHUM"]), "UV": abs(sum(lv("U")) + sum(lv("V")) - grp["UV"])}
    if max(checks.values()) > 1e-9:
        print("ERROR LOSS_SHARE_L0 %s" % checks)
        return 1
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    rows = [(n, d, sh[c]) for c, d in SURFACE for n in [c]]
    for v, d in VARS:
        for k in range(18):
            rows.append(("%s_l%02d" % (v, k), "%s, level %d" % (d, k), sh["%s_l%02d" % (v, k)]))
    with open(out / "tables" / "loss_share_by_field.csv", "w", newline="") as f:
        csv.writer(f).writerows([["field", "description", "share of training loss"]] +
                                [[n, d, "%.6g" % s] for n, d, s in rows])
    md = ["# How much each field counts in training: share of the loss under equal weights", "",
          "Measured on the first 30-year baseline (dry-air constraint in training, no height fix, epoch 16), averaged "
          "over its 5-step training forecasts (11-05 Z3 information study, job 7824590). Every field has the same "
          "weight, 1/99 = 1.01%; the share is how much of the actual loss it makes up.", "",
          "| field | share of the loss | compared with an equal 1/99 share |", "|---|---|---|"]
    for n, d, s in sorted(rows, key=lambda x: -x[2]):
        md.append("| %s (`%s`) | %.4f%% | %.2g× |" % (d, n, 100 * s, s * 99))
    open(out / "tables" / "loss_share_by_field.md", "w").write("\n".join(md) + "\n")

    fig, axs = plt.subplots(1, 2, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1, 2.6]})
    eq = 100 / 99
    ax = axs[0]
    y = np.arange(len(SURFACE))[::-1]
    vals = [100 * sh[c] for c, _ in SURFACE]
    ax.barh(y, vals, color="#52514e", height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v * 1.15, yi, ("%.2g%%" % v) if v >= 0.01 else ("%.4f%%" % v), va="center", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(right=60)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s (%s)" % (d, c) for c, d in SURFACE], fontsize=8)
    ax.axvline(eq, color=INK, linewidth=0.9, linestyle="--")
    ax.set_title("(a) Single-level fields", fontsize=9.5, color=INK, loc="left")
    ax.set_xlabel("share of the training loss (%), log scale", fontsize=8, color=INK2)
    ax = axs[1]
    for v, d in VARS:
        ax.plot(range(18), [100 * s_ for s_ in lv(v)], marker="o", markersize=4, linewidth=1.6, color=COL[v],
                linestyle="--" if v == "V" else "-", label="%s (%s_l00 to %s_l17)" % (d, v, v))
    ax.axhline(eq, color=INK, linewidth=0.9, linestyle=":", label="equal share: 1/99 = 1.01%")
    ax.set_yscale("log")
    ax.set_xticks(range(18))
    ax.set_xlabel("model level (0 = top of the model, 17 = next to the ground)", fontsize=8, color=INK2)
    ax.set_ylabel("share of the training loss at that level (%), log scale", fontsize=8, color=INK2)
    ax.set_title("(b) Fields on 18 levels: one point per level", fontsize=9.5, color=INK, loc="left")
    ax.legend(title="variable (code)", title_fontsize=8, frameon=False, fontsize=8, loc="center left",
              bbox_to_anchor=(1.01, 0.5))
    for ax in axs:
        ax.grid(True, color=GRID, linewidth=0.6, which="both")
        ax.set_axisbelow(True)
        for sd in ("top", "right"):
            ax.spines[sd].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=7.5)
    fig.suptitle("Share of the training loss made up by each of the 99 output fields when every field has the same "
                 "weight (1/99)\nMeasured on the model with the dry-air constraint in training, no height fix, epoch 16. "
                 "The dashed line in (a) and the dotted line in (b) mark an equal share.",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "figures" / "loss_share_by_field.png", dpi=150)
    plt.close(fig)
    top = sorted(rows, key=lambda x: -x[2])
    print("top3 %s | bottom3 %s" % (", ".join("%s %.2f%%" % (n, 100 * s) for n, _, s in top[:3]),
                                    ", ".join("%s %.5f%%" % (n, 100 * s) for n, _, s in top[-3:])))
    print("LOSS_SHARE_OK n=%d out=%s" % (len(rows), out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
