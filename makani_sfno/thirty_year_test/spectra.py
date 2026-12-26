#!/usr/bin/env python3
"""Spatial power spectra of 30-year simulations, against E3SM.

Pre-registration: makani_sfno/docs/2026-12-26_spectra_prereg.md. The spectra are measured while a simulation runs
(thirty_year_rollout.py --spectra-out), from every 9th 6-hourly frame of each year, so no large files are kept. For
each field and 5-year block they hold
    P(l)  the sum over m of |a_lm|^2, averaged over the frames (total power);
    A(lm) the mean coefficients, whose power S(l) is that of the block-mean field (stationary power).
T(l) = P(l) - S(l) is the transient power, the weather. Model / E3SM ratios are taken over bands of degrees.

The pack's rows sit at 89.5, 88.5, ... degrees with no row at a pole. The latitude integral therefore uses Fejer's
first rule, which is exact for polynomials up to degree 179: degrees up to 89 are exact for a field without power above
90. torch-harmonics' "equiangular" grid assumes rows at the poles and would misplace every row.

Modes (on a compute node, in the makani Python environment):
    python spectra.py --selftest
    python spectra.py --build-ref --pack PACK --ref-dir DIR [--workers N]    # E3SM 2015-2044, once
    python spectra.py --check FILE [--expect-blocks N] [--expect-frames N]   # one simulation's file
    python spectra.py --score --ref-dir DIR --out-dir DIR --model LABEL FILE... [--model LABEL FILE...]

Success lines: SPECTRA_SELFTEST_OK, SPECTRA_REF_OK, SPECTRA_RUN_OK, SPECTRA_OK. A failure prints one ERROR line.
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

FPY = 1460                                   # 6-hourly frames in the data's 365-day year
EVERY = 9                                    # frames of a year that are used: 0, 9, 18, ... (all four times of day)
PER_YEAR = len(range(0, FPY, EVERY))         # 163
BLOCK_YEARS = 5
FIRST_YEAR = 2045                            # first scored model year
REF_YEARS = tuple(range(2015, 2045))
BANDS = {"10-39": (10, 39), "40-59": (40, 59), "60-88": (60, 88)}      # inclusive degrees
T3_BAND = (61, 88)
STEP_BANDS = ((60, 64), (55, 59))            # the step at the network's cut-off, degree 60
LOW, HIGH = 0.9, 1.1
LATE_BLOCKS = (4, 5)                         # years 21-30
SPREAD_MAX = 0.05                            # E3SM's own block spread above which a PRECT band is not classed
SHOWN = ("PRECT", "TREFHT", "U10", "PSL", "TMQ", "U_l12", "T_l12", "Z3_l12", "RELHUM_l12")


def _err(msg):
    print("ERROR " + msg, flush=True)
    return 1


# --- the transform ---------------------------------------------------------------------------------------------------

def nodes_and_weights(nlat):
    """Colatitudes (j + 1/2) pi / nlat and Fejer's first-rule weights for the integral over cos(colatitude)."""
    th = (np.arange(nlat) + 0.5) * math.pi / nlat
    k = np.arange(1, (nlat - 1) // 2 + 1)
    w = 2.0 / nlat * (1.0 - 2.0 * (np.cos(2.0 * np.outer(th, k)) / (4.0 * k ** 2 - 1.0)).sum(axis=1))
    return th, w


def legendre(nlat, lmax, mmax):
    """Orthonormal associated Legendre functions, (m, l, lat), with the integral of |Y_lm|^2 over the sphere = 1."""
    th, _ = nodes_and_weights(nlat)
    c, s = np.cos(th), np.sin(th)
    P = np.zeros((mmax, lmax, nlat))
    pmm = np.full(nlat, 1.0 / math.sqrt(4.0 * math.pi))
    for m in range(mmax):
        if m > 0:
            pmm = -math.sqrt((2 * m + 1) / (2.0 * m)) * s * pmm
        P[m, m] = pmm
        if m + 1 < lmax:
            P[m, m + 1] = math.sqrt(2 * m + 3) * c * pmm
        for deg in range(m + 2, lmax):
            a = math.sqrt((4.0 * deg * deg - 1.0) / (deg * deg - m * m))
            b = math.sqrt(((deg - 1.0) ** 2 - m * m) / (4.0 * (deg - 1.0) ** 2 - 1.0))
            P[m, deg] = a * (c * P[m, deg - 1] - b * P[m, deg - 2])
    return P


class SHT:
    """Forward spherical-harmonic transform of (..., lat, lon) fields on cell-centred rows, in float64."""

    def __init__(self, nlat=180, nlon=360, device="cpu"):
        self.nlat, self.nlon = nlat, nlon
        self.lmax = self.mmax = nlat                         # degrees and orders 0 .. nlat-1
        self.P = torch.from_numpy(legendre(nlat, self.lmax, self.mmax)).to(device)
        self.w = torch.from_numpy(nodes_and_weights(nlat)[1]).to(device)
        self.Pw = self.P * self.w

    def __call__(self, x):
        if tuple(x.shape[-2:]) != (self.nlat, self.nlon):
            raise ValueError("SPECTRA_GRID %s, want (..., %d, %d)" % (tuple(x.shape), self.nlat, self.nlon))
        f = 2.0 * math.pi * torch.fft.rfft(x.double(), dim=-1, norm="forward")[..., :self.mmax]
        re = torch.einsum("...km,mlk->...lm", f.real, self.Pw)
        im = torch.einsum("...km,mlk->...lm", f.imag, self.Pw)
        return torch.complex(re, im)

    def inverse(self, a):
        """The field with coefficients a (..., l, m). Used by the self-test."""
        g = torch.complex(torch.einsum("...lm,mlk->...km", a.real, self.P),
                          torch.einsum("...lm,mlk->...km", a.imag, self.P))
        pad = torch.zeros(g.shape[:-1] + (self.nlon // 2 + 1 - self.mmax,), dtype=g.dtype, device=g.device)
        return torch.fft.irfft(torch.cat([g, pad], dim=-1), n=self.nlon, dim=-1, norm="forward")


def power(a):
    """P(l) = |a_l0|^2 + 2 * sum over m >= 1 of |a_lm|^2, for torch or numpy coefficients (..., l, m)."""
    q = a.real ** 2 + a.imag ** 2
    return q[..., 0] + 2.0 * q[..., 1:].sum(-1)


class Accumulator:
    """Sums of power and coefficients of (field, lat, lon) frames, per block."""

    def __init__(self, sht):
        self.sht = sht
        self.P, self.A, self.n = {}, {}, {}

    def add(self, block, x):
        x = x.double()
        x = x - x.mean(dim=(-2, -1), keepdim=True)            # only changes degree 0, which is not used
        a = self.sht(x)
        if block not in self.n:
            self.P[block], self.A[block], self.n[block] = power(a), a, 1
        else:
            self.P[block] += power(a)
            self.A[block] += a
            self.n[block] += 1

    def arrays(self):
        b = sorted(self.n)
        return dict(blocks=np.array(b), n=np.array([self.n[k] for k in b]),
                    P=np.stack([(self.P[k] / self.n[k]).cpu().numpy() for k in b]),
                    A=np.stack([(self.A[k] / self.n[k]).cpu().numpy().astype(np.complex64) for k in b]))


def save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem + ".partial.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# --- the model: measured while it runs -------------------------------------------------------------------------------

class SpectraWriter:
    """Receives every kept lead of a simulation and accumulates the sampled frames; finish() writes one npz file."""

    def __init__(self, path, *, channel_names, start, H, W, device):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.names, self.start = list(channel_names), tuple(start)
        self.acc = Accumulator(SHT(H, W, device))

    def update(self, k, pred_z, out_scale):
        a = self.start[1] + k
        year, frame = self.start[0] + a // FPY, a % FPY
        if year < FIRST_YEAR or frame % EVERY:
            return
        # The offset out_bias only changes degree 0, so it is left out.
        self.acc.add((year - FIRST_YEAR) // BLOCK_YEARS, pred_z[0].double() * out_scale[0].double())

    def finish(self, status):
        d = self.acc.arrays()
        save_npz(self.path, names=np.array(self.names), status=status, **d)
        print("SPECTRA_WRITTEN blocks=%s frames=%s status=%s path=%s"
              % (d["blocks"].tolist(), d["n"].tolist(), status, self.path), flush=True)


def check(path, expect_blocks, frames):
    path = Path(path)
    if not path.is_file():
        return _err("SPECTRA_MISSING %s" % path)
    d = np.load(path)
    if str(d["status"]) != "complete":
        return _err("SPECTRA_INCOMPLETE %s status=%s" % (path.name, d["status"]))
    if len(d["blocks"]) != expect_blocks or set(d["n"].tolist()) != {frames}:
        return _err("SPECTRA_FRAMES %s blocks=%s n=%s want %d blocks of %d"
                    % (path.name, d["blocks"].tolist(), d["n"].tolist(), expect_blocks, frames))
    if not (np.isfinite(d["P"]).all() and np.isfinite(d["A"]).all()):
        return _err("SPECTRA_NONFINITE %s" % path.name)
    print("SPECTRA_RUN_OK %s blocks=%d frames=%d fields=%d" % (path.name, expect_blocks, frames, len(d["names"])))
    return 0


# --- E3SM ------------------------------------------------------------------------------------------------------------

def _ref_worker(rank, world, jobs, ref_dir, names):
    import h5py

    ngpu = torch.cuda.device_count()
    dev = "cuda:%d" % (rank % ngpu) if ngpu else "cpu"
    torch.set_num_threads(1)
    sht = SHT(180, 360, dev)
    for year, path in jobs[rank::world]:
        t0, acc = time.time(), Accumulator(sht)
        with h5py.File(path, "r") as f:
            st, di = f["fields_state"], f["fields_diagnostic"]
            if st.shape[0] != FPY:
                raise ValueError("SPECTRA_REF_YEAR %d has %d frames" % (year, st.shape[0]))
            for i in range(0, FPY, EVERY):
                x = np.concatenate([np.asarray(st[i], np.float32), np.asarray(di[i], np.float32)])
                if not np.isfinite(x).all():
                    raise ValueError("SPECTRA_REF_NONFINITE %d frame %d" % (year, i))
                acc.add(year, torch.from_numpy(x).to(dev))
        d = acc.arrays()
        save_npz(Path(ref_dir) / ("year_%d.npz" % year), names=np.array(names), **d)
        print("ref %d: %d frames in %.0f s" % (year, d["n"][0], time.time() - t0), flush=True)


def build_ref(pack, ref_dir, workers):
    import torch.multiprocessing as mp

    pack, ref_dir = Path(pack), Path(ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    c = json.load(open(pack / "metadata" / "data.json"))["coords"]
    names = list(c["channel_state"]) + list(c["channel_diagnostic"])
    if not np.allclose(np.asarray(c["lat"], float), 89.5 - np.arange(180)):
        return _err("SPECTRA_REF_LAT rows are not 89.5, 88.5, ...: %s" % c["lat"][:3])
    jobs = [(y, str(pack / "train" / ("%d.h5" % y))) for y in REF_YEARS
            if not (ref_dir / ("year_%d.npz" % y)).is_file()]
    t0 = time.time()
    if jobs:
        w = min(workers, len(jobs))
        mp.spawn(_ref_worker, args=(w, jobs, str(ref_dir), names), nprocs=w, join=True)
    P, A, n = [], [], []
    for b in range(0, len(REF_YEARS), BLOCK_YEARS):
        ds = [np.load(ref_dir / ("year_%d.npz" % y)) for y in REF_YEARS[b:b + BLOCK_YEARS]]
        if any(d["n"].tolist() != [PER_YEAR] for d in ds):
            return _err("SPECTRA_REF_FRAMES block from %d" % REF_YEARS[b])
        P.append(np.mean([d["P"][0] for d in ds], axis=0))
        A.append(np.mean([d["A"][0] for d in ds], axis=0))
        n.append(BLOCK_YEARS * PER_YEAR)
    save_npz(ref_dir / "ref.npz", names=np.array(names), blocks=np.arange(len(P)), n=np.array(n), P=np.stack(P),
             A=np.stack(A), status="complete")
    print("SPECTRA_REF_OK years=%d-%d frames=%d fields=%d seconds=%.0f"
          % (REF_YEARS[0], REF_YEARS[-1], sum(n), len(names), time.time() - t0))
    return 0


# --- scoring ---------------------------------------------------------------------------------------------------------

def band_sum(p, band):
    return p[..., band[0]:band[1] + 1].sum(-1)


def total_and_transient(path, want):
    """Total and transient power (block, field, degree) of one file, for the fields in want."""
    d = np.load(path)
    names = [str(x) for x in d["names"]]
    i = [names.index(x) for x in want]
    P, S = d["P"][:, i], power(d["A"][:, i].astype(np.complex128))
    n = d["n"][:, None, None].astype(float)
    return P, (P - S) * n / (n - 1.0)                         # the mean of n frames keeps 1/n of the transient power


def classify(r):
    """The class of one field from its three transient band ratios (10-39, 40-59, 60-88)."""
    s = "".join("D" if x < LOW else "E" if x > HIGH else "O" for x in r)
    if s == "OOO":
        return "NO_DEFICIT"
    if s[0] == "D":
        return "BROAD"
    if s == "OOD":
        return "FROM_60"
    if s[:2] == "OD":
        return "FROM_40"
    return "EXCESS" if "D" not in s else "MIXED"


def field_class(name):
    return name.split("_l")[0] if "_l" in name else ("PRECT" if name == "PRECT" else "surface")


def score(ref_dir, out_dir, models):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [str(x) for x in np.load(models[0][1][0])["names"]]
    rP, rT = total_and_transient(Path(ref_dir) / "ref.npz", names)
    eP, eT = rP.mean(0), rT.mean(0)
    # E3SM's own spread: the largest departure of a 5-year block from the mean of the six.
    spread = {b: np.abs(band_sum(rT, bd) / band_sum(eT, bd) - 1.0).max(0) for b, bd in BANDS.items()}
    late, res, curves = list(LATE_BLOCKS), {}, {}
    for label, files in models:
        X = [total_and_transient(f, names) for f in files]
        P, T = np.stack([x[0] for x in X]), np.stack([x[1] for x in X])         # (sim, block, field, degree)
        mP, mT = P[:, late].mean((0, 1)), T[:, late].mean((0, 1))
        curves[label] = mT / eT
        R = {b: band_sum(mT, bd) / band_sum(eT, bd) for b, bd in BANDS.items()}
        sims = {b: band_sum(T[:, late].mean(1), bd) / band_sum(eT, bd) for b, bd in BANDS.items()}
        hi, lo = (band_sum(mT, bd) / band_sum(eT, bd) for bd in STEP_BANDS)
        t3 = band_sum(mP, T3_BAND) / band_sum(eP, T3_BAND)
        t3b = np.abs(np.log(band_sum(P[:, 0].mean(0), T3_BAND) / band_sum(P[:, 5].mean(0), T3_BAND)))
        fields = {}
        for i, f in enumerate(names):
            r = [float(R[b][i]) for b in BANDS]
            fields[f] = dict(zip(BANDS, r), cls=classify(r), step60=float(hi[i] / lo[i]), total_61_88=float(t3[i]),
                             abs_ln_early_late=float(t3b[i]),
                             sim_range={b: [float(sims[b][:, i].min()), float(sims[b][:, i].max())] for b in BANDS})
        res[label] = dict(n_sims=len(files), fields=fields, t3a_median=float(np.median(t3)),
                          t3b_median=float(np.median(t3b)))
    labels = [m[0] for m in models]
    verdict = {}
    for f in names:
        cl = {res[k]["fields"][f]["cls"] for k in labels}
        verdict[f] = cl.pop() if len(cl) == 1 else "SEEDS_DISAGREE"
    if "PRECT" in names and max(spread[b][names.index("PRECT")] for b in BANDS) > SPREAD_MAX:
        verdict["PRECT"] = "NOT_CLASSED_E3SM_SPREAD"
    t3 = None
    if len(labels) == 2:
        l0, l1 = (np.log([res[k]["fields"][f]["total_61_88"] for f in names]) for k in labels)
        u = float(np.sqrt(np.mean((l1 - l0) ** 2)))
        D = float(np.mean([abs(math.log(res[k]["t3a_median"])) for k in labels]))
        t3 = dict(u=u, D_dec=D, closer_bar=D - 2 * u, not_farther_bar=D + 2 * u)
    block_spread = {f: {b: float(spread[b][i]) for b in BANDS} for i, f in enumerate(names)}
    with open(out_dir / "spectra.json", "w") as fh:
        json.dump(dict(bands=BANDS, bars=[LOW, HIGH], verdict=verdict, models=res, t3_margin=t3,
                       e3sm_block_spread=block_spread), fh, indent=1)
    np.savez(out_dir / "spectra_curves.npz", names=np.array(names), e3sm_transient=eT, e3sm_total=eP,
             **{"ratio_" + k: v for k, v in curves.items()})
    _write_summary(out_dir / "summary.md", names, labels, res, block_spread, verdict)
    _figure(out_dir / "spectra.png", names, curves, labels)

    for k in labels:
        q = res[k]["fields"]["PRECT"]
        print("PRECT %-8s %s step60=%.3f class=%s" % (k, " ".join("%s=%.3f" % (b, q[b]) for b in BANDS), q["step60"],
                                                    q["cls"]))
    print("PRECT verdict=%s; E3SM block spread %s" % (verdict["PRECT"], " ".join(
        "%s=%.1f%%" % (b, 100 * block_spread["PRECT"][b]) for b in BANDS)))
    for c in ("surface", "T", "U", "V", "Z3", "RELHUM"):
        fs = [f for f in names if field_class(f) == c]
        print("median %-8s" % c + "; ".join("%s %s" % (k, " ".join(
            "%.3f" % np.median([res[k]["fields"][f][b] for f in fs]) for b in BANDS)) for k in labels))
    print("classes over %d fields: %s" % (len(names), {c: list(verdict.values()).count(c)
                                                      for c in sorted(set(verdict.values()))}))
    print("T3 " + "; ".join("%s a=%.3f b=%.3f" % (k, res[k]["t3a_median"], res[k]["t3b_median"]) for k in labels)
          + ("" if t3 is None else "; u=%.4f D_dec=%.4f" % (t3["u"], t3["D_dec"])))
    print("SPECTRA_OK out=%s" % out_dir)
    return 0


def _write_summary(path, names, labels, res, spread, verdict):
    def cell(f, k):
        return " / ".join("%.2f" % res[m]["fields"][f][k] for m in labels)

    lines = ["# Transient power, model / E3SM, years 21-30", "",
             "The bands are spherical-harmonic degrees. Numbers in a cell are, in order: %s." % ", ".join(labels), "",
             "| field | 10-39 | 40-59 | 60-88 | step at 60 | E3SM block spread, 60-88 | class |",
             "|---|---|---|---|---|---|---|"]
    for f in [x for x in SHOWN if x in names] + [x for x in names if x not in SHOWN]:
        lines.append("| %s | %s | %s | %s | %s | %.1f %% | %s |" % (
            f, cell(f, "10-39"), cell(f, "40-59"), cell(f, "60-88"), cell(f, "step60"), 100 * spread[f]["60-88"],
            verdict[f]))
    path.write_text("\n".join(lines) + "\n")


def _figure(path, names, curves, labels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, sharey=True, layout="constrained")
    for ax, f in zip(axes.flat, [x for x in SHOWN if x in names]):
        i = names.index(f)
        for k, col in zip(labels, ("#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a")):
            r = curves[k][i]
            ax.plot(np.arange(1, 89), r[1:89], color=col, lw=1.8, label=k)
            ax.plot(np.arange(88, len(r)), r[88:], color=col, lw=0.9, alpha=0.45)
        ax.axhline(1.0, color="#52514e", lw=0.8)
        ax.axhspan(LOW, HIGH, color="#52514e", alpha=0.10, lw=0)
        ax.axvline(60, color="#52514e", lw=0.8, ls=":")
        ax.set(title=f, xscale="log", ylim=(0, 1.6), xlim=(1, 179))
    for ax in axes[-1]:
        ax.set_xlabel("spherical-harmonic degree")
    for ax in axes[:, 0]:
        ax.set_ylabel("model / E3SM")
    axes.flat[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Transient power, years 21-30 (dotted: the network's cut-off; band: 0.9-1.1; faint: approximate)")
    fig.savefig(path, dpi=130)


# --- self-test -------------------------------------------------------------------------------------------------------

def selftest():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sht = SHT(180, 360, dev)
    th = torch.from_numpy(nodes_and_weights(180)[0]).to(dev)[:, None]
    ph = (torch.arange(360, dtype=torch.float64, device=dev) + 0.5) * math.pi / 180.0
    # 1. Single harmonics: cos(colatitude) has power 4 pi / 3, all in degree 1; sin^50 cos(50 lon) is all degree 50. The
    #    integral is exact while the two degrees add up to at most 179, so no power may appear up to degree 179 - l.
    p = power(sht(torch.cos(th).expand(180, 360)))
    stray = torch.cat([p[:1], p[2:179]]).sum().item()
    if abs(p[1].item() - 4 * math.pi / 3) > 1e-10 or stray > 1e-20:
        return _err("SPECTRA_SELFTEST degree 1: %r, stray power %.1e" % (p[1].item(), stray))
    x = torch.sin(th) ** 50 * torch.cos(50 * ph)
    p = power(sht(x))
    stray = torch.cat([p[:50], p[51:130]]).sum().item()
    if stray > 1e-20 * p[50].item():
        return _err("SPECTRA_SELFTEST degree 50, stray power %.1e of %.1e" % (stray, p[50].item()))
    # 2. Parseval, against a plain area integral of x^2 with weights sin(colatitude), not the transform's own.
    area = (torch.sin(th) * x ** 2).sum().item() * (math.pi / 180) * (2 * math.pi / 360)
    if abs(p[:130].sum().item() / area - 1) > 1e-6:
        return _err("SPECTRA_SELFTEST Parseval %r vs %r" % (p[:130].sum().item(), area))
    # 3. Random coefficients up to degree 89 come back.
    g = torch.Generator(device=dev).manual_seed(0)
    deg = torch.arange(180, dtype=torch.float64, device=dev)
    tri = (deg[:, None] >= deg[None, :]).double()

    def rand(n, slope, cut):                                  # coefficients (n, l, m) with P(l) ~ l^-slope below cut
        a = torch.complex(torch.randn(n, 180, 180, generator=g, dtype=torch.float64, device=dev),
                          torch.randn(n, 180, 180, generator=g, dtype=torch.float64, device=dev))
        a[..., 0] = a[..., 0].real * math.sqrt(2.0) + 0j
        amp = torch.where((deg >= 1) & (deg < cut), deg.clamp(min=1.0) ** (-(slope + 1) / 2), torch.zeros_like(deg))
        return a * tri * amp[:, None]

    a = rand(1, 2.0, 90)
    err = (sht(sht.inverse(a))[..., :90, :] - a[..., :90, :]).abs().max().item() / a.abs().max().item()
    if err > 1e-9:
        return _err("SPECTRA_SELFTEST round trip %.1e" % err)
    # 4. Aliasing: power at degrees 90-179 changes no band by more than 5 % for a rain-like (shallow) spectrum.
    a = rand(20, 1.0, 180)
    got, want = power(sht(sht.inverse(a))).mean(0).cpu().numpy(), power(a).mean(0).cpu().numpy()
    alias = {b: band_sum(got, bd) / band_sum(want, bd) - 1 for b, bd in BANDS.items()}
    print("self-test: round trip %.1e; aliasing %s; device %s"
          % (err, " ".join("%s %+.1f%%" % (b, 100 * v) for b, v in alias.items()), dev), flush=True)
    if max(abs(v) for v in alias.values()) > 0.05:
        return _err("SPECTRA_SELFTEST aliasing above 5 %")
    # 5. Known filters give the known class and ratio, under a strong stationary field.
    base, still = rand(200, 1.0, 180), 30 * rand(1, 1.0, 180)[0]
    one = torch.ones_like(deg)
    cases = {"NO_DEFICIT": one, "FROM_60": torch.where(deg >= 60, 0.8 * one, one),
             "FROM_40": torch.where(deg >= 40, 0.8 * one, one), "BROAD": 0.8 * one,
             "EXCESS": torch.where(deg >= 60, 1.2 * one, one)}
    T = {}
    for k, f in cases.items():
        acc = Accumulator(sht)
        for i in range(200):
            acc.add(0, sht.inverse(base[i] * f[:, None] + still)[None])
        d = acc.arrays()
        T[k] = (d["P"] - power(d["A"].astype(np.complex128)))[0, 0]
    for k in cases:
        r = [band_sum(T[k], bd) / band_sum(T["NO_DEFICIT"], bd) for bd in BANDS.values()]
        if classify(r) != k:
            return _err("SPECTRA_SELFTEST class %s read as %s, ratios %s" % (k, classify(r), np.round(r, 3)))
        if k == "FROM_60" and abs(r[2] - 0.64) > 0.02:
            return _err("SPECTRA_SELFTEST filter ratio %.3f, want 0.64" % r[2])
    # 6. The writer takes frames 0, 9, ... of each year from 2045 on, and only those.
    with tempfile.TemporaryDirectory() as tmp:
        w = SpectraWriter(Path(tmp) / "a.npz", channel_names=["X"], start=(2044, 1450), H=180, W=360, device=dev)
        seen = []
        w.acc.add = lambda b, v: seen.append((b, v[0, 0, 0].item()))
        for k in range(1, 10 + 6 * FPY):
            w.update(k, torch.full((1, 1, 1, 1), float(k), device=dev), torch.full((1, 1, 1, 1), 2.0, device=dev))
        want = [(y // BLOCK_YEARS, 2.0 * (10 + FPY * y + f)) for y in range(6) for f in range(0, FPY, EVERY)]
        if seen != want:
            return _err("SPECTRA_SELFTEST sampling %d frames, want %d" % (len(seen), len(want)))
    print("SPECTRA_SELFTEST_OK")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--build-ref", action="store_true")
    p.add_argument("--check")
    p.add_argument("--score", action="store_true")
    p.add_argument("--pack")
    p.add_argument("--ref-dir")
    p.add_argument("--out-dir")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--expect-blocks", type=int, default=6)
    p.add_argument("--expect-frames", type=int, default=BLOCK_YEARS * PER_YEAR)
    p.add_argument("--model", action="append", nargs="+", metavar="LABEL FILE", default=[])
    a = p.parse_args()
    if a.selftest:
        return selftest()
    if a.build_ref:
        return build_ref(a.pack, a.ref_dir, a.workers)
    if a.check:
        return check(a.check, a.expect_blocks, a.expect_frames)
    if a.score:
        return score(a.ref_dir, a.out_dir, [(m[0], m[1:]) for m in a.model])
    p.error("choose a mode")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one line that can be searched for, then the traceback
        print("ERROR SPECTRA_FAILED %s: %s" % (type(exc).__name__, (str(exc).splitlines() or [""])[0][:300]), flush=True)
        raise
