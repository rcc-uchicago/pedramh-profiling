#!/usr/bin/env python3
"""flux_diag_probe.py — would each candidate channel cost anything as a DIAGNOSTIC? Three inference-only parts (PREREG.md).

Candidates: FSNT, FSNTOA, TMQ, PSL, TREFHT, U10, RHREFHT, and all seven together (ALL7). References: single core
channels. Model and settings as ../flux_input_probe_2026-12-02 (D-eq e40 EMA, Z3 hook l15-17, dry air), 16 ICs in 2044.

  A  24-h stale nudge (sun-consistent): input c at the IC := its value 24 h earlier. U24_c = core response per delta of
     nudge / median of the core references (the 6-h probe's metric; the sun is in the same place, the clouds are not).
  B  analog ablation ("act diagnostic"): at EVERY step, input c := E3SM's 2043 value at the same frame (same date and
     hour, identical forcing; no information about the current state). Skill vs 2044 truth at 6 h / 24 h / 5 d:
     cost_c(L) = RMSE_core(ablated) / RMSE_core(base) (delta units, area-weighted, pooled over ICs as sqrt of mean MSE).
  C  truth forcing: at EVERY step, input c := E3SM 2044 truth instead of the model's own prediction.
     gain_c(L) = RMSE_core(forced) / RMSE_core(base); < 1 means c's own errors were leaking into the core.

    python3 flux_diag_probe.py --selftest      # FLUX_DIAG_SELFTEST_OK
    python -m torch.distributed.run --standalone --nproc_per_node=1 flux_diag_probe.py --out results.json --work DIR
Tokens: FLUX_DIAG_OK, then FLUX24=..., and one DIAG_<channel>=... line per candidate; ERROR <reason>.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "fip", os.path.join(HERE, "..", "flux_input_probe_2026-12-02", "flux_input_probe.py"))
fip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fip)

CANDS = ["FSNT", "FSNTOA", "TMQ", "PSL", "TREFHT", "U10", "RHREFHT"]
GROUPS = {"ALL7": CANDS}
REFS_A = fip.REFERENCES
REFS_BC = ["PS", "T_l10", "U_l10", "RELHUM_l10"]
ANALOG_YEAR = 2043
STALE_FRAMES = 4                                  # 24 h
CHEAP, COSTLY = 1.02, 1.05                        # B at 24 h (PREREG.md)
SUN_RATIO = 0.5                                   # A: U24/U6 for the fluxes


# ------------------------------------------------------------------ rules (self-tested)
def pooled_ratio(mse_a, mse_b):
    return float(math.sqrt(np.mean(mse_a) / np.mean(mse_b)))


def b_class(cost24):
    return "CHEAP" if cost24 <= CHEAP else ("COSTLY" if cost24 > COSTLY else "MODERATE")


def c_class(gain5d, ref_gains5d):
    """ERROR_PATH if forcing c to truth helps the 5-d core at least as much as forcing a median core reference."""
    return "ERROR_PATH" if gain5d <= float(np.median(ref_gains5d)) else "NEUTRAL"


def call(b, c):
    if b == "CHEAP" or c == "ERROR_PATH":
        return "DROP_CANDIDATE" if not (b == "COSTLY") else "MIXED"
    return "KEEP_STATE" if b == "COSTLY" else "MIXED"


def flux24(u24, u6):
    r = float(np.mean([u24[c] / u6[c] for c in ("FSNT", "FSNTOA")]))
    return ("CLOUD_INFO" if r >= SUN_RATIO else "SUN_PHASE"), r


def selftest():
    checks = [
        ("pooled", abs(pooled_ratio([4.0, 4.0], [1.0, 1.0]) - 2.0) < 1e-12),
        ("b", b_class(1.02) == "CHEAP" and b_class(1.03) == "MODERATE" and b_class(1.051) == "COSTLY"),
        ("c", c_class(0.90, [0.95, 0.97, 0.99]) == "ERROR_PATH" and c_class(0.98, [0.95, 0.97, 0.99]) == "NEUTRAL"),
        ("call", call("CHEAP", "NEUTRAL") == "DROP_CANDIDATE" and call("COSTLY", "ERROR_PATH") == "MIXED"
         and call("COSTLY", "NEUTRAL") == "KEEP_STATE" and call("MODERATE", "NEUTRAL") == "MIXED"
         and call("MODERATE", "ERROR_PATH") == "DROP_CANDIDATE"),
        ("flux24", flux24({"FSNT": 6, "FSNTOA": 6}, {"FSNT": 12, "FSNTOA": 12})[0] == "CLOUD_INFO"
         and flux24({"FSNT": 2, "FSNTOA": 2}, {"FSNT": 12, "FSNTOA": 12})[0] == "SUN_PHASE"),
    ]
    bad = [k for k, ok in checks if not ok]
    print("FLUX_DIAG_SELFTEST_OK" if not bad else "ERROR FLUX_DIAG_SELFTEST %s" % bad)
    return 0 if not bad else 1


# ------------------------------------------------------------------ the probe (GPU)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--work")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    from pathlib import Path
    MR = Path(os.environ["MAKANI_ROOT"])
    sys.path.insert(0, str(MR / "src"))
    sys.path.insert(0, str(MR / "scripts"))
    import torch
    from sfno_inference import climate_driver as cd
    from sfno_inference.checkpoint_loader import build_wrapper_from_checkpoint, load_eval_params
    from sfno_training.trainer.plasim_trainer import _plasim_get_dataloader
    from eval_inference import _read_lat_lon_from_run, _resolve_and_check_channel_names
    import climate_rollout as cr

    t0 = time.time()
    dev = torch.device("cuda:0")
    RUN, PACK = fip.RUN, fip.PACK
    ep = load_eval_params(Path(RUN), K=1)
    ep.z3_hypso_levels = fip.Z3_HOOK
    ep.z3_hypso_lev_hpa = cr.pack_level_hpa(Path(PACK))
    wrapper = build_wrapper_from_checkpoint(ep, Path(fip.CKPT), device=dev)
    pre = wrapper.preprocessor
    if getattr(pre, "z3_hypso_fix", None) is None or pre.dry_air_fix is None:
        print("ERROR FLUX_DIAG_CONFIG hook/dry-air not active")
        return 2
    dsets = {}
    for y in (fip.YEAR, ANALOG_YEAR):
        yd = Path(a.work) / ("years_%d" % y)
        cd.build_year_dir(cd.locate_year_files(Path(PACK), [y]), yd)
        dsets[y] = _plasim_get_dataloader(ep, str(yd), dev, mode="eval")[1]
    ds, dsa = dsets[fip.YEAR], dsets[ANALOG_YEAR]
    names = _resolve_and_check_channel_names(Path(RUN), Path(ds.files_paths[0]))
    lat, _ = _read_lat_lon_from_run(Path(RUN), Path(ds.files_paths[0]))
    n_state, n_out, n_forcing = int(ep.n_state_channels), int(ep.N_out_channels), int(ep.n_forcing_channels)
    in_names = names[:n_state]
    pk = json.load(open(PACK + "/metadata/data.json"))["coords"]["channel"]
    pidx = [pk.index(c) for c in names]
    oc = list(json.load(open(os.path.join(RUN, "config.json")))["out_channels"])
    if oc != pidx:
        print("ERROR FLUX_DIAG_CHANNEL_MAP")
        return 2
    sig = np.load(os.path.join(RUN, "global_stds.npy")).astype(np.float64).ravel()[oc]
    if not np.allclose(sig, np.load(PACK + "/stats/global_stds.npy").astype(np.float64).ravel()[pidx]):
        print("ERROR FLUX_DIAG_SIGMA")
        return 2
    scale = sig / np.load(PACK + "/stats/time_diff_stds.npy").astype(np.float64).ravel()[pidx]
    core = [j for j, c in enumerate(in_names) if fip.CORE_RE.match(c)]
    H, W = ds[0][0].shape[-2:]
    aw = fip.area_weights(lat, W)
    ac = bool(ep.amp_enabled)
    adt = ep.amp_dtype if ac else torch.float32
    N, LEADS = fip.N_STEPS, fip.LEADS
    ix = lambda cs: [in_names.index(x) for x in cs]  # noqa: E731
    pset = {c: (ix(GROUPS[c]) if c in GROUPS else ix([c])) for c in CANDS + list(GROUPS)}

    def start(ic):
        s, _t, f, _tf = ds[ic]
        yz = cd.read_forcing_chunk(ds, ic, 1, N).unsqueeze(0).to(dev)
        inp, _ = pre.cache_unpredicted_features(s.unsqueeze(0).to(dev), None, f.unsqueeze(0).to(dev), yz)
        cd._check_forcing_cache(pre, N, n_forcing)
        return pre.flatten_history(inp)

    def flat(d, i):
        """Frame i of dataset d through the model's own input pipeline (as start() builds the IC), so a substitute
        is in exactly the space the model reads. It overwrites the preprocessor's forcing cache: call it only before
        a roll (roll() re-caches its IC through start()). 7910187 is VOID: raw d[i][0] is not that space."""
        s, _t, f, _tf = d[i]
        yz = cd.read_forcing_chunk(d, i, 1, 1).unsqueeze(0).to(dev)
        inp, _ = pre.cache_unpredicted_features(s.unsqueeze(0).to(dev), None, f.unsqueeze(0).to(dev), yz)
        return pre.flatten_history(inp).clone()

    ic0 = fip.IC_FRAMES[0]
    raw0, fl0 = ds[ic0][0].unsqueeze(0).to(dev), start(ic0)
    print("INPUT_SPACE raw %s flattened %s (info: why raw frames are not substituted)" % (
        tuple(raw0.shape), tuple(fl0.shape)))
    if not torch.equal(flat(ds, ic0), start(ic0)):
        print("ERROR FLUX_DIAG_INPUT_SPACE flat() != start() at IC %d" % ic0)
        return 2

    def roll(ic, idx=None, src=None, once=None):
        """src(k) -> (1, n_state, H, W) substitute for valid time ic+k, applied at every step; once = IC-only input."""
        inpt = start(ic)
        if once is not None:
            inpt = inpt.clone()
            inpt[:, idx] = once[:, idx]
        elif src is not None:
            inpt = inpt.clone()
            inpt[:, idx] = src(0)[:, idx]
        out = {}
        for i in range(N):
            local = cd._forcing_step_index(i)
            cd._check_local_step(local, pre)
            with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=ac, dtype=adt):
                pred = wrapper(inpt)
            if i + 1 in LEADS:
                out[i + 1] = pred[0].detach().to(torch.float64).cpu().numpy()
            inpt = pre.append_history(inpt, pred, local)
            if src is not None and i + 1 < N:
                inpt = inpt.clone()
                inpt[:, idx] = src(i + 1)[:, idx].to(inpt.dtype)
        return out

    def mse_core(pred, truth):
        return float(np.mean([(aw * ((pred[j] - truth[j]) * scale[j]) ** 2).sum() for j in core]))

    def mse_own(pred, truth, idx):
        return float(np.mean([(aw * ((pred[j] - truth[j]) * scale[j]) ** 2).sum() for j in idx]))

    A = {c: {L: [] for L in LEADS} for c in CANDS + REFS_A}
    PA = {c: [] for c in A}
    B = {c: {L: [] for L in LEADS} for c in list(pset) + REFS_BC}
    C = {c: {L: [] for L in LEADS} for c in list(pset) + REFS_BC}
    OB = {c: {L: [] for L in LEADS} for c in pset}
    OC = {c: {L: [] for L in LEADS} for c in pset}
    BASE = {L: [] for L in LEADS}
    OBASE = {c: {L: [] for L in LEADS} for c in pset}
    for c in REFS_BC:
        pset.setdefault(c, ix([c]))
    for ic in fip.IC_FRAMES:
        ft = [flat(ds, ic + k) for k in range(N + 1)]        # this IC's 2044 frames (truth), cached on the GPU
        fa = [flat(dsa, ic + k) for k in range(N + 1)]       # the same frames in 2043 (the analog)
        truth = {L: ft[L][0].to(torch.float64).cpu().numpy() for L in LEADS}
        base = roll(ic)
        for L in LEADS:
            BASE[L].append(mse_core(base[L], truth[L]))
            for c in OBASE:
                OBASE[c][L].append(mse_own(base[L], truth[L], pset[c]))
        # A: 24-h stale nudge, response vs base (the 6-h probe's metric)
        cur, stale = start(ic).clone(), start(ic - STALE_FRAMES).clone()
        for c in A:
            idx = ix([c])
            dx = (stale - cur)[0].to(torch.float64).cpu().numpy()
            PA[c].append(fip.nudge_size(dx, scale, idx, aw))
            pr = roll(ic, idx=idx, once=stale)
            for L in LEADS:
                A[c][L].append(fip.response(pr[L] - base[L], scale, core, idx, aw))
        # B (analog) and C (truth) at every step
        for c in B:
            idx = pset[c]
            pb = roll(ic, idx=idx, src=lambda k: fa[k])
            pc = roll(ic, idx=idx, src=lambda k: ft[k])
            for L in LEADS:
                B[c][L].append(mse_core(pb[L], truth[L]))
                C[c][L].append(mse_core(pc[L], truth[L]))
                if c in OB:
                    OB[c][L].append(mse_own(pb[L], truth[L], idx))
                    OC[c][L].append(mse_own(pc[L], truth[L], idx))

    S = {c: {L: float(np.mean(np.array(A[c][L]) / np.array(PA[c]))) for L in LEADS} for c in A}
    ref = {L: float(np.median([S[c][L] for c in REFS_A])) for L in LEADS}
    U24 = {c: S[c][1] / ref[1] for c in A}
    u6 = json.load(open(os.path.join(HERE, "..", "flux_input_probe_2026-12-02", "results.json")))["U"]
    U6 = {c: u6[c]["1"] for c in CANDS}
    f24, f24r = flux24(U24, U6)
    cost = {c: {L: pooled_ratio(B[c][L], BASE[L]) for L in LEADS} for c in B}
    gain = {c: {L: pooled_ratio(C[c][L], BASE[L]) for L in LEADS} for c in C}
    own_b = {c: {L: pooled_ratio(OB[c][L], OBASE[c][L]) for L in LEADS} for c in OB}
    own_c = {c: {L: pooled_ratio(OC[c][L], OBASE[c][L]) for L in LEADS} for c in OC}
    refg = [gain[c][20] for c in REFS_BC]
    cls = {}
    for c in list(GROUPS) + CANDS:
        b, cc = b_class(cost[c][4]), c_class(gain[c][20], refg)
        cls[c] = {"B": b, "C": cc, "call": call(b, cc)}
    res = {"A": {"U24": U24, "U6": U6, "ref_median": ref, "flux24": f24, "flux24_ratio": f24r},
           "B_cost": cost, "C_gain": gain, "own_B": own_b, "own_C": own_c, "base_core_rmse": {
               L: float(math.sqrt(np.mean(BASE[L]))) for L in LEADS}, "class": cls,
           "raw": {"A": A, "PA": PA, "B": B, "C": C, "BASE": BASE, "OB": OB, "OC": OC, "OBASE": OBASE}}
    json.dump(res, open(a.out, "w"), indent=1)
    print("A 24-h stale nudge: U24 (U6) — %s" % ", ".join("%s %.2f (%.2f)" % (c, U24[c], U6[c]) for c in CANDS))
    print("B analog / C truth, core RMSE ratio 6h|24h|5d; own-channel B/C at 24h; base core RMSE %s delta" % (
        "|".join("%.3f" % res["base_core_rmse"][L] for L in LEADS)))
    for c in CANDS + list(GROUPS) + REFS_BC:
        o = (" own %.3f/%.3f" % (own_b[c][4], own_c[c][4])) if c in own_b else ""
        k = ("  %s/%s -> %s" % (cls[c]["B"], cls[c]["C"], cls[c]["call"])) if c in cls else "  (reference)"
        print("  %-10s B %.3f|%.3f|%.3f  C %.3f|%.3f|%.3f%s%s" % (
            c, cost[c][1], cost[c][4], cost[c][20], gain[c][1], gain[c][4], gain[c][20], o, k))
    print("FLUX_DIAG_OK ics=%d (%.0f s)" % (len(fip.IC_FRAMES), time.time() - t0))
    print("FLUX24=%s ratio=%.2f" % (f24, f24r))
    for c in CANDS + list(GROUPS):
        print("DIAG_%s=%s" % (c, cls[c]["call"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print("ERROR FLUX_DIAG_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
