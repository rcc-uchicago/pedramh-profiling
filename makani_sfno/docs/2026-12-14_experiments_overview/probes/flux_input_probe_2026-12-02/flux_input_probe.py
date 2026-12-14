#!/usr/bin/env python3
"""flux_input_probe.py — how much does the model read each fed-back non-core channel as an INPUT? (PREREG.md)

For each initial condition (IC) and each probed input channel c, the input state's channel c is replaced by its value
6 h earlier (the same pipeline applied to frame IC-1: a realistic, in-distribution nudge of about one typical step
change), and the model rolls 20 steps exactly as climate_driver.stream_rollout does (its step body, one chunk). The
response is the difference from the unperturbed roll at leads 1, 4 and 20 (6 h, 24 h, 5 d):

    R(c -> G, lead) = sqrt( mean_{j in G, j != c}  areamean( (d_j * sigma_j / delta_j)^2 ) ) / P_c
    P_c             = sqrt( areamean( (dx_c * sigma_c / delta_c)^2 ) )      (the input nudge, in delta units)

d is the prediction difference in the model's z-space, sigma the run's global std, delta the pack's 6-h tendency std;
G is CORE (PS and the 3-D T, U, V, RELHUM) or ALL (every output). U_c = R(c -> CORE, lead) / median over the
reference (core) channels of R(ref -> CORE, lead).

    python3 flux_input_probe.py --selftest                        # FLUX_PROBE_SELFTEST_OK (numpy only)
    python -m torch.distributed.run --standalone --nproc_per_node=1 flux_input_probe.py --out results.json
Tokens: FLUX_PROBE_OK ... then FLUX_PROBE=<verdict>; ERROR <reason>.
"""
import argparse
import json
import math
import os
import re
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

M = "/eagle/projects/lighthouse-uchicago/members/mehta5"
RUN = M + "/runs/makani_mn_scaling/e3sm_mn_scaling/f_nosoil_4n_b32_e23_scratch_fp32_dryair_nf4"
CKPT = M + "/runs/makani_eval/floored_weights_2026-12-01/ema_D-eq-e40.tar"       # D-eq e40 EMA (G4D v39)
PACK = M + "/data/e3sm_makani_alldata_production"
Z3_HOOK = [15, 16, 17]
YEAR = 2044
IC_FRAMES = [8 + 90 * k for k in range(16)]          # every 22.5 days through 2044, all with frame-1 and +20 inside
N_STEPS = 20
LEADS = (1, 4, 20)
CORE_RE = re.compile(r"^(PS|(T|U|V|RELHUM)_l\d\d)$")
CANDIDATES = ["FSNT", "FSNTOA", "TMQ", "PSL", "TREFHT", "U10", "RHREFHT", "Z3_l05", "Z3_l12", "Z3col"]
REFERENCES = ["PS", "T_l05", "T_l10", "T_l15", "U_l05", "U_l10", "V_l10", "RELHUM_l05", "RELHUM_l10", "RELHUM_l15"]
GROUPS = {"Z3col": ["Z3_l%02d" % k for k in range(15)]}  # the Z3 column the model sees (l15-17 are hooked)
USED_THRESHOLD = 0.10                                    # U_c at 6 h (PREREG.md)


# ------------------------------------------------------------------ arithmetic (numpy; self-tested)
def area_weights(lat_deg, W):
    w = np.cos(np.deg2rad(np.asarray(lat_deg, float)))
    w = np.clip(w, 0, None)
    return np.repeat((w / w.sum())[:, None] / W, W, axis=1)          # sums to 1 over (H, W)


def response(d, scale, members, exclude, aw):
    """d: (N_out, H, W) z-space difference; scale: sigma/delta per output; RMS over members minus exclude."""
    idx = [j for j in members if j not in exclude]
    if not idx:
        return float("nan")
    ms = [(aw * (d[j] * scale[j]) ** 2).sum() for j in idx]
    return float(math.sqrt(sum(ms) / len(ms)))


def nudge_size(dx, scale, chans, aw):
    return response(dx, scale, chans, (), aw)


def verdict(u6):
    """u6[c] = U_c at 6 h. The flux question is about FSNT and FSNTOA."""
    a, b = u6["FSNT"] >= USED_THRESHOLD, u6["FSNTOA"] >= USED_THRESHOLD
    return "FLUXES_USED" if (a and b) else ("FLUXES_UNUSED" if not (a or b) else "FLUXES_MIXED")


def selftest():
    H, W = 4, 8
    lat = np.array([-60.0, -20.0, 20.0, 60.0])
    aw = area_weights(lat, W)
    d = np.zeros((3, H, W))
    d[1] = 2.0
    scale = np.array([1.0, 0.5, 3.0])
    checks = [
        ("aw_sums_1", abs(aw.sum() - 1) < 1e-12),
        ("resp_const", abs(response(d, scale, [1], (), aw) - 1.0) < 1e-12),           # 2 * 0.5
        ("resp_excl", math.isnan(response(d, scale, [1], (1,), aw))),
        ("resp_rms", abs(response(d, scale, [0, 1], (), aw) - math.sqrt(0.5)) < 1e-12),
        ("verdict", verdict({"FSNT": 0.2, "FSNTOA": 0.3}) == "FLUXES_USED"
         and verdict({"FSNT": 0.05, "FSNTOA": 0.09}) == "FLUXES_UNUSED"
         and verdict({"FSNT": 0.05, "FSNTOA": 0.10}) == "FLUXES_MIXED"),
    ]
    bad = [k for k, ok in checks if not ok]
    print("FLUX_PROBE_SELFTEST_OK" if not bad else "ERROR FLUX_PROBE_SELFTEST %s" % bad)
    return 0 if not bad else 1


# ------------------------------------------------------------------ the probe (GPU)
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--years-dir")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    from pathlib import Path
    MAKANI_ROOT = Path(os.environ["MAKANI_ROOT"])
    sys.path.insert(0, str(MAKANI_ROOT / "src"))
    sys.path.insert(0, str(MAKANI_ROOT / "scripts"))
    import torch
    from sfno_inference import climate_driver as cd
    from sfno_inference.checkpoint_loader import build_wrapper_from_checkpoint, load_eval_params
    from sfno_training.trainer.plasim_trainer import _plasim_get_dataloader
    from eval_inference import _read_lat_lon_from_run, _resolve_and_check_channel_names
    import climate_rollout as cr

    t0 = time.time()
    device = torch.device("cuda:0")
    ep = load_eval_params(Path(RUN), K=1)
    ep.z3_hypso_levels = Z3_HOOK
    ep.z3_hypso_lev_hpa = cr.pack_level_hpa(Path(PACK))
    years_dir = Path(a.years_dir)
    cd.build_year_dir(cd.locate_year_files(Path(PACK), [YEAR]), years_dir)
    wrapper = build_wrapper_from_checkpoint(ep, Path(CKPT), device=device)
    pre = wrapper.preprocessor
    if getattr(pre, "z3_hypso_fix", None) is None or not bool(ep.get("conserve_dry_air", False)) \
            or pre.dry_air_fix is None:
        print("ERROR FLUX_PROBE_CONFIG hook/dry-air not active")
        return 2
    _, ds, _ = _plasim_get_dataloader(ep, str(years_dir), device, mode="eval")
    names = _resolve_and_check_channel_names(Path(RUN), Path(ds.files_paths[0]))
    lat, _lon = _read_lat_lon_from_run(Path(RUN), Path(ds.files_paths[0]))
    n_state, n_out, n_forcing = int(ep.n_state_channels), int(ep.N_out_channels), int(ep.n_forcing_channels)
    in_names = names[:n_state]
    # The run's stats files hold all 101 pack channels (soil included); map through the run's out_channels, never
    # [:n_out] (7909654 did that and is VOID: every channel from T_l00 on got the sigma two places later).
    pk = json.load(open(PACK + "/metadata/data.json"))["coords"]["channel"]
    pidx = [pk.index(c) for c in names]
    oc = list(json.load(open(os.path.join(RUN, "config.json")))["out_channels"])
    if oc != pidx:
        print("ERROR FLUX_PROBE_CHANNEL_MAP out_channels != pack index of the run's names")
        return 2
    sig = np.load(os.path.join(RUN, "global_stds.npy")).astype(np.float64).ravel()[oc]
    if not np.allclose(sig, np.load(PACK + "/stats/global_stds.npy").astype(np.float64).ravel()[pidx]):
        print("ERROR FLUX_PROBE_SIGMA run global_stds differ from the pack's")
        return 2
    dl = np.load(PACK + "/stats/time_diff_stds.npy").astype(np.float64).ravel()[pidx]
    scale = sig / dl
    core = [j for j, c in enumerate(names) if CORE_RE.match(c)]
    allc = list(range(n_out))
    probes = {c: ([in_names.index(x) for x in GROUPS[c]] if c in GROUPS else [in_names.index(c)])
              for c in CANDIDATES + REFERENCES}
    probes["ALL"] = list(range(n_state))
    H, W = ds[0][0].shape[-2:]
    aw = area_weights(lat, W)
    ac = bool(ep.amp_enabled)
    adt = ep.amp_dtype if ac else torch.float32

    def start(ic):
        inp_state, _t, inp_forcing, _tf = ds[ic]
        yz = cd.read_forcing_chunk(ds, ic, 1, N_STEPS).unsqueeze(0).to(device)
        inp, _ = pre.cache_unpredicted_features(inp_state.unsqueeze(0).to(device), None,
                                                inp_forcing.unsqueeze(0).to(device), yz)
        cd._check_forcing_cache(pre, N_STEPS, n_forcing)
        return pre.flatten_history(inp)

    def roll(ic, modify=None):
        inpt = start(ic)                       # re-caches this IC's forcing: every roll starts identically
        if modify is not None:
            inpt = modify(inpt)
        out = {}
        for i in range(N_STEPS):
            local = cd._forcing_step_index(i)
            cd._check_local_step(local, pre)
            with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=ac, dtype=adt):
                pred = wrapper(inpt)
            if i + 1 in LEADS:
                out[i + 1] = pred[0].detach().to(torch.float64).cpu().numpy()
            inpt = pre.append_history(inpt, pred, local)
        return out

    R = {c: {L: {"CORE": [], "ALL": []} for L in LEADS} for c in probes}
    P = {c: [] for c in probes}
    det = 0.0
    for ic in IC_FRAMES:
        stale = start(ic - 1).clone()
        base = roll(ic)
        again = roll(ic)
        det = max(det, max(float(np.abs(base[L] - again[L]).max()) for L in LEADS))
        cur = start(ic).clone()
        for c, idx in probes.items():
            def modify(x, idx=idx):
                y = x.clone()
                y[:, idx] = stale[:, idx]
                return y
            dx = (stale - cur)[0].to(torch.float64).cpu().numpy()
            P[c].append(nudge_size(dx, scale, idx, aw))
            pr = roll(ic, modify)
            for L in LEADS:
                d = pr[L] - base[L]
                ex = () if c == "ALL" else idx      # ALL nudges every input: measure every output
                R[c][L]["CORE"].append(response(d, scale, core, ex, aw))
                R[c][L]["ALL"].append(response(d, scale, allc, ex, aw))
    # per probe: mean over ICs of response / nudge
    S = {c: {L: {g: float(np.mean(np.array(R[c][L][g]) / np.array(P[c]))) for g in ("CORE", "ALL")}
             for L in LEADS} for c in probes}
    ref = {L: float(np.median([S[c][L]["CORE"] for c in REFERENCES])) for L in LEADS}
    U = {c: {L: S[c][L]["CORE"] / ref[L] for L in LEADS} for c in probes}
    v = verdict({c: U[c][1] for c in ("FSNT", "FSNTOA")})
    res = {"run": RUN, "ckpt": CKPT, "ics": IC_FRAMES, "year": YEAR, "leads": LEADS, "det_max_abs": det,
           "sigma_over_delta": {c: float(s) for c, s in zip(names, scale)},
           "per_ic": {"R": R, "P": P},
           "nudge_delta_units": {c: float(np.mean(P[c])) for c in P}, "S": S, "ref_median": ref, "U": U,
           "verdict": v, "class_6h": {c: ("USED" if U[c][1] >= USED_THRESHOLD else "UNUSED") for c in CANDIDATES}}
    json.dump(res, open(a.out, "w"), indent=1)
    print("U_c = core response per delta of stale input / median of core references (6 h | 24 h | 5 d); "
          "ref medians %s; determinism max |diff| %.2e" % (", ".join("%.3g" % ref[L] for L in LEADS), det))
    for c in CANDIDATES + ["ALL"]:
        print("  %-8s U %6.3f | %6.3f | %6.3f   nudge %.2f delta  %s" % (
            c, U[c][1], U[c][4], U[c][20], res["nudge_delta_units"][c], res["class_6h"].get(c, "")))
    print("FLUX_PROBE_OK ics=%d probes=%d (%.0f s)" % (len(IC_FRAMES), len(probes), time.time() - t0))
    print("FLUX_PROBE=%s" % v)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print("ERROR FLUX_PROBE_FAILED %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:300]))
        raise
