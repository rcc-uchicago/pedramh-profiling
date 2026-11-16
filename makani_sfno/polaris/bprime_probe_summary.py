#!/usr/bin/env python3
"""Summaries and decisions for the B′ divergence probes.

The prereg is runs/makani_eval/bprime_2026-11-14/prereg_probes_divergence_2026-11-16.md.

    python bprime_probe_summary.py run <probe_dir> <out.json>    # compute node (numpy): one run's H + R
    python bprime_probe_summary.py aggregate <summary.json>...    # stdlib only: the prereg's H and R decisions
    python bprime_probe_summary.py hz <h_results.json> [<g4d summary.json>]   # stdlib: addendum 1 (probe HZ)

Each summary records its arm label, from probe_meta.json. The aggregate needs `bprime` twice and `g4d` and
`s1` once each.

Tokens:
- BPRIME_PROBE_SUMMARY arm=.. r_class=..
- BPRIME_PROBE_DECISION h=.. r=..
- ERROR <reason>
"""
import glob
import json
import math
import os
import sys

WINDOW = (400, 500)       # prereg: RECUR_NEAR
LOSS_EVENT_FACTOR = 100.0  # secondary, descriptive: rank-local loss > 100x its running median of the last 100 steps


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def run(probe_dir, out_json):
    import numpy as np

    meta = json.load(open(os.path.join(probe_dir, "probe_meta.json")))
    names = meta["channel_names"]
    nch, nlead = len(names), meta["n_future"] + 1
    h_path = os.path.join(probe_dir, "h_results.json")
    h = json.load(open(h_path)) if os.path.exists(h_path) else None
    files = sorted(glob.glob(os.path.join(probe_dir, "r_rank*.npz")))
    if not files:
        print("ERROR BPRIME_PROBE_NO_R_DATA dir=%s" % probe_dir)
        return 2
    R = {}
    for f in files:
        rk = int(os.path.basename(f)[6:8])
        z = np.load(f)
        R[rk] = {k: z[k] for k in z.files}
    r0 = R[min(R)]
    if r0["terms"].ndim != 3 or r0["terms"].shape[-1] != nch * nlead:
        print("ERROR BPRIME_PROBE_TERMS_SHAPE %s vs %d channels x %d leads" % (r0["terms"].shape, nch, nlead))
        return 2
    steps = r0["step"].astype(int)
    gnorm = r0["gnorm"].astype(float)          # global (post all-reduce): the same on every rank
    skipped = r0["skipped"].astype(int)
    events = [int(s) for s, k in zip(steps, skipped) if k]
    for rk, d in R.items():                    # the guard is global, so every rank must agree
        if list(d["skipped"].astype(int)) != list(skipped):
            print("ERROR BPRIME_PROBE_RANK_DISAGREE rank=%d" % rk)
            return 2

    def lc(j):
        return {"lead": int(j // nch), "channel": names[j % nch]}

    ev_detail = []
    for s in events:
        i = int(np.where(steps == s)[0][0])
        per_rank = {rk: float(d["loss"][i]) for rk, d in R.items()}
        rk = max(per_rank, key=lambda k: per_rank[k] if math.isfinite(per_rank[k]) else float("inf"))
        t = R[rk]["terms"][i]                   # (local batch, nlead*nch)
        b = int(np.nanargmax(np.nan_to_num(t, nan=np.inf).max(axis=1)))
        order = np.argsort(-np.nan_to_num(t[b], nan=np.inf))[:5]
        top = [dict(lc(int(j)), term=float(t[b, j])) for j in order]
        j0 = int(order[0])
        lo = max(0, i - 50)
        pre = R[rk]["terms"][lo:i, :, j0].max(axis=1).astype(float).tolist()
        ev_detail.append({"step": s, "gnorm": float(gnorm[i]), "loss_by_rank": per_rank, "worst_rank": rk,
                          "worst_sample_ids": R[rk]["ids"][i].tolist(), "top_terms": top,
                          "dominant_term_prev50": pre})
    loss_events = []
    for rk, d in R.items():
        L = d["loss"].astype(float)
        for i in range(100, len(L)):
            med = _median([x for x in L[i - 100:i].tolist() if math.isfinite(x)])
            if not math.isfinite(L[i]) or (med > 0 and L[i] > LOSS_EVENT_FACTOR * med):
                loss_events.append({"rank": rk, "step": int(steps[i]), "loss": float(L[i]), "median_prev100": med})
    in_win = [s for s in events if WINDOW[0] <= s <= WINDOW[1]]
    r_class = "RECUR_NEAR" if in_win else ("RECUR_ELSEWHERE" if events else "NO_EVENT")
    sel = [i for i, s in enumerate(steps) if 61 <= s <= 446 and not skipped[i]]
    ok = [i for i in range(len(steps)) if not skipped[i] and math.isfinite(gnorm[i])]
    out = {
        "arm": meta.get("arm"), "probe_dir": probe_dir, "meta": {k: v for k, v in meta.items() if k != "channel_names"},
        "n_steps": int(len(steps)), "lr_first_last": [float(r0["lr"][0]), float(r0["lr"][-1])] if len(steps) else None,
        "events": events, "event_detail": ev_detail, "loss_events": loss_events[:50], "n_loss_events": len(loss_events),
        "r_class": r_class,
        "rank0_loss_median_61_446": _median([float(r0["loss"][i]) for i in sel]),
        "rankmean_loss_median_61_446": _median([float(np.mean([d["loss"][i] for d in R.values()])) for i in sel]),
        "gnorm_median_61_446": _median([float(gnorm[i]) for i in sel]),
        "gnorm_max_nonevent": max([float(gnorm[i]) for i in ok] or [float("nan")]),
        "first30_gnorm": [float(g) for g in gnorm[:30]],
        "h": h,
    }
    with open(out_json, "w") as f:
        json.dump(out, f, indent=1)
    print("BPRIME_PROBE_SUMMARY arm=%s r_class=%s events=%s n_steps=%d rank0_loss_med=%.5g gnorm_med=%.4g "
          "gnorm_max_nonevent=%.4g loss_events=%d" % (out["arm"], r_class, events[:10], out["n_steps"],
                                                      out["rank0_loss_median_61_446"], out["gnorm_median_61_446"],
                                                      out["gnorm_max_nonevent"], len(loss_events)))
    return 0


def _h_values(summary):
    """{step: lambda_pre or None if invalid}"""
    out = {}
    h = summary.get("h") or {}
    for b in h.get("batches", []):
        k = b.get("pre", {})
        out[int(b["step"])] = float(k["lambda"]) if k.get("valid") else None
    return out


def aggregate(paths):
    S = [json.load(open(p)) for p in paths]
    by = {}
    for s in S:
        by.setdefault(s["arm"], []).append(s)
    need = {"bprime": 2, "g4d": 1, "s1": 1}
    for a, n in need.items():
        if len(by.get(a, [])) != n:
            print("ERROR BPRIME_PROBE_AGG_ARMS want %s got %s" % (need, {k: len(v) for k, v in by.items()}))
            return 2
    # ---- R ----
    bp = [s["r_class"] for s in by["bprime"]]
    ctl = [by["g4d"][0]["r_class"], by["s1"][0]["r_class"]]
    if all(c != "NO_EVENT" for c in bp) and all(c == "NO_EVENT" for c in ctl):
        r_dec = "STATE_DRIVEN"
    elif all(c == "NO_EVENT" for c in bp) and all(c == "NO_EVENT" for c in ctl):
        r_dec = "CHANCE_OR_FAULT_FAVOURED"
    else:
        r_dec = "MIXED"
    # ---- H ----
    hv = {a: [_h_values(s) for s in by[a]] for a in need}
    steps = sorted(set().union(*[set(v) for a in hv for v in hv[a]]))
    if any(all(all(x is None for x in v.values()) for v in hv[a]) for a in hv):
        h_dec, detail = "H_INVALID", {}
    else:
        detail, verdicts = {}, []
        b_vals_all = [[v.get(s) for v in hv["bprime"]] for s in steps]
        noisy = any(len([x for x in bv if x is not None]) == 2 and abs(bv[0] - bv[1]) / (0.5 * abs(bv[0] + bv[1])) > 0.25
                    for bv in b_vals_all)
        for s in steps:
            bv = [v.get(s) for v in hv["bprime"]]
            g, s1 = hv["g4d"][0].get(s), hv["s1"][0].get(s)
            if any(x is None for x in bv) or g is None or s1 is None:
                detail[s] = {"verdict": "NOT_VALID"}
                verdicts.append("NOT_VALID")
                continue
            cands = bv if noisy else [0.5 * (bv[0] + bv[1])]
            rg = [b / g for b in cands]
            rs = [b / s1 for b in cands]
            sup = all(x >= 2 for x in rg + rs)
            ref = all(x <= 1.25 for x in rg + rs)
            v = "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE")
            detail[s] = {"bprime": bv, "g4d": g, "s1": s1, "rho_g4d": rg, "rho_s1": rs, "verdict": v}
            verdicts.append(v)
        if len(verdicts) >= 2 and all(v == "SUPPORTED" for v in verdicts):
            h_dec = "SHARPNESS_SUPPORTED"
        elif len(verdicts) >= 2 and all(v == "REFUTED" for v in verdicts):
            h_dec = "SHARPNESS_REFUTED"
        else:
            h_dec = "INCONCLUSIVE"
        if noisy:
            h_dec += "+H_NOISY"
    out = {"r_decision": r_dec, "r_classes": {"bprime": bp, "g4d": ctl[0], "s1": ctl[1]},
           "h_decision": h_dec, "h_detail": detail, "inputs": paths}
    print(json.dumps(out, indent=1))
    print("BPRIME_PROBE_DECISION h=%s r=%s" % (h_dec, r_dec))
    return 0


def hz(h_path, g4d_summary=None):
    """Addendum 1: f = lam(z3low_off)/lam(full), g = lam(z3low_only)/lam(full) per batch, valid only."""
    h = json.load(open(h_path))
    g4d = {}
    if g4d_summary and os.path.exists(g4d_summary):
        g4d = _h_values(json.load(open(g4d_summary)))
    rows, verdicts = {}, []
    for b in h.get("batches", []):
        v = b.get("variants", {})

        def lam(n):
            k = v.get(n)
            return float(k["lambda"]) if k and k.get("valid") else None

        full, off, only, psoff = lam("full"), lam("z3low_off"), lam("z3low_only"), lam("ps_off")
        r = {"full": full, "z3low_off": off, "z3low_only": only, "ps_off": psoff,
             "f": (off / full) if (full and off is not None) else None,
             "g": (only / full) if (full and only is not None) else None,
             "ps_off_ratio": (psoff / full) if (full and psoff is not None) else None,
             "z3low_off_vs_g4d_full": (off / g4d[int(b["step"])]) if (off is not None and g4d.get(int(b["step"])))
             else None}
        if r["f"] is None or r["g"] is None:
            r["verdict"] = "NOT_VALID"
        elif r["f"] <= 0.5 and r["g"] >= 0.5:
            r["verdict"] = "DRIVES"
        elif r["f"] >= 0.8:
            r["verdict"] = "NOT_DRIVER"
        else:
            r["verdict"] = "PARTIAL"
        rows[int(b["step"])] = r
        verdicts.append(r["verdict"])
    if not verdicts or all(x == "NOT_VALID" for x in verdicts):
        dec = "HZ_INVALID"
    elif len(verdicts) >= 2 and all(x == "DRIVES" for x in verdicts):
        dec = "Z3_DRIVES_SHARPNESS"
    elif len(verdicts) >= 2 and all(x == "NOT_DRIVER" for x in verdicts):
        dec = "Z3_NOT_DRIVER"
    else:
        dec = "PARTIAL"
    out = {"hz_decision": dec, "per_batch": rows, "input": h_path, "g4d_summary": g4d_summary}
    print(json.dumps(out, indent=1))
    print("BPRIME_PROBE_HZ_DECISION hz=%s" % dec)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run":
        sys.exit(run(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 3 and sys.argv[1] == "aggregate":
        sys.exit(aggregate(sys.argv[2:]))
    if len(sys.argv) >= 3 and sys.argv[1] == "hz":
        sys.exit(hz(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
    print(__doc__)
    sys.exit(2)
