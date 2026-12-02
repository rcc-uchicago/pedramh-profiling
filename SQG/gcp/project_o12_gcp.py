"""project_o12_gcp.py -- full o1.2 training wall-clock on Google Cloud H100 SXM5s, from short ONE-GPU o1.2 runs
(run_o12_gcp.sh). It reuses o12_extrapolate.py's parse / pieces / project unchanged (formula: its docstring and
PREDICTIONS_o12.md); only the configurations differ, as H100 VMs come with 1, 2, 4 or 8 GPUs per node.

Caveats, printed with the result:
  - s_step comes from a 1-GPU run, which has no DDP. The multi-GPU rows therefore leave out the gradient all-reduce
    (on Polaris it is inside the measured 4-GPU s_step). Within one NVLink node it should be small next to s_step.
  - The 2-node row adds o12_extrapolate's 0.005 s/step, measured over Polaris' CXI network, not Google's.
  - A projection, from a 4-epoch x 30-step run, of a 250-epoch run with no restarts (Spot VMs do get stopped).

  python3 project_o12_gcp.py --log <arm>=<rank-0 log> [--log ...] --out <dir>        # prints PROJECT_O12_GCP_OK
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "opt", "o12run"))
import o12_extrapolate as EX                                              # noqa: E402

CONFIGS = (("1 H100", 1, 1), ("1 node, 4 H100 (a3-highgpu-4g)", 4, 1), ("1 node, 8 H100 (a3-highgpu-8g)", 8, 1),
           ("2 nodes, 16 H100 (2 x a3-highgpu-8g)", 16, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True, help="<arm>=<path of the rank-0 log>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"source": "o12_extrapolate.py parse/pieces/project", "configs": CONFIGS, "arms": {}}
    ok = True
    for spec in a.log:
        name, _, path = spec.partition("=")
        with open(path) as fh:
            r = EX.parse(fh.read())
        p = EX.pieces(r)
        b = int(p["batch"]) if p.get("batch") is not None else EX.O12_BATCH_DEFAULT
        if p.get("world_size") not in (1, None):
            print(f"ERROR PROJECT_O12_GCP_NOT_1_GPU {name}: world_size={p.get('world_size')}")
            ok = False
        print(f"O12_GCP_PIECES {name}: batch={b} s_step={p['s_step']} s_frame={p['s_frame']} t_init={p['t_init']} "
              f"t_load={p['t_load']} t_val={p['t_val']} t_save_last={p['t_save_last']} peak={r.get('peak')} GiB "
              f"run_done={r.get('run_done', False)}")
        arm = {"pieces": p, "batch": b, "peak_gib": r.get("peak"), "projections": {}}
        for label, n, nodes in CONFIGS:
            pr = EX.project(p, n, b, nodes)
            arm["projections"][label] = pr
            if pr is None:
                print(f"O12_GCP_PROJECTION {name} [{label}, batch {b}]: MISSING_PIECES")
                ok = False
                continue
            print(f"O12_GCP_PROJECTION {name} [{label}, batch {b}]: {pr['steps']} steps, {pr['hours']:.1f} h "
                  f"= {pr['hours'] / 24:.1f} days ({pr['gpu_hours']:.0f} GPU-h); "
                  + " ".join(f"{k}={v / 3600:.2f}h" for k, v in pr["terms_s"].items()))
        res["arms"][name] = arm
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "o12_gcp_projection.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("caveats: 1-GPU s_step (no all-reduce in the multi-GPU rows); 2-node row uses Polaris' CXI DDP cost; "
          "no restarts modelled")
    print(f"PROJECT_O12_GCP_{'OK' if ok else 'INCOMPLETE'} arms={len(res['arms'])}")


if __name__ == "__main__":
    main()
