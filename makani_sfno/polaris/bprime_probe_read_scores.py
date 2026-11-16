#!/usr/bin/env python3
"""Probe M (prereg_probes_divergence_2026-11-16.md): dump every per-epoch validation-metric file to JSON.

    python bprime_probe_read_scores.py <out.json> <label>=<run_dir> [<label>=<run_dir> ...]

Each <run_dir>/scores/metrics_ep*.h5 holds makani's MetricsHandler.save output: (lead x channel) curves
per metric handle, written by PlasimTrainer._save_per_lead_metrics. The file layout is read generically
(every dataset, with its attrs), so nothing here assumes the handle names. Needs h5py: run it on a
compute node, never on a login node.
"""
import glob
import json
import os
import re
import sys

import h5py
import numpy as np


def _plain(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()] if v.dtype.kind in "SO" else v.tolist()
    if isinstance(v, (np.generic,)):
        return v.item()
    return v


def read_file(path):
    out = {"attrs": {}, "datasets": {}}
    with h5py.File(path, "r") as f:
        out["attrs"] = {k: _plain(v) for k, v in f.attrs.items()}

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out["datasets"][name] = {"shape": list(obj.shape), "dtype": str(obj.dtype),
                                         "attrs": {k: _plain(v) for k, v in obj.attrs.items()
                                                   if k not in ("DIMENSION_LIST", "REFERENCE_LIST")},
                                         "data": _plain(obj[()])}
        f.visititems(visit)
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    res, n = {}, 0
    for spec in argv[2:]:
        label, run_dir = spec.split("=", 1)
        files = sorted(glob.glob(os.path.join(run_dir, "scores", "metrics_ep*.h5")))
        res[label] = {"run_dir": run_dir, "epochs": {}}
        for p in files:
            ep = int(re.search(r"metrics_ep(\d+)\.h5$", p).group(1))
            res[label]["epochs"][ep] = read_file(p)
            n += 1
    with open(argv[1], "w") as f:
        json.dump(res, f)
    print("BPRIME_PROBE_M_OK files=%d runs=%s out=%s" % (n, ",".join(res), argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
