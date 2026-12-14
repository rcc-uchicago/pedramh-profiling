"""Ports B+C as ONE config-only change: an explicit, capped per-channel loss-weight list.

Architect review §3. `temp_diff_normalization: True` has two traps on this pack
(handoff §3): its 1e-4 clamp is in PHYSICAL units and would weight PRECT ~0.0008x,
and uncapped it hands Z3_l17 ~9518x. makani also accepts an explicit weight list
(loss.py:160-164), used AS-IS -- so compute the tendency weighting offline, with a
DIMENSIONLESS cap, and write it where a reviewer can read it:

    w_c = clip((sigma_c / delta_c) ** p, 1, W_max);   w <- w / sum(w)

p = 1 (the default) is the original port-B list. p = 2 is ACE2's tendency rule, B′
(2026-11-14): a squared z-score error divided by sigma_c^2 and multiplied by
(sigma_c/delta_c)^2 is the error in units of the channel's own 6-hour change. The
floor of 1 keeps every channel at least at its full-field weight, which is ACE2's rule
for diagnostics (PRECT's natural (sigma/delta)^2 is ~1.07, so it needs no pin).
`--cap-channel PS` sets W_max to that channel's own (sigma/delta)^p, so the cap is
defined by a named channel rather than a hand-typed number.

Normalized to sum 1 because makani's `constant` is ones/C (base_loss.py): equal
r_c across channels reproduces `constant` exactly, so the arm differs from the
baseline in the weighting and nothing else. ⚠ The list must be NESTED, [[...]]:
loss.py asserts on chw.shape[1]. temp_diff_normalization stays False.

`--emit-config <out.yaml>` writes the whole training config: the --config file with
its root key renamed to the output's stem and its one `channel_weights: "constant"`
line replaced by the list. Every other byte is the base config's, which the
CAPPED_WEIGHTS_CONFIG_DIFF line proves.

This PRODUCES a candidate; it enables nothing.

    python make_capped_weights.py --pack <root> --config e3sm_alldata_nosoil.yaml \
        --root-key e3sm_alldata_nosoil --power 2 --cap-channel PS --out <dir> \
        [--emit-config <dir>/e3sm_alldata_nosoil_bprime.yaml]
      -> CAPPED_WEIGHTS_OK ... ; writes capped_weights_p<P>_w<W>.yaml + .csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

CONSTANT_LINE = re.compile(r'^(\s*)channel_weights:\s*"constant"\s*$', re.M)


def capped_weights(sigma, delta, w_max: float, power: float = 1.0, w_min: float = 1.0) -> np.ndarray:
    sigma, delta = np.asarray(sigma, float), np.asarray(delta, float)
    if np.any(delta <= 0) or not np.all(np.isfinite(delta)):
        raise ValueError("DEGENERATE_DELTA: a channel has a zero or non-finite tendency std")
    if not w_min <= w_max:
        raise ValueError(f"BAD_BOUNDS: w_min {w_min} > w_max {w_max}")
    w = np.clip((sigma / delta) ** power, w_min, w_max)
    return w / w.sum()


def emit_config(base_text: str, root_key: str, new_key: str, weights, header: str = "") -> str:
    """`header` + the base config with its root key renamed and the constant-weight line replaced."""
    root = re.compile(r"^%s:" % re.escape(root_key), re.M)
    if len(root.findall(base_text)) != 1:
        raise ValueError(f"ROOT_KEY_NOT_UNIQUE: '{root_key}:' must appear exactly once")
    if len(CONSTANT_LINE.findall(base_text)) != 1:
        raise ValueError('CONSTANT_LINE_NOT_UNIQUE: \'channel_weights: "constant"\' must appear exactly once')
    listed = "[[%s]]" % ", ".join(repr(float(x)) for x in weights)
    text = root.sub(f"{new_key}:", base_text, count=1)
    return header + CONSTANT_LINE.sub(lambda m: f"{m.group(1)}channel_weights: {listed}", text, count=1)


def changed_lines(base_text: str, out_text: str, header: str) -> list[int]:
    """1-based base-file line numbers that differ once `header` is stripped from `out_text`."""
    if not out_text.startswith(header):
        raise ValueError("HEADER_MISSING")
    a, b = base_text.splitlines(), out_text[len(header):].splitlines()
    if len(a) != len(b):
        raise ValueError(f"LINE_COUNT_CHANGED: {len(a)} -> {len(b)}")
    return [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y]


def main() -> int:
    import yaml

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pack", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--root-key", required=True)
    cap = p.add_mutually_exclusive_group()
    cap.add_argument("--w-max", type=float, default=None, help="numeric cap (default 30)")
    cap.add_argument("--cap-channel", default=None, help="cap at this channel's own (sigma/delta)^p")
    p.add_argument("--power", type=float, default=1.0)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--emit-config", type=Path, default=None)
    a = p.parse_args()

    pack_names = json.loads((a.pack / "metadata" / "data.json").read_text())["coords"]["channel"]
    # float64 from here on: the pack stores float32, and the cap must be computed in the
    # same precision as capped_weights() or the cap channel lands a rounding step off it.
    sigma = np.load(a.pack / "stats" / "global_stds.npy").astype(np.float64).ravel()
    delta = np.load(a.pack / "stats" / "time_diff_stds.npy").astype(np.float64).ravel()
    base_text = a.config.read_text()
    names = yaml.safe_load(base_text)[a.root_key]["channel_names"]
    missing = [n for n in names if n not in pack_names]
    if missing:
        print(f"ERROR CHANNEL_ORDER_MISMATCH: {missing} not in the pack")
        return 2
    if len(sigma) != len(pack_names) or len(delta) != len(pack_names):
        print(f"ERROR STATS_WIDTH: sigma {len(sigma)} delta {len(delta)} vs {len(pack_names)} pack channels")
        return 2
    idx = [pack_names.index(n) for n in names]      # the config's (subset) order
    raw = (sigma[idx] / delta[idx]) ** a.power
    if a.cap_channel is not None:
        if a.cap_channel not in names:
            print(f"ERROR CAP_CHANNEL_MISSING: {a.cap_channel} not in channel_names")
            return 2
        w_max = float(raw[names.index(a.cap_channel)])
    else:
        w_max = 30.0 if a.w_max is None else a.w_max
    w = capped_weights(sigma[idx], delta[idx], w_max, power=a.power)

    a.out.mkdir(parents=True, exist_ok=True)
    tag = f"p{a.power:g}_w{w_max:.6g}"
    with (a.out / f"capped_weights_{tag}.csv").open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["channel", "sigma_c", "delta_c", "sigma_over_delta", "raw_weight",
                     "at_cap", "at_floor", "weight", "weight_x_C"])
        for n, i, r, wi in zip(names, idx, raw, w):
            wr.writerow([n, f"{sigma[i]:.6g}", f"{delta[i]:.6g}", f"{sigma[i] / delta[i]:.6g}",
                         f"{r:.6g}", int(r >= w_max), int(r <= 1.0), f"{wi:.6g}", f"{wi * len(w):.4f}"])
    snippet = ("    # capped tendency weights, p=%g, W_max=%.6g, from make_capped_weights.py\n"
               "    # Order = channel_names. Nested on purpose.\n"
               "    losses:\n    -   type: \"l2\"\n        channel_weights: [[%s]]\n"
               "        temp_diff_normalization: !!bool False\n"
               "        parameters:\n            squared: !!bool True\n"
               % (a.power, w_max, ", ".join(repr(float(x)) for x in w)))
    (a.out / f"capped_weights_{tag}.yaml").write_text(snippet)

    rel = w * len(w)
    top = int(np.argmax(w))
    n_cap = int(np.sum(raw >= w_max))
    n_floor = int(np.sum(raw <= 1.0))
    capped = [n for n, r in zip(names, raw) if r >= w_max]
    named = " ".join(f"{n} x C = {rel[names.index(n)]:.4g}" for n in ("PS", "PRECT", "FSNT") if n in names)
    print(f"{len(w)} channels; power {a.power:g}; W_max {w_max:.6g}"
          f"{' (= ' + a.cap_channel + ')' if a.cap_channel else ''}; relative weight (x C) "
          f"{rel.min():.4g}..{rel.max():.4g}, span {rel.max() / rel.min():.1f}x; top {names[top]}")
    print(f"{n_cap} channels at the cap: {capped}; {n_floor} at the floor; sum(w) = {w.sum():.12f}")
    print(f"share of total weight at the cap: {float(np.sum(w[raw >= w_max])):.4f}; {named}")

    if a.emit_config is not None:
        header = (
            f"### GENERATED by polaris/make_capped_weights.py -- do not edit by hand. It is\n"
            f"### {a.config.name} with exactly two lines changed: the root key\n"
            f"### ({a.root_key} -> {a.emit_config.stem}) and `channel_weights: \"constant\"` ->\n"
            f"### the explicit list (sigma/delta)^{a.power:g}, floor 1, cap W_max = {w_max!r}"
            f"{' (= ' + a.cap_channel + ')' if a.cap_channel else ''},\n"
            f"### normalized to sum 1, in channel_names order. sigma = stats/global_stds.npy,\n"
            f"### delta = stats/time_diff_stds.npy of {a.pack}.\n"
            f"### Regenerate: python make_capped_weights.py --pack <pack> --config {a.config.name}\n"
            f"###   --root-key {a.root_key} --power {a.power:g}"
            f"{' --cap-channel ' + a.cap_channel if a.cap_channel else ' --w-max %r' % w_max}"
            f" --out <dir> --emit-config {a.emit_config.name}\n"
            f"###\n"
        )
        out_text = emit_config(base_text, a.root_key, a.emit_config.stem, w, header=header)
        lines = changed_lines(base_text, out_text, header)
        print(f"CAPPED_WEIGHTS_CONFIG_LINES changed base lines {lines}")
        if len(lines) != 2:
            print("ERROR CAPPED_WEIGHTS_CONFIG_DRIFT: expected exactly 2 changed lines (root key, weights)")
            return 2
        a.emit_config.parent.mkdir(parents=True, exist_ok=True)
        a.emit_config.write_text(out_text)
        got = yaml.safe_load(out_text)[a.emit_config.stem]
        base = yaml.safe_load(base_text)[a.root_key]
        diff = sorted(k for k in set(base) | set(got) if k != "losses" and base.get(k) != got.get(k))
        lw = got["losses"][0]["channel_weights"]
        loss_rest = {k: v for k, v in got["losses"][0].items() if k != "channel_weights"}
        base_rest = {k: v for k, v in base["losses"][0].items() if k != "channel_weights"}
        ok = (not diff and len(got["losses"]) == len(base["losses"]) == 1 and loss_rest == base_rest
              and len(lw) == 1 and len(lw[0]) == len(names)
              and np.allclose(np.asarray(lw[0], float), w, rtol=0, atol=0))
        print(f"CAPPED_WEIGHTS_CONFIG_DIFF keys_differing_outside_losses={diff} "
              f"loss_fields_other_than_weights_equal={loss_rest == base_rest} n_weights={len(lw[0])}")
        if not ok:
            print("ERROR CAPPED_WEIGHTS_CONFIG_DRIFT: the emitted config differs from the base beyond the weights")
            return 2
        print(f"CAPPED_WEIGHTS_CONFIG_OK out={a.emit_config}")
    print(f"CAPPED_WEIGHTS_OK out={a.out}/capped_weights_{tag}.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
