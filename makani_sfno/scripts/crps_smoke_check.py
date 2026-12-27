#!/usr/bin/env python3
"""Verdicts for the CRPS ensemble smoke job (makani SFNO fork, ``sfno_training``).

Reads a training run's ``out.log`` / stdout after the job and prints exactly one
token per check (the PBS keys on the token, never on the exit code -- CLAUDE.md #14):

  smoke     CRPS_SMOKE_OK      ensemble loss finite at every logged step AND member
                               spread > 0 at every logged step >= --spread-from-step
  equiv     CRPS_EQUIV_OK      ensemble_size 1 run matches the reference run: same
                               number of logged step losses, each within tolerance;
                               optional PARAM_DUMP tensor compare; PARAM_HASH bitwise
                               equality is reported as information only
  warmstart WARMSTART_EQUIV_OK widened checkpoint == source + zero weights on the new
                               input channels (model_state and, if present, ema_state);
                               optional saved-output compare within --tol
  otherwise  ERROR <reason>    one greppable line

Log line contract (what the trainer prints; rank 0, stdout or out.log):
  CRPS_STEP step=<int> loss=<float> spread=<float>     one per optimizer step (or per
                                                       print_timings_frequency steps)
Fallbacks so a half-instrumented run is still readable: makani's ``Average step
time after step N`` + ``Current loss X`` pair, the epoch summary ``training loss: X``
(source "epoch", never counted as a step), and any ``... spread<name>: X`` /
``spread=X`` line. ``spread`` is the ensemble member spread in normalized units
(e.g. the area-mean member std); its exact definition is the trainer's and is not
checked here -- only that it is finite and > 0.

Stdlib only; torch is imported lazily for the checkpoint / dump compares.
Output is <= 10 lines per check: max error and where, never raw tensors.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf|-inf|NaN|Inf|-Inf)"

RE_CRPS_STEP = re.compile(r"(?:CRPS_STEP|ENSEMBLE_EPOCH)\b(?P<rest>.*)")   # ENSEMBLE_EPOCH: PlasimEnsembleTrainer
RE_KV = re.compile(r"(\w+)=" + _NUM)
RE_AFTER_STEP = re.compile(r"after step (\d+)")
RE_CURRENT_LOSS = re.compile(r"\bCurrent loss\s+" + _NUM)
RE_EPOCH_LOSS = re.compile(r"\btraining loss:\s*" + _NUM)
RE_SPREAD = re.compile(r"spread[^:=\n]*[:=]\s*" + _NUM, re.IGNORECASE)
RE_PARAM_HASH = re.compile(r"PARAM_HASH epoch=(\S+) iters=\S+ model=(\S+) ema=(\S+)")


@dataclass
class StepRecord:
    """One parsed log line. ``source`` is 'crps_step', 'current_loss', 'epoch' or 'spread'."""

    step: Optional[int]
    loss: Optional[float]
    spread: Optional[float]
    source: str


def _f(s: str) -> float:
    return float(s)


def parse_step_records(text: str) -> list[StepRecord]:
    """Walk the log once, in order. CRPS_STEP lines win; the fallbacks fill in when the
    trainer only prints makani's own lines."""
    records: list[StepRecord] = []
    last_step: Optional[int] = None
    seq = 0
    for line in text.splitlines():
        m = RE_CRPS_STEP.search(line)
        if m:
            kv = {k: _f(v) for k, v in RE_KV.findall(m.group("rest"))}
            step = int(kv["step"]) if "step" in kv else None
            if step is not None:
                last_step = step
            records.append(StepRecord(step, kv.get("loss"), kv.get("spread"), "crps_step"))
            continue
        m = RE_AFTER_STEP.search(line)
        if m:
            last_step = int(m.group(1))
        m = RE_CURRENT_LOSS.search(line)
        if m:
            seq += 1
            records.append(StepRecord(last_step if last_step is not None else seq, _f(m.group(1)), None, "current_loss"))
            continue
        m = RE_EPOCH_LOSS.search(line)
        if m:
            records.append(StepRecord(None, _f(m.group(1)), None, "epoch"))
            continue
        m = RE_SPREAD.search(line)
        if m:
            records.append(StepRecord(last_step, None, _f(m.group(1)), "spread"))
    return records


def step_losses(records: Iterable[StepRecord]) -> list[tuple[Optional[int], float]]:
    """(step, loss) for per-step records only -- the epoch summary is not a step."""
    return [(r.step, r.loss) for r in records if r.loss is not None and r.source != "epoch"]


def _finite(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))


# ---------------------------------------------------------------------------
# smoke
# ---------------------------------------------------------------------------
def check_smoke(text: str, *, min_steps: int = 2, spread_from_step: int = 2) -> tuple[bool, str]:
    """CRPS_SMOKE_OK conditions. ``spread_from_step`` exists because zero-initialised
    noise weights make the members identical at step 0/1 by construction (the
    warm-start contract); the spread must have opened up once training moved them."""
    records = parse_step_records(text)
    losses = step_losses(records)
    if not losses:
        return False, "no per-step loss found (no CRPS_STEP / 'Current loss' lines)"
    if len(losses) < min_steps:
        return False, f"only {len(losses)} logged steps, need >= {min_steps}"
    bad = [(s, v) for s, v in losses if not _finite(v)]
    if bad:
        return False, f"non-finite loss at step={bad[0][0]} ({bad[0][1]}); {len(bad)} of {len(losses)} steps"
    spreads = [(r.step, r.spread) for r in records if r.spread is not None]
    if not spreads:
        return False, "no member spread logged (expected CRPS_STEP ... spread=<x>)"
    late = [(s, v) for s, v in spreads if s is None or s >= spread_from_step]
    if not late:
        return False, f"no spread record at step >= {spread_from_step} (have steps {[s for s, _ in spreads][:5]})"
    bad = [(s, v) for s, v in late if not _finite(v) or v <= 0.0]
    if bad:
        return False, f"spread not > 0 at step={bad[0][0]} ({bad[0][1]}); {len(bad)} of {len(late)} records"
    first, last = losses[0], losses[-1]
    return True, (f"{len(losses)} steps, loss {first[1]:.6g} (step {first[0]}) -> {last[1]:.6g} (step {last[0]}), "
                  f"spread {late[0][1]:.4g} -> {late[-1][1]:.4g} ({len(late)} records >= step {spread_from_step})")


# ---------------------------------------------------------------------------
# equivalence of the ensemble_size 1 path
# ---------------------------------------------------------------------------
def check_equiv_losses(ref_text: str, new_text: str, *, rtol: float = 1e-5, atol: float = 1e-7) -> tuple[bool, str]:
    """Per-step losses of two runs must pair up 1:1 and agree within rtol/atol."""
    ref, new = step_losses(parse_step_records(ref_text)), step_losses(parse_step_records(new_text))
    if not ref or not new:
        return False, f"no per-step losses (ref {len(ref)}, new {len(new)})"
    if len(ref) != len(new):
        return False, f"step count differs: ref {len(ref)} vs new {len(new)}"
    worst = (0.0, ref[0][0], 0.0, 0.0)
    for (s_ref, a), (s_new, b) in zip(ref, new):
        if not (_finite(a) and _finite(b)):
            return False, f"non-finite loss at step={s_ref}: ref {a} new {b}"
        rel = abs(a - b) / (abs(a) + 1e-12)
        if rel > worst[0]:
            worst = (rel, s_ref if s_ref is not None else s_new, a, b)
        if abs(a - b) > atol + rtol * abs(a):
            return False, f"loss differs at step={s_ref}: ref {a:.9g} new {b:.9g} rel {rel:.3e} > rtol {rtol:g}"
    return True, f"{len(ref)} steps agree; max rel err {worst[0]:.3e} at step={worst[1]}"


def param_hashes(text: str) -> list[tuple[str, str, str]]:
    """(epoch, model_sha, ema_sha) per PARAM_HASH line (printed with ``param_hash: true``)."""
    return RE_PARAM_HASH.findall(text)


def param_hashes_match(ref_text: str, new_text: str) -> Optional[bool]:
    """True/False when both logs carry PARAM_HASH lines, None when either has none.
    Informational: bitwise agreement is reported, never required (a pre-set tolerance
    decides the gate)."""
    a, b = param_hashes(ref_text), param_hashes(new_text)
    if not a or not b:
        return None
    return a == b


def compare_param_dumps(ref_path: str, new_path: str, *, rtol: float = 1e-5, atol: float = 1e-7) -> tuple[bool, str]:
    """Tensor compare of two ``param_dump`` files ({'model': {...}, 'ema': {...}})."""
    try:
        import torch
    except ImportError:
        return False, "torch unavailable for the PARAM_DUMP compare"
    a = torch.load(ref_path, map_location="cpu", weights_only=False)
    b = torch.load(new_path, map_location="cpu", weights_only=False)
    worst = (0.0, "")
    for group in ("model", "ema"):
        da, db = a.get(group, {}) or {}, b.get(group, {}) or {}
        if set(da) != set(db):
            return False, f"{group}: key sets differ ({len(set(da) ^ set(db))} keys)"
        for k in da:
            ta, tb = da[k].float(), db[k].float()
            if ta.shape != tb.shape:
                return False, f"{group}.{k}: shape {tuple(ta.shape)} vs {tuple(tb.shape)}"
            diff = (ta - tb).abs()
            rel = float(diff.max() / (ta.abs().max() + 1e-12)) if ta.numel() else 0.0
            if rel > worst[0]:
                worst = (rel, f"{group}.{k}")
            if not torch.allclose(ta, tb, rtol=rtol, atol=atol):
                return False, f"{group}.{k}: max |diff| {float(diff.max()):.3e} rel {rel:.3e} > tol"
    return True, f"dumps agree; max rel err {worst[0]:.3e} at {worst[1] or 'n/a'}"


# ---------------------------------------------------------------------------
# warm start: widened checkpoint vs source
# ---------------------------------------------------------------------------
def _state(ckpt, key: str):
    if isinstance(ckpt, dict) and key in ckpt:
        return ckpt[key]
    return None


def check_warmstart_state(src_path: str, out_path: str, *, n_new: Optional[int] = None) -> tuple[bool, str]:
    """Every tensor equal except input-consuming weights, which grow by n_new along dim 1
    with the original slice intact and the new slice exactly zero. Applied to
    ``model_state`` and to ``ema_state`` when the source has one. A bare state_dict (no
    ``model_state`` key) is accepted too."""
    try:
        import torch
    except ImportError:
        return False, "torch unavailable for the checkpoint compare"
    src = torch.load(src_path, map_location="cpu", weights_only=False)
    out = torch.load(out_path, map_location="cpu", weights_only=False)
    groups = []
    if _state(src, "model_state") is not None:
        groups.append(("model_state", src["model_state"], _state(out, "model_state")))
        if _state(src, "ema_state") is not None and _state(out, "ema_state") is not None:
            groups.append(("ema_state", src["ema_state"], out["ema_state"]))
    else:
        groups.append(("state_dict", src, out))

    grown_total: list[str] = []
    k = n_new
    for name, a, b in groups:
        if b is None:
            return False, f"{name} missing from the widened checkpoint"
        if set(a) != set(b):
            return False, f"{name}: key sets differ ({sorted(set(a) ^ set(b))[:4]})"
        for key in a:
            ta, tb = a[key], b[key]
            if not torch.is_tensor(ta):
                continue
            if ta.shape == tb.shape:
                if not torch.equal(ta, tb):
                    return False, f"{name}.{key}: unchanged-shape tensor differs (max |diff| {float((ta.float() - tb.float()).abs().max()):.3e})"
                continue
            if tb.dim() < 2 or tb.shape[0] != ta.shape[0] or tb.shape[2:] != ta.shape[2:] or tb.shape[1] <= ta.shape[1]:
                return False, f"{name}.{key}: unexpected growth {tuple(ta.shape)} -> {tuple(tb.shape)}"
            grew = tb.shape[1] - ta.shape[1]
            if k is None:
                k = grew
            if grew != k:
                return False, f"{name}.{key}: grew by {grew}, expected {k}"
            if not torch.equal(tb[:, : ta.shape[1]], ta):
                return False, f"{name}.{key}: original input slice changed"
            tail = tb[:, ta.shape[1]:]
            if float(tail.abs().max()) != 0.0:
                return False, f"{name}.{key}: new input channels not zero (max |w| {float(tail.abs().max()):.3e})"
            grown_total.append(f"{name}.{key}")
    if not grown_total:
        return False, "no input layer was widened"
    return True, f"widened by {k}: {', '.join(grown_total)}"


def compare_outputs(a_path: str, b_path: str, *, tol: float = 1e-6) -> tuple[bool, str]:
    """Max relative error between two saved model outputs (.npy or torch-saved tensor)."""
    try:
        import numpy as np
    except ImportError:
        return False, "numpy unavailable"

    def load(p: str):
        if p.endswith(".npy"):
            return np.load(p)
        import torch

        t = torch.load(p, map_location="cpu", weights_only=False)
        return t.detach().float().numpy() if torch.is_tensor(t) else np.asarray(t)

    a, b = load(a_path), load(b_path)
    if a.shape != b.shape:
        return False, f"output shapes differ {a.shape} vs {b.shape}"
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    rel = diff / (np.abs(a).max() + 1e-12)
    i = int(np.argmax(diff))
    where = np.unravel_index(i, diff.shape)
    if not np.isfinite(b).all():
        return False, "widened-model output has non-finite values"
    if float(rel.max()) > tol:
        return False, f"max rel err {float(rel.max()):.3e} at {where} > {tol:g}"
    return True, f"outputs agree; max rel err {float(rel.max()):.3e} at {where}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _read(paths: list[str]) -> str:
    return "\n".join(Path(p).read_text(errors="replace") for p in paths)


def _emit(ok: bool, token: str, reason: str) -> int:
    """PASS token or one ``ERROR <CHECK>_FAIL <reason>`` line (CHECK = token minus ``_OK``)."""
    print(f"{token} {reason}" if ok else f"ERROR {token.removesuffix('_OK')}_FAIL {reason}")
    return 0 if ok else 1


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("smoke", help="CRPS_SMOKE_OK from one or more logs")
    s.add_argument("logs", nargs="+")
    s.add_argument("--min-steps", type=int, default=2)
    s.add_argument("--spread-from-step", type=int, default=2)

    e = sub.add_parser("equiv", help="CRPS_EQUIV_OK: ensemble_size 1 run vs reference run")
    e.add_argument("ref_log")
    e.add_argument("new_log")
    e.add_argument("--rtol", type=float, default=1e-5)
    e.add_argument("--atol", type=float, default=1e-7)
    e.add_argument("--dump-ref", default=None, help="param_dump file of the reference run")
    e.add_argument("--dump-new", default=None, help="param_dump file of the new run")

    w = sub.add_parser("warmstart", help="WARMSTART_EQUIV_OK: widened checkpoint vs source")
    w.add_argument("src_ckpt")
    w.add_argument("expanded_ckpt")
    w.add_argument("--n-noise-chan", type=int, default=None)
    w.add_argument("--tol", type=float, default=1e-6)
    w.add_argument("--out-src", default=None, help="saved source-model output (.npy / torch)")
    w.add_argument("--out-expanded", default=None, help="saved widened-model output on zero noise")

    args = ap.parse_args(argv)

    if args.cmd == "smoke":
        ok, reason = check_smoke(_read(args.logs), min_steps=args.min_steps, spread_from_step=args.spread_from_step)
        return _emit(ok, "CRPS_SMOKE_OK", reason)

    if args.cmd == "equiv":
        ref, new = _read([args.ref_log]), _read([args.new_log])
        ok, reason = check_equiv_losses(ref, new, rtol=args.rtol, atol=args.atol)
        notes = [reason]
        if ok and args.dump_ref and args.dump_new:
            ok, r2 = compare_param_dumps(args.dump_ref, args.dump_new, rtol=args.rtol, atol=args.atol)
            notes.append(r2)
        bit = param_hashes_match(ref, new)
        notes.append("param_hash bitwise: " + ("yes" if bit else "no" if bit is False else "n/a"))
        return _emit(ok, "CRPS_EQUIV_OK", "; ".join(notes))

    if args.cmd == "warmstart":
        ok, reason = check_warmstart_state(args.src_ckpt, args.expanded_ckpt, n_new=args.n_noise_chan)
        notes = [reason]
        if ok and args.out_src and args.out_expanded:
            ok, r2 = compare_outputs(args.out_src, args.out_expanded, tol=args.tol)
            notes.append(r2)
        return _emit(ok, "WARMSTART_EQUIV_OK", "; ".join(notes))

    return 2


if __name__ == "__main__":
    sys.exit(main())
