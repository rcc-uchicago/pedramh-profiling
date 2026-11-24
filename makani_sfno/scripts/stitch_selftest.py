#!/usr/bin/env python3
"""stitch_selftest.py — the stitch's gate on the real checkpoints, one GPU (stitch_2026-11-24/prereg.md §G1).

  G1a EQ      the primary with a second copy of itself as donor equals the plain primary over --n-steps
  G1b SPLICE  step 1 of primary + donor equals the donor's own step 1 on the donor channels, the primary's elsewhere
  G1c LIVE    the stitched roll is finite, and the donor really is a different model at the donor channels

G1a and G1b pass at max |difference| / max |reference| <= --tol (pre-set 1e-6, z-space). Bitwise equality is reported
as information only.

Launch like climate_rollout.py (``python -m torch.distributed.run --standalone --nproc_per_node=1``).
Tokens: ``STITCH_SELFTEST_OK ...`` or ``ERROR STITCH_SELFTEST_<why> ...``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--donor-run-dir", required=True, type=Path)
    p.add_argument("--donor-ckpt", required=True, type=Path)
    p.add_argument("--donor-levels", required=True)
    p.add_argument("--donor-dry-air-fix", choices=("config", "on", "off"), default="config")
    p.add_argument("--z3-hypso-levels", default="")
    p.add_argument("--start", required=True, type=int, nargs=2, metavar=("YEAR", "FRAME"))
    p.add_argument("--n-steps", type=int, default=40)
    p.add_argument("--years-dir", required=True, type=Path)
    p.add_argument("--tol", type=float, default=1e-6)
    return p.parse_args(argv)


def _rel(a, b):
    """max |a - b| / max |b|, in float64."""
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def main(argv=None) -> int:
    args = _parse_args(argv)
    import torch
    import climate_rollout as CR
    from sfno_inference import climate_driver as cd
    from sfno_inference import stitch as st
    from sfno_inference.checkpoint_loader import build_wrapper_from_checkpoint, load_eval_params
    from sfno_training.trainer.plasim_trainer import _plasim_get_dataloader
    from eval_inference import _resolve_and_check_channel_names, _resolve_device

    device = _resolve_device("auto")
    ep = load_eval_params(args.run_dir, K=1)
    tdp = ep.train_data_path
    pack = Path(tdp[0] if isinstance(tdp, list) else tdp).parent
    hook = CR.parse_z3_hypso_levels(args.z3_hypso_levels)
    if hook:
        ep.z3_hypso_levels = hook
        ep.z3_hypso_lev_hpa = CR.pack_level_hpa(pack)
    n = args.n_steps
    years = cd.years_needed(args.start[0], args.start[1], n)
    cd.build_year_dir(cd.locate_year_files(pack, years), args.years_dir)
    _, dataset, _ = _plasim_get_dataloader(ep, str(args.years_dir), device, mode="eval")
    first_file = Path(dataset.files_paths[0])
    names = _resolve_and_check_channel_names(args.run_dir, first_file)
    fy = cd.check_year_axis(dataset)
    ic = int(dataset.file_offsets[fy.index(args.start[0])]) + int(args.start[1])

    def roll(w, steps):
        preds = []
        cd.stream_rollout(wrapper=w, dataset=dataset, ic_global_idx=ic, n_steps=steps, chunk_len=40,
                          eval_params=ep, device=device, on_step=lambda k, p: preds.append(p.cpu()) or True)
        return torch.cat(preds, 0)

    def stitch_args(run_dir, ckpt, dry):
        return SimpleNamespace(donor_run_dir=run_dir, donor_ckpt=ckpt, donor_levels=args.donor_levels,
                               donor_dry_air_fix=dry, amp="config")

    primary = build_wrapper_from_checkpoint(ep, args.ckpt, device=device)
    if hook and getattr(primary.preprocessor, "z3_hypso_fix", None) is None:
        print("ERROR STITCH_SELFTEST_HOOK the primary has no Z3 hook")
        return 1
    plain = roll(primary, n)

    # G1a: a second copy of the primary's weights as donor (no hook: the hook never touches the donor channels)
    same, _ = CR.build_stitch(stitch_args(args.run_dir, args.ckpt, "config"), ep, primary, names, first_file, device)
    eq = roll(same, n)
    eq_rel, eq_bit = _rel(eq, plain), bool(torch.equal(eq, plain))
    del same

    # G1b, G1c: the real donor
    w, prov = CR.build_stitch(stitch_args(args.donor_run_dir, args.donor_ckpt, args.donor_dry_air_fix),
                              ep, primary, names, first_file, device)
    idx = w.idx.cpu().tolist()
    rest = [c for c in range(plain.shape[1]) if c not in set(idx)]
    s = roll(w, n)
    d1 = roll(w.donor, 1)
    splice_rel, rest_rel = _rel(s[:1, idx], d1[:, idx]), _rel(s[:1, rest], plain[:1, rest])
    donor_vs_primary = _rel(d1[:, idx], plain[:1, idx])
    finite = bool(torch.isfinite(s).all())

    print(f"STITCH_SELFTEST n_steps={n} donor_channels={len(idx)} ({prov['donor_channels'].split(',')[0]}.."
          f"{prov['donor_channels'].split(',')[-1]}) donor_epoch={prov['donor_ckpt_epoch']} "
          f"hook={','.join(map(str, hook)) or 'off'}")
    print(f"STITCH_SELFTEST G1a eq_rel={eq_rel:.3g} bitwise={int(eq_bit)} | G1b splice_rel={splice_rel:.3g} "
          f"rest_rel={rest_rel:.3g} | G1c finite={int(finite)} donor_vs_primary_rel={donor_vs_primary:.3g} "
          f"(tol {args.tol:g})")
    fails = []
    if not eq_rel <= args.tol:
        fails.append("EQ")
    if not (splice_rel <= args.tol and rest_rel <= args.tol):
        fails.append("SPLICE")
    if not finite or not donor_vs_primary > 1e-4:
        fails.append("LIVE")
    if fails:
        print(f"ERROR STITCH_SELFTEST_{'_'.join(fails)}")
        return 1
    print(f"STITCH_SELFTEST_OK eq_rel={eq_rel:.3g} splice_rel={splice_rel:.3g} channels={len(idx)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one greppable line, then the traceback
        print(f"ERROR STITCH_SELFTEST_FAILED {type(exc).__name__}: {str(exc).splitlines()[0][:300]}")
        raise
