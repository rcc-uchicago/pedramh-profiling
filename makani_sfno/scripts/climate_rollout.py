#!/usr/bin/env python3
"""climate_rollout.py — one streaming multi-year member per process.

Sibling of ``eval_inference.py`` (whose ``run_climate`` is the single-file path
that OOMs; left alone). Drives :func:`sfno_inference.climate_driver.run_member`.

Launch under ``python -m torch.distributed.run --standalone --nproc_per_node=1``
on Polaris: makani's ``comm.init`` needs a process group even at world size 1
(``polaris_eval_inference.pbs`` header, job 7632577).

Output tokens (key on these, not on rc -- CLAUDE.md #14):
  CLIMATE_ROLLOUT_OK member=… steps=… out=…                     rc 0
  CLIMATE_ROLLOUT_TRUNCATED step=… channel=… member=… out=…     rc 3 (outputs written)
  ERROR <reason>                                                 rc 1/2

Usage::

    python -m torch.distributed.run --standalone --nproc_per_node=1 \\
        scripts/climate_rollout.py --run-dir $RUN --ckpt $RUN/training_checkpoints/best_ckpt_mp0.tar \\
        --start 2044 1092 --n-steps 7667 --score-start 2045 0 --member-id m00 \\
        --out $OUT/m00.nc
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

logger = logging.getLogger("climate_rollout")

# ACE2-style force_positive_names preset (rollout_driver.py, DIAGNOSTIC): the
# full RELHUM column, the ALLDATA pack's naming (longroll_force_positive.py's
# "moist" arm uses the same convention). makani-B-continuation handoff §2 item 4.
RELHUM_FORCE_POSITIVE_NAMES = [f"RELHUM_l{i:02d}" for i in range(18)]


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--pack", type=Path, default=None,
                   help="Pack root holding train/ valid/ test/ YYYY.h5 "
                        "(default: parent of the run's train_data_path)")
    p.add_argument("--start", required=True, type=int, nargs=2, metavar=("YEAR", "FRAME"))
    p.add_argument("--n-steps", required=True, type=int,
                   help="Leads to roll (6 h each). 7667 = Oct 1 2044 → 2049-12-31 18:00")
    p.add_argument("--score-start", type=int, nargs=2, metavar=("YEAR", "FRAME"), default=None,
                   help="First scored valid time (default: Jan 1 00:00 of the year after --start)")
    p.add_argument("--member-id", required=True)
    p.add_argument("--chunk-len", type=int, default=40)
    p.add_argument("--out", required=True, type=Path, help="Output NetCDF path")
    p.add_argument("--years-dir", type=Path, default=None,
                   help="Directory of YYYY.h5 symlinks (default: <out dir>/years_<first>_<last>)")
    p.add_argument("--snapshot-every", type=int, default=0)
    p.add_argument("--zonal-mean", action="store_true")
    p.add_argument("--time-means", type=Path, default=None,
                   help="Default: the run config's time_means_path")
    p.add_argument("--git-sha", default="unknown")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-assert-contract", action="store_true")
    p.add_argument("--dry-air-fix", choices=("config", "on", "off"), default="config",
                   help="Dry-air mass fix (sfno_training/models/mass_fix.py; DIAGNOSTIC). "
                        "'config' = the run's conserve_dry_air (absent = off); 'on'/'off' "
                        "override it, e.g. to apply it post hoc to a checkpoint trained without")
    p.add_argument("--force-positive", choices=("config", "off", "relhum"), default="config",
                   help="force_positive_names clamp (rollout_driver.py; DIAGNOSTIC). 'config' = "
                        "the run's own setting (absent = off); 'off' forces it off; 'relhum' "
                        "overrides it to the full RELHUM column")
    p.add_argument("--z3-hypso-levels", default="",
                   help="Comma-separated Z3 levels (e.g. 15,16,17) replaced after every step by the hydrostatic "
                        "value from the prediction's own T column (sfno_training/models/z3_hypso_fix.py; "
                        "DIAGNOSTIC). Empty (default) = off")
    p.add_argument("--feedback-fp32", action="store_true",
                   help="Feed back the fp32 prediction instead of its native (autocast) dtype; "
                        "the forward pass itself is unchanged. Off by default")
    p.add_argument("--amp", choices=("config", "off", "bf16"), default="config",
                   help="Autocast for the forward pass. 'config' = the run's amp_mode; 'off' runs "
                        "fp32 end to end, so the prediction and the carried state are fp32; 'bf16' "
                        "forces bf16 autocast (and so a bf16 carried state) on a run whose amp_mode "
                        "is not bf16 -- the same pair load_eval_params derives from amp_mode bf16. "
                        "TF32 flags are PyTorch's defaults and are logged")
    p.add_argument("--donor-run-dir", type=Path, default=None,
                   help="STITCH (sfno_inference/stitch.py; DIAGNOSTIC): a second model whose prediction at "
                        "--donor-levels replaces this run's after every step. Needs --donor-ckpt and "
                        "--donor-levels. Off by default")
    p.add_argument("--donor-ckpt", type=Path, default=None)
    p.add_argument("--donor-levels", default="",
                   help="e.g. 0-4: every <VAR>_lNN channel at these levels comes from the donor")
    p.add_argument("--donor-dry-air-fix", choices=("config", "on", "off"), default="config",
                   help="--dry-air-fix for the donor's own wrapper")
    return p.parse_args(argv)


def build_stitch(args, eval_params, primary, channel_names, first_file, device):
    """``primary`` wrapped with the donor of ``args.donor_*`` (sfno_inference/stitch.py), plus provenance keys."""
    from sfno_inference import stitch as st
    from sfno_inference.checkpoint_loader import build_wrapper_from_checkpoint, load_eval_params
    from eval_inference import _resolve_and_check_channel_names

    if not (args.donor_run_dir and args.donor_ckpt and args.donor_levels):
        raise ValueError("STITCH: --donor-run-dir, --donor-ckpt and --donor-levels go together")
    if args.amp != "config":
        # one stream_rollout autocast serves both models, so both must run under their own config's
        raise ValueError("STITCH: --amp override is not supported with a donor")
    dparams = load_eval_params(args.donor_run_dir, K=1)
    if args.donor_dry_air_fix != "config":
        dparams.conserve_dry_air = args.donor_dry_air_fix == "on"
    if dparams.get("z3_hypso_levels", None):
        raise ValueError("STITCH: the donor's config carries z3_hypso_levels")
    st.check_compatible(eval_params, dparams)
    if _resolve_and_check_channel_names(args.donor_run_dir, first_file) != list(channel_names):
        raise st.StitchError("STITCH_INCOMPATIBLE channel names (run dir vs data file)")
    donor = build_wrapper_from_checkpoint(dparams, args.donor_ckpt, device=device)
    if getattr(donor.preprocessor, "z3_hypso_fix", None) is not None:
        raise st.StitchError("STITCH: the donor's wrapper has a Z3 hook")
    idx, names = st.donor_channel_index(channel_names, st.parse_levels(args.donor_levels))
    wrapper = st.StitchWrapper(primary, donor, idx)
    prov = dict(
        donor_run_dir=str(args.donor_run_dir), donor_ckpt=str(args.donor_ckpt),
        donor_ckpt_sha256_16=_sha256_prefix(args.donor_ckpt), donor_ckpt_epoch=_ckpt_epoch(args.donor_ckpt),
        donor_levels=",".join(str(j) for j in st.parse_levels(args.donor_levels)),
        donor_channels=",".join(names),
        donor_dry_air_fix=int(bool(dparams.get("conserve_dry_air", False))),
    )
    return wrapper, prov


def parse_z3_hypso_levels(text: str) -> list[int]:
    """``"15,16,17"`` -> ``[15, 16, 17]``; ``""`` -> ``[]`` (off). Refuses anything outside 0..17 or repeated."""
    if not text.strip():
        return []
    levels = [int(s) for s in text.split(",")]
    if len(set(levels)) != len(levels) or min(levels) < 0 or max(levels) > 17:
        raise ValueError(f"--z3-hypso-levels {text!r}: want distinct levels in 0..17")
    return sorted(levels)


def pack_level_hpa(pack: Path) -> list[float]:
    """The pack's 18 level pressures (hPa), read as z3_hypso.level_table reads them."""
    meta = json.loads((Path(pack) / "metadata" / "data.json").read_text())
    if "sigma" not in meta["attrs"].get("level_coordinate", ""):
        raise ValueError(f"Z3_HYPSO: level_coordinate {meta['attrs'].get('level_coordinate')!r} is not sigma-like")
    table = sorted(meta["attrs"]["level_table"], key=lambda e: int(e["index"]))
    return [float(e["exact_dataset_suffix"]) for e in table]


def _sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _ckpt_epoch(path: Path):
    import torch
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    except Exception:  # noqa: BLE001 -- legacy (non-zip) format cannot mmap
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
    ep = ck.get("epoch") if isinstance(ck, dict) else None
    del ck
    return int(ep) if ep is not None else -1


def main(argv=None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.WARNING,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import torch
    from sfno_inference import climate_driver as cd
    from sfno_inference.checkpoint_loader import build_wrapper_from_checkpoint, load_eval_params
    from sfno_training.trainer.plasim_trainer import _plasim_get_dataloader
    from eval_inference import (_read_lat_lon_from_run, _resolve_and_check_channel_names,
                                _resolve_device)

    device = _resolve_device(args.device)
    start = tuple(args.start)
    score_start = tuple(args.score_start) if args.score_start else (start[0] + 1, 0)

    eval_params = load_eval_params(args.run_dir, K=1)       # valid_autoreg_steps = 0
    trained_with_fix = bool(eval_params.get("conserve_dry_air", False))
    if args.dry_air_fix != "config":
        eval_params.conserve_dry_air = args.dry_air_fix == "on"
    dry_air_fix = bool(eval_params.get("conserve_dry_air", False))
    if args.force_positive == "off":
        eval_params.force_positive_names = []
    elif args.force_positive == "relhum":
        eval_params.force_positive_names = RELHUM_FORCE_POSITIVE_NAMES
    force_positive_names = list(getattr(eval_params, "force_positive_names", None) or [])
    if args.amp == "off":
        eval_params.amp_enabled = False
        eval_params.amp_dtype = torch.float32
    elif args.amp == "bf16":
        # Mirrors checkpoint_loader's amp_mode == "bf16" branch exactly; gate
        # AMP_BF16_EQUIV_OK checks it reproduces a bf16 run's --amp config rollout bitwise.
        eval_params.amp_enabled = True
        eval_params.amp_dtype = torch.bfloat16
    pack = args.pack
    if pack is None:
        tdp = eval_params.train_data_path
        pack = Path(tdp[0] if isinstance(tdp, list) else tdp).parent
    time_means = args.time_means or getattr(eval_params, "time_means_path", None)
    z3_hypso_levels = parse_z3_hypso_levels(args.z3_hypso_levels)
    if z3_hypso_levels:
        if args.time_means is not None:
            # the hook reads the config's time_means_path; one climatology for both, or refuse
            raise ValueError("Z3_HYPSO: --time-means override is not supported with --z3-hypso-levels")
        eval_params.z3_hypso_levels = z3_hypso_levels
        eval_params.z3_hypso_lev_hpa = pack_level_hpa(pack)

    years = cd.years_needed(start[0], start[1], args.n_steps)
    year_files = cd.locate_year_files(pack, years)
    years_dir = args.years_dir or args.out.parent / f"years_{years[0]}_{years[-1]}"
    cd.build_year_dir(year_files, years_dir)

    wrapper = build_wrapper_from_checkpoint(eval_params, args.ckpt, device=device)
    _, dataset, _ = _plasim_get_dataloader(eval_params, str(years_dir), device, mode="eval")
    ts_mode = cd.timestamp_axis_mode(dataset)
    first_file = Path(dataset.files_paths[0])
    channel_names = _resolve_and_check_channel_names(args.run_dir, first_file)
    lat, lon = _read_lat_lon_from_run(args.run_dir, first_file)

    provenance = dict(
        member_id=args.member_id, run_dir=str(args.run_dir), ckpt=str(args.ckpt),
        ckpt_sha256_16=_sha256_prefix(args.ckpt), ckpt_epoch=_ckpt_epoch(args.ckpt),
        git_sha=args.git_sha, pack=str(pack), years_dir=str(years_dir),
        timestamp_axis=ts_mode, created=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        dry_air_fix=int(dry_air_fix), dry_air_fix_in_training=int(trained_with_fix),
    )
    if args.donor_run_dir or args.donor_ckpt or args.donor_levels:
        wrapper, stitch_prov = build_stitch(args, eval_params, wrapper, channel_names, first_file, device)
        provenance.update(stitch_prov)
    if dry_air_fix and wrapper.preprocessor.dry_air_fix is None:
        raise RuntimeError("DRY_AIR_FIX requested but the wrapper's preprocessor has none")
    if z3_hypso_levels:
        if getattr(wrapper.preprocessor, "z3_hypso_fix", None) is None:
            raise RuntimeError("Z3_HYPSO requested but the wrapper's preprocessor has none")
        provenance["z3_hypso_levels"] = ",".join(str(j) for j in z3_hypso_levels)
    elif getattr(wrapper.preprocessor, "z3_hypso_fix", None) is not None:
        raise RuntimeError("Z3_HYPSO active without --z3-hypso-levels (the run config carries z3_hypso_levels)")
    res = cd.run_member(
        wrapper=wrapper, dataset=dataset, eval_params=eval_params, device=device,
        start=start, n_steps=args.n_steps, score_start=score_start,
        chunk_len=args.chunk_len, out_path=args.out, channel_names=channel_names,
        lat=lat, lon=lon, time_means_path=time_means, snapshot_every=args.snapshot_every,
        zonal=args.zonal_mean, provenance=provenance,
        assert_contract=not args.no_assert_contract,
        feedback_fp32=args.feedback_fp32,
    )

    # --- concise read-out (≤10 lines) ---
    stab = res.stability
    peak = (torch.cuda.max_memory_allocated(device) / 2**30
            if torch.device(device).type == "cuda" else 0.0)
    print(f"member={args.member_id} ckpt_epoch={provenance['ckpt_epoch']} "
          f"sha={provenance['ckpt_sha256_16']} timestamps={ts_mode['mode']} "
          f"feedback_dtype={res.feedback_dtype} dry_air_fix={int(dry_air_fix)} "
          f"force_positive={len(force_positive_names)}ch feedback_fp32={int(args.feedback_fp32)}"
          + ("" if args.amp == "config" else
             f" amp={args.amp} tf32_matmul={int(torch.backends.cuda.matmul.allow_tf32)}"
             f" tf32_cudnn={int(torch.backends.cudnn.allow_tf32)}"))
    if z3_hypso_levels:
        print(f"Z3_HYPSO levels={provenance['z3_hypso_levels']} "
              f"lev_hpa={','.join(f'{x:g}' for x in eval_params.z3_hypso_lev_hpa)}")
    if "donor_ckpt" in provenance:
        print(f"STITCH donor_epoch={provenance['donor_ckpt_epoch']} donor_sha={provenance['donor_ckpt_sha256_16']} "
              f"levels={provenance['donor_levels']} n_channels={len(provenance['donor_channels'].split(','))} "
              f"donor_dry_air_fix={provenance['donor_dry_air_fix']} channels={provenance['donor_channels']}")
    for h in res.handoffs:
        print(f"HANDOFF step={h['step']} {h['from']}->{h['to']} local={h['to_local_idx']} "
              f"forcing_direct_match={h['forcing_direct_match']}")
    print(f"PERF s_per_step={res.s_per_step:.3f} steps={res.n_steps_run} "
          f"peak_gpu_mem_gib={peak:.2f}")
    for m, name in enumerate(cd.STABILITY_METRICS):
        cross = {f"{thr:g}x": int(stab['median_cross_step'][m, t])
                 for t, thr in enumerate(cd.STABILITY_THRESHOLDS)}
        nbad = {f"{thr:g}x": int((stab['first_bad_step'][m, t] > 0).sum())
                for t, thr in enumerate(cd.STABILITY_THRESHOLDS)}
        print(f"STABILITY {name}: channels_past={json.dumps(nbad)} median_cross={json.dumps(cross)}")
    if res.truncated_at_step > 0:
        print(f"CLIMATE_ROLLOUT_TRUNCATED step={res.truncated_at_step} "
              f"channel={res.truncated_channel} member={args.member_id} out={res.out_path}")
        return 3
    print(f"CLIMATE_ROLLOUT_OK member={args.member_id} steps={res.n_steps_run} out={res.out_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one greppable line, then the traceback
        print(f"ERROR CLIMATE_ROLLOUT_FAILED {type(exc).__name__}: {str(exc).splitlines()[0][:300]}")
        raise
