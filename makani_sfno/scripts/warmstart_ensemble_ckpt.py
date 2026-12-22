#!/usr/bin/env python3
"""warmstart_ensemble_ckpt.py — a deterministic checkpoint -> the warm start of a noise-conditioned ensemble fine-tune.

Wraps :func:`sfno_training.models.warmstart.build_warmstart_checkpoint`: the SFNO's input layers get
``--n-noise-chan`` more input channels with zero weights (the EMA shadow too), so the fine-tune's first forward pass
equals the source model's whatever the noise. Point the fine-tune's ``pretrained_checkpoint_path`` at ``--out`` and
give it ``input_noise: {mode: "concatenate", n_channels: K, ...}`` with the same K. Everything else in the source
checkpoint is carried over except the optimizer state, whose input-layer moments keep the old width
(``warmstart.DROPPED_CHECKPOINT_KEYS``); PlasimTrainer's warm start reads ``model_state`` alone.

Imports torch: run it in a compute-node job (CLAUDE.md #3), never on a login node.

Output tokens (key on these, not on rc -- CLAUDE.md #14):
  WARMSTART_CKPT_OK out=… n_noise_chan=K ema=0|1 width=W->W+K …   rc 0  (exact structural check passed)
  WARMSTART_EQUIV_OK max_abs=… max_rel=… noise_rms=…              rc 0  (--verify-run-dir only)
  ERROR <reason>                                                  rc 1/2

Usage::

    python scripts/warmstart_ensemble_ckpt.py --src $RUN/training_checkpoints/ckpt_mp0_v39.tar \\
        --out $FT/warmstart_k4_ema.tar --n-noise-chan 4 --ema

    # plus the functional check: builds the source and the expanded model the way the rollouts do
    # (checkpoint_loader) and compares a forward pass on random inputs and random noise. makani's
    # comm.init needs a process group even at world size 1, hence torch.distributed.run.
    python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/warmstart_ensemble_ckpt.py \\
        --src … --out … --n-noise-chan 4 --ema --verify-run-dir $RUN
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--src", required=True, type=Path, help="Deterministic legacy checkpoint (ckpt_mp0_vNN.tar)")
    p.add_argument("--out", required=True, type=Path, help="Warm-start checkpoint to write")
    p.add_argument("--n-noise-chan", type=int, default=1,
                   help="Noise channels the fine-tune concatenates = its input_noise.n_channels "
                        "(default 1, makani's default when n_channels is unset)")
    p.add_argument("--ema", action="store_true",
                   help="Start from the EMA weights (the checkpoint's ema_state) instead of the raw ones")
    p.add_argument("--layer-hint", action="append", default=None,
                   help="Input-layer state-dict key suffix; repeatable. Default: encoder.fwd.0.weight and "
                        "residual_transform.weight (makani SFNO)")
    p.add_argument("--force", action="store_true", help="Overwrite --out")
    p.add_argument("--verify-run-dir", type=Path, default=None,
                   help="The SOURCE run dir (config.json + stats). Builds both models and compares one forward "
                        "pass, two noise draws; prints WARMSTART_EQUIV_OK")
    p.add_argument("--verify-device", default="auto")
    p.add_argument("--verify-tol", type=float, default=1e-6,
                   help="Pass if max|new - src| / max|src| <= this (default 1e-6, the contract's tolerance)")
    return p.parse_args(argv)


def _verify(args, n: int):
    """Max abs / rel difference between the source and the expanded model on random inputs and noise.

    Both models are built by ``checkpoint_loader.build_wrapper_from_checkpoint`` from the source run's
    ``config.json``; the expanded one additionally gets ``input_noise`` (white, concatenate, ``n`` channels) and
    the wider ``N_in_channels``, and loads ``--out`` through the same strict legacy restore the trainer uses.
    Precision: fp32 with TF32 off, so the two models (whose layers differ in width) are compared on the warm
    start alone, not on TF32/bf16 rounding of different-width reductions. The deterministic output corrections
    (Z3 hypsometric, dry-air, soil moisture) are switched off on both sides: they act identically on both
    outputs and are not part of the network.
    """
    import torch
    from eval_inference import _resolve_device
    from sfno_inference.checkpoint_loader import build_wrapper_from_checkpoint, load_eval_params
    from sfno_training.models import warmstart as ws

    device = _resolve_device(args.verify_device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def _params(noise: bool):
        p = load_eval_params(args.verify_run_dir, K=1)
        if int(p.get("n_noise_chan", 0) or 0) or p.get("input_noise", None):
            raise ValueError("WARMSTART_VERIFY: --verify-run-dir must be the deterministic SOURCE run")
        p.amp_enabled, p.amp_dtype = False, torch.float32
        p.z3_hypso_levels = None
        p.conserve_dry_air = False
        p.conserve_soil_moisture = False
        if noise:
            p.input_noise = {"type": "white", "mode": "concatenate", "n_channels": n}
            p.n_noise_chan = n
            p.N_in_channels = int(p.N_in_channels) + n
        return p

    p_src = _params(False)
    ref = build_wrapper_from_checkpoint(p_src, args.src, device=device)
    if args.ema:
        ck = torch.load(str(args.src), map_location="cpu", weights_only=False)
        ref.load_state_dict(ws.ema_model_state(ck["model_state"], ck["ema_state"]), strict=True)
        del ck
    new = build_wrapper_from_checkpoint(_params(True), args.out, device=device)

    H, W = (int(s) for s in ref.model.inp_shape)
    n_state, n_forcing = int(p_src.n_state_channels), int(p_src.n_forcing_channels)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, n_state, H, W, generator=g).to(device)
    xz = torch.randn(1, 1, n_forcing, H, W, generator=g).to(device)
    yz = torch.randn(1, 1, n_forcing, H, W, generator=g).to(device)
    for w in (ref, new):
        w.eval()
        w.preprocessor.cache_unpredicted_features(x, None, xz.clone(), yz.clone())

    with torch.inference_mode():
        y_ref = ref(x.clone()).to(torch.float64)
        max_abs, noise_rms = 0.0, float("inf")
        for _ in range(2):                      # each call draws fresh noise (replace_state=True)
            y_new = new(x.clone()).to(torch.float64)
            max_abs = max(max_abs, float((y_new - y_ref).abs().max()))
            eta = new.preprocessor.input_noise()
            noise_rms = min(noise_rms, float(eta.to(torch.float64).pow(2).mean().sqrt()))
    scale = float(y_ref.abs().max())
    return max_abs, max_abs / max(scale, 1e-30), noise_rms


def main(argv=None) -> int:
    args = _parse_args(argv)
    n = int(args.n_noise_chan)
    if n < 1:
        raise ValueError(f"--n-noise-chan {n}: must be >= 1")
    if args.out.resolve() == args.src.resolve():
        raise ValueError("--out is --src; refusing to overwrite the source checkpoint")
    if args.out.exists() and not args.force:
        raise FileExistsError(f"{args.out} exists; pass --force to overwrite")

    import torch
    from sfno_training.models import warmstart as ws

    ckpt = torch.load(str(args.src), map_location="cpu", weights_only=False)
    out = ws.build_warmstart_checkpoint(ckpt, n, use_ema=args.ema, layer_hint=args.layer_hint,
                                        source=str(args.src))
    info = out["warmstart_ensemble"]
    keys = info["expanded_keys"]
    src_model = (ws.ema_model_state(ckpt["model_state"], ckpt["ema_state"]) if args.ema
                 else ckpt["model_state"])
    problems = ws.check_expansion(src_model, out["model_state"], n, keys)
    if "ema_state" in out:
        problems += [f"ema_state {p}" for p in ws.check_expansion(ckpt["ema_state"], out["ema_state"], n, keys)]
    if problems:
        raise RuntimeError("WARMSTART_STRUCTURE: " + "; ".join(problems[:5]))
    del ckpt, src_model

    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    torch.save(out, str(partial))
    os.replace(partial, args.out)
    print(f"WARMSTART_CKPT_OK out={args.out} n_noise_chan={n} ema={int(args.ema)} "
          f"width={info['input_width'][0]}->{info['input_width'][1]} keys={','.join(info['expanded_keys'])} "
          f"ema_state={int('ema_state' in out)} dropped={','.join(info['dropped_keys']) or '-'}")
    del out

    if args.verify_run_dir is not None:
        max_abs, max_rel, noise_rms = _verify(args, n)
        if not noise_rms > 0:
            print(f"ERROR WARMSTART_EQUIV_VACUOUS noise_rms={noise_rms:g}: the expanded model drew no noise")
            return 2
        if max_rel <= args.verify_tol:
            print(f"WARMSTART_EQUIV_OK max_abs={max_abs:.3e} max_rel={max_rel:.3e} tol={args.verify_tol:g} "
                  f"noise_rms={noise_rms:.3f} draws=2")
            return 0
        print(f"ERROR WARMSTART_EQUIV_FAILED max_abs={max_abs:.3e} max_rel={max_rel:.3e} tol={args.verify_tol:g}")
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001 -- one greppable line, then the traceback
        print(f"ERROR WARMSTART_FAILED {type(exc).__name__}: {str(exc).splitlines()[0][:300]}")
        raise
