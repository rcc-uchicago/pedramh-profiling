#!/usr/bin/env python3
"""train_plasim.py — CLI entry for PlaSim → Makani SFNO training.

Mirrors stock ``makani/train.py::main`` for the runtime-injected params,
but instantiates :class:`sfno_training.trainer.PlasimTrainer` rather
than stock ``Trainer``. The PlasimTrainer's ``__init__`` installs the
three monkey-patches before stock ``Trainer.__init__`` runs.

Usage::

    python -m sfno_training.train_plasim \\
        --yaml_config /path/to/plasim_sim52_baseline.yaml \\
        --config plasim_sim52_astro_64x128 \\
        --run_num 0
"""

from __future__ import annotations

import hashlib
import logging
import os
from argparse import Namespace
from functools import partial
from math import prod

import torch

from makani.utils import argument_parser, comm, logging_utils, profiling
from makani.utils.profiling import Timer
from makani.utils.YParams import YParams

from sfno_training import compat
from sfno_training.trainer import PlasimEnsembleTrainer, PlasimTrainer


logger = logging.getLogger(__name__)


def _resolve_batch_sizes(params, data_parallel_size: int) -> int:
    """Resolve per-rank batch from a *global* ``params.batch_size``.

    Reads ``params.batch_size`` (already overwritten by an
    ``args.batch_size > 0`` CLI override at the call site) as the global
    batch, asserts divisibility by ``data_parallel_size``, stores both
    ``params['global_batch_size']`` and the per-rank ``params['batch_size']``,
    and returns the per-rank value. Behaviour-equivalent to the inline block
    that lived at this site before; lifted out so the divisibility contract
    is unit-testable without exercising the full CLI / ``comm.init`` path
    (docs/2026-05-05_ddp_throughput_fix_plan.md §I0).
    """
    global_batch = int(params.batch_size)
    assert global_batch % data_parallel_size == 0, (
        f"global_batch_size={global_batch} must be divisible "
        f"by data parallel size {data_parallel_size}"
    )
    params["global_batch_size"] = global_batch
    per_rank = global_batch // data_parallel_size
    params["batch_size"] = per_rank
    return per_rank


def _log_ddp_launch_summary(
    params,
    *,
    world_size: int,
    data_parallel_size: int,
) -> None:
    """Emit a single labelled block summarizing DDP / batch / dataloader config.

    Called once on rank 0 right after the file logger is configured so the
    output lands in both stdout and the per-experiment ``out.log``. Surfaces
    the inputs that drive A/B comparisons across the I1 sweep and the I2
    microbench (docs/2026-05-05_ddp_throughput_fix_plan.md §I0). All values
    come from ``params`` plus the ``world_size`` / ``data_parallel_size``
    that the caller derives from ``comm`` — nothing is hard-coded.
    """
    ema_cfg = params.get("ema", {}) or {}
    global_bs = int(params.get("global_batch_size", int(params.batch_size) * data_parallel_size))
    per_rank_bs = int(params.batch_size)
    lines = [
        "===== DDP launch summary =====",
        f"world_size                = {world_size}",
        f"data_parallel_size        = {data_parallel_size}",
        f"global_batch_size         = {global_bs}",
        f"per_rank_batch_size       = {per_rank_bs}",
        f"expected_train_steps_per_epoch  = floor(len(train) / {global_bs})",
        f"num_data_workers          = {params.get('num_data_workers', 0)}",
        f"prefetch_factor           = {params.get('prefetch_factor', None)}",
        f"persistent_workers        = {params.get('persistent_workers', None)}",
        f"multistep_count           = {params.get('multistep_count', 1)}",
        f"valid_autoreg_steps       = {params.get('valid_autoreg_steps', None)}",
        f"ema.enabled               = {bool(ema_cfg.get('enabled', False))}",
        f"ema_validation_period     = {params.get('ema_validation_period', 1)}",
        f"amp_mode                  = {params.get('amp_mode', 'none')}",
        f"checkpointing_level       = {params.get('checkpointing_level', 0)}",
        f"pretrained_checkpoint_path = {params.get('pretrained_checkpoint_path', None)}",
        f"resuming                  = {params.get('resuming', False)}",
    ]
    # Only for ensemble / ensemble-warm-start runs, so every other launch prints exactly what it did.
    if int(params.get("ensemble_size", 1) or 1) > 1 or params.get("warm_start_ensemble_from", None):
        noise = params.get("input_noise", None) or {}
        lines += [
            f"ensemble_size             = {params.get('ensemble_size', 1)}",
            f"input_noise               = {noise.get('type')}/{noise.get('mode')} n_channels={noise.get('n_channels')}",
            f"losses                    = {[l.get('type') for l in (params.get('losses', None) or [])]}",
            f"warm_start_ensemble_from  = {params.get('warm_start_ensemble_from', None)}",
        ]
    lines.append("==============================")
    for line in lines:
        logger.info(line)


def _write_warmstart_provenance(params, exp_dir: str) -> None:
    """Write warmstart_provenance.txt for a warm-started run.

    Documents the loaded source ckpt + the recipe knobs at launch time so
    eval-report rendering and post-hoc audits don't need to re-read SLURM
    logs. See docs/2026-05-14_v11_clip_warmstart_continuation_plan.md §6.1.
    """
    ckpt_path = params.get("pretrained_checkpoint_path")
    # The ensemble warm start (yaml warm_start_ensemble_from) gets the same sidecar plus three lines; the trainer
    # refuses both keys together.
    ensemble_src = params.get("warm_start_ensemble_from", None)
    if not ckpt_path and ensemble_src:
        ckpt_path = str(ensemble_src)
    if not ckpt_path:
        return
    out_path = os.path.join(exp_dir, "warmstart_provenance.txt")

    flavor = "unknown"
    base = os.path.basename(str(ckpt_path))
    if "best_ckpt_ema" in base:
        flavor = "best_ckpt_ema_mp0 (ema)"
    elif "best_ckpt" in base:
        flavor = "best_ckpt_mp0 (raw)"
    elif "ckpt_mp" in base:
        flavor = base

    size_bytes: object = "missing"
    sha256_hex: object = "missing"
    try:
        st = os.stat(ckpt_path)
        size_bytes = int(st.st_size)
        h = hashlib.sha256()
        with open(ckpt_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        sha256_hex = h.hexdigest()[:16]
    except OSError as exc:
        size_bytes = f"stat-failed: {exc}"
        sha256_hex = "n/a"

    input_noise = params.get("input_noise") or {}
    losses = params.get("losses") or []
    channel_weights = (losses[0].get("channel_weights") if losses else None)

    ema_cfg = params.get("ema", {}) or {}
    lines = [
        f"pretrained_checkpoint_path = {ckpt_path}",
        f"pretrained_checkpoint_flavor = {flavor}",
        f"pretrained_checkpoint_size_bytes = {size_bytes}",
        f"pretrained_checkpoint_sha256 = {sha256_hex}",
        "warmstart_load_order = after super().__init__, before EMAModel construction",
        f"lr_peak = {params.get('lr', None)}",
        (
            "lr_schedule = "
            f"{params.get('scheduler', None)}"
            f"(warmup={params.get('lr_warmup_steps', None)} epoch, "
            f"min={params.get('scheduler_min_lr', None)}, "
            f"T_max={params.get('scheduler_T_max', None)})"
        ),
        f"max_epochs = {params.get('max_epochs', None)}",
        f"batch_size_global = {params.get('global_batch_size', None)}",
        f"ema_decay = {ema_cfg.get('decay', None)}",
        f"optimizer_max_grad_norm = {params.get('optimizer_max_grad_norm', None)}",
        f"input_noise_sigma = {input_noise.get('sigma', None)}",
        f"channel_weights = {channel_weights}",
        f"n_history = {params.get('n_history', None)}",
        f"n_future = {params.get('n_future', None)}",
        f"multistep_count = {params.get('multistep_count', None)}",
    ]
    if ensemble_src and ckpt_path == str(ensemble_src):
        lines += [
            f"warm_start_ensemble_from = {ensemble_src}",
            f"warm_start_ensemble_ema = {bool(params.get('warm_start_ensemble_ema', True))}",
            f"ensemble_size = {params.get('ensemble_size', 1)}",
            f"input_noise = {dict(input_noise) if input_noise else None}",
            f"loss_types = {[l.get('type') for l in losses]}",
        ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("wrote warmstart provenance sidecar: %s", out_path)


def _maybe_seed_training(params, world_rank: int = 0) -> int | None:
    """Seed weight initialization from the config's optional ``seed`` key.

    makani never seeds the global generator, so without a ``seed`` every run starts
    from torch's fixed default generator state: the same initial weights and, through
    the sampler's default seed 0, the same data order. That is what keeps an arm
    paired with the run it is compared to. A ``seed`` (the seed control) changes
    both; the sampler reads the same key in ``plasim_trainer``. Unset makes no RNG
    call at all, so existing recipes are untouched.

    Every rank seeds identically; the model sync broadcasts rank 0's weights anyway.
    """
    seed = params.get("seed", None)
    if seed is None:
        return None
    seed = int(seed)
    torch.manual_seed(seed)   # CPU and every CUDA device
    if world_rank == 0:
        logging.info("TRAINING_SEED %d (weight init + sampler shuffle)", seed)
    return seed


def _world_size_from_env(names: tuple[str, ...], default: int = 1) -> int:
    """Return the largest positive world-size hint found in the environment."""
    world_size = default
    for name in names:
        value = os.environ.get(name)
        if value is None:
            continue
        try:
            parsed = int(value)
        except ValueError:
            continue
        if parsed > 0:
            world_size = max(world_size, parsed)
    return world_size


def _feature_parallel_sizes(args: Namespace):
    """``(fin, fout, matmul)`` from whichever flags the installed makani's parser defines:
    ``--fin/--fout_parallel_size`` on the pin, ``--matmul_parallel_size`` on main."""
    fin = int(getattr(args, "fin_parallel_size", 1))
    fout = int(getattr(args, "fout_parallel_size", 1))
    matmul = getattr(args, "matmul_parallel_size", None)
    return fin, fout, (None if matmul is None else int(matmul))


def _odirect_params(args: Namespace) -> dict:
    """O_DIRECT params from whichever flag the installed makani's parser defines.

    makani main replaced ``--enable_odirect`` with ``--odirect_config``; the params keys
    are unchanged and set the way upstream ``train.py:119`` sets them.
    """
    if hasattr(args, "odirect_config"):
        enable, alignment = argument_parser.parse_odirect_config(args.odirect_config)
        return {"enable_odirect": enable, "odirect_alignment": alignment}
    return {"enable_odirect": args.enable_odirect}


def _model_parallel_size(args: Namespace) -> int:
    fin, fout, matmul = _feature_parallel_sizes(args)
    return prod([args.h_parallel_size, args.w_parallel_size, fin * fout if matmul is None else matmul])


def _should_skip_distributed_init(args: Namespace) -> bool:
    """Single-rank ``--disable_ddp`` runs do not need torch.distributed.

    PhysicsNeMo's Slurm initializer expects launch-time variables that are
    absent in a plain ``sbatch`` shell on Stampede3. The SFNO smoke/tiny/short
    launchers are explicitly single-task jobs with ``--disable_ddp``, so avoid
    initializing a process group unless the user requested multiple ranks or
    model parallelism.
    """
    if not args.disable_ddp:
        return False
    if _model_parallel_size(args) != 1:
        return False
    world_size = _world_size_from_env(
        ("WORLD_SIZE", "SLURM_NTASKS", "SLURM_NPROCS", "OMPI_COMM_WORLD_SIZE"),
        default=1,
    )
    return world_size == 1


def main() -> None:
    parser = argument_parser.get_default_argument_parser()
    parser.add_argument(
        "--mode",
        default="train",
        type=str,
        choices=["train", "test"],
        help="Run training or perform a test.",
    )
    parser.add_argument(
        "--pretrained_checkpoint_path",
        default=None,
        type=str,
        help=(
            "Optional absolute path to a legacy makani checkpoint to warm-start "
            "model weights from (plan: 2026-05-14_v11_clip_warmstart_continuation). "
            "Single source of truth for the warm-start source — not a YAML field. "
            "Loads model_state ONLY; optimizer/scheduler/counters are kept fresh. "
            "Ignored when resuming from this run's own EXP_DIR."
        ),
    )
    args = parser.parse_args()

    params = YParams(os.path.abspath(args.yaml_config), args.config)

    # distributed wireup
    sizes, names = compat.model_parallel_layout(
        args.h_parallel_size, args.w_parallel_size, *_feature_parallel_sizes(args)
    )
    compat.set_model_parallel_params(params, sizes, names)
    params["parameters_reduction_buffer_count"] = args.parameters_reduction_buffer_count

    params["load_checkpoint"] = args.load_checkpoint
    params["save_checkpoint"] = args.save_checkpoint

    distributed_initialized = False
    with Timer() as timer:
        if _should_skip_distributed_init(args):
            world_rank = 0
        else:
            comm.init(
                model_parallel_sizes=params["model_parallel_sizes"],
                model_parallel_names=params["model_parallel_names"],
                verbose=False,
            )
            distributed_initialized = True
            world_rank = comm.get_world_rank()
    if world_rank == 0:
        if distributed_initialized:
            print(f"Communicators wireup time: {timer.time:.2f}s")
        else:
            print(
                "Communicators wireup skipped for single-rank "
                f"--disable_ddp run: {timer.time:.2f}s"
            )

    params["world_size"] = comm.get_world_size()
    if args.batch_size > 0:
        params.batch_size = args.batch_size
    _resolve_batch_sizes(params, comm.get_size("data"))

    if "optimizer_max_grad_norm" not in params:
        params["optimizer_max_grad_norm"] = 1.0

    if torch.cuda.is_available():
        torch.cuda.set_device(comm.get_local_rank())
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.enable_grad_anomaly_detection:
        torch.autograd.set_detect_anomaly(True)

    expDir = os.path.join(params.exp_dir, args.config, str(args.run_num))
    if world_rank == 0:
        logging.info(f"writing output to {expDir}")
        if not os.path.isdir(expDir):
            os.makedirs(expDir, exist_ok=True)
            os.makedirs(os.path.join(expDir, "training_checkpoints"), exist_ok=True)
            os.makedirs(os.path.join(expDir, "wandb"), exist_ok=True)

    params["experiment_dir"] = os.path.abspath(expDir)
    params["checkpoint_path"] = os.path.join(
        expDir, "training_checkpoints/ckpt_mp{mp_rank}_v{checkpoint_version}.tar"
    )
    params["best_checkpoint_path"] = os.path.join(
        expDir, "training_checkpoints/best_ckpt_mp{mp_rank}.tar"
    )

    resuming = True
    for mp_rank in range(comm.get_size("model")):
        checkpoint_fname = params.checkpoint_path.format(mp_rank=mp_rank, checkpoint_version=0)
        if params["load_checkpoint"] == "legacy" or mp_rank < 1:
            resuming = resuming and os.path.isfile(checkpoint_fname)
    params["resuming"] = resuming

    params["amp_mode"] = args.amp_mode
    params["jit_mode"] = args.jit_mode
    params["skip_validation"] = args.skip_validation
    params["skip_training"] = args.skip_training
    for key, value in _odirect_params(args).items():
        params[key] = value
    params["enable_s3"] = args.enable_s3
    params["checkpointing_level"] = args.checkpointing_level
    params["enable_synthetic_data"] = args.enable_synthetic_data
    params["split_data_channels"] = args.split_data_channels
    params["print_timings_frequency"] = args.print_timings_frequency
    params["multistep_count"] = args.multistep_count
    params["n_future"] = args.multistep_count - 1
    params["disable_ddp"] = args.disable_ddp
    params["enable_grad_anomaly_detection"] = args.enable_grad_anomaly_detection
    if args.pretrained_checkpoint_path:
        params["pretrained_checkpoint_path"] = args.pretrained_checkpoint_path

    if not hasattr(params, "wandb_dir") or params["wandb_dir"] is None:
        params["wandb_dir"] = expDir

    if world_rank == 0:
        logging_utils.config_logger()
        logging_utils.log_to_file(
            logger_name=None,
            log_filename=os.path.join(expDir, "out.log"),
        )
        logging_utils.log_versions()
        params.log(logging.getLogger())
        _log_ddp_launch_summary(
            params,
            world_size=comm.get_world_size(),
            data_parallel_size=comm.get_size("data"),
        )

    params["log_to_wandb"] = (world_rank == 0) and params["log_to_wandb"]
    params["log_to_screen"] = (world_rank == 0) and params["log_to_screen"]

    if "metadata_json_path" in params:
        params, _ = compat.parse_dataset_metadata_scoped(params["metadata_json_path"], params=params)
    else:
        raise RuntimeError(
            "params is missing 'metadata_json_path' — required for sfno_training "
            "(produced by plasim_makani_packager.metadata.write_outputs)."
        )

    if world_rank == 0:
        _write_warmstart_provenance(params, expDir)

    # Must run before the trainer builds the model: the seed decides the initial weights.
    _maybe_seed_training(params, world_rank)

    # ---- trainer selection: deterministic vs ensemble/CRPS ------------------
    # `ensemble_size` > 1 routes to makani's EnsembleTrainer, which folds the
    # ensemble dim into the batch and hands probabilistic losses a 5-D
    # (B, E, C, H, W) tensor. Below 2 members a CRPS loss degenerates to MAE,
    # so the knob is the config's `ensemble_size` and nothing else.
    #
    # ⚠ `local_ensemble_size` MUST be set here. makani sets it in
    # train_stochastic.py:93 and inference.py:157 but NOT in train.py, which is
    # the entrypoint this file is modelled on -- so EnsembleTrainer would hit an
    # AttributeError on params.local_ensemble_size. comm.init already creates
    # the `ensemble` data-parallel group at size 1 by default
    # (comm.py:117-118, data_parallel_names=["ensemble","batch"]), so with no
    # ensemble parallelism this is just ensemble_size.
    ensemble_size = int(params.get("ensemble_size", 1))
    if ensemble_size > 1:
        ens_group = comm.get_size("ensemble")
        if ensemble_size % ens_group != 0:
            raise ValueError(
                f"ensemble_size {ensemble_size} does not divide evenly across "
                f"{ens_group} ensemble-parallel ranks"
            )
        params["local_ensemble_size"] = ensemble_size // ens_group
        if world_rank == 0:
            logging.info(
                "ENSEMBLE mode: ensemble_size=%d, ensemble_parallel=%d, "
                "local_ensemble_size=%d -> PlasimEnsembleTrainer",
                ensemble_size,
                ens_group,
                params["local_ensemble_size"],
            )
        trainer = PlasimEnsembleTrainer(params, world_rank)
    else:
        params["local_ensemble_size"] = 1
        trainer = PlasimTrainer(params, world_rank)

    # B′ divergence probes: a no-op unless BPRIME_PROBE_DIR is set
    # (prereg runs/makani_eval/bprime_2026-11-14/prereg_probes_divergence_2026-11-16.md).
    from sfno_training.probes.bprime_probe import install as _install_bprime_probe
    _install_bprime_probe(trainer)

    # torch.profiler / CUPTI capture branch ported from
    # makani-src/makani/train.py:147-169. Default behaviour
    # (no --capture_ranks) is identical to a bare trainer.train() call.
    if args.capture_prefix is not None:
        out_dir = os.path.dirname(args.capture_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    if params.get("skip_training", False):
        # ⚠ MUST call train(). `skip_training` is handled INSIDE makani's train
        # loop -- deterministic_trainer.py:362 skips train_one_epoch, and :370
        # still runs validate_one_epoch -- so calling it is what makes
        # "restore and validate only" work. A bare `pass` here (the previous
        # behaviour) skipped the entire run: the job restored the checkpoint,
        # printed its init timers and exited 0 having validated NOTHING, with
        # no error and no output. That silently broke the `-v SKIP_TRAIN=1`
        # path both checkpoint-usage docs advertise as the one-command Polaris
        # validation run. Measured 2026-09-04 (7592332/3/6, 7592575/6/7).
        trainer.train()
    elif world_rank in args.capture_ranks:
        if args.capture_type == "torch":
            capture_prefix = (
                f"{args.capture_prefix}_rank{world_rank}"
                if args.capture_prefix is not None
                else None
            )
            trace_handler = partial(
                profiling.trace_handler,
                print_stats=True,
                export_trace_prefix=capture_prefix,
            )
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(
                    wait=args.capture_range_start - 1,
                    warmup=1,
                    active=args.capture_range_stop - args.capture_range_start,
                    repeat=1,
                ),
                on_trace_ready=trace_handler,
            ) as profiler_ctx:
                if args.capture_mode == "training":
                    trainer.train(training_profiler=profiler_ctx)
                elif args.capture_mode == "validation":
                    trainer.train(validation_profiler=profiler_ctx)
        elif args.capture_type == "cupti":
            with profiling.CUDAProfiler(
                capture_range_start=args.capture_range_start,
                capture_range_stop=args.capture_range_stop,
                enabled=True,
            ) as profiler_ctx:
                with torch.autograd.profiler.emit_nvtx(
                    enabled=True, record_shapes=False
                ):
                    if args.capture_mode == "training":
                        trainer.train(training_profiler=profiler_ctx)
                    elif args.capture_mode == "validation":
                        trainer.train(validation_profiler=profiler_ctx)
    else:
        trainer.train()

    if distributed_initialized:
        comm.cleanup()


if __name__ == "__main__":
    main()
