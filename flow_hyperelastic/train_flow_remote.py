"""
High-throughput remote training script for flow matching on multi-GPU CUDA servers.

Features:
- DDP (torchrun) for multi-GPU scaling
- AMP (bf16/fp16) on CUDA
- TF32 acceleration on Ampere+
- Tunable DataLoader workers/prefetch/persistent workers
- Gradient accumulation + clipping
- Rank-0 checkpointing compatible with generate_flow.py

Example:
  CUDA_VISIBLE_DEVICES=0,1,2,4 torchrun --standalone --nproc_per_node=4 \
    train_flow_remote.py \
    --data_dir ../hyperelastic_database \
    --save_dir ../artifacts/flow_checkpoints \
    --epochs 100 --batch_size 64 --num_workers 16 --amp --amp_dtype bf16

The defaults (--recipe legacy) train the 4-channel energy-conditioned model
with the smoothness penalty. The canonical stress-conditioned model
(CANONICAL_MODEL.json) is trained with --recipe canonical, which fills the
flags of scripts/run_graded_grid.sh (CANONICAL_RECIPE; explicit flags win):
  torchrun --standalone --nproc_per_node=3 train_flow_remote.py --recipe canonical \
    --data_dir <G3 db dir> --save_dir <new dir> --validation-data-dir <pools>/validation

Warm-start fine-tune options (2026-09-25, contract C6; every default is the
legacy value and leaves the training stream bit for bit unchanged):
  --uniform_t_mix P        replace each training t by U(0, 1) with prob. P
  --obs_noise_rel S        multiplicative Gaussian noise (std S) on every
                           observed stress value (stress-obs runs only)
  --obs_noise_abs_mpa A    additive Gaussian noise (std A MPa, applied to
                           P·mu0 before the division by mu0)
  --obs_lambda_mode continuous
                           draw observation stretches uniformly inside the
                           grid and interpolate the path tables (PCHIP with
                           the exact small-strain slope at lambda = 1)
                           instead of picking table entries (table mode snaps
                           the entries beyond lambda1 = 5 onto the boundary)
  --lambda_smooth 0        disables the H1 velocity penalty
All of them, and the in-grid lambda ranges of continuous mode, are recorded
in flow_config ("optim", "conditioning", "loss_weights") and run_manifest.
flow_config["validation"] also records how the selection metrics observe and
symmetrise: --val_obs_lambda_mode {table,continuous} (default table = the
legacy validation draws) and --val_s3_mode {strict,legacy,renorm} (default
strict; legacy = the pre-2026-09-25 zero-filled S3 in held-out E_P), recorded
as val_mse_obs_lambda_mode and ep_s3_mode.
With --use-class-cond the database's family ids are checked against
--num_classes / --null_class_id (--class_id_check off = legacy, no check).

Grid identity (2026-09-25, step 2 fix 3): every checkpoint stores its grid
(grid_config: x1_axis / x2_axis / grid_signature / n_admissible /
mask_sha256; flow_config["grid"]: signature, spacing, ranges; see
grid_identity.py). On --resume-checkpoint (resume or warm start) the
checkpoint's grid is compared with the database's by signature (legacy
checkpoints without one: axes inferred as linspace over the stored end points
with grid_size points, a warning says so); a mismatch raises unless
--allow_grid_change, which records "grid_change": {"from", "to"} in
run_manifest.json and flow_config. The database sha256 is NOT part of the
check (C5 was trained on another database with the same grid).
--validation-data-dir still requires a pool frozen against THIS database
(metadata source_db_sha256) on its grid; for a new database rebuild the
frozen pool from the same laws with rebuild_comparison_pool.py.

--pixel_weight {uniform, log_area} (default uniform = the legacy objective
bit for bit): log_area weights every pixel of the masked velocity MSE and of
the minibatch-OT pairing norm by its dual-cell area in (log x1, log x2),
normalised to mean 1 over the mask (pixel_weight_map). Recorded in
flow_config["pixel_weight"]. The validation MSE stays unweighted.

RNG seeding (2026-10-25): torch is seeded with --seed + rank; the validation
draws seed only the CPU generator (restored afterwards) and DistributedSampler
shuffles with --seed. Before, the validation draws reseeded every CUDA
generator (rank 0's GPU stream then followed --val-seed, not --seed) and the
sampler shuffled with seed 0 for every --seed; --legacy-seeding restores that
scheme (the G-series and canonical runs; --recipe canonical does not imply
it). Single-process CPU runs are bitwise unchanged. GPU training is not bitwise
reproducible in either scheme (bf16 AMP, TF32, cuDNN without deterministic
flags, NCCL). Recorded as flow_config / run_manifest "rng_seeding".
--batch_size is per rank: the canonical global batch is 64 x 3 ranks = 192
(a warning is logged when --recipe canonical runs with another global batch).
"""

import argparse
import json
import os
import time
import random
import numpy as np

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from flow_unet import SimpleUNet2D, count_parameters
from flow_matching import FlowMatchingScheduler
from train_flow import (
    HyperelasticDataset,
    sample_flow_time,
    sample_sparse_observations,
    pair_noise_minibatch_ot,
    compute_smoothness_loss,
    compute_stress_loss,
    compute_ref_loss,
    compute_convexity_loss,
    compute_path_monotonicity_loss,
    compute_path_stress_mono_L1_loss,
    compute_isotropy_eq_loss,
    build_loading_paths,
    build_eq_iso_grid,
    warn_grid_axis_convexity,
)
from flow_utils import add_bool_arg, unpack_batch
from grid_identity import (grid_record, grid_summary, checkpoint_grid_fields,
                           checkpoint_grid_record, check_checkpoint_grid, db_normalization_fn)
from stress_formulas import reference_pixel
from run_manifest import (collect_env_manifest, sha256_file, atomic_torch_save,
                          assert_fresh_save_dir, write_json)
from train_utils import (make_stratified_split, split_summary, mu0_scale_factors,
                         apply_mu0_augmentation, MetricsLogger, build_val_draws,
                         val_velocity_mse, heldout_path_stress_error, select_checkpoint,
                         validation_due, make_distributed_sampler, rng_seeding_record)

CHECKPOINT_SCHEMA_VERSION = 2


def _env_int(name, default):
    val = os.environ.get(name)
    if val is None:
        return default
    return int(val)


def setup_distributed(args):
    world_size = _env_int("WORLD_SIZE", 1)
    distributed = bool(args.distributed and world_size > 1)

    rank = 0
    local_rank = 0
    if distributed:
        rank = _env_int("RANK", 0)
        local_rank = _env_int("LOCAL_RANK", 0)
        dist.init_process_group(backend=args.backend)

    return distributed, rank, local_rank, world_size


def cleanup_distributed(distributed):
    if distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_rank0(rank):
    return rank == 0


def log(rank, msg):
    if is_rank0(rank):
        print(msg, flush=True)


def choose_device(args, local_rank):
    if args.device == "cpu":
        return torch.device("cpu")

    if args.device == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("Requested mps, but MPS is unavailable")

    # CUDA path
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)

    # cuda:N
    dev = torch.device(args.device)
    if dev.type != "cuda":
        raise RuntimeError(f"Unsupported device: {args.device}")
    torch.cuda.set_device(dev.index)
    return dev


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap_model(model):
    """The plain network under DDP and / or torch.compile: a compiled module
    (OptimizedModule) keeps the original as ``_orig_mod`` and prefixes its
    state_dict keys with '_orig_mod.', which neither the EMA copy nor
    generate_flow.load_checkpoint accept. The original shares the parameters."""
    model = model.module if isinstance(model, DDP) else model
    return getattr(model, "_orig_mod", model)


def maybe_all_reduce_scalar(value, device, distributed, op=dist.ReduceOp.SUM):
    t = torch.tensor([value], device=device, dtype=torch.float64)
    if distributed:
        dist.all_reduce(t, op=op)
    return float(t.item())


def validate_training_options(args, stress_mode, has_stress_paths=None):
    """Reject option combinations that would silently do nothing or fail
    later. ``has_stress_paths``: whether the training database has the
    per-mode stress paths (None = not checked)."""
    if getattr(args, "use_stress_obs", False) and has_stress_paths is False:
        raise ValueError("--use-stress-obs needs a database with per-mode stress paths "
                         "(uniaxial_P_normalized, ..., *_path_lams); %s has none. Use a database "
                         "curated with stress paths, or train the legacy 4-channel model without "
                         "--use-stress-obs" % getattr(args, "data_dir", "the database"))
    if getattr(args, "legacy_resume_optimizer_hparams", False) and not (
            getattr(args, "resume_checkpoint", None) and getattr(args, "resume_optimizer", True)):
        raise ValueError("--legacy-resume-optimizer-hparams acts on the optimizer state restored "
                         "from a checkpoint; it needs --resume-checkpoint and --resume-optimizer")
    if not 0.0 <= float(args.uniform_t_mix) <= 1.0:
        raise ValueError("--uniform_t_mix must lie in [0, 1]")
    if args.obs_noise_rel < 0 or args.obs_noise_abs_mpa < 0:
        raise ValueError("--obs_noise_rel / --obs_noise_abs_mpa must be >= 0")
    if args.lambda_smooth < 0:
        raise ValueError("--lambda_smooth must be >= 0")
    uses_obs_options = (args.obs_noise_rel > 0 or args.obs_noise_abs_mpa > 0
                        or args.obs_lambda_mode != "table")
    if uses_obs_options and not stress_mode:
        raise ValueError("--obs_noise_rel, --obs_noise_abs_mpa and --obs_lambda_mode "
                         "continuous act on the per-mode stress observations; they need "
                         "--use-stress-obs and a database with stress paths")


def validate_class_ids(args, family, label="training database"):
    """--use-class-cond: every family id of ``family`` must be a real class,
    i.e. lie in [0, num_classes) and differ from null_class_id. Otherwise the
    rows of that family are trained as the CFG null (unconditional) token --
    silently -- or index past the class embedding: a database curated with
    curate_treloar_principal_db.py --extra_families gives the first extra
    family id 13, the default --null_class_id. --class_id_check off (legacy)
    skips the check."""
    if not args.use_class_cond or getattr(args, "class_id_check", "error") == "off":
        return
    ids = np.unique(np.asarray(family))
    bad = ids[(ids < 0) | (ids >= args.num_classes) | (ids == args.null_class_id)]
    if bad.size:
        n_fam = int(ids.max()) + 1
        raise ValueError(
            f"--use-class-cond: the {label} has family ids {ids.tolist()}, but "
            f"--num_classes {args.num_classes} / --null_class_id {args.null_class_id} "
            f"make id(s) {bad.tolist()} the null token or out of range. Pass "
            f"--num_classes {n_fam + 1} --null_class_id {n_fam} (a checkpoint with a "
            f"different class embedding cannot be warm-started), train without "
            f"--use-class-cond, or --class_id_check off for the legacy behaviour.")


def validation_protocol_record(stress_mode, val_interval, val_s3_mode=None,
                               val_obs_lambda_mode="table"):
    """How the checkpoint-selection metrics are computed: the observation
    mode of the validation-MSE draws (--val_obs_lambda_mode, independent of
    the training --obs_lambda_mode) and the S3 mode of held-out E_P
    (--val_s3_mode; None = the default mode of
    generate_rubber_ensemble._apply_s3_symmetrise, 'strict' since 2026-09-25,
    or 'legacy' when the function has no mode argument)."""
    rec = {"val_mse_obs_lambda_mode": val_obs_lambda_mode, "ep_s3_mode": None}
    if stress_mode and val_interval > 0 and val_s3_mode is not None:
        rec["ep_s3_mode"] = val_s3_mode
    elif stress_mode and val_interval > 0:
        import inspect
        try:
            from generate_rubber_ensemble import _apply_s3_symmetrise
            mode = inspect.signature(_apply_s3_symmetrise).parameters.get("mode")
            rec["ep_s3_mode"] = "legacy" if mode is None else mode.default
        except Exception as exc:     # recorded, never fatal
            rec["ep_s3_mode"] = f"unknown ({type(exc).__name__})"
    return rec


def observation_lambda_ranges(args, dataset, stress_mode):
    """(λ_lo, λ_hi) per mode for --obs_lambda_mode continuous (None otherwise)."""
    if not stress_mode or args.obs_lambda_mode != "continuous":
        return None
    from stress_obs import continuous_lambda_ranges
    return continuous_lambda_ranges(
        {m: getattr(dataset, m + "_lams") for m in ("uniaxial", "pure_shear", "equibiaxial")},
        dataset.I1_grid, dataset.I2_grid, dataset.mask_2d,
        getattr(dataset, "representation", "principal_stretch"))


def validation_draw_mode(args, dataset, stress_mode):
    """build_val_draws keywords for --val_obs_lambda_mode: {} for 'table' (the
    legacy call), else the mode and the dataset's in-grid lambda ranges."""
    mode = getattr(args, "val_obs_lambda_mode", "table")
    if mode == "table" or not stress_mode:
        return {}
    from stress_obs import continuous_lambda_ranges
    ranges = continuous_lambda_ranges(
        {m: getattr(dataset, m + "_lams") for m in ("uniaxial", "pure_shear", "equibiaxial")},
        dataset.I1_grid, dataset.I2_grid, dataset.mask_2d,
        getattr(dataset, "representation", "principal_stretch"))
    return {"obs_lambda_mode": mode, "lam_ranges": ranges}


def training_option_record(args, lam_ranges=None):
    """The C6 training options as stored in flow_config["conditioning"]."""
    return {"obs_noise_rel": float(args.obs_noise_rel),
            "obs_noise_abs_mpa": float(args.obs_noise_abs_mpa),
            "obs_noise_scheme": "P*mu0*(1+rel*z1)+abs_mpa*z2, then /mu0; z from obs_rng",
            "obs_lambda_mode": args.obs_lambda_mode,
            "obs_lambda_ranges": ({m: [float(lo), float(hi)] for m, (lo, hi) in lam_ranges.items()}
                                  if lam_ranges else None),
            "obs_interp": ("pchip_exact_end" if args.obs_lambda_mode == "continuous" else None),
            "stress_transform": getattr(args, "stress_transform", "none")}


PIXEL_WEIGHTS = ("uniform", "log_area")


def _dual_lengths(u):
    """Dual-cell lengths of the nodes u_0 < ... < u_{n-1}: half the distance
    to each neighbour (one neighbour at the ends)."""
    u = np.asarray(u, dtype=np.float64)
    if u.size < 2:
        return np.ones_like(u)
    h = np.empty_like(u)
    h[1:-1] = 0.5 * (u[2:] - u[:-2])
    h[0] = 0.5 * (u[1] - u[0])
    h[-1] = 0.5 * (u[-1] - u[-2])
    return h


def pixel_weight_map(axis1, axis3, mask, scheme="uniform"):
    """Per-pixel weights of the masked MSE / OT pairing norm.

    'uniform' -> None (the legacy objective; callers keep the old code path).
    'log_area' -> (H, W) float64 array: the dual-cell area of every node in
    (log x1, log x3), zero outside ``mask``, normalised to mean 1 over the
    mask. The unweighted MSE counts pixels: 35.0 % of the admissible pixels
    of the graded grid G1 (linear lambda1 on [0.5, 5.25], log lambda3 on
    [0.09, 2], 3829 px) lie below lambda3 = 0.3 against 9.4 % on the shipped
    grid; with log_area weights both grids approximate the same integral over
    d(log l1) d(log l3) (29.2 % / 26.7 % of the weight below lambda3 = 0.3;
    the rest of the difference is G1's wider admissible box). Note that on
    the shipped linear grid log_area itself moves weight towards compression
    (9.4 % -> 26.7 %).
    """
    if scheme == "uniform":
        return None
    if scheme != "log_area":
        raise ValueError("unknown pixel weight scheme %r; choose from %s" % (scheme, PIXEL_WEIGHTS))
    a1 = np.asarray(axis1, dtype=np.float64)
    a3 = np.asarray(axis3, dtype=np.float64)
    if np.any(a1 <= 0) or np.any(a3 <= 0):
        raise ValueError("--pixel_weight log_area needs positive grid axes")
    m = np.asarray(mask, dtype=bool)
    area = np.outer(_dual_lengths(np.log(a1)), _dual_lengths(np.log(a3)))
    if np.any(area[m] <= 0):
        raise ValueError("--pixel_weight log_area needs strictly increasing grid axes")
    return np.where(m, area / area[m].mean(), 0.0)


def pixel_weight_record(scheme, weights):
    """flow_config["pixel_weight"]."""
    rec = {"scheme": scheme,
           "applies_to": [] if weights is None else ["masked_velocity_mse", "ot_pairing_norm"],
           "unweighted": ["val_mse", "smoothness / physics penalties", "train_mse_unmasked"]}
    if weights is not None:
        pos = weights[weights > 0]
        rec.update({"definition": "dual-cell area in (log x1, log x2), mean 1 over the mask",
                    "min": float(pos.min()), "max": float(pos.max())})
    return rec


def masked_velocity_mse(velocity_pred, velocity_target, domain_mask, pixel_weight=None):
    """The training MSE. ``pixel_weight`` None: exactly the legacy expression
    (sum of masked squared errors / number of masked pixels). Otherwise the
    weighted mean sum(w m e^2) / sum(w m) with the (1, 1, H, W) weights."""
    if pixel_weight is None:
        return ((velocity_pred - velocity_target) ** 2 * domain_mask).sum() / domain_mask.sum()
    wm = domain_mask * pixel_weight
    return ((velocity_pred - velocity_target) ** 2 * wm).sum() / wm.sum()


def resume_grid_check(args, header, dataset_grid, rank=0, db_normalization=None):
    """Compare the resume / warm-start checkpoint's grid (``header``: the
    loaded checkpoint dict, or its grid_config / flow_config / norm_params)
    with the database grid. Raises grid_identity.GridMismatchError on a
    mismatch unless --allow_grid_change. ``db_normalization``: the
    database's W normalization (grid_identity.db_normalization_fn), which
    identifies a legacy checkpoint's training data. Returns the check result
    (None without a resume)."""
    if header is None:
        return None
    import warnings
    ckpt_grid = checkpoint_grid_record(header)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = check_checkpoint_grid(ckpt_grid, dataset_grid,
                                    allow_grid_change=bool(getattr(args, "allow_grid_change", False)),
                                    label="resume checkpoint %s" % args.resume_checkpoint,
                                    db_normalization=db_normalization)
    res["warnings"] = [str(w.message) for w in caught]
    for w in caught:
        log(rank, "[grid] warning: %s" % w.message)
    log(rank, "[grid] resume checkpoint grid: %s (source %s)" % (res["status"], res["source"]))
    return res


def maybe_resume_from_checkpoint(args, base_model, ema_model, optimizer, device, rank):
    """
    Optionally resume model/EMA/optimizer state from a checkpoint.

    Returns:
        start_epoch, best_loss, resume_info (dict or None)
    """
    if not args.resume_checkpoint:
        return 1, float("inf"), None

    ckpt_path = args.resume_checkpoint
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Allowlist of keys that may legitimately be MISSING from a pre-Stage-4
    # checkpoint when resuming into a model with `num_classes` set. Anything
    # missing outside this allowlist — or any unexpected key in the
    # checkpoint — signals genuine architecture drift and should hard-fail.
    allow_missing = {"class_embed.weight"}

    def _load_allowlist(target, state_dict, label):
        missing, unexpected = target.load_state_dict(state_dict, strict=False)
        bad_missing = set(missing) - allow_missing
        assert not bad_missing, (
            f"[resume] {label}: unexpected missing keys: {sorted(bad_missing)}")
        assert not unexpected, (
            f"[resume] {label}: unexpected extra keys: {sorted(unexpected)}")
        fresh = sorted(set(missing) & allow_missing)
        if fresh:
            log(rank, f"[resume] {label}: fresh-initialised keys: {fresh}")

    if "model_state" in ckpt:
        _load_allowlist(base_model, ckpt["model_state"], "model")
    elif "ema_model_state" in ckpt:
        _load_allowlist(base_model, ckpt["ema_model_state"], "model<-ema")
    else:
        raise KeyError("Resume checkpoint missing model_state/ema_model_state")

    if "ema_model_state" in ckpt:
        _load_allowlist(ema_model, ckpt["ema_model_state"], "ema")
    else:
        ema_model.load_state_dict(base_model.state_dict())

    optimizer_restored, ckpt_hparams = False, None
    legacy_hparams = bool(getattr(args, "legacy_resume_optimizer_hparams", False))
    if args.resume_optimizer and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        optimizer_restored = True
        # load_state_dict also replaced lr / initial_lr / weight_decay by the
        # checkpoint's values (e.g. the end of its cosine, lr * 0.01)
        g0 = optimizer.param_groups[0]
        ckpt_hparams = {k: (float(g0[k]) if k in g0 else None) for k in ("lr", "initial_lr", "weight_decay")}
        if legacy_hparams:
            log(rank, f"[resume] optimizer state restored; --legacy-resume-optimizer-hparams: "
                      f"the checkpoint's lr {ckpt_hparams['lr']:.3e} / weight_decay "
                      f"{ckpt_hparams['weight_decay']} are kept, --lr / --weight_decay ignored")
        else:
            reset_optimizer_hparams(optimizer, args.lr, args.weight_decay)
            log(rank, f"[resume] optimizer state restored (moments); lr / initial_lr / weight_decay "
                      f"set to --lr {args.lr:.3e} / --weight_decay {args.weight_decay} "
                      f"(checkpoint: lr {ckpt_hparams['lr']:.3e}, weight_decay {ckpt_hparams['weight_decay']})")
    elif args.resume_optimizer:
        log(rank, "[resume] optimizer_state not found; starting optimizer fresh"
                  + (" (--legacy-resume-optimizer-hparams has no effect: --lr / --weight_decay "
                     "are used)" if legacy_hparams else ""))

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best_loss = float(ckpt.get("loss", float("inf")))
    if getattr(args, "reset_best", False):
        best_loss = float("inf")
        log(rank, "[resume] --reset-best: best_loss reset to +inf "
                  "(new loss weights make the old value incommensurable)")
    log(
        rank,
        f"[resume] loaded {ckpt_path} | start_epoch={start_epoch} | best_loss={best_loss:.6f}",
    )
    resume_info = {
        "path": ckpt_path,
        "sha256": sha256_file(ckpt_path),
        "epoch": int(ckpt.get("epoch", 0)),
        "loss": float(ckpt.get("loss", float("nan"))),
        "norm_params": ckpt.get("norm_params"),
        "flow_config": ckpt.get("flow_config"),
        "resume_optimizer": bool(args.resume_optimizer),
        "optimizer_restored": optimizer_restored,
        "optimizer_hparams": (None if not optimizer_restored else
                              "checkpoint (legacy)" if legacy_hparams else "cli"),
        "checkpoint_optimizer_hparams": ckpt_hparams,
        "reset_best": bool(getattr(args, "reset_best", False)),
    }
    return start_epoch, best_loss, resume_info


def reset_optimizer_hparams(optimizer, lr, weight_decay):
    """lr, initial_lr (the scheduler's base lr) and weight_decay of every
    param group := the CLI values; the restored moments (Adam state) stay."""
    for group in optimizer.param_groups:
        group["lr"] = float(lr)
        group["initial_lr"] = float(lr)
        group["weight_decay"] = float(weight_decay)


def make_lr_scheduler(optimizer, args):
    """Cosine from --lr to 0.01 --lr over --epochs epochs."""
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)


def optimizer_start_record(optimizer, resume_info=None):
    """The hyper-parameters the first epoch actually runs with."""
    g0 = optimizer.param_groups[0]
    restored = bool((resume_info or {}).get("optimizer_restored"))
    return {"lr": float(g0["lr"]), "weight_decay": float(g0["weight_decay"]),
            "source": ((resume_info or {}).get("optimizer_hparams") if restored else "cli"),
            "optimizer_state": "resume_checkpoint" if restored else "fresh"}


def train_remote(args):
    distributed, rank, local_rank, world_size = setup_distributed(args)
    device = choose_device(args, local_rank)

    # Throughput knobs for A100 class hardware.
    if device.type == "cuda" and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed_everything(args.seed + rank)

    log(rank, f"Device: {device}, distributed={distributed}, world_size={world_size}, rank={rank}")
    log(rank,
        f"Loss weights: mse=1.0, smooth={args.lambda_smooth}, "
        f"stress={args.lambda_stress}, ref={args.lambda_ref}, "
        f"convex={args.lambda_convex}, path_convex={args.lambda_path_convex}, "
        f"stress_mono_l1={args.lambda_stress_mono_l1}, "
        f"isotropy_eq={args.lambda_isotropy_eq} | "
        f"LR={args.lr:.2e}, epochs={args.epochs}, batch={args.batch_size}")
    recipe = getattr(args, "recipe", "legacy")
    log(rank, f"Recipe: {recipe}" + (" (the canonical G3 flags; explicit flags override)"
                                     if recipe == "canonical" else " (the trainer's own defaults)"))
    if recipe == "canonical" and not args.validation_data_dir:
        log(rank, "[warn] --recipe canonical selects checkpoints on the frozen validation pool; "
                  "without --validation-data-dir the internal split is used instead")
    global_batch = args.batch_size * world_size * args.grad_accum_steps
    if recipe == "canonical" and global_batch != CANONICAL_GLOBAL_BATCH:
        log(rank, f"[warn] --recipe canonical: global batch {args.batch_size} per rank x {world_size} "
                  f"rank(s) x {args.grad_accum_steps} accumulation step(s) = {global_batch}, not the "
                  f"canonical 64 x 3 = {CANONICAL_GLOBAL_BATCH} (--batch_size is per rank; on one GPU "
                  f"--grad_accum_steps 3 approximates the canonical run)")
    rng_seeding = rng_seeding_record(args.seed, args.legacy_seeding, distributed)
    log(rank, f"RNG seeding: {rng_seeding['scheme']} (torch seed = --seed + rank; validation draws: "
              f"{rng_seeding['validation_draws']}; DistributedSampler seed: "
              f"{rng_seeding['distributed_sampler_seed']})")

    fixed_norm_params = None
    resume_header = None
    if args.resume_checkpoint:
        checkpoint_header = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        fixed_norm_params = checkpoint_header.get("norm_params")
        if fixed_norm_params is None:
            raise ValueError("Warm-start checkpoint must contain its fixed normalization")
        fixed_norm_params = {k: fixed_norm_params[k] for k in ("w_mean", "w_std", "transform_log")}
        # Only the (small) grid / config records are kept for the grid check.
        resume_header = {k: checkpoint_header.get(k) for k in ("grid_config", "flow_config", "norm_params")}
        del checkpoint_header
    dataset = HyperelasticDataset(args.data_dir, transform_log=True, fixed_norm_params=fixed_norm_params)
    if dataset.evaluation_only:
        raise ValueError("An evaluation-only database cannot be used for training")
    norm_params = dataset.get_normalization_params()
    rep = getattr(dataset, "representation", "invariant")
    I1g = getattr(dataset, "I1_grid", None)
    I2g = getattr(dataset, "I2_grid", None)
    if I1g is None or I2g is None:
        I1g = np.linspace(3.0, 12.0, dataset.grid_size)
        I2g = np.linspace(3.0, 12.0, dataset.grid_size)
    # Grid identity of the training database; a resume / warm-start checkpoint
    # must have been trained on the same grid (--allow_grid_change overrides).
    db_grid = grid_record(I1g, I2g, dataset.mask_2d, rep)
    log(rank, "Grid: %s spacing, signature %s" % (db_grid["spacing"], db_grid["signature"]))
    # the database's own W statistics (the dataset's w_mean / w_std are the
    # checkpoint's fixed ones on a warm start)
    grid_check = resume_grid_check(args, resume_header, db_grid, rank,
                                   db_normalization=db_normalization_fn({"W_normalized": dataset.W_flat}))
    grid_change = (grid_check or {}).get("grid_change")
    pixel_weights = pixel_weight_map(I1g, I2g, dataset.mask_2d, getattr(args, "pixel_weight", "uniform"))
    pixel_weight_info = pixel_weight_record(getattr(args, "pixel_weight", "uniform"), pixel_weights)
    stress_mode = bool(args.use_stress_obs and getattr(dataset, "has_stress_paths", False))
    loss_norm = norm_params if args.physics_loss_space == "physical" else None
    # --use-stress-obs without stress paths is refused here (the network would
    # be built with 8 input channels and fed 4), so stress_mode == --use-stress-obs
    validate_training_options(args, stress_mode,
                              has_stress_paths=bool(getattr(dataset, "has_stress_paths", False)))
    validate_class_ids(args, dataset.family)
    if args.lambda_convex > 0 and warn_grid_axis_convexity(I1g, I2g):
        log(rank, "[warn] --lambda_convex > 0 on a non-uniform grid: the grid-axis convexity "
                  "penalty is taken in the pixel index, not in lambda (objective unchanged)")
    obs_lam_ranges = observation_lambda_ranges(args, dataset, stress_mode)
    obs_options = training_option_record(args, obs_lam_ranges)
    log(rank, f"Training options: uniform_t_mix={args.uniform_t_mix}, "
              f"obs_noise_rel={args.obs_noise_rel}, obs_noise_abs_mpa={args.obs_noise_abs_mpa}, "
              f"obs_lambda_mode={args.obs_lambda_mode}"
              + (f", in-grid lambda ranges={obs_options['obs_lambda_ranges']}" if obs_lam_ranges else ""))

    # Stratified validation split (held-out samples never enter the loader).
    train_idx, val_idx = make_stratified_split(dataset.family, args.val_frac, args.val_seed)
    split_info = split_summary(dataset.family, train_idx, val_idx)
    split_info.update({"val_frac": float(args.val_frac), "val_seed": int(args.val_seed), "stratify": "family"})
    from torch.utils.data import Subset
    train_set = Subset(dataset, train_idx.tolist()) if len(val_idx) > 0 else dataset
    log(rank, f"Split: {split_info['n_train']} train / {split_info['n_val']} val (stratified by family, seed {args.val_seed})")
    validation_dataset, selection_idx = dataset, val_idx
    validation_info = {"scope": "excluded_from_finetuning_only", "n_samples": int(len(val_idx)),
                       "pretraining_independence": False}
    if args.validation_data_dir:
        validation_dataset = HyperelasticDataset(args.validation_data_dir, transform_log=True,
                                                 fixed_norm_params=norm_params)
        metadata_path = os.path.join(args.validation_data_dir, "metadata.json")
        with open(metadata_path) as stream:
            validation_metadata = json.load(stream)
        if not validation_dataset.evaluation_only or validation_metadata.get("subset") != "validation":
            raise ValueError("--validation-data-dir must name the frozen validation subset, never the test subset")
        training_hash = sha256_file(os.path.join(args.data_dir, "hyperelastic_db.npz"))
        if validation_metadata.get("source_db_sha256") != training_hash:
            raise ValueError("The external validation pool was not frozen against this training database; "
                             "rebuild it for this database from the same laws with "
                             "rebuild_comparison_pool.py (--pool-dir, --db-path, --output-dir)")
        if (validation_dataset.representation != rep or
                not np.array_equal(validation_dataset.I1_grid, dataset.I1_grid) or
                not np.array_equal(validation_dataset.I2_grid, dataset.I2_grid) or
                not np.array_equal(validation_dataset.mask_2d, dataset.mask_2d)):
            raise ValueError("External validation must use the unchanged source grid and mask "
                             "(rebuild_comparison_pool.py re-evaluates the pool on this database's grid)")
        selection_idx = np.arange(len(validation_dataset), dtype=int)
        validation_info = {"scope": "fresh_parameter_draws_same_families", "pretraining_independence": True,
                           "data_dir": args.validation_data_dir, "n_samples": int(len(selection_idx)),
                           "db_sha256": sha256_file(os.path.join(args.validation_data_dir, "hyperelastic_db.npz")),
                           "sample_ids": validation_dataset.sample_ids.tolist(),
                           "norm_params": norm_params, "scored_subset": "unused_path_points",
                           "internal_monitor_scope": "excluded_from_finetuning_but_seen_in_pretraining"}
        log(rank, "External validation: {} fresh samples; original {} samples are an internal monitor only".format(
            len(selection_idx), len(val_idx)))
        validate_class_ids(args, validation_dataset.family, label="validation database")
    validation_info.update(validation_protocol_record(stress_mode, args.val_interval,
                                                      val_s3_mode=getattr(args, "val_s3_mode", "strict"),
                                                      val_obs_lambda_mode=getattr(args, "val_obs_lambda_mode", "table")))

    sampler = None
    if distributed:
        # shuffle seed --seed (0 for every --seed with --legacy-seeding)
        sampler = make_distributed_sampler(train_set, args.seed, args.legacy_seeding,
                                           num_replicas=world_size, rank=rank)

    loader_kwargs = {
        "dataset": train_set,
        "batch_size": args.batch_size,
        "shuffle": sampler is None,
        "sampler": sampler,
        "num_workers": args.num_workers,
        "pin_memory": args.pin_memory and device.type == "cuda",
        "drop_last": False,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = args.persistent_workers
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    loader = DataLoader(**loader_kwargs)

    unet_cls_kwargs = (
        {"num_classes": args.num_classes,
         "null_class_idx": args.null_class_id}
        if args.use_class_cond else {})
    unet_cls_kwargs["use_coord_conv"] = bool(getattr(args, "use_coord_conv", False))
    model = SimpleUNet2D(
        in_channels=(8 if args.use_stress_obs else 4),
        out_channels=1, time_dim=256, dropout=args.dropout,
        **unet_cls_kwargs,
    ).to(device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model, mode=args.compile_mode)

    if distributed:
        if device.type == "cuda":
            model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        else:
            model = DDP(model)

    base_model = unwrap_model(model)
    log(rank, f"Model parameters: {count_parameters(base_model):,}")

    scheduler = FlowMatchingScheduler(device=device)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_sched = make_lr_scheduler(optimizer, args)

    ema_model = SimpleUNet2D(
        in_channels=(8 if args.use_stress_obs else 4),
        out_channels=1, time_dim=256, dropout=0.0,
        **unet_cls_kwargs,
    ).to(device)
    ema_model.load_state_dict(base_model.state_dict())
    ema_decay = args.ema_decay

    pixel_weight_t = (None if pixel_weights is None else
                      torch.as_tensor(pixel_weights, dtype=torch.float32, device=device)[None, None])
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler_enabled = use_amp and amp_dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    if is_rank0(rank):
        assert_fresh_save_dir(args.save_dir, allow_existing=args.allow_existing_save_dir)
    if distributed:
        dist.barrier()
    os.makedirs(args.save_dir, exist_ok=True)
    start_epoch, best_loss, resume_info = maybe_resume_from_checkpoint(
        args, base_model, ema_model, optimizer, device, rank
    )
    if (resume_info or {}).get("optimizer_restored") and not args.legacy_resume_optimizer_hparams:
        # the restored optimizer now carries --lr / --weight_decay; the cosine
        # restarts from --lr (the scheduler built above captured the
        # checkpoint's lr through the load and would decay from there)
        lr_sched = make_lr_scheduler(optimizer, args)
    optim_start = optimizer_start_record(optimizer, resume_info)
    log(rank, f"Optimizer start: lr {optim_start['lr']:.3e}, weight_decay {optim_start['weight_decay']} "
              f"({optim_start['optimizer_state']} optimizer state, hyper-parameters from {optim_start['source']})")
    if resume_info is not None and resume_info.get("norm_params") and not args.allow_norm_mismatch:
        rn = resume_info["norm_params"]
        drift = max(abs(float(rn.get("w_mean", norm_params["w_mean"])) - norm_params["w_mean"]),
                    abs(float(rn.get("w_std", norm_params["w_std"])) - norm_params["w_std"]))
        if drift > 1e-6:
            raise RuntimeError(f"norm_params drift between resume checkpoint and dataset ({drift:.3e}); "
                               "warm-starting would be invalid. Pass --allow-norm-mismatch to override.")
    db_npz = os.path.join(args.data_dir, "hyperelastic_db.npz")
    metrics = MetricsLogger(os.path.join(args.save_dir, "metrics.jsonl"), enabled=is_rank0(rank))
    run_manifest = {
        "run_name": args.run_name, "schema": CHECKPOINT_SCHEMA_VERSION,
        "env": collect_env_manifest(), "args": vars(args),
        "data": {"db_dir": args.data_dir, "db_npz_sha256": sha256_file(db_npz) if os.path.isfile(db_npz) else None,
                 "representation": rep, "n_samples": int(dataset.N), "n_admissible": int(dataset.mask_2d.sum()),
                 "grid_size": int(dataset.grid_size), "norm_params": norm_params,
                 "normalization_source": "resume_checkpoint" if args.resume_checkpoint else "training_database"},
        "split": split_info, "validation": validation_info, "resume": resume_info,
        "started_epoch": int(start_epoch),
        "optim_start": optim_start,
        "training_options": dict(obs_options, uniform_t_mix=float(args.uniform_t_mix),
                                 lambda_smooth=float(args.lambda_smooth)),
        "grid": grid_summary(db_grid),
        "grid_check": ({k: v for k, v in grid_check.items() if k != "grid_change"}
                       if grid_check else None),
        "grid_change": grid_change,
        "pixel_weight": pixel_weight_info,
        "rng_seeding": rng_seeding,
        "previous_metrics_moved_to": metrics.rotated_to,
        "logged_loss_columns": {"MaskedMSE / train_mse_masked": "masked velocity MSE (the pixel-weighted "
                                                                "one with --pixel_weight log_area)",
                                "TotalLoss / train_loss": "MSE + the weighted penalties (checkpoint_best.pt)"},
    }
    if is_rank0(rank):
        write_json(run_manifest, os.path.join(args.save_dir, "run_manifest.json"))
        write_json({"train_idx": train_idx.tolist(), "val_idx": val_idx.tolist()},
                   os.path.join(args.save_dir, "split_indices.json"))
    val_draws = None
    stress_transform = getattr(args, "stress_transform", "none")
    if is_rank0(rank) and len(selection_idx) > 0 and args.val_interval > 0:
        val_draws = build_val_draws(validation_dataset, selection_idx, args.val_seed, use_stress_obs=stress_mode,
                                    n_obs_range=(args.n_obs_min, args.n_obs_max),
                                    min_obs_conditional=args.min_obs_conditional, p_uncond=args.p_uncond,
                                    time_distribution=args.time_distribution,
                                    legacy_seeding=args.legacy_seeding,
                                    stress_transform=stress_transform,
                                    **validation_draw_mode(args, validation_dataset, stress_mode))
    internal_monitor_draws = None
    if is_rank0(rank) and args.validation_data_dir and len(val_idx) > 0 and args.val_interval > 0:
        internal_monitor_draws = build_val_draws(dataset, val_idx, args.val_seed, use_stress_obs=stress_mode,
                                                n_obs_range=(3, 15), min_obs_conditional=3,
                                                p_uncond=args.p_uncond, time_distribution=args.time_distribution,
                                                legacy_seeding=args.legacy_seeding,
                                                stress_transform=stress_transform,
                                                **validation_draw_mode(args, dataset, stress_mode))
    val_class_id = None
    if args.use_class_cond and len(selection_idx) > 0:
        val_class_id = torch.as_tensor(np.asarray(validation_dataset.family)[selection_idx], dtype=torch.long)
    best_val = {"mse": float("inf"), "epoch": None}
    best_ep = {"eq": float("inf"), "epoch": None}
    metric_rows = []
    end_epoch = start_epoch + args.epochs - 1
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")

    # Reference-configuration pixel (undeformed state in the DB's representation).
    ref_i, ref_j = 0, 0
    if args.lambda_ref > 0:
        ref_i, ref_j = reference_pixel(dataset.mask_2d, I1g, I2g, rep)
        log(rank, f"Reference pixel [{rep}]: grid[{ref_i},{ref_j}] = ({I1g[ref_i]:.3f}, {I2g[ref_j]:.3f})")

    # Pre-compute the three loading-path grids (uniaxial, pure-shear,
    # equibiaxial) for the path-based losses (path-convex and/or
    # stress-mono-L1). Each rank builds its own copy (CPU operation,
    # trivial cost) and moves it to its device.
    path_grids = None
    if args.lambda_path_convex > 0 or args.lambda_stress_mono_l1 > 0:
        path_grids = build_loading_paths(I1g, I2g, rep, K=48).to(device)
        log(rank, f"Loading paths built: shape={tuple(path_grids.shape)}, "
                  f"representation={rep}")

    # Stage 5 / Phase 2 / O2.1: equibiaxial isotropy-consistency lookup.
    # Penalises ∂W̃/∂λ_1 along the equibiaxial ray (λ, λ⁻²); for an
    # isotropic incompressible material this partial derivative vanishes
    # exactly there. Phase 0 / O0.1 measured Stage 3 generated samples
    # at R_eq ≈ 7× the DB locking-family baseline, motivating this loss.
    eq_iso_grid = None
    eq_iso_delta_l1_norm = None
    if args.lambda_isotropy_eq > 0:
        rep = getattr(dataset, "representation", "invariant")
        if rep != "principal_stretch":
            log(rank, "[warn] --lambda_isotropy_eq > 0 but DB representation "
                      "is not principal_stretch; eq isotropy loss disabled.")
        else:
            I1g = getattr(dataset, "I1_grid", None)
            I2g = getattr(dataset, "I2_grid", None)
            eq_iso_grid_cpu, eq_iso_delta_l1_norm = build_eq_iso_grid(
                I1g, I2g, K=20, delta_l1=0.005,
                lam_min=1.05, lam_max=2.60,
            )
            eq_iso_grid = eq_iso_grid_cpu.to(device)
            log(rank, f"Eq isotropy grid built: shape={tuple(eq_iso_grid.shape)}, "
                      f"K=20, delta_l1=0.005, λ in [1.05, 2.60]")

    grid_gc, grid_fc = checkpoint_grid_fields(db_grid)
    for epoch in range(start_epoch, end_epoch + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        # Observation / augmentation RNG keyed on (seed, rank, epoch): reproducible and rank-distinct.
        obs_rng = np.random.default_rng(np.random.SeedSequence([int(args.seed), int(rank), int(epoch)]))

        model.train()
        epoch_loss_sum = 0.0
        epoch_mse_sum = 0.0
        epoch_unmasked_sum = 0.0
        n_batches = 0
        n_samples_seen = 0
        obs_sum = 0.0
        requested_obs_sum = 0.0
        obs_zero = 0.0
        obs_min = float("inf")
        obs_max = 0.0

        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, start=1):
            # HyperelasticDataset now returns (W_2d, mask, sample_idx) — unpack
            # flexibly so a 2-tuple legacy dataset still works.
            W_2d, domain_mask, sample_idx = unpack_batch(batch)
            W_2d = W_2d.to(device, non_blocking=True)
            domain_mask = domain_mask.to(device, non_blocking=True)
            if args.channels_last and device.type == "cuda":
                W_2d = W_2d.to(memory_format=torch.channels_last)
                domain_mask = domain_mask.to(memory_format=torch.channels_last)

            B = W_2d.shape[0]

            # Stage 4: per-sample class id with CFG null-dropout.
            # Uses ``dataset.family`` (loaded at HyperelasticDataset init)
            # indexed on the batch's sample_idx. Null-dropout replaces a
            # fraction p_class_uncond of samples with the null token so
            # that CFG guidance has a meaningful unconditional branch.
            if args.use_class_cond and sample_idx is not None:
                fam_np = dataset.family[sample_idx.cpu().numpy()]
                class_id = torch.as_tensor(
                    fam_np, dtype=torch.long, device=device)
                drop = torch.rand(B, device=device) < args.p_class_uncond
                class_id = torch.where(
                    drop,
                    torch.full_like(class_id, args.null_class_id),
                    class_id,
                )
            else:
                class_id = None

            # Build observations. Stress-conditioning if the dataset has the
            # per-mode stress paths (Phase-1 DB); otherwise fall back to the
            # legacy (obs_W, obs_mask) path.
            if stress_mode:
                from stress_obs import build_stress_obs_batch_torch
                sample_idx_np = sample_idx.cpu().numpy() if sample_idx is not None \
                    else np.arange(B)
                obs_6ch, requested_obs_counts = build_stress_obs_batch_torch(
                    W_2d, domain_mask, dataset, sample_idx_np,
                    n_obs_range=(args.n_obs_min, args.n_obs_max),
                    p_uncond=args.p_uncond,
                    min_obs_conditional=args.min_obs_conditional,
                    rng=obs_rng,
                    return_counts=True,
                    obs_lambda_mode=args.obs_lambda_mode,
                    lam_ranges=obs_lam_ranges,
                    obs_noise_rel=args.obs_noise_rel,
                    obs_noise_abs_mpa=args.obs_noise_abs_mpa,
                    stress_transform=stress_transform,
                )
            else:
                obs_W, obs_mask = sample_sparse_observations(
                    W_2d, domain_mask,
                    n_obs_range=(args.n_obs_min, args.n_obs_max),
                    p_uncond=args.p_uncond,
                    min_obs_conditional=args.min_obs_conditional,
                    X1_grid=I1g, X2_grid=I2g, representation=rep,
                )

            # μ0 scale augmentation: rescale the energy and the stress channels together.
            if args.mu0_aug_logsigma > 0:
                scale = mu0_scale_factors(B, args.mu0_aug_logsigma, obs_rng)
                if stress_mode:
                    W_2d, obs_6ch = apply_mu0_augmentation(
                        W_2d, obs_6ch, scale, norm_params, domain_mask,
                        stress_transform=stress_transform)
                else:
                    W_2d, _ = apply_mu0_augmentation(W_2d, None, scale, norm_params, domain_mask)
                    obs_W = W_2d * obs_mask

            t = sample_flow_time(scheduler, B, args.time_distribution, args.uniform_t_mix)
            x_0 = pair_noise_minibatch_ot(
                W_2d,
                domain_mask=domain_mask,
                enabled=args.use_minibatch_ot,
                mask_aware=args.ot_mask_aware,
                pixel_weight=pixel_weight_t,
                ot_method=getattr(args, "ot_method", "norm_rank"),
            )

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                t_exp = t[:, None, None, None]
                x_t = ((1.0 - t_exp) * x_0 + t_exp * W_2d) * domain_mask
                velocity_target = W_2d - x_0
                if stress_mode:
                    # 8-channel input for stress-conditioning: (x_t, mask, 6 stress channels)
                    model_input = torch.cat([x_t, domain_mask, obs_6ch], dim=1)
                else:
                    model_input = torch.cat([x_t, domain_mask, obs_W, obs_mask], dim=1)
                if args.channels_last and device.type == "cuda":
                    model_input = model_input.to(memory_format=torch.channels_last)

                if class_id is not None:
                    velocity_pred = model(model_input, t, class_id=class_id) * domain_mask
                else:
                    velocity_pred = model(model_input, t) * domain_mask
                loss_mse = masked_velocity_mse(velocity_pred, velocity_target, domain_mask, pixel_weight_t)
                loss_unmasked = ((velocity_pred - velocity_target) ** 2).mean()

                loss = loss_mse
                if args.lambda_smooth > 0:
                    loss = loss + args.lambda_smooth * compute_smoothness_loss(velocity_pred, domain_mask)
                if args.lambda_stress > 0:
                    loss = loss + args.lambda_stress * compute_stress_loss(velocity_pred, velocity_target, domain_mask)
                if args.lambda_ref > 0:
                    loss = loss + args.lambda_ref * compute_ref_loss(velocity_pred, velocity_target, domain_mask, ref_i, ref_j)
                if args.lambda_convex > 0:
                    loss = loss + args.lambda_convex * compute_convexity_loss(
                        velocity_pred, x_t, t, domain_mask, norm_params=loss_norm)
                if args.lambda_path_convex > 0 and path_grids is not None:
                    loss = loss + args.lambda_path_convex * compute_path_monotonicity_loss(
                        velocity_pred, x_t, t, domain_mask, path_grids, norm_params=loss_norm,
                        t_weight=bool(getattr(args, "path_loss_t_weight", False)))
                if args.lambda_stress_mono_l1 > 0 and path_grids is not None:
                    loss = loss + args.lambda_stress_mono_l1 * compute_path_stress_mono_L1_loss(
                        velocity_pred, x_t, t, domain_mask, path_grids, norm_params=loss_norm,
                        tol=args.stress_mono_tol,
                        t_weight=bool(getattr(args, "path_loss_t_weight", False)))
                if args.lambda_isotropy_eq > 0 and eq_iso_grid is not None:
                    loss = loss + args.lambda_isotropy_eq * compute_isotropy_eq_loss(
                        velocity_pred, x_t, t, domain_mask,
                        eq_iso_grid, eq_iso_delta_l1_norm)

            step_loss = loss / args.grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(step_loss).backward()
            else:
                step_loss.backward()

            if step % args.grad_accum_steps == 0 or step == len(loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    for p_ema, p_model in zip(ema_model.parameters(), base_model.parameters()):
                        p_ema.data.mul_(ema_decay).add_(p_model.data, alpha=1 - ema_decay)

            # Presence-count stats — sum per-mode masks when using stress obs.
            if stress_mode:
                # Channels are (P_uni, M_uni, P_ps, M_ps, P_eq, M_eq) — sum the three mask channels.
                presence = obs_6ch[:, 1::2]  # (B, 3, H, W)
                obs_counts = presence.sum(dim=(1, 2, 3))
                requested_obs_sum += float(requested_obs_counts.sum().item())
            else:
                obs_counts = obs_mask.sum(dim=(1, 2, 3))
                requested_obs_sum += float(obs_counts.sum().item())
            obs_sum += float(obs_counts.sum().item())
            obs_zero += float((obs_counts == 0).sum().item())
            obs_min = min(obs_min, float(obs_counts.min().item()))
            obs_max = max(obs_max, float(obs_counts.max().item()))

            epoch_loss_sum += float(loss.item())
            epoch_mse_sum += float(loss_mse.item())
            epoch_unmasked_sum += float(loss_unmasked.item())
            n_batches += 1
            n_samples_seen += B

        lr_sched.step()

        # Aggregate statistics across all ranks.
        total_loss_sum = maybe_all_reduce_scalar(epoch_loss_sum, device, distributed, op=dist.ReduceOp.SUM)
        total_mse_sum = maybe_all_reduce_scalar(epoch_mse_sum, device, distributed, op=dist.ReduceOp.SUM)
        total_unmasked_sum = maybe_all_reduce_scalar(epoch_unmasked_sum, device, distributed, op=dist.ReduceOp.SUM)
        total_batches = maybe_all_reduce_scalar(n_batches, device, distributed, op=dist.ReduceOp.SUM)
        total_samples = maybe_all_reduce_scalar(n_samples_seen, device, distributed, op=dist.ReduceOp.SUM)
        total_obs_sum = maybe_all_reduce_scalar(obs_sum, device, distributed, op=dist.ReduceOp.SUM)
        total_requested_obs_sum = maybe_all_reduce_scalar(requested_obs_sum, device, distributed, op=dist.ReduceOp.SUM)
        total_obs_zero = maybe_all_reduce_scalar(obs_zero, device, distributed, op=dist.ReduceOp.SUM)
        global_obs_min = maybe_all_reduce_scalar(obs_min if np.isfinite(obs_min) else 1e9, device, distributed, op=dist.ReduceOp.MIN)
        global_obs_max = maybe_all_reduce_scalar(obs_max, device, distributed, op=dist.ReduceOp.MAX)

        avg_loss = total_loss_sum / max(total_batches, 1.0)
        avg_mse = total_mse_sum / max(total_batches, 1.0)
        avg_unmasked = total_unmasked_sum / max(total_batches, 1.0)
        mean_obs = total_obs_sum / max(total_samples, 1.0)
        mean_requested_obs = total_requested_obs_sum / max(total_samples, 1.0)
        zero_frac = total_obs_zero / max(total_samples, 1.0)
        elapsed = time.time() - t0

        if epoch % args.log_interval == 0:
            # MaskedMSE: the training MSE term alone; TotalLoss: with the
            # weighted penalties (before 2026-10 'MaskedMSE' showed the total)
            log(
                rank,
                f"Epoch {epoch:4d}/{end_epoch} | "
                f"MaskedMSE: {avg_mse:.6f} | TotalLoss: {avg_loss:.6f} | UnmaskedMSE: {avg_unmasked:.6f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | Time: {elapsed:.1f}s",
            )
            if args.log_obs_stats:
                log(
                    rank,
                    f"  Obs stats: requested_mean={mean_requested_obs:.2f}, rasterized_mean={mean_obs:.2f}, min={global_obs_min:.0f}, "
                    f"max={global_obs_max:.0f}, zero_frac={zero_frac:.3f}",
                )

        # ---- validation (rank 0, EMA weights, plain module) ----
        val_mse, ep, internal_monitor_mse = None, None, None
        do_val = val_draws is not None and validation_due(
            epoch, start_epoch, end_epoch, args.val_interval, relative=bool(args.validation_data_dir))
        do_ep = do_val and stress_mode and validation_due(
            epoch, start_epoch, end_epoch, args.ep_interval, relative=bool(args.validation_data_dir))
        if is_rank0(rank) and do_val:
            val_mse = val_velocity_mse(ema_model, val_draws, device, class_id=val_class_id)
            if internal_monitor_draws is not None:
                monitor_class_id = (torch.as_tensor(np.asarray(dataset.family)[val_idx], dtype=torch.long)
                                    if args.use_class_cond else None)
                internal_monitor_mse = val_velocity_mse(ema_model, internal_monitor_draws, device,
                                                        class_id=monitor_class_id)
            if do_ep:
                ep = heldout_path_stress_error(
                    ema_model, scheduler, validation_dataset, selection_idx, device, norm_params,
                    use_stress_obs=stress_mode, K_obs=args.ep_K, n_samples=args.ep_n_samples,
                    n_draws=args.ep_n_draws, n_steps=args.ep_n_steps, seed=args.val_seed,
                    convention="path", s3_mode=getattr(args, "val_s3_mode", "strict"),
                    stress_transform=stress_transform)
            ema_model.train()
        if distributed:
            dist.barrier()

        row = {"epoch": int(epoch), "finetune_epoch": int(epoch - start_epoch + 1),
               "train_loss": float(avg_loss), "train_mse_masked": float(avg_mse),
               "train_mse_unmasked": float(avg_unmasked),
               "requested_observations_mean": float(mean_requested_obs), "rasterized_observations_mean": float(mean_obs),
               "lr": float(optimizer.param_groups[0]["lr"]), "epoch_seconds": float(elapsed),
               "val_mse": val_mse, "ep_eq": (ep or {}).get("eq"), "ep_mean": (ep or {}).get("mean"),
               "internal_monitor_mse": internal_monitor_mse, "validation_scope": validation_info["scope"],
               "ep_uniaxial": (ep or {}).get("uniaxial"), "ep_pure_shear": (ep or {}).get("pure_shear")}
        metric_rows.append(row)
        metrics.log(**row)
        if is_rank0(rank) and val_mse is not None:
            msg = f"  Val MSE: {val_mse:.6f}"
            if ep is not None:
                msg += f" | held-out E_P uni/ps/eq = {ep['uniaxial']:.3f}/{ep['pure_shear']:.3f}/{ep['equibiaxial']:.3f}"
            log(rank, msg)

        def make_checkpoint(include_optimizer):
            ck = {
                "epoch": epoch,
                "model_state": base_model.state_dict(),
                "ema_model_state": ema_model.state_dict(),
                "loss": avg_loss,
                "val_mse": val_mse,
                "heldout_ep": ep,
                "norm_params": norm_params,
                "flow_config": {
                    "type": "rectified_flow",
                    "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                    "in_channels": 8 if args.use_stress_obs else 4,
                    "use_stress_obs": bool(args.use_stress_obs),
                    "use_coord_conv": bool(getattr(args, "use_coord_conv", False)),
                    "stress_transform": stress_transform,
                    "ot_method": getattr(args, "ot_method", "norm_rank"),
                    "path_loss_t_weight": bool(getattr(args, "path_loss_t_weight", False)),
                    "representation": rep,
                    "physics_loss_space": args.physics_loss_space,
                    "loss_weights": {k: float(getattr(args, k)) for k in (
                        "lambda_smooth", "lambda_stress", "lambda_ref", "lambda_convex",
                        "lambda_path_convex", "lambda_stress_mono_l1", "lambda_isotropy_eq")},
                    "stress_mono_tol": float(args.stress_mono_tol),
                    "calibration_json": args.calibration_json,
                    "optim": {"lr": float(args.lr), "epochs": int(args.epochs), "weight_decay": float(args.weight_decay),
                              "batch_size_per_rank": int(args.batch_size), "grad_accum_steps": int(args.grad_accum_steps),
                              "world_size": int(world_size), "effective_batch": int(args.batch_size * world_size * args.grad_accum_steps),
                              "ema_decay": float(args.ema_decay), "grad_clip": float(args.grad_clip),
                              "dropout": float(args.dropout), "time_distribution": args.time_distribution,
                              "uniform_t_mix": float(args.uniform_t_mix),
                              # what the first epoch ran with (a restored optimizer: --lr unless
                              # --legacy-resume-optimizer-hparams)
                              "start_lr": optim_start["lr"], "start_weight_decay": optim_start["weight_decay"],
                              "recipe": getattr(args, "recipe", "legacy")},
                    "data": {"db_dir": args.data_dir, "db_npz_sha256": run_manifest["data"]["db_npz_sha256"],
                             "n_samples": int(dataset.N), "n_admissible": int(dataset.mask_2d.sum())},
                    "conditioning": {"n_obs_min": int(args.n_obs_min), "n_obs_max": int(args.n_obs_max),
                                     "p_uncond": float(args.p_uncond), "min_obs_conditional": int(args.min_obs_conditional),
                                     "obs_rng_scheme": "np.random.SeedSequence([seed, rank, epoch])",
                                     "mu0_aug_logsigma": float(args.mu0_aug_logsigma),
                                     **obs_options},
                    "split": split_info,
                    "validation": validation_info,
                    "seed": int(args.seed),
                    "rng_seeding": rng_seeding,
                    "resume": ({k: v for k, v in resume_info.items() if k not in ("norm_params", "flow_config")}
                               if resume_info else None),
                    "git_commit": run_manifest["env"]["git"]["commit"],
                    # legacy keys kept for older readers
                    "min_obs_conditional": int(args.min_obs_conditional),
                    "use_minibatch_ot": bool(args.use_minibatch_ot),
                    "ot_mask_aware": bool(args.ot_mask_aware),
                    "distributed": bool(distributed),
                    "amp": bool(use_amp),
                    "amp_dtype": args.amp_dtype,
                    "use_class_cond": bool(args.use_class_cond),
                    "num_classes": int(args.num_classes) if args.use_class_cond else None,
                    "null_class_id": int(args.null_class_id) if args.use_class_cond else None,
                    "p_class_uncond": float(args.p_class_uncond) if args.use_class_cond else None,
                    # grid identity + pixel weighting (2026-09-25)
                    "grid": grid_fc,
                    "grid_change": grid_change,
                    "pixel_weight": pixel_weight_info,
                },
                "grid_config": dict({"grid_size": int(dataset.grid_size), "representation": rep,
                                     "x1_range": [float(I1g[0]), float(I1g[-1])], "x2_range": [float(I2g[0]), float(I2g[-1])],
                                     "I_max": 12.0 if rep == "invariant" else None}, **grid_gc),
            }
            if include_optimizer:
                ck["optimizer_state"] = optimizer.state_dict()
            return ck

        is_new_best = avg_loss < best_loss
        if is_rank0(rank):
            if is_new_best:
                best_loss = avg_loss
                atomic_torch_save(make_checkpoint(True), os.path.join(args.save_dir, "checkpoint_best.pt"))
                log(rank, f"  -> Saved best model (loss={avg_loss:.6f})")
            elif not args.save_best_only and epoch % args.save_interval == 0:
                atomic_torch_save(make_checkpoint(True), os.path.join(args.save_dir, f"checkpoint_epoch{epoch}.pt"))
            if val_mse is not None and val_mse < best_val["mse"]:
                best_val = {"mse": float(val_mse), "epoch": int(epoch)}
                atomic_torch_save(make_checkpoint(False), os.path.join(args.save_dir, "checkpoint_best_val.pt"))
            if ep is not None and ep["eq"] < best_ep["eq"]:
                best_ep = {"eq": float(ep["eq"]), "epoch": int(epoch)}
                atomic_torch_save(make_checkpoint(False), os.path.join(args.save_dir, "checkpoint_best_ep.pt"))
            if ep is not None:
                # The globally best E_P epoch may fail the final MSE gate.
                # Retain every scored candidate so selection returns exactly
                # the declared epoch instead of silently substituting another.
                atomic_torch_save(make_checkpoint(False), os.path.join(
                    args.save_dir, "checkpoint_validation_epoch{}.pt".format(epoch)))
            if do_val or epoch == end_epoch:
                atomic_torch_save(make_checkpoint(True), os.path.join(args.save_dir, "checkpoint_last.pt"))

    if is_rank0(rank):
        log(rank, f"Training complete. Best loss: {best_loss:.6f}")
        sel_epoch, sel_rule = select_checkpoint(metric_rows, tol=args.select_tol)
        selected_from = None
        if sel_epoch is not None:
            if sel_epoch == best_ep.get("epoch"):
                selected_from = "checkpoint_best_ep.pt"
            elif sel_epoch == best_val.get("epoch"):
                selected_from = "checkpoint_best_val.pt"
            else:
                selected_from = "checkpoint_validation_epoch{}.pt".format(sel_epoch)
            if not os.path.isfile(os.path.join(args.save_dir, selected_from)):
                raise RuntimeError("Selected checkpoint epoch {} was not retained".format(sel_epoch))
        if selected_from is not None and os.path.isfile(os.path.join(args.save_dir, selected_from)):
            import shutil
            shutil.copyfile(os.path.join(args.save_dir, selected_from), os.path.join(args.save_dir, "checkpoint_selected.pt"))
        run_manifest.update({
            "finished_epoch": int(end_epoch), "best_train_loss": float(best_loss),
            "best_val": best_val, "best_ep": best_ep,
            "selection": {"epoch": sel_epoch, "rule": sel_rule, "source_file": selected_from, "tol": float(args.select_tol)},
            "env_end": collect_env_manifest(),
        })
        write_json(run_manifest, os.path.join(args.save_dir, "run_manifest.json"))
        log(rank, f"Selected checkpoint: epoch {sel_epoch} ({sel_rule}) -> checkpoint_selected.pt")

    cleanup_distributed(distributed)


RECIPES = ("legacy", "canonical", "argon")
# --recipe canonical: the trainer flags of the canonical model (CANONICAL_MODEL.json,
# run G3_scratch_s2027 = arm e_s2027 of scripts/run_graded_grid.sh, from scratch:
# EPOCHS_SCRATCH 5600, LR_SCRATCH 2e-4, seed 2027), i.e. that script's ARGS without
# the paths (--data_dir, --save_dir, --validation-data-dir) and --run-name. They
# become parser defaults, so explicit flags still win. The canonical run used 3 GPUs
# x 64 per rank (global batch 192); the GPU count is set by the launcher. The recipe
# does not set --legacy-seeding: the canonical run's RNG stream (rank 0's CUDA
# generator reseeded by the validation draws, DistributedSampler seed 0) is followed
# only with --legacy-seeding.
# VandV/test_training_fixes.py checks every key against run_graded_grid.sh.
CANONICAL_RECIPE = {
    "device": "cuda", "epochs": 5600, "seed": 2027, "lr": 2e-4,
    "batch_size": 64, "grad_accum_steps": 1, "weight_decay": 1e-4, "dropout": 0.1,
    "grad_clip": 1.0, "ema_decay": 0.999,
    "amp": True, "amp_dtype": "bf16", "tf32": True, "channels_last": True,
    "distributed": True, "backend": "nccl", "compile": False,
    "num_workers": 8, "prefetch_factor": 4, "persistent_workers": True, "pin_memory": True,
    "use_minibatch_ot": True, "ot_mask_aware": True, "use_stress_obs": True, "use_class_cond": False,
    "time_distribution": "logit_normal", "uniform_t_mix": 0.2,
    "obs_noise_rel": 0.0, "obs_noise_abs_mpa": 0.0, "obs_lambda_mode": "table",
    "val_obs_lambda_mode": "table", "val_s3_mode": "strict", "pixel_weight": "uniform",
    "p_uncond": 0.1, "min_obs_conditional": 3, "n_obs_min": 3, "n_obs_max": 15,
    "lambda_smooth": 0.0, "lambda_stress": 0.0, "lambda_ref": 0.0, "lambda_convex": 0.0,
    "lambda_isotropy_eq": 0.0, "mu0_aug_logsigma": 0.2, "physics_loss_space": "normalized",
    "lambda_path_convex": 1.0, "lambda_stress_mono_l1": 3.0, "stress_mono_tol": 0.0,
    "val_frac": 0.1, "val_seed": 2026, "val_interval": 50, "ep_interval": 50,
    "ep_n_samples": 65, "ep_n_draws": 8, "ep_n_steps": 10, "ep_K": 30, "select_tol": 1.02,
    "save_best_only": True, "log_obs_stats": True, "log_interval": 1, "save_interval": 25,
}
CANONICAL_GLOBAL_BATCH = 192    # 64 per rank x 3 ranks x 1 accumulation step

# --recipe argon: corrected flow-matching recipe on G3 with physical-space
# t^2-weighted path monotonicity penalties (with dead-zone tolerance 1e-3),
# continuous alias-free observation stretches with 2% relative noise,
# isotropic nearest-pixel snapping, and true 2-stage midpoint ODE integration
# under CFG, while preserving raw P/mu0 observation dynamic range and
# 1D norm-rank OT coupling so sparse observation conditioning is never diluted.
ARGON_RECIPE = dict(
    CANONICAL_RECIPE,
    physics_loss_space="physical",
    path_loss_t_weight=True,
    stress_mono_tol=1e-3,
    lambda_path_convex=1.0,
    lambda_stress_mono_l1=3.0,
    obs_lambda_mode="continuous",
    val_obs_lambda_mode="table",
    obs_noise_rel=0.02,
    stress_transform="none",
    ot_method="norm_rank",
    use_coord_conv=False,
    pixel_weight="uniform",
)


def parse_args(argv=None):
    """CLI arguments. ``--recipe canonical`` makes CANONICAL_RECIPE the
    defaults (explicit flags still win); ``--recipe argon`` makes ARGON_RECIPE
    the defaults; ``--recipe legacy`` (default) keeps the trainer's own
    defaults, so existing commands are unchanged."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.recipe == "canonical":
        parser.set_defaults(**CANONICAL_RECIPE)
        args = parser.parse_args(argv)
    elif args.recipe == "argon":
        parser.set_defaults(**ARGON_RECIPE)
        args = parser.parse_args(argv)
    return args


def build_parser():
    parser = argparse.ArgumentParser(description="Remote multi-GPU training for flow matching")
    parser.add_argument("--recipe", choices=RECIPES, default="legacy",
                        help=("'legacy' (default): the defaults below. 'canonical': the flags of the "
                              "canonical stress-conditioned G3 model (8 channels, path penalties, mu0 "
                              "augmentation, normalized physics-loss space, 5600 epochs, seed 2027, "
                              "validation every 50 epochs; see CANONICAL_RECIPE) as defaults; explicit "
                              "flags override them. Pass --validation-data-dir (the frozen pool). "
                              "--batch_size is per rank: launch it with torchrun --nproc_per_node=3 "
                              "(global batch 64 x 3 = 192). It does not imply --legacy-seeding; "
                              "following the canonical checkpoint's RNG stream needs --legacy-seeding "
                              "(even then GPU training is not bitwise reproducible)."))
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")

    add_bool_arg(parser, "distributed", default=True)
    parser.add_argument("--backend", type=str, default="nccl")

    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.999)

    add_bool_arg(parser, "amp", default=True)
    parser.add_argument("--amp_dtype", choices=["bf16", "fp16"], default="bf16")
    add_bool_arg(parser, "tf32", default=True)
    add_bool_arg(parser, "channels-last", default=True)
    add_bool_arg(parser, "compile", default=False)
    parser.add_argument("--compile_mode", choices=["default", "reduce-overhead", "max-autotune"], default="default")

    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    add_bool_arg(parser, "persistent-workers", default=True)
    add_bool_arg(parser, "pin-memory", default=True)

    parser.add_argument("--lambda_smooth", type=float, default=0.1,
                        help=("Weight for velocity smoothness regularization. 0 "
                              "disables the term (the 0.1 default shrinks each "
                              "Fourier mode of the learned velocity by "
                              "1/(1 + 0.1|D|^2)); recorded in flow_config."))
    parser.add_argument("--lambda_stress", type=float, default=0.0,
                        help="Weight for stress (velocity gradient) loss")
    parser.add_argument("--lambda_ref", type=float, default=0.0,
                        help="Weight for reference configuration (I1=3,I2=3) loss")
    parser.add_argument("--lambda_convex", type=float, default=0.0,
                        help=("Weight for tangent-convexity penalty on the "
                              "reconstructed W surface (∂²W/∂λ_k² >= 0)"))
    parser.add_argument("--lambda_path_convex", type=float, default=0.0,
                        help=("Weight for path-directional monotonicity penalty. "
                              "Penalises ∂²W/∂λ² < 0 along the three canonical "
                              "loading paths (uniaxial, pure shear, equibiaxial) — "
                              "addresses the diagonal-to-grid problem that pure "
                              "grid-axis convexity does not solve."))
    parser.add_argument("--lambda_stress_mono_l1", type=float, default=0.0,
                        help=("Weight for L1 path-stress monotonicity penalty. "
                              "Same geometric signal as --lambda_path_convex but "
                              "L1 (not L2) — gradient does not collapse on small "
                              "violations, so aggregating many small sign-flips "
                              "produces strong optimisation pressure on every "
                              "pairwise dP/dλ<0 event."))
    parser.add_argument("--lambda_isotropy_eq", type=float, default=0.0,
                        help=("Stage 5 / O2.1: weight for the equibiaxial "
                              "isotropy-consistency loss. Penalises ∂W̃/∂λ_1 "
                              "along the equibiaxial ray (λ, λ⁻²); for an "
                              "isotropic incompressible material this partial "
                              "derivative vanishes there exactly. Phase 0 / O0.1 "
                              "measured Stage 3 generated samples at R_eq ≈ 7× "
                              "the DB locking-family baseline. Recommended "
                              "starting weight: 1.0."))
    parser.add_argument("--time_distribution", type=str, default="logit_normal",
                        choices=["uniform", "logit_normal"],
                        help="Time sampling distribution for flow matching")
    parser.add_argument("--uniform_t_mix", "--uniform-t-mix", dest="uniform_t_mix",
                        type=float, default=0.0,
                        help=("Probability of replacing each training t by a U(0, 1) "
                              "draw (FlowMatchingScheduler.sample_t uniform_mix). "
                              "0 (default) = legacy --time_distribution only."))
    parser.add_argument("--obs_noise_rel", "--obs-noise-rel", dest="obs_noise_rel",
                        type=float, default=0.0,
                        help=("Std of multiplicative Gaussian noise on every observed "
                              "stress value during training (stress-obs runs; 0 = legacy)."))
    parser.add_argument("--obs_noise_abs_mpa", "--obs-noise-abs-mpa", dest="obs_noise_abs_mpa",
                        type=float, default=0.0,
                        help=("Std [MPa] of additive Gaussian noise on every observed "
                              "stress value, applied before the division by the "
                              "sample's mu0 (stress-obs runs; 0 = legacy)."))
    parser.add_argument("--obs_lambda_mode", "--obs-lambda-mode", dest="obs_lambda_mode",
                        choices=["table", "continuous"], default="table",
                        help=("'table' (default, legacy): observation stretches are "
                              "stress-table entries (those beyond the grid snap onto "
                              "boundary pixels). 'continuous': stretches drawn "
                              "uniformly inside the grid, stress interpolated on the "
                              "table (PCHIP, exact slope 3/4/6 at lambda = 1). The "
                              "validation-MSE draws stay in table mode (recorded)."))
    parser.add_argument("--val_obs_lambda_mode", "--val-obs-lambda-mode", dest="val_obs_lambda_mode",
                        choices=["table", "continuous"], default="table",
                        help=("Observation stretches of the validation-MSE draws: 'table' "
                              "(default; the legacy draws, a fixed yardstick across runs) or "
                              "'continuous' (in-grid, alias-free; use it to compare "
                              "continuous-mode runs). Recorded in flow_config['validation']."))
    parser.add_argument("--val_s3_mode", "--val-s3-mode", dest="val_s3_mode",
                        choices=["strict", "legacy", "renorm"], default="strict",
                        help=("S3 symmetrisation of the surfaces scored by held-out E_P "
                              "(generate_rubber_ensemble.symmetrize_s3): 'strict' (default) "
                              "or 'legacy' (the zero-filled average, i.e. the checkpoint "
                              "selection metric before 2026-09-25). Recorded."))
    parser.add_argument("--p_uncond", type=float, default=0.1)
    parser.add_argument("--min_obs_conditional", type=int, default=3)
    parser.add_argument("--n_obs_min", type=int, default=3,
                        help="Minimum number of observations per training "
                             "sample (lower end of n_obs_range).")
    parser.add_argument("--n_obs_max", type=int, default=15,
                        help="Maximum number of observations per training "
                             "sample (upper end of n_obs_range). Default 15 "
                             "matches the v2 training protocol. Use ~60 if "
                             "the inference path may feed all Treloar points "
                             "simultaneously (~90 obs total across modes), so "
                             "the model is trained in-distribution.")
    add_bool_arg(parser, "use-minibatch-ot", default=True)
    add_bool_arg(parser, "ot-mask-aware", default=True)
    add_bool_arg(
        parser, "use-stress-obs", default=False,
        help_text=("Use 6-channel per-mode stress observations instead of "
                   "the legacy (obs_W, obs_mask) 2-channel path. Requires a "
                   "database with the per-mode stress arrays from the "
                   "Phase-1 re-curation (stress_paths.py). U-Net must be "
                   "instantiated with in_channels=8 (default 4)."),
    )
    # Stage 4: per-family class conditioning + CFG null-dropout.
    add_bool_arg(
        parser, "use-class-cond", default=False,
        help_text=("Enable the Stage 4 per-family class embedding and "
                   "CFG null-dropout during training. Adds an "
                   "nn.Embedding(num_classes, time_dim) to the U-Net "
                   "(zero-init) and replaces p_class_uncond fraction of "
                   "each batch's class_id with null_class_id. Inference "
                   "uses CFG w > 1 to amplify the class signal."),
    )
    parser.add_argument("--num-classes", "--num_classes",
                        dest="num_classes", type=int, default=14,
                        help=("Total class count including the null token. "
                              "Default 14 = 13 Treloar-fitted families + "
                              "1 null at index 13."))
    parser.add_argument("--null-class-id", "--null_class_id",
                        dest="null_class_id", type=int, default=13,
                        help="Index reserved for the null / unconditional class.")
    parser.add_argument("--class-id-check", "--class_id_check", dest="class_id_check",
                        choices=["error", "off"], default="error",
                        help=("With --use-class-cond: 'error' (default) rejects a database "
                              "whose family ids reach --null_class_id or --num_classes "
                              "(e.g. an --extra_families database: its first extra family "
                              "is id 13 = the default null token); 'off' is the legacy "
                              "behaviour (no check)."))
    parser.add_argument("--p-class-uncond", "--p_class_uncond",
                        dest="p_class_uncond", type=float, default=0.3,
                        help=("Probability of replacing the true class with "
                              "the null token during training (CFG dropout). "
                              "0.1-0.5 is standard."))
    parser.add_argument(
        "--resume-checkpoint",
        "--resume_checkpoint",
        dest="resume_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint .pt to continue training from",
    )
    add_bool_arg(
        parser,
        "resume-optimizer",
        default=True,
        help_text=("Restore optimizer state from resume checkpoint when available. The restored "
                   "optimizer runs with --lr / --weight_decay and the cosine schedule restarts "
                   "from --lr (recorded as run_manifest optim_start)."),
    )
    add_bool_arg(
        parser,
        "legacy-resume-optimizer-hparams",
        default=False,
        help_text=("Legacy (before 2026-10): with a restored optimizer keep the checkpoint's "
                   "lr / weight_decay (e.g. the end of its cosine, 0.01 x its lr) and decay "
                   "from there; --lr / --weight_decay are then ignored. Reproduces earlier "
                   "--resume-optimizer runs."),
    )
    add_bool_arg(
        parser,
        "reset-best",
        default=False,
        help_text=("Reset best_loss to +inf on resume. Use when fine-tuning "
                   "with new loss weights so that a new 'best' checkpoint "
                   "can be saved (the old total-loss number is not comparable)."),
    )
    add_bool_arg(
        parser,
        "save-best-only",
        default=True,
        help_text=("Only save checkpoint_best.pt; never write per-epoch "
                   "checkpoints. Prevents disk-full during long runs — the "
                   "per-epoch saves at save_interval=25 produce 120 files "
                   "(~45 GB) over a 3000-epoch run, which is what crashed "
                   "the path-monotonicity fine-tune."),
    )

    add_bool_arg(parser, "log-obs-stats", default=True)
    parser.add_argument("--log_interval", type=int, default=1)
    parser.add_argument("--save_interval", type=int, default=25)
    # ---- audit additions ----
    parser.add_argument("--physics_loss_space", "--physics-loss-space", dest="physics_loss_space",
                        type=str, default="physical", choices=["physical", "normalized"],
                        help=("Evaluate the convexity / path-monotonicity penalties on the de-normalised "
                              "physical W (default) or on the normalised log1p field (legacy)."))
    parser.add_argument("--val-frac", "--val_frac", dest="val_frac", type=float, default=0.1,
                        help="Fraction of every family held out for validation (0 disables).")
    parser.add_argument("--val-seed", "--val_seed", dest="val_seed", type=int, default=2026)
    add_bool_arg(parser, "legacy-seeding", default=False,
                 help_text=("Legacy RNG seeding (every run before 2026-10-25, the canonical G3 "
                            "model included): the validation draws seed with torch.manual_seed, "
                            "which also reseeds every CUDA generator, so on GPU rank 0's flow-time, "
                            "OT-noise and dropout stream follows --val-seed (and whether validation "
                            "runs), not --seed; and DistributedSampler shuffles with seed 0 for every "
                            "--seed. Default: the validation draws seed the CPU generator only and the "
                            "sampler shuffles with --seed. Single-process CPU runs are bitwise the same "
                            "either way. GPU training is not bitwise reproducible in either scheme "
                            "(bf16 AMP, TF32, cuDNN without deterministic flags, atomic grid_sample "
                            "backward, NCCL), so the switch restores the seeding scheme, not checkpoint "
                            "bits. Recorded as 'rng_seeding' in flow_config and run_manifest.json."))
    parser.add_argument("--validation-data-dir", dest="validation_data_dir", default=None,
                        help="Frozen fresh validation subset; uses the training normalization. Never pass the test subset.")
    parser.add_argument("--val-interval", "--val_interval", dest="val_interval", type=int, default=5,
                        help="Epochs between validation MSE evaluations (0 disables).")
    parser.add_argument("--ep-interval", "--ep_interval", dest="ep_interval", type=int, default=25,
                        help="Epochs between held-out path-stress evaluations (0 disables; stress-obs only).")
    parser.add_argument("--ep-K", "--ep_K", dest="ep_K", type=int, default=10)
    parser.add_argument("--ep-n-samples", "--ep_n_samples", dest="ep_n_samples", type=int, default=65)
    parser.add_argument("--ep-n-draws", "--ep_n_draws", dest="ep_n_draws", type=int, default=8)
    parser.add_argument("--ep-n-steps", "--ep_n_steps", dest="ep_n_steps", type=int, default=10)
    parser.add_argument("--select-tol", "--select_tol", dest="select_tol", type=float, default=1.02,
                        help="Selected checkpoint = lowest held-out eq E_P within this factor of the best val MSE.")
    parser.add_argument("--mu0-aug-logsigma", "--mu0_aug_logsigma", dest="mu0_aug_logsigma", type=float, default=0.0,
                        help="Log-normal sigma of the per-sample mu0 scale augmentation (0 disables).")
    parser.add_argument("--stress-mono-tol", "--stress_mono_tol", dest="stress_mono_tol", type=float, default=0.0,
                        help="Dead zone of the L1 stress-monotonicity penalty (per-sample-scaled units); "
                             "choose the smallest value that passes the calibration gate.")
    parser.add_argument("--calibration-json", "--calibration_json", dest="calibration_json", type=str, default=None,
                        help="Path of the loss-magnitude calibration report the weights were derived from (recorded only).")
    parser.add_argument("--run-name", "--run_name", dest="run_name", type=str, default=None)
    add_bool_arg(parser, "allow-existing-save-dir", default=False,
                 help_text=("Allow writing into a save_dir that already holds checkpoints or the "
                            "metrics.jsonl / run_manifest.json of an earlier run (that metrics.jsonl "
                            "is moved aside to metrics.<UTC time>.jsonl, never appended to)."))
    add_bool_arg(parser, "allow-norm-mismatch", default=False,
                 help_text="Warm-start even if the dataset's normalisation differs from the checkpoint's.")
    add_bool_arg(parser, "allow-grid-change", default=False,
                 help_text=("Resume / warm-start even if the checkpoint was trained on another grid "
                            "than --data_dir's (compared by grid signature; legacy checkpoints by "
                            "inferred linear axes). Recorded as 'grid_change' in run_manifest.json "
                            "and flow_config."))
    parser.add_argument("--pixel_weight", "--pixel-weight", dest="pixel_weight",
                        choices=list(PIXEL_WEIGHTS), default="uniform",
                        help=("Per-pixel weight of the masked velocity MSE and of the minibatch-OT "
                              "pairing norm: 'uniform' (default, the legacy objective bit for bit) or "
                              "'log_area' (dual-cell area in (log x1, log x2), mean 1 over the mask). "
                              "Recorded in flow_config['pixel_weight']."))
    parser.add_argument("--stress_transform", "--stress-transform", dest="stress_transform",
                        choices=["none", "log1p"], default="none",
                        help=("Transform applied to dimensionless stress observations P/mu0: "
                              "'none' (default, legacy linear P/mu0) or 'log1p' (signed log(1 + |P|/mu0))."))
    parser.add_argument("--ot_method", "--ot-method", dest="ot_method",
                        choices=["norm_rank", "hungarian", "none"], default="norm_rank",
                        help=("Minibatch OT coupling method: 'norm_rank' (default, legacy 1D norm sorting), "
                              "'hungarian' (exact 2D linear sum assignment on pairwise squared Euclidean "
                              "distances), or 'none'."))
    add_bool_arg(parser, "use-coord-conv", default=False,
                 help_text="Concatenate 2D normalized grid coordinate channels (yy, xx) to U-Net input.")
    add_bool_arg(parser, "path-loss-t-weight", default=False,
                 help_text="Weight endpoint path-monotonicity penalties by t^2 / mean(t^2).")
    return parser


if __name__ == "__main__":
    args = parse_args()
    train_remote(args)
