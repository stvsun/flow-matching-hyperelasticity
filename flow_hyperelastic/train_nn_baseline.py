"""
Deterministic Neural-Network Baseline for Constitutive Model Generation
========================================================================
Trains a supervised U-Net (the flow model's backbone, flow_unet.SimpleUNet2D)
that maps sparse observations directly to the full W(lambda1, lambda3)
surface in one forward pass. This is the deterministic baseline of the
generative flow-matching model.

Key differences from flow matching:
  - NO noise (x_t channel = 0)
  - NO time conditioning (t = 0 always)
  - Predicts W_normalized DIRECTLY, not a velocity
  - Loss: masked MSE between predicted and target W_normalized
  - Inference: one forward pass (no ODE), deterministic (no ensemble)

Input layouts (the flow model's two layouts; channel 0 is always zeros):
  4 channels (legacy, the default): [zeros, domain_mask, obs_W, obs_mask]
      energy observations placed by train_flow.sample_sparse_observations.
  8 channels (--use-stress-obs):    [zeros, domain_mask, P_uni, M_uni,
                                     P_ps, M_ps, P_eq, M_eq]
      per-mode nominal-stress observations P/mu0 and presence masks, drawn
      by stress_obs.build_stress_obs_batch_torch from the database's stress
      path tables exactly as train_flow_remote.py draws them (same options,
      same per-(seed, rank, epoch) observation RNG); needs a database with
      stress paths. At inference the channels come from
      stress_obs.build_stress_obs_from_treloar, as in
      generate_flow.generate_ensemble (compare_nn_vs_flow.py).

Options added 2026-09-27 (R-14, NN baseline on the final grid). Every
default is the legacy value, so the legacy 4-channel run is unchanged:
  --use-stress-obs              8-channel input (above)
  --p-uncond P                  probability of an all-zero observation set
                                (default 0: a regressor is always conditioned)
  --obs_lambda_mode, --obs_noise_rel, --obs_noise_abs_mpa
                                stress-observation options of train_flow_remote.py
  --mu0-aug-logsigma S          mu0 scale augmentation (train_utils.apply_mu0_
                                augmentation: energy and stress channels scaled
                                together), as the flow recipe (0.2)
  --ema_decay D                 EMA of the weights (default 0 = off); when on,
                                validation, selection and inference use the EMA
                                weights (checkpoint key ema_model_state)
  --validation-data-dir DIR     the frozen validation pool (evaluation-only
                                subset 'validation' frozen against THIS database,
                                same grid): validation MSE and held-out E_P on it,
                                as train_flow_remote.py; without it the internal
                                split's held-out rows are used (legacy)
  --ep-interval, --ep-K, --ep-n-samples, --val_s3_mode, --select-tol
                                held-out path-stress error E_P (stress mode):
                                train_utils.heldout_path_stress_error with the
                                network's single deterministic prediction in
                                place of the flow sampler (one draw), strict S3,
                                the production log-mesh operator; selection by
                                train_utils.select_checkpoint (lowest equibiaxial
                                E_P within --select-tol x the best validation MSE,
                                the flow trainer's rule); without E_P the lowest
                                validation MSE (legacy)
  --max_train_samples N, --max_val_samples N
                                smoke runs only: a seeded subset of the training
                                rows / of the validation rows (recorded)
  --device {auto,cpu,cuda}, --tf32, --channels-last
  --amp_dtype fp16              trains with a GradScaler (2026-10; bf16, the
                                default, needs none and is unchanged)
  --legacy-seeding              the RNG seeding before 2026-10-25 (as
                                train_flow_remote.py): the validation draws
                                reseed every CUDA generator (torch.manual_seed),
                                so rank 0's GPU stream follows --val-seed, and
                                DistributedSampler shuffles with seed 0 for
                                every --seed. Default: the draws seed the CPU
                                generator only, the sampler shuffles with
                                --seed; single-process CPU runs are bitwise the
                                same either way, GPU runs are not bitwise
                                reproducible in either scheme. Recorded as
                                flow_config / run_manifest "rng_seeding".

Split: train_utils.make_stratified_split(family, --val-frac, --val-seed), the
flow trainer's function and defaults, so the same rows are held out.

Grid identity (2026-09-25): checkpoints store the axes, n_admissible, the mask
sha256 and the grid_signature in grid_config and flow_config["grid"]
(grid_identity.py), like train_flow_remote.py; the axes are read from the
database (never assumed: a principal-stretch database without I1_grid /
I2_grid is refused). This trainer has no resume / warm start, so there is
nothing to compare at training time; compare_nn_vs_flow.py checks the
checkpoint's grid against the scoring database.

Usage (legacy 4-channel):
  CUDA_VISIBLE_DEVICES=0,1,2,4 torchrun --standalone --nproc_per_node 4 \
    train_nn_baseline.py \
    --data_dir ../hyperelastic_database/treloar_principal_database \
    --save_dir ../artifacts/nn_baseline_treloar_principal \
    --epochs 500
R-14 recipe (8 channels, final database): scripts/run_nn_baseline_final.sh.
"""
import argparse
import contextlib
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

from flow_unet import SimpleUNet2D, count_parameters
from train_flow import HyperelasticDataset, sample_sparse_observations
from flow_utils import add_bool_arg, unpack_batch
from grid_identity import grid_record, grid_summary, checkpoint_grid_fields
from run_manifest import collect_env_manifest, sha256_file, atomic_torch_save, assert_fresh_save_dir, write_json
from train_utils import (make_stratified_split, split_summary, MetricsLogger, mu0_scale_factors,
                         apply_mu0_augmentation, build_val_draws, heldout_path_stress_error,
                         select_checkpoint, make_distributed_sampler, rng_seeding_record)

CHECKPOINT_SCHEMA_VERSION = 2
OBS_LAMBDA_MODES = ("table", "continuous")


def _env_int(name, default):
    v = os.environ.get(name)
    return int(v) if v is not None else default


def setup_distributed(args):
    world_size = _env_int("WORLD_SIZE", 1)
    distributed = bool(args.distributed and world_size > 1)
    rank, local_rank = 0, 0
    if distributed:
        dist.init_process_group(backend=args.backend)
        rank = dist.get_rank()
        local_rank = _env_int("LOCAL_RANK", 0)
        if torch.cuda.is_available() and args.device != "cpu":
            torch.cuda.set_device(local_rank)
    return distributed, rank, local_rank, world_size


def choose_device(args, local_rank):
    if args.device == "cpu":
        return torch.device("cpu")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
        return torch.device(f"cuda:{local_rank}")
    return torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")


def log(rank, msg):
    if rank == 0:
        print(msg, flush=True)


def autocast_context(device, dtype, enabled):
    """torch.autocast when enabled (CUDA only); a no-op otherwise (also on
    torch < 1.10, which has no torch.autocast)."""
    if not enabled or not hasattr(torch, "autocast"):
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=True)


def make_grad_scaler(use_amp, amp_dtype):
    """Loss scaling for fp16 autocast (small gradients underflow to zero
    without it), as train_flow_remote.py; disabled for bf16 and without AMP,
    where the step is the plain backward / clip / step."""
    enabled = bool(use_amp and amp_dtype == torch.float16)
    amp_mod = getattr(torch, "amp", None)
    if amp_mod is not None and hasattr(amp_mod, "GradScaler"):
        return amp_mod.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def optimizer_step(loss, optimizer, scaler, params, grad_clip):
    """backward, optional gradient clipping, step and zero_grad; through the
    GradScaler when it is enabled (gradients unscaled before clipping)."""
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params(), grad_clip)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def selected_checkpoint_file(save_dir, sel_epoch, best_val_epoch):
    """File holding the selected epoch's weights: its validation checkpoint
    (written at every E_P epoch), or checkpoint_best_val.pt when selection fell
    back to the best-validation epoch and that epoch had no E_P (--ep-interval
    a strict multiple of --val-interval); None when neither holds it."""
    name = f"checkpoint_validation_epoch{sel_epoch}.pt"
    if os.path.isfile(os.path.join(save_dir, name)):
        return name
    if sel_epoch == best_val_epoch and os.path.isfile(os.path.join(save_dir, "checkpoint_best_val.pt")):
        return "checkpoint_best_val.pt"
    return None


def nn_input(obs, domain_mask):
    """Network input [zeros (x_t), domain_mask, obs...]: ``obs`` is the six
    stress channels (8-channel layout) or cat([obs_W, obs_mask]) (legacy)."""
    return torch.cat([torch.zeros_like(domain_mask), domain_mask, obs], dim=1)


def nn_forward(model, obs, domain_mask):
    """Deterministic prediction of W_normalized, zero outside the mask."""
    t = torch.zeros(domain_mask.shape[0], device=domain_mask.device, dtype=domain_mask.dtype)
    return model(nn_input(obs, domain_mask), t) * domain_mask


class DeterministicSampler:
    """Stands in for flow_matching.FlowMatchingScheduler in
    train_utils.heldout_path_stress_error: ``conditioned_sample`` returns the
    network's one deterministic prediction for the conditioning ``cond`` =
    [domain_mask, six stress channels] (the rest of that metric -- the
    validation laws, conditioning indices, strict S3, log-mesh operator and
    scoring -- is the flow trainer's code, unchanged)."""

    def conditioned_sample(self, model, shape, cond, obs_W, obs_mask, domain_mask, **kwargs):
        with torch.no_grad():
            return nn_forward(model, cond[:, 1:], domain_mask).float()


@torch.no_grad()
def nn_val_mse(model, draws, device, batch_size=64):
    """Masked MSE of the predicted W_normalized on fixed validation draws
    ({"W", "mask", "obs"}; obs = six stress channels or [obs_W, obs_mask])."""
    model.eval()
    tot, n = 0.0, 0.0
    N = draws["W"].shape[0]
    for s0 in range(0, N, batch_size):
        W = draws["W"][s0:s0 + batch_size].to(device)
        M = draws["mask"][s0:s0 + batch_size].to(device)
        obs = draws["obs"][s0:s0 + batch_size].to(device)
        pred = nn_forward(model, obs, M)
        tot += float(((pred - W) ** 2 * M).sum())
        n += float(M.sum())
    return tot / max(n, 1.0)


def dataset_axes(dataset, rep):
    """Grid axes of the database; never assumed for a principal-stretch grid."""
    I1g, I2g = dataset.I1_grid, dataset.I2_grid
    if I1g is None or I2g is None:
        if rep == "principal_stretch":
            raise ValueError("the database has no I1_grid / I2_grid axes; a principal-stretch grid "
                             "cannot be inferred (graded grids are not linspace)")
        # legacy invariant databases only: the fixed invariant box of the curation
        I1g = np.linspace(3.0, 12.0, dataset.grid_size)
        I2g = np.linspace(3.0, 12.0, dataset.grid_size)
    return np.asarray(I1g), np.asarray(I2g)


def seeded_subset(indices, n, seed, salt):
    """Sorted seeded subset of ``indices`` of size min(n, len) (smoke runs)."""
    indices = np.asarray(indices, dtype=int)
    if n is None or n >= len(indices):
        return indices
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(salt)]))
    return np.sort(rng.permutation(indices)[:int(n)])


def validate_options(args, stress_mode, dataset):
    if args.obs_noise_rel < 0 or args.obs_noise_abs_mpa < 0:
        raise ValueError("--obs_noise_rel / --obs_noise_abs_mpa must be >= 0")
    if not 0.0 <= args.p_uncond < 1.0:
        raise ValueError("--p-uncond must lie in [0, 1)")
    if args.mu0_aug_logsigma < 0:
        raise ValueError("--mu0-aug-logsigma must be >= 0")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema_decay must lie in [0, 1)")
    if args.use_stress_obs and not getattr(dataset, "has_stress_paths", False):
        raise ValueError("--use-stress-obs needs a database with per-mode stress paths "
                         "(uniaxial_P_normalized, ...); this one has none")
    uses_obs = (args.obs_noise_rel > 0 or args.obs_noise_abs_mpa > 0 or args.obs_lambda_mode != "table")
    if uses_obs and not stress_mode:
        raise ValueError("--obs_noise_rel, --obs_noise_abs_mpa and --obs_lambda_mode continuous act on "
                         "the stress observations; they need --use-stress-obs")
    if args.validation_data_dir and not stress_mode:
        raise ValueError("--validation-data-dir (frozen pool with fixed stress conditioning) needs "
                         "--use-stress-obs")


def load_validation_pool(args, dataset, norm_params, rep):
    """The frozen validation pool (train_flow_remote.py's checks)."""
    import json
    vds = HyperelasticDataset(args.validation_data_dir, transform_log=True, fixed_norm_params=norm_params)
    with open(os.path.join(args.validation_data_dir, "metadata.json")) as stream:
        meta = json.load(stream)
    if not vds.evaluation_only or meta.get("subset") != "validation":
        raise ValueError("--validation-data-dir must name the frozen validation subset, never the test subset")
    training_hash = sha256_file(os.path.join(args.data_dir, "hyperelastic_db.npz"))
    if meta.get("source_db_sha256") != training_hash:
        raise ValueError("The external validation pool was not frozen against this training database; "
                         "rebuild it for this database from the same laws with rebuild_comparison_pool.py")
    if (vds.representation != rep or not np.array_equal(vds.I1_grid, dataset.I1_grid)
            or not np.array_equal(vds.I2_grid, dataset.I2_grid) or not np.array_equal(vds.mask_2d, dataset.mask_2d)):
        raise ValueError("External validation must use the unchanged source grid and mask")
    info = {"scope": "fresh_parameter_draws_same_families", "pretraining_independence": True,
            "data_dir": args.validation_data_dir, "n_samples": int(len(vds)),
            "db_sha256": sha256_file(os.path.join(args.validation_data_dir, "hyperelastic_db.npz")),
            "sample_ids": None if vds.sample_ids is None else [str(s) for s in vds.sample_ids],
            "scored_subset": "unused_path_points"}
    return vds, info


def build_validation(args, dataset, validation_dataset, selection_idx, stress_mode, I1g, I2g, rep):
    """Fixed validation draws {"W", "mask", "obs"} (drawn once)."""
    if len(selection_idx) == 0:
        return None
    if stress_mode:
        d = build_val_draws(validation_dataset, selection_idx, args.val_seed, use_stress_obs=True,
                            n_obs_range=(args.min_obs, args.max_obs), min_obs_conditional=args.min_obs,
                            p_uncond=args.p_uncond, legacy_seeding=args.legacy_seeding)
        return {"W": d["W"], "mask": d["mask"], "obs": d["obs"]}
    # legacy draws (bit for bit the pre-2026-09-27 trainer)
    W_val = torch.tensor(dataset.W_2d_all[selection_idx], dtype=torch.float32)[:, None]
    M_val = torch.tensor(dataset.domain_mask, dtype=torch.float32)[None, None].expand(
        len(selection_idx), -1, -1, -1).contiguous()
    with torch.random.fork_rng(devices=[]):
        if args.legacy_seeding:         # also reseeds every CUDA generator (not restored)
            torch.manual_seed(args.val_seed)
        else:
            torch.random.default_generator.manual_seed(args.val_seed)
        ow, om = sample_sparse_observations(W_val, M_val, n_obs_range=(args.min_obs, args.max_obs), p_uncond=0.0,
                                            min_obs_conditional=args.min_obs, X1_grid=I1g, X2_grid=I2g,
                                            representation=rep)
    return {"W": W_val, "mask": M_val, "obs": torch.cat([ow, om], dim=1)}


def train_nn_baseline(args):
    distributed, rank, local_rank, world_size = setup_distributed(args)
    device = choose_device(args, local_rank)
    if device.type == "cuda" and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    log(rank, f"Device: {device}, distributed={distributed}, world_size={world_size}")

    # ---- dataset and grid (axes from the database)
    dataset = HyperelasticDataset(args.data_dir, transform_log=True)
    if getattr(dataset, "evaluation_only", False):
        raise ValueError("An evaluation-only database cannot be used for training")
    norm_params = dataset.get_normalization_params()
    rep = getattr(dataset, "representation", "invariant")
    I1g, I2g = dataset_axes(dataset, rep)
    db_grid = grid_record(I1g, I2g, dataset.mask_2d, rep)
    grid_gc, grid_fc = checkpoint_grid_fields(db_grid)
    log(rank, "Grid: %s spacing, %s nodes, %d admissible, signature %s" % (
        db_grid["spacing"], db_grid["shape"], db_grid["n_admissible"], db_grid["signature"]))
    stress_mode = bool(args.use_stress_obs)
    validate_options(args, stress_mode, dataset)
    in_channels = 8 if stress_mode else 4
    obs_lam_ranges = None
    if stress_mode and args.obs_lambda_mode == "continuous":
        from stress_obs import continuous_lambda_ranges
        obs_lam_ranges = continuous_lambda_ranges(
            {m: getattr(dataset, m + "_lams") for m in ("uniaxial", "pure_shear", "equibiaxial")},
            I1g, I2g, dataset.mask_2d, rep)

    # ---- split: the flow trainer's stratified split (same function, same arguments)
    train_idx, val_idx = make_stratified_split(dataset.family, args.val_frac, args.val_seed)
    split_info = split_summary(dataset.family, train_idx, val_idx)
    split_info.update({"val_frac": float(args.val_frac), "val_seed": int(args.val_seed), "stratify": "family"})
    train_rows = seeded_subset(train_idx, args.max_train_samples, args.seed, 101)
    if args.max_train_samples is not None:
        split_info["max_train_samples"] = int(args.max_train_samples)
        split_info["n_train_used"] = int(len(train_rows))
    train_set = Subset(dataset, train_rows.tolist()) if (len(val_idx) > 0 or len(train_rows) < dataset.N) else dataset
    log(rank, f"Split: {split_info['n_train']} train / {split_info['n_val']} val"
              + (f" (smoke: {len(train_rows)} training rows used)" if len(train_rows) < len(train_idx) else ""))

    # ---- validation data: the frozen pool (flow recipe) or the internal split (legacy)
    validation_dataset, selection_idx = dataset, np.asarray(val_idx, dtype=int)
    validation_info = {"scope": "internal_split", "n_samples": int(len(val_idx))}
    if args.validation_data_dir:
        validation_dataset, validation_info = load_validation_pool(args, dataset, norm_params, rep)
        selection_idx = np.arange(len(validation_dataset), dtype=int)
    selection_idx = seeded_subset(selection_idx, args.max_val_samples, args.val_seed, 202)
    if args.max_val_samples is not None:
        validation_info["max_val_samples"] = int(args.max_val_samples)
        validation_info["n_samples_used"] = int(len(selection_idx))
    do_ep = stress_mode and args.ep_interval > 0 and len(selection_idx) > 0
    import grid_triangulation
    validation_info.update({
        "val_mse": "masked MSE of the predicted W_normalized on fixed draws (p_uncond %g)" % args.p_uncond,
        "ep": ("train_utils.heldout_path_stress_error, deterministic prediction (1 draw), S3 %s, "
               "log-mesh operator (triangulation %s)" % (args.val_s3_mode, grid_triangulation.resolve_rule(None))
               if do_ep else None),
        "ep_s3_mode": args.val_s3_mode if do_ep else None,
        "ep_triangulation": grid_triangulation.resolve_rule(None) if do_ep else None,
        "selection_rule": ("train_utils.select_checkpoint (lowest held-out eq E_P within %g x best val MSE)"
                           % args.select_tol if do_ep else "lowest validation MSE")})
    val_draws = None
    if rank == 0 and args.val_interval > 0:
        val_draws = build_validation(args, dataset, validation_dataset, selection_idx, stress_mode, I1g, I2g, rep)

    if rank == 0:
        assert_fresh_save_dir(args.save_dir, allow_existing=args.allow_existing_save_dir)
    if distributed:
        dist.barrier()
    os.makedirs(args.save_dir, exist_ok=True)
    db_npz = os.path.join(args.data_dir, "hyperelastic_db.npz")
    conditioning = {"layout": ("[zeros, mask, P_uni, M_uni, P_ps, M_ps, P_eq, M_eq]" if stress_mode
                               else "[zeros, mask, obs_W, obs_mask]"),
                    "n_obs_min": int(args.min_obs), "n_obs_max": int(args.max_obs),
                    "min_obs_conditional": int(args.min_obs), "p_uncond": float(args.p_uncond),
                    "mu0_aug_logsigma": float(args.mu0_aug_logsigma),
                    "placement": ("stress_obs.build_stress_obs_batch_torch (path tables)" if stress_mode
                                  else "shared mode_coords (grid-aware)"),
                    "obs_rng_scheme": ("np.random.SeedSequence([seed, rank, epoch])" if stress_mode
                                       else "torch RNG (legacy)"),
                    "obs_lambda_mode": args.obs_lambda_mode if stress_mode else None,
                    "obs_lambda_ranges": ({m: [float(lo), float(hi)] for m, (lo, hi) in obs_lam_ranges.items()}
                                          if obs_lam_ranges else None),
                    "obs_noise_rel": float(args.obs_noise_rel), "obs_noise_abs_mpa": float(args.obs_noise_abs_mpa)}
    rng_seeding = rng_seeding_record(args.seed, args.legacy_seeding, distributed)
    run_manifest = {"run_name": args.run_name, "model_type": "nn_baseline", "schema": CHECKPOINT_SCHEMA_VERSION,
                    "env": collect_env_manifest(), "args": vars(args), "rng_seeding": rng_seeding,
                    "data": {"db_dir": args.data_dir, "db_npz_sha256": sha256_file(db_npz) if os.path.isfile(db_npz) else None,
                             "representation": rep, "n_samples": int(dataset.N),
                             "n_admissible": int(dataset.mask_2d.sum()), "grid_size": int(dataset.grid_size),
                             "norm_params": norm_params, "normalization_source": "training_database"},
                    "split": split_info, "validation": validation_info, "conditioning": conditioning,
                    "in_channels": in_channels, "grid": grid_summary(db_grid)}
    metrics = MetricsLogger(os.path.join(args.save_dir, "metrics.jsonl"), enabled=(rank == 0))
    run_manifest["previous_metrics_moved_to"] = metrics.rotated_to
    if rank == 0:
        write_json(run_manifest, os.path.join(args.save_dir, "run_manifest.json"))
        write_json({"train_idx": train_idx.tolist(), "val_idx": val_idx.tolist(),
                    "train_rows_used": train_rows.tolist(), "validation_rows_used": selection_idx.tolist()},
                   os.path.join(args.save_dir, "split_indices.json"))

    # shuffle seed --seed (0 for every --seed with --legacy-seeding)
    sampler = make_distributed_sampler(train_set, args.seed, args.legacy_seeding) if distributed else None
    loader_kwargs = dict(dataset=train_set, batch_size=args.batch_size, sampler=sampler,
                         shuffle=(sampler is None), num_workers=args.num_workers,
                         pin_memory=(args.pin_memory and device.type == "cuda"))
    if args.num_workers > 0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=4)
    loader = DataLoader(**loader_kwargs)

    # ---- model: the flow model's U-Net, t = 0 always
    base_model = SimpleUNet2D(in_channels=in_channels, out_channels=1, time_dim=256,
                              dropout=args.dropout).to(device)
    if args.channels_last and device.type == "cuda":
        base_model = base_model.to(memory_format=torch.channels_last)
    n_params = count_parameters(base_model)
    log(rank, f"Model parameters: {n_params:,} (in_channels={in_channels})")
    model = DDP(base_model, device_ids=[local_rank] if device.type == "cuda" else None) if distributed else base_model
    ema_model = None
    if args.ema_decay > 0:
        ema_model = SimpleUNet2D(in_channels=in_channels, out_channels=1, time_dim=256, dropout=0.0).to(device)
        ema_model.load_state_dict(base_model.state_dict())
        ema_model.eval()
    eval_model = ema_model if ema_model is not None else base_model

    optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_amp = args.amp and device.type == "cuda"
    scaler = make_grad_scaler(use_amp, amp_dtype)

    best_loss = float("inf")
    best_val = {"mse": float("inf"), "epoch": None}
    best_ep = {"eq": float("inf"), "epoch": None}
    metric_rows = []
    optim_record = {"lr": float(args.lr), "epochs": int(args.epochs), "weight_decay": float(args.weight_decay),
                    "batch_size_per_rank": int(args.batch_size), "world_size": int(world_size),
                    "effective_batch": int(args.batch_size * world_size), "dropout": float(args.dropout),
                    "grad_clip": float(args.grad_clip), "ema_decay": float(args.ema_decay),
                    "schedule": "cosine to 0.01 lr", "amp": bool(use_amp), "amp_dtype": args.amp_dtype,
                    "grad_scaler": bool(scaler.is_enabled())}

    def make_checkpoint(epoch, avg_loss, val_mse, ep, include_training_state):
        ck = {
            "epoch": epoch, "loss": avg_loss, "val_mse": val_mse, "heldout_ep": ep,
            "norm_params": norm_params, "model_type": "nn_baseline",
            "flow_config": {"type": "nn_baseline", "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                            "in_channels": in_channels, "use_stress_obs": stress_mode, "representation": rep,
                            "use_class_cond": False, "n_parameters": int(n_params),
                            "conditioning": conditioning, "optim": optim_record,
                            "data": run_manifest["data"], "split": split_info, "validation": validation_info,
                            "seed": int(args.seed), "rng_seeding": rng_seeding,
                            "git_commit": run_manifest["env"]["git"]["commit"],
                            "inference_state": "ema_model_state" if ema_model is not None else "model_state",
                            "grid": grid_fc},
            "grid_config": dict({"grid_size": int(dataset.grid_size), "representation": rep,
                                 "x1_range": [float(I1g[0]), float(I1g[-1])], "x2_range": [float(I2g[0]), float(I2g[-1])]},
                                **grid_gc),
        }
        # the weights used for inference always; the raw weights only where training could continue
        if ema_model is not None:
            ck["ema_model_state"] = ema_model.state_dict()
        if ema_model is None or include_training_state:
            ck["model_state"] = base_model.state_dict()
        if include_training_state:
            ck["optimizer_state"] = optimizer.state_dict()
        return ck

    log(rank, f"Training for {args.epochs} epochs")
    t_train = time.time()
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        # observation / augmentation RNG keyed on (seed, rank, epoch), as train_flow_remote.py
        obs_rng = np.random.default_rng(np.random.SeedSequence([int(args.seed), int(rank), int(epoch)]))
        model.train()
        epoch_loss_sum, n_batches, obs_sum, n_seen = 0.0, 0, 0.0, 0
        t0 = time.time()

        for step, batch in enumerate(loader, start=1):
            W_2d, domain_mask, sample_idx = unpack_batch(batch)
            W_2d = W_2d.to(device, non_blocking=True)
            domain_mask = domain_mask.to(device, non_blocking=True)
            B = W_2d.shape[0]
            if stress_mode:
                from stress_obs import build_stress_obs_batch_torch
                idx_np = sample_idx.cpu().numpy() if sample_idx is not None else np.arange(B)
                obs, _counts = build_stress_obs_batch_torch(
                    W_2d, domain_mask, dataset, idx_np, n_obs_range=(args.min_obs, args.max_obs),
                    p_uncond=args.p_uncond, min_obs_conditional=args.min_obs, rng=obs_rng, return_counts=True,
                    obs_lambda_mode=args.obs_lambda_mode, lam_ranges=obs_lam_ranges,
                    obs_noise_rel=args.obs_noise_rel, obs_noise_abs_mpa=args.obs_noise_abs_mpa)
                obs_sum += float(obs[:, 1::2].sum().item())
            else:
                obs_W, obs_mask = sample_sparse_observations(
                    W_2d, domain_mask, n_obs_range=(args.min_obs, args.max_obs),
                    p_uncond=0.0,  # the legacy baseline always conditions
                    min_obs_conditional=args.min_obs, X1_grid=I1g, X2_grid=I2g, representation=rep)
                obs = None
                obs_sum += float(obs_mask.sum().item())
            if args.mu0_aug_logsigma > 0:
                scale = mu0_scale_factors(B, args.mu0_aug_logsigma, obs_rng)
                if stress_mode:
                    W_2d, obs = apply_mu0_augmentation(W_2d, obs, scale, norm_params, domain_mask)
                else:
                    W_2d, _ = apply_mu0_augmentation(W_2d, None, scale, norm_params, domain_mask)
                    obs_W = W_2d * obs_mask
            if obs is None:
                obs = torch.cat([obs_W, obs_mask], dim=1)

            with autocast_context(device, amp_dtype, use_amp):
                inp = nn_input(obs, domain_mask)
                if args.channels_last and device.type == "cuda":
                    inp = inp.contiguous(memory_format=torch.channels_last)
                W_pred = model(inp, torch.zeros(B, device=device)) * domain_mask
                loss = ((W_pred - W_2d) ** 2 * domain_mask).sum() / (domain_mask.sum() + 1e-8)

            optimizer_step(loss, optimizer, scaler, base_model.parameters, args.grad_clip)
            if ema_model is not None:
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), base_model.parameters()):
                        p_ema.data.mul_(args.ema_decay).add_(p.data, alpha=1 - args.ema_decay)
                    for b_ema, b in zip(ema_model.buffers(), base_model.buffers()):
                        b_ema.data.copy_(b.data)
            epoch_loss_sum += float(loss.item())
            n_batches += 1
            n_seen += B

        scheduler.step()
        avg_loss = epoch_loss_sum / max(n_batches, 1)
        if distributed:
            t = torch.tensor([avg_loss], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            avg_loss = float(t.item()) / world_size
        dt = time.time() - t0
        log(rank, f"Epoch {epoch:4d}/{args.epochs} | MSE: {avg_loss:.6f} | "
                  f"LR: {scheduler.get_last_lr()[0]:.2e} | Time: {dt:.1f}s")

        # ---- validation (rank 0, the inference weights)
        val_mse, ep = None, None
        due = args.val_interval > 0 and (epoch % args.val_interval == 0 or epoch == args.epochs)
        ep_due = do_ep and (epoch % args.ep_interval == 0 or epoch == args.epochs)
        t_val = time.time()
        if rank == 0 and val_draws is not None and due:
            val_mse = nn_val_mse(eval_model, val_draws, device, batch_size=args.batch_size)
            if ep_due:
                ep = heldout_path_stress_error(
                    eval_model, DeterministicSampler(), validation_dataset, selection_idx, device, norm_params,
                    use_stress_obs=True, K_obs=args.ep_K, n_samples=args.ep_n_samples, n_draws=1, n_steps=1,
                    seed=args.val_seed, convention="path", s3_mode=args.val_s3_mode)
            msg = f"  Val MSE: {val_mse:.6f}"
            if ep is not None:
                msg += (f" | held-out E_P uni/ps/eq = {ep['uniaxial']:.4f}/{ep['pure_shear']:.4f}/"
                        f"{ep['equibiaxial']:.4f}")
            log(rank, msg)
        base_model.train()
        if ema_model is not None:
            ema_model.eval()
        if distributed:
            dist.barrier()
        row = {"epoch": int(epoch), "train_loss": float(avg_loss), "lr": float(scheduler.get_last_lr()[0]),
               "epoch_seconds": float(dt), "validation_seconds": float(time.time() - t_val),
               "observations_mean": float(obs_sum / max(n_seen, 1)), "val_mse": val_mse,
               "ep_eq": (ep or {}).get("eq"), "ep_mean": (ep or {}).get("mean"),
               "ep_uniaxial": (ep or {}).get("uniaxial"), "ep_pure_shear": (ep or {}).get("pure_shear")}
        metric_rows.append(row)
        metrics.log(**row)

        # ---- checkpoints (atomic, rank 0)
        if rank == 0:
            if avg_loss < best_loss:
                best_loss = avg_loss
                atomic_torch_save(make_checkpoint(epoch, avg_loss, val_mse, ep, True),
                                  os.path.join(args.save_dir, "checkpoint_best.pt"))
            elif not args.save_best_only and epoch % args.save_interval == 0:
                atomic_torch_save(make_checkpoint(epoch, avg_loss, val_mse, ep, True),
                                  os.path.join(args.save_dir, f"checkpoint_epoch{epoch}.pt"))
            if val_mse is not None and val_mse < best_val["mse"]:
                best_val = {"mse": float(val_mse), "epoch": int(epoch)}
                atomic_torch_save(make_checkpoint(epoch, avg_loss, val_mse, ep, False),
                                  os.path.join(args.save_dir, "checkpoint_best_val.pt"))
            if ep is not None:
                if ep["eq"] < best_ep["eq"]:
                    best_ep = {"eq": float(ep["eq"]), "epoch": int(epoch)}
                # every scored candidate is kept: the rule is decided at the end
                atomic_torch_save(make_checkpoint(epoch, avg_loss, val_mse, ep, False),
                                  os.path.join(args.save_dir, f"checkpoint_validation_epoch{epoch}.pt"))
            if val_mse is not None or epoch == args.epochs:
                atomic_torch_save(make_checkpoint(epoch, avg_loss, val_mse, ep, True),
                                  os.path.join(args.save_dir, "checkpoint_last.pt"))

    train_seconds = time.time() - t_train
    log(rank, f"Training complete. Best loss: {best_loss:.6f} ({train_seconds:.0f} s)")
    if rank == 0:
        if do_ep:
            sel_epoch, rule = select_checkpoint(metric_rows, tol=args.select_tol)
            # the rule falls back to the best-validation epoch, which need not be
            # an E_P epoch (then only checkpoint_best_val.pt holds it)
            src_file = (None if sel_epoch is None else
                        selected_checkpoint_file(args.save_dir, sel_epoch, best_val["epoch"])
                        or f"checkpoint_validation_epoch{sel_epoch}.pt")
        else:
            sel_epoch, rule = best_val["epoch"], "lowest validation MSE"
            src_file = "checkpoint_best_val.pt" if sel_epoch is not None else None
        if src_file is None:
            src_file, rule = "checkpoint_best.pt", "lowest training loss (no validation)"
        if not os.path.isfile(os.path.join(args.save_dir, src_file)):
            raise RuntimeError(f"selected checkpoint {src_file} was not retained")
        shutil.copyfile(os.path.join(args.save_dir, src_file), os.path.join(args.save_dir, "checkpoint_selected.pt"))
        run_manifest.update({"best_train_loss": float(best_loss), "best_val": best_val, "best_ep": best_ep,
                             "selection": {"epoch": sel_epoch, "rule": rule, "source_file": src_file,
                                           "tol": float(args.select_tol) if do_ep else None},
                             "train_seconds": float(train_seconds), "n_parameters": int(n_params),
                             "env_end": collect_env_manifest()})
        write_json(run_manifest, os.path.join(args.save_dir, "run_manifest.json"))
        log(rank, f"Selected checkpoint: {src_file} (epoch {sel_epoch}, {rule}) -> checkpoint_selected.pt")
    if distributed:
        dist.destroy_process_group()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    add_bool_arg(p, "distributed", default=True)
    p.add_argument("--backend", default="nccl")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--ema_decay", type=float, default=0.0,
                   help="EMA of the weights for validation / inference (0 = off, the legacy default; "
                        "the flow recipe uses 0.999)")
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--min_obs", type=int, default=3)
    p.add_argument("--max_obs", type=int, default=15)
    p.add_argument("--save_interval", type=int, default=25)
    add_bool_arg(p, "amp", default=True)
    p.add_argument("--amp_dtype", choices=["bf16", "fp16"], default="bf16")
    add_bool_arg(p, "tf32", default=False)
    add_bool_arg(p, "channels-last", default=False)
    add_bool_arg(p, "pin-memory", default=True)
    add_bool_arg(p, "save-best-only", default=True)
    # conditioning (2026-09-27)
    add_bool_arg(p, "use-stress-obs", default=False)
    p.add_argument("--p-uncond", "--p_uncond", dest="p_uncond", type=float, default=0.0)
    p.add_argument("--obs_lambda_mode", choices=OBS_LAMBDA_MODES, default="table")
    p.add_argument("--obs_noise_rel", type=float, default=0.0)
    p.add_argument("--obs_noise_abs_mpa", type=float, default=0.0)
    p.add_argument("--mu0-aug-logsigma", "--mu0_aug_logsigma", dest="mu0_aug_logsigma", type=float, default=0.0)
    # validation and selection
    p.add_argument("--val-frac", "--val_frac", dest="val_frac", type=float, default=0.1)
    p.add_argument("--val-seed", "--val_seed", dest="val_seed", type=int, default=2026)
    add_bool_arg(p, "legacy-seeding", default=False,
                 help_text=("legacy RNG seeding (before 2026-10-25): the validation draws reseed every "
                            "CUDA generator and DistributedSampler shuffles with seed 0 (see the "
                            "module docstring); recorded as 'rng_seeding'"))
    p.add_argument("--val-interval", "--val_interval", dest="val_interval", type=int, default=5)
    p.add_argument("--validation-data-dir", "--validation_data_dir", dest="validation_data_dir", default=None)
    p.add_argument("--ep-interval", "--ep_interval", dest="ep_interval", type=int, default=0,
                   help="held-out E_P every N epochs (stress mode; 0 = off, legacy); the recipe sets it "
                        "equal to --val-interval")
    p.add_argument("--ep-K", "--ep_K", dest="ep_K", type=int, default=30)
    p.add_argument("--ep-n-samples", "--ep_n_samples", dest="ep_n_samples", type=int, default=65)
    p.add_argument("--val_s3_mode", choices=("strict", "legacy", "renorm"), default="strict")
    p.add_argument("--select-tol", "--select_tol", dest="select_tol", type=float, default=1.02)
    p.add_argument("--max_train_samples", type=int, default=None, help="smoke runs only")
    p.add_argument("--max_val_samples", type=int, default=None, help="smoke runs only")
    p.add_argument("--run-name", "--run_name", dest="run_name", type=str, default=None)
    add_bool_arg(p, "allow-existing-save-dir", default=False)
    return p


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    if args.val_interval > 0 and args.ep_interval > 0 and args.ep_interval % args.val_interval:
        raise SystemExit("--ep-interval must be a multiple of --val-interval")
    return args


if __name__ == "__main__":
    train_nn_baseline(parse_args())
