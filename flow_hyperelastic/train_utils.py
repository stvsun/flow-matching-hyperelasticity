"""
Training-side helpers shared by the flow and NN trainers: stratified
validation split, deterministic validation draws, held-out path-stress
metric, μ0 scale augmentation, the RNG seeding scheme (--legacy-seeding) and
a JSONL metrics logger.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def make_stratified_split(family, val_frac=0.1, seed=2026):
    """Hold out ceil(val_frac * n_f) samples of every family. Returns
    (train_idx, val_idx) as sorted int arrays over the full dataset."""
    family = np.asarray(family)
    rng = np.random.default_rng(seed)
    val = []
    if val_frac > 0:
        for f in np.unique(family):
            idx = np.where(family == f)[0]
            n_val = int(np.ceil(val_frac * len(idx)))
            val.extend(rng.permutation(idx)[:n_val].tolist())
    val = np.array(sorted(val), dtype=int)
    train = np.setdiff1d(np.arange(len(family)), val)
    return train, val


def split_summary(family, train_idx, val_idx):
    family = np.asarray(family)
    fams = np.unique(family)
    return {
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
        "per_family_val": {int(f): int(np.sum(family[val_idx] == f)) for f in fams},
    }


# ---------------------------------------------------------------------------
# μ0 scale augmentation
# ---------------------------------------------------------------------------

def mu0_scale_factors(B, log_sigma, rng):
    """Per-sample multiplicative scale s = exp(σ z), z ~ N(0,1) clipped to ±2."""
    if log_sigma <= 0:
        return np.ones(B, dtype=np.float32)
    z = np.clip(rng.standard_normal(B), -2.0, 2.0)
    return np.exp(log_sigma * z).astype(np.float32)


def apply_mu0_augmentation(W_norm, obs_6ch, scale, norm_params, domain_mask,
                           stress_transform="none"):
    """
    Rescale the physical energy and the stress channels by `scale` (B,) while
    keeping the fixed normalisation: W_norm' = (log1p(expm1(z) * s) - m) / std.
    obs_6ch channels 0, 2, 4 (stresses) are rescaled by s (either linearly for
    stress_transform='none' or in physical space before re-applying signed
    log1p for stress_transform='log1p'); masks untouched.
    """
    s = torch.as_tensor(scale, device=W_norm.device, dtype=W_norm.dtype)[:, None, None, None]
    m = float(norm_params["w_mean"]); std = float(norm_params["w_std"]) + 1e-8
    if norm_params.get("transform_log", False):
        z = W_norm * std + m
        W_phys = torch.expm1(torch.clamp(z, max=12.0))
        W_new = (torch.log1p(torch.clamp(W_phys * s, min=-0.999)) - m) / std
    else:
        z = W_norm * std + m
        W_new = (z * s - m) / std
    W_new = W_new * domain_mask
    if obs_6ch is not None:
        obs_6ch = obs_6ch.clone()
        if stress_transform == "log1p":
            p_ch = obs_6ch[:, 0::2]
            p_phys = torch.expm1(torch.clamp(p_ch.abs(), max=12.0))
            obs_6ch[:, 0::2] = torch.sign(p_ch) * torch.log1p(p_phys * s)
        else:
            obs_6ch[:, 0::2] = obs_6ch[:, 0::2] * s
    return W_new, obs_6ch


# ---------------------------------------------------------------------------
# Metrics logger
# ---------------------------------------------------------------------------

class MetricsLogger:
    """One JSON row per call, appended to ``path``.

    A file already at ``path`` belongs to an earlier run (the trainers' fresh
    save-dir guard refuses it unless --allow-existing-save-dir): it is renamed
    to <name>.<UTC time>.jsonl (``rotated_to``) so that the new run's rows are
    never mixed into it; ``rotate_existing=False`` appends (legacy)."""

    def __init__(self, path, enabled=True, rotate_existing=True):
        self.path = path
        self.enabled = enabled
        self.rotated_to = None
        if enabled:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            if rotate_existing and os.path.exists(path):
                root, ext = os.path.splitext(path)
                stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                dest, n = "%s.%s%s" % (root, stamp, ext), 1
                while os.path.exists(dest):
                    dest, n = "%s.%s_%d%s" % (root, stamp, n, ext), n + 1
                os.replace(path, dest)
                self.rotated_to = dest
                print("[metrics] %s held an earlier run's rows; moved to %s" % (path, dest), flush=True)

    def log(self, **row):
        if not self.enabled:
            return
        row = {"time": time.time(), **row}
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")


# ---------------------------------------------------------------------------
# RNG seeding scheme (--legacy-seeding)
# ---------------------------------------------------------------------------

def distributed_sampler_seed(seed, legacy_seeding=False):
    """Shuffle seed of the trainers' DistributedSampler: --seed, the same on
    every rank (the shards stay disjoint and complete). ``legacy_seeding``:
    0, the sampler's default, i.e. one data order for every --seed (the
    runs before 2026-10-25)."""
    return 0 if legacy_seeding else int(seed)


def make_distributed_sampler(dataset, seed, legacy_seeding=False, num_replicas=None, rank=None):
    """DistributedSampler(shuffle=True) seeded by distributed_sampler_seed;
    num_replicas / rank None = from the process group."""
    from torch.utils.data.distributed import DistributedSampler
    return DistributedSampler(dataset, num_replicas=num_replicas, rank=rank, shuffle=True,
                              seed=distributed_sampler_seed(seed, legacy_seeding))


def rng_seeding_record(seed, legacy_seeding=False, distributed=False):
    """flow_config / run_manifest 'rng_seeding'. torch is seeded with
    seed + rank in both schemes; the default leaves it alone afterwards,
    --legacy-seeding lets build_val_draws reseed every CUDA generator (rank 0)
    and shuffles with sampler seed 0. GPU training is not bitwise
    deterministic in either scheme (no cuDNN determinism flags)."""
    return {"scheme": "legacy" if legacy_seeding else "default",
            "torch_seed": "seed + rank",
            "validation_draws": ("torch.manual_seed: also reseeds every CUDA generator" if legacy_seeding
                                 else "CPU default generator only, restored"),
            "distributed_sampler_seed": (distributed_sampler_seed(seed, legacy_seeding)
                                         if distributed else None),
            "gpu_bitwise_deterministic": False}


# ---------------------------------------------------------------------------
# Validation draws and metrics
# ---------------------------------------------------------------------------

def validation_due(epoch, start_epoch, end_epoch, interval, relative=False):
    """Validation cadence, optionally counted from the start of this fine-tune."""
    if interval <= 0 or not start_epoch <= epoch <= end_epoch:
        return False
    counter = epoch - start_epoch + 1 if relative else epoch
    return epoch == end_epoch or counter % interval == 0


def build_val_draws(dataset, val_idx, seed, use_stress_obs, n_obs_range=(3, 15),
                    min_obs_conditional=3, p_uncond=0.1, time_distribution="logit_normal",
                    obs_lambda_mode="table", lam_ranges=None, legacy_seeding=False,
                    stress_transform="none"):
    """
    Deterministic (t, x0, observations) for the held-out samples, drawn once
    from SeedSequence([seed, 65537]) and kept on CPU, so the validation
    velocity MSE is a function of the weights only.

    ``obs_lambda_mode`` / ``lam_ranges`` are passed to
    stress_obs.build_stress_obs_batch_from_arrays for the random-draw path:
    'table' (default, the legacy draws bit for bit; the call is unchanged) or
    'continuous' (in-grid stretches, interpolated stress; needs lam_ranges).

    Only the CPU generator is seeded (and restored afterwards); the draws are
    the same either way. ``legacy_seeding`` (the trainers' --legacy-seeding,
    the behaviour before 2026-10-25): seed with torch.manual_seed, which also
    reseeds every CUDA generator; fork_rng(devices=[]) does not restore them,
    so the caller's GPU stream then continues from the --val-seed-derived seed.
    """
    from flow_matching import FlowMatchingScheduler
    from train_flow import sample_sparse_observations
    val_idx = np.asarray(val_idx, dtype=int)
    W = torch.tensor(dataset.W_2d_all[val_idx], dtype=torch.float32)[:, None]
    mask = torch.tensor(dataset.domain_mask, dtype=torch.float32)[None, None].expand(len(val_idx), -1, -1, -1).contiguous()
    ss = np.random.SeedSequence([int(seed), 65537])
    rng = np.random.default_rng(ss)
    torch_seed = int(rng.integers(0, 2**31 - 1))
    with torch.random.fork_rng(devices=[]):
        if legacy_seeding:
            torch.manual_seed(torch_seed)
        else:
            torch.random.default_generator.manual_seed(torch_seed)
        sched = FlowMatchingScheduler(device="cpu")
        t = sched.sample_t(len(val_idx), distribution=time_distribution)
        x0 = torch.randn_like(W)
        if use_stress_obs and getattr(dataset, "has_stress_paths", False):
            from stress_obs import build_stress_obs_batch_from_arrays, build_stress_observation_channels
            if getattr(dataset, "evaluation_only", False) and dataset.conditioning_indices:
                # The two training configurations must face exactly the same
                # validation signal, independent of their training K ranges.
                batches = []
                for sidx in val_idx:
                    obs_list = []
                    if rng.random() >= p_uncond:
                        for mode, indices in dataset.conditioning_indices.items():
                            for k in indices:
                                obs_list.append({"mode": mode, "lam": float(getattr(dataset, mode + "_lams")[k]),
                                                 "P": float(getattr(dataset, mode + "_P")[sidx, k])})
                    batches.append(build_stress_observation_channels(
                        obs_list, dataset.I1_grid, dataset.I2_grid, dataset.mask_2d,
                        representation=dataset.representation,
                        stress_transform=stress_transform))
                obs = np.stack(batches)
            else:
                mode_kw = ({} if obs_lambda_mode == "table"
                           else {"obs_lambda_mode": obs_lambda_mode, "lam_ranges": lam_ranges})
                if stress_transform != "none":
                    mode_kw["stress_transform"] = stress_transform
                obs = build_stress_obs_batch_from_arrays(
                    dataset.uniaxial_P, dataset.pure_shear_P, dataset.equibiaxial_P,
                    dataset.uniaxial_lams, dataset.pure_shear_lams, dataset.equibiaxial_lams,
                    val_idx, dataset.I1_grid, dataset.I2_grid, dataset.mask_2d,
                    n_obs_range=n_obs_range, p_uncond=p_uncond,
                    min_obs_conditional=min_obs_conditional,
                    representation=getattr(dataset, "representation", "principal_stretch"), rng=rng,
                    **mode_kw)
            obs = torch.from_numpy(obs)
        else:
            obs_W, obs_mask = sample_sparse_observations(
                W, mask, n_obs_range=n_obs_range, p_uncond=p_uncond,
                min_obs_conditional=min_obs_conditional,
                X1_grid=dataset.I1_grid, X2_grid=dataset.I2_grid,
                representation=getattr(dataset, "representation", "invariant"))
            obs = torch.cat([obs_W, obs_mask], dim=1)
    return {"W": W, "mask": mask, "t": t, "x0": x0, "obs": obs, "idx": val_idx}


@torch.no_grad()
def val_velocity_mse(model, draws, device, batch_size=64, class_id=None):
    """Masked velocity MSE on the cached validation draws."""
    model.eval()
    tot, n = 0.0, 0
    N = draws["W"].shape[0]
    for s in range(0, N, batch_size):
        W = draws["W"][s:s + batch_size].to(device); mask = draws["mask"][s:s + batch_size].to(device)
        t = draws["t"][s:s + batch_size].to(device); x0 = draws["x0"][s:s + batch_size].to(device)
        obs = draws["obs"][s:s + batch_size].to(device)
        te = t[:, None, None, None]
        xt = ((1 - te) * x0 + te * W) * mask
        v_t = W - x0
        inp = torch.cat([xt, mask, obs], dim=1)
        kw = {} if class_id is None else {"class_id": class_id[s:s + batch_size].to(device)}
        v = model(inp, t, **kw) * mask
        tot += float((((v - v_t) ** 2) * mask).sum()); n += float(mask.sum())
    return tot / max(n, 1.0)


def validation_observation_indices(dataset, K_obs, rng):
    """Fixed fresh-pool conditioning, or seeded unique legacy-table points.

    Return the requested indices as well as the channels so scoring can exclude
    every observed point, including points that collide when rasterized.
    """
    modes = ("uniaxial", "pure_shear", "equibiaxial")
    fixed = getattr(dataset, "conditioning_indices", {})
    if all(mode in fixed for mode in modes):
        result = {m: np.asarray(fixed[m], dtype=int) for m in modes}
    else:
        candidates = []
        for m in modes:
            lams = np.asarray(getattr(dataset, m + "_lams"))
            valid = _in_grid_path_points(m, lams, dataset.I1_grid, dataset.I2_grid,
                                         dataset.representation, margin_px=0.0)
            valid &= ~np.isclose(lams, 1.0)
            candidates.extend((m, int(k)) for k in np.flatnonzero(valid))
        chosen = rng.choice(len(candidates), size=min(K_obs, len(candidates)), replace=False)
        result = {m: np.array(sorted(candidates[int(k)][1] for k in chosen
                                     if candidates[int(k)][0] == m), dtype=int) for m in modes}
    for m, indices in result.items():
        n = len(getattr(dataset, m + "_lams"))
        if len(np.unique(indices)) != len(indices) or np.any(indices < 0) or np.any(indices >= n):
            raise ValueError("Invalid fixed conditioning indices for " + m)
    return result


@torch.no_grad()
def heldout_path_stress_error(model, scheduler, dataset, val_idx, device, norm_params,
                              use_stress_obs=True, K_obs=10, n_samples=65, n_draws=8,
                              n_steps=10, seed=2026, convention="path", s3_mode=None,
                              stress_transform="none"):
    """Score unused path points with the deployed log-mesh stress operator.

    ``s3_mode`` selects the S3 symmetrisation of the sampled principal
    surfaces (generate_rubber_ensemble.symmetrize_s3): None = the wrapper's
    default ('strict' since 2026-09-25), 'legacy' = the zero-filled average
    used for checkpoint selection before 2026-09-25, or 'renorm'.

    The fresh pool has frozen ten-per-mode conditioning indices (30 total).
    Legacy monitoring samples use K_obs unique, seeded observations. No local
    corrector or isotonic projection is applied during checkpoint selection.
    Any nonfinite prediction at a scored point makes that material/mode's
    score infinite; it is never silently dropped from the mean.
    """
    from mesh_stress_operator import MeshStressOperator
    from stress_obs import build_stress_observation_channels
    from generate_rubber_ensemble import _apply_s3_symmetrise
    if not use_stress_obs or not getattr(dataset, "has_stress_paths", False):
        raise ValueError("Unused-path validation requires stress observations")
    model.eval()
    rep = getattr(dataset, "representation", "principal_stretch")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7919]))
    val_idx = np.asarray(val_idx, dtype=int)
    sel = rng.permutation(val_idx)[:min(n_samples, len(val_idx))]
    if not len(sel):
        raise ValueError("No samples available for path validation")
    mask_np = dataset.mask_2d
    dm = torch.tensor(mask_np.astype(np.float32), device=device)[None, None]
    X1, X2 = np.meshgrid(dataset.I1_grid, dataset.I2_grid, indexing="ij")
    modes = ("uniaxial", "pure_shear", "equibiaxial")
    lams = {m: np.asarray(getattr(dataset, m + "_lams"), dtype=np.float64) for m in modes}
    tables = {m: getattr(dataset, m + "_P") for m in modes}
    cache_key = (rep, convention)
    cache = getattr(dataset, "_validation_mesh_operators", {})
    if cache_key not in cache:
        geom = MeshStressOperator(dataset.I1_grid, dataset.I2_grid, mask_np,
                                  representation=rep, mesh_log_coords=(rep == "principal_stretch"))
        cache[cache_key] = {m: geom.stress(m, lams[m], convention=convention) for m in modes}
        dataset._validation_mesh_operators = cache
    ops = cache[cache_key]
    errs = {m: [] for m in modes}
    invalid = {m: 0 for m in modes}
    n_scored = {m: 0 for m in modes}
    conditioning_counts = []
    invalid_surfaces = 0
    m_, std = float(norm_params["w_mean"]), float(norm_params["w_std"]) + 1e-8
    for sidx in sel:
        observed = validation_observation_indices(dataset, K_obs, rng)
        obs_list = [{"mode": m, "lam": float(lams[m][k]), "P": float(tables[m][sidx, k])}
                    for m in modes for k in observed[m]]
        obs = build_stress_observation_channels(obs_list, dataset.I1_grid, dataset.I2_grid,
                                                mask_np, representation=rep,
                                                stress_transform=stress_transform)
        conditioning_counts.append({"requested": len(obs_list), "rasterized": int(obs[1::2].sum())})
        obs_t = torch.from_numpy(obs[None]).to(device)
        cond = torch.cat([dm, obs_t], dim=1).expand(n_draws, -1, -1, -1)
        ow = om = torch.zeros(n_draws, 1, *mask_np.shape, device=device)
        cuda_devices = [torch.device(device)] if str(device).startswith("cuda") else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
            x = scheduler.conditioned_sample(model, (n_draws, 1, *mask_np.shape), cond, ow, om,
                                             dm.expand(n_draws, -1, -1, -1), n_steps=n_steps, method="midpoint",
                                             projection_mode="relaxed", projection_alpha_min=0.3,
                                             projection_alpha_max=1.0, final_hard_obs=False)
        z = x.float() * std + m_
        W = (torch.expm1(torch.clamp(z, max=12.0)) if norm_params.get("transform_log", False) else z) * dm
        W_all = W[:, 0].cpu().numpy()
        if rep == "principal_stretch":
            W_all = (_apply_s3_symmetrise(W_all, X1, X2, mask_np) if s3_mode is None
                     else _apply_s3_symmetrise(W_all, X1, X2, mask_np, mode=s3_mode))
        W_mean = W_all.mean(axis=0)
        finite_surface = bool(torch.isfinite(x).all().item()) and np.isfinite(W_all[:, mask_np]).all()
        invalid_surfaces += int(not finite_surface)
        for mode in modes:
            score_mask = ~np.isclose(lams[mode], 1.0)
            if not getattr(dataset, "evaluation_only", False):
                # The original analytic tables extend beyond the source grid.
                # Restrict this diagnostic to its explicitly recorded domain.
                score_mask &= _in_grid_path_points(mode, lams[mode], dataset.I1_grid,
                                                    dataset.I2_grid, rep, margin_px=0.0)
            score_mask[observed[mode]] = False
            n_scored[mode] += int(score_mask.sum())
            if not score_mask.any():
                raise ValueError("No unused points for " + mode)
            predicted = np.full(len(lams[mode]), np.nan)
            predicted[ops[mode].keep_indices] = ops[mode].apply(W_mean)
            truth = np.asarray(tables[mode][sidx], dtype=np.float64)
            bad = score_mask & (~np.isfinite(predicted) | ~np.isfinite(truth))
            invalid[mode] += int(bad.sum())
            if not finite_surface or bad.any():
                errs[mode].append(float("inf"))
            else:
                scale = max(float(np.abs(truth[score_mask]).max()), 1e-8)
                errs[mode].append(float(np.max(np.abs(predicted[score_mask] - truth[score_mask])) / scale))
    out = {m: float(np.mean(v)) for m, v in errs.items()}
    out.update(mean=float(np.mean(list(out.values()))), eq=out["equibiaxial"], n_samples=int(len(sel)),
               invalid_points=invalid, scored_points=n_scored, conditioning_counts=conditioning_counts,
               evaluator=("mesh_solver_path_log_s3" if rep == "principal_stretch" else "mesh_solver_path_invariant"),
               scored_subset="unused_path_points",
               sample_indices=sel.tolist(), materials_with_invalid_surfaces=invalid_surfaces)
    return out


def _in_grid_path_points(mode, lam, X1ax, X2ax, representation, margin_px=1.0):
    """Path stretches whose grid coordinates lie inside the axes (with a one-pixel
    margin so the central differences of the evaluator stay in range). The
    wide-admit stress tables run to λ = 6.5 while the λ1 axis ends at 5."""
    from stress_formulas import mode_coords
    X1ax = np.asarray(X1ax, dtype=np.float64); X2ax = np.asarray(X2ax, dtype=np.float64)
    h1 = abs(X1ax[1] - X1ax[0]); h2 = abs(X2ax[1] - X2ax[0])
    x1, x2 = mode_coords(mode, np.asarray(lam, dtype=np.float64), representation)
    return ((x1 >= X1ax.min() + margin_px * h1) & (x1 <= X1ax.max() - margin_px * h1) &
            (x2 >= X2ax.min() + margin_px * h2) & (x2 <= X2ax.max() - margin_px * h2))


def select_checkpoint(rows, tol=1.02):
    """
    Selection rule over the per-epoch metric rows: the epoch with the lowest
    held-out equibiaxial E_P whose validation MSE is within `tol` of the best
    validation MSE; otherwise the best-validation epoch.
    """
    val_rows = [r for r in rows if r.get("val_mse") is not None and np.isfinite(r["val_mse"])]
    if not val_rows:
        return None, "no validation rows"
    best_val = min(val_rows, key=lambda r: r["val_mse"])
    ep_rows = [r for r in val_rows if r.get("ep_eq") is not None and np.isfinite(r["ep_eq"])]
    if ep_rows:
        cands = [r for r in ep_rows if r["val_mse"] <= tol * best_val["val_mse"]]
        if cands:
            best_ep = min(cands, key=lambda r: r["ep_eq"])
            return int(best_ep["epoch"]), f"lowest held-out eq E_P within {tol}x best val MSE"
    return int(best_val["epoch"]), "lowest validation MSE"
