"""
Training script for flow matching on the hyperelastic database.

Replaces train_ddpm.py. Same dataset, same U-Net, simpler training step:
  - No noise schedule, no alpha_bar
  - Target is velocity (x_1 - x_0), not noise epsilon
  - Time t is continuous in [0, 1], not discrete

The ``train`` entry point below is the LEGACY single-GPU trainer: it trains
only the 4-channel energy-conditioned model (no stress observations, no
validation split or checkpoint selection). The canonical stress-conditioned
model is trained by train_flow_remote.py with ``--recipe canonical`` on 3 GPUs:

    torchrun --standalone --nproc_per_node=3 train_flow_remote.py --recipe canonical \\
        --data_dir <G3 db dir> --save_dir <new dir> --validation-data-dir <pools>/validation

--batch_size is per rank, so the canonical global batch is 64 x 3 = 192. A
single process (one GPU) trains at global batch 64 (on the G3 database 37
instead of 13 optimizer steps per epoch); adding ``--grad_accum_steps 3``
there gives global batch 192 and 13 steps per epoch with minibatch OT within
64, which approximates the canonical run but does not reproduce it (the last
accumulation group of an epoch holds one 36-sample micro-batch at a third of
the gradient weight, and the RNG streams differ). The dataset, losses and
helpers of this module are shared with train_flow_remote.py.

Usage (legacy):
    python train_flow.py --data_dir ./hyperelastic_database --epochs 500 --device cuda
"""

import argparse
import json
import os
import time
import warnings
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from flow_unet import SimpleUNet2D, count_parameters
from flow_matching import FlowMatchingScheduler
from flow_utils import add_bool_arg, infer_representation, unpack_batch
from stress_formulas import mode_coords, mode_invariants, reference_pixel


# ============================================================
# Dataset (identical to train_ddpm.py)
# ============================================================

class HyperelasticDataset(Dataset):
    """
    Loads the curated W(I1, I2) database and prepares
    2D grid representations for the U-Net.

    Each sample provides:
        - W_2d: (1, 64, 64) energy landscape on the full grid
        - domain_mask: (1, 64, 64) admissibility mask
    """

    def __init__(self, data_dir, transform_log=True, fixed_norm_params=None):
        db = np.load(os.path.join(data_dir, "hyperelastic_db.npz"))
        self.W_flat = db["W_normalized"]
        self.mu0 = db["mu0"]
        self.family = db["model_family"]
        self.mask_2d = db["admissibility_mask"]

        # Physical grid arrays (may hold either (I1, I2) or (λ1, λ3) depending
        # on the database's representation). Exposed to consumers so that
        # the reference-pixel computation in train_flow_remote.py can pick
        # the physical reference state (I1=I2=3 for invariant, λ1=λ3=1 for
        # principal-stretch) from the ACTUAL stored coordinates instead of
        # a hardcoded range.
        self.I1_grid = db["I1_grid"] if "I1_grid" in db.files else None
        self.I2_grid = db["I2_grid"] if "I2_grid" in db.files else None

        # Representation tag — "invariant" (I1, I2) or "principal_stretch"
        # (λ1, λ3): npz key, then data_dir/metadata.json, then the grid range.
        self.representation = infer_representation(db, data_dir)
        self.evaluation_only = bool(db["evaluation_only"].item()) if "evaluation_only" in db.files else False
        self.sample_ids = np.asarray(db["sample_ids"]) if "sample_ids" in db.files else None
        self.conditioning_indices = {
            mode: np.asarray(db[mode + "_conditioning_indices"], dtype=np.int64)
            for mode in ("uniaxial", "pure_shear", "equibiaxial")
            if mode + "_conditioning_indices" in db.files
        }

        # Per-mode stress paths (added in the stress-conditioning redesign).
        # Optional — if absent, the stress-conditioning pipeline is disabled.
        # Shape: (N_samples, K=48) per mode; lams shared across samples.
        self.has_stress_paths = all(k in db.files for k in (
            "uniaxial_P_normalized", "pure_shear_P_normalized",
            "equibiaxial_P_normalized", "uniaxial_path_lams",
            "pure_shear_path_lams", "equibiaxial_path_lams",
        ))
        if self.has_stress_paths:
            self.uniaxial_P     = np.asarray(db["uniaxial_P_normalized"],    dtype=np.float32)
            self.pure_shear_P   = np.asarray(db["pure_shear_P_normalized"],  dtype=np.float32)
            self.equibiaxial_P  = np.asarray(db["equibiaxial_P_normalized"], dtype=np.float32)
            self.uniaxial_lams     = np.asarray(db["uniaxial_path_lams"],    dtype=np.float32)
            self.pure_shear_lams   = np.asarray(db["pure_shear_path_lams"],  dtype=np.float32)
            self.equibiaxial_lams  = np.asarray(db["equibiaxial_path_lams"], dtype=np.float32)
            # Global standardisation for stress values (per-mode stats)
            self.stress_mean = {
                "uniaxial":    float(self.uniaxial_P.mean()),
                "pure_shear":  float(self.pure_shear_P.mean()),
                "equibiaxial": float(self.equibiaxial_P.mean()),
            }
            self.stress_std = {
                "uniaxial":    float(self.uniaxial_P.std()) + 1e-8,
                "pure_shear":  float(self.pure_shear_P.std()) + 1e-8,
                "equibiaxial": float(self.equibiaxial_P.std()) + 1e-8,
            }

        self.N = self.W_flat.shape[0]
        # Auto-detect grid size from the admissibility mask so log-Hencky 80x80
        # (or any other resolution) DBs work without code changes.
        assert self.mask_2d.shape[0] == self.mask_2d.shape[1], \
            f"Expected square mask, got {self.mask_2d.shape}"
        self.grid_size = int(self.mask_2d.shape[0])
        self.transform_log = transform_log
        if fixed_norm_params is not None:
            if bool(fixed_norm_params.get("transform_log", False)) != bool(transform_log):
                raise ValueError("Fixed normalization transform does not match the requested transform")

        # Precompute 2D representations
        self.W_2d_all = np.zeros(
            (self.N, self.grid_size, self.grid_size), dtype=np.float32
        )
        flat_indices = np.where(self.mask_2d.ravel())[0]
        for i in range(self.N):
            w_2d = np.zeros(self.grid_size * self.grid_size, dtype=np.float32)
            w_2d[flat_indices] = self.W_flat[i].astype(np.float32)
            self.W_2d_all[i] = w_2d.reshape(self.grid_size, self.grid_size)

        if self.transform_log:
            self.W_2d_all = np.log1p(self.W_2d_all)

        # Global normalization
        valid_vals = self.W_2d_all[:, self.mask_2d]
        self.w_mean = valid_vals.mean() if fixed_norm_params is None else float(fixed_norm_params["w_mean"])
        self.w_std = valid_vals.std() if fixed_norm_params is None else float(fixed_norm_params["w_std"])
        if not np.isfinite(self.w_mean) or not np.isfinite(self.w_std) or self.w_std <= 0:
            raise ValueError("Energy normalization must have finite mean and positive finite standard deviation")
        self.W_2d_all = (self.W_2d_all - self.w_mean) / (self.w_std + 1e-8)

        self.domain_mask = self.mask_2d.astype(np.float32)
        db.close()

        print(f"Dataset: {self.N} samples, grid {self.grid_size}x{self.grid_size}")
        print(f"Log transform: {self.transform_log}")
        print(
            f"W stats after normalization: "
            f"mean={self.W_2d_all[:, self.mask_2d].mean():.3f}, "
            f"std={self.W_2d_all[:, self.mask_2d].std():.3f}"
        )

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        W_2d = torch.tensor(self.W_2d_all[idx], dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(self.domain_mask, dtype=torch.float32).unsqueeze(0)
        # Return the sample index alongside so the training loop can draw
        # per-sample stress observations from the per-mode path tables.
        return W_2d, mask, idx

    def get_normalization_params(self):
        return {
            "w_mean": float(self.w_mean),
            "w_std": float(self.w_std),
            "transform_log": self.transform_log,
        }

    @staticmethod
    def _load_representation(db, data_dir):
        """Return "invariant" or "principal_stretch" (default "invariant"
        for legacy databases).

        Checks, in order:
          1. `db["representation"]` if the key is in the .npz
          2. `data_dir/metadata.json` field "representation"
          3. Infer from the I1_grid range — invariant databases start at I1=3.
        """
        if "representation" in db.files:
            rep = db["representation"]
            return str(rep.item() if getattr(rep, "shape", ()) == () else rep)
        meta_path = os.path.join(data_dir, "metadata.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                if "representation" in meta:
                    return str(meta["representation"])
            except Exception:
                pass
        # Heuristic fallback — principal-stretch DBs have λ1 starting near
        # 0.5, invariant DBs have I1 starting at 3.
        if "I1_grid" in db.files:
            v0 = float(db["I1_grid"][0])
            if v0 < 2.5:
                return "principal_stretch"
        return "invariant"


# ============================================================
# Observation sampling (identical to train_ddpm.py)
# ============================================================

def sample_sparse_observations(
    W_2d,
    domain_mask,
    n_obs_range=(3, 15),
    p_uncond=0.1,
    min_obs_conditional=3,
    X1_grid=None,
    X2_grid=None,
    representation="invariant",
):
    """
    During training, dynamically sample sparse observations from each W.

    Samples along realistic deformation paths (uniaxial, equibiaxial, pure
    shear) rather than random grid locations, to match the inference
    distribution. Pass the grid axes (`X1_grid`, `X2_grid`) and the database
    `representation` so the paths are placed with the same kinematics the
    inference converter uses; without axes the legacy invariant axes
    linspace(3, 12) are assumed (wrong on principal-stretch grids).

    With probability p_uncond, return empty observations (for CFG).
    """
    B = W_2d.shape[0]
    H, W_dim = W_2d.shape[2], W_2d.shape[3]
    device = W_2d.device
    obs_W = torch.zeros_like(W_2d)
    obs_mask = torch.zeros_like(W_2d)

    if X1_grid is None or X2_grid is None:
        X1_vals = torch.linspace(3.0, 12.0, H, device=device)       # legacy: invariant axes assumed
        X2_vals = torch.linspace(3.0, 12.0, W_dim, device=device)
        use_shared = False
    else:
        X1_vals = torch.as_tensor(np.asarray(X1_grid, dtype=np.float32), device=device)
        X2_vals = torch.as_tensor(np.asarray(X2_grid, dtype=np.float32), device=device)
        use_shared = True

    for b in range(B):
        if torch.rand(1).item() < p_uncond:
            continue

        n_obs = torch.randint(n_obs_range[0], n_obs_range[1] + 1, (1,)).item()
        mode = torch.randint(0, 4, (1,)).item()

        if mode == 3:
            valid_locs = domain_mask[b, 0].nonzero(as_tuple=False)
            perm = torch.randperm(valid_locs.shape[0], device=device)[:n_obs]
            selected = valid_locs[perm]
            for k in range(min(n_obs, selected.shape[0])):
                i, j = selected[k, 0], selected[k, 1]
                obs_W[b, 0, i, j] = W_2d[b, 0, i, j]
                obs_mask[b, 0, i, j] = 1.0
        else:
            lam_min = 1.0
            lam_max = 1.0 + torch.rand(1).item() * 2.0
            lams = torch.linspace(lam_min, lam_max, n_obs, device=device)

            for k in range(n_obs):
                lam = lams[k].item()
                if use_shared:
                    mode_name = ("uniaxial", "equibiaxial", "pure_shear")[mode]
                    i1, i2 = mode_coords(mode_name, lam, representation)
                elif mode == 0:
                    i1 = lam**2 + 2.0 / lam
                    i2 = 2.0 * lam + 1.0 / lam**2
                elif mode == 1:
                    i1 = 2.0 * lam**2 + 1.0 / lam**4
                    i2 = lam**4 + 2.0 / lam**2
                else:
                    i1 = lam**2 + 1.0 + 1.0 / lam**2
                    i2 = i1

                gi = torch.argmin(torch.abs(X1_vals - float(i1))).item()
                gj = torch.argmin(torch.abs(X2_vals - float(i2))).item()
                gi = max(0, min(gi, H - 1))
                gj = max(0, min(gj, W_dim - 1))

                if domain_mask[b, 0, gi, gj] > 0.5:
                    obs_W[b, 0, gi, gj] = W_2d[b, 0, gi, gj]
                    obs_mask[b, 0, gi, gj] = 1.0

        # Ensure conditional samples are not too sparse due to path clipping or duplicates.
        obs_count = int(obs_mask[b, 0].sum().item())
        if obs_count < min_obs_conditional:
            valid_locs = domain_mask[b, 0].nonzero(as_tuple=False)
            if valid_locs.shape[0] > 0:
                unobserved = obs_mask[b, 0, valid_locs[:, 0], valid_locs[:, 1]] < 0.5
                candidates = valid_locs[unobserved]
                if candidates.shape[0] > 0:
                    need = min(min_obs_conditional - obs_count, candidates.shape[0])
                    perm = torch.randperm(candidates.shape[0], device=device)[:need]
                    selected = candidates[perm]
                    for k in range(need):
                        i, j = selected[k, 0], selected[k, 1]
                        obs_W[b, 0, i, j] = W_2d[b, 0, i, j]
                        obs_mask[b, 0, i, j] = 1.0

    return obs_W, obs_mask


def compute_smoothness_loss(velocity_pred, domain_mask):
    """
    Penalize velocity differences between adjacent admissible pixels.

    Encourages smooth velocity fields that denormalize into monotonic W
    landscapes, directly addressing the dominant monotonicity rejection.
    """
    # Horizontal (I2 direction)
    mask_h = domain_mask[:, :, :, :-1] * domain_mask[:, :, :, 1:]
    diff_h = (velocity_pred[:, :, :, 1:] - velocity_pred[:, :, :, :-1]) ** 2
    loss_h = (diff_h * mask_h).sum() / (mask_h.sum() + 1e-8)

    # Vertical (I1 direction)
    mask_v = domain_mask[:, :, :-1, :] * domain_mask[:, :, 1:, :]
    diff_v = (velocity_pred[:, :, 1:, :] - velocity_pred[:, :, :-1, :]) ** 2
    loss_v = (diff_v * mask_v).sum() / (mask_v.sum() + 1e-8)

    return loss_h + loss_v


def compute_stress_loss(velocity_pred, velocity_target, domain_mask):
    """
    Penalize gradient (stress) mismatch between predicted and target velocity.

    Finite-difference approximation of dv/dI1 and dv/dI2 on the grid.
    Matching velocity gradients is equivalent to matching dW/dI (stress).
    """
    # dv/dI1 (vertical direction, axis 2)
    mask_v = domain_mask[:, :, :-1, :] * domain_mask[:, :, 1:, :]
    dv_pred_I1 = velocity_pred[:, :, 1:, :] - velocity_pred[:, :, :-1, :]
    dv_tgt_I1 = velocity_target[:, :, 1:, :] - velocity_target[:, :, :-1, :]
    loss_I1 = ((dv_pred_I1 - dv_tgt_I1) ** 2 * mask_v).sum() / (mask_v.sum() + 1e-8)

    # dv/dI2 (horizontal direction, axis 3)
    mask_h = domain_mask[:, :, :, :-1] * domain_mask[:, :, :, 1:]
    dv_pred_I2 = velocity_pred[:, :, :, 1:] - velocity_pred[:, :, :, :-1]
    dv_tgt_I2 = velocity_target[:, :, :, 1:] - velocity_target[:, :, :, :-1]
    loss_I2 = ((dv_pred_I2 - dv_tgt_I2) ** 2 * mask_h).sum() / (mask_h.sum() + 1e-8)

    return loss_I1 + loss_I2


def compute_ref_loss(velocity_pred, velocity_target, domain_mask, ref_i, ref_j):
    """
    Extra penalty at the reference configuration pixel (I1~3, I2~3).

    The undeformed state should have W=0, so the velocity prediction
    at this point must be especially accurate.
    """
    return ((velocity_pred[:, :, ref_i, ref_j] -
             velocity_target[:, :, ref_i, ref_j]) ** 2).mean()


def reconstruct_endpoint(velocity_pred, x_t, t, domain_mask, norm_params=None, z_max=12.0):
    """
    Straight-path endpoint x̂1 = x_t + (1 − t) v on the admissible domain.

    With `norm_params` (w_mean, w_std, transform_log from the dataset) the
    endpoint is de-normalised to the physical energy W/μ0 — computed in fp32
    with autocast disabled, exponent clamped at `z_max` — and divided by a
    detached per-sample scale so that the physics penalties act on the
    surface the constraints are stated for. Without it (legacy) the penalties
    act on the normalised log1p field, where log1p's concavity makes exact
    rubber laws look non-convex along the loading paths.
    """
    t_exp = t[:, None, None, None]
    W = (x_t + (1.0 - t_exp) * velocity_pred) * domain_mask
    if norm_params is None:
        return W
    # CUDA autocast off (device type fixed: an outer CPU autocast is kept);
    # torch < 1.10 only has the deprecated torch.cuda.amp alias
    _ac = (torch.autocast("cuda", enabled=False) if hasattr(torch, "autocast")
           else torch.cuda.amp.autocast(enabled=False))
    with _ac:
        W = W.float()
        z = W * (float(norm_params["w_std"]) + 1e-8) + float(norm_params["w_mean"])
        if norm_params.get("transform_log", False):
            z = torch.expm1(torch.clamp(z, max=z_max))
        W_phys = z * domain_mask.float()
        scale = W_phys.detach().abs().flatten(1).amax(dim=1).clamp(min=1e-6)[:, None, None, None]
        return W_phys / scale


def compute_convexity_loss(velocity_pred, x_t, t, domain_mask, norm_params=None):
    """
    Penalize non-convexity of the predicted W surface.

    At training time t∈[0,1], the straight-path reconstruction of the
    endpoint is:
        W_pred = x_t + (1 - t) * v_pred
    (which equals the ground-truth W when v_pred == v_target = W - x_0).

    Hyperelastic stability requires ∂²W/∂λ_k² ≥ 0 on both grid axes
    (λ_1 along axis 2, λ_3 along axis 3 — or equivalently I1/I2 for the
    invariant representation). We penalise the squared magnitude of the
    *negative* part of the finite-difference Laplacian along each axis.

    With `norm_params` the penalty acts on the physical W/μ0 (recommended);
    without it, on the normalised log-W field, where convexity is a strictly
    stronger (and for rubber, false) requirement.
    """
    W_pred = reconstruct_endpoint(velocity_pred, x_t, t, domain_mask, norm_params)

    # Axis 2 (λ_1 / I1): second-difference stencil [+1, -2, +1]
    mask_a = (domain_mask[:, :, :-2, :] *
              domain_mask[:, :, 1:-1, :] *
              domain_mask[:, :, 2:, :])
    d2_a = W_pred[:, :, 2:, :] - 2.0 * W_pred[:, :, 1:-1, :] + W_pred[:, :, :-2, :]
    viol_a = torch.relu(-d2_a) * mask_a
    loss_a = (viol_a ** 2).sum() / (mask_a.sum() + 1e-8)

    # Axis 3 (λ_3 / I2)
    mask_b = (domain_mask[:, :, :, :-2] *
              domain_mask[:, :, :, 1:-1] *
              domain_mask[:, :, :, 2:])
    d2_b = W_pred[:, :, :, 2:] - 2.0 * W_pred[:, :, :, 1:-1] + W_pred[:, :, :, :-2]
    viol_b = torch.relu(-d2_b) * mask_b
    loss_b = (viol_b ** 2).sum() / (mask_b.sum() + 1e-8)

    return loss_a + loss_b


_GRID_AXIS_CONVEXITY_WARNED = False


def warn_grid_axis_convexity(I1_grid, I2_grid, what="--lambda_convex"):
    """True when either grid axis is non-uniform (graded), with a warning the
    first time in the process. ``compute_convexity_loss`` uses the unweighted
    [1, -2, 1] stencil, i.e. d2W/du2 in the pixel index u. On a graded axis
    that is not d2W/dlambda2 (on a log-spaced axis u ~ ln(lambda) and
    d2W/du2 = lambda^2 W'' + lambda W'), so the penalty flags some
    lambda-convex surfaces (W = -lambda^p, 0 < p < 1) and passes some
    lambda-concave ones. The objective is left unchanged (warning only)."""
    global _GRID_AXIS_CONVEXITY_WARNED
    from grid_coords import as_axis, is_uniform
    if is_uniform(as_axis(I1_grid, 0)) and is_uniform(as_axis(I2_grid, 1)):
        return False
    if not _GRID_AXIS_CONVEXITY_WARNED:
        _GRID_AXIS_CONVEXITY_WARNED = True
        warnings.warn(
            "%s: the grid-axis convexity penalty (compute_convexity_loss) differences W in the "
            "pixel index; on this non-uniform (graded) grid that is not the convexity in lambda "
            "(on a log-spaced axis it is lambda^2 W'' + lambda W'). The objective is unchanged; "
            "the loading-path penalties (--lambda_path_convex, --lambda_stress_mono_l1) are "
            "unaffected." % what, UserWarning, stacklevel=2)
    return True


def loading_path_coords(
    I1_grid,
    I2_grid,
    representation,
    K=48,
    lam_min=1.0,
    margin=0.02,
    grid_map="auto",
):
    """
    float64 core of :func:`build_loading_paths`: (3, K, 2) array of
    grid_sample coordinates (x → axis 3, y → axis 2) of the uniaxial, pure
    shear and equibiaxial paths.

    ``I1_grid`` / ``I2_grid`` are the axes of image axis 2 (λ_1 / I_1) and
    axis 3 (λ_3 / I_2): 1-D node arrays, or 2-D meshgrid arrays (the axes
    are then ``I1_grid[:, 0]`` and ``I2_grid[0, :]``). The paths are sampled
    at K points uniform in the physical path parameter.

    ``margin`` insets the paths from the grid edges by ``margin`` of the axis:
    ``margin * (N - 1)`` pixels on the fractional-index map, which on a
    uniform axis is the legacy ``margin * (max - min)`` in physical units.
    ``grid_map`` ('auto' default | 'index' | 'linear', see :mod:`grid_coords`)
    selects the physical → pixel map of the margins and of the coordinates:
    'auto' uses the fractional index of the actual axis nodes on a graded
    axis and the legacy linear arithmetic, bitwise, on a uniform one;
    'linear' reproduces the pre-2026-09-25 linear map on any grid (on a graded
    λ_3 axis it places the paths 21-25 px off the path).
    """
    from grid_coords import as_axis, offset_by_fraction, to_normalised
    ax1 = as_axis(I1_grid, 0)
    ax2 = as_axis(I2_grid, 1)
    lam1_min, lam1_max = float(ax1.min()), float(ax1.max())
    lam3_min, lam3_max = float(ax2.min()), float(ax2.max())

    lam1_lo = offset_by_fraction(ax1, max(lam_min, lam1_min), margin, grid_map)
    lam1_hi_grid = offset_by_fraction(ax1, lam1_max, -margin, grid_map)

    if representation == "principal_stretch":
        # Three incompressible paths in (λ_1, λ_3) space.
        def _uniaxial(l1): return 1.0 / np.sqrt(l1)
        def _pure_shear(l1): return 1.0 / l1
        def _equibi(l1): return 1.0 / (l1 ** 2)

        def _l1_upper(path_fn, lam3_floor):
            # Binary-search the largest λ1 s.t. path_fn(λ1) > lam3_floor.
            lo, hi = lam1_lo, lam1_hi_grid
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if path_fn(mid) > lam3_floor:
                    lo = mid
                else:
                    hi = mid
            return lo

        lam3_floor = offset_by_fraction(ax2, lam3_min, margin, grid_map)
        u_hi = _l1_upper(_uniaxial, lam3_floor)
        s_hi = _l1_upper(_pure_shear, lam3_floor)
        e_hi = _l1_upper(_equibi, lam3_floor)

        paths = []
        for hi, fn in ((u_hi, _uniaxial), (s_hi, _pure_shear), (e_hi, _equibi)):
            lam1 = np.linspace(lam1_lo, hi, K)
            lam3 = fn(lam1)
            paths.append((lam1, lam3))
    else:
        # Invariant representation: the path parameter is the stretch λ (NOT the
        # I1-axis value); coordinates are the invariants of the same kinematics.
        lam_lo = lam_min + margin
        I1_cap = lam1_hi_grid           # axis 2 in invariant dbs is I1
        I2_cap = offset_by_fraction(ax2, lam3_max, -margin, grid_map)

        def _binsearch_upper(mode):
            lo, hi = lam_lo, 6.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                a, b = mode_invariants(mode, mid)
                if a < I1_cap and b < I2_cap:
                    lo = mid
                else:
                    hi = mid
            return lo

        paths = []
        for mode in ("uniaxial", "pure_shear", "equibiaxial"):
            lam = np.linspace(lam_lo, _binsearch_upper(mode), K)
            paths.append(mode_invariants(mode, lam))

    out = []
    for axis2_vals, axis3_vals in paths:
        y = to_normalised(ax1, axis2_vals, align_corners=True, grid_map=grid_map)
        x = to_normalised(ax2, axis3_vals, align_corners=True, grid_map=grid_map)
        out.append(np.stack([x, y], axis=-1))
    return np.stack(out, axis=0)


def build_loading_paths(
    I1_grid,
    I2_grid,
    representation,
    K=48,
    lam_min=1.0,
    margin=0.02,
    grid_map="auto",
):
    """
    Pre-compute the three canonical loading paths (uniaxial, pure shear,
    equibiaxial tension) in grid-sample normalised coordinates so they
    can be bilinearly interpolated through ``torch.nn.functional.grid_sample``
    during training.

    Returns:
        path_grids: torch.float32 tensor of shape (3, K, 2). Last dim is
                    (x, y) in [-1, 1] where x corresponds to axis 3 (λ_3
                    / I2, the "width" of the image) and y to axis 2 (λ_1
                    / I1, the "height"). Order of the 3 paths is
                    [uniaxial, pure_shear, equibiaxial].

    Paths are truncated so that both coordinates stay inside the grid
    (with a small ``margin`` inset to avoid the boundary row/column).
    The coordinates follow the actual grid axes (fractional-index map) on a
    graded grid; ``grid_map='linear'`` restores the legacy linear map on any
    grid. On a uniform grid every ``grid_map`` gives the legacy tensor
    (bitwise for 'auto' and 'linear'). See :func:`loading_path_coords`.
    """
    return torch.tensor(
        loading_path_coords(I1_grid, I2_grid, representation, K=K, lam_min=lam_min,
                            margin=margin, grid_map=grid_map),
        dtype=torch.float32)


def compute_path_monotonicity_loss(
    velocity_pred,
    x_t,
    t,
    domain_mask,
    path_grids,
    norm_params=None,
    t_weight=False,
):
    """
    Penalise non-monotone ∂P/∂λ along the three canonical loading paths.

    P(λ) is the nominal stress along a loading path; for incompressible
    hyperelastic materials obeying Baker-Ericksen on a monotone
    loading programme, P is non-decreasing in λ, which is equivalent to
    ∂²W/∂λ² ≥ 0 *along the path*. Grid-axis convexity
    (``compute_convexity_loss``) does NOT imply this, because all three
    paths cross the grid diagonally.

    Implementation: bilinearly interpolate the reconstructed W surface
    (``W_pred = x_t + (1 - t)·v_pred``) along K=48 points on each path
    with ``grid_sample``, then penalise the squared negative part of the
    second finite difference along the path parameter.

    ``path_grids`` is the tensor returned by ``build_loading_paths`` (once,
    on CPU at startup) and then moved to the compute device. With
    ``norm_params`` the surface is de-normalised first (see
    ``reconstruct_endpoint``). When ``t_weight=True``, per-sample penalties
    are weighted by ``t^2 / mean(t^2)`` so noisy single-step reconstructions
    near t = 0 do not dominate finite-difference gradients.
    """
    W_pred = reconstruct_endpoint(velocity_pred, x_t, t, domain_mask, norm_params)

    B = W_pred.shape[0]
    M, K, _ = path_grids.shape                                         # (3, K, 2)

    # grid_sample expects grid of shape (B, H_out, W_out, 2); we treat
    # the M paths as rows and the K path samples as columns.
    grid = path_grids.unsqueeze(0).expand(B, M, K, 2).contiguous()     # (B, M, K, 2)

    W_path = torch.nn.functional.grid_sample(
        W_pred, grid,
        mode="bilinear", padding_mode="border", align_corners=True,
    ).squeeze(1)                                                       # (B, M, K)

    # Second difference along K (the path parameter)
    d2 = W_path[:, :, 2:] - 2.0 * W_path[:, :, 1:-1] + W_path[:, :, :-2]
    viol = torch.relu(-d2) ** 2
    if t_weight:
        tw = (t.float() ** 2)
        tw = (tw / tw.mean().clamp(min=1e-8)).to(viol.dtype)[:, None, None]
        viol = viol * tw
    return viol.mean()


def eq_iso_grid_coords(
    I1_grid,
    I2_grid,
    K=20,
    delta_l1=0.005,
    lam_min=1.05,
    lam_max=2.60,
    grid_map="auto",
):
    """float64 core of :func:`build_eq_iso_grid`: ((K, 2, 2) grid_sample
    coordinates, delta_l1_norm). ``grid_map`` as in :func:`loading_path_coords`."""
    from grid_coords import as_axis, to_normalised
    ax1 = as_axis(I1_grid, 0)
    ax2 = as_axis(I2_grid, 1)
    lam1_min, lam1_max = float(ax1.min()), float(ax1.max())

    lams = np.linspace(lam_min, lam_max, K)
    lam3 = 1.0 / (lams ** 2)
    # Clamp δ-shifted lambda_1 to grid range
    lam1_minus = np.clip(lams - delta_l1, lam1_min, lam1_max)
    lam1_plus = np.clip(lams + delta_l1, lam1_min, lam1_max)

    rows = []
    for l1 in (lam1_minus, lam1_plus):
        x = to_normalised(ax2, lam3, align_corners=True, grid_map=grid_map)
        y = to_normalised(ax1, l1, align_corners=True, grid_map=grid_map)
        rows.append(np.stack([x, y], axis=-1))   # (K, 2)
    grid = np.stack(rows, axis=1)                # (K, 2, 2)
    # A physical scale, not a pixel map: the loss divides the lookup
    # difference by 2·delta_l1_norm and so measures dW~/dλ_1 · (λ1_max −
    # λ1_min)/2 on any grid (the lookups sit at the physical λ_1 ± δ).
    delta_l1_norm = 2.0 * delta_l1 / (lam1_max - lam1_min)
    return grid, float(delta_l1_norm)


def build_eq_iso_grid(
    I1_grid,
    I2_grid,
    K=20,
    delta_l1=0.005,
    lam_min=1.05,
    lam_max=2.60,
    grid_map="auto",
):
    """
    Build the lookup grid for evaluating ``∂W̃/∂λ_1`` at K points along
    the equibiaxial ray (λ_k, λ_k⁻²) by central differences. Used by
    ``compute_isotropy_eq_loss`` (Stage 5 / Phase 2 / O2.1).

    For an isotropic incompressible material the reduced energy
    W̃(λ_1, λ_3) = W(λ_1, 1/(λ_1·λ_3), λ_3) satisfies
    ``∂W̃/∂λ_1 ≡ 0`` exactly on the equibiaxial ray. Phase 0 / O0.1
    measured this leakage at R_eq ≈ 0.138 on Stage 3 generated samples
    vs ≈ 0.020 on DB locking-family samples (a 7× gap). This loss
    drives R_eq down structurally during training.

    Returns:
        eq_iso_grid: torch.float32 tensor of shape (K, 2, 2) where
            [k, 0, :] = (x, y) for (λ_1 = λ_k − δ, λ_3 = λ_k⁻²)
            [k, 1, :] = (x, y) for (λ_1 = λ_k + δ, λ_3 = λ_k⁻²)
            in `grid_sample` normalised coords.
        delta_l1_norm: float, 2δ/(λ1_max − λ1_min): the half-step δ in
            normalised λ_1 units on a uniform λ_1 axis. The loss divides by
            it, so it measures ∂W̃/∂λ_1 · (λ1_max − λ1_min)/2 on any grid.

    The lookups follow the actual grid axes (fractional-index map) on a
    graded grid; ``grid_map='linear'`` restores the legacy linear map on any
    grid; on a uniform grid 'auto' and 'linear' give the legacy tensor
    bitwise. Only meaningful for the principal-stretch DB representation.
    """
    grid, delta_l1_norm = eq_iso_grid_coords(
        I1_grid, I2_grid, K=K, delta_l1=delta_l1, lam_min=lam_min,
        lam_max=lam_max, grid_map=grid_map)
    return torch.tensor(grid, dtype=torch.float32), float(delta_l1_norm)


def compute_isotropy_eq_loss(
    velocity_pred, x_t, t, domain_mask, eq_iso_grid, delta_l1_norm,
):
    """
    Penalise ``∂W̃/∂λ_1`` along the equibiaxial ray (Stage 5 / O2.1).

    L_iso = mean_k ‖ ∂W̃/∂λ_1 (λ_k, λ_k⁻²) ‖²

    Operates on the rectified-flow x̂_1 prediction (same convention as
    ``compute_path_monotonicity_loss``: ``W_pred = x_t + (1-t)·v_pred``)
    so the loss is differentiable end-to-end through the velocity
    network.
    """
    t_exp = t[:, None, None, None]
    W_pred = (x_t + (1.0 - t_exp) * velocity_pred) * domain_mask

    B = W_pred.shape[0]
    K = eq_iso_grid.shape[0]
    # eq_iso_grid: (K, 2, 2). Treat the two ±δ lookups as the "width"
    # axis and the K eq-ray points as the "height" axis for grid_sample.
    grid = eq_iso_grid.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
    W_pm = torch.nn.functional.grid_sample(
        W_pred, grid,
        mode="bilinear", padding_mode="border", align_corners=True,
    ).squeeze(1)                                   # (B, K, 2)

    # Central difference ∂W̃/∂λ_1 in normalised coords.
    dW_dlam1 = (W_pm[:, :, 1] - W_pm[:, :, 0]) / (2.0 * delta_l1_norm)
    return (dW_dlam1 ** 2).mean()


def compute_path_stress_mono_L1_loss(
    velocity_pred, x_t, t, domain_mask, path_grids, norm_params=None, tol=0.0,
    t_weight=False,
):
    """
    L1 pairwise penalty on stress monotonicity along each loading path.

    Along each path, stress is P[i] = W_path[i+1] - W_path[i] (forward
    difference). We penalise ``relu(-(P[i+1] - P[i]))`` in its L1
    (non-squared) form, which is mathematically ``relu(-d²W)`` but with a
    unit-magnitude gradient inside every violating adjacent pair. Many
    small sign-flips therefore accumulate strong gradient pressure,
    unlike the L² formulation in ``compute_path_monotonicity_loss``.

    Gradient structure: for each violating pair (i, i+1) where
    P[i+1] < P[i], backprop pulls ∂L/∂P[i]=+1/N and ∂L/∂P[i+1]=−1/N
    simultaneously — valleys rise AND peaks stay, without the
    argmax-sink pathology of a cumulative-max formulation.

    With ``norm_params`` the penalty acts on the physical W/μ0. Without it
    it acts on the normalised log1p field, where d²log1p(W)/dλ² ≥ 0 requires
    d²W/dλ² ≥ (dW/dλ)²/(μ0 + W) — a stiffening condition that exact rubber
    laws violate along most of each path (audit finding 2).
    """
    W_pred = reconstruct_endpoint(velocity_pred, x_t, t, domain_mask, norm_params)

    B = W_pred.shape[0]
    M, K, _ = path_grids.shape
    grid = path_grids.unsqueeze(0).expand(B, M, K, 2).contiguous()

    W_path = torch.nn.functional.grid_sample(
        W_pred, grid,
        mode="bilinear", padding_mode="border", align_corners=True,
    ).squeeze(1)                              # (B, M, K)

    # Forward-difference stress along the path parameter.
    P = W_path[:, :, 1:] - W_path[:, :, :-1]   # (B, M, K-1)
    # L1 one-sided penalty on stress sign-flips, with a dead zone `tol` (in the
    # per-sample-scaled units of reconstruct_endpoint) so that bilinear
    # interpolation kinks along diagonal paths are not penalised.
    dP = P[:, :, 1:] - P[:, :, :-1]            # (B, M, K-2)
    viol = torch.relu(-dP - tol)
    if t_weight:
        tw = (t.float() ** 2)
        tw = (tw / tw.mean().clamp(min=1e-8)).to(viol.dtype)[:, None, None]
        viol = viol * tw
    return viol.mean()


OT_METHODS = ("norm_rank", "hungarian", "none")


def pair_noise_minibatch_ot(x_1, domain_mask=None, enabled=True, mask_aware=True,
                            pixel_weight=None, ot_method="norm_rank"):
    """
    Pair minibatch noise x_0 to data x_1 within the minibatch.

    This keeps x_1 and metadata ordering fixed, and only permutes x_0.

    ``ot_method``:
      - 'norm_rank' (legacy default): 1-D norm-rank sorting.
      - 'hungarian': exact B x B linear sum assignment on the pairwise
        squared Euclidean distance matrix ||x_1[a] - x_0[b]||^2 over the
        masked (and optionally pixel-weighted) domain.
      - 'none': independent Gaussian noise (no permutation).

    ``pixel_weight`` (default None = the legacy unweighted norms, bit for
    bit): a (H, W) / (1, 1, H, W) tensor of per-pixel weights, zero outside
    the admissible mask (train_flow_remote.pixel_weight_map, e.g.
    --pixel_weight log_area).
    """
    if ot_method not in OT_METHODS:
        raise ValueError(f"ot_method must be one of {OT_METHODS}, got {ot_method!r}")
    noise = torch.randn_like(x_1)
    if (not enabled) or ot_method == "none" or x_1.shape[0] <= 1:
        return noise

    B = x_1.shape[0]
    x_ref = x_1
    n_ref = noise
    if mask_aware and domain_mask is not None:
        x_ref = x_1 * domain_mask
        n_ref = noise * domain_mask

    if ot_method == "hungarian":
        from scipy.optimize import linear_sum_assignment
        if pixel_weight is not None:
            sqrt_w = pixel_weight.to(device=x_1.device, dtype=x_1.dtype).clamp(min=0.0).sqrt().reshape(1, 1, *x_1.shape[-2:])
            x_flat = (x_ref * sqrt_w).reshape(B, -1).float()
            n_flat = (n_ref * sqrt_w).reshape(B, -1).float()
        else:
            x_flat = x_ref.reshape(B, -1).float()
            n_flat = n_ref.reshape(B, -1).float()
        cost = torch.cdist(x_flat, n_flat, p=2.0).pow(2).detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost)
        paired = noise.clone()
        paired[row_ind] = noise[col_ind]
        return paired

    if pixel_weight is None:
        x1_norm = x_ref.reshape(B, -1).norm(dim=1)
        noise_norm = noise.reshape(B, -1).norm(dim=1)
    else:
        w = pixel_weight.to(device=x_1.device, dtype=x_1.dtype).reshape(1, 1, *x_1.shape[-2:])
        x1_norm = (w * x_ref ** 2).reshape(B, -1).sum(dim=1).sqrt()
        noise_norm = (w * noise ** 2).reshape(B, -1).sum(dim=1).sqrt()

    i_x1 = torch.argsort(x1_norm)
    i_noise = torch.argsort(noise_norm)

    paired = noise.clone()
    paired[i_x1] = noise[i_noise]
    return paired


def sample_flow_time(scheduler, batch_size, distribution, uniform_mix=0.0):
    """
    Training-time t ~ ``distribution``; with ``uniform_mix`` > 0 each t is
    replaced by a U(0, 1) draw with that probability (contract C4,
    FlowMatchingScheduler.sample_t(..., uniform_mix=...)). The logit-normal
    default puts little mass near t = 1, where the sampler's endpoint
    readout and last Euler steps act. ``uniform_mix`` = 0 (the default)
    makes exactly the legacy call ``scheduler.sample_t(B, distribution=...)``,
    so the torch RNG stream is unchanged.
    """
    if uniform_mix < 0 or uniform_mix > 1:
        raise ValueError("uniform_mix must lie in [0, 1]")
    if uniform_mix == 0:
        return scheduler.sample_t(batch_size, distribution=distribution)
    return scheduler.sample_t(batch_size, distribution=distribution,
                              uniform_mix=float(uniform_mix))


# ============================================================
# Training loop
# ============================================================

def train(args):
    device = torch.device(args.device)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Dataset
    dataset = HyperelasticDataset(args.data_dir, transform_log=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory and device.type != "mps",
    )
    norm_params = dataset.get_normalization_params()

    # Model
    model = SimpleUNet2D(
        in_channels=4, out_channels=1, time_dim=256, dropout=args.dropout
    ).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    # Flow matching scheduler (holds no state, just a namespace)
    scheduler = FlowMatchingScheduler(device=device)

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # EMA model
    ema_model = SimpleUNet2D(
        in_channels=4, out_channels=1, time_dim=256, dropout=0.0
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_decay = args.ema_decay

    os.makedirs(args.save_dir, exist_ok=True)
    best_loss = float("inf")

    # Grid axes and representation (fallback to the legacy invariant range)
    rep = getattr(dataset, "representation", "invariant")
    I1g = getattr(dataset, "I1_grid", None)
    I2g = getattr(dataset, "I2_grid", None)
    if I1g is None or I2g is None:
        I1g = np.linspace(3.0, 12.0, dataset.grid_size)
        I2g = np.linspace(3.0, 12.0, dataset.grid_size)
    loss_norm = norm_params if args.physics_loss_space == "physical" else None
    if args.lambda_convex > 0 and warn_grid_axis_convexity(I1g, I2g):
        print("[warn] --lambda_convex > 0 on a non-uniform grid: the grid-axis convexity "
              "penalty is taken in the pixel index, not in lambda (objective unchanged)")
    # Grid identity written into every checkpoint (grid_identity.py), as
    # train_flow_remote.py does.
    from grid_identity import grid_record, checkpoint_grid_fields
    grid_gc, grid_fc = checkpoint_grid_fields(grid_record(I1g, I2g, dataset.mask_2d, rep))

    # Pre-compute reference configuration pixel
    ref_i, ref_j = 0, 0
    if args.lambda_ref > 0:
        ref_i, ref_j = reference_pixel(dataset.mask_2d, I1g, I2g, rep)
        print(f"Reference pixel [{rep}]: grid[{ref_i},{ref_j}] = ({I1g[ref_i]:.3f}, {I2g[ref_j]:.3f})")

    # Pre-compute loading paths (grid-sample coords) for the path-based losses.
    path_grids = None
    if args.lambda_path_convex > 0 or args.lambda_stress_mono_l1 > 0:
        path_grids = build_loading_paths(I1g, I2g, rep, K=48).to(device)
        print(f"Loading paths built: {tuple(path_grids.shape)} on {device}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_loss_unmasked = 0.0
        n_batches = 0
        n_samples_seen = 0
        obs_sum = 0.0
        obs_zero = 0
        obs_min = float("inf")
        obs_max = 0.0
        t0 = time.time()

        for batch in loader:
            W_2d, domain_mask, _sample_idx = unpack_batch(batch)
            W_2d = W_2d.to(device)                  # (B, 1, 64, 64), data x_1
            domain_mask = domain_mask.to(device)     # (B, 1, 64, 64)
            B = W_2d.shape[0]

            # Sample sparse observations (with CFG dropout)
            obs_W, obs_mask = sample_sparse_observations(
                W_2d, domain_mask,
                n_obs_range=(3, 15),
                p_uncond=args.p_uncond,
                min_obs_conditional=args.min_obs_conditional,
                X1_grid=I1g, X2_grid=I2g, representation=rep,
            )

            # === FLOW MATCHING TRAINING STEP ===

            # 1. Sample time (--uniform_t_mix 0 = the legacy call)
            t = sample_flow_time(scheduler, B, args.time_distribution,
                                 getattr(args, "uniform_t_mix", 0.0))

            # 2. Sample noise x_0 (optionally OT paired within minibatch)
            x_0 = pair_noise_minibatch_ot(
                W_2d,
                domain_mask=domain_mask,
                enabled=args.use_minibatch_ot,
                mask_aware=args.ot_mask_aware,
            )

            # 3. Interpolate: x_t = (1-t)*x_0 + t*x_1
            t_exp = t[:, None, None, None]
            x_t = (1.0 - t_exp) * x_0 + t_exp * W_2d
            x_t = x_t * domain_mask

            # 4. Target velocity: v = x_1 - x_0
            velocity_target = W_2d - x_0

            # 5. Build model input: [x_t, domain_mask, obs_W, obs_mask]
            model_input = torch.cat([x_t, domain_mask, obs_W, obs_mask], dim=1)

            # 6. Predict velocity
            velocity_pred = model(model_input, t)
            # Mask velocity outside domain (prevents capacity waste)
            velocity_pred = velocity_pred * domain_mask

            # 7. Loss: masked MSE on velocity within admissible domain
            loss_mse = ((velocity_pred - velocity_target) ** 2 * domain_mask).sum() / domain_mask.sum()
            loss_unmasked = ((velocity_pred - velocity_target) ** 2).mean()

            # Auxiliary losses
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
                    velocity_pred, x_t, t, domain_mask, path_grids, norm_params=loss_norm)
            if args.lambda_stress_mono_l1 > 0 and path_grids is not None:
                loss = loss + args.lambda_stress_mono_l1 * compute_path_stress_mono_L1_loss(
                    velocity_pred, x_t, t, domain_mask, path_grids, norm_params=loss_norm)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # EMA update
            with torch.no_grad():
                for p_ema, p_model in zip(
                    ema_model.parameters(), model.parameters()
                ):
                    p_ema.data.mul_(ema_decay).add_(
                        p_model.data, alpha=1 - ema_decay
                    )

            obs_counts = obs_mask.sum(dim=(1, 2, 3))
            obs_sum += obs_counts.sum().item()
            obs_zero += int((obs_counts == 0).sum().item())
            obs_min = min(obs_min, float(obs_counts.min().item()))
            obs_max = max(obs_max, float(obs_counts.max().item()))

            epoch_loss += loss.item()
            epoch_mse += loss_mse.item()
            epoch_loss_unmasked += loss_unmasked.item()
            n_batches += 1
            n_samples_seen += B

        lr_sched.step()
        avg_loss = epoch_loss / n_batches
        avg_mse = epoch_mse / n_batches
        avg_loss_unmasked = epoch_loss_unmasked / n_batches
        elapsed = time.time() - t0
        mean_obs = obs_sum / max(n_samples_seen, 1)
        zero_frac = obs_zero / max(n_samples_seen, 1)

        if epoch % args.log_interval == 0:
            # MaskedMSE is the masked velocity MSE alone; TotalLoss adds the
            # weighted penalties (before 2026-10 'MaskedMSE' showed the total).
            print(
                f"Epoch {epoch:4d}/{args.epochs} | "
                f"MaskedMSE: {avg_mse:.6f} | "
                f"TotalLoss: {avg_loss:.6f} | "
                f"UnmaskedMSE: {avg_loss_unmasked:.6f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"Time: {elapsed:.1f}s"
            )
            if args.log_obs_stats:
                print(
                    f"  Obs stats: mean={mean_obs:.2f}, min={obs_min:.0f}, "
                    f"max={obs_max:.0f}, zero_frac={zero_frac:.3f}"
                )

        # Save checkpoint
        if epoch % args.save_interval == 0 or avg_loss < best_loss:
            if avg_loss < best_loss:
                best_loss = avg_loss
                tag = "best"
            else:
                tag = f"epoch{epoch}"

            checkpoint = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "ema_model_state": ema_model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss": avg_loss,
                "norm_params": norm_params,
                "flow_config": {
                    "type": "rectified_flow",
                    "min_obs_conditional": int(args.min_obs_conditional),
                    "use_minibatch_ot": bool(args.use_minibatch_ot),
                    "ot_mask_aware": bool(args.ot_mask_aware),
                    "use_stress_obs": False,
                    "in_channels": 4,
                    "representation": rep,
                    "physics_loss_space": args.physics_loss_space,
                    "loss_weights": {k: float(getattr(args, k)) for k in (
                        "lambda_smooth", "lambda_stress", "lambda_ref", "lambda_convex",
                        "lambda_path_convex", "lambda_stress_mono_l1")},
                    "time_distribution": args.time_distribution,
                    "uniform_t_mix": float(getattr(args, "uniform_t_mix", 0.0)),
                    "data_dir": str(args.data_dir),
                    "seed": int(args.seed),
                    "grid": grid_fc,
                },
                "grid_config": dict({
                    "grid_size": int(dataset.grid_size),
                    "representation": rep,
                    "x1_range": [float(I1g[0]), float(I1g[-1])],
                    "x2_range": [float(I2g[0]), float(I2g[-1])],
                    "I_max": 12.0 if rep == "invariant" else None,
                }, **grid_gc),
            }
            path = os.path.join(args.save_dir, f"checkpoint_{tag}.pt")
            # temporary file + rename: a full disk or a kill never truncates a checkpoint
            from run_manifest import atomic_torch_save
            atomic_torch_save(checkpoint, path)
            if tag == "best":
                print(f"  -> Saved best model (loss={avg_loss:.6f})")

    print(f"\nTraining complete. Best loss: {best_loss:.6f}")
    return model, ema_model


# ============================================================
# Entry point
# ============================================================



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=("LEGACY single-GPU flow-matching trainer: 4-channel energy-conditioned model "
                     "only (no stress observations, no validation split / checkpoint selection). "
                     "It cannot reproduce the canonical stress-conditioned model; use "
                     "train_flow_remote.py --recipe canonical on 3 GPUs (torchrun --standalone "
                     "--nproc_per_node=3 train_flow_remote.py --recipe canonical --data_dir ... "
                     "--save_dir ... --validation-data-dir ...). --batch_size is per rank: the "
                     "canonical global batch is 64 x 3 = 192; on one GPU --grad_accum_steps 3 "
                     "approximates it (not an exact reproduction).")
    )
    parser.add_argument("--data_dir", type=str, default="./hyperelastic_database")
    parser.add_argument("--save_dir", type=str, default="./flow_checkpoints")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader worker count (set 0 for portability)")
    add_bool_arg(
        parser,
        "pin-memory",
        default=True,
        help_text="Enable DataLoader pinned memory when supported",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema_decay", type=float, default=0.9999,
                        help="EMA decay rate for the teacher model")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--p_uncond", type=float, default=0.1,
                        help="CFG unconditional dropout probability")
    parser.add_argument("--min_obs_conditional", type=int, default=3,
                        help="Minimum observation count for conditional samples")
    add_bool_arg(
        parser,
        "use-minibatch-ot",
        default=True,
        help_text="Enable minibatch OT pairing for x_0 noise",
    )
    add_bool_arg(
        parser,
        "ot-mask-aware",
        default=True,
        help_text="Use admissibility mask when computing OT pairing norms",
    )
    parser.add_argument("--lambda_smooth", type=float, default=0.1,
                        help=("Weight for velocity smoothness regularization "
                              "(0 disables the term; recorded in flow_config)"))
    parser.add_argument("--lambda_stress", type=float, default=0.0,
                        help="Weight for stress (velocity gradient) loss")
    parser.add_argument("--lambda_ref", type=float, default=0.0,
                        help="Weight for reference configuration (I1=3,I2=3) loss")
    parser.add_argument("--lambda_convex", type=float, default=0.0,
                        help=("Weight for tangent-convexity penalty on the "
                              "reconstructed W surface (∂²W/∂λ_k² >= 0)"))
    parser.add_argument("--lambda_path_convex", type=float, default=0.0,
                        help=("Weight for path-directional monotonicity penalty. "
                              "Interpolates the reconstructed W along the three "
                              "canonical loading paths (uniaxial, pure shear, "
                              "equibiaxial) and penalises ∂²W/∂λ² < 0 *along* "
                              "each path — which grid-axis convexity does NOT "
                              "imply because the paths cross the grid diagonally."))
    parser.add_argument("--lambda_stress_mono_l1", type=float, default=0.0,
                        help=("Weight for L1 path-stress monotonicity penalty. "
                              "Same geometric signal as --lambda_path_convex but "
                              "L1 (not L2) — gradient does not collapse on small "
                              "violations, so aggregating many small sign-flips "
                              "produces strong optimisation pressure. Use when "
                              "path_convex at high weight still leaves residual "
                              "sign flips in dP/dλ."))
    parser.add_argument("--time_distribution", type=str, default="logit_normal",
                        choices=["uniform", "logit_normal"],
                        help="Time sampling distribution for flow matching")
    parser.add_argument("--uniform_t_mix", "--uniform-t-mix", dest="uniform_t_mix",
                        type=float, default=0.0,
                        help=("Probability of replacing each training t by a U(0, 1) "
                              "draw (0 = legacy: --time_distribution only)."))
    parser.add_argument("--physics_loss_space", type=str, default="physical",
                        choices=["physical", "normalized"],
                        help=("Evaluate the convexity / path-monotonicity penalties on the "
                              "de-normalised physical W (default) or on the normalised "
                              "log1p field (legacy, reproduces pre-audit training)."))
    add_bool_arg(
        parser,
        "log-obs-stats",
        default=True,
        help_text="Log per-epoch observation-count statistics",
    )
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=50)
    args = parser.parse_args()
    train(args)
