"""
Full verification: reconstruction + stress prediction + 3D energy surfaces.

Generates all figures for README documentation.

Scope: (I1, I2) databases and 4-channel checkpoints (W-pixel conditioning:
x_t, domain mask, observed W, observation mask). Stress-conditioned
(8-channel) or principal-stretch checkpoints and databases are refused at
startup (``check_supported``); for those use the harness
(``experiment_v2.py``, suites S0 / S1 on held-out laws). Family labels come
from the database's metadata (``family_names_from_metadata``).

Usage (on Euler):
    CUDA_VISIBLE_DEVICES=0 python verify_full.py \
        --checkpoint ../artifacts/flow_checkpoints_2000ep/checkpoint_best.pt \
        --db_path ../hyperelastic_database/hyperelastic_db.npz \
        --n_samples 50 --n_steps 20 --seed 42 \
        --output_dir ../artifacts/verification
"""

import argparse, os, json
import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from generate_flow import load_checkpoint
from flow_utils import normalize_W, denormalize_W, infer_representation
from admissibility import filter_admissibility
from mesh_output import build_structured_mesh, ConstitutiveMeshModel
from stress_formulas import mode_invariants, nominal_stress_from_invariants
from validate_treloar import DEGENERATE_MESH_ERRORS


# ===================================================================
# Helpers
# ===================================================================

def check_supported(norm_params, db, db_path):
    """Exit (SystemExit with the reason) unless the checkpoint is a 4-channel
    W-pixel-conditioned model and checkpoint and database are on the
    (I1, I2) grid: the conditioning built here is [mask, W_obs, obs_mask]
    and every stress is evaluated in invariant coordinates."""
    in_ch = int(norm_params.get("in_channels", 4))
    stress_obs = bool(norm_params.get("use_stress_obs", in_ch == 8))
    db_rep = infer_representation(db, os.path.dirname(os.path.abspath(str(db_path))))
    ck_rep = norm_params.get("representation") or db_rep
    problems = []
    if in_ch != 4 or stress_obs:
        problems.append(f"the checkpoint has in_channels={in_ch} (use_stress_obs={stress_obs}); "
                        "verify_full conditions on W pixels (in_channels=4)")
    if ck_rep != "invariant" or db_rep != "invariant":
        problems.append(f"representation: checkpoint {ck_rep!r}, database {db_rep!r}; "
                        "verify_full evaluates stresses in (I1, I2) coordinates only")
    if problems:
        raise SystemExit("verify_full.py: unsupported input: " + "; ".join(problems) + ". "
                         "Use experiment_v2.py (suites S0 / S1, held-out laws) for "
                         "stress-conditioned or principal-stretch models.")
    return {"in_channels": in_ch, "representation": db_rep}


def family_names_from_metadata(db_path, family_ids, db=None):
    """({family id: name}, source) for the ids of db['model_family'].

    Sources, in order: an npz 'family_names' array, metadata.json next to the
    database with 'model_family_names' (a list in id order,
    curate_hyperelastic_db_v2.py) or 'families' ({name: count} in id order,
    curate_treloar_db.py / curate_treloar_principal_db.py). Ids without a
    name are labelled 'family <id>'."""
    names, source = None, None
    if db is not None and "family_names" in getattr(db, "files", ()):
        names, source = [str(x) for x in np.asarray(db["family_names"]).ravel()], "npz family_names"
    else:
        meta_path = os.path.join(os.path.dirname(os.path.abspath(str(db_path))), "metadata.json")
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            if isinstance(meta.get("model_family_names"), list):
                names, source = [str(x) for x in meta["model_family_names"]], meta_path + " (model_family_names)"
            elif isinstance(meta.get("families"), dict):
                names, source = [str(x) for x in meta["families"]], meta_path + " (families)"
    if names is None:
        print("WARNING: no family names in the database metadata; labelling families by id")
        names, source = [], "none (ids)"
    return ({int(i): (names[int(i)] if 0 <= int(i) < len(names) else f"family {int(i)}")
             for i in family_ids}, source)


def sample_sparse_obs(W_2d_norm, mask, n_obs, rng):
    vi, vj = np.where(mask)
    idx = rng.choice(len(vi), size=n_obs, replace=False)
    obs_W = np.zeros((64, 64), dtype=np.float32)
    obs_mask = np.zeros((64, 64), dtype=np.float32)
    for k in idx:
        obs_W[vi[k], vj[k]] = W_2d_norm[vi[k], vj[k]]
        obs_mask[vi[k], vj[k]] = 1.0
    return obs_W, obs_mask


def generate_conditioned(model, scheduler, obs_W, obs_mask, domain_mask, n_samples, n_steps, device):
    B = n_samples
    dm = torch.tensor(domain_mask, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0).expand(B,1,64,64)
    ow = torch.tensor(obs_W, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0).expand(B,1,64,64)
    om = torch.tensor(obs_mask, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0).expand(B,1,64,64)
    cond = torch.cat([dm, ow, om], dim=1)
    W_gen = scheduler.conditioned_sample(
        model, (B,1,64,64), cond, ow, om, dm,
        n_steps=n_steps, method='midpoint', projection_mode='relaxed',
        projection_alpha_min=0.3, projection_alpha_max=1.0, final_hard_obs=True)
    return W_gen.cpu().numpy()


def denorm_batch(W_gen_norm, norm_params, mask):
    out = []
    for s in range(W_gen_norm.shape[0]):
        w = W_gen_norm[s, 0].copy()
        w = w * (norm_params["w_std"] + 1e-8) + norm_params["w_mean"]
        if norm_params.get("transform_log", False):
            w = np.expm1(w)
        out.append(w)
    return np.array(out)


def compute_E_W(W_gen_2d, W_true_2d, mask):
    scale = max(np.abs(W_true_2d[mask]).max(), 1e-8)
    return float(np.mean(np.abs(W_gen_2d[mask] - W_true_2d[mask])) / scale)


def compute_stress_from_mesh(W_2d, I1_2d, I2_2d, mask, lam_test, mode='uniaxial',
                             triangulation=None):
    """Compute nominal stress at test stretches from a W grid via mesh interpolation.

    Only evaluates at query points that fall INSIDE the mesh triangulation.
    Points outside the mesh hull are set to NaN to avoid spurious boundary
    extrapolation artifacts (the admissible grid starts at I1=I2~3.14, so
    small stretches near lambda=1 fall outside).

    ``triangulation``: None (process default, 'grid_bs'), 'grid_bs' or
    'delaunay' (legacy, bitwise the previous numbers); passed to
    ConstitutiveMeshModel, whose triangulation also answers the in-hull test.

    Only a degenerate admissible region (validate_treloar.DEGENERATE_MESH_ERRORS)
    gives an all-NaN curve; any other exception propagates.
    """
    try:
        verts, faces = build_structured_mesh(I1_2d, I2_2d, W_2d, mask)
        cmm = ConstitutiveMeshModel(verts, faces, mu0=1.0, triangulation=triangulation)
    except DEGENERATE_MESH_ERRORS:
        return np.full(len(lam_test), np.nan)

    # Inside/outside test on the model's own triangulation of verts[:, :2]
    # (for 'delaunay' the Delaunay(verts[:, :2]) this function built before)
    tri = cmm.tri

    P = np.full(len(lam_test), np.nan)
    for k, lam in enumerate(lam_test):
        I1, I2 = mode_invariants(mode, lam)

        # Skip points outside the mesh hull to avoid extrapolation artifacts
        if tri.find_simplex(np.array([[I1, I2]]))[0] < 0:
            continue

        _, dW1, dW2 = cmm.query(I1, I2)
        # P = 2 (λ − ...) (∂W/∂I_1 + k ∂W/∂I_2), k = 1/λ, 1, λ² per mode
        P[k] = nominal_stress_from_invariants(dW1, dW2, lam, mode)
    return P


# ===================================================================
# Main experiment
# ===================================================================

def build_corrector_targets(W_true_2d, I1_2d, I2_2d, mask, lam_test):
    """
    Build the Option C stress-fit targets for a single ground-truth family.

    Uses the ground-truth W surface's mesh-stress at 20 in-grid λ values
    per mode (disjoint from ``lam_test``) as the target. This avoids
    train-on-test circularity because the corrector's training-λ set is
    distinct from the E_P evaluation-λ set.

    Returns a ``treloar_data``-style dict keyed by mode, suitable for
    passing directly to ``apply_inference_corrector``.
    """
    from grid_triangulation import triangulate
    # Build triangulation to filter in-grid λ values per mode (hull membership:
    # affine-invariant, the same for every rule up to round-off)
    I1_flat = I1_2d[mask].flatten()
    I2_flat = I2_2d[mask].flatten()
    try:
        tri = triangulate(np.column_stack([I1_flat, I2_flat]))
    except DEGENERATE_MESH_ERRORS:
        return None

    # Candidate λ values: a denser grid, minus the E_P test values
    candidates = np.linspace(1.05, 3.0, 40)
    test_set = set(round(float(x), 4) for x in lam_test)
    candidates = np.array([x for x in candidates
                           if round(float(x), 4) not in test_set])

    out = {}
    for mode in ("uniaxial", "pure_shear", "equibiaxial"):
        # Filter to in-grid (I_1, I_2) by triangulation membership
        in_grid = []
        for lam in candidates:
            I1, I2 = mode_invariants(mode, lam)
            if tri.find_simplex([[I1, I2]])[0] >= 0:
                in_grid.append(lam)
        in_grid = np.asarray(in_grid, dtype=np.float64)
        if len(in_grid) == 0:
            out[mode] = {"stretch": np.array([], dtype=np.float32),
                         "stress":  np.array([], dtype=np.float32)}
            continue
        # Ground-truth P at these λ values via the same mesh-stress pipeline
        # that verify_full.py uses for E_P evaluation.
        P_target = compute_stress_from_mesh(W_true_2d, I1_2d, I2_2d, mask,
                                            in_grid, mode=mode)
        ok = np.isfinite(P_target)
        out[mode] = {"stretch": in_grid[ok].astype(np.float32),
                     "stress":  P_target[ok].astype(np.float32)}
    return out


def apply_corrector_to_batch(W_batch, L1ax, L3ax, mask, corrector_targets,
                             n_iters, lambda_anchor,
                             lambda_stress_uni, lambda_stress_ps,
                             lambda_stress_eq, device, convention="path", backend="bilinear"):
    """
    Apply the invariant-rep Option C corrector to a batch of W̃ surfaces.

    W_batch : (N, 64, 64) numpy (physical W, not normalised).
    convention : nominal-stress convention forwarded to the corrector
        (only matters for the principal-stretch representation).
    Returns: (N, 64, 64) numpy of corrected W̃.
    """
    from inference_corrector import apply_inference_corrector
    if corrector_targets is None or all(
            len(d["stretch"]) == 0 for d in corrector_targets.values()):
        return W_batch  # nothing to correct against
    W_out, _info = apply_inference_corrector(
        W_all_in=W_batch,
        L1ax=L1ax, L3ax=L3ax,
        mask=mask,
        treloar_data=corrector_targets,
        n_iters=n_iters,
        lambda_anchor=lambda_anchor,
        lambda_iso_eq=0.0,                 # not used in invariant mode
        lambda_stress_uni=lambda_stress_uni,
        lambda_stress_ps=lambda_stress_ps,
        lambda_stress_eq=lambda_stress_eq,
        enforce_W1=True,
        device=device,
        verbose=False,
        representation="invariant",
        convention=convention,
        backend=backend, mesh_log_coords=False,
    )
    return W_out


def run(args):
    device = args.device
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading checkpoint: {args.checkpoint}")
    print(f"Corrector: {'ON' if getattr(args, 'corrector', False) else 'OFF'}")
    model, scheduler, np_ = load_checkpoint(args.checkpoint, device=device)

    print(f"Loading database: {args.db_path}")
    db = np.load(args.db_path)
    check_supported(np_, db, args.db_path)
    W_all = db["W_normalized"]; mu0_all = db["mu0"]; families = db["model_family"]
    fam_ids = [int(f) for f in np.unique(families)]
    family_names, names_source = family_names_from_metadata(args.db_path, fam_ids, db)
    print(f"Families ({len(fam_ids)}; names from {names_source}): "
          + ", ".join(f"{i}={family_names[i]}" for i in fam_ids))
    mask = db["admissibility_mask"]; I1_2d = db["I1_2d"]; I2_2d = db["I2_2d"]
    I1_flat = db["I1_flat"]; I2_flat = db["I2_flat"]
    I1_grid = db["I1_grid"]; I2_grid = db["I2_grid"]

    K_values = [5, 10, 15, 500]
    lam_test = np.array([1.05, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0, 2.5, 3.0])
    results = []
    family_data = {}  # store for plotting

    for fam_id in fam_ids:
        fam_name = family_names[fam_id]
        fam_indices = np.where(families == fam_id)[0]
        mu0_fam = mu0_all[fam_indices]
        median_idx = fam_indices[np.argmin(np.abs(mu0_fam - np.median(mu0_fam)))]
        W_flat = W_all[median_idx]; mu0 = float(mu0_all[median_idx])

        W_true_2d = np.zeros((64, 64)); W_true_2d[mask] = W_flat
        W_norm_flat = np.log1p(W_flat) if np_["transform_log"] else W_flat.copy()
        W_norm_flat = (W_norm_flat - np_["w_mean"]) / (np_["w_std"] + 1e-8)
        W_2d_norm = np.zeros((64, 64)); W_2d_norm[mask] = W_norm_flat

        # Ground truth stress
        P_true = compute_stress_from_mesh(W_true_2d, I1_2d, I2_2d, mask, lam_test)

        print(f"\n{'='*60}")
        print(f"Family {fam_id}: {fam_name} (sample #{median_idx}, mu0={mu0:.4f})")

        family_data[fam_id] = {"name": fam_name, "W_true": W_true_2d, "P_true": P_true,
                                "lam_test": lam_test, "mu0": mu0}

        # Pre-compute the corrector's per-mode stress-fit targets once per
        # family (shared across K values). Uses the family's ground-truth W
        # at 20 in-grid λ values per mode, disjoint from lam_test.
        corrector_targets = None
        if getattr(args, "corrector", False):
            corrector_targets = build_corrector_targets(
                W_true_2d, I1_2d, I2_2d, mask, lam_test)
            ntgt = {m: len(v["stretch"]) for m, v in corrector_targets.items()}
            print(f"  Corrector targets per mode: {ntgt}")

        for K in K_values:
            obs_W, obs_mask_2d = sample_sparse_obs(W_2d_norm, mask, K, rng)
            dm_float = mask.astype(np.float32)

            torch.manual_seed(args.seed + fam_id * 100 + K)
            with torch.no_grad():
                W_gen_norm = generate_conditioned(
                    model, scheduler, obs_W, obs_mask_2d, dm_float,
                    args.n_samples, args.n_steps, device)
            W_gen_phys = denorm_batch(W_gen_norm, np_, mask)

            # Option C corrector (inference-time L-BFGS refinement).
            if corrector_targets is not None:
                W_gen_phys = apply_corrector_to_batch(
                    W_gen_phys, I1_grid, I2_grid, mask, corrector_targets,
                    n_iters=args.corrector_iters,
                    lambda_anchor=args.corrector_anchor,
                    lambda_stress_uni=args.corrector_stress_uni,
                    lambda_stress_ps=args.corrector_stress_ps,
                    lambda_stress_eq=args.corrector_stress_eq,
                    device=device,
                    convention="path",
                    backend=args.corrector_backend,
                )

            W_mean = W_gen_phys.mean(axis=0)
            E_W = compute_E_W(W_mean, W_true_2d, mask)

            # Stress from ensemble mean
            P_gen = compute_stress_from_mesh(W_mean, I1_2d, I2_2d, mask, lam_test)
            # Only compare at points where BOTH ground truth and generated are valid (inside mesh)
            valid_P = np.isfinite(P_true) & np.isfinite(P_gen)
            P_scale = max(np.abs(P_true[valid_P]).max(), 1e-8) if np.any(valid_P) else 1.0
            interp_valid = valid_P & (lam_test <= 2.5)
            E_P_interp = float(np.max(np.abs(P_gen[interp_valid] - P_true[interp_valid])) / P_scale) if np.any(interp_valid) else float('nan')
            E_P_all = float(np.max(np.abs(P_gen[valid_P] - P_true[valid_P])) / P_scale) if np.any(valid_P) else float('nan')

            print(f"  K={K}: E_W={E_W:.4f}, E_P_interp={E_P_interp:.4f}, E_P_all={E_P_all:.4f}")

            r = {"family": fam_name, "family_id": fam_id, "K": K,
                 "E_W": E_W, "E_P_interp": E_P_interp, "E_P_all": E_P_all,
                 "sample_idx": int(median_idx), "mu0": mu0}
            results.append(r)

            if K in (10, 500):
                family_data[fam_id][f"K{K}"] = {
                    "W_mean": W_mean, "W_gen_all": W_gen_phys,
                    "P_gen": P_gen, "obs_mask": obs_mask_2d, "E_W": E_W,
                }

    # ── Save JSON ─────────────────────────────────────────────
    with open(os.path.join(args.output_dir, "verification_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    # ── Plot everything ───────────────────────────────────────
    print("\nGenerating figures...")
    _plot_summary_EW(results, args.output_dir)
    _plot_summary_EP(results, args.output_dir)
    _plot_per_family_2d(family_data, mask, I1_2d, I2_2d, I1_grid, I2_grid, args.output_dir)
    _plot_stress_curves(family_data, args.output_dir)
    _plot_3d_surfaces(family_data, mask, I1_2d, I2_2d, I1_grid, I2_grid, args.output_dir)

    # ── Print summary ─────────────────────────────────────────
    print(f"\n{'='*90}")
    print("SUMMARY TABLE")
    print(f"{'='*90}")
    hdr = f"{'Family':<18} {'K':>3} {'E_W':>8} {'E_P_int':>8} {'E_P_all':>8}"
    print(hdr); print("-" * len(hdr))
    for r in results:
        ep_i = f"{r['E_P_interp']:.4f}" if not np.isnan(r['E_P_interp']) else "   n/a"
        ep_a = f"{r['E_P_all']:.4f}" if not np.isnan(r['E_P_all']) else "   n/a"
        print(f"{r['family']:<18} {r['K']:>3} {r['E_W']:>8.4f} {ep_i:>8} {ep_a:>8}")

    print(f"\nAll figures saved to: {args.output_dir}")


# ===================================================================
# Plotting functions
# ===================================================================

def _plot_summary_EW(results, out_dir):
    fig, ax = plt.subplots(figsize=(14, 6))
    K_values = sorted(set(r["K"] for r in results))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    n_K = len(K_values); bar_w = 0.8 / n_K
    fams = list(dict.fromkeys(r["family"] for r in results))
    for ki, K in enumerate(K_values):
        vals = [next((r["E_W"] for r in results if r["family"]==f and r["K"]==K), 0) for f in fams]
        vals = [v if not np.isnan(v) else 0 for v in vals]
        x = np.arange(len(fams)) + ki * bar_w
        bars = ax.bar(x, vals, bar_w, label=f"K={K}", color=colors[ki], alpha=0.85, edgecolor='white')
        for i, v in enumerate(vals):
            if v > 0: ax.text(x[i], v + 0.02, f"{v:.3f}", ha='center', va='bottom', fontsize=6)
    ax.set_xticks(np.arange(len(fams)) + bar_w * (n_K-1)/2); ax.set_xticklabels(fams, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel("E_W (normalized abs error)", fontsize=12)
    ax.set_title("Reconstruction Error (E_W) by Model Family", fontsize=13, fontweight='bold')
    ax.legend(title="Observations"); ax.grid(axis='y', alpha=0.3); ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "summary_E_W.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(); print("  Saved summary_E_W.png")


def _plot_summary_EP(results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(20, 6))
    K_values = sorted(set(r["K"] for r in results))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    n_K = len(K_values); bar_w = 0.8 / n_K
    fams = list(dict.fromkeys(r["family"] for r in results))

    for ax_idx, (metric, title) in enumerate([
        ("E_P_interp", "Stress Prediction Error — Interpolation (lam <= 2.5)"),
        ("E_P_all", "Stress Prediction Error — Full Range"),
    ]):
        ax = axes[ax_idx]
        for ki, K in enumerate(K_values):
            vals = []
            for f in fams:
                match = [r for r in results if r["family"]==f and r["K"]==K]
                v = match[0][metric] if match else 0
                vals.append(v if not np.isnan(v) else 0)
            x = np.arange(len(fams)) + ki * bar_w
            ax.bar(x, vals, bar_w, label=f"K={K}", color=colors[ki], alpha=0.85, edgecolor='white')
            for i, v in enumerate(vals):
                if v > 0.001: ax.text(x[i], v + 0.005, f"{v:.3f}", ha='center', va='bottom', fontsize=6)
        ax.set_xticks(np.arange(len(fams)) + bar_w); ax.set_xticklabels(fams, rotation=30, ha='right', fontsize=9)
        ax.set_ylabel("E_P (max relative error)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(title="Observations", fontsize=9); ax.grid(axis='y', alpha=0.3); ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "summary_E_P.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(); print("  Saved summary_E_P.png")


def _plot_per_family_2d(fdata, mask, I1_2d, I2_2d, I1_grid, I2_grid, out_dir):
    for fam_id in fdata:
        d = fdata[fam_id]
        W_true = d["W_true"]
        W_t = np.where(mask, W_true, np.nan)
        vmin, vmax = np.nanmin(W_t), np.nanmax(W_t)

        # Plot both K=10 and K=500 (2 rows × 4 cols)
        k_keys = [k for k in ("K10", "K500") if k in d]
        if not k_keys:
            continue
        n_rows = len(k_keys)
        fig, axes = plt.subplots(n_rows, 4, figsize=(20, 4.5 * n_rows))
        if n_rows == 1:
            axes = axes[np.newaxis, :]

        for row, kk in enumerate(k_keys):
            dd = d[kk]
            W_mean = dd["W_mean"]; W_gen_all = dd["W_gen_all"]; obs_mask = dd["obs_mask"]
            W_m = np.where(mask, W_mean, np.nan)
            err = np.where(mask, np.abs(W_mean - W_true), np.nan)
            std = np.where(mask, W_gen_all.std(axis=0), np.nan)
            obs_i, obs_j = np.where(obs_mask > 0.5)
            E_W = dd["E_W"]
            K_val = int(kk[1:])

            for col, (data, title, cmap) in enumerate([
                (W_t, "Ground Truth", 'viridis'),
                (W_m, f"Recon K={K_val} (mean)", 'viridis'),
                (err, f"|Error| (E_W={E_W:.4f})", 'hot'),
                (std, f"Ensemble Std (n={len(W_gen_all)})", 'plasma'),
            ]):
                ax = axes[row, col]
                kw = dict(vmin=vmin, vmax=vmax) if cmap == 'viridis' else {}
                im = ax.imshow(data, origin='lower', aspect='equal', extent=[3,12,3,12], cmap=cmap, **kw)
                # Only show obs markers for K <= 50 (too cluttered for K=500)
                if K_val <= 50:
                    ax.scatter([I2_grid[j] for j in obs_j], [I1_grid[i] for i in obs_i],
                               c='red', s=30, marker='x', linewidths=1.5, zorder=5)
                ax.set_title(title, fontsize=10, fontweight='bold'); ax.set_xlabel("I2")
                if col == 0: ax.set_ylabel(f"K={K_val}\nI1", fontsize=10)
                div = make_axes_locatable(ax); cax = div.append_axes("right", size="5%", pad=0.05)
                plt.colorbar(im, cax=cax)

        fig.suptitle(f"{d['name']}", fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        fname = f"family_{fam_id}_{d['name'].lower().replace('-','_').replace(' ','_')}.png"
        plt.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    print("  Saved per-family 2D comparison figures")


def _plot_stress_curves(fdata, out_dir):
    """Plot stress-stretch curves: ground truth vs K=10 vs K=500 for every family."""
    n_rows = max(1, int(np.ceil(len(fdata) / 4)))
    fig, axes = plt.subplots(n_rows, 4, figsize=(22, 5 * n_rows))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes[len(fdata):]:
        ax.set_visible(False)

    for ax_i, fam_id in enumerate(fdata):
        d = fdata[fam_id]; ax = axes[ax_i]
        lam = d["lam_test"]; P_true = d["P_true"]
        valid_true = np.isfinite(P_true)
        ax.plot(lam[valid_true], P_true[valid_true], 'k-o', linewidth=2.5, markersize=4,
                label='Ground Truth', zorder=5)

        ep_parts = []
        for kk, color, style, marker in [("K10", "red", "--", "s"), ("K500", "blue", "-.", "^")]:
            if kk not in d: continue
            P_gen = d[kk]["P_gen"]; K_val = int(kk[1:])
            valid_both = valid_true & np.isfinite(P_gen)
            ax.plot(lam[valid_both], P_gen[valid_both], color=color, linestyle=style,
                    marker=marker, linewidth=2, markersize=4,
                    label=f'K={K_val}', zorder=4)
            if kk == "K10":
                ax.fill_between(lam[valid_both], P_true[valid_both], P_gen[valid_both],
                               alpha=0.10, color='red')
            P_scale = max(np.abs(P_true[valid_both]).max(), 1e-8) if np.any(valid_both) else 1.0
            E_P = float(np.max(np.abs(P_gen[valid_both] - P_true[valid_both])) / P_scale) if np.any(valid_both) else float('nan')
            if not np.isnan(E_P):
                ep_parts.append(f"K{K_val}:{E_P:.3f}")

        ep_str = ", ".join(ep_parts) if ep_parts else "no data"
        ax.axvline(x=2.5, color='gray', linestyle=':', alpha=0.5, label='Extrap. boundary')
        ax.set_xlabel("Stretch ratio (lambda)", fontsize=10)
        ax.set_ylabel("Nominal stress P", fontsize=10)
        ax.set_title(f"{d['name']}\n(E_P: {ep_str})", fontsize=10, fontweight='bold')
        ax.legend(fontsize=7, loc='upper left')
        ax.grid(True, alpha=0.3)

    fig.suptitle("Uniaxial Stress Prediction: Ground Truth vs Flow Matching Reconstruction (K=10 obs)",
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "stress_curves.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(); print("  Saved stress_curves.png")


def _plot_3d_surfaces(fdata, mask, I1_2d, I2_2d, I1_grid, I2_grid, out_dir):
    """Plot 3D energy surfaces: ground truth vs K=10 vs K=500 for every family."""
    n_fam = len(fdata)
    fig = plt.figure(figsize=(36, 3 * n_fam))
    I1_plot = np.where(mask, I1_2d, np.nan); I2_plot = np.where(mask, I2_2d, np.nan)

    for row, fam_id in enumerate(fdata):
        d = fdata[fam_id]
        W_true = np.where(mask, d["W_true"], np.nan)

        panels = [("Ground Truth", W_true, None)]
        for kk in ("K10", "K500"):
            if kk in d:
                K_val = int(kk[1:])
                E_W = d[kk]["E_W"]
                W_gen = np.where(mask, d[kk]["W_mean"], np.nan)
                panels.append((f"K={K_val} (E_W={E_W:.3f})", W_gen, d[kk].get("obs_mask")))

        n_cols = len(panels)
        for col, (subtitle, W_plot, obs_mask_col) in enumerate(panels):
            ax = fig.add_subplot(n_fam, n_cols, row * n_cols + col + 1, projection='3d')
            # Use same z-limits as ground truth for fair comparison
            zmin = np.nanmin(W_true); zmax = np.nanmax(W_true)
            ax.plot_surface(I1_plot, I2_plot, W_plot, cmap=cm.viridis, alpha=0.85,
                           linewidth=0, antialiased=True, rstride=1, cstride=1)
            ax.set_zlim(zmin, zmax * 1.1)
            if obs_mask_col is not None and obs_mask_col.sum() <= 50:
                oi, oj = np.where(obs_mask_col > 0.5)
                ax.scatter([I1_grid[i] for i in oi], [I2_grid[j] for j in oj],
                           [d["W_true"][oi[k], oj[k]] for k in range(len(oi))],
                           c='red', s=25, marker='o', zorder=10, depthshade=False)
            ax.set_xlabel("I1", fontsize=7, labelpad=1); ax.set_ylabel("I2", fontsize=7, labelpad=1)
            ax.set_zlabel("W/mu0", fontsize=7, labelpad=1)
            ax.set_title(f"{d['name']}\n({subtitle})", fontsize=9, fontweight='bold', pad=0)
            ax.view_init(elev=25, azim=-55); ax.tick_params(labelsize=5)

    fig.suptitle("Energy Functional W(I1, I2) — Ground Truth vs K=10 vs K=500 Reconstruction",
                 fontsize=14, fontweight='bold', y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(os.path.join(out_dir, "energy_3d_comparison.png"), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(); print("  Saved energy_3d_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--db_path", required=True)
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", default="../artifacts/verification")
    parser.add_argument("--corrector", action="store_true",
                        help="Apply the Option C L-BFGS gradient corrector "
                             "(invariant-rep variant) to the per-sample W̃ "
                             "ensemble before computing E_P / E_W. Uses the "
                             "ground-truth family W's mesh-stress at 20 "
                             "in-grid λ values per mode (disjoint from the "
                             "9 E_P test values) as the stress-fit target.")
    parser.add_argument("--corrector_iters", type=int, default=5)
    parser.add_argument("--corrector_backend", choices=("bilinear", "mesh"), default="bilinear")
    parser.add_argument("--corrector_anchor", type=float, default=1.0)
    parser.add_argument("--corrector_stress_uni", type=float, default=1.0)
    parser.add_argument("--corrector_stress_ps", type=float, default=1.0)
    parser.add_argument("--corrector_stress_eq", type=float, default=5.0)
    parser.add_argument("--mesh_triangulation", choices=("grid_bs", "delaunay"), default=None,
                        help="Triangulation of the (I1, I2) constitutive meshes: grid_bs (ties "
                             "decided by a fixed shear) or delaunay (legacy qhull choice). Default: "
                             "the process default, grid_bs unless $FLOW_MESH_TRIANGULATION names "
                             "another rule.")
    _args = parser.parse_args()
    import grid_triangulation
    grid_triangulation.set_default_rule(_args.mesh_triangulation)
    run(_args)
