"""
Option C — Inference-time gradient corrector for the predicted W̃ ensemble.

Treats the post-ODE W̃ surface as the initial guess to a small PINN-style
optimisation problem. Optimisation variables: the per-sample W̃ surface
itself (no network gradients). Loss = physics constraints (path-stress
match against Treloar + isotropy on the equibiaxial ray) + anchor
(stay close to the U-Net's prediction).

Designed per the Phase 2 follow-on review (2026-04-23):

  1. Use **L-BFGS with strong-Wolfe line search** (not Adam).
     L-BFGS is the right choice for a deterministic full-batch
     optimisation on a smooth surface with exact analytical
     gradients via autograd.

  2. Add a **Tikhonov anchor loss** ``γ · ‖ W̃ − W̃_unet ‖²`` so the
     corrector acts as a local perturbation rather than freely
     reshaping the surface. Without this the optimiser will exploit
     the 4022 unconstrained pixels to satisfy the ~30 conditioning
     points and introduce ripples elsewhere.

  3. **Re-anchor W(1, 1) = 0** after each closure call. Hyperelastic
     reference state has zero strain energy. Without this, the stress
     loss can "cheat" by applying a constant vertical shift to W̃
     (which is gauge-equivalent for stress).

  4. **Smoothstep taper** on the equibiaxial stress weight,
     β_eq(λ) = smoothstep(λ; 1.5, 2.2). A hard cutoff at λ = 2 would
     introduce a C⁰ jump in W̃ → discontinuous stress at the seam.

The default bilinear backend preserves the original grid-sample finite
differences. Its lookups map a physical stretch to a pixel through the
fractional index of the actual grid axes (:mod:`grid_coords`, ``grid_map``),
so they are exact on graded grids too; on a uniform axis (the shipped grid)
the arithmetic is the legacy linear map, bitwise, and ``grid_map='linear'``
restores that map on any grid. The optional mesh backend uses the same
recovered gradients as the reporting/MPM mesh, with physical or log query coordinates. Both backends
are differentiable with respect to the energy values.

Two non-iterative backends sit beside them:

  * ``backend='none'`` returns the input unchanged (with the usual info dict),
    so pipelines can switch the corrector off without a separate code path.
  * ``backend='mesh_ls'`` solves a quadratic corrector problem EXACTLY
    (one sparse LU, all members as right-hand sides) instead of taking five
    L-BFGS iterations (found net-negative on held-out points by the
    2026-09-25 review). Every term is linear in W: stresses and the isotropy
    derivative come from :class:`mesh_stress_operator.MeshStressOperator`
    (log-stretch mesh by default, the coordinates every reported number
    uses), and the Tikhonov anchor is complemented by a graph-Laplacian
    penalty on the correction so it is smooth rather than a sum of spikes at
    the conditioning points (see :func:`_mesh_ls_correct`).

Public entry point: :func:`apply_inference_corrector`.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu

from stress_formulas import (
    mode_stretches, mode_invariants,
    nominal_stress_from_reduced, nominal_stress_from_invariants,
    reference_pixel,
)
from grid_coords import GRID_MAPS, to_normalised_torch


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _to_normalised(coord: torch.Tensor, axis_min: float, axis_max: float) -> torch.Tensor:
    """Legacy linear map from physical coord to grid_sample's [-1, 1] (exact
    on a uniform axis only; kept for ``grid_map='linear'`` and importers)."""
    return 2.0 * (coord - axis_min) / (axis_max - axis_min) - 1.0


def _axis_to_normalised(coord: torch.Tensor, axis, grid_map: str = "auto") -> torch.Tensor:
    """grid_sample coordinate (align_corners=True) of a physical ``coord`` on
    ``axis`` through :func:`grid_coords.to_normalised_torch`: the fractional
    index of the actual axis nodes, or the legacy linear map on a uniform axis
    ('auto', bitwise the old arithmetic) or on any axis ('linear')."""
    return to_normalised_torch(axis, coord, align_corners=True, grid_map=grid_map)


def query_W_at_points(
    W_2d: torch.Tensor,
    l1_pts: torch.Tensor,
    l3_pts: torch.Tensor,
    L1ax: np.ndarray,
    L3ax: np.ndarray,
    grid_map: str = "auto",
) -> torch.Tensor:
    """
    Bilinear sample W̃(l1_pts, l3_pts) for a batch of W̃ surfaces.

    W_2d: (B, 1, H, W). axis 2 = λ_1, axis 3 = λ_3.
    l1_pts, l3_pts: (K,) torch tensors of query coords (broadcastable).
    L1ax, L3ax: the grid axes (node coordinates, not just their end points).
    grid_map: 'auto' (default; fractional-index map on a non-uniform axis,
      the legacy linear map on a uniform one, bitwise), 'index' (fractional
      index everywhere) or 'linear' (legacy: linear map from the axis end
      points on any axis, wrong on graded grids). See :mod:`grid_coords`.
    Returns (B, K), autograd-friendly (gradients flow back to W_2d).
    """
    l1_norm = _axis_to_normalised(l1_pts, L1ax, grid_map)
    l3_norm = _axis_to_normalised(l3_pts, L3ax, grid_map)
    # grid_sample expects (B, H_out, W_out, 2) with last dim (x, y) where
    # x → axis 3 (λ_3), y → axis 2 (λ_1).
    grid = torch.stack([l3_norm, l1_norm], dim=-1)  # (K, 2)
    grid = grid.view(1, 1, -1, 2).expand(W_2d.shape[0], -1, -1, -1)
    out = torch.nn.functional.grid_sample(
        W_2d, grid, mode="bilinear", padding_mode="border", align_corners=True,
    )
    return out.squeeze(1).squeeze(1)  # (B, K)


def evaluate_path_stress_torch(
    W_2d: torch.Tensor,
    lams: torch.Tensor,
    L1ax: np.ndarray,
    L3ax: np.ndarray,
    mode: str,
    delta: float = 0.005,
    representation: str = "principal_stretch",
    convention: str = "path",
    grid_map: str = "auto",
) -> torch.Tensor:
    """
    Compute nominal path-stress P(λ_i) along a Treloar mode for a batch
    of W̃ surfaces. Autograd-friendly; uses central-difference partial
    derivatives via grid_sample lookups, then the per-mode chain rule
    from :mod:`stress_formulas` (the single source of truth shared with
    validate_treloar.py, verify_full.py and the MPM adapters).

    mode: 'uniaxial' | 'pure_shear' | 'equibiaxial'
    representation:
      'principal_stretch' → W̃(λ_1, λ_3), axis 2 = λ_1, axis 3 = λ_3
      'invariant'         → W̃(I_1, I_2),  axis 2 = I_1, axis 3 = I_2
      (L1ax / L3ax then hold the I_1 / I_2 axis arrays respectively.)
    convention (principal_stretch only; see ``stress_formulas.nominal_stress_coeffs``):
      'path' (canonical, alias 'adapter'): derivative of W̃ along the path,
        uniaxial   λ_3 = λ⁻½ : P = ∂W/∂λ_1 − ½ λ^(-3/2) ∂W/∂λ_3
        pure_shear λ_3 = λ⁻¹ : P = ∂W/∂λ_1 − λ^(-2)    ∂W/∂λ_3
        equibiax.  λ_3 = λ⁻² : P = ½ ∂W/∂λ_1 − λ^(-3)  ∂W/∂λ_3
      'principal_diff' (legacy): P = (λ_1 ∂W/∂λ_1 − λ_3 ∂W/∂λ_3) / λ_1
        for every mode. Identical to 'path' on an exactly isotropic surface.
    invariant (``stress_formulas.nominal_stress_from_invariants``):
        uniaxial   : P = 2 (λ − λ⁻²) · (∂W/∂I_1 + ∂W/∂I_2 / λ)
        pure_shear : P = 2 (λ − λ⁻³) · (∂W/∂I_1 + ∂W/∂I_2)
        equibiax.  : P = 2 (λ − λ⁻⁵) · (∂W/∂I_1 + λ² · ∂W/∂I_2)
    grid_map: physical → pixel map of the lookups (:func:`query_W_at_points`);
      'auto' (default) is exact on uniform and graded axes and bitwise the
      legacy map on uniform ones; 'index' is the fractional index on every
      axis; 'linear' reproduces the pre-2026-09-25 linear map on any grid.
    """
    if representation == "principal_stretch":
        l1, _, l3 = mode_stretches(mode, lams)

        Wp1 = query_W_at_points(W_2d, l1 + delta, l3, L1ax, L3ax, grid_map)
        Wm1 = query_W_at_points(W_2d, l1 - delta, l3, L1ax, L3ax, grid_map)
        Wp3 = query_W_at_points(W_2d, l1, l3 + delta, L1ax, L3ax, grid_map)
        Wm3 = query_W_at_points(W_2d, l1, l3 - delta, L1ax, L3ax, grid_map)

        dW_dl1 = (Wp1 - Wm1) / (2.0 * delta)
        dW_dl3 = (Wp3 - Wm3) / (2.0 * delta)
        return nominal_stress_from_reduced(dW_dl1, dW_dl3, lams, mode, convention)

    elif representation == "invariant":
        I1, I2 = mode_invariants(mode, lams)

        # Central differences on W w.r.t. I_1 and I_2 (axis 2 = I_1, axis 3 = I_2)
        WpI1 = query_W_at_points(W_2d, I1 + delta, I2, L1ax, L3ax, grid_map)
        WmI1 = query_W_at_points(W_2d, I1 - delta, I2, L1ax, L3ax, grid_map)
        WpI2 = query_W_at_points(W_2d, I1, I2 + delta, L1ax, L3ax, grid_map)
        WmI2 = query_W_at_points(W_2d, I1, I2 - delta, L1ax, L3ax, grid_map)

        dW_dI1 = (WpI1 - WmI1) / (2.0 * delta)
        dW_dI2 = (WpI2 - WmI2) / (2.0 * delta)
        return nominal_stress_from_invariants(dW_dI1, dW_dI2, lams, mode)

    else:
        raise ValueError(
            f"Unknown representation: {representation!r}. "
            "Must be 'principal_stretch' or 'invariant'.")


def smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """C¹-smooth ramp 0 → 1 over [lo, hi].  3t² − 2t³, clamped."""
    t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


_MODES = ("uniaxial", "pure_shear", "equibiaxial")


def admissible_graph_laplacian(mask, laplacian="index", X1ax=None, X2ax=None):
    """Graph Laplacian L = Deg − Adj on the admissible pixels (``W[mask]`` order).

    Nodes are the admissible pixels; edges join 4-neighbours that are both
    admissible, so boundary pixels have fewer neighbours (natural boundary).
    ``laplacian='index'`` uses unit edge weights (unit grid spacing);
    ``'log'`` weights each edge by 1/d², d its length in (ln x1, ln x2),
    rescaled so the median weight is 1 (requires positive axes).
    """
    mask = np.asarray(mask, dtype=bool)
    H, Wd = mask.shape
    n = int(mask.sum())
    idx = -np.ones(mask.shape, dtype=np.int64)
    idx[mask] = np.arange(n)
    if laplacian == "log":
        if X1ax is None or X2ax is None:
            raise ValueError("ls_laplacian='log' needs the grid axes")
        X1, X2 = np.meshgrid(np.asarray(X1ax, dtype=np.float64),
                             np.asarray(X2ax, dtype=np.float64), indexing="ij")
        if np.any(X1 <= 0) or np.any(X2 <= 0):
            raise ValueError("ls_laplacian='log' needs strictly positive axes")
        X1, X2 = np.log(X1), np.log(X2)
    elif laplacian != "index":
        raise ValueError("ls_laplacian must be 'index' or 'log'")
    rows, cols, wts = [], [], []
    for di, dj in ((1, 0), (0, 1)):
        a = idx[:H - di, :Wd - dj]
        b = idx[di:, dj:]
        ok = (a >= 0) & (b >= 0)
        if laplacian == "index":
            w = np.ones(int(ok.sum()))
        else:
            d2 = ((X1[di:, dj:] - X1[:H - di, :Wd - dj]) ** 2
                  + (X2[di:, dj:] - X2[:H - di, :Wd - dj]) ** 2)
            w = 1.0 / d2[ok]
        rows += [a[ok], b[ok]]
        cols += [b[ok], a[ok]]
        wts += [w, w]
    w = np.concatenate(wts)
    if laplacian == "log":
        w = w / np.median(w)
    A = sparse.coo_matrix((w, (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n)).tocsr()
    return (sparse.diags(np.asarray(A.sum(axis=1)).ravel()) - A).tocsr()


def _mesh_ls_correct(W_all_in, L1ax, L3ax, mask, treloar_data, *,
                     mode_weights, lambda_iso_eq, iso_K, iso_lam_min,
                     iso_lam_max, representation, convention,
                     mesh_log_coords, ls_rho, ls_gamma, ls_laplacian,
                     reference, triangulation=None):
    """Exact regularised least-squares correction (``backend='mesh_ls'``).

    For every member with prior w0 (the admissible pixels, n of them), solve

        min_w  Σ_m ω_m / K_m ‖A_m w − P_m‖²              (conditioning stresses)
             + λ_iso / K_iso ‖D w‖²                      (∂W̃/∂λ1 on the eq. ray)
             + γ / n ‖w − w0‖²                            (Tikhonov anchor)
             + ρ / n ‖L (w − w0)‖²                        (smooth correction)

    with A_m the mesh stress operators of the K_m retained targets of mode m,
    D the mesh derivative at the iso_K equibiaxial-ray points (principal
    stretch only), L the admissible graph Laplacian. The normal matrix is
    shared by all members, so one LU serves every right-hand side. The
    normalisation is that of the verified prototype (scratchpad
    improve/postproc/exp_b2_full.py ``LS``; quantify_M2/verify_m2.py), which
    ρ = 1e4, γ = 1, ω = 1/1/5 reproduce. Finally the correction is shifted by
    a constant (invisible to every stress and to the Laplacian) so that W at
    the reference pixel keeps its input value. The returned surface therefore
    differs from the minimiser by that per-member constant (recorded in
    ``info['gauge_shift']``); the anchor term is not gauge invariant, so the
    objective reported in ``info['last']`` is evaluated at the minimiser,
    before the shift.

    Requires ρ ≥ 0, γ > 0 (constants lie in the null space of every other
    term, so γ = 0 leaves the normal matrix singular), ω_m ≥ 0 and
    λ_iso ≥ 0, all finite; anything else would make the normal matrix
    indefinite or singular and is refused with ValueError.
    """
    from mesh_stress_operator import MeshStressOperator

    def _finite(x):
        return x is not None and np.isfinite(float(x))

    if not (_finite(ls_rho) and float(ls_rho) >= 0.0):
        raise ValueError(f"mesh_ls needs a finite ls_rho >= 0, got {ls_rho!r}")
    if not (_finite(ls_gamma) and float(ls_gamma) > 0.0):
        raise ValueError(f"mesh_ls needs a finite ls_gamma > 0 (gamma = 0 leaves the constant "
                         f"mode unconstrained: singular normal matrix), got {ls_gamma!r}")
    for key, val in list(mode_weights.items()) + [("lambda_iso_eq", lambda_iso_eq)]:
        if not (_finite(val) and float(val) >= 0.0):
            raise ValueError(f"mesh_ls needs finite non-negative weights, got {key}={val!r}")

    N, H, Wd = W_all_in.shape
    mask = np.asarray(mask, dtype=bool)
    flat = np.flatnonzero(mask.ravel())
    n = len(flat)
    geom = MeshStressOperator(L1ax, L3ax, mask, representation=representation,
                              mesh_log_coords=mesh_log_coords, triangulation=triangulation)
    normal = sparse.csr_matrix((n, n))
    rhs_targets = np.zeros(n)
    stress_ops, targets, target_domain = {}, {}, {}
    for mode in _MODES:
        data = treloar_data.get(mode, {"stretch": [], "stress": []})
        lam = np.asarray(data["stretch"], dtype=np.float64)
        P = np.asarray(data["stress"], dtype=np.float64)
        if lam.ndim != 1 or P.shape != lam.shape or not np.isfinite(P).all():
            raise ValueError("invalid stretch/stress targets for %s" % mode)
        op = geom.stress(mode, lam, convention=convention)
        target_domain[mode] = op.domain_info()
        target_domain[mode]["excluded_stretches"] = lam[op.excluded_indices].tolist()
        K = len(op.keep_indices)
        if len(lam) and not K and mode_weights[mode] > 0:
            raise ValueError("no in-hull corrector targets for %s" % mode)
        if not K or mode_weights[mode] <= 0:
            continue
        A = op.matrix
        om = mode_weights[mode] / K
        normal = normal + om * (A.T @ A)
        rhs_targets += om * (A.T @ P[op.keep_indices])
        stress_ops[mode], targets[mode] = A, P[op.keep_indices]
    if not stress_ops:
        raise ValueError("mesh_ls corrector requires at least one active in-hull stress target")

    iso_op = None
    D_iso = None
    if representation == "principal_stretch" and lambda_iso_eq > 0:
        iso_np = np.linspace(iso_lam_min, iso_lam_max, iso_K)
        iso_op = geom.derivative(iso_np, iso_np ** -2.0, axis=0)
        if not len(iso_op.keep_indices):
            raise ValueError("no in-hull isotropy lookup points")
        D_iso = iso_op.matrix
        normal = normal + (lambda_iso_eq / D_iso.shape[0]) * (D_iso.T @ D_iso)

    lap = admissible_graph_laplacian(mask, ls_laplacian, L1ax, L3ax)
    ltl = (lap.T @ lap).tocsr()
    normal = normal + (ls_gamma / n) * sparse.identity(n, format="csr") + (ls_rho / n) * ltl
    lu = splu(sparse.csc_matrix(normal))

    w0 = np.asarray(W_all_in, dtype=np.float64).reshape(N, -1)[:, flat].T   # (n, N)
    rhs = rhs_targets[:, None] + (ls_gamma / n) * w0 + (ls_rho / n) * (ltl @ w0)
    w_min = lu.solve(np.ascontiguousarray(rhs))
    ref_col = int(np.searchsorted(flat, reference[0] * Wd + reference[1]))
    excess = w_min[ref_col] - w0[ref_col]                                 # (N,)
    w = w_min - excess[None, :]

    def objective(wv):
        per_mode = {m: (float(np.mean(np.sum((stress_ops[m] @ wv - targets[m][:, None]) ** 2, axis=0)
                                      / len(targets[m]))) if m in stress_ops else 0.0)
                    for m in _MODES}
        stress = sum(mode_weights[m] * per_mode[m] for m in stress_ops)
        iso = (float(lambda_iso_eq * np.mean(np.sum((D_iso @ wv) ** 2, axis=0)) / D_iso.shape[0])
               if D_iso is not None else 0.0)
        dw = wv - w0
        anchor = float(ls_gamma / n * np.mean(np.sum(dw ** 2, axis=0)))
        smooth = float(ls_rho / n * np.mean(np.sum((lap @ dw) ** 2, axis=0)))
        return {"total": stress + iso + anchor + smooth, "stress": stress, "iso": iso,
                "anchor": anchor, "laplacian": smooth, "per_mode": per_mode}

    out = np.zeros((N, H * Wd))
    out[:, flat] = w.T
    # Diagnostics at the minimiser itself: the gauge shift leaves every stress,
    # isotropy and Laplacian term unchanged but not the anchor γ/n ‖w − w0‖².
    first, last = objective(w0), objective(w_min)
    info = {
        "n_closure_calls": 0,
        "history": [first, last],
        "first": first,
        "last": last,
        "target_domain": target_domain,
        "isotropy_domain": iso_op.domain_info() if iso_op is not None else None,
        "mode_weights": dict(mode_weights),
        "ls_rho": float(ls_rho),
        "ls_gamma": float(ls_gamma),
        "ls_laplacian": ls_laplacian,
        "n_admissible": n,
        "gauge": "reference pixel keeps its input value",
        "gauge_shift": (-excess).tolist(),      # constant added to each minimiser
        "objective_at": "minimiser (before the gauge shift)",
        "triangulation": geom.triangulation,
    }
    return out.reshape(N, H, Wd), info


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def apply_inference_corrector(
    W_all_in: np.ndarray,
    L1ax: np.ndarray,
    L3ax: np.ndarray,
    mask: np.ndarray,
    treloar_data: dict,
    *,
    n_iters: int = 5,
    lambda_anchor: float = 1.0,
    lambda_iso_eq: float = 1.0,
    lambda_stress_uni: float = 1.0,
    lambda_stress_ps: float = 1.0,
    lambda_stress_eq: float | None = None,
    smoothstep_lo: float = 1.5,
    smoothstep_hi: float = 2.2,
    iso_K: int = 20,
    iso_lam_min: float = 1.05,
    iso_lam_max: float = 2.60,
    iso_delta_l1: float = 0.005,
    enforce_W1: bool = True,
    device: str = "cuda",
    verbose: bool = True,
    representation: str = "principal_stretch",
    convention: str = "path",
    backend: str = "bilinear",
    mesh_log_coords: bool | None = None,
    ls_rho: float = 1e4,
    ls_gamma: float = 1.0,
    ls_laplacian: str = "index",
    grid_map: str = "auto",
    triangulation: str | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Correct each per-sample W̃ in a (N, H, W) ensemble towards the
    conditioning stresses (L-BFGS for 'bilinear' / 'mesh', an exact sparse
    least-squares solve for 'mesh_ls', identity for 'none').

    Loss decomposition::

      L_total = Σ_m ω_m · mean_i β_m(λ_i) · (P_pred^m(λ_i) − P_treloar^m(λ_i))²
              + λ_iso  · mean_k (∂W̃/∂λ_1 (λ_k, λ_k⁻²))²
              + γ      · mean (W̃ − W̃_unet)² · admissibility_mask

    Re-anchored W̃ ← W̃ − W̃[i_ref, j_ref]·1 inside the closure (when
    ``enforce_W1=True``), where (i_ref, j_ref) is the admissible pixel
    nearest the undeformed state (λ_1=λ_3=1, or I_1=I_2=3), located by
    ``stress_formulas.reference_pixel``.

    Parameters
    ----------
    W_all_in : (N, H, W) numpy
        The U-Net's predicted W̃ ensemble (post-Action-A inference).
        Treated as a fixed prior; never overwritten in place.
    L1ax, L3ax : 1-D numpy
        DB grid axes for λ_1 and λ_3.
    mask : (H, W) numpy bool
        Admissibility mask. Anchor loss + final output are zeroed
        outside this region.
    treloar_data : dict
        ``{"uniaxial":   {"stretch": np.ndarray, "stress": np.ndarray},
            "pure_shear": {...},
            "equibiaxial":{...}}``
        Conditioning observations to enforce on the path-stress.
    representation : 'principal_stretch' | 'invariant'
        Grid coordinates of W̃ (see :func:`evaluate_path_stress_torch`).
    convention : 'path' | 'adapter' | 'principal_diff'
        Nominal-stress convention used by the path-stress loss in the
        principal-stretch representation (``stress_formulas.nominal_stress_coeffs``).
        Ignored for the invariant representation.
    backend : 'bilinear' | 'mesh' | 'mesh_ls' | 'none'
        Default 'bilinear' preserves the original algorithm; modes absent
        from ``treloar_data`` or without points contribute nothing (all
        backends). 'mesh' uses
        Delaunay vertex-averaged gradients for stress AND the isotropy term;
        out-of-hull observations are excluded and their original per-mode
        indices are returned in info['target_domain']. A nonempty active mode
        with no retained observations raises ValueError.
        'mesh_ls' minimises, exactly and per member (``_mesh_ls_correct``),

            Σ_m ω_m/K_m ‖A_m w − P_m‖² + λ_iso/K_iso ‖D w‖²
              + ls_gamma/n ‖w − w0‖² + ls_rho/n ‖L (w − w0)‖²

        over the n admissible pixels, with the mesh stress / derivative
        operators of 'mesh', the admissible graph Laplacian L
        (``ls_laplacian``), per-mode weights ω = (lambda_stress_uni,
        lambda_stress_ps, lambda_stress_eq) with NO equibiaxial smoothstep
        taper, then shifts the correction by a constant so W at the
        reference pixel keeps its input value (info['gauge_shift'];
        info['first'] / info['last'] are the objective at the prior and at
        the minimiser). Requires finite ls_rho >= 0, ls_gamma > 0 and
        non-negative weights (ValueError otherwise). The L-BFGS-only options
        (n_iters, lambda_anchor, smoothstep_*, iso_delta_l1, enforce_W1,
        device) are ignored; the output is float64.
        'none' returns a float copy of the input unchanged (info recorded).
    mesh_log_coords : bool or None
        Mesh-backend query coordinates: log stretches for production curve
        reporting, physical stretches for the current MPM adapter. Ignored
        by the bilinear backend. No stress/energy rescaling is performed:
        input W and target stress must already use matching physical units.
        None (default) resolves to False for 'mesh' (the legacy default) and
        to True for 'mesh_ls' in the principal-stretch representation
        (False in the invariant one).
    lambda_stress_eq : float or None
        None (default) resolves to 1.0 for 'bilinear' / 'mesh' (the legacy
        default) and to 5.0 for 'mesh_ls' (weights 1/1/5 of the prototype).
    ls_rho, ls_gamma, ls_laplacian : 'mesh_ls' only
        Laplacian weight ρ (1e4), anchor weight γ (1.0) and Laplacian edge
        weights: 'index' (unit grid spacing, default) or 'log' (1/d² in log
        coordinates, median-normalised).
    grid_map : 'auto' | 'index' | 'linear'  ('bilinear' only)
        Physical → pixel map of every bilinear lookup (stress terms and the
        isotropy term), see :mod:`grid_coords`. 'auto' (default) maps through
        the fractional index of the actual axes, which is exact on graded
        grids, and keeps the legacy linear map (bitwise) on uniform axes such
        as the shipped grid; 'index' uses the fractional index on every axis;
        'linear' is the pre-2026-09-25 map on any grid (wrong on a graded
        axis). Recorded in info['grid_map'] / info['grid_map_axes']; ignored
        by the other backends (they read the actual axes already).
    triangulation : None | 'grid_bs' | 'delaunay'  ('mesh' / 'mesh_ls' only)
        Triangulation of the mesh operators (grid_triangulation). None
        (default) = the process default: 'grid_bs' unless changed with
        grid_triangulation.set_default_rule / using_rule or
        $FLOW_MESH_TRIANGULATION; 'delaunay' = qhull's cell diagonals, the
        operators of every mesh / mesh_ls correction before 2026-09-25 (bit
        for bit for 'mesh'). The rule used is info['triangulation'].

    Returns
    -------
    W_all_out : (N, H, W) numpy
        The corrected ensemble.
    info : dict
        Per-iteration loss breakdown for diagnostics, plus the
        ``representation`` / ``convention`` used.
    """
    N, H, W = W_all_in.shape
    assert mask.shape == (H, W)
    if backend not in ("bilinear", "mesh", "mesh_ls", "none"):
        raise ValueError("backend must be 'bilinear', 'mesh', 'mesh_ls' or 'none'")
    if grid_map not in GRID_MAPS:
        raise ValueError(f"grid_map must be one of {GRID_MAPS}, got {grid_map!r}")
    if representation not in ("principal_stretch", "invariant"):
        raise ValueError(
            f"Unknown representation: {representation!r}. "
            "Must be 'principal_stretch' or 'invariant'.")
    if lambda_stress_eq is None:
        lambda_stress_eq = 5.0 if backend == "mesh_ls" else 1.0
    if mesh_log_coords is None:
        mesh_log_coords = backend == "mesh_ls" and representation == "principal_stretch"

    if backend in ("none", "mesh_ls"):
        i1, j1 = reference_pixel(mask, L1ax, L3ax, representation)
        info = {
            "n_closure_calls": 0, "history": [], "first": None, "last": None,
            "representation": representation, "convention": convention,
            "reference_pixel": (i1, j1), "backend": backend,
            "mesh_log_coords": bool(mesh_log_coords) if backend == "mesh_ls" else False,
            "target_domain": {}, "isotropy_domain": None,
        }
        if backend == "none":
            return np.array(W_all_in, dtype=np.result_type(W_all_in.dtype, np.float32)), info
        W_out, ls_info = _mesh_ls_correct(
            W_all_in, L1ax, L3ax, mask, treloar_data,
            mode_weights={"uniaxial": lambda_stress_uni, "pure_shear": lambda_stress_ps,
                          "equibiaxial": lambda_stress_eq},
            lambda_iso_eq=lambda_iso_eq, iso_K=iso_K, iso_lam_min=iso_lam_min,
            iso_lam_max=iso_lam_max, representation=representation,
            convention=convention, mesh_log_coords=bool(mesh_log_coords),
            ls_rho=ls_rho, ls_gamma=ls_gamma, ls_laplacian=ls_laplacian,
            reference=(i1, j1), triangulation=triangulation)
        info.update(ls_info)
        if verbose:
            f, l = info["first"], info["last"]
            print(f"[corrector] mesh_ls exact solve (rho={ls_rho:g}, gamma={ls_gamma:g}, "
                  f"laplacian={ls_laplacian}, log mesh={bool(mesh_log_coords)}).")
            for k in ("total", "stress", "iso", "anchor", "laplacian"):
                print(f"[corrector] L_{k:<9}: {f[k]:.4e} -> {l[k]:.4e}")
        return W_out, info

    # Tensors (no in-place mutation of inputs)
    W_unet = torch.from_numpy(W_all_in.astype(np.float32)).to(device)
    W_unet = W_unet.unsqueeze(1)                                    # (N, 1, H, W)
    W = W_unet.clone().detach().requires_grad_(True)
    mask_t = torch.from_numpy(mask.astype(np.float32)).to(device)
    mask_b = mask_t[None, None, :, :]                                # (1, 1, H, W)

    # Locate the reference-state pixel for the W(ref)=0 gauge fix: the
    # admissible pixel nearest (λ_1=1, λ_3=1) or (I_1=3, I_2=3).
    i1, j1 = reference_pixel(mask, L1ax, L3ax, representation)

    # Mesh queries can handle missing/empty modes without a NaN mean. The
    # bilinear path gets empty arrays for absent modes and skips every mode
    # without points in the loss (it used to raise KeyError on a partial dict,
    # e.g. generate_flow's single-mode CSV, and to return a NaN mean for an
    # empty mode); with all three modes non-empty its arithmetic is unchanged.
    if backend == "bilinear":
        treloar_data = {m: treloar_data.get(m, {"stretch": [], "stress": []})
                        for m in ("uniaxial", "pure_shear", "equibiaxial")}
    if backend == "mesh":
        treloar_data = {m: treloar_data.get(m, {"stretch": [], "stress": []})
                        for m in ("uniaxial", "pure_shear", "equibiaxial")}
        for mode, data in treloar_data.items():
            lam_np = np.asarray(data["stretch"])
            p_np = np.asarray(data["stress"])
            if (lam_np.ndim != 1 or p_np.shape != lam_np.shape
                    or not np.isfinite(p_np).all()):
                raise ValueError("invalid stretch/stress targets for %s" % mode)

    # Treloar conditioning — convert to tensors once.
    lams = {m: torch.tensor(d["stretch"], dtype=torch.float32, device=device)
            for m, d in treloar_data.items()}
    Pgt = {m: torch.tensor(d["stress"], dtype=torch.float32, device=device)
           for m, d in treloar_data.items()}

    # Per-mode loss weights.
    mode_weights = {
        "uniaxial":    lambda_stress_uni,
        "pure_shear":  lambda_stress_ps,
        "equibiaxial": lambda_stress_eq,
    }
    stress_ops = {}
    target_domain = {}
    mesh_geometry = None
    if backend == "mesh":
        from mesh_stress_operator import MeshStressOperator
        mesh_geometry = MeshStressOperator(
            L1ax, L3ax, mask, representation=representation,
            mesh_log_coords=mesh_log_coords, triangulation=triangulation)
        for mode in mode_weights:
            original_lams = np.asarray(treloar_data[mode]["stretch"], dtype=np.float64)
            op = mesh_geometry.stress(mode, original_lams, convention=convention)
            stress_ops[mode] = op
            target_domain[mode] = op.domain_info()
            target_domain[mode]["excluded_stretches"] = original_lams[op.excluded_indices].tolist()
            if len(original_lams) and not len(op.keep_indices) and mode_weights[mode] > 0:
                raise ValueError("no in-hull corrector targets for %s" % mode)
            keep = torch.as_tensor(op.keep_indices, device=device, dtype=torch.long)
            lams[mode] = lams[mode].index_select(0, keep)
            Pgt[mode] = Pgt[mode].index_select(0, keep)
        if not any(len(stress_ops[m].keep_indices) and mode_weights[m] > 0
                   for m in mode_weights):
            raise ValueError("mesh corrector requires at least one active in-hull stress target")
    # Smoothstep taper on equibiaxial (only mode that benefits — the others
    # are well-behaved interior fits already; uniform weight is fine there).
    eq_weights = smoothstep(lams["equibiaxial"], smoothstep_lo, smoothstep_hi)
    per_mode_weights = {
        "uniaxial":    torch.ones_like(lams["uniaxial"]),
        "pure_shear":  torch.ones_like(lams["pure_shear"]),
        "equibiaxial": eq_weights,
    }

    # Equibiaxial-ray isotropy lookup points (for the iso loss).
    iso_lams = torch.linspace(iso_lam_min, iso_lam_max, iso_K, device=device)
    iso_l3 = 1.0 / (iso_lams ** 2)
    iso_op = None
    if backend == "mesh" and representation == "principal_stretch" and lambda_iso_eq > 0:
        iso_np = np.linspace(iso_lam_min, iso_lam_max, iso_K)
        iso_op = mesh_geometry.derivative(iso_np, iso_np ** -2.0, axis=0)
        if not len(iso_op.keep_indices):
            raise ValueError("no in-hull isotropy lookup points")

    # --- closure for L-BFGS ----------------------------------------------
    diag_history: list[dict] = []

    def closure():
        optimizer.zero_grad()
        # 1. Re-anchor W(1, 1) = 0 (gauge fix for stress)
        if enforce_W1:
            shift = W[:, 0:1, i1:i1 + 1, j1:j1 + 1]                  # (N, 1, 1, 1)
            W_eff = (W - shift) * mask_b
        else:
            W_eff = W * mask_b

        # 2. Stress losses (per-mode, smoothstep-tapered on equibiaxial)
        L_stress = W_eff.new_tensor(0.0)
        per_mode = {}
        for mode in ("uniaxial", "pure_shear", "equibiaxial"):
            if backend == "mesh":
                if not len(stress_ops[mode].keep_indices):
                    per_mode[mode] = 0.0
                    continue
                P_pred = stress_ops[mode].apply(W_eff).squeeze(1)
            else:
                if not lams[mode].numel():
                    per_mode[mode] = 0.0
                    continue
                P_pred = evaluate_path_stress_torch(
                    W_eff, lams[mode], L1ax, L3ax, mode,
                    representation=representation, convention=convention,
                    grid_map=grid_map)
            P_target = Pgt[mode][None, :].expand(P_pred.shape)
            per_w = per_mode_weights[mode][None, :].expand(P_pred.shape)
            term = (per_w * (P_pred - P_target) ** 2).mean()
            L_stress = L_stress + mode_weights[mode] * term
            per_mode[mode] = float(term.detach())

        # 3. Isotropy on equibiaxial ray — only meaningful in principal-stretch
        # space. In invariant (I_1, I_2) space, I_1 and I_2 are already
        # permutation-invariants of (λ_1, λ_2, λ_3), so ∂W/∂λ_1 = 0 on the
        # equibiaxial ray holds trivially (no leak to penalise). Skip.
        if backend == "mesh":
            L_iso = (lambda_iso_eq * (iso_op.apply(W_eff) ** 2).mean()
                     if iso_op is not None else W_eff.new_tensor(0.0))
        elif representation == "principal_stretch":
            Wp = query_W_at_points(W_eff, iso_lams + iso_delta_l1, iso_l3, L1ax, L3ax, grid_map)
            Wm = query_W_at_points(W_eff, iso_lams - iso_delta_l1, iso_l3, L1ax, L3ax, grid_map)
            dW_dl1_iso = (Wp - Wm) / (2.0 * iso_delta_l1)
            L_iso = lambda_iso_eq * (dW_dl1_iso ** 2).mean()
        else:
            L_iso = W_eff.new_tensor(0.0)

        # 4. Tikhonov anchor: stay close to U-Net prior
        L_anchor = lambda_anchor * ((W - W_unet) ** 2 * mask_b).mean()

        L_total = L_stress + L_iso + L_anchor
        L_total.backward()

        diag_history.append({
            "total":    float(L_total.detach()),
            "stress":   float(L_stress.detach()),
            "iso":      float(L_iso.detach()),
            "anchor":   float(L_anchor.detach()),
            "per_mode": per_mode,
        })
        return L_total

    optimizer = torch.optim.LBFGS(
        [W], lr=1.0, max_iter=n_iters, history_size=20,
        line_search_fn="strong_wolfe",
    )
    optimizer.step(closure)

    # Final state with re-anchor + mask applied
    with torch.no_grad():
        if enforce_W1:
            shift = W[:, 0:1, i1:i1 + 1, j1:j1 + 1]
            W_final = (W - shift) * mask_b
        else:
            W_final = W * mask_b

    W_all_out = W_final.squeeze(1).cpu().numpy()

    info = {
        "n_closure_calls": len(diag_history),
        "history": diag_history,
        "first": diag_history[0] if diag_history else None,
        "last": diag_history[-1] if diag_history else None,
        "representation": representation,
        "convention": convention,
        "reference_pixel": (i1, j1),
        "backend": backend,
        "mesh_log_coords": bool(mesh_log_coords) if backend == "mesh" else False,
        "target_domain": target_domain,
        "isotropy_domain": iso_op.domain_info() if iso_op is not None else None,
    }
    if backend == "mesh":
        info["triangulation"] = mesh_geometry.triangulation
    if backend == "bilinear":
        from grid_coords import resolve_grid_map
        info["grid_map"] = grid_map
        info["grid_map_axes"] = (resolve_grid_map(np.asarray(L1ax, dtype=np.float64), grid_map),
                                 resolve_grid_map(np.asarray(L3ax, dtype=np.float64), grid_map))
    if verbose and diag_history:
        f = diag_history[0]
        l = diag_history[-1]
        print(f"[corrector] L-BFGS done. {len(diag_history)} closure calls.")
        print(f"[corrector] L_total : {f['total']:.4e} -> {l['total']:.4e}")
        print(f"[corrector] L_stress: {f['stress']:.4e} -> {l['stress']:.4e}")
        print(f"[corrector] L_iso   : {f['iso']:.4e} -> {l['iso']:.4e}")
        print(f"[corrector] L_anchor: {f['anchor']:.4e} -> {l['anchor']:.4e}")
        for m in ("uniaxial", "pure_shear", "equibiaxial"):
            print(f"[corrector]   {m:<11}: "
                  f"{f['per_mode'][m]:.4e} -> {l['per_mode'][m]:.4e}")

    return W_all_out, info
