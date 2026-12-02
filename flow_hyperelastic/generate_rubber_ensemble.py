"""
Generate an ensemble of rubber constitutive meshes for MPM Bayesian simulation.

Uses the Treloar-trained flow matching model (W(lambda1, lambda3)) conditioned
on all three Treloar deformation modes (uniaxial + pure shear + equibiaxial).
Saves each sample as a standalone .npz mesh file that the MPM solver can load
via `hyper-model: flow-generated-principal`, plus the posterior-mean surface
of the post-processed ensemble (``sample_mean.npz``, same schema).

----------------------------------------------------------------------
Inference protocol (matches manuscript §sec:results:corrector and the
canonical Fig 7 cache pipeline in
manuscript/figures_src/gen_fig7_flow_samples.py::regenerate_cache):

  Stage 3 checkpoint (Treloar wide-admit warm-started)
    + Action A inference: --smooth_sigma 0.0 --s3_symmetrize
    + optional corrector: --corrector_backend {bilinear,mesh,mesh_ls}

Defaults (2026-09-25) and the legacy value of every changed option. Passing
all legacy values reproduces the pre-2026-09-25 export bit-for-bit (member
W values, vertices, faces, mu0 numeral):

  option               default       legacy value
  --smooth_sigma       0.0           0.8   (published runs used 0; 0.8 raised
                                            the synthetic error 3.09 -> 4.64)
  --n_steps            50            20
  --mesh_coords        log_stretch   stretch  (vertices (ln l1, ln l3) vs
                                            (l1, l3); the mesh/mesh_ls
                                            corrector follows this choice)
  --mesh_schema        v2            legacy   (v2 stores mu0 in Pa with
                                            mu0_units/coords/schema_version/
                                            meta_json keys; legacy stores the
                                            bare MPa numeral that the SI MPM
                                            solver read as Pa)
  S3 average           on            --no_s3_symmetrize (on by default since
                                            2026-10-15; before, it needed
                                            --s3_symmetrize, which is still
                                            accepted. Recorded as pipeline
                                            s3_symmetrize / s3_symmetrize_source.)
  --s3_mode            strict        legacy   (ignored with --no_s3_symmetrize)
  --corrector_backend  none          bilinear (what --corrector alone selects;
                                            --corrector is kept as that alias).
                                            Changed meaning: a backend other
                                            than 'none' now runs on its own;
                                            the old script ran nothing without
                                            --corrector, so an old command with
                                            --corrector_backend but without
                                            --corrector needs --corrector_backend
                                            none to reproduce it.
  --treloar_data       primary       legacy_synthetic
  sample_mean.npz      written       --no_sample_mean
  --reference_patch    mooney        none (exported W/µ0 unchanged near identity)
  --mesh_faces         grid_bs       structured (stored faces: the grid_bs
                                            triangulation the loader queries,
                                            meta "triangulation"; structured =
                                            each cell split along the other
                                            diagonal, no hull triangles. The
                                            loader re-triangulates either way.)
  --mesh_triangulation grid_bs       delaunay (triangulation of the mesh /
                                            mesh_ls corrector's operators; the
                                            default None = the process default,
                                            grid_bs unless $FLOW_MESH_TRIANGULATION
                                            names another rule. An export made
                                            before 2026-09-25 with
                                            --corrector_backend mesh or mesh_ls
                                            used qhull's cell diagonals: add
                                            --mesh_triangulation delaunay to
                                            reproduce it. No effect without a
                                            mesh corrector.)
  --deconv_lambda / --readout_t: 0.0 / None = sampler off (bitwise legacy),
  unchanged until validated on held-out data.

Usage (legacy, bit-for-bit pre-2026-09-25 export; an old command that ran the
mesh or mesh_ls corrector also needs --mesh_triangulation delaunay):
  CUDA_VISIBLE_DEVICES=0 python generate_rubber_ensemble.py \
      --checkpoint ../artifacts/flow_checkpoints_treloar_principal/checkpoint_best.pt \
      --db_path ../hyperelastic_database/treloar_principal_database/hyperelastic_db.npz \
      --n_samples 50 --output_dir ../artifacts/rubber_mpm_ensemble \
      --smooth_sigma 0.8 --n_steps 20 --mesh_coords stretch --mesh_schema legacy \
      --treloar_data legacy_synthetic --no_sample_mean --reference_patch none \
      --mesh_faces structured --no_s3_symmetrize

The checkpoint and the database must be in the principal-stretch
representation; an invariant (I1, I2) database or checkpoint is refused
(generate_flow.save_ensemble exports invariant models).

Usage (the canonical model, flow_hyperelastic_v2/CANONICAL_MODEL.json; the export flags of the
revision's MPM runs, plan R-09):
  CUDA_VISIBLE_DEVICES=0 python generate_rubber_ensemble.py \
      --checkpoint "$(python canonical_model.py get checkpoint)" \
      --db_path "$(python canonical_model.py get db)" \
      --n_samples 20 --n_steps 50 --output_dir <ens_dir> --device cuda --seed 2026 \
      --treloar_data primary --mesh_coords log_stretch --mesh_schema v2 --reference_patch mooney \
      --s3_symmetrize --s3_mode strict

Usage (Stage 3 + Action A, the shipped model of the submitted version):
  CUDA_VISIBLE_DEVICES=0 python generate_rubber_ensemble.py \
      --checkpoint /raid/ws2414/flow_checkpoints/flow_checkpoints_treloar_wideadmit_stage3/checkpoint_best.pt \
      --db_path ../hyperelastic_database/treloar_principal_database_wideadmit/hyperelastic_db.npz \
      --n_samples 50 --s3_symmetrize \
      --output_dir ../artifacts/rubber_mpm_ensemble_v2 --seed 2026
"""
import argparse, os, json
import numpy as np
import torch

# numpy 2.0 ↔ 1.x unpickle compatibility (mirrors gen_fig7_flow_samples.py).
# Torch checkpoints pickled by numpy 2.x reference numpy._core; expose as
# alias of numpy.core so torch.load works in numpy 1.24-based venvs.
import sys
if not hasattr(np, "_core"):
    import numpy.core as _np_core
    sys.modules.setdefault("numpy._core", _np_core)
    for _sub in ("multiarray", "_multiarray_umath", "umath",
                 "numeric", "fromnumeric"):
        _m = getattr(_np_core, _sub, None)
        if _m is not None:
            sys.modules.setdefault(f"numpy._core.{_sub}", _m)
    np._core = _np_core  # type: ignore[attr-defined]

from generate_flow import generate_ensemble, _results_representation
from flow_utils import infer_representation
from mesh_output import build_structured_mesh, save_mesh_npz
from grid_triangulation import triangulate
from treloar_data import treloar_dict


# ─────────────────────────────────────────────────────────────────────────────
# S₃ post-symmetrisation (contract C3)
# ─────────────────────────────────────────────────────────────────────────────
S3_MODES = ("strict", "renorm", "legacy")
S3_MASK_TOL = 1e-6   # a permutation image counts when its sampled mask >= 1 - tol


def _s3_legacy(W_all_flow, X1_2d, X2_2d, mask):
    """The pre-2026-09-25 ``_apply_s3_symmetrise``, kept verbatim (mode='legacy').

    Samples the six permutation images of a zero-filled field with
    border-padded bilinear interpolation, so every admissible pixel whose
    permuted stencil straddles the mask edge averages in zeros (about 430 of
    the 4022 wide-admit pixels, all at lambda_max >= 3.9). On the exact
    neo-Hookean energy this makes 9.10 % of the pixels fail the discrete
    Baker-Ericksen check (VandV/test_s3_strict.py). Always returns float32.
    """
    L1ax = X1_2d[:, 0]   # rows of the H×W grid = λ_1 axis
    L3ax = X2_2d[0, :]   # cols                  = λ_3 axis
    L1g, L3g = np.meshgrid(L1ax, L3ax, indexing="ij")
    L2g = 1.0 / (L1g * L3g + 1e-12)
    perms = [
        (L1g, L3g),  # identity
        (L1g, L2g),  # 2 <-> 3
        (L2g, L3g),  # 1 <-> 2
        (L3g, L1g),  # 1 <-> 3
        (L3g, L2g),  # cyclic
        (L2g, L1g),  # cyclic
    ]
    L1_min, L1_max = float(L1ax[0]), float(L1ax[-1])
    L3_min, L3_max = float(L3ax[0]), float(L3ax[-1])
    W_t = torch.from_numpy(W_all_flow).unsqueeze(1).float()  # (N, 1, H, W)
    accum = torch.zeros_like(W_t)
    weight = torch.zeros_like(W_t)
    for la, lb in perms:
        la_norm = 2.0 * (la - L1_min) / (L1_max - L1_min) - 1.0
        lb_norm = 2.0 * (lb - L3_min) / (L3_max - L3_min) - 1.0
        in_range = ((la >= L1_min) & (la <= L1_max) &
                    (lb >= L3_min) & (lb <= L3_max))
        in_range_t = torch.from_numpy(in_range.astype(np.float32))[None, None]
        grid = np.stack([lb_norm.astype(np.float32),
                         la_norm.astype(np.float32)], axis=-1)[None]
        grid_t = torch.from_numpy(grid).expand(W_t.shape[0], -1, -1, -1)
        sampled = torch.nn.functional.grid_sample(
            W_t, grid_t, mode="bilinear",
            padding_mode="border", align_corners=True)
        accum += sampled * in_range_t
        weight += in_range_t
    weight = weight.clamp(min=1.0)
    return (accum / weight).squeeze(1).numpy() * mask


def _grid_coordinate(x, axis):
    """grid_sample coordinate (align_corners=True) of the physical value ``x``
    on a monotonically increasing ``axis``: the fractional pixel index, found
    by piecewise-linear interpolation (exact for uniform and non-uniform
    axes), mapped to [-1, 1]."""
    idx = np.interp(x, axis, np.arange(len(axis), dtype=np.float64))
    return 2.0 * idx / (len(axis) - 1) - 1.0


def _s3_images(X1_2d, X2_2d):
    """Axes and the five non-identity permutation images of (λ_1, λ_3):
    list of (row coordinate, column coordinate, in-grid) arrays."""
    L1ax = np.asarray(X1_2d, dtype=np.float64)[:, 0]
    L3ax = np.asarray(X2_2d, dtype=np.float64)[0, :]
    if np.any(np.diff(L1ax) <= 0) or np.any(np.diff(L3ax) <= 0):
        raise ValueError("S3 symmetrisation needs strictly increasing grid axes")
    L1g, L3g = np.meshgrid(L1ax, L3ax, indexing="ij")
    L2g = 1.0 / (L1g * L3g)
    images = []
    for la, lb in ((L1g, L2g),   # 2 <-> 3
                   (L2g, L3g),   # 1 <-> 2
                   (L3g, L1g),   # 1 <-> 3
                   (L3g, L2g),   # cyclic
                   (L2g, L1g)):  # cyclic
        in_grid = ((la >= L1ax[0]) & (la <= L1ax[-1]) &
                   (lb >= L3ax[0]) & (lb <= L3ax[-1]))
        grid = np.stack([_grid_coordinate(lb, L3ax),
                         _grid_coordinate(la, L1ax)], axis=-1)[None]
        images.append((torch.from_numpy(grid), in_grid))
    return images


def s3_stencil_coverage(X1_2d, X2_2d, mask):
    """(K, H, W) sampled admissible mask of each of the K = 5 non-identity
    permutation images (1 = bilinear stencil entirely admissible, 0 = image
    off the grid) and the (H, W) bool map of admissible pixels whose legacy
    average includes zero-filled values (an in-grid image with coverage < 1)."""
    mask_b = np.asarray(mask, dtype=bool)
    M_t = torch.from_numpy(mask_b.astype(np.float64))[None, None]
    cov = []
    contaminated = np.zeros(mask_b.shape, dtype=bool)
    for grid_t, in_grid in _s3_images(X1_2d, X2_2d):
        sM = torch.nn.functional.grid_sample(
            M_t, grid_t, mode="bilinear", padding_mode="border",
            align_corners=True)[0, 0].numpy()
        sM = np.where(in_grid, sM, 0.0)
        cov.append(sM)
        contaminated |= mask_b & in_grid & (sM < 1.0 - S3_MASK_TOL)
    return np.stack(cov), contaminated


def symmetrize_s3(W_all, X1_2d, X2_2d, mask, mode="strict"):
    """
    S₃ post-symmetrisation of W̃(λ_1, λ_3): average over the 6 permutations
    of (λ_1, λ_2 = 1/(λ_1·λ_3), λ_3). For an isotropic incompressible
    material W̃ is permutation-invariant; averaging removes the spurious
    ∂W̃/∂λ_1 leakage on the equibiaxial ray. Each permutation image is read
    from the grid with bilinear interpolation (torch grid_sample).

    mode
      'strict' (default)  a permutation image contributes at a pixel only
                          where its whole bilinear stencil lies inside the
                          admissible mask (the mask sampled through the same
                          interpolation is >= 1 - 1e-6) and inside the grid;
                          the identity image always counts (taken exactly).
                          On the exact neo-Hookean / Ogden-Treloar energies
                          0.00 % of the pixels fail the discrete
                          Baker-Ericksen check (legacy: 9.10 % / 8.97 %).
      'renorm'            every in-grid image contributes, and the zero-filled
                          part of its stencil is renormalised away (weight =
                          sampled mask). Diagnostic; leaves 2.7 % / 0.9 %
                          BE-failing pixels on those two energies.
      'legacy'            the pre-2026-09-25 function, bitwise (zero-filled
                          masked pixels averaged in; float32 output).

    ``W_all`` is (N, H, W) (or (H, W)); rows follow ``X1_2d[:, 0]`` (λ_1) and
    columns ``X2_2d[0, :]`` (λ_3). 'strict'/'renorm' work in float64, accept
    non-uniform increasing axes, zero the output outside ``mask`` and return
    the input's floating dtype (float32 at least).
    """
    if mode not in S3_MODES:
        raise ValueError(f"S3 mode must be one of {S3_MODES}, got {mode!r}")
    if mode == "legacy":
        return _s3_legacy(W_all, X1_2d, X2_2d, mask)
    W_np = np.asarray(W_all)
    single = W_np.ndim == 2
    if single:
        W_np = W_np[None]
    out_dtype = np.result_type(W_np.dtype, np.float32)
    mask_b = np.asarray(mask, dtype=bool)
    # Zero-fill outside the mask (NaN-safe): with 'strict' those values never
    # carry weight; with 'renorm' they are divided out through the mask.
    Wz = np.where(mask_b, W_np, 0.0).astype(np.float64)
    W_t = torch.from_numpy(Wz).unsqueeze(1)                      # (N, 1, H, W)
    M_t = torch.from_numpy(mask_b.astype(np.float64))[None, None]
    accum = W_t.clone()                                          # identity image
    weight = torch.ones_like(M_t)
    for grid_t, in_grid in _s3_images(X1_2d, X2_2d):
        sW = torch.nn.functional.grid_sample(
            W_t, grid_t.expand(W_t.shape[0], -1, -1, -1), mode="bilinear",
            padding_mode="border", align_corners=True)
        sM = torch.nn.functional.grid_sample(
            M_t, grid_t, mode="bilinear", padding_mode="border",
            align_corners=True)
        in_grid_t = torch.from_numpy(in_grid.astype(np.float64))[None, None]
        if mode == "strict":
            ok = (sM >= 1.0 - S3_MASK_TOL).double() * in_grid_t
            accum += sW * ok
            weight += ok
        else:  # renorm
            accum += sW * in_grid_t
            weight += sM * in_grid_t
    out = (accum / weight.clamp(min=1e-12)).squeeze(1).numpy() * mask_b
    out = out.astype(out_dtype, copy=False)
    return out[0] if single else out


def _apply_s3_symmetrise(W_all_flow, X1_2d, X2_2d, mask, mode="strict"):
    """Backward-compatible name of :func:`symmetrize_s3` (train_utils,
    experiment_compare and the diag scripts import it). The default is now
    'strict'; ``mode='legacy'`` is the old function bit-for-bit."""
    return symmetrize_s3(W_all_flow, X1_2d, X2_2d, mask, mode=mode)


# ─────────────────────────────────────────────────────────────────────────────
# Mesh export (contract C1, schema v2)
# ─────────────────────────────────────────────────────────────────────────────
MESH_COORDS = ("log_stretch", "stretch")
MESH_SCHEMAS = ("v2", "legacy")
# Stored faces: 'grid_bs' = grid_triangulation's triangulation of the vertices
# (what ConstitutiveMeshModel / the MPM loader query with their default rule),
# 'structured' = build_structured_mesh's legacy faces.
MESH_FACES = ("grid_bs", "structured")
_VERTEX_COLUMNS = {"log_stretch": ["ln_lambda1", "ln_lambda3", "W_over_mu0"],
                   "stretch": ["lambda1", "lambda3", "W_over_mu0"]}


def _jsonable(obj):
    """Recursively convert numpy scalars/arrays (and other odd leaves) to JSON types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


REFERENCE_PATCHES = ("mooney", "nh", "none")
REFERENCE_PATCH_RADII = (0.15, 0.25)      # Hencky norm: full reference model / end of taper
REFERENCE_FIT_RADII = (0.05, 0.30)        # annulus on which the Mooney reference is fitted


def hencky_norm(L1, L3):
    """|ln U| = sqrt(ln^2 l1 + ln^2 l2 + ln^2 l3) with l2 = 1/(l1 l3).
    Symmetric in the three principal stretches."""
    e1, e3 = np.log(L1), np.log(L3)
    return np.sqrt(e1 ** 2 + e3 ** 2 + (e1 + e3) ** 2)


def reference_patch_weight(L1, L3, radii=REFERENCE_PATCH_RADII):
    """phi = 1 for |ln U| <= r_in, a cosine taper to 0 at r_out, 0 beyond."""
    r_in, r_out = (float(r) for r in radii)
    if not 0.0 <= r_in < r_out:
        raise ValueError("reference patch radii must satisfy 0 <= r_in < r_out")
    t = np.clip((hencky_norm(L1, L3) - r_in) / (r_out - r_in), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def _invariants(L1, L3):
    L2 = 1.0 / (L1 * L3)
    I1 = L1 ** 2 + L2 ** 2 + L3 ** 2
    I2 = (L1 * L2) ** 2 + (L2 * L3) ** 2 + (L3 * L1) ** 2
    return I1 - 3.0, I2 - 3.0


def fit_unit_mooney(W_norm, L1, L3, valid=None, fit_radii=REFERENCE_FIT_RADII):
    """c2 of the unit-modulus Mooney-Rivlin energy W = (1/2 - c2)(I1 - 3) + c2 (I2 - 3)
    (initial shear modulus 1, i.e. mu0 in W/mu0 units) fitted by least squares to
    W_norm on the annulus fit_radii of Hencky norm, clamped to [0, 1/2] so the
    reference satisfies c1, c2 >= 0 (stable in all modes). Exact neo-Hookean
    data give c2 = 0 and exact unit Mooney-Rivlin data return their own c2."""
    r = hencky_norm(L1, L3)
    sel = (r >= fit_radii[0]) & (r <= fit_radii[1]) & np.isfinite(W_norm)
    if valid is not None:
        sel &= np.asarray(valid, dtype=bool)
    if not sel.any():
        return 0.0
    j1, j2 = _invariants(L1[sel], L3[sel])
    f = j2 - j1
    denom = float(np.dot(f, f))
    if denom <= 0.0:
        return 0.0
    c2 = float(np.dot(f, W_norm[sel] - 0.5 * j1)) / denom
    return float(np.clip(c2, 0.0, 0.5))


def apply_reference_patch(W_norm, L1, L3, model="mooney", radii=REFERENCE_PATCH_RADII,
                          valid=None, fit_radii=REFERENCE_FIT_RADII, return_info=False):
    """Blend a normalised energy W/mu0 towards a smooth unit-modulus reference
    near the undeformed state:

        W <- (1 - phi) W + phi W_ref,    phi = 1 for |ln U| <= r_in, 0 beyond r_out,

    with W_ref the unit neo-Hookean energy ('nh') or the unit Mooney-Rivlin
    energy fitted to the surface itself on an annulus ('mooney', default).

    Why: every isotropic incompressible law is linear elastic with shear
    modulus mu0 at small strain, and the surfaces are normalised by that
    modulus. The learned surfaces carry pixel noise of order 1e-2 W/mu0 while
    the energy change per pixel near identity is 1e-3 to 1e-2, and the mesh's
    recovered gradients amplify it by 1/h (h = 0.071 in lambda_1), so exported
    members are unstable or off-scale at rest (2026-09-25 scan: shipped 0/32
    members pass). The gradient at a small-strain probe draws on vertices up
    to about two cells away (Hencky norm ~0.15-0.2), hence the default radii.
    The Mooney reference keeps the surface's own softening in the patched
    region instead of imposing neo-Hookean shape; it is stress free at the
    reference, has initial shear modulus mu0, and exact neo-Hookean or unit
    Mooney-Rivlin surfaces are fixed points. W_ref and phi are symmetric in the
    principal stretches, so the patch preserves S3 symmetry. It modifies the
    response up to about lambda 1.2 in uniaxial tension (Hencky 0.22) and is
    meant for MPM export; reported curves do not use it."""
    if model not in ("mooney", "nh"):
        raise ValueError("model must be 'mooney' or 'nh'")
    L1 = np.asarray(L1, dtype=np.float64)
    L3 = np.asarray(L3, dtype=np.float64)
    W_norm = np.asarray(W_norm, dtype=np.float64)
    c2 = fit_unit_mooney(W_norm, L1, L3, valid, fit_radii) if model == "mooney" else 0.0
    j1, j2 = _invariants(L1, L3)
    W_ref = (0.5 - c2) * j1 + c2 * j2
    phi = reference_patch_weight(L1, L3, radii)
    out = (1.0 - phi) * W_norm + phi * W_ref
    if return_info:
        return out, {"model": model, "c2": c2, "radii": [float(r) for r in radii],
                     "fit_radii": [float(r) for r in fit_radii]}
    return out


def _mesh_faces(X1_2d, X2_2d, mask, mesh_coords, mesh_faces):
    """(faces, triangulation info or None) of the exported meshes: the grid_bs
    triangulation of the vertex coordinates, or None for 'structured' (then
    build_structured_mesh's faces are stored). The faces depend on the grid
    only, so one call serves every member."""
    if mesh_faces not in MESH_FACES:
        raise ValueError(f"mesh_faces must be one of {MESH_FACES}")
    if mesh_faces == "structured":
        return None, None
    pts = np.column_stack([np.asarray(X1_2d)[mask], np.asarray(X2_2d)[mask]]).astype(np.float64)
    if mesh_coords == "log_stretch":
        pts = np.log(pts)   # same values as build_structured_mesh(log_transform=True)
    tri = triangulate(pts, "grid_bs")
    return np.asarray(tri.simplices, dtype=np.int32), tri.info()


def _save_one_mesh(path, W_2d, X1_2d, X2_2d, mask, mu0_MPa, mesh_coords,
                   mesh_schema, extra_meta, reference_patch="mooney",
                   reference_patch_radii=REFERENCE_PATCH_RADII, faces=None):
    """Build and save one W(λ_1, λ_3) mesh; the mesh stores W/µ0.
    reference_patch 'mooney' (default) or 'nh' blends W/µ0 to a unit-modulus
    reference near identity (apply_reference_patch); 'none' is the legacy output.
    ``faces``: stored connectivity (from _mesh_faces); None = the structured
    faces of build_structured_mesh (legacy)."""
    if reference_patch not in REFERENCE_PATCHES:
        raise ValueError(f"reference_patch must be one of {REFERENCE_PATCHES}")
    W_norm_2d = W_2d / mu0_MPa
    patch_info = None
    if reference_patch != "none":
        W_norm_2d, patch_info = apply_reference_patch(
            W_norm_2d, X1_2d, X2_2d, model=reference_patch, radii=reference_patch_radii,
            valid=mask, return_info=True)
    extra_meta = dict(extra_meta or {}, reference_patch_info=patch_info)
    verts, structured_faces = build_structured_mesh(
        X1_2d, X2_2d, W_norm_2d, mask,
        log_transform=(mesh_coords == "log_stretch"))
    if faces is None:
        faces = structured_faces
    # Repurposed keys: "I1"/"I2" hold the PHYSICAL stretches (λ_1, λ_3) of
    # the vertices, in the order of W[mask], in every schema and coordinate
    # system (as the old exporter and generate_flow.save_ensemble write
    # them, and as readers such as VandV/test_mpm_adapter_principal.py
    # ::_surface_from_npz expect). With coords='log_stretch' only the
    # vertex columns are (ln λ_1, ln λ_3).
    if mesh_schema == "legacy":
        save_mesh_npz(path, verts, faces,
                      I1_flat=X1_2d[mask], I2_flat=X2_2d[mask],
                      W_flat=W_norm_2d[mask], mu0=mu0_MPa)
    else:
        save_mesh_npz(path, verts, faces,
                      I1_flat=X1_2d[mask], I2_flat=X2_2d[mask],
                      W_flat=W_norm_2d[mask], mu0=float(mu0_MPa) * 1e6,
                      mu0_units="Pa", coords=mesh_coords,
                      extra_meta=_jsonable(extra_meta))
    return path


def export_ensemble_meshes(W_all, X1_2d, X2_2d, mask, mu0_MPa, output_dir, *,
                           mesh_coords="log_stretch", mesh_schema="v2",
                           write_mean=True, extra_meta=None, verbose=True,
                           reference_patch=None, reference_patch_radii=REFERENCE_PATCH_RADII,
                           mesh_faces=None, export_unstructured=False):
    """
    Write ``sample_XXX.npz`` for every member of the (N, H, W) ensemble
    ``W_all`` (physical units, MPa) and, with ``write_mean``, the posterior
    mean of the members that are finite on the mask as ``sample_mean.npz``.

    mesh_coords  'log_stretch' (default): vertices (ln λ_1, ln λ_3, W/µ0), the
                 coordinates every reported curve uses; 'stretch' (legacy):
                 (λ_1, λ_3, W/µ0). The "I1"/"I2" keys hold the physical
                 stretches (λ_1, λ_3) in both cases.
    mesh_schema  'v2' (default): mu0 in Pa + mu0_units/coords/schema_version/
                 meta_json (contract C1); 'legacy': the old keys only, mu0 as
                 the bare MPa numeral (requires mesh_coords='stretch').
    reference_patch  'mooney' / 'nh': blend W/µ0 to a unit-modulus
                 Mooney-Rivlin fit / neo-Hookean energy within Hencky norm
                 reference_patch_radii of identity (apply_reference_patch);
                 'none': unchanged. None (default) = 'mooney' for schema v2 and
                 'none' for mesh_schema='legacy', so legacy files stay bitwise old.
    mesh_faces   'grid_bs': the stored faces are grid_triangulation's 'grid_bs'
                 triangulation of the vertices, the triangles ConstitutiveMeshModel
                 and the MPM loader query by default (every cell split along its
                 top-left/bottom-right diagonal, plus the hull-filling triangles);
                 'structured': build_structured_mesh's faces (the other diagonal,
                 no hull triangles; the loader re-triangulates the vertices either
                 way). None (default) = 'grid_bs' for schema v2 and 'structured'
                 for mesh_schema='legacy' (bitwise old). Schema-v2 meta_json
                 records "triangulation" (the face rule) and, for grid_bs,
                 "triangulation_info" (tie / sliver diagnostics).
    Returns dict(members=[paths], mean=path|None, mean_member_indices=[...],
    skipped=[indices]).
    """
    if mesh_coords not in MESH_COORDS:
        raise ValueError(f"mesh_coords must be one of {MESH_COORDS}")
    if mesh_schema not in MESH_SCHEMAS:
        raise ValueError(f"mesh_schema must be one of {MESH_SCHEMAS}")
    if mesh_schema == "legacy" and mesh_coords != "stretch":
        raise ValueError("mesh_schema='legacy' files carry no 'coords' key and are "
                         "read as physical stretches; use mesh_coords='stretch'")
    if reference_patch is None:
        reference_patch = "none" if mesh_schema == "legacy" else "mooney"
    if mesh_faces is None:
        mesh_faces = "structured" if mesh_schema == "legacy" else "grid_bs"
    mask = np.asarray(mask, dtype=bool)
    faces, tri_info = _mesh_faces(X1_2d, X2_2d, mask, mesh_coords, mesh_faces)
    common = dict(extra_meta or {})
    common.update({
        "representation": "principal_stretch",
        "vertex_columns": _VERTEX_COLUMNS[mesh_coords],
        "I1_I2_keys": ["lambda1", "lambda3"],   # physical stretches in every coords
        "W_stored": "W/mu0 (dimensionless); multiply by mu0 for energy density",
        "mu0_MPa": float(mu0_MPa),
        "grid_shape": list(mask.shape),
        "axis1_stretch": np.asarray(X1_2d)[:, 0],
        "axis3_stretch": np.asarray(X2_2d)[0, :],
        "reference_patch": reference_patch,
        "reference_patch_hencky_radii": ([float(r) for r in reference_patch_radii]
                                         if reference_patch != "none" else None),
        "triangulation": mesh_faces,
        "triangulation_info": tri_info,
    })
    saved, skipped = [], []
    for i, W_2d in enumerate(W_all):
        out_path = os.path.join(output_dir, f"sample_{i:03d}.npz")
        try:
            _save_one_mesh(out_path, W_2d, X1_2d, X2_2d, mask, mu0_MPa,
                           mesh_coords, mesh_schema,
                           dict(common, kind="member", member_index=i),
                           reference_patch, reference_patch_radii, faces=faces)
        except Exception as e:
            if verbose:
                print(f"  Sample {i}: mesh build failed ({e}), skipping")
            skipped.append(i)
            continue
        saved.append(out_path)

        if export_unstructured:
            try:
                from mesh_unstructured import UnstructuredConstitutiveMesh
                u_mesh = UnstructuredConstitutiveMesh.load_npz(out_path)
                u_path = os.path.join(output_dir, f"sample_{i:03d}_unstructured.npz")
                u_mesh.save_npz(u_path, extra_meta=dict(common, kind="member", member_index=i))
            except Exception as e:
                if verbose:
                    print(f"  Sample {i}: unstructured export failed ({e})")

    mean_path, mean_idx = None, []
    if write_mean:
        finite = np.array([np.all(np.isfinite(W[mask])) for W in W_all], dtype=bool)
        mean_idx = [int(i) for i in np.flatnonzero(finite)]
        if mean_idx:
            W_mean = np.mean(np.asarray(W_all, dtype=np.float64)[finite], axis=0)
            mean_path = os.path.join(output_dir, "sample_mean.npz")
            _save_one_mesh(mean_path, W_mean, X1_2d, X2_2d, mask, mu0_MPa,
                           mesh_coords, mesh_schema,
                           dict(common, kind="posterior_mean",
                                n_members=len(mean_idx),
                                excluded_nonfinite_members=[int(i) for i in np.flatnonzero(~finite)]),
                           reference_patch, reference_patch_radii, faces=faces)
            if export_unstructured:
                try:
                    from mesh_unstructured import UnstructuredConstitutiveMesh
                    u_mean_mesh = UnstructuredConstitutiveMesh.load_npz(mean_path)
                    u_mean_path = os.path.join(output_dir, "sample_mean_unstructured.npz")
                    u_mean_mesh.save_npz(u_mean_path, extra_meta=dict(common, kind="posterior_mean"))
                except Exception as e:
                    if verbose:
                        print(f"  Posterior mean unstructured export failed ({e})")
            if verbose:
                print(f"  Posterior mean of {len(mean_idx)} members -> {mean_path}")
        elif verbose:
            print("  Posterior mean not written: no member is finite on the mask")
    return {"members": saved, "mean": mean_path,
            "mean_member_indices": mean_idx, "skipped": skipped}


def resolve_corrector_backend(corrector_flag, corrector_backend):
    """--corrector_backend when given; otherwise 'bilinear' if the legacy
    --corrector flag is set (its old meaning) and 'none' by default.

    Changed meaning: an explicit --corrector_backend other than 'none' now
    runs that corrector on its own. Before 2026-09-25 --corrector_backend
    only chose the operator and nothing ran without --corrector, so an old
    command line with --corrector_backend {bilinear,mesh} but no --corrector
    exported uncorrected meshes; reproduce it with --corrector_backend none
    (or by dropping the flag). main() prints a notice in that case."""
    if corrector_backend is not None:
        return corrector_backend
    return "bilinear" if corrector_flag else "none"


def _float_or_auto(text):
    """argparse type: a float, or the string 'auto'."""
    return text if text == "auto" else float(text)


_PRINCIPAL_ONLY = ("{what} is in the {rep!r} representation: generate_rubber_ensemble exports "
                   "principal-stretch meshes (lambda_1, lambda_3) only; use "
                   "generate_flow.save_ensemble for invariant models")


def _db_representation(db_path):
    """Representation of the database at ``db_path`` (flow_utils.infer_representation)."""
    with np.load(db_path) as db:
        return infer_representation(db, os.path.dirname(os.path.abspath(db_path)))


def build_parser():
    """Command-line interface of main()."""
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--db_path", required=True)
    p.add_argument("--n_samples", type=int, default=50)
    p.add_argument("--n_steps", type=int, default=50,
                   help="ODE steps per sample (default 50, as every reported "
                        "Fig 7 cache; legacy exporter default 20).")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=None,
                   help="Optional torch seed for reproducibility.")
    p.add_argument("--treloar_data", choices=("primary", "legacy_synthetic"), default="primary",
                   help="Conditioning data: Treloar's 1944 primary tables, in-grid points "
                        "(default) or the pre-2026-09-25 invented arrays (legacy).")
    # Action A flags (Phase-0 ablation winners, see DIAGNOSTIC_REPORT §6.6 / O0.2)
    p.add_argument("--smooth_sigma", type=float, default=0.0,
                   help="Gaussian post-smoothing of each sampled W surface "
                        "(default 0.0 as in the published runs; legacy 0.8).")
    p.add_argument("--mesh_log_coords", action="store_true",
                   help="Legacy compatibility flag; no effect. Use --mesh_coords.")
    p.add_argument("--mesh_coords", choices=MESH_COORDS, default="log_stretch",
                   help="Vertex coordinates of the exported meshes and of the "
                        "mesh/mesh_ls corrector: 'log_stretch' (default, the "
                        "coordinates of every reported number) or 'stretch' (legacy).")
    p.add_argument("--mesh_schema", choices=MESH_SCHEMAS, default="v2",
                   help="'v2' (default): mu0 in Pa with mu0_units/coords/schema_version/"
                        "meta_json keys; 'legacy': bare MPa numeral, old keys only "
                        "(requires --mesh_coords stretch).")
    p.add_argument("--no_sample_mean", dest="write_mean", action="store_false", default=True,
                   help="Do not write sample_mean.npz (legacy output set).")
    p.add_argument("--reference_patch", choices=REFERENCE_PATCHES, default=None,
                   help="Default: 'mooney' for --mesh_schema v2, 'none' for legacy. "
                        "'mooney': blend W/mu0 near the undeformed state to a "
                        "unit-modulus Mooney-Rivlin fit of the surface (stress-free reference, "
                        "initial shear modulus mu0; see apply_reference_patch); 'nh': unit "
                        "neo-Hookean reference; 'none': legacy, surfaces unchanged.")
    p.add_argument("--mesh_faces", choices=MESH_FACES, default=None,
                   help="Stored faces. Default: 'grid_bs' for --mesh_schema v2 (the triangulation "
                        "the loader queries: every cell split along its top-left/bottom-right "
                        "diagonal, recorded in meta 'triangulation'), 'structured' for legacy "
                        "(build_structured_mesh's faces, the previous output).")
    p.add_argument("--reference_patch_radii", type=float, nargs=2, default=list(REFERENCE_PATCH_RADII),
                   metavar=("R_IN", "R_OUT"),
                   help="Hencky-norm radii of the reference patch: full reference below R_IN, "
                        "cosine taper to the learned surface at R_OUT (default 0.15 0.25).")
    p.add_argument("--s3_symmetrize", dest="s3_symmetrize", action="store_true", default=None,
                   help="Average W̃ over the 6 permutations of (λ_1, λ_2, λ_3) "
                        "before saving (Action A). Default since 2026-10-15; the flag is kept "
                        "for old command lines.")
    p.add_argument("--no_s3_symmetrize", dest="s3_symmetrize", action="store_false",
                   help="Export the members without the S3 average (legacy: the default "
                        "before 2026-10-15).")
    p.add_argument("--s3_mode", choices=S3_MODES, default="strict",
                   help="S3 stencil policy (see symmetrize_s3): 'strict' (default), "
                        "'renorm', or 'legacy' (zero-filled masked pixels averaged in). "
                        "Ignored with --no_s3_symmetrize.")
    # Sampler options (contract C4; off = bitwise legacy sampler)
    p.add_argument("--deconv_lambda", type=_float_or_auto, default=0.0,
                   help="Sampler-side deconvolution of the H1 velocity penalty: the "
                        "checkpoint's lambda_smooth (0.1 so far) or 'auto' to read it "
                        "(0 = off, default until validated).")
    p.add_argument("--readout_t", type=float, default=None,
                   help="Endpoint readout time, e.g. 0.96 (None = off, default).")
    # Inference-time corrector (contract C5)
    p.add_argument("--corrector", action="store_true",
                   help="Legacy alias: with no --corrector_backend, selects the "
                        "bilinear L-BFGS corrector (Option C).")
    p.add_argument("--corrector_backend", choices=("none", "bilinear", "mesh", "mesh_ls"),
                   default=None,
                   help="Corrector: 'none' (default; the 5-iteration L-BFGS corrector is "
                        "net-negative on held-out points), 'bilinear'/'mesh' (L-BFGS), "
                        "'mesh_ls' (Laplacian-regularised least squares through the "
                        "mesh operator). mesh/mesh_ls use --mesh_coords coordinates.")
    p.add_argument("--corrector_all_observations", action="store_true",
                   help="Legacy fitting to all observations, including held-out points; default uses conditioning only.")
    p.add_argument("--corrector_iters", type=int, default=3)
    p.add_argument("--corrector_anchor", type=float, default=1e8,
                   help="Tikhonov anchor weight γ (default 1e8 — keeps the "
                        "corrector as a local perturbation around U-Net prior).")
    p.add_argument("--corrector_iso", type=float, default=1.0)
    p.add_argument("--corrector_stress_uni", type=float, default=1.0)
    p.add_argument("--corrector_stress_ps", type=float, default=1.0)
    p.add_argument("--corrector_stress_eq", type=float, default=None,
                   help="Equibiaxial stress weight (default: the corrector's, 1.0 for "
                        "bilinear/mesh and 5.0 for mesh_ls).")
    p.add_argument("--corrector_smoothstep_lo", type=float, default=1.5)
    p.add_argument("--corrector_smoothstep_hi", type=float, default=2.2)
    p.add_argument("--corrector_ls_rho", type=float, default=1e4,
                   help="mesh_ls: Laplacian smoothness weight ρ on the correction, "
                        "(ρ/n)‖L(w − w0)‖² (inference_corrector.apply_inference_corrector).")
    p.add_argument("--corrector_ls_gamma", type=float, default=1.0,
                   help="mesh_ls: anchor (Tikhonov) weight γ, (γ/n)‖w − w0‖².")
    p.add_argument("--mesh_triangulation", choices=("grid_bs", "delaunay"), default=None,
                   help="Triangulation of the mesh / mesh_ls corrector's operators: grid_bs "
                        "(every cell split along its top-left/bottom-right diagonal) or delaunay "
                        "(legacy: qhull's round-off diagonals, the pre-2026-09-25 corrector). "
                        "Default: the process default, grid_bs unless $FLOW_MESH_TRIANGULATION "
                        "names another rule. Recorded in the pipeline meta.")
    p.add_argument("--corrector_ls_laplacian", choices=("index", "log"), default="index",
                   help="mesh_ls: graph Laplacian on grid indices (default) or on "
                        "log-stretch spacing.")
    # Audit fixes
    p.add_argument("--legacy-filter", dest="legacy_filter", action="store_true", default=False)
    p.add_argument("--mu0_method", type=str, default="nh_fit", choices=["nh_fit", "legacy_slope"])
    p.add_argument("--mu0", type=float, default=None, help="Override the estimated shear modulus (MPa)")
    p.add_argument("--no-mask-initial-noise", dest="mask_initial_noise", action="store_false", default=True)
    p.add_argument("--corrector_convention", type=str, default="path", choices=["path", "principal_diff"])
    p.add_argument("--export_unstructured", action="store_true", default=False,
                   help="Also export each ensemble member and sample_mean as an "
                        "unstructured simplicial mesh (.npz) precomputed for GPU queries.")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.mesh_schema == "legacy" and args.mesh_coords != "stretch":
        p.error("--mesh_schema legacy writes no 'coords' key, so its vertices are read as "
                "physical stretches: pass --mesh_coords stretch")
    # Strict S3 average by default (2026-10-15); --no_s3_symmetrize = legacy.
    s3_source = ("default" if args.s3_symmetrize is None else
                 "--s3_symmetrize" if args.s3_symmetrize else "--no_s3_symmetrize (legacy)")
    args.s3_symmetrize = True if args.s3_symmetrize is None else bool(args.s3_symmetrize)
    # The exporter writes principal-stretch meshes only (vertices (ln) lambda_1,
    # lambda_3, Hencky-norm reference patch, S3 average of the stretches).
    db_rep = _db_representation(args.db_path)
    if db_rep != "principal_stretch":
        p.error(_PRINCIPAL_ONLY.format(what=f"--db_path {args.db_path}", rep=db_rep))
    corrector_backend = resolve_corrector_backend(args.corrector, args.corrector_backend)
    if args.corrector_backend not in (None, "none") and not args.corrector:
        print(f"[corrector] NOTE: --corrector_backend {args.corrector_backend} now runs that "
              f"corrector without --corrector (before 2026-09-25 it did nothing on its own; "
              f"pass --corrector_backend none to reproduce such a run).")
    corrector_log = args.mesh_coords == "log_stretch"
    os.makedirs(args.output_dir, exist_ok=True)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        print(f"[seed] torch + numpy seeded with {args.seed}")

    # Conditioning: all 3 Treloar modes, every 3rd point
    tre = treloar_dict(args.treloar_data)
    uni, ps, equi = tre["uniaxial"], tre["pure_shear"], tre["equibiaxial"]
    uni_i = np.arange(0, len(uni["stretch"]), 3)
    ps_i = np.arange(0, len(ps["stretch"]), 3)
    equi_i = np.arange(0, len(equi["stretch"]), 3)

    experiment_data = [
        {"mode": "uniaxial", "stretch": uni["stretch"][uni_i],
         "stress": uni["stress"][uni_i], "stress_type": "nominal"},
        {"mode": "pure_shear", "stretch": ps["stretch"][ps_i],
         "stress": ps["stress"][ps_i], "stress_type": "nominal"},
        {"mode": "equibiaxial", "stretch": equi["stretch"][equi_i],
         "stress": equi["stress"][equi_i], "stress_type": "nominal"},
    ]

    print(f"Generating {args.n_samples} constitutive samples...")
    print(f"  Conditioning ({args.treloar_data} Treloar data): {len(uni_i)} + {len(ps_i)} + "
          f"{len(equi_i)} = {len(uni_i) + len(ps_i) + len(equi_i)} observations")
    print(f"  Sampler: n_steps={args.n_steps}, smooth_sigma={args.smooth_sigma}, "
          f"deconv_lambda={args.deconv_lambda}, readout_t={args.readout_t}")
    print(f"  Post-processing: s3_symmetrize={args.s3_symmetrize} ({s3_source}; "
          f"mode={args.s3_mode}), corrector_backend={corrector_backend}")
    print(f"  Export: mesh_coords={args.mesh_coords}, mesh_schema={args.mesh_schema}")

    results = generate_ensemble(
        checkpoint_path=args.checkpoint, db_path=args.db_path,
        experiment_data=experiment_data, n_samples=args.n_samples,
        sampling_method='conditioned', n_steps=args.n_steps,
        projection_mode='relaxed',
        projection_alpha_min=0.3, projection_alpha_max=1.0,
        final_hard_obs=True, smooth_sigma=args.smooth_sigma,
        deconv_lambda=args.deconv_lambda, readout_t=args.readout_t,
        device=args.device, verbose=True,
        legacy_filter=args.legacy_filter, mu0_method=args.mu0_method,
        mu0_override=args.mu0, mask_initial_noise=args.mask_initial_noise,
    )

    sampled_rep = _results_representation(results)
    if sampled_rep != "principal_stretch":
        p.error(_PRINCIPAL_ONLY.format(what=f"the checkpoint {args.checkpoint}", rep=sampled_rep))

    W_all = results["W_all"]          # (N, 64, 64) in physical units (W, MPa)
    mask = results["mask"]
    X1_2d = results["I1_2d"]          # λ1 grid (repurposed key name)
    X2_2d = results["I2_2d"]          # λ3 grid
    mu0 = results["observations"]["mu0"]

    print(f"  Estimated mu0: {mu0:.4f} MPa")
    print(f"  Generated: {len(W_all)} samples, acceptance rate: "
          f"{results['filter_stats']['acceptance_rate']:.1%}")

    # Action A: S₃ post-symmetrisation (after smoothing, before corrector)
    if args.s3_symmetrize:
        W_all = symmetrize_s3(W_all, X1_2d, X2_2d, mask, mode=args.s3_mode)
        print(f"[S₃] post-symmetrisation applied "
              f"(6-permutation average over (λ_1, λ_2, λ_3), mode={args.s3_mode})")

    # Inference corrector
    corrector_info = {"backend": "none", "applied": False}
    if corrector_backend != "none":
        from inference_corrector import apply_inference_corrector
        treloar_full = {m: {"stretch": np.asarray(tre[m]["stretch"]),
                            "stress": np.asarray(tre[m]["stress"])}
                        for m in ("uniaxial", "pure_shear", "equibiaxial")}
        if not args.corrector_all_observations:
            treloar_full = {d["mode"]: {"stretch": np.asarray(d["stretch"]),
                                       "stress": np.asarray(d["stress"])} for d in experiment_data}
        axis_dtype = np.float32 if corrector_backend == "bilinear" else np.float64
        L1ax_db = np.load(args.db_path)["I1_grid"].astype(axis_dtype)
        L3ax_db = np.load(args.db_path)["I2_grid"].astype(axis_dtype)
        print(f"[corrector] backend={corrector_backend} "
              f"(iters={args.corrector_iters}, γ_anchor={args.corrector_anchor}, "
              f"λ_iso={args.corrector_iso}, "
              f"ω=(uni={args.corrector_stress_uni}, ps={args.corrector_stress_ps}, "
              f"eq={args.corrector_stress_eq}), mesh_log_coords={corrector_log})")
        corr_kwargs = dict(
            n_iters=args.corrector_iters,
            lambda_anchor=args.corrector_anchor,
            lambda_iso_eq=args.corrector_iso,
            lambda_stress_uni=args.corrector_stress_uni,
            lambda_stress_ps=args.corrector_stress_ps,
            lambda_stress_eq=args.corrector_stress_eq,
            smoothstep_lo=args.corrector_smoothstep_lo,
            smoothstep_hi=args.corrector_smoothstep_hi,
            device=args.device, verbose=True,
            convention=args.corrector_convention,
            # Same coordinates as the exported mesh (and so as the MPM
            # adapter that reads it); ignored by the bilinear backend.
            backend=corrector_backend, mesh_log_coords=corrector_log,
        )
        if corrector_backend in ("mesh", "mesh_ls"):
            corr_kwargs["triangulation"] = args.mesh_triangulation
        if corrector_backend == "mesh_ls":
            corr_kwargs.update(ls_rho=args.corrector_ls_rho,
                               ls_gamma=args.corrector_ls_gamma,
                               ls_laplacian=args.corrector_ls_laplacian)
        W_all, corrector_info = apply_inference_corrector(
            W_all, L1ax_db, L3ax_db, mask, treloar_full, **corr_kwargs)

    # ── Sanity prints ───────────────────────────────────────────────────────
    n_nonfinite = int(np.sum(~np.isfinite(W_all[:, mask])))
    in_mask_total = int(W_all.shape[0] * int(mask.sum()))
    # W̃(1,1) gauge check
    i1 = int(np.argmin(np.abs(X1_2d[:, 0] - 1.0)))
    j1 = int(np.argmin(np.abs(X2_2d[0, :] - 1.0)))
    W11 = W_all[:, i1, j1]
    print(f"  W̃(1,1) gauge: mean={W11.mean():.4e}, std={W11.std():.4e}, "
          f"max|.|={np.max(np.abs(W11)):.4e}")
    print(f"  non-finite cells (in-mask): {n_nonfinite}/{in_mask_total}")

    # Provenance + the full option set (also stored in every mesh's meta_json)
    from run_manifest import sha256_file, collect_env_manifest
    _env = collect_env_manifest()
    corrector_coords = {"none": None, "bilinear": "grid_bilinear"}.get(
        corrector_backend, args.mesh_coords)
    if args.reference_patch is None:
        args.reference_patch = "none" if args.mesh_schema == "legacy" else "mooney"
    pipeline = {
        "smooth_sigma": float(args.smooth_sigma),
        "n_steps": int(args.n_steps),
        "deconv_lambda": args.deconv_lambda,   # float or 'auto' (resolved in sampling_config)
        "readout_t": None if args.readout_t is None else float(args.readout_t),
        # Kept for older readers: True iff the exported mesh is in log coords.
        "mesh_log_coords": bool(corrector_log),
        "mesh_log_coords_requested_legacy": bool(args.mesh_log_coords),
        "mesh_coords": args.mesh_coords,
        "mesh_schema": args.mesh_schema,
        "reference_patch": args.reference_patch,
        "reference_patch_hencky_radii": (list(args.reference_patch_radii)
                                         if args.reference_patch != "none" else None),
        "s3_symmetrize": bool(args.s3_symmetrize),
        "s3_mode": args.s3_mode if args.s3_symmetrize else None,
        # 'default' (on since 2026-10-15), '--s3_symmetrize' or '--no_s3_symmetrize (legacy)'
        "s3_symmetrize_source": s3_source,
        "corrector": corrector_backend != "none",
        "corrector_backend": corrector_backend,
        "corrector_coords": corrector_coords,
        "corrector_iters": int(args.corrector_iters) if corrector_backend != "none" else None,
        "corrector_anchor": float(args.corrector_anchor) if corrector_backend != "none" else None,
        "corrector_iso": float(args.corrector_iso) if corrector_backend != "none" else None,
        "corrector_stress_uni": float(args.corrector_stress_uni) if corrector_backend != "none" else None,
        "corrector_stress_ps":  float(args.corrector_stress_ps)  if corrector_backend != "none" else None,
        # None = the corrector's default (1.0 bilinear/mesh, 5.0 mesh_ls)
        "corrector_stress_eq":  (None if corrector_backend == "none" or args.corrector_stress_eq is None
                                 else float(args.corrector_stress_eq)),
        # rule of the mesh / mesh_ls corrector's operators (None: no mesh corrector)
        "corrector_triangulation": (corrector_info.get("triangulation")
                                    if corrector_backend in ("mesh", "mesh_ls") else None),
        "corrector_ls": ({"rho": float(args.corrector_ls_rho), "gamma": float(args.corrector_ls_gamma),
                          "laplacian": args.corrector_ls_laplacian}
                         if corrector_backend == "mesh_ls" else None),
        "treloar_data": args.treloar_data,
        "seed": int(args.seed) if args.seed is not None else None,
    }
    provenance = {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "db_sha256": sha256_file(args.db_path),
        "git_commit": _env["git"]["commit"], "git_dirty": _env["git"]["dirty"],
    }

    export = export_ensemble_meshes(
        W_all, X1_2d, X2_2d, mask, mu0, args.output_dir,
        mesh_coords=args.mesh_coords, mesh_schema=args.mesh_schema,
        write_mean=args.write_mean,
        extra_meta=dict(provenance, pipeline=pipeline),
        reference_patch=args.reference_patch,
        reference_patch_radii=tuple(args.reference_patch_radii),
        mesh_faces=args.mesh_faces,
        export_unstructured=args.export_unstructured)
    saved = export["members"]

    # Metadata
    meta = {
        **provenance,
        "hostname": _env["hostname"], "created_utc": _env["timestamp_utc"],
        "filter_stats": {k: (v if not hasattr(v, "tolist") else v.tolist())
                         for k, v in results["filter_stats"].items() if k != "be_worst"},
        "sampling_config": results.get("sampling_config"),
        "stress_convention": args.corrector_convention,
        "corrector_backend": corrector_backend,
        "corrector_targets": "all_observations" if args.corrector_all_observations else "conditioning_only",
        "corrector_info": corrector_info,
        "corrector_coordinate_system": corrector_coords,
        # Mesh coordinates are recorded separately from the corrector's.
        "mesh_coordinate_system": ("log_principal_stretches" if corrector_log
                                   else "physical_principal_stretches"),
        "mesh": {
            "coords": args.mesh_coords,
            "vertex_columns": _VERTEX_COLUMNS[args.mesh_coords],
            "schema": args.mesh_schema,
            "schema_version": 2 if args.mesh_schema == "v2" else 1,
            "mu0_in_file": ("Pa (mu0_units='Pa')" if args.mesh_schema == "v2"
                            else "MPa numeral, no units key (legacy)"),
            "W_stored": "W/mu0",
            "members": [os.path.basename(s) for s in saved],
            "skipped_members": export["skipped"],
            "sample_mean": (os.path.basename(export["mean"]) if export["mean"] else None),
            "sample_mean_n_members": len(export["mean_member_indices"]),
        },
        "n_samples_requested": args.n_samples,
        "n_samples_saved": len(saved),
        "mu0_MPa": float(mu0),
        "mu0_Pa": float(mu0) * 1e6,
        "representation": "principal_stretch",
        "conditioning": {
            "treloar_data": args.treloar_data,
            "uniaxial_n": int(len(uni_i)),
            "pure_shear_n": int(len(ps_i)),
            "equibiaxial_n": int(len(equi_i)),
            "indices": {"uniaxial": uni_i, "pure_shear": ps_i, "equibiaxial": equi_i},
        },
        "checkpoint": args.checkpoint,
        "db_path": args.db_path,
        # Pipeline-version fingerprint (for downstream auditing)
        "pipeline": pipeline,
        "cli_args": vars(args),
        "gauge_W11_mean": float(W11.mean()),
        "gauge_W11_std":  float(W11.std()),
        "non_finite_in_mask": n_nonfinite,
    }
    with open(os.path.join(args.output_dir, "ensemble_metadata.json"), "w") as f:
        json.dump(_jsonable(meta), f, indent=2)

    print(f"\nSaved {len(saved)} meshes to {args.output_dir}/")
    print(f"Metadata: {args.output_dir}/ensemble_metadata.json")
    return meta


if __name__ == "__main__":
    main()
