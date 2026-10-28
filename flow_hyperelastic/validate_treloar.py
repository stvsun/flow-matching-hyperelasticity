"""
Validate flow matching model against Treloar's classic rubber data.

Uses Treloar (1944) uniaxial tension data for vulcanized natural rubber
as conditioning, generates W(I1,I2) landscapes, and compares predicted
stress-stretch response against the full experimental curve.

Also runs biaxial prediction (no biaxial conditioning) to test the model's
ability to extrapolate to unseen deformation modes.

The CLI evaluates in the representation of the sampled ensemble (the
database's (I1, I2) or (lambda1, lambda3) grid; principal stretches with the
log-stretch mesh, the harness evaluator) and scores only held-out points:
the uniaxial points that did not condition (index % 3 != 0) and all
equibiaxial points, with stretch >= 1.1; points outside the evaluator's hull
are excluded and counted. ``--legacy_scoring`` restores the scoring before
2026-10-15 (invariant coordinates whatever the database, max error of the
ensemble mean on a dense lambda grid against the interpolated table, i.e.
conditioning points included; all-NaN for principal-stretch models). The
manuscript's Treloar numbers come from ``experiment_v2.py --suites T``.

Usage (on Euler):
    CUDA_VISIBLE_DEVICES=0 python validate_treloar.py \
        --checkpoint ../artifacts/flow_checkpoints_2000ep/checkpoint_best.pt \
        --db_path ../hyperelastic_database/hyperelastic_db.npz \
        --output_dir ../artifacts/treloar_validation
"""

import argparse, os, json
import warnings
import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from generate_flow import load_checkpoint, generate_ensemble
from mesh_output import build_structured_mesh, ConstitutiveMeshModel
from flow_utils import denormalize_W, infer_representation
from admissibility import filter_admissibility
import grid_triangulation
from stress_formulas import (
    MODES, mode_coords, mode_stretches,
    nominal_stress_coeffs, nominal_stress_from_reduced,
    nominal_stress_from_invariants,
)
from treloar_cv import DEFAULT_MIN_SCORE_STRETCH as METRIC_LAM_MIN

try:  # scipy >= 1.8 exports QhullError from scipy.spatial, older ones from scipy.spatial.qhull
    from scipy.spatial import QhullError
except ImportError:  # pragma: no cover - depends on the scipy version
    from scipy.spatial.qhull import QhullError

# Failures of a degenerate admissible region (no, too few or collinear mesh
# vertices) that compute_stress_predictions reports as an all-NaN curve.
# Every other exception (a data_C of the wrong width, an unknown
# triangulation, a bad convention, ...) is a programming error and propagates.
DEGENERATE_MESH_ERRORS = (QhullError, ValueError)

# ===================================================================
# Treloar (1944) experimental data — vulcanized natural rubber
# Uniaxial tension: stretch ratio vs nominal (engineering) stress in MPa
# Source: Treloar, L.R.G. (1944) Trans. Faraday Soc. 40, 59-70
# ===================================================================

from treloar_data import (  # noqa: E402,F401 — canonical location
    TRELOAR_UNIAXIAL, TRELOAR_PURE_SHEAR, TRELOAR_EQUIBIAXIAL,
)


def smooth_W_tikhonov_dct(W_2d, mask, alpha):
    """
    2-D Tikhonov smoothing of a scalar field on a regular grid via DCT.

    Solves, in the DCT-II basis:

        min_W  ‖W − W_noisy‖² + α · ‖Δ W‖²

    which has closed-form diagonal solution

        Ŵ_{ij}  ←  Ŵ_noisy_{ij} / (1 + α · (L_i + L_j)²)

    where L_k = 4 sin²(π k / (2N)) are the eigenvalues of the discrete
    Laplacian under Neumann boundary conditions. α = 0 is a no-op;
    larger α is stronger smoothing (removes higher-frequency detail).

    The admissibility mask is non-rectangular, so the masked-out pixels
    are first filled with their nearest valid neighbour (distance
    transform) to avoid DCT ringing against zeros.

    Cost: two N²-point DCTs, O(N² log N) per surface — trivially cheap.
    """
    if alpha <= 0.0:
        return W_2d

    from scipy.fft import dctn, idctn
    from scipy.ndimage import distance_transform_edt

    H, W = W_2d.shape
    # Nearest-neighbour fill for the masked-out region
    if mask is not None and not mask.all():
        _, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
        W_filled = W_2d[iy, ix]
    else:
        W_filled = W_2d.copy()

    # Neumann-BC Laplacian eigenvalues
    L_i = 4.0 * np.sin(np.pi * np.arange(H) / (2.0 * H)) ** 2
    L_j = 4.0 * np.sin(np.pi * np.arange(W) / (2.0 * W)) ** 2
    L2 = (L_i[:, None] + L_j[None, :]) ** 2  # (H, W)

    Fhat = dctn(W_filled, norm='ortho')
    Fhat_filt = Fhat / (1.0 + alpha * L2)
    W_smooth = idctn(Fhat_filt, norm='ortho')

    return W_smooth.astype(W_2d.dtype)


def build_vertex_gradient_matrices(points_2d, simplices):
    """
    Linear operators for per-vertex averaged ∂W/∂x1, ∂W/∂x2 on a
    Delaunay triangulation.

    Returns:
        G_x1: sparse (V, V) such that G_x1 @ W_vertices = vtx_dW_dI1
        G_x2: sparse (V, V) such that G_x2 @ W_vertices = vtx_dW_dI2

    These are the same quantities ``ConstitutiveMeshModel._precompute_gradients``
    computes, but expressed as *linear operators* so data-fidelity
    observations on stress become linear constraints on vertex W values.
    One-time construction from mesh geometry alone (W values do not
    enter).
    """
    import scipy.sparse as sp
    V = int(len(points_2d))
    simplices = np.asarray(simplices)
    pa = points_2d[simplices[:, 0]].astype(np.float64)
    pb = points_2d[simplices[:, 1]].astype(np.float64)
    pc = points_2d[simplices[:, 2]].astype(np.float64)
    det = (pb[:, 0] - pa[:, 0]) * (pc[:, 1] - pa[:, 1]) \
        - (pc[:, 0] - pa[:, 0]) * (pb[:, 1] - pa[:, 1])
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)
    # Per-face linear-gradient coefficients:
    # grad_x1_f = w_x1[f,0]*W_a + w_x1[f,1]*W_b + w_x1[f,2]*W_c   (col == face vertex)
    w_x1 = np.stack([(pb[:, 1] - pc[:, 1]) / det,
                     (pc[:, 1] - pa[:, 1]) / det,
                     (pa[:, 1] - pb[:, 1]) / det], axis=1)  # (F, 3)
    w_x2 = np.stack([(pc[:, 0] - pb[:, 0]) / det,
                     (pa[:, 0] - pc[:, 0]) / det,
                     (pb[:, 0] - pa[:, 0]) / det], axis=1)

    v_counts = np.maximum(np.bincount(simplices.ravel(), minlength=V), 1).astype(np.float64)

    # For each (row_vertex_slot, col_vertex_slot) pair in (a, b, c) × (a, b, c),
    # add a batch of entries: row=simplices[:, row_slot], col=simplices[:, col_slot],
    # value=w_x?[:, col_slot] / v_counts[row_vertex].
    rows = []; cols = []; d1 = []; d2 = []
    for row_slot in range(3):
        row_inds = simplices[:, row_slot]
        inv_count = 1.0 / v_counts[row_inds]
        for col_slot in range(3):
            rows.append(row_inds)
            cols.append(simplices[:, col_slot])
            d1.append(w_x1[:, col_slot] * inv_count)
            d2.append(w_x2[:, col_slot] * inv_count)
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    d1 = np.concatenate(d1);     d2 = np.concatenate(d2)
    G_x1 = sp.coo_matrix((d1, (rows, cols)), shape=(V, V)).tocsr()
    G_x2 = sp.coo_matrix((d2, (rows, cols)), shape=(V, V)).tocsr()
    return G_x1, G_x2


def _mode_path(mode, lam, representation):
    """(x1, x2, l1, l3) for each stress mode, matching compute_stress_predictions.

    (x1, x2) are the grid coordinates of the path point — (λ_1, λ_3) or
    (I_1, I_2) — and (l1, l3) the principal stretches, both taken from
    :mod:`stress_formulas`.
    """
    x1, x2 = mode_coords(mode, lam, representation)
    l1, _, l3 = mode_stretches(mode, lam)
    return x1, x2, l1, l3


def _stress_row_coeffs(mode, lam, representation, convention="path"):
    """
    For a given observation (mode, lam), return the two scalars (c_x1, c_x2)
    such that  P = c_x1 * (∂W/∂x1) + c_x2 * (∂W/∂x2)
    at the path point. Used to assemble rows of the stress-constraint
    matrix C as  C_row = c_x1 * (barycentric combo of G_x1 rows)
                       + c_x2 * (barycentric combo of G_x2 rows).

    principal_stretch: ``stress_formulas.nominal_stress_coeffs`` under the
        given ``convention`` ('path' canonical; 'principal_diff' legacy
        (λ_1 W_1 − λ_3 W_3)/λ_1 — identical on isotropic surfaces).
    invariant: the two linear coefficients of
        ``stress_formulas.nominal_stress_from_invariants``,
        P = 2 (λ − ...) (∂W/∂I_1 + k ∂W/∂I_2).
    """
    if representation == "principal_stretch":
        return nominal_stress_coeffs(lam, mode, convention)
    # P is linear in (∂W/∂I_1, ∂W/∂I_2): extract the coefficients directly.
    c_x1 = nominal_stress_from_invariants(1.0, 0.0, lam, mode)
    c_x2 = nominal_stress_from_invariants(0.0, 1.0, lam, mode)
    return c_x1, c_x2


def build_stress_constraint_matrix(points_2d, simplices, G_x1, G_x2, tri,
                                    obs_list, representation="principal_stretch",
                                    convention="path"):
    """
    Build the sparse stress observation matrix C such that C @ W = P_at_obs
    for every Treloar observation in ``obs_list``.

    Args:
        points_2d: (V, 2) vertex 2-D coords.
        simplices: (F, 3) Delaunay simplices (used for mesh), referenced via `tri`.
        G_x1, G_x2: sparse (V, V) matrices from ``build_vertex_gradient_matrices``.
        tri: triangulation of ``points_2d`` whose ``simplices`` are
             ``simplices`` (grid_triangulation.GridTriangulation, e.g.
             ``triangulate(points_2d).simplices``, or a scipy Delaunay object)
             for point-in-simplex queries.
        obs_list: list of dicts with keys
                  'mode'   : 'uniaxial' | 'pure_shear' | 'equibiaxial'
                  'lams'   : np.ndarray (n_points_mode,)
                  'stresses' : np.ndarray (n_points_mode,)
        representation: 'principal_stretch' or 'invariant'
        convention: nominal-stress convention for the principal-stretch
                  representation ('path' | 'adapter' | 'principal_diff'),
                  see ``stress_formulas.nominal_stress_coeffs``.

    Returns:
        C: sparse (N_obs, V)
        P: np.ndarray (N_obs,)  — stacked observed stresses
        keep_idx: np.ndarray (N_obs,) — which entries in the expanded
                  (mode, lam) list landed inside the mesh (others dropped):
                  row r of C and P is entry keep_idx[r] of the list of every
                  observation, obs_list order then ``lams`` order.
    """
    import scipy.sparse as sp
    rows_C = []
    P_list = []
    keep_list = []
    entry = -1   # position in the expanded (mode, lam) list, kept or not
    # Inverse-bary cache: for each obs point, we need barycentric coords in its simplex.
    for obs in obs_list:
        mode = obs["mode"]
        lams = np.asarray(obs["lams"])
        stresses = np.asarray(obs["stresses"])
        for j in range(len(lams)):
            entry += 1
            lam = float(lams[j])
            x1, x2, _l1, _l3 = _mode_path(mode, lam, representation)
            pt = np.array([[x1, x2]])
            s = int(tri.find_simplex(pt)[0])
            if s < 0:
                continue
            vi = tri.simplices[s]  # (3,) vertex indices
            # Barycentric coords at pt w.r.t. simplex vi
            T = tri.transform[s, :2, :2]   # 2x2
            r = tri.transform[s, 2]         # 2
            b12 = T @ (pt.ravel() - r)
            bary = np.array([b12[0], b12[1], 1.0 - b12[0] - b12[1]])
            # Stress row: c_x1 * (bary @ G_x1[vi, :]) + c_x2 * (bary @ G_x2[vi, :])
            c_x1, c_x2 = _stress_row_coeffs(mode, lam, representation, convention)
            # Extract 3 rows of G_x1 and G_x2 at indices vi; weight by bary, then scale.
            g1_rows = G_x1[vi, :]                       # (3, V) sparse
            g2_rows = G_x2[vi, :]                       # (3, V)
            row_vec = c_x1 * (sp.csr_matrix(bary) @ g1_rows) \
                    + c_x2 * (sp.csr_matrix(bary) @ g2_rows)      # (1, V)
            rows_C.append(row_vec)
            P_list.append(stresses[j])
            keep_list.append(entry)
    if not rows_C:
        return None, None, np.array([], dtype=int)
    C = sp.vstack(rows_C).tocsr()
    P = np.asarray(P_list, dtype=np.float64)
    return C, P, np.asarray(keep_list, dtype=int)


def smooth_W_graph_laplacian_with_data(
    verts, faces, W_vertices, alpha,
    C=None, P=None, beta=0.0,
    use_biharmonic=True, use_cotangent=False,
):
    """
    Same as ``smooth_W_graph_laplacian`` but with an optional data-
    fidelity term:

        min_W  ‖W − W_noisy‖²  +  α · E_smooth(W)  +  β · ‖C W − P‖²

    Closed form:  (I + α K + β CᵀC) W  =  W_noisy + β Cᵀ P.

    α=0, β=0 is a no-op; set C=None or β=0 to skip data fidelity.
    """
    if alpha <= 0.0 and (C is None or beta <= 0.0):
        return W_vertices

    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    V = int(len(verts))
    faces = np.asarray(faces)
    ei = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]]).astype(np.int64)
    ej = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]]).astype(np.int64)

    if use_cotangent:
        pts = np.asarray(verts[:, :2], dtype=np.float64)
        a = pts[faces[:, 0]]; b = pts[faces[:, 1]]; c = pts[faces[:, 2]]
        def _cot(u, v):
            cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            dot = (u * v).sum(axis=1)
            return dot / np.maximum(np.abs(cross), 1e-12)
        cot_a = _cot(b - a, c - a)
        cot_b = _cot(a - b, c - b)
        cot_c = _cot(a - c, b - c)
        w = np.concatenate([cot_c, cot_a, cot_b]) * 0.5
    else:
        w = np.ones(len(ei), dtype=np.float64)
    A_rows = np.concatenate([ei, ej])
    A_cols = np.concatenate([ej, ei])
    A_data = np.concatenate([w, w])
    A = sp.coo_matrix((A_data, (A_rows, A_cols)), shape=(V, V)).tocsr()

    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sp.diags(deg) - A
    K = L @ L if use_biharmonic else L

    M = sp.eye(V) + (alpha * K if alpha > 0 else 0.0)
    rhs = np.asarray(W_vertices, dtype=np.float64).copy()
    if C is not None and beta > 0.0 and P is not None:
        M = M + beta * (C.T @ C)
        rhs = rhs + beta * (C.T @ P)

    W_smooth = spsolve(M.tocsc(), rhs)
    return W_smooth.astype(np.asarray(W_vertices).dtype)


def smooth_W_graph_laplacian(verts, faces, W_vertices, alpha,
                              use_biharmonic=False, use_cotangent=False):
    """
    Graph-Laplacian Tikhonov smoothing on a triangulated mesh.

    Solves, in closed form,

        min_W  ||W - W_noisy||^2  +  alpha * E(W)

    where the smoothness energy E is one of:

        use_biharmonic=False:   E(W) = W^T L W           (Dirichlet)
        use_biharmonic=True:    E(W) = W^T L^2 W         (thin-plate spline)

    and L is either the uniform graph Laplacian (use_cotangent=False)
    or the cotangent-weighted discrete Laplace-Beltrami operator
    (use_cotangent=True — the geometric thing; identical to uniform
    when triangles are congruent right-isoceles).

    Args:
        verts:        (V, 2+) mesh vertex coords; only connectivity used
        faces:        (F, 3) triangle vertex indices
        W_vertices:   (V,) per-vertex W values (noisy)
        alpha:        regularization strength. 0 = no smoothing.
        use_biharmonic:  use L^2 (curvature penalty, TPS-like) vs L (slope)
        use_cotangent:   use discrete Laplace-Beltrami weights

    Returns:
        W_smooth:     (V,) smoothed per-vertex W

    Cost: one sparse solve O(V) with ~6 (L) or ~36 (L^2) nonzeros/row.
    For V~4000 this is <1 ms.
    """
    if alpha <= 0.0:
        return W_vertices

    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    V = int(len(verts))
    faces = np.asarray(faces)

    # Build symmetric edge list from triangle faces.
    ei = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]]).astype(np.int64)
    ej = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]]).astype(np.int64)

    if use_cotangent:
        # Per-triangle cotangent-of-opposite-angle weight for each edge.
        # Standard discrete Laplace-Beltrami formula:
        #   w_{ij} = (cot a_{ij} + cot b_{ij}) / 2
        # summed across the two triangles sharing edge (i,j).
        pts = np.asarray(verts[:, :2], dtype=np.float64)
        a = pts[faces[:, 0]]; b = pts[faces[:, 1]]; c = pts[faces[:, 2]]
        def _cot(u, v):
            d = u - v
            cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            dot = (u * v).sum(axis=1)
            return dot / np.maximum(np.abs(cross), 1e-12)
        # angle opposite each edge
        cot_a = _cot(b - a, c - a)  # angle at a, opposite edge (b,c)
        cot_b = _cot(a - b, c - b)
        cot_c = _cot(a - c, b - c)
        w = np.concatenate([cot_c, cot_a, cot_b]) * 0.5
    else:
        w = np.ones(len(ei), dtype=np.float64)

    # Symmetric adjacency matrix (sum contributions from each direction)
    A_rows = np.concatenate([ei, ej])
    A_cols = np.concatenate([ej, ei])
    A_data = np.concatenate([w, w])
    A = sp.coo_matrix((A_data, (A_rows, A_cols)), shape=(V, V)).tocsr()

    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sp.diags(deg) - A

    K = L @ L if use_biharmonic else L
    M = sp.eye(V) + alpha * K
    W_smooth = spsolve(M.tocsc(), np.asarray(W_vertices, dtype=np.float64))
    return W_smooth.astype(np.asarray(W_vertices).dtype)


def compute_stress_predictions(W_2d, X1_2d, X2_2d, mask, lam_test,
                                mode='uniaxial', representation='invariant',
                                enforce_monotone=False, smooth_alpha=0.0,
                                graph_smooth_alpha=0.0, graph_biharmonic=False,
                                graph_cotangent=False,
                                data_C=None, data_P=None, data_beta=0.0,
                                mesh_log_coords=False, convention="path",
                                triangulation=None, return_info=False):
    """
    Compute nominal stress at test stretches from a W grid.

    Supports two representations:
      - 'invariant': X1_2d=I1_2d, X2_2d=I2_2d (original)
      - 'principal_stretch': X1_2d=lambda1_2d, X2_2d=lambda3_2d

    For the principal-stretch representation, the mesh vertices are
    (lambda1, lambda3, W). Queries return (W, dW/dlambda1, dW/dlambda3)
    directly, eliminating the invariant chain rule.

    Path kinematics and the nominal-stress formulas come from
    :mod:`stress_formulas` (``mode_coords``, ``nominal_stress_from_invariants``,
    ``nominal_stress_from_reduced``). ``convention`` selects the
    principal-stretch nominal-stress convention ('path' canonical,
    'principal_diff' legacy); it is ignored for the invariant representation.

    If ``smooth_alpha > 0``, apply a 2-D Tikhonov DCT smoother to the
    W grid *before* mesh construction. Attenuates grid-scale noise in
    the generated W surface (the per-sample wiggles that widened the
    Fig 7 95% CI band). α≈0.05–0.5 is a reasonable range.

    If ``graph_smooth_alpha > 0``, apply a graph-Laplacian Tikhonov
    smoother to the *mesh* vertex values, right after mesh construction
    and right before the constitutive query. Respects the admissibility
    boundary by construction (only smooths over actual mesh edges).
    use_biharmonic=True gives TPS-like behaviour (curvature penalty);
    False gives plain Laplacian (slope penalty).

    If ``enforce_monotone=True``, the returned stress array is the
    nearest non-decreasing projection of the raw stress (via isotonic
    regression). Guarantees no sign flips of dP/dλ in the output.
    All four knobs compose: raster DCT removes noise pre-mesh, graph-L
    removes noise on the actual mesh, isotonic removes residual stress
    sign flips.

    ``triangulation`` (None = the process default, 'grid_bs' | 'delaunay')
    is passed to ConstitutiveMeshModel; the in-hull test uses the same
    triangulation (it is affine-invariant, so it only matters at round-off).
    'delaunay' reproduces the previous results bit for bit.

    Failures: a degenerate admissible region (DEGENERATE_MESH_ERRORS: qhull
    cannot triangulate no, too few or collinear vertices) gives an all-NaN
    curve and a RuntimeWarning; points outside the mesh hull are NaN. Any
    other exception propagates (before 2026-10-15 every exception, e.g. a
    data_C whose width is not the number of mesh vertices, silently gave
    NaN). ``return_info=True`` returns ``(P, info)`` with info =
    {'mesh_failed', 'mesh_error', 'n_points', 'n_out_of_hull'} so callers
    can count failed members instead of averaging over them.
    """
    info = {"mesh_failed": False, "mesh_error": None,
            "n_points": int(len(lam_test)), "n_out_of_hull": 0}
    # Programming errors are raised here, never turned into a NaN curve.
    if triangulation is not None:
        grid_triangulation.resolve_rule(triangulation)
    if data_C is not None and data_beta > 0.0:
        n_vertices = int(np.count_nonzero(mask))
        if data_C.shape[1] != n_vertices:
            raise ValueError(f"data_C has {data_C.shape[1]} columns, the mesh has "
                             f"{n_vertices} vertices (admissible pixels)")
        if data_P is not None and len(data_P) != data_C.shape[0]:
            raise ValueError(f"data_P has {len(data_P)} entries, data_C {data_C.shape[0]} rows")
    if smooth_alpha > 0.0:
        W_2d = smooth_W_tikhonov_dct(W_2d, mask, smooth_alpha)
    # Log-coordinate mesh is only meaningful in principal-stretch space
    # where the grid coordinates are positive stretches (X1_2d = λ_1,
    # X2_2d = λ_3). It uniformises triangle size across a log-spaced
    # grid (e.g. the log-Hencky 80×80 DB).
    use_log_mesh = bool(mesh_log_coords) and representation == 'principal_stretch'
    try:
        verts, faces = build_structured_mesh(
            X1_2d, X2_2d, W_2d, mask, log_transform=use_log_mesh)
        if graph_smooth_alpha > 0.0 or (data_C is not None and data_beta > 0.0):
            if np.ndim(faces) != 2 or len(faces) == 0:
                raise ValueError("degenerate admissible region: the structured mesh has no faces")
            W_smooth = smooth_W_graph_laplacian_with_data(
                verts, faces, verts[:, 2], graph_smooth_alpha,
                C=data_C, P=data_P, beta=data_beta,
                use_biharmonic=graph_biharmonic,
                use_cotangent=graph_cotangent,
            )
            verts = verts.copy()
            verts[:, 2] = W_smooth
        cmm = ConstitutiveMeshModel(verts, faces, mu0=1.0, triangulation=triangulation)
    except DEGENERATE_MESH_ERRORS as exc:
        info["mesh_failed"] = True
        info["mesh_error"] = f"{type(exc).__name__}: {exc}"
        warnings.warn("compute_stress_predictions: degenerate admissible region "
                      f"({info['mesh_error']}); returning an all-NaN curve",
                      RuntimeWarning, stacklevel=2)
        P = np.full(len(lam_test), np.nan)
        return (P, info) if return_info else P

    # In-hull test with the model's own triangulation of verts[:, :2] (for
    # 'delaunay' this is the Delaunay(verts[:, :2]) the test used before).
    tri = cmm.tri
    P = np.full(len(lam_test), np.nan)

    if mode not in MODES:
        return (P, info) if return_info else P  # unknown mode: all-NaN, as before

    for k, lam in enumerate(lam_test):
        # Grid coordinates of the path point: (λ_1, λ_3) or (I_1, I_2).
        x1, x2 = mode_coords(mode, lam, representation)
        if representation != 'invariant':
            l1_path, _, l3_path = mode_stretches(mode, lam)
            # If the mesh was built in ε = log λ coordinates, query
            # points must be transformed the same way.
            if use_log_mesh:
                x1, x2 = np.log(l1_path), np.log(l3_path)

        if tri.find_simplex(np.array([[x1, x2]]))[0] < 0:
            info["n_out_of_hull"] += 1
            continue

        _, dW_dx1, dW_dx2 = cmm.query(x1, x2)
        if representation == 'invariant':
            # P = 2 (λ − ...) (∂W/∂I_1 + k ∂W/∂I_2)
            P[k] = nominal_stress_from_invariants(dW_dx1, dW_dx2, lam, mode)
        else:  # principal_stretch
            # Principal-stretch nominal stress from the reduced-energy
            # derivatives (∂W̃/∂λ_1, ∂W̃/∂λ_3), W̃(λ_1, λ_3) with
            # λ_2 = 1/(λ_1 λ_3) implicit; see stress_formulas.nominal_stress_coeffs.
            #
            # ── actual-λ mesh ──────────────────────────────────────
            #   dW_dx1 = ∂W̃/∂λ_1,  dW_dx2 = ∂W̃/∂λ_3  (used as is)
            # ── ε-space mesh (Option B) ────────────────────────────
            #   dW_dx1 = ∂W̃/∂ε_1 = λ_1 · ∂W̃/∂λ_1
            #   dW_dx2 = ∂W̃/∂ε_3 = λ_3 · ∂W̃/∂λ_3
            #   so ∂W̃/∂λ_k = (∂W̃/∂ε_k) / λ_k before the chain rule;
            #   with the 'path' convention this reproduces e.g.
            #   uniaxial P = (1/λ)[∂W̃/∂ε_1 − ½ ∂W̃/∂ε_3].
            if use_log_mesh:
                W1, W3 = dW_dx1 / l1_path, dW_dx2 / l3_path
            else:
                W1, W3 = dW_dx1, dW_dx2
            P[k] = nominal_stress_from_reduced(W1, W3, lam, mode, convention)

    if enforce_monotone:
        # Isotonic projection: nearest non-decreasing sequence in L2 sense.
        # Safety net guaranteeing no sign flips of dP/dλ in the reported
        # stress, regardless of residual training-time monotonicity
        # violations in the sampled W.
        finite = np.isfinite(P)
        if finite.sum() >= 2:
            try:
                from sklearn.isotonic import IsotonicRegression
            except ImportError as exc:
                raise ImportError(
                    "compute_stress_predictions(enforce_monotone=True) needs scikit-learn "
                    "(sklearn.isotonic.IsotonicRegression), an optional dependency that "
                    "flow_hyperelastic/requirements.txt does not install: "
                    "pip install scikit-learn") from exc
            lam_fin = np.asarray(lam_test)[finite]
            P_fin = P[finite]
            iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
            P[finite] = iso.fit_transform(lam_fin, P_fin)
    return (P, info) if return_info else P


def heldout_metrics(P_ens, P_true):
    """Max / mean relative error of the ensemble-mean curve at scored points.

    ``P_ens``: (members, points) predicted stresses, NaN where the evaluator
    gave none; ``P_true``: (points,). Points where no member has a finite
    prediction (outside the evaluator's hull) are excluded and counted
    (n_excluded). A member that is non-finite at a retained point (a failed
    mesh, a NaN surface) makes both metrics unavailable (None) instead of
    being dropped from the mean, as in experiment_v2.ensemble_metrics. Scale:
    max |P_true| over the retained points.
    """
    P_ens = np.atleast_2d(np.asarray(P_ens, dtype=np.float64))
    P_true = np.asarray(P_true, dtype=np.float64)
    retained = np.any(np.isfinite(P_ens), axis=0) & np.isfinite(P_true)
    invalid = ~np.all(np.isfinite(P_ens[:, retained]), axis=1)
    out = {"n_points": int(P_true.size), "n_scored": int(retained.sum()),
           "n_excluded": int(P_true.size - retained.sum()),
           "n_members": int(P_ens.shape[0]), "invalid_members": int(invalid.sum()),
           "E_P_max": None, "E_P_mean": None}
    if not retained.any() or invalid.any():
        return out
    err = np.abs(P_ens[:, retained].mean(axis=0) - P_true[retained])
    scale = max(float(np.abs(P_true[retained]).max()), 1e-8)
    out["E_P_max"] = float(err.max() / scale)
    out["E_P_mean"] = float(err.mean() / scale)
    return out


def _json_safe(obj):
    """Copy of ``obj`` with non-finite floats as None (strict JSON)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _nan_stats(P_ens):
    """nanmean / nanstd over members (curves for the plots; all-NaN columns stay NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(P_ens, axis=0), np.nanstd(P_ens, axis=0)


def score_treloar_ensemble(W_ensemble, mu0, X1_2d, X2_2d, mask, representation, cond_idx,
                           legacy_scoring=False, treloar=None, equi=None):
    """Uniaxial (held-out points) and equibiaxial (unseen mode) scores of an ensemble.

    ``W_ensemble``: (members, H, W) physical W [MPa] on the database grid
    (X1_2d, X2_2d) of ``representation``; the evaluator receives W/mu0 and its
    stresses are scaled back by mu0. ``cond_idx``: the uniaxial table indices
    that conditioned the ensemble.

    Default: compute_stress_predictions in ``representation`` (the log-stretch
    mesh for principal stretches, as the harness), scored with
    heldout_metrics at the uniaxial points NOT in ``cond_idx`` and at every
    equibiaxial point, stretch >= METRIC_LAM_MIN in both modes.
    ``legacy_scoring=True``: the scoring before 2026-10-15 — invariant
    coordinates whatever the database (all-NaN on a principal-stretch grid),
    uniaxial E_P of the nanmean curve on a dense lambda grid in [1.3, 4.6]
    against the linearly interpolated table (conditioning points included),
    equibiaxial E_P at the table points with stretch >= 1.3.

    Returns {'evaluator': {...}, 'uniaxial': {...}, 'equibiaxial': {...},
    'dense': {...}}; each mode dict carries E_P_max / E_P_mean (None when
    unavailable), the scored stretches and the failure counts.
    """
    treloar = TRELOAR_UNIAXIAL if treloar is None else treloar
    equi = TRELOAR_EQUIBIAXIAL if equi is None else equi
    if legacy_scoring:
        rep, log_mesh = "invariant", False
    else:
        rep, log_mesh = representation, representation == "principal_stretch"

    def curves(lam, mode):
        rows, failed = [], 0
        for W_2d in W_ensemble:
            # W is in physical units (MPa), but the mesh expects W/mu0
            P, info = compute_stress_predictions(W_2d / mu0, X1_2d, X2_2d, mask, lam, mode=mode,
                                                 representation=rep, mesh_log_coords=log_mesh,
                                                 return_info=True)
            failed += int(info["mesh_failed"])
            rows.append(P * mu0)  # scale back to MPa
        return np.array(rows).reshape(len(rows), len(lam)), failed

    stretch = np.asarray(treloar["stretch"], dtype=np.float64)
    stress = np.asarray(treloar["stress"], dtype=np.float64)
    cond = set(int(i) for i in cond_idx)
    val_idx = np.array([i for i in range(len(stretch)) if i not in cond], dtype=int)
    e_stretch = np.asarray(equi["stretch"], dtype=np.float64)
    e_stress = np.asarray(equi["stress"], dtype=np.float64)

    lam_dense = np.linspace(1.3, min(stretch.max(), 4.6), 50)
    P_dense, fail_dense = curves(lam_dense, "uniaxial")
    P_mean, P_std = _nan_stats(P_dense)
    out = {"evaluator": {"representation": rep, "mesh_log_coords": bool(log_mesh),
                         "database_representation": representation,
                         "scoring": "legacy_dense" if legacy_scoring else "held_out",
                         "metric_lam_min": 1.3 if legacy_scoring else float(METRIC_LAM_MIN)},
           "dense": {"lam": lam_dense, "P_mean": P_mean, "P_std": P_std,
                     "mesh_failures": fail_dense}}

    if legacy_scoring:
        # Interpolate Treloar data at dense lambda for comparison
        from scipy.interpolate import interp1d
        treloar_interp = interp1d(stretch, stress, kind='linear', fill_value='extrapolate')
        P_treloar_dense = treloar_interp(lam_dense)
        valid_mask = np.isfinite(P_mean) & (lam_dense >= 1.3)
        uni = {"E_P_max": None, "E_P_mean": None, "lam": lam_dense, "P_true": P_treloar_dense,
               "n_scored": int(valid_mask.sum()), "mesh_failures": fail_dense}
        if valid_mask.any():
            P_scale = max(np.abs(P_treloar_dense[valid_mask]).max(), 1e-8)
            uni["E_P_max"] = float(np.max(np.abs(P_mean[valid_mask] - P_treloar_dense[valid_mask])) / P_scale)
            uni["E_P_mean"] = float(np.mean(np.abs(P_mean[valid_mask] - P_treloar_dense[valid_mask])) / P_scale)
        sel_e = e_stretch >= 1.3
        lam_e, P_e = e_stretch[sel_e], e_stress[sel_e]
        P_e_ens, fail_e = curves(lam_e, "equibiaxial")
        P_e_mean, P_e_std = _nan_stats(P_e_ens)
        valid_equi = np.isfinite(P_e_mean)
        eq = {"E_P_max": None, "E_P_mean": None, "lam": lam_e, "P_true": P_e,
              "n_scored": int(valid_equi.sum()), "mesh_failures": fail_e}
        if valid_equi.any():
            P_equi_scale = max(np.abs(P_e[valid_equi]).max(), 1e-8)
            eq["E_P_max"] = float(np.max(np.abs(P_e_mean[valid_equi] - P_e[valid_equi])) / P_equi_scale)
    else:
        sel = stretch[val_idx] >= METRIC_LAM_MIN
        lam_v, P_v = stretch[val_idx][sel], stress[val_idx][sel]
        P_v_ens, fail_v = curves(lam_v, "uniaxial")
        uni = heldout_metrics(P_v_ens, P_v)
        uni.update(lam=lam_v, P_true=P_v, table_idx=val_idx[sel], mesh_failures=fail_v)
        sel_e = e_stretch >= METRIC_LAM_MIN
        lam_e, P_e = e_stretch[sel_e], e_stress[sel_e]
        P_e_ens, fail_e = curves(lam_e, "equibiaxial")
        eq = heldout_metrics(P_e_ens, P_e)
        eq.update(lam=lam_e, P_true=P_e, mesh_failures=fail_e)
        P_e_mean, P_e_std = _nan_stats(P_e_ens)
    eq["P_mean"], eq["P_std"] = P_e_mean, P_e_std
    out["uniaxial"], out["equibiaxial"] = uni, eq
    return out


def _fmt_metric(v, nd=4):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def run_treloar_validation(args):
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("Treloar Rubber Data Validation")
    print("=" * 60)

    # ── Load model ────────────────────────────────────────────
    print(f"\nLoading checkpoint: {args.checkpoint}")
    model_obj, scheduler, norm_params = load_checkpoint(args.checkpoint, device=device)

    # ── Prepare conditioning from Treloar uniaxial data ───────
    # Use only a subset for conditioning (sparse), keep rest for validation
    treloar = TRELOAR_UNIAXIAL
    n_pts = len(treloar["stretch"])

    # Use every 3rd point as conditioning, rest for validation (scored at
    # stretch >= METRIC_LAM_MIN; see score_treloar_ensemble)
    cond_idx = np.arange(0, n_pts, 3)
    val_idx = np.array([i for i in range(n_pts) if i not in cond_idx])

    cond_stretch = treloar["stretch"][cond_idx]
    cond_stress = treloar["stress"][cond_idx]
    val_stretch = treloar["stretch"][val_idx]
    val_stress = treloar["stress"][val_idx]

    print(f"\nTreloar uniaxial: {n_pts} total points")
    print(f"  Conditioning: {len(cond_idx)} points (every 3rd)")
    print(f"  Validation:   {len(val_idx)} points (rest)")
    print(f"  Stretch range: [{treloar['stretch'].min():.2f}, {treloar['stretch'].max():.2f}]")
    print(f"  Stress range:  [{treloar['stress'].min():.3f}, {treloar['stress'].max():.3f}] MPa")

    experiment_data = {
        "mode": "uniaxial",
        "stretch": cond_stretch,
        "stress": cond_stress,
        "stress_type": "nominal",
    }

    # ── Generate ensemble ─────────────────────────────────────
    print(f"\nGenerating {args.n_samples} samples...")
    results = generate_ensemble(
        checkpoint_path=args.checkpoint,
        db_path=args.db_path,
        experiment_data=experiment_data,
        n_samples=args.n_samples,
        sampling_method='conditioned',
        guidance_scale=2.0,
        n_steps=args.n_steps,
        projection_mode='relaxed',
        projection_alpha_min=0.3,
        projection_alpha_max=1.0,
        final_hard_obs=True,
        smooth_sigma=getattr(args, "smooth_sigma", 0.0),   # 0.8 = legacy (pre-2026-09-25)
        device=device,
        verbose=False,
    )

    W_all = results["W_all"]  # (n_samples, H, W) physical units
    W_valid = results["W_valid"]
    mask = results["mask"]
    X1_2d = results["I1_2d"]   # I1 or lambda1, depending on the database
    X2_2d = results["I2_2d"]   # I2 or lambda3
    representation = ((results.get("sampling_config") or {}).get("representation")
                      or infer_representation(X1_axis=np.asarray(X1_2d)[:, 0]))
    mu0 = results["observations"]["mu0"]
    accept_rate = results["filter_stats"]["acceptance_rate"]

    n_valid = len(W_valid)
    print(f"\n  Generated: {len(W_all)} samples")
    print(f"  Admissible: {n_valid} ({accept_rate:.0%})")
    print(f"  Estimated mu0: {mu0:.4f} MPa")
    print(f"  Representation: {representation}")

    # Use all samples (not just filtered) for ensemble mean if few pass filter
    W_ensemble = W_valid if n_valid >= 5 else W_all
    W_mean = W_ensemble.mean(axis=0)
    tag = "filtered" if n_valid >= 5 else "all (unfiltered)"
    print(f"  Using {len(W_ensemble)} samples ({tag}) for ensemble mean")

    # ── Evaluate uniaxial (held-out points) and equibiaxial (UNSEEN mode) ──
    legacy = bool(getattr(args, "legacy_scoring", False))
    print("\nEvaluating stress predictions"
          + (" (legacy scoring: invariant coordinates, dense grid)..." if legacy else
             f" ({representation}, held-out points with stretch >= {METRIC_LAM_MIN})..."))
    sc = score_treloar_ensemble(W_ensemble, mu0, X1_2d, X2_2d, mask, representation, cond_idx,
                                legacy_scoring=legacy, treloar=treloar, equi=TRELOAR_EQUIBIAXIAL)
    uni, eq, dense = sc["uniaxial"], sc["equibiaxial"], sc["dense"]
    E_P_uniaxial, E_P_mean_uniaxial, E_P_equi = uni["E_P_max"], uni["E_P_mean"], eq["E_P_max"]
    for name, m in (("Uniaxial", uni), ("Equibiaxial", eq)):
        print(f"  {name}: {m['n_scored']} scored points"
              + (f", {m['n_excluded']} outside the evaluator's hull, "
                 f"{m['invalid_members']} invalid member(s)" if not legacy else "")
              + f", {m['mesh_failures']} mesh failure(s)")
    print(f"  Uniaxial E_P (max relative): {_fmt_metric(E_P_uniaxial)}")
    print(f"  Uniaxial E_P (mean relative): {_fmt_metric(E_P_mean_uniaxial)}")
    print(f"  Equibiaxial E_P (max relative): {_fmt_metric(E_P_equi)}")

    # ── Plot results ──────────────────────────────────────────
    equi = TRELOAR_EQUIBIAXIAL
    lam_dense, P_mean, P_std = dense["lam"], dense["P_mean"], dense["P_std"]
    lam_equi, P_equi_mean, P_equi_std = eq["lam"], eq["P_mean"], eq["P_std"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Panel 1: Uniaxial stress-stretch
    ax = axes[0]
    ax.scatter(treloar["stretch"], treloar["stress"], c='black', s=40, zorder=5,
               label='Treloar data (all)', marker='o')
    ax.scatter(cond_stretch, cond_stress, c='red', s=80, zorder=6,
               label=f'Conditioning ({len(cond_idx)} pts)', marker='x', linewidths=2)
    valid_plot = np.isfinite(P_mean)
    ax.plot(lam_dense[valid_plot], P_mean[valid_plot], 'b-', linewidth=2,
            label=f'Flow matching (n={len(W_ensemble)})')
    if valid_plot.any():
        ax.fill_between(lam_dense[valid_plot],
                        (P_mean - 2*P_std)[valid_plot],
                        (P_mean + 2*P_std)[valid_plot],
                        alpha=0.2, color='blue', label='95% CI')
    ax.set_xlabel('Stretch ratio (lambda)', fontsize=12)
    ax.set_ylabel('Nominal stress (MPa)', fontsize=12)
    ax.set_title(f'Uniaxial Tension\nE_P={_fmt_metric(E_P_uniaxial, 3)}'
                 + ('' if legacy else ' (held-out points)'), fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)

    # Panel 2: Equibiaxial stress-stretch (prediction, NOT conditioned)
    ax = axes[1]
    ax.scatter(equi["stretch"], equi["stress"], c='black', s=40, zorder=5,
               label='Treloar equibiaxial data', marker='o')
    valid_equi_plot = np.isfinite(P_equi_mean)
    ax.plot(lam_equi[valid_equi_plot], P_equi_mean[valid_equi_plot], 'b-', linewidth=2,
            label='Flow matching prediction')
    if valid_equi_plot.any():
        ax.fill_between(lam_equi[valid_equi_plot],
                        (P_equi_mean - 2*P_equi_std)[valid_equi_plot],
                        (P_equi_mean + 2*P_equi_std)[valid_equi_plot],
                        alpha=0.2, color='blue', label='95% CI')
    ax.set_xlabel('Stretch ratio (lambda)', fontsize=12)
    ax.set_ylabel('Nominal stress (MPa)', fontsize=12)
    ax.set_title(f'Equibiaxial (UNSEEN mode)\nE_P={_fmt_metric(E_P_equi, 3)}', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)

    # Panel 3: Energy landscape (ensemble mean) on the database grid
    ax = axes[2]
    W_plot = np.where(mask, W_mean, np.nan)
    x1_lab, x2_lab = ("lambda1", "lambda3") if representation == "principal_stretch" else ("I1", "I2")
    # pcolormesh at the grid coordinates, not imshow over a linear extent: the
    # database axes can be graded (non-uniform), and the markers are physical.
    im = ax.pcolormesh(X2_2d, X1_2d, np.ma.masked_invalid(W_plot), shading='auto', cmap='viridis')
    # Mark uniaxial observation path
    obs_x1, obs_x2 = mode_coords("uniaxial", cond_stretch, representation)
    ax.scatter(obs_x2, obs_x1, c='red', s=60, marker='x', linewidths=2, zorder=5,
               label='Conditioning obs')
    ax.set_xlabel(x2_lab, fontsize=12)
    ax.set_ylabel(x1_lab, fontsize=12)
    ax.set_title(f'Generated W({x1_lab}, {x2_lab})', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    plt.colorbar(im, ax=ax, label='W (MPa)')

    fig.suptitle('Treloar Rubber Data: Flow Matching Validation\n'
                 f'Conditioned on {len(cond_idx)} uniaxial points, '
                 f'mu0={mu0:.4f} MPa, {len(W_ensemble)} valid samples',
                 fontsize=14, fontweight='bold', y=1.04)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'treloar_validation.png'),
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {args.output_dir}/treloar_validation.png")

    # ── Save results ──────────────────────────────────────────
    def _scoring(m):
        keep = ("n_points", "n_scored", "n_excluded", "n_members", "invalid_members",
                "mesh_failures", "lam")
        return {k: m[k] for k in keep if k in m}

    summary = {
        "mu0_estimated": mu0,
        "n_conditioning_points": len(cond_idx),
        "n_generated": len(W_all),
        "n_admissible": n_valid,
        "acceptance_rate": accept_rate,
        "n_ensemble": len(W_ensemble),
        "E_P_uniaxial_max": E_P_uniaxial,
        "E_P_uniaxial_mean": E_P_mean_uniaxial,
        "E_P_equibiaxial_max": E_P_equi,
        "evaluator": sc["evaluator"],
        "uniaxial_scoring": _scoring(uni),
        "equibiaxial_scoring": _scoring(eq),
        "checkpoint": args.checkpoint,
    }
    with open(os.path.join(args.output_dir, 'treloar_results.json'), 'w') as f:
        json.dump(_json_safe(summary), f, indent=2, allow_nan=False)
    print(f"Saved: {args.output_dir}/treloar_results.json")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate flow matching against Treloar data")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--db_path", required=True)
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument("--smooth_sigma", type=float, default=0.0, help="Post-sample Gaussian smoothing sigma (pixels). Default 0.0 (off, the 2026-09-25 fix: smoothing raises held-out error); 0.8 = legacy.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", default="../artifacts/treloar_validation")
    parser.add_argument("--mesh_triangulation", choices=grid_triangulation.RULES, default=None,
                        help="Triangulation of the constitutive mesh: grid_bs (deterministic "
                             "top-left/bottom-right cell diagonals) or delaunay (legacy qhull choice). "
                             "Default: the process default, grid_bs unless $FLOW_MESH_TRIANGULATION "
                             "names another rule.")
    parser.add_argument("--legacy_scoring", action="store_true",
                        help="Scoring before 2026-10-15: invariant coordinates whatever the database "
                             "(all-NaN for principal-stretch models) and E_P on a dense lambda grid "
                             "against the interpolated table, conditioning points included. Default: "
                             "the database's representation, held-out points only.")
    args = parser.parse_args()

    grid_triangulation.set_default_rule(args.mesh_triangulation)
    run_treloar_validation(args)
