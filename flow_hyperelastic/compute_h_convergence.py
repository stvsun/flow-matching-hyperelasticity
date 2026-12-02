#!/usr/bin/env python
"""h-convergence of the production constitutive mesh on an analytic
Mooney-Rivlin energy (revision plan R-18; Fig 12 / Table 12, M-5.19, M-6.31,
M-12.2). Model-independent, CPU only, well under a minute.

Mesh
----
For each grid family and each node count N the script builds the mesh exactly
as production does:

* the tensor grid axes of the family at N nodes per axis and the admissibility
  mask of the curation (every principal stretch, lambda_2 = 1/(lambda_1
  lambda_3) included, in [lo, hi]);
* the admissible nodes in the mesh coordinates, (ln lambda_1, ln lambda_3) by
  default (the exported meshes and the MPM loader, coords 'log_stretch'), or
  (lambda_1, lambda_3) with ``--coords stretch``;
* the production evaluators with the requested triangulation (default
  'grid_bs', the structured backslash cell diagonals):
  mesh_output.ConstitutiveMeshModel (W_h, the face gradients a_f = grad W_h,
  and the vertex-averaged gradient g of the stress query) and
  mesh_stress_operator.MeshStressOperator (the same g, used for the path
  stresses); the script checks that both use the same triangles and agree.

W at the vertices is the exact analytic energy

    W = C10 (I1 - 3) + C01 (I2 - 3),  I1 = sum lambda_k^2, I2 = sum lambda_k^-2,

in units of mu0 = 2 (C10 + C01) (default C10 = 0.4, C01 = 0.1, so mu0 = 1).

Triangles and regions
---------------------
The triangulation of the admissible nodes has two kinds of triangles:
*cell triangles* (the three vertices are corners of one grid cell: the
structured part, two triangles per full cell) and *hull-fill triangles*
(qhull's triangles between the staircase of admissible nodes along a
lambda_2 bound, or a curved bound in stretch coordinates, and the convex hull
of the nodes). Hull-fill triangles are long slivers (on G1 at N = 64 the
smallest angle is 0.009 deg and one triangle is 1.54 long in log
coordinates), so they violate the minimum-angle hypothesis of the
h-convergence proposition, and their face gradients enter the vertex
averages of their vertices. The script reports both kinds separately and
measures the errors on four regions. The errors of a level are sampled on the
barycentric sub-lattice of order ``--m_sub`` (default 6, 28 points) of each of
its triangles, evaluated with that triangle's own face and vertex data (the
barycentric interpolation of the production query), so the sampling density
per triangle is the same at every level; a sample point belongs to a region
when it does at EVERY level of the family, so all levels are measured on the
same region (the coarsest level fixes its O(h) boundary band):

    hull      inside the convex hull (all triangles)
    cells     in a cell triangle
    interior  in a cell triangle whose three vertices touch only cell
              triangles (vertex averages free of hull-fill faces)
    wedge     interior and lambda_1 >= lambda_2 >= lambda_3: the ordered
              wedge that the principal MPM adapter and the loading paths query

h is the MAXIMUM TRIANGLE DIAMETER (longest edge) of the cell triangles in
the mesh coordinates (``h``); ``h_all`` includes the hull-fill triangles.

Errors
------
L-infinity over the region's sample points of

    err_W               |W - W_h|
    err_grad_face       |grad W - grad W_h|_2  (a_f; the quantity bounded in
                                                the h-convergence proposition)
    err_grad_vert       |grad W - g|_2         (the production stress query)
    err_grad_vert_phys  |dW/dlambda - g_lambda|_2 in stretch coordinates

with gradients in the mesh coordinates (for 'log_stretch', dW/dln(lambda_i)
= lambda_i dW/dlambda_i: Kirchhoff stress differences over mu0), plus the path
nominal stress (uniaxial, pure shear, equibiaxial; MeshStressOperator.stress,
'path' convention; lambda from 1.1 to the largest stretch inside every hull)
as NRMSE and max error, % of the exact range.

Rates: per pair p = ln(e_{i+1}/e_i) / ln(h_{i+1}/h_i) (error ~ h^p; theory 2
for W, 1 for the gradients), their mean, a least-squares fit of ln e on ln h,
and the slope against N, s = ln(e_{i+1}/e_i) / ln(N_{i+1}/N_i) (the convention
of the submitted Table 12; theory -2 / -1 when h ~ 1/N).

Families (``--families``, comma separated)
------------------------------------------
    G0   uniform in stretch: lambda_1 linear on [0.5, 5.0], lambda_3 linear on
         [0.1, 2.0], bounds [0.10, 5.0] (the shipped grid at N = 64, 4022 nodes)
    G1   graded: lambda_1 linear on [0.5, 5.25], lambda_3 logarithmic on
         [0.09, 2.0] (ends pinned), bounds [0.09, 5.25] (G1 at N = 64, 3829
         nodes)
    U    uniform in the log mesh coordinates: both axes logarithmic on
         [0.5, 5.25] x [0.09, 2.0], bounds [0.09, 5.25]
    db   the grid of ``--db_path`` (axes, mask and bounds read from the
         database) at its own N, and resampled at the other N in node-index
         space: a linear or logarithmic axis stays linear or logarithmic, any
         other axis (e.g. G3) is resampled by monotone PCHIP interpolation of
         ln lambda against the normalised node index. At the database's N the
         axes are the database's own and the recomputed mask is compared with
         the database mask (db_axes_identical / db_mask_identical).

Usage (CPU)
-----------
    python manuscript/figures_src/compute_h_convergence.py \\
        --out manuscript/figures/cache/h_convergence.json
    # with the production grid of a database (G1, or the refined grid):
    python manuscript/figures_src/compute_h_convergence.py --families G0,G1,U,db \\
        --db_path <DB>/hyperelastic_db.npz --out h_convergence.json
    python manuscript/figures_src/gen_fig5_h_convergence.py --json h_convergence.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_figure_utils as mfu  # noqa: E402

mfu.setup_paths()

SCHEMA = "h_convergence/v1"
DEFAULT_N = (32, 48, 64, 96, 128)
MODES = ("uniaxial", "pure_shear", "equibiaxial")
REGIONS = ("hull", "cells", "interior", "wedge")
QUANTITIES = ("err_W", "err_grad_face", "err_grad_vert", "err_grad_vert_phys")
# Sample points on a region's boundary (the hull edges and the admissibility
# bounds shared by all levels, the wedge lines lambda_1 = lambda_2 and
# lambda_2 = lambda_3) belong to it up to this tolerance (barycentric in the
# point location, relative in the bounds, absolute in log stretch for the
# wedge), so the membership does not depend on round-off, i.e. on the
# numpy / scipy version.
REGION_TOL = 1.0e-9

FAMILY_SPECS = {
    "G0": {"label": "uniform in stretch (G0-like)",
           "axis1": ("linear", 0.5, 5.0), "axis3": ("linear", 0.1, 2.0),
           "bounds": (0.10, 5.0)},
    "G1": {"label": "graded, linear lambda1 x log lambda3 (G1-like)",
           "axis1": ("linear", 0.5, 5.25), "axis3": ("log", 0.09, 2.0),
           "bounds": (0.09, 5.25)},
    "U": {"label": "uniform in log stretch",
          "axis1": ("log", 0.5, 5.25), "axis3": ("log", 0.09, 2.0),
          "bounds": (0.09, 5.25)},
}


# ---------------------------------------------------------------------------
# Analytic energy
# ---------------------------------------------------------------------------
class MooneyRivlin:
    """W(lambda_1, lambda_3) = C10 (I1 - 3) + C01 (I2 - 3), incompressible."""

    def __init__(self, c10=0.4, c01=0.1):
        self.c10, self.c01 = float(c10), float(c01)
        self.mu0 = 2.0 * (self.c10 + self.c01)

    def describe(self):
        return {"name": "mooney_rivlin", "C10": self.c10, "C01": self.c01, "mu0": self.mu0,
                "W": "C10 (I1 - 3) + C01 (I2 - 3), lambda2 = 1/(lambda1 lambda3)"}

    def _f(self, x):
        return self.c10 * (np.exp(2.0 * x) - 1.0) + self.c01 * (np.exp(-2.0 * x) - 1.0)

    def _df(self, x):
        return 2.0 * self.c10 * np.exp(2.0 * x) - 2.0 * self.c01 * np.exp(-2.0 * x)

    def W(self, l1, l3):
        x1, x3 = np.log(l1), np.log(l3)
        return self._f(x1) + self._f(x3) + self._f(-x1 - x3)

    def grad_log(self, l1, l3):
        """(dW/dln l1, dW/dln l3) of the reduced energy."""
        x1, x3 = np.log(l1), np.log(l3)
        d2 = self._df(-x1 - x3)
        return self._df(x1) - d2, self._df(x3) - d2

    def grad_stretch(self, l1, l3):
        g1, g3 = self.grad_log(l1, l3)
        return g1 / l1, g3 / l3

    def nominal_stress(self, mode, lam):
        from stress_formulas import nominal_stress_from_invariants
        return nominal_stress_from_invariants(self.c10, self.c01, lam, mode)


# ---------------------------------------------------------------------------
# Axes and families
# ---------------------------------------------------------------------------
def make_axis(kind, lo, hi, N):
    if kind == "linear":
        a = np.linspace(lo, hi, N)
    elif kind == "log":
        a = np.exp(np.linspace(np.log(lo), np.log(hi), N))
    else:
        raise ValueError(f"unknown axis kind {kind!r}")
    a[0], a[-1] = float(lo), float(hi)   # pinned ends, as the curation's 'exact'
    return a


def resample_axis(axis, N):
    """(axis at N nodes, how it was obtained); see the module docstring."""
    from grid_identity import axis_spacing
    from scipy.interpolate import PchipInterpolator
    axis = np.asarray(axis, dtype=np.float64)
    if N == len(axis):
        return axis.copy(), "database"
    kind = axis_spacing(axis)
    if kind in ("linear", "log"):
        return make_axis(kind, axis[0], axis[-1], N), kind
    s0 = np.linspace(0.0, 1.0, len(axis))
    a = np.exp(PchipInterpolator(s0, np.log(axis))(np.linspace(0.0, 1.0, N)))
    a[0], a[-1] = axis[0], axis[-1]
    if np.any(np.diff(a) <= 0):
        raise ValueError("resampled axis is not strictly increasing")
    return a, "pchip_log_index"


def family_levels(name, Ns, db=None):
    """[(N, axis1, axis3, bounds, info)] of one family."""
    out = []
    if name in FAMILY_SPECS:
        spec = FAMILY_SPECS[name]
        for N in Ns:
            out.append((N, make_axis(spec["axis1"][0], *spec["axis1"][1:], N),
                        make_axis(spec["axis3"][0], *spec["axis3"][1:], N),
                        tuple(spec["bounds"]), {}))
        return out
    if name != "db":
        raise ValueError(f"unknown family {name!r} (known: {sorted(FAMILY_SPECS)} and 'db')")
    if db is None:
        raise ValueError("family 'db' needs --db_path")
    for N in Ns:
        a1, k1 = resample_axis(db["axis1"], N)
        a3, k3 = resample_axis(db["axis3"], N)
        out.append((N, a1, a3, tuple(db["bounds"]), {"axis1_source": k1, "axis3_source": k3}))
    return out


# ---------------------------------------------------------------------------
# Triangles
# ---------------------------------------------------------------------------
def classify_triangles(mask, simplices, ij=None):
    """(cell, interior) boolean arrays over the triangles: ``cell`` = the three
    vertices are corners of one grid cell; ``interior`` = cell triangle whose
    three vertices belong only to cell triangles. Vertex k of the mesh is the
    k-th admissible node in C order (X[mask]), as in both evaluators, unless
    the (N_v, 2) grid indices ``ij`` of the vertices are given."""
    ij = np.argwhere(mask) if ij is None else np.asarray(ij)
    I, J = ij[simplices, 0], ij[simplices, 1]
    cell = (I.max(axis=1) - I.min(axis=1) <= 1) & (J.max(axis=1) - J.min(axis=1) <= 1)
    touched = np.zeros(len(ij), dtype=bool)
    touched[simplices[~cell].ravel()] = True
    interior = cell & ~touched[simplices].any(axis=1)
    return cell, interior


def triangle_shape(points, simplices):
    """(longest edge, smallest angle in degrees, all edge lengths) per triangle."""
    P = points[simplices]
    e = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 1], P[:, 0] - P[:, 2]], axis=1)
    L = np.linalg.norm(e, axis=2)
    ang = []
    for i in range(3):
        a, b = -e[:, i - 1], e[:, i]                    # the two edges at vertex i
        c = np.einsum("fk,fk->f", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        ang.append(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
    return L.max(axis=1), np.min(np.stack(ang, axis=1), axis=1), L


def mesh_geometry(points, simplices, mask=None, ij=None):
    """Diameter, angle and edge statistics; split into cell / hull-fill
    triangles when ``mask`` (the grid mask the vertices come from) is given
    (``ij``: the vertices' grid indices, see classify_triangles)."""
    longest, amin, L = triangle_shape(points, simplices)

    def stats(sel):
        if not np.any(sel):
            return None
        tmin = float(amin[sel].min())
        return {"n": int(sel.sum()), "h": float(longest[sel].max()),
                "h_mean_longest_edge": float(longest[sel].mean()),
                "edge_min": float(L[sel].min()), "theta_min_deg": tmin,
                "C1_bound_constant": float(2.0 / np.sin(np.radians(tmin)) ** 2),
                "edge_ratio_max": float((L[sel].max(axis=1) / L[sel].min(axis=1)).max())}

    all_sel = np.ones(len(simplices), dtype=bool)
    out = {"all": stats(all_sel)}
    if mask is not None:
        cell, interior = classify_triangles(mask, simplices, ij)
        out["cells"] = stats(cell)
        out["hull_fill"] = stats(~cell)
        out["n_interior_triangles"] = int(interior.sum())
        out["h"] = out["cells"]["h"]
        out["h_all"] = out["all"]["h"]
    return out


# ---------------------------------------------------------------------------
# One mesh level
# ---------------------------------------------------------------------------
def build_level(axis1, axis3, bounds, law, coords, triangulation):
    from mesh_output import ConstitutiveMeshModel
    from mesh_stress_operator import MeshStressOperator
    L1, L3 = np.meshgrid(axis1, axis3, indexing="ij")
    mask = mfu.admissibility_mask(L1, L3, bounds)
    Wgrid = np.where(mask, law.W(L1, L3), 0.0)
    log = coords == "log_stretch"
    op = MeshStressOperator(axis1, axis3, mask, mesh_log_coords=log, triangulation=triangulation)
    pts = np.column_stack([L1[mask], L3[mask]])
    if log:
        pts = np.log(pts)
    # Same nodes in the same order. np.log of the same values can differ in the
    # last ulp between two evaluations (SIMD code paths, e.g. numpy 1.21 on
    # AVX-512), so compare to within 4 ulp and give both evaluators the
    # operator's vertices, bit for bit.
    if pts.shape != op.points.shape or not np.all(
            np.abs(pts - op.points) <= 4.0 * np.spacing(np.maximum(np.abs(pts), np.abs(op.points)))):
        raise AssertionError("mesh vertices differ between the two production evaluators")
    pts = np.array(op.points, dtype=np.float64, copy=True)
    cmm = ConstitutiveMeshModel(np.column_stack([pts, Wgrid[mask]]), op.tri.simplices.copy(),
                                mu0=1.0, out_of_hull="nearest", coords=coords,
                                triangulation=triangulation)
    simplices = np.asarray(cmm.tri.simplices)
    same = bool(np.array_equal(simplices, np.asarray(op.tri.simplices)))
    cell, interior = classify_triangles(mask, simplices)
    return {"mask": mask, "W": Wgrid, "op": op, "cmm": cmm, "points": pts,
            "same_triangles": same, "cell": cell, "interior": interior}


def to_mesh(l1, l3, coords):
    return (np.log(l1), np.log(l3)) if coords == "log_stretch" else (l1, l3)


def from_mesh(x1, x3, coords):
    return (np.exp(x1), np.exp(x3)) if coords == "log_stretch" else (x1, x3)


def sublattice(m):
    """Barycentric weights of the order-m sub-lattice of a triangle
    ((m + 1)(m + 2)/2 points: vertices, edge points and interior points)."""
    return np.array([(i / m, j / m, 1.0 - i / m - j / m)
                     for i in range(m + 1) for j in range(m + 1 - i)])


def level_samples(lv, m):
    """Sample points of every triangle of a level: (points (M, 2), triangle
    index (M,), barycentric weights (M, 3))."""
    simplices = np.asarray(lv["cmm"].tri.simplices)
    B = sublattice(m)
    P = lv["points"][simplices]
    pts = np.einsum("kv,fvd->fkd", B, P).reshape(-1, 2)
    tri = np.repeat(np.arange(len(simplices)), len(B))
    bary = np.tile(B, (len(simplices), 1))
    return pts, tri, bary


def region_masks(pts, levels, bounds, coords):
    """Region membership (module docstring) of sample points, tested at EVERY
    level of the family, so the regions are the same point sets for all
    levels (up to the O(h_coarse) band the coarsest level excludes)."""
    l1, l3 = from_mesh(pts[:, 0], pts[:, 1], coords)
    lo, hi = bounds
    adm = mfu.admissibility_mask(l1, l3, (lo * (1.0 - REGION_TOL), hi * (1.0 + REGION_TOL)))
    hull, cells, interior = adm.copy(), adm.copy(), adm.copy()
    for lv in levels:
        si = lv["cmm"].tri.find_simplex(pts, tol=REGION_TOL)
        inside = si >= 0
        s = np.where(inside, si, 0)
        hull &= inside
        cells &= inside & lv["cell"][s]
        interior &= inside & lv["interior"][s]
    x1, x3 = np.log(l1), np.log(l3)
    x2 = -x1 - x3
    wedge = interior & (x1 - x2 >= -REGION_TOL) & (x2 - x3 >= -REGION_TOL)
    return {"hull": hull, "cells": cells, "interior": interior, "wedge": wedge}


def level_errors(lv, levels, bounds, law, coords, m):
    """Errors of one level on the sample points of its own triangles
    (sub-lattice of order m), evaluated with the level's own face and vertex
    data, i.e. exactly the barycentric interpolation of the production query;
    the production query itself (ConstitutiveMeshModel.query_aux) and the
    MeshStressOperator derivative operators are checked on the centroids."""
    cmm, op = lv["cmm"], lv["op"]
    simplices = np.asarray(cmm.tri.simplices)
    pts, tri, bary = level_samples(lv, m)
    regions = region_masks(pts, levels, bounds, coords)
    keep = regions["hull"]
    pts, tri, bary = pts[keep], tri[keep], bary[keep]
    regions = {k: v[keep] for k, v in regions.items()}
    vi = simplices[tri]
    Wv = cmm.W_vals
    Wh = np.einsum("nk,nk->n", bary, Wv[vi])
    g1 = np.einsum("nk,nk->n", bary, cmm.vtx_dW_dI1[vi])
    g3 = np.einsum("nk,nk->n", bary, cmm.vtx_dW_dI2[vi])
    a1, a3 = cmm.face_dW_dI1[tri], cmm.face_dW_dI2[tri]
    l1, l3 = from_mesh(pts[:, 0], pts[:, 1], coords)
    Wex = law.W(l1, l3)
    e1, e3 = law.grad_log(l1, l3) if coords == "log_stretch" else law.grad_stretch(l1, l3)
    p1, p3 = (g1 / l1, g3 / l3) if coords == "log_stretch" else (g1, g3)
    x1, x3 = law.grad_stretch(l1, l3)
    err = {"err_W": np.abs(Wex - Wh), "err_grad_face": np.hypot(e1 - a1, e3 - a3),
           "err_grad_vert": np.hypot(e1 - g1, e3 - g3),
           "err_grad_vert_phys": np.hypot(x1 - p1, x3 - p3)}
    gnorm = np.hypot(e1, e3)
    # cross-checks on the centroids of the level's triangles
    cen = lv["points"][simplices].mean(axis=1)
    Wq, q1, q3 = cmm.query_aux(cen[:, 0], cen[:, 1])
    Wc = cmm.W_vals[simplices].mean(axis=1)
    gc1 = cmm.vtx_dW_dI1[simplices].mean(axis=1)
    gc3 = cmm.vtx_dW_dI2[simplices].mean(axis=1)
    scale = lambda v: np.maximum(1.0, np.abs(v))
    query_diff = float(max(np.max(np.abs(Wq - Wc) / scale(Wc)), np.max(np.abs(q1 - gc1) / scale(gc1)),
                           np.max(np.abs(q3 - gc3) / scale(gc3))))
    cl1, cl3 = from_mesh(cen[:, 0], cen[:, 1], coords)
    D1, D3 = op.derivative(cl1, cl3, axis=0), op.derivative(cl1, cl3, axis=1)
    o1, o3 = D1.apply(lv["W"]), D3.apply(lv["W"])
    cp1, cp3 = (gc1 / cl1, gc3 / cl3) if coords == "log_stretch" else (gc1, gc3)
    op_diff = float(max(np.max(np.abs(o1 - cp1[D1.keep_indices]) / scale(cp1[D1.keep_indices])),
                        np.max(np.abs(o3 - cp3[D3.keep_indices]) / scale(cp3[D3.keep_indices]))))
    out = {"n_samples_hull": int(len(pts)), "sublattice_order": int(m),
           "query_aux_vs_barycentric_max_rel_diff": query_diff,
           "operator_vs_cmm_max_rel_diff": op_diff,
           "operator_retained_centroids": [int(len(D1.keep_indices)), int(len(cen))]}
    for rname, sel in regions.items():
        if not np.any(sel):
            out[rname] = None
            continue
        rec = {"n_samples": int(sel.sum())}
        for qn, e in err.items():
            es = e[sel]
            i = int(np.argmax(es))
            rec[qn] = float(es[i])
            rec[qn + "_at_lambda"] = [float(l1[sel][i]), float(l3[sel][i])]
            rec[qn + "_rms"] = float(np.sqrt(np.mean(es ** 2)))
        rec["W_abs_max"] = float(np.abs(Wex[sel]).max())
        rec["grad_norm_max"] = float(gnorm[sel].max())
        out[rname] = rec
    return out


def path_lambdas(levels, mode, n=400, lam_min=1.1):
    """lambda from lam_min to the largest stretch whose path stays inside every hull."""
    from stress_formulas import mode_stretches
    lam = np.linspace(lam_min, 8.0, 4 * n)
    inside = np.ones_like(lam, dtype=bool)
    for lv in levels:
        l1, _, l3 = mode_stretches(mode, lam)
        x1, x3 = to_mesh(l1, l3, lv["coords"])
        inside &= lv["cmm"].tri.find_simplex(np.column_stack([x1, x3])) >= 0
    if not inside[0]:
        return None
    stop = int(np.argmin(inside)) if not inside.all() else len(lam)
    return np.linspace(lam_min, lam[stop - 1], n)


def path_errors(lv, law, lams_by_mode):
    out = {}
    for mode, lams in lams_by_mode.items():
        if lams is None:
            out[mode] = None
            continue
        S = lv["op"].stress(mode, lams, convention="path")
        P = S.apply(lv["W"])
        Pex = law.nominal_stress(mode, lams[S.keep_indices])
        rng = float(np.ptp(Pex))
        err = P - Pex
        out[mode] = {"nrmse_pct": float(100.0 * np.sqrt(np.mean(err ** 2)) / rng),
                     "max_err_pct_of_range": float(100.0 * np.max(np.abs(err)) / rng),
                     "lam_range": [float(lams[0]), float(lams[-1])],
                     "n_retained": int(len(S.keep_indices)), "n": int(len(lams))}
    return out


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------
def rates(levels_out, h_key="h"):
    h = np.array([r["geometry"][h_key] for r in levels_out])
    N = np.array([r["N"] for r in levels_out], dtype=float)
    res = {"h_key": h_key, "h": h.tolist(), "dlnh_dlnN": (np.log(h[1:] / h[:-1])
                                                        / np.log(N[1:] / N[:-1])).tolist()}
    for region in REGIONS:
        if any(r["errors"][region] is None for r in levels_out):
            res[region] = None
            continue
        rr = {}
        for qn in QUANTITIES:
            e = np.array([r["errors"][region][qn] for r in levels_out])
            p_h = np.log(e[1:] / e[:-1]) / np.log(h[1:] / h[:-1])
            s_N = np.log(e[1:] / e[:-1]) / np.log(N[1:] / N[:-1])
            fit = np.polyfit(np.log(h), np.log(e), 1)
            rr[qn] = {"errors": e.tolist(), "pair_order_vs_h": p_h.tolist(),
                      "mean_pair_order_vs_h": float(p_h.mean()), "fit_order_vs_h": float(fit[0]),
                      "pair_slope_vs_N": s_N.tolist(), "mean_pair_slope_vs_N": float(s_N.mean())}
        res[region] = rr
    return res


def run_family(name, Ns, law, coords, triangulation, m_sub, db=None):
    t0 = time.time()
    specs = family_levels(name, Ns, db)
    levels = []
    for N, a1, a3, bounds, info in specs:
        lv = build_level(a1, a3, bounds, law, coords, triangulation)
        lv.update({"N": N, "axis1": a1, "axis3": a3, "bounds": bounds, "info": info,
                   "coords": coords})
        levels.append(lv)
    bounds = specs[0][3]
    lams = {mode: path_lambdas(levels, mode) for mode in MODES}
    out_levels = []
    for lv in levels:
        simplices = np.asarray(lv["cmm"].tri.simplices)
        rec = {"N": lv["N"], "n_nodes": int(lv["mask"].size), "n_admissible": int(lv["mask"].sum()),
               "axis1_range": [float(lv["axis1"][0]), float(lv["axis1"][-1])],
               "axis3_range": [float(lv["axis3"][0]), float(lv["axis3"][-1])],
               "geometry": mesh_geometry(lv["points"], simplices, lv["mask"]),
               "triangulation_info": lv["cmm"].tri.info(),
               "evaluators_same_triangles": lv["same_triangles"],
               "errors": level_errors(lv, levels, bounds, law, coords, m_sub),
               "path_errors": path_errors(lv, law, lams)}
        rec.update(lv["info"])
        if name == "db" and lv["N"] == len(db["axis1"]):
            rec["db_axes_identical"] = bool(np.array_equal(lv["axis1"], db["axis1"])
                                            and np.array_equal(lv["axis3"], db["axis3"]))
            rec["db_mask_identical"] = bool(np.array_equal(lv["mask"], db["mask"]))
        out_levels.append(rec)
    fam = {"label": FAMILY_SPECS[name]["label"] if name in FAMILY_SPECS else "database grid",
           "bounds": list(bounds), "levels": out_levels,
           "rates": rates(out_levels, "h"), "rates_vs_h_all": rates(out_levels, "h_all"),
           "wall_s": time.time() - t0}
    if name in FAMILY_SPECS:
        fam["axes_spec"] = {"axis1": list(FAMILY_SPECS[name]["axis1"]),
                            "axis3": list(FAMILY_SPECS[name]["axis3"])}
    else:
        fam["db"] = {"path": db["path"], "bounds_source": db["bounds_source"],
                     "mask_recomputed_matches": db["mask_recomputed_matches"],
                     "record": db["record"]}
    return fam


def tokens(families, primary, region="interior"):
    """Placeholder values (revision plan section 3) from the computed rates."""
    by = {}
    for name, fam in families.items():
        r = fam["rates"].get(region)
        if r is None:
            continue
        by[name] = {"HCONV_SLOPE_W": round(r["err_W"]["mean_pair_order_vs_h"], 2),
                    "HCONV_SLOPE_G": round(r["err_grad_vert"]["mean_pair_order_vs_h"], 2),
                    "HCONV_SLOPE_G_FACE": round(r["err_grad_face"]["mean_pair_order_vs_h"], 2),
                    "HCONV_SLOPE_W_vs_N": round(r["err_W"]["mean_pair_slope_vs_N"], 2),
                    "HCONV_SLOPE_G_vs_N": round(r["err_grad_vert"]["mean_pair_slope_vs_N"], 2),
                    "THETA_MIN_CELLS_deg_at_N": {str(lv["N"]): round(lv["geometry"]["cells"]["theta_min_deg"], 2)
                                                 for lv in fam["levels"]}}
    return {"region": region,
            "convention": "order p of error ~ h^p (h = max diameter of the cell triangles in mesh "
                          "coordinates), mean of the per-pair orders; *_vs_N = mean per-pair slope "
                          "against N (the submitted Table 12 convention, negative). HCONV_SLOPE_G = "
                          "the vertex-averaged gradient g of the production query; HCONV_SLOPE_G_FACE = "
                          "the face gradient grad W_h of the h-convergence proposition",
            "primary_family": primary, "by_family": by}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--families", default="G0,G1,U",
                    help="comma-separated families: G0, G1, U, db (default G0,G1,U; db is added with --db_path)")
    ap.add_argument("--db_path", default=None,
                    help="database (hyperelastic_db.npz or its directory) for the 'db' family")
    ap.add_argument("--N", default=",".join(str(n) for n in DEFAULT_N),
                    help="comma-separated nodes per axis (default 32,48,64,96,128)")
    ap.add_argument("--c10", type=float, default=0.4)
    ap.add_argument("--c01", type=float, default=0.1)
    ap.add_argument("--coords", default="log_stretch", choices=("log_stretch", "stretch"))
    ap.add_argument("--triangulation", default="grid_bs", choices=("grid_bs", "delaunay"))
    ap.add_argument("--m_sub", type=int, default=6,
                    help="order of the barycentric sample sub-lattice per triangle (default 6: 28 points)")
    args = ap.parse_args(argv)

    Ns = [int(v) for v in args.N.split(",") if v.strip()]
    if len(Ns) < 2 or sorted(Ns) != Ns or len(set(Ns)) != len(Ns):
        raise SystemExit("--N must list at least two strictly increasing node counts")
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    if args.db_path and "db" not in fams:
        fams.append("db")
    db = mfu.load_db_grid(args.db_path) if args.db_path else None
    law = MooneyRivlin(args.c10, args.c01)
    t0 = time.time()
    families = {}
    for name in fams:
        families[name] = run_family(name, Ns, law, args.coords, args.triangulation, args.m_sub, db)
        r = families[name]["rates"]["interior"]
        if r is not None:
            print(f"[{name}] interior orders vs h: W {r['err_W']['mean_pair_order_vs_h']:.3f}, "
                  f"grad face {r['err_grad_face']['mean_pair_order_vs_h']:.3f}, "
                  f"grad vertex {r['err_grad_vert']['mean_pair_order_vs_h']:.3f} "
                  f"({families[name]['wall_s']:.1f} s)")
    out = {"schema": SCHEMA, "provenance": mfu.provenance(argv), "law": law.describe(),
           "coords": args.coords, "triangulation": args.triangulation,
           "h_definition": "maximum diameter (longest edge) of the cell triangles, in the mesh "
                           "coordinates " + ("(ln lambda1, ln lambda3)" if args.coords == "log_stretch"
                                             else "(lambda1, lambda3)")
                           + "; h_all includes the hull-fill triangles",
           "gradient_coordinates": ("dW/dln(lambda_i) (Kirchhoff stress differences / mu0)"
                                    if args.coords == "log_stretch" else "dW/dlambda_i"),
           "regions": {"hull": "inside the convex hull", "cells": "in a cell triangle",
                       "interior": "in a cell triangle whose vertices touch only cell triangles",
                       "wedge": "interior and lambda1 >= lambda2 >= lambda3"},
           "N": Ns, "sublattice_order": args.m_sub, "families": families,
           "tokens": tokens(families, fams[0]), "wall_s": time.time() - t0}
    path = mfu.write_json(args.out, out)
    print(f"wrote {path} ({out['wall_s']:.1f} s)")
    return out


if __name__ == "__main__":
    main()
