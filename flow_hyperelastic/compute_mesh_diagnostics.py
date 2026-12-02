#!/usr/bin/env python
"""Mesh diagnostics of exported constitutive meshes (revision plan R-19;
placeholders JUMP_FACE, JUMP_VERT, FD_MISMATCH, LOOP_WORK; M-2.6, M-5.8,
M-5.20, M-6.31). CPU only, minutes for a 20-member ensemble.

Input: exported schema-v2 meshes (``--ens_dir``: every sample_*.npz plus
sample_mean.npz of an ensemble directory; or ``--meshes`` explicit files).
Every mesh is read with the production loaders, never re-implemented:

1. Across-edge gradient jump (mesh_output.ConstitutiveMeshModel, the file's
   coordinates, triangulation = the production default 'grid_bs' unless
   ``--triangulation``). For every interior edge shared by triangles f and f':
       face      |a_f - a_f'|                 (face-constant gradients)
       vert      |g_f(m) - g_f'(m)|           (vertex-averaged gradient g of
                                               the stress query, evaluated at
                                               the edge midpoint m from each
                                               side with that triangle's
                                               barycentric coordinates; zero
                                               up to round-off by construction)
       vert@d    |g_f(m + d n_f) - g_f'(m + d n_f')|, d = delta x the smaller
                  of the two triangle heights over the edge, n_f pointing
                  into f, delta in --offsets (default 1e-1, 1e-2, 1e-3): the
                  C0 continuity of g shows as a jump proportional to delta,
                  the face jump does not depend on delta.
   Reported as the mean jump over the edges divided by the mean |g(m)| over
   the same edges (the manuscript's definition), and as the median of the
   per-edge ratios, in the mesh coordinates (the file's, 'log_stretch':
   dW/dln(lambda) = Kirchhoff stress differences / mu0) and, for the mean
   ratio, also in stretch coordinates (dW/dlambda). Edge subsets: all
   interior edges; 'cells' (both triangles are cell triangles, i.e. halves of
   grid cells, not qhull's hull-fill slivers along a lambda_2 bound); 'wedge'
   ('cells' with the midpoint in the ordered wedge lambda_1 >= lambda_2 >=
   lambda_3 that the principal MPM adapter queries). The mesh geometry (cell /
   hull-fill triangles, smallest angles, diameters, number of faces) is
   recorded too.

2. Stress-energy consistency and closed-loop work of the MPM material
   (Mesh_based_representation/mpm_models_3d_hyperelastic.load_flow_mesh_model
   with the production defaults: extrapolate out of hull, triple blend,
   degenerate tol 1e-2, isochoric, log-stretch coordinates, grid_bs;
   K = --K_Pa). The measurement is the basis study's
   (/raid/ws2414/experiments/20260925_basis_study/mpm_basis/scripts/
   mpm_basis_checks.py, sections 1 and 2, ported verbatim: same random sets
   and seeds, so ``--triangulation delaunay`` on the basis study's meshes
   reproduces its p1_recovered numbers):
       FD mismatch  |P(F) - dW/dF|_FD / |P(F)| (central differences of the
                    model's own strain_energy_batch, h = 1e-7 and 1e-6) on
                    random F: small_iso (|log strain| 1e-3..5e-2), large_iso
                    (0.05..1, principal gaps >= 0.02), large_dil (1-3 %
                    dilatation), near_deg (near-degenerate pairs), and, with
                    --taylor_dir, taylor_generic / taylor_near_deg (logged
                    Taylor-bar states, <taylor_dir>/<member>/qoi.npz);
       loop work    closed principal log-strain loops (LOOPS), work =
                    sum P : dF (midpoint rule, N = 4000 and 16000 steps),
                    divided by the peak strain energy on the loop.
   ``--noblend`` also measures the adapter with the degenerate-pair blend off.

Output JSON: per mesh, an aggregate over the members (median, min, max;
sample_mean.npz reported separately) and ``tokens``:
    JUMP_FACE / JUMP_VERT     member median of the mean-ratio jump, all
                              interior edges (JUMP_VERT_OFFSET_<delta> for the
                              offset measure)
    FD_MISMATCH               member median of the per-mesh median
                              |P - dW/dF_FD| / |P| on large_iso (h = 1e-7),
                              the basis study's "median 7 %"
    LOOP_WORK                 min and max over the loops of the member median
                              |work| / peak energy (N = 16000)

Usage (CPU, <= 16 processes):
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" nice -n 10 python \\
        manuscript/figures_src/compute_mesh_diagnostics.py \\
        --ens_dir <ENS> [--taylor_dir <MPM>/T_<run>] --out mesh_diagnostics.json --workers 8
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_figure_utils as mfu  # noqa: E402

mfu.setup_paths()

SCHEMA = "mesh_diagnostics/v1"
DEFAULT_OFFSETS = (1e-1, 1e-2, 1e-3)


# ---------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------
def ensemble_meshes(ens_dir):
    """[(name, path)]: sample_###.npz in index order, then sample_mean.npz as 'mean'."""
    d = Path(ens_dir)
    out = []
    for p in sorted(d.glob("sample_*.npz")):
        m = re.fullmatch(r"sample_(\d+)\.npz", p.name)
        if m:
            out.append((m.group(1), str(p)))
    if (d / "sample_mean.npz").is_file():
        out.append(("mean", str(d / "sample_mean.npz")))
    if not out:
        raise FileNotFoundError(f"no sample_*.npz in {ens_dir}")
    return out


def grid_indices(points, meta, coords):
    """(N_v, 2) grid indices of the vertices and the grid mask: from the
    file's axes (meta axis1_stretch / axis3_stretch) when present, else from
    the distinct vertex coordinates."""
    ax = []
    for k, key in ((0, "axis1_stretch"), (1, "axis3_stretch")):
        a = meta.get(key)
        if a is not None:
            a = np.asarray(a, dtype=np.float64)
            a = np.log(a) if coords == "log_stretch" else a
        else:
            a = np.unique(np.round(points[:, k], 12))
        ax.append(a)
    ij = np.empty((len(points), 2), dtype=np.int64)
    for k in range(2):
        a = ax[k]
        i = np.clip(np.searchsorted(a, points[:, k]), 1, len(a) - 1)
        i = np.where(np.abs(a[i - 1] - points[:, k]) <= np.abs(a[i] - points[:, k]), i - 1, i)
        if np.max(np.abs(a[i] - points[:, k])) > 1e-9 * max(1.0, np.abs(a).max()):
            raise ValueError("mesh vertices are not on a tensor grid of the file's axes")
        ij[:, k] = i
    mask = np.zeros((len(ax[0]), len(ax[1])), dtype=bool)
    mask[ij[:, 0], ij[:, 1]] = True
    return ij, mask


def load_mesh_model(path, triangulation=None):
    """(mesh dict of load_mesh_npz, ConstitutiveMeshModel in the file's coordinates)."""
    from mesh_output import ConstitutiveMeshModel, load_mesh_npz
    mesh = load_mesh_npz(path)
    coords = mesh["coords"]
    if coords not in ("log_stretch", "stretch"):
        raise ValueError(f"{path}: coords {coords!r} is not a principal-stretch mesh")
    cmm = ConstitutiveMeshModel(mesh["vertices"], mesh["faces"], mu0=mesh["mu0_Pa"],
                                out_of_hull="nearest", coords=coords, triangulation=triangulation)
    return mesh, cmm


def _same_faces(a, b):
    a = np.sort(np.asarray(a, dtype=np.int64).reshape(-1, 3), axis=1)
    b = np.sort(np.asarray(b, dtype=np.int64).reshape(-1, 3), axis=1)
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]))


# ---------------------------------------------------------------------------
# 1. Across-edge gradient jumps
# ---------------------------------------------------------------------------
def interior_edges(simplices):
    """(edges (E, 2) vertex pairs, (E, 2) triangle pairs, (E, 2) opposite vertices)."""
    F = len(simplices)
    loc = ((0, 1, 2), (1, 2, 0), (2, 0, 1))           # (u, v, opposite)
    e = np.concatenate([np.sort(simplices[:, [a, b]], axis=1) for a, b, _ in loc])
    tri = np.tile(np.arange(F), 3)
    opp = np.concatenate([simplices[:, c] for _, _, c in loc])
    key = e[:, 0].astype(np.int64) * (int(simplices.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    key, e, tri, opp = key[order], e[order], tri[order], opp[order]
    first = np.r_[True, key[1:] != key[:-1]]
    idx = np.flatnonzero(first)
    counts = np.diff(np.r_[idx, len(key)])
    if counts.max() > 2:
        raise ValueError("non-manifold triangulation (an edge in more than two triangles)")
    two = idx[counts == 2]
    return e[two], np.stack([tri[two], tri[two + 1]], axis=1), np.stack([opp[two], opp[two + 1]], axis=1)


def _g_at(cmm, pts, simplex):
    """g (vertex-averaged gradient) at pts evaluated in the given triangles
    (production barycentric interpolation, ConstitutiveMeshModel._evaluate)."""
    _, g1, g3, _, _ = cmm._evaluate(pts, np.asarray(simplex))
    return np.column_stack([g1, g3])


def _ratio_stats(jump, gmag):
    sel = gmag > 1e-3 * gmag.mean()
    return {"mean_jump_over_mean_g": float(jump.mean() / gmag.mean()),
            "median_edge_ratio": float(np.median(jump[sel] / gmag[sel])),
            "max_edge_ratio": float(np.max(jump[sel] / gmag[sel])),
            "mean_jump": float(jump.mean()), "mean_g": float(gmag.mean()),
            "n_edges": int(len(jump))}


def gradient_jumps(cmm, coords, cell, offsets=DEFAULT_OFFSETS):
    from compute_h_convergence import from_mesh
    simplices = np.asarray(cmm.tri.simplices)
    P = cmm.points_2d
    edges, tris, opps = interior_edges(simplices)
    f0, f1 = tris[:, 0], tris[:, 1]
    pu, pv = P[edges[:, 0]], P[edges[:, 1]]
    m = 0.5 * (pu + pv)
    t = pv - pu
    L = np.linalg.norm(t, axis=1)
    n = np.column_stack([-t[:, 1], t[:, 0]]) / L[:, None]
    s0 = np.sign(np.einsum("ek,ek->e", P[opps[:, 0]] - m, n))
    s1 = np.sign(np.einsum("ek,ek->e", P[opps[:, 1]] - m, n))
    h0 = np.abs(np.einsum("ek,ek->e", P[opps[:, 0]] - m, n))
    h1 = np.abs(np.einsum("ek,ek->e", P[opps[:, 1]] - m, n))
    a = np.column_stack([cmm.face_dW_dI1, cmm.face_dW_dI2])
    J_face = np.linalg.norm(a[f0] - a[f1], axis=1)
    g0, g1 = _g_at(cmm, m, f0), _g_at(cmm, m, f1)
    J_vert = np.linalg.norm(g0 - g1, axis=1)
    gm = np.linalg.norm(0.5 * (g0 + g1), axis=1)
    J_off = {}
    hmin = np.minimum(h0, h1)
    for d in offsets:
        q0 = m + (d * hmin * s0)[:, None] * n
        q1 = m + (d * hmin * s1)[:, None] * n
        J_off[d] = np.linalg.norm(_g_at(cmm, q0, f0) - _g_at(cmm, q1, f1), axis=1)
    # stretch-coordinate version of the face / vertex jumps (divide by lambda at m)
    lm1, lm3 = from_mesh(m[:, 0], m[:, 1], coords)
    scale = np.column_stack([1.0 / lm1, 1.0 / lm3]) if coords == "log_stretch" else np.ones_like(m)
    J_face_phys = np.linalg.norm((a[f0] - a[f1]) * scale, axis=1)
    J_vert_phys = np.linalg.norm((g0 - g1) * scale, axis=1)
    gm_phys = np.linalg.norm(0.5 * (g0 + g1) * scale, axis=1)
    l2 = 1.0 / (lm1 * lm3)
    both_cells = cell[f0] & cell[f1]
    subsets = {"all": np.ones(len(edges), dtype=bool), "cells": both_cells,
               "wedge": both_cells & (lm1 >= l2) & (l2 >= lm3)}
    out = {"offsets_relative_to_smaller_height": list(offsets)}
    for name, sel in subsets.items():
        if not sel.any():
            out[name] = None
            continue
        rec = {"face": _ratio_stats(J_face[sel], gm[sel]),
               "vert": _ratio_stats(J_vert[sel], gm[sel]),
               "vert_offset": {f"{d:g}": _ratio_stats(J_off[d][sel], gm[sel]) for d in offsets},
               "stretch_coords": {"face_mean_jump_over_mean_g": float(J_face_phys[sel].mean() / gm_phys[sel].mean()),
                                  "vert_mean_jump_over_mean_g": float(J_vert_phys[sel].mean() / gm_phys[sel].mean())}}
        out[name] = rec
    return out


# ---------------------------------------------------------------------------
# 2. Stress-energy consistency and closed-loop work
#    Ported from the basis study's mpm_basis_checks.py (sections 1 and 2),
#    unchanged apart from K being an argument.
# ---------------------------------------------------------------------------
def load_mpm_model(path, K, triangulation=None, blend="triple", degenerate_tol=1e-2):
    import mpm_models_3d_hyperelastic as MM
    cfg = {"flow-mesh-path": path, "hyper-degenerate-tol": degenerate_tol,
           "hyper-blend": blend, "hyper-small-strain-check": "warn",
           "hyper-out-of-hull": "extrapolate", "hyper-isochoric": True,
           "hyper-mesh-coords": "log_stretch"}
    if triangulation is not None:
        cfg["hyper-mesh-triangulation"] = triangulation
    model = MM.load_flow_mesh_model(cfg, K, principal=True)
    model.cmm.invalidate_cache()
    return model


def P_of(model, F):
    sig = model.cauchy_stress_batch(F)
    J = np.linalg.det(F)
    return J[:, None, None] * np.einsum("nij,nkj->nik", sig, np.linalg.inv(F))


def fd_P(model, F, h):
    N = len(F)
    Fp = np.repeat(F[None], 9, 0).copy()
    Fm = Fp.copy()
    for a in range(9):
        i, j = divmod(a, 3)
        Fp[a, :, i, j] += h
        Fm[a, :, i, j] -= h
    Wp = model.strain_energy_batch(Fp.reshape(-1, 3, 3)).reshape(9, N)
    Wm = model.strain_energy_batch(Fm.reshape(-1, 3, 3)).reshape(9, N)
    return ((Wp - Wm) / (2 * h)).T.reshape(N, 3, 3)


def rot(n, rng):
    """Uniformly random rotations (unit quaternions)."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def F_from(e, J, rng):
    n = len(e)
    D = np.exp(e) * (J ** (1.0 / 3.0))[:, None]
    Q1, Q2 = rot(n, rng), rot(n, rng)
    return np.einsum("nij,nj,nkj->nik", Q1, D, Q2)


def dev_lode(r, th):
    k = np.sqrt(2.0 / 3.0)
    return np.column_stack([k * r * np.cos(th), k * r * np.cos(th - 2 * np.pi / 3),
                            k * r * np.cos(th + 2 * np.pi / 3)])


def min_gap(e):
    s = np.sort(e, axis=1)
    return np.minimum(s[:, 1] - s[:, 0], s[:, 2] - s[:, 1])


def sample_sets(rng, n):
    sets = {}
    r = np.exp(rng.uniform(np.log(1e-3), np.log(5e-2), n))
    th = rng.uniform(0.15, np.pi / 3 - 0.15, n)
    sets["small_iso"] = F_from(dev_lode(r, th), np.ones(n), rng)
    e = []
    while sum(len(x) for x in e) < n:
        r = rng.uniform(0.05, 1.0, 4 * n)
        th = rng.uniform(0, np.pi / 3, 4 * n)
        x = dev_lode(r, th)
        e.append(x[min_gap(x) >= 0.02])
    e = np.concatenate(e)[:2 * n]
    sets["large_iso"] = F_from(e[:n], np.ones(n), rng)
    Jd = 1.0 + rng.choice([-1, 1], n) * rng.uniform(0.01, 0.03, n)
    sets["large_dil"] = F_from(e[n:2 * n], Jd, rng)
    a = rng.uniform(0.05, 1.0, n)
    d = np.exp(rng.uniform(np.log(1e-5), np.log(3e-2), n))
    uni = np.column_stack([a, -a / 2 + d / 2, -a / 2 - d / 2])
    eqb = np.column_stack([a / 2 + d / 2, a / 2 - d / 2, -a])
    ee = np.where((np.arange(n) % 2 == 0)[:, None], uni, eqb)
    Jn = np.where(np.arange(n) % 4 < 2, 1.0, 1.0 + rng.choice([-1, 1], n) * rng.uniform(0.01, 0.03, n))
    sets["near_deg"] = F_from(ee, Jn, rng)
    return sets


def taylor_sets(qoi_path, rng, n):
    """The basis study's Taylor-bar state sets (logged F with |log strain| >= 1e-3)."""
    Fh = np.load(qoi_path)["F_history"].astype(np.float64).reshape(-1, 3, 3)
    J = np.linalg.det(Fh)
    B = np.einsum("nik,njk->nij", Fh, Fh)
    lam = np.sqrt(np.linalg.eigvalsh(B)) * (J ** (-1 / 3))[:, None]
    e = np.log(lam)
    big = np.abs(e).max(1) >= 1e-3
    g = min_gap(e)
    idx_gen = np.where(big & (g >= 0.02))[0]
    idx_deg = np.where(big & (g < 0.02))[0]
    sets = {}
    if len(idx_gen):
        sets["taylor_generic"] = Fh[rng.choice(idx_gen, min(n, len(idx_gen)), replace=False)]
    if len(idx_deg):
        sets["taylor_near_deg"] = Fh[rng.choice(idx_deg, min(n, len(idx_deg)), replace=False)]
    frac = {"n_states": int(len(Fh)), "frac_logstrain_ge_1e-3": float(big.mean()),
            "frac_of_those_gap_lt_0.02": float(np.mean(g[big] < 0.02)) if big.any() else None}
    return sets, frac


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)),
            "max": float(x.max()), "n": int(len(x))}


def consistency(model, F, mu0, K, hs=(1e-7, 1e-6)):
    P = P_of(model, F)
    J = np.linalg.det(F)
    Pvol = (K * (J - 1.0) * J)[:, None, None] * np.linalg.inv(F).transpose(0, 2, 1)
    nP = np.linalg.norm(P, axis=(1, 2))
    nD = np.linalg.norm(P - Pvol, axis=(1, 2))
    out = {}
    for h in hs:
        E = np.linalg.norm(P - fd_P(model, F, h), axis=(1, 2))
        out[f"h{h:g}"] = {"rel_to_P": stats(E / np.maximum(nP, 1e-300)),
                          "rel_to_devP": stats(E / np.maximum(nD, 1e-300)),
                          "abs_over_mu0": stats(E / mu0)}
    return out


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1
    return R


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(a.shape + (3, 3))
    R[..., 1, 1] = c
    R[..., 1, 2] = -s
    R[..., 2, 1] = s
    R[..., 2, 2] = c
    R[..., 0, 0] = 1
    return R


def loop_F(t, c, r, Q0, rot_axes=False, dil=0.0, rigid=False):
    e1 = c[0] + r * np.cos(2 * np.pi * t)
    e3 = c[1] + r * np.sin(2 * np.pi * t)
    e2 = -e1 - e3
    J = 1.0 + dil * np.sin(2 * np.pi * t)
    D = np.exp(np.stack([e1, e2, e3], -1)) * (J ** (1.0 / 3.0))[:, None]
    U = np.zeros((len(t), 3, 3))
    U[:, 0, 0], U[:, 1, 1], U[:, 2, 2] = D[:, 0], D[:, 1], D[:, 2]
    if rot_axes:
        R = Rz(np.pi * t)
        U = np.einsum("nij,njk,nlk->nil", R, U, R)
    F = np.einsum("ij,njk,lk->nil", Q0, U, Q0)
    if rigid:
        F = np.einsum("nij,njk->nik", Rx(2 * np.pi * t), F)
    return F, np.stack([e1, e2, e3], -1)


LOOPS = {
    # principal log-strain loops (e1, e3), e2 = -e1 - e3; all but
    # 'crossing_uniaxial_degenerate' keep every principal pair >= 0.02 apart
    # in log strain (outside the 1e-2 blend band)
    "near_reference_small": dict(c=(0.07, -0.06), r=0.01),
    "cell_scale": dict(c=(0.15, -0.12), r=0.02),
    "taylor_regime": dict(c=(0.50, -0.45), r=0.12),
    "large": dict(c=(1.00, -0.95), r=0.30),
    "crossing_uniaxial_degenerate": dict(c=(0.30, -0.15), r=0.08),
    "taylor_regime_rotating_axes_dilatation_rigid": dict(c=(0.50, -0.45), r=0.12, rot_axes=True,
                                                         dil=0.02, rigid=True),
}


def loop_work(model, spec, Q0, N):
    kw = dict(spec)
    t = np.linspace(0.0, 1.0, N + 1)
    F, e = loop_F(t, Q0=Q0, **kw)
    tm = 0.5 * (t[:-1] + t[1:])
    Fm, _ = loop_F(tm, Q0=Q0, **kw)
    P = P_of(model, Fm)
    work = float(np.sum(np.einsum("nij,nij->n", P, F[1:] - F[:-1])))
    W = model.strain_energy_batch(F)
    W0 = float(model.strain_energy_batch(np.eye(3)[None])[0])
    dW = np.abs(np.diff(W)).sum()
    return {"work_Pa": work, "peakU_Pa": float(W.max() - W0),
            "work_over_peakU": work / float(W.max() - W0),
            "work_over_sum_absdW": work / float(dW), "min_log_gap_on_loop": float(min_gap(e).min())}


# ---------------------------------------------------------------------------
# One mesh
# ---------------------------------------------------------------------------
def analyze_mesh(job):
    name, path, opt = job
    t0 = time.time()
    from compute_h_convergence import mesh_geometry
    mesh, cmm = load_mesh_model(path, opt["triangulation"])
    coords = mesh["coords"]
    simplices = np.asarray(cmm.tri.simplices)
    ij, mask = grid_indices(cmm.points_2d, mesh["meta"], coords)
    from compute_h_convergence import classify_triangles
    cell, interior = classify_triangles(mask, simplices, ij)
    res = {"name": name, "path": path, "coords": coords, "mu0_Pa": mesh["mu0_Pa"],
           "n_vertices": int(len(cmm.points_2d)), "n_faces_file": int(len(mesh["faces"])),
           "n_faces": int(len(simplices)), "triangulation": cmm.triangulation,
           "triangulation_file": mesh["meta"].get("triangulation"),
           "faces_match_file": _same_faces(mesh["faces"], simplices),
           "grid_shape": list(mask.shape),
           "geometry": mesh_geometry(cmm.points_2d, simplices, mask, ij)}
    if not opt["skip_jumps"]:
        res["gradient_jumps"] = gradient_jumps(cmm, coords, cell, opt["offsets"])
    if not (opt["skip_fd"] and opt["skip_loops"]):
        prod = load_mpm_model(path, opt["K_Pa"], opt["triangulation"])
        models = {"prod": prod}
        if opt["noblend"]:
            from mpm_adapter_principal import FlowGeneratedMPMModelPrincipal
            models["noblend"] = FlowGeneratedMPMModelPrincipal(prod.cmm, K=opt["K_Pa"], isochoric=True,
                                                               degenerate_tol=0.0, coords="log_stretch",
                                                               blend="triple")
        mu0 = float(prod.mu0)
        res["mpm"] = {"K_Pa": opt["K_Pa"], "mu0_Pa": mu0,
                      "small_strain_loader": prod.mesh_info.get("small_strain"),
                      "triangulation": prod.mesh_info.get("triangulation"),
                      "faces_match_triangulation": prod.mesh_info.get("faces_match_triangulation")}
        rng = np.random.default_rng(12345)
        if not opt["skip_fd"]:
            sets = sample_sets(rng, opt["n"])
            if opt["taylor_dir"]:
                qoi = Path(opt["taylor_dir"]) / name / "qoi.npz"
                if qoi.is_file():
                    tset, frac = taylor_sets(str(qoi), rng, opt["n"])
                    sets.update(tset)
                    res["mpm"]["taylor_qoi"] = str(qoi)
                    res["mpm"]["taylor_state_fractions"] = frac
                else:
                    res["mpm"]["taylor_qoi"] = None
            res["consistency"] = {k: {v: consistency(m, F, mu0, opt["K_Pa"]) for v, m in models.items()}
                                  for k, F in sets.items()}
        if not opt["skip_loops"]:
            Q0 = rot(1, np.random.default_rng(7))[0]
            res["loops"] = {ln: {v: {f"N{N}": loop_work(m, spec, Q0, N) for N in opt["loop_N"]}
                                 for v, m in models.items()}
                            for ln, spec in LOOPS.items()}
    res["wall_s"] = time.time() - t0
    return res


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _agg(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return None
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def _get(d, *keys):
    for k in keys:
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def aggregate(results, opt):
    members = [r for r in results if r["name"] != "mean"]
    mean = next((r for r in results if r["name"] == "mean"), None)
    agg = {"n_members": len(members), "has_mean_mesh": mean is not None}

    def both(*keys):
        return {"members": _agg([_get(r, *keys) for r in members]),
                "sample_mean": _get(mean, *keys) if mean is not None else None}

    if not opt["skip_jumps"]:
        agg["gradient_jumps"] = {}
        for sub in ("all", "cells", "wedge"):
            rec = {"face": both("gradient_jumps", sub, "face", "mean_jump_over_mean_g"),
                   "vert": both("gradient_jumps", sub, "vert", "mean_jump_over_mean_g"),
                   "face_median_edge_ratio": both("gradient_jumps", sub, "face", "median_edge_ratio")}
            for d in opt["offsets"]:
                rec[f"vert_offset_{d:g}"] = both("gradient_jumps", sub, "vert_offset", f"{d:g}",
                                                 "mean_jump_over_mean_g")
            agg["gradient_jumps"][sub] = rec
    agg["geometry"] = {"theta_min_cells_deg": both("geometry", "cells", "theta_min_deg"),
                       "theta_min_all_deg": both("geometry", "all", "theta_min_deg"),
                       "h_cells": both("geometry", "h"), "h_all": both("geometry", "h_all"),
                       "n_hull_fill": both("geometry", "hull_fill", "n"),
                       "n_faces": both("n_faces")}
    if not opt["skip_fd"]:
        sets = sorted({k for r in results for k in r.get("consistency", {})})
        agg["consistency"] = {
            s: {v: {h: {q: both("consistency", s, v, h, q, "median") for q in ("rel_to_P", "abs_over_mu0")}
                    for h in ("h1e-07", "h1e-06")}
                for v in (("prod", "noblend") if opt["noblend"] else ("prod",))}
            for s in sets}
    if not opt["skip_loops"]:
        nkey = f"N{max(opt['loop_N'])}"
        agg["loops"] = {ln: {v: {"work_over_peakU": both("loops", ln, v, nkey, "work_over_peakU"),
                                 "abs_work_over_peakU": {
                                     "members": _agg([abs(x) for x in (_get(r, "loops", ln, v, nkey, "work_over_peakU")
                                                                       for r in members) if x is not None]),
                                     "sample_mean": (abs(_get(mean, "loops", ln, v, nkey, "work_over_peakU"))
                                                     if mean is not None else None)}}
                             for v in (("prod", "noblend") if opt["noblend"] else ("prod",))}
                        for ln in LOOPS}
        agg["loops_N"] = nkey
    return agg


def tokens(agg, opt):
    tok = {}
    if "gradient_jumps" in agg:
        gj = agg["gradient_jumps"]["all"]
        tok["JUMP_FACE"] = _get(gj, "face", "members", "median")
        tok["JUMP_VERT"] = _get(gj, "vert", "members", "median")
        for d in opt["offsets"]:
            tok[f"JUMP_VERT_OFFSET_{d:g}"] = _get(gj, f"vert_offset_{d:g}", "members", "median")
    if "consistency" in agg:
        tok["FD_MISMATCH"] = _get(agg, "consistency", "large_iso", "prod", "h1e-07", "rel_to_P",
                                  "members", "median")
    if "loops" in agg:
        vals = {ln: _get(agg, "loops", ln, "prod", "abs_work_over_peakU", "members", "median")
                for ln in LOOPS}
        v = [x for x in vals.values() if x is not None]
        tok["LOOP_WORK"] = [float(min(v)), float(max(v))] if v else None
        tok["LOOP_WORK_by_loop"] = vals
    tok["definitions"] = {
        "JUMP_FACE / JUMP_VERT": "member median of mean |jump| / mean |g(m)| over all interior edges, mesh "
                                 "coordinates; JUMP_VERT at the edge midpoint (round-off by construction), "
                                 "JUMP_VERT_OFFSET_<d> at offset d x smaller triangle height",
        "FD_MISMATCH": "member median of the per-mesh median |P - dW/dF_FD| / |P|, large_iso set, h = 1e-7 "
                       "(fraction, not %)",
        "LOOP_WORK": "[min, max] over the loops of the member median |work| / peak strain energy "
                     "(fraction, not %)"}
    return tok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ens_dir", help="ensemble directory (sample_*.npz, sample_mean.npz)")
    src.add_argument("--meshes", nargs="+", help="explicit mesh files (name = file stem)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--taylor_dir", default=None,
                    help="directory with <member>/qoi.npz Taylor-bar logs (000..019, mean) for the "
                         "taylor_* consistency sets")
    ap.add_argument("--K_Pa", type=float, default=1.0e7, help="bulk modulus of the MPM material (default 1e7)")
    ap.add_argument("--triangulation", default=None, choices=(None, "grid_bs", "delaunay"),
                    help="default: the production default (grid_bs)")
    ap.add_argument("--n", type=int, default=2000, help="deformation gradients per consistency set")
    ap.add_argument("--loop_N", default="4000,16000")
    ap.add_argument("--offsets", default=",".join(f"{d:g}" for d in DEFAULT_OFFSETS))
    ap.add_argument("--noblend", action="store_true", help="also measure the adapter without the blend")
    ap.add_argument("--skip_jumps", action="store_true")
    ap.add_argument("--skip_fd", action="store_true")
    ap.add_argument("--skip_loops", action="store_true")
    ap.add_argument("--max_meshes", type=int, default=None, help="smoke runs: first k members (+ mean)")
    ap.add_argument("--workers", type=int, default=1, help="processes (<= 16)")
    args = ap.parse_args(argv)

    if args.ens_dir:
        meshes = ensemble_meshes(args.ens_dir)
    else:
        meshes = [(Path(p).stem.replace("sample_", ""), str(p)) for p in args.meshes]
    if args.max_meshes is not None:
        mem = [m for m in meshes if m[0] != "mean"][:args.max_meshes]
        meshes = mem + [m for m in meshes if m[0] == "mean"]
    opt = {"triangulation": args.triangulation, "K_Pa": args.K_Pa, "n": args.n,
           "loop_N": [int(v) for v in args.loop_N.split(",")],
           "offsets": [float(v) for v in args.offsets.split(",")],
           "noblend": args.noblend, "skip_jumps": args.skip_jumps, "skip_fd": args.skip_fd,
           "skip_loops": args.skip_loops, "taylor_dir": args.taylor_dir}
    workers = max(1, min(int(args.workers), 16, len(meshes)))
    t0 = time.time()
    jobs = [(n, p, opt) for n, p in meshes]
    if workers == 1:
        results = [analyze_mesh(j) for j in jobs]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            results = pool.map(analyze_mesh, jobs, chunksize=1)
    for r in results:
        print(f"[{r['name']}] {r['wall_s']:.1f} s")
    agg = aggregate(results, opt)
    out = {"schema": SCHEMA, "provenance": mfu.provenance(argv),
           "source": args.ens_dir or args.meshes, "options": opt,
           "basis_study_reference": "/raid/ws2414/experiments/20260925_basis_study/mpm_basis/scripts/"
                                    "mpm_basis_checks.py (sections 1-2 ported)",
           "aggregate": agg, "tokens": tokens(agg, opt), "meshes": results,
           "wall_s": time.time() - t0}
    if args.ens_dir and (Path(args.ens_dir) / "ensemble_metadata.json").is_file():
        import json
        meta = json.loads((Path(args.ens_dir) / "ensemble_metadata.json").read_text())
        out["ensemble"] = {k: meta.get(k) for k in ("checkpoint", "db_path", "checkpoint_sha256",
                                                    "db_sha256", "mu0_MPa")}
    path = mfu.write_json(args.out, out)
    print(f"wrote {path} ({out['wall_s']:.1f} s)")
    return out


if __name__ == "__main__":
    main()
