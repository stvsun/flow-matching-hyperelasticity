"""
mooney_rivlin_mesh_model.py
===========================
Mesh-based and analytical incompressible Mooney-Rivlin hyperelastic models.

Physics
-------
Strain energy density (incompressible, J=1):
    W(I1, I2) = C1*(I1 - 3) + C2*(I2 - 3)

Left Cauchy-Green tensor:   B = F F^T
Invariants:
    I1 = tr(B)
    I2 = 1/2 * [tr(B)^2 - tr(B^2)]

Near-incompressible Cauchy stress (penalty bulk modulus K):
    sigma = (2/J)*[dW/dI1 * B  +  dW/dI2 * (I1*B - B^2)]_dev  +  K*(J-1)*I

For the analytical model:   dW/dI1 = C1,   dW/dI2 = C2
For the mesh model, these are inferred from kernel-smoothed triangle gradients
on the Delaunay triangulation of the (I1, I2) energy surface.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay
from dataclasses import dataclass, field
from typing import Tuple


# ──────────────────────────────────────────────────────────────────────────────
# Ground-truth Mooney-Rivlin parameters (copper-like elastic response)
# ──────────────────────────────────────────────────────────────────────────────
C1_DEFAULT = 3.0e9   # Pa
C2_DEFAULT = 0.6e9   # Pa
K_DEFAULT  = 150.0e9 # Pa  (penalty bulk modulus – high → near-incompressible)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers: invariants
# ══════════════════════════════════════════════════════════════════════════════

def invariants_from_B(B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute I1 = tr(B), I2 = 0.5*(tr(B)^2 - tr(B^2)) for batch B (N,3,3).
    """
    I1   = np.einsum('nii->n', B)                          # tr(B)
    B2   = np.einsum('nik,nkj->nij', B, B)                 # B^2
    trB2 = np.einsum('nii->n', B2)
    I2   = 0.5 * (I1**2 - trB2)
    return I1, I2, B2


def invariants_from_stretches(lam1: np.ndarray,
                               lam2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute I1, I2 for incompressible triaxial state:
        lam3 = 1 / (lam1 * lam2)
    """
    lam3 = 1.0 / (lam1 * lam2)
    l1s, l2s, l3s = lam1**2, lam2**2, lam3**2
    I1 = l1s + l2s + l3s
    I2 = l1s*l2s + l2s*l3s + l3s*l1s
    return I1, I2


# ══════════════════════════════════════════════════════════════════════════════
# Point-cloud generation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class MooneyRivlinPointCloud:
    """
    A point cloud over (I1, I2, W) sampled from incompressible principal-stretch
    states.  Three standard refinements are pre-defined:

        level  n_lam   n_points (≈)   typical mesh edge (I1-I2 space)
        -----  -----   -------------  --------------------------------
          0      10        100            coarse
          1      20        400            medium
          2      40       1600            fine
    """

    n_lam : int   = 10
    C1    : float = C1_DEFAULT
    C2    : float = C2_DEFAULT
    lam_range: Tuple[float, float] = (0.5, 2.5)

    # filled by __post_init__
    I1    : np.ndarray = field(init=False, repr=False)
    I2    : np.ndarray = field(init=False, repr=False)
    W     : np.ndarray = field(init=False, repr=False)
    lam1  : np.ndarray = field(init=False, repr=False)
    lam2  : np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        lam_vals = np.linspace(self.lam_range[0], self.lam_range[1], self.n_lam)
        LAM1, LAM2 = np.meshgrid(lam_vals, lam_vals, indexing='ij')
        self.lam1 = LAM1.ravel()
        self.lam2 = LAM2.ravel()
        self.I1, self.I2 = invariants_from_stretches(self.lam1, self.lam2)
        self.W  = self.C1 * (self.I1 - 3.0) + self.C2 * (self.I2 - 3.0)

    @property
    def n_points(self) -> int:
        return len(self.I1)

    @classmethod
    def coarse(cls, **kw) -> 'MooneyRivlinPointCloud':
        return cls(n_lam=10, **kw)

    @classmethod
    def medium(cls, **kw) -> 'MooneyRivlinPointCloud':
        return cls(n_lam=20, **kw)

    @classmethod
    def fine(cls, **kw) -> 'MooneyRivlinPointCloud':
        return cls(n_lam=40, **kw)


# ══════════════════════════════════════════════════════════════════════════════
# Mesh model
# ══════════════════════════════════════════════════════════════════════════════

class MeshHyperelasticModel:
    """
    Incompressible Mooney-Rivlin model whose dW/dI1 and dW/dI2 are inferred
    from a Delaunay triangulation of the (I1, I2) energy surface via
    kernel-smoothed triangle tangents.

    Parameters
    ----------
    cloud : MooneyRivlinPointCloud
        Training point cloud.
    K : float
        Penalty bulk modulus for near-incompressibility.
    bandwidth : float or None
        Gaussian kernel bandwidth.  If None, auto-set to the average triangle
        edge length, scaled by a factor of 2 for good smoothing.
    """

    def __init__(self,
                 cloud   : MooneyRivlinPointCloud,
                 K       : float = K_DEFAULT,
                 bandwidth: float | None = None):

        self.cloud = cloud
        self.K     = K

        I1, I2, W = cloud.I1, cloud.I2, cloud.W
        pts2d = np.column_stack([I1, I2])

        # ── Delaunay triangulation in (I1, I2) ──
        self.tri    = Delaunay(pts2d)
        self.pts2d  = pts2d

        # ── Per-triangle linear gradient: [dW/dI1, dW/dI2] ──
        simp = self.tri.simplices
        self._tri_grads     = np.zeros((len(simp), 2))
        self._tri_centroids = np.zeros((len(simp), 2))

        for t, verts in enumerate(simp):
            xi = I1[verts]; yi = I2[verts]; wi = W[verts]
            A  = np.column_stack([xi[1:] - xi[0], yi[1:] - yi[0]])
            b  = wi[1:] - wi[0]
            det = np.linalg.det(A)
            if abs(det) < 1e-30:
                continue
            self._tri_grads[t]     = np.linalg.solve(A, b)
            self._tri_centroids[t] = [xi.mean(), yi.mean()]

        # ── Bandwidth ──
        if bandwidth is None:
            # average edge length × 2
            edges = []
            for verts in simp:
                for i, j in [(0,1),(1,2),(0,2)]:
                    d = np.hypot(I1[verts[i]]-I1[verts[j]],
                                 I2[verts[i]]-I2[verts[j]])
                    edges.append(d)
            self.bandwidth = 2.0 * np.mean(edges)
        else:
            self.bandwidth = bandwidth

        self._n_tri = len(simp)

    # ── Gradient inference ──────────────────────────────────────────────────

    def get_dW_dI(self,
                  I1_q: np.ndarray,
                  I2_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Kernel-smoothed estimate of (dW/dI1, dW/dI2) at query points.

        Uses a Gaussian kernel centred on each triangle centroid.
        """
        n_q = len(I1_q)
        dW_dI1 = np.zeros(n_q)
        dW_dI2 = np.zeros(n_q)
        h2     = 2.0 * self.bandwidth**2
        cxy    = self._tri_centroids             # (T, 2)

        for q in range(n_q):
            dx    = cxy[:, 0] - I1_q[q]
            dy    = cxy[:, 1] - I2_q[q]
            dist2 = dx*dx + dy*dy
            w     = np.exp(-dist2 / h2)
            sw    = w.sum()
            if sw < 1e-30:
                k = np.argmin(dist2)
                dW_dI1[q] = self._tri_grads[k, 0]
                dW_dI2[q] = self._tri_grads[k, 1]
            else:
                dW_dI1[q] = (w @ self._tri_grads[:, 0]) / sw
                dW_dI2[q] = (w @ self._tri_grads[:, 1]) / sw

        return dW_dI1, dW_dI2

    # ── Cauchy stress ───────────────────────────────────────────────────────

    def cauchy_stress_batch(self, F_batch: np.ndarray) -> np.ndarray:
        """
        Cauchy stress for N deformation gradients.

        Parameters
        ----------
        F_batch : (N, 3, 3)

        Returns
        -------
        sigma : (N, 3, 3)
        """
        B          = np.einsum('nik,njk->nij', F_batch, F_batch)
        I1, I2, B2 = invariants_from_B(B)
        J          = np.linalg.det(F_batch)

        dW1, dW2 = self.get_dW_dI(I1, I2)

        # Isochoric (deviatoric) Cauchy stress
        sig_iso = (
            2.0 / J[:, None, None] * (
                dW1[:, None, None] * B +
                dW2[:, None, None] * (I1[:, None, None] * B - B2)
            )
        )
        # Make it truly deviatoric by subtracting mean normal stress
        tr_iso = np.einsum('nii->n', sig_iso)
        I_mat  = np.eye(3)[None]
        sig_iso -= (tr_iso / 3.0)[:, None, None] * I_mat

        # Volumetric penalty
        sig_vol = self.K * (J - 1.0)[:, None, None] * I_mat

        return sig_iso + sig_vol

    # ── Info ────────────────────────────────────────────────────────────────

    def __repr__(self):
        return (f"MeshHyperelasticModel("
                f"n_pts={self.cloud.n_points}, "
                f"n_tri={self._n_tri}, "
                f"bandwidth={self.bandwidth:.4g})")


# ══════════════════════════════════════════════════════════════════════════════
# Analytical Mooney-Rivlin (ground truth)
# ══════════════════════════════════════════════════════════════════════════════

class AnalyticalMooneyRivlin:
    """
    Closed-form incompressible Mooney-Rivlin model (ground truth).

    sigma = (2/J)*[C1*B + C2*(I1*B - B^2)]_dev  +  K*(J-1)*I
    """

    def __init__(self,
                 C1: float = C1_DEFAULT,
                 C2: float = C2_DEFAULT,
                 K : float = K_DEFAULT):
        self.C1 = C1
        self.C2 = C2
        self.K  = K

    def get_dW_dI(self,
                  I1_q: np.ndarray,
                  I2_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(I1_q)
        return np.full(n, self.C1), np.full(n, self.C2)

    def cauchy_stress_batch(self, F_batch: np.ndarray) -> np.ndarray:
        B          = np.einsum('nik,njk->nij', F_batch, F_batch)
        I1, I2, B2 = invariants_from_B(B)
        J          = np.linalg.det(F_batch)

        sig_iso = (
            2.0 / J[:, None, None] * (
                self.C1 * B +
                self.C2 * (I1[:, None, None] * B - B2)
            )
        )
        tr_iso = np.einsum('nii->n', sig_iso)
        I_mat  = np.eye(3)[None]
        sig_iso -= (tr_iso / 3.0)[:, None, None] * I_mat

        sig_vol = self.K * (J - 1.0)[:, None, None] * I_mat
        return sig_iso + sig_vol

    def __repr__(self):
        return f"AnalyticalMooneyRivlin(C1={self.C1:.3g}, C2={self.C2:.3g})"


# ══════════════════════════════════════════════════════════════════════════════
# Boundary-clamped kernel interpolation (patch for out-of-hull queries)
# ══════════════════════════════════════════════════════════════════════════════

def _project_to_nearest_hull_simplex(query_pt: np.ndarray,
                                      tri: Delaunay,
                                      pts2d: np.ndarray) -> np.ndarray:
    """
    Project a query point that is OUTSIDE the Delaunay hull to the nearest
    point ON the hull boundary (closest point on any edge of a boundary
    simplex).  Returns the projected (I1, I2) coordinate.
    """
    best_dist = np.inf
    best_proj = query_pt.copy()

    # Iterate over all boundary edges (edges belonging to only one triangle)
    simp = tri.simplices
    edge_counts: dict = {}
    for t, verts in enumerate(simp):
        for a, b in [(0,1),(1,2),(0,2)]:
            key = tuple(sorted([verts[a], verts[b]]))
            edge_counts[key] = edge_counts.get(key, []) + [t]

    for (a, b), tris in edge_counts.items():
        if len(tris) != 1:   # interior edge – skip
            continue
        p1 = pts2d[a]
        p2 = pts2d[b]
        # Project query onto segment p1-p2
        seg = p2 - p1
        t_proj = np.clip(np.dot(query_pt - p1, seg) / (np.dot(seg, seg) + 1e-300), 0.0, 1.0)
        proj = p1 + t_proj * seg
        d = np.linalg.norm(query_pt - proj)
        if d < best_dist:
            best_dist = d
            best_proj = proj

    return best_proj


class BoundaryClampedMeshModel(MeshHyperelasticModel):
    """
    MeshHyperelasticModel with hull-boundary clamping for out-of-hull queries.

    For query points outside the Delaunay hull the gradient is evaluated at the
    nearest point ON the hull boundary (nearest-edge projection) rather than
    blindly using the nearest centroid in Euclidean (I1, I2) space.

    This eliminates the gradient discontinuity / extrapolation artifact visible
    in Fig. D near I1=9, I2<5.8 (physically unreachable stretch combinations).
    """

    def __init__(self, cloud: MooneyRivlinPointCloud, K: float = K_DEFAULT,
                 bandwidth: float | None = None):
        super().__init__(cloud, K=K, bandwidth=bandwidth)
        # Pre-cache boundary edges for fast projection
        simp = self.tri.simplices
        edge_dict: dict = {}
        for verts in simp:
            for a, b in [(0,1),(1,2),(0,2)]:
                key = tuple(sorted([verts[a], verts[b]]))
                edge_dict[key] = edge_dict.get(key, 0) + 1
        # Boundary edges appear in exactly one simplex
        self._boundary_edges = [
            (self.pts2d[a], self.pts2d[b])
            for (a, b), cnt in edge_dict.items() if cnt == 1
        ]

    def _clamp_to_hull(self, I1_q: np.ndarray, I2_q: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
        """
        For each query point, if inside hull return unchanged;
        if outside, project to nearest boundary edge.
        """
        pts2d_q = np.column_stack([I1_q, I2_q])
        simplex_ids = self.tri.find_simplex(pts2d_q)

        out_mask = simplex_ids < 0
        if not out_mask.any():
            return I1_q, I2_q

        I1_c = I1_q.copy()
        I2_c = I2_q.copy()

        for q in np.where(out_mask)[0]:
            qp = pts2d_q[q]
            best_d    = np.inf
            best_proj = qp.copy()
            for p1, p2 in self._boundary_edges:
                seg  = p2 - p1
                t_p  = np.clip(np.dot(qp - p1, seg) / (np.dot(seg, seg) + 1e-300),
                               0.0, 1.0)
                proj = p1 + t_p * seg
                d    = np.hypot(qp[0]-proj[0], qp[1]-proj[1])
                if d < best_d:
                    best_d    = d
                    best_proj = proj
            I1_c[q] = best_proj[0]
            I2_c[q] = best_proj[1]

        return I1_c, I2_c

    def get_dW_dI(self, I1_q: np.ndarray, I2_q: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
        I1_c, I2_c = self._clamp_to_hull(I1_q, I2_q)
        return super().get_dW_dI(I1_c, I2_c)


class BarycentricMeshModel(MeshHyperelasticModel):
    """
    Improved mesh model that uses three-stage gradient evaluation:

    Stage 1 – In-hull, non-degenerate containing triangle:
        Use barycentric linear interpolation of the vertex gradients.
        This is exact for the piecewise-linear energy surface and avoids
        any smoothing-induced bias.

    Stage 2 – In-hull, degenerate containing triangle (|det A| < tol):
        Fall back to kernel-smoothed estimate using only non-degenerate
        triangles with a narrow bandwidth (mean edge length, not 2×).

    Stage 3 – Out-of-hull:
        Project to nearest hull boundary edge, then apply Stage 1/2 at
        the projected point.

    This eliminates the two bugs in MeshHyperelasticModel:
      (a) kernel contamination by thin/elongated boundary triangles, and
      (b) unreliable nearest-centroid fallback for out-of-hull queries.
    """

    # Minimum triangle aspect ratio (det / max_edge²) below which we
    # skip the triangle in the kernel fallback.
    DEGENERATE_TOL = 1e-4

    def __init__(self, cloud: MooneyRivlinPointCloud, K: float = K_DEFAULT,
                 bandwidth: float | None = None):
        super().__init__(cloud, K=K, bandwidth=bandwidth)

        simp = self.tri.simplices
        I1, I2 = cloud.I1, cloud.I2

        # ── Per-vertex gradient (averaging over surrounding triangles) ────────
        # Needed for barycentric vertex-interpolation of gradients.
        n_pts = len(I1)
        vtx_grad_sum   = np.zeros((n_pts, 2))
        vtx_grad_count = np.zeros(n_pts, dtype=int)
        for t, v in enumerate(simp):
            g = self._tri_grads[t]
            for vi in v:
                vtx_grad_sum[vi]   += g
                vtx_grad_count[vi] += 1
        vtx_grad_count = np.maximum(vtx_grad_count, 1)
        self._vtx_grads = vtx_grad_sum / vtx_grad_count[:, None]  # (n_pts, 2)

        # ── Narrow bandwidth: mean edge length (not 2×) ───────────────────────
        edge_lens = [
            np.hypot(I1[simp[:, a]] - I1[simp[:, b]],
                     I2[simp[:, a]] - I2[simp[:, b]])
            for a, b in [(0, 1), (1, 2), (0, 2)]
        ]
        self._narrow_bw = float(np.mean(np.concatenate(edge_lens)))

        # ── Identify degenerate triangles ─────────────────────────────────────
        self._is_degenerate = np.zeros(len(simp), dtype=bool)
        for t, v in enumerate(simp):
            xi, yi = I1[v], I2[v]
            A = np.column_stack([xi[1:] - xi[0], yi[1:] - yi[0]])
            det  = abs(np.linalg.det(A))
            edge_max = max(np.hypot(xi[i]-xi[j], yi[i]-yi[j])
                           for i, j in [(0,1),(1,2),(0,2)])
            if edge_max > 0 and det / edge_max**2 < self.DEGENERATE_TOL:
                self._is_degenerate[t] = True

        # ── Build boundary-edge cache (for out-of-hull clamping) ─────────────
        edge_cnt: dict = {}
        for v in simp:
            for a, b in [(0, 1), (1, 2), (0, 2)]:
                k = tuple(sorted([v[a], v[b]]))
                edge_cnt[k] = edge_cnt.get(k, 0) + 1
        self._boundary_edges_bary = [
            (self.pts2d[a], self.pts2d[b])
            for (a, b), cnt in edge_cnt.items() if cnt == 1
        ]

    # ── Hull-boundary projection ───────────────────────────────────────────

    def _clamp_to_hull(self, I1_q: np.ndarray, I2_q: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
        pts_q = np.column_stack([I1_q, I2_q])
        sids  = self.tri.find_simplex(pts_q)
        out   = sids < 0
        if not out.any():
            return I1_q.copy(), I2_q.copy()

        I1_c, I2_c = I1_q.copy(), I2_q.copy()
        for q in np.where(out)[0]:
            qp = pts_q[q]
            best_d = np.inf; best_p = qp.copy()
            for p1, p2 in self._boundary_edges_bary:
                seg = p2 - p1
                t_p = np.clip(np.dot(qp - p1, seg) /
                              (np.dot(seg, seg) + 1e-300), 0.0, 1.0)
                proj = p1 + t_p * seg
                d = np.hypot(qp[0]-proj[0], qp[1]-proj[1])
                if d < best_d:
                    best_d = d; best_p = proj
            I1_c[q] = best_p[0]; I2_c[q] = best_p[1]
        return I1_c, I2_c

    # ── Gradient evaluation ────────────────────────────────────────────────

    def get_dW_dI(self, I1_q: np.ndarray, I2_q: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:

        # Stage 3: clamp out-of-hull to boundary
        I1_q, I2_q = self._clamp_to_hull(I1_q, I2_q)

        n      = len(I1_q)
        dW1    = np.zeros(n)
        dW2    = np.zeros(n)
        pts_q  = np.column_stack([I1_q, I2_q])
        sids   = self.tri.find_simplex(pts_q)

        I1_all = self.cloud.I1
        I2_all = self.cloud.I2
        simp   = self.tri.simplices

        for q in range(n):
            t = sids[q]

            if t >= 0 and not self._is_degenerate[t]:
                # ── Stage 1: barycentric interpolation in containing triangle ──
                v = simp[t]
                # Barycentric coordinates
                xi, yi = I1_all[v], I2_all[v]
                T  = np.array([[xi[1]-xi[0], xi[2]-xi[0]],
                                [yi[1]-yi[0], yi[2]-yi[0]]])
                rhs = np.array([I1_q[q]-xi[0], I2_q[q]-yi[0]])
                try:
                    lam12 = np.linalg.solve(T, rhs)
                    lam   = np.array([1.0-lam12.sum(), lam12[0], lam12[1]])
                    lam   = np.clip(lam, 0.0, 1.0)
                    lam  /= lam.sum()
                except np.linalg.LinAlgError:
                    lam = np.array([1/3, 1/3, 1/3])
                # Interpolate vertex gradients
                dW1[q] = lam @ self._vtx_grads[v, 0]
                dW2[q] = lam @ self._vtx_grads[v, 1]

            else:
                # ── Stage 2: narrow-bandwidth kernel, skip degenerate tris ───
                h2 = 2.0 * self._narrow_bw**2
                cxy = self._tri_centroids
                dx  = cxy[:, 0] - I1_q[q]
                dy  = cxy[:, 1] - I2_q[q]
                valid = ~self._is_degenerate
                w_all = np.where(valid,
                                 np.exp(-(dx*dx+dy*dy) / h2),
                                 0.0)
                sw = w_all.sum()
                if sw < 1e-30:
                    k = np.argmin(np.where(valid, dx*dx+dy*dy, np.inf))
                    dW1[q] = self._tri_grads[k, 0]
                    dW2[q] = self._tri_grads[k, 1]
                else:
                    dW1[q] = (w_all @ self._tri_grads[:, 0]) / sw
                    dW2[q] = (w_all @ self._tri_grads[:, 1]) / sw

        return dW1, dW2


class RobustMeshModel(MeshHyperelasticModel):
    """
    Production-quality mesh model with two bug fixes for Fig D artifacts:

    Fix 1 – MAD-based outlier rejection (in-hull rogue triangle gradients)
    -----------------------------------------------------------------------
    The Delaunay triangulation of the (I1, I2) point cloud creates O(√N)
    long-thin "spoke" triangles connecting the corners of the stretch-space
    cloud (e.g., vertices at I1=[16.5, 13.7, 3.0]).  These triangles have
    high condition numbers and gradients up to ±9 GPa (vs expected ~1 GPa).
    With kernel bandwidth 2×mean_edge, they get non-negligible weight for
    in-hull queries near I1=9, pulling estimates far from the true value.

    Solution: after computing per-triangle gradients, compute the Median
    Absolute Deviation (MAD) separately for dW/dI1 and dW/dI2.  Triangles
    whose gradient exceeds 5-σ_MAD from the median are flagged and given
    zero weight in the kernel sum.

    Fix 2 – Hull-boundary clamping (out-of-hull extrapolation)
    -----------------------------------------------------------
    Query points with (I1, I2) outside the training hull (physically
    unreachable stretch combinations) are projected to the nearest edge of
    the convex boundary before gradient evaluation.
    """

    SIGMA_CUTOFF = 5.0   # MAD-based outlier threshold (5-σ equivalent)

    def __init__(self, cloud: MooneyRivlinPointCloud, K: float = K_DEFAULT,
                 bandwidth: float | None = None):
        super().__init__(cloud, K=K, bandwidth=bandwidth)

        # ── Fix 1: flag outlier triangle gradients ───────────────────────────
        from scipy.stats import median_abs_deviation as _mad
        self._valid_tri = np.ones(self._n_tri, dtype=bool)
        for col in (0, 1):
            g = self._tri_grads[:, col]
            med = np.median(g)
            mad = _mad(g, scale='normal')   # scale='normal' → consistent σ
            lo  = med - self.SIGMA_CUTOFF * mad
            hi  = med + self.SIGMA_CUTOFF * mad
            self._valid_tri &= (g >= lo) & (g <= hi)

        n_flagged = (~self._valid_tri).sum()
        if n_flagged > 0:
            import warnings
            warnings.warn(
                f"RobustMeshModel: flagged {n_flagged}/{self._n_tri} triangles "
                f"({100*n_flagged/self._n_tri:.1f}%) as outlier gradients "
                f"and excluded them from kernel interpolation.",
                UserWarning, stacklevel=2)

        # ── Fix 2: boundary edge cache ───────────────────────────────────────
        simp = self.tri.simplices
        edge_cnt: dict = {}
        for v in simp:
            for a, b in [(0, 1), (1, 2), (0, 2)]:
                k = tuple(sorted([v[a], v[b]]))
                edge_cnt[k] = edge_cnt.get(k, 0) + 1
        self._hull_edges = [
            (self.pts2d[a], self.pts2d[b])
            for (a, b), cnt in edge_cnt.items() if cnt == 1
        ]

    # ── Out-of-hull projection ────────────────────────────────────────────────

    def _clamp_to_hull(self, I1_q: np.ndarray, I2_q: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
        pts_q = np.column_stack([I1_q, I2_q])
        sids  = self.tri.find_simplex(pts_q)
        out   = sids < 0
        if not out.any():
            return I1_q.copy(), I2_q.copy()

        I1_c, I2_c = I1_q.copy(), I2_q.copy()
        for q in np.where(out)[0]:
            qp = pts_q[q]
            best_d = np.inf; best_p = qp.copy()
            for p1, p2 in self._hull_edges:
                seg = p2 - p1
                t_p = np.clip(np.dot(qp - p1, seg) /
                              (np.dot(seg, seg) + 1e-300), 0.0, 1.0)
                proj = p1 + t_p * seg
                d = np.hypot(qp[0]-proj[0], qp[1]-proj[1])
                if d < best_d:
                    best_d = d; best_p = proj
            I1_c[q] = best_p[0]; I2_c[q] = best_p[1]
        return I1_c, I2_c

    # ── Gradient evaluation ───────────────────────────────────────────────────

    def get_dW_dI(self, I1_q: np.ndarray, I2_q: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:

        # Fix 2 applied first
        I1_q, I2_q = self._clamp_to_hull(I1_q, I2_q)

        n    = len(I1_q)
        dW1  = np.zeros(n)
        dW2  = np.zeros(n)
        h2   = 2.0 * self.bandwidth**2
        cxy  = self._tri_centroids

        for q in range(n):
            dx    = cxy[:, 0] - I1_q[q]
            dy    = cxy[:, 1] - I2_q[q]
            dist2 = dx*dx + dy*dy
            # Fix 1: zero weight for outlier triangles
            w     = np.where(self._valid_tri,
                             np.exp(-dist2 / h2),
                             0.0)
            sw = w.sum()
            if sw < 1e-30:
                # Fallback: nearest valid triangle
                k = np.argmin(np.where(self._valid_tri, dist2, np.inf))
                dW1[q] = self._tri_grads[k, 0]
                dW2[q] = self._tri_grads[k, 1]
            else:
                dW1[q] = (w @ self._tri_grads[:, 0]) / sw
                dW2[q] = (w @ self._tri_grads[:, 1]) / sw

        return dW1, dW2
