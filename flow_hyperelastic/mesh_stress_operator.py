"""Differentiable, fixed-geometry operators for the existing constitutive mesh.

These operators reproduce ``ConstitutiveMeshModel.query``'s triangulated,
vertex-averaged gradients. They do not change that interpolation scheme or
claim that its recovered gradients are exact derivatives of its linear energy.
Out-of-hull queries are excluded, as in ``compute_stress_predictions``, rather
than extrapolated. Energy and stress retain the caller's physical units.

The triangulation follows ``grid_triangulation``: ``triangulation=None``
(default) = the process default, 'grid_bs' unless changed with
grid_triangulation.set_default_rule or $FLOW_MESH_TRIANGULATION; 'grid_bs' =
every tensor-grid cell split along its top-left/bottom-right diagonal,
deterministic across platforms and round-off; 'delaunay' = qhull's own
choice, the legacy behaviour bit for bit.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from grid_triangulation import triangulate_cached

from stress_formulas import (
    mode_coords, nominal_stress_coeffs,
    nominal_stress_from_invariants,
)


def _vertex_gradient_matrices(points, simplices):
    """Linear version of ConstitutiveMeshModel._precompute_gradients."""
    a, b, c = (points[simplices[:, i]] for i in range(3))
    det = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
           - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    valid = np.abs(det) > 1e-20
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    gx = np.stack([b[:, 1] - c[:, 1], c[:, 1] - a[:, 1],
                   a[:, 1] - b[:, 1]], axis=1) * inv_det[:, None]
    gy = np.stack([c[:, 0] - b[:, 0], a[:, 0] - c[:, 0],
                   b[:, 0] - a[:, 0]], axis=1) * inv_det[:, None]
    n = len(points)
    counts = np.maximum(np.bincount(simplices.ravel(), minlength=n), 1)
    rows, cols, dx, dy = [], [], [], []
    for row_slot in range(3):
        ri = simplices[:, row_slot]
        for col_slot in range(3):
            rows.append(ri)
            cols.append(simplices[:, col_slot])
            dx.append(gx[:, col_slot] / counts[ri])
            dy.append(gy[:, col_slot] / counts[ri])
    ij = (np.concatenate(rows), np.concatenate(cols))
    return tuple(sparse.coo_matrix((np.concatenate(d), ij), shape=(n, n)).tocsr()
                 for d in (dx, dy))


class MeshQueryOperator:
    """A fixed linear map from grid energies to the retained query values.

    ``matrix`` is float64 CSR, with columns in ``W[mask]`` order. ``keep_indices``
    and ``excluded_indices`` refer to the ORIGINAL supplied query vector.
    ``apply(W)`` accepts NumPy arrays or torch tensors with final dimensions
    ``(H, W)`` and preserves leading dimensions: (B,1,H,W) -> (B,1,K).
    Torch application is differentiable with respect to W, not the geometry.
    """

    def __init__(self, matrix, mask, keep_indices, n_queries):
        self.matrix = matrix.tocsr()
        self.grid_shape = tuple(mask.shape)
        self.flat_indices = np.flatnonzero(mask.ravel())
        self.keep_indices = np.asarray(keep_indices, dtype=np.int64)
        self.n_queries = int(n_queries)
        retained = np.zeros(self.n_queries, dtype=bool)
        retained[self.keep_indices] = True
        self.excluded_indices = np.flatnonzero(~retained)
        self._torch_cache = {}

    def apply(self, W):
        if tuple(W.shape[-2:]) != self.grid_shape:
            raise ValueError("energy grid shape does not match operator geometry")
        if isinstance(W, np.ndarray):
            vertices = W.reshape(W.shape[:-2] + (-1,))[..., self.flat_indices]
            flat = vertices.reshape((-1, vertices.shape[-1]))
            result = (self.matrix @ flat.T).T
            return result.reshape(W.shape[:-2] + (len(self.keep_indices),))
        import torch
        if not torch.is_tensor(W):
            raise TypeError("W must be a NumPy array or torch tensor")
        key = (str(W.device), W.dtype)
        if key not in self._torch_cache:
            # Few stress observations (typically <100) make this dense map small.
            self._torch_cache[key] = (
                torch.as_tensor(self.matrix.toarray(), device=W.device, dtype=W.dtype),
                torch.as_tensor(self.flat_indices, device=W.device, dtype=torch.long),
            )
        matrix, indices = self._torch_cache[key]
        vertices = W.reshape(W.shape[:-2] + (-1,)).index_select(-1, indices)
        return torch.matmul(vertices, matrix.transpose(0, 1))

    def domain_info(self):
        return {"n_requested": self.n_queries,
                "n_retained": int(len(self.keep_indices)),
                "keep_indices": self.keep_indices.tolist(),
                "excluded_indices": self.excluded_indices.tolist()}


class MeshStressOperator:
    """Prepare query operators using the production mesh's exact geometry.

    ``stress(mode, lams, convention='path')`` returns nominal stresses.
    ``derivative(x1, x2, axis=0|1)`` returns derivatives with respect to the
    PHYSICAL coordinates, including 1/lambda for a log-coordinate mesh.
    The principal adapter currently consumes physical-coordinate meshes; use
    ``mesh_log_coords=False`` to match it, and True for log-mesh reporting.
    ``triangulation``: None (default: grid_triangulation.default_rule(),
    i.e. 'grid_bs'), 'grid_bs' (deterministic backslash cell diagonals) or
    'delaunay' (legacy qhull choice, bitwise the previous operator); the
    rule used is ``self.triangulation`` and ``self.tri.info()`` carries its
    diagnostics.
    """

    def __init__(self, X1ax, X2ax, mask, representation="principal_stretch",
                 mesh_log_coords=False, triangulation=None):
        if representation not in ("principal_stretch", "invariant"):
            raise ValueError("unknown representation: %r" % representation)
        if mesh_log_coords and representation != "principal_stretch":
            raise ValueError("log mesh coordinates require principal_stretch representation")
        self.axes = tuple(np.array(a, dtype=np.float64, copy=True) for a in (X1ax, X2ax))
        for axis in self.axes:
            if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                    or np.any(np.diff(axis) <= 0)):
                raise ValueError("grid axes must be finite, strictly increasing 1-D arrays")
            if mesh_log_coords and np.any(axis <= 0):
                raise ValueError("log mesh coordinates must be strictly positive")
        self.mask = np.array(mask, dtype=bool, copy=True)
        if self.mask.shape != tuple(len(a) for a in self.axes):
            raise ValueError("mask shape does not match axes")
        if self.mask.sum() < 3:
            raise ValueError("mesh requires at least three admissible vertices")
        self.representation = representation
        self.mesh_log_coords = bool(mesh_log_coords)
        X1, X2 = np.meshgrid(*self.axes, indexing="ij")
        self.points = np.column_stack([X1[self.mask], X2[self.mask]])
        if self.mesh_log_coords:
            self.points = np.log(self.points)
        # Same triangulation of the same points as ConstitutiveMeshModel (which
        # also re-triangulates its vertices, regardless of saved faces); cached
        # and shared with every operator on these points, so read-only.
        self.tri = triangulate_cached(self.points, triangulation)
        self.triangulation = self.tri.rule
        self.G1, self.G2 = _vertex_gradient_matrices(self.points, self.tri.simplices)

    def _derivative_rows(self, x1, x2):
        x1, x2 = np.broadcast_arrays(np.asarray(x1, dtype=np.float64),
                                     np.asarray(x2, dtype=np.float64))
        physical = np.column_stack([x1.ravel(), x2.ravel()])
        valid = np.isfinite(physical).all(axis=1)
        if self.mesh_log_coords:
            valid &= (physical > 0).all(axis=1)
        indices = np.flatnonzero(valid)
        query = physical[indices]
        if self.mesh_log_coords:
            query = np.log(query)
        simplex = self.tri.find_simplex(query)
        keep = indices[simplex >= 0]
        si = simplex[simplex >= 0]
        query = query[simplex >= 0]
        vi = self.tri.simplices[si]
        # Same barycentric coordinates as the mesh's piecewise-linear query.
        b12 = np.einsum("nij,nj->ni", self.tri.transform[si, :2, :2],
                        query - self.tri.transform[si, 2])
        bary = np.column_stack([b12, 1.0 - b12.sum(axis=1)])
        B = sparse.coo_matrix((bary.ravel(),
                               (np.repeat(np.arange(len(keep)), 3), vi.ravel())),
                              shape=(len(keep), len(self.points))).tocsr()
        d1, d2 = B @ self.G1, B @ self.G2
        if self.mesh_log_coords:
            d1 = sparse.diags(1.0 / physical[keep, 0]) @ d1
            d2 = sparse.diags(1.0 / physical[keep, 1]) @ d2
        return d1, d2, keep, len(physical)

    def derivative(self, x1, x2, axis=0):
        if axis not in (0, 1):
            raise ValueError("derivative axis must be 0 or 1")
        d1, d2, keep, n = self._derivative_rows(x1, x2)
        return MeshQueryOperator((d1, d2)[axis], self.mask, keep, n)

    def stress(self, mode, lams, convention="path"):
        lams = np.atleast_1d(np.asarray(lams, dtype=np.float64))
        if lams.ndim != 1 or not np.isfinite(lams).all() or np.any(lams <= 0):
            raise ValueError("stretches must be a finite, positive 1-D vector")
        x1, x2 = mode_coords(mode, lams, self.representation)
        d1, d2, keep, n = self._derivative_rows(x1, x2)
        lam = lams[keep]
        if self.representation == "principal_stretch":
            c1, c2 = nominal_stress_coeffs(lam, mode, convention)
        else:
            c1 = nominal_stress_from_invariants(1.0, 0.0, lam, mode)
            c2 = nominal_stress_from_invariants(0.0, 1.0, lam, mode)
        c1 = np.broadcast_to(c1, lam.shape)
        c2 = np.broadcast_to(c2, lam.shape)
        C = sparse.diags(c1) @ d1 + sparse.diags(c2) @ d2
        return MeshQueryOperator(C, self.mask, keep, n)
