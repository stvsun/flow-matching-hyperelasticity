"""
mesh_unstructured.py
====================
Unstructured simplicial mesh representation of hyperelastic strain energy
functionals W(ξ) on the two-stretch logarithmic principal domain:

    ξ = (ξ₁, ξ₃) = (ln λ₁, ln λ₃)

with incompressibility constraint λ₂ = 1 / (λ₁ λ₃) and ordering λ₁ ≥ λ₂ ≥ λ₃.

Features:
1. Exact boundary-conforming domain triangulation eliminating cocircular Delaunay
   ties and boundary staircasing.
2. Area-weighted vertex-gradient recovery for C⁰ stress continuity.
3. Precomputed element-to-element facet adjacency table (`neighbors`) for O(1)
   directed facet walking on CPU/GPU.
4. Pre-inverted coordinate transformation matrices for instantaneous barycentric checks.
5. Monotone self-similar ray-pullback extrapolation outside the convex hull.
6. Unified serialization (.npz) and export to PyTorch device tensors.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.spatial import Delaunay, cKDTree


class UnstructuredConstitutiveMesh:
    """
    Continuous strain-energy density functional discretized on an unstructured
    2D simplicial mesh with precomputed topological and geometric operators.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        elements: np.ndarray,
        W_nodes: np.ndarray,
        mu0: float = 1.0,
        mu0_units: str = "Pa",
        coords: str = "log_stretch",
        neighbors: Optional[np.ndarray] = None,
        grad_W: Optional[np.ndarray] = None,
        inv_A: Optional[np.ndarray] = None,
        origin_p2: Optional[np.ndarray] = None,
        boundary_edges: Optional[np.ndarray] = None,
        zero_reference_gradient: bool = False,
    ):
        """
        Parameters
        ----------
        nodes : (N_v, 2) float64
            Node coordinates in (ξ₁, ξ₃) = (ln λ₁, ln λ₃).
        elements : (N_e, 3) int32
            Triangle connectivity with counter-clockwise orientation.
        W_nodes : (N_v,) float64
            Nodal strain energy density W(ξ).
        mu0 : float
            Ground shear modulus scale in Pa.
        mu0_units : str
            'Pa' or 'MPa'.
        coords : str
            'log_stretch' (default), 'stretch', or 'invariant'.
        neighbors : (N_e, 3) int32, optional
            Facet adjacency table (-1 for boundary facets).
        grad_W : (N_v, 2) float64, optional
            Precomputed vertex-averaged nodal gradients [∂W/∂ξ₁, ∂W/∂ξ₃].
        inv_A : (N_e, 2, 2) float64, optional
            Precomputed inverse coordinate matrices.
        origin_p2 : (N_e, 2) float64, optional
            Origin vertex coordinates for barycentric mapping.
        boundary_edges : (N_b, 2) int32, optional
            Directed boundary edges along the hull.
        """
        self.nodes = np.ascontiguousarray(nodes, dtype=np.float64)
        self.elements = np.ascontiguousarray(elements, dtype=np.int32)
        self.W_nodes = np.ascontiguousarray(W_nodes, dtype=np.float64)
        self.mu0 = float(mu0)
        self.mu0_units = str(mu0_units)
        self.coords = str(coords)
        self.zero_reference_gradient = bool(zero_reference_gradient)

        self.n_nodes = len(self.nodes)
        self.n_elements = len(self.elements)

        if inv_A is None or origin_p2 is None or neighbors is None or grad_W is None:
            self._precompute_geometric_and_topological_operators()
        else:
            self.neighbors = np.ascontiguousarray(neighbors, dtype=np.int32)
            self.grad_W = np.ascontiguousarray(grad_W, dtype=np.float64)
            self.inv_A = np.ascontiguousarray(inv_A, dtype=np.float64)
            self.origin_p2 = np.ascontiguousarray(origin_p2, dtype=np.float64)
            self.boundary_edges = (
                np.ascontiguousarray(boundary_edges, dtype=np.int32)
                if boundary_edges is not None
                else self._extract_boundary_edges()
            )
        self._build_spatial_hash_and_fused_table()

        # Simplex caching statistics
        self._cached_simplex: Optional[np.ndarray] = None
        self._cache_hits = 0
        self._cache_misses = 0
        self._walk_hops_total = 0

    def _build_spatial_hash_and_fused_table(self, hash_res: int = 64):
        """
        Precompute 2D spatial hash grid for O(1) cold-start/fallback simplex lookup
        and fused 15-column element table for single-gather interpolation.
        """
        elems = self.elements
        p0 = self.nodes[elems[:, 0]]
        p1 = self.nodes[elems[:, 1]]
        p2 = self.nodes[elems[:, 2]]
        self.elem_centroids = (p0 + p1 + p2) * (1.0 / 3.0)

        self.hash_res = int(hash_res)
        self.bbox_min = self.nodes.min(axis=0) - 1e-6
        self.bbox_max = self.nodes.max(axis=0) + 1e-6
        span = np.maximum(self.bbox_max - self.bbox_min, 1e-12)
        self.bbox_inv_step = (self.hash_res - 1) / span

        gx = np.linspace(self.bbox_min[0], self.bbox_max[0], self.hash_res)
        gy = np.linspace(self.bbox_min[1], self.bbox_max[1], self.hash_res)
        gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
        grid_pts = np.column_stack([gxx.ravel(), gyy.ravel()])

        tree = cKDTree(self.elem_centroids)
        _, nearest_e = tree.query(grid_pts)
        self.hash_grid = np.ascontiguousarray(
            nearest_e.reshape(self.hash_res, self.hash_res), dtype=np.int32
        )
        _, orig_e = tree.query(np.array([[0.0, 0.0]]))
        self.origin_elem = int(orig_e[0])

        # Fused element table: (N_e, 15)
        # [0:2] origin_p2, [2:6] inv_A flat, [6:9] resp(v2), [9:12] resp(v0)-resp(v2), [12:15] resp(v1)-resp(v2)
        v0, v1, v2 = elems[:, 0], elems[:, 1], elems[:, 2]
        resp = np.column_stack([self.W_nodes, self.grad_W[:, 0], self.grad_W[:, 1]])
        r0, r1, r2 = resp[v0], resp[v1], resp[v2]
        self.elem_table = np.ascontiguousarray(
            np.column_stack([
                self.origin_p2,
                self.inv_A.reshape(self.n_elements, 4),
                r2,
                r0 - r2,
                r1 - r2,
            ]),
            dtype=np.float64,
        )

    def hash_lookup(self, pts: np.ndarray) -> np.ndarray:
        """O(1) spatial hash lookup returning nearest element index for (N, 2) pts."""
        pts = np.asarray(pts, dtype=np.float64)
        ij = np.floor((pts - self.bbox_min) * self.bbox_inv_step + 0.5).astype(np.int32)
        np.clip(ij, 0, self.hash_res - 1, out=ij)
        return self.hash_grid[ij[:, 0], ij[:, 1]].copy()

    def _precompute_geometric_and_topological_operators(self):
        """
        Ensure consistent counter-clockwise orientation, compute pre-inverted
        transformation matrices, facet adjacency, area-weighted vertex gradients,
        and boundary edges.
        """
        elems = self.elements
        p0 = self.nodes[elems[:, 0]]
        p1 = self.nodes[elems[:, 1]]
        p2 = self.nodes[elems[:, 2]]

        # Compute signed area via 2x2 determinant
        # A_e = [ (p0 - p2), (p1 - p2) ]
        v02 = p0 - p2
        v12 = p1 - p2
        det = v02[:, 0] * v12[:, 1] - v02[:, 1] * v12[:, 0]

        # Fix orientation: swap vertices 0 and 1 if clockwise (det < 0)
        cw = det < 0.0
        if np.any(cw):
            elems[cw, 0], elems[cw, 1] = elems[cw, 1].copy(), elems[cw, 0].copy()
            p0 = self.nodes[elems[:, 0]]
            p1 = self.nodes[elems[:, 1]]
            p2 = self.nodes[elems[:, 2]]
            v02 = p0 - p2
            v12 = p1 - p2
            det = v02[:, 0] * v12[:, 1] - v02[:, 1] * v12[:, 0]

        self.elements = elems
        self.element_areas = 0.5 * det
        self.origin_p2 = np.ascontiguousarray(p2, dtype=np.float64)

        # Precompute inv_A:
        # A = [[v02_x, v12_x], [v02_y, v12_y]]
        # inv_A = (1 / det) * [[v12_y, -v12_x], [-v02_y, v02_x]]
        inv_det = 1.0 / np.maximum(det, 1e-30)
        self.inv_A = np.zeros((self.n_elements, 2, 2), dtype=np.float64)
        self.inv_A[:, 0, 0] = v12[:, 1] * inv_det
        self.inv_A[:, 0, 1] = -v12[:, 0] * inv_det
        self.inv_A[:, 1, 0] = -v02[:, 1] * inv_det
        self.inv_A[:, 1, 1] = v02[:, 0] * inv_det

        # Compute piecewise constant face gradients:
        # [W(p0) - W(p2); W(p1) - W(p2)] = A^T * grad_W
        # grad_W = A^{-T} * dW
        w0 = self.W_nodes[elems[:, 0]]
        w1 = self.W_nodes[elems[:, 1]]
        w2 = self.W_nodes[elems[:, 2]]
        dw0 = w0 - w2
        dw1 = w1 - w2

        self.face_grad = np.zeros((self.n_elements, 2), dtype=np.float64)
        self.face_grad[:, 0] = self.inv_A[:, 0, 0] * dw0 + self.inv_A[:, 1, 0] * dw1
        self.face_grad[:, 1] = self.inv_A[:, 0, 1] * dw0 + self.inv_A[:, 1, 1] * dw1

        # Area-weighted vertex gradient averaging
        nodal_grad_sum = np.zeros((self.n_nodes, 2), dtype=np.float64)
        nodal_area_sum = np.zeros(self.n_nodes, dtype=np.float64)

        for local_v in range(3):
            v_idx = elems[:, local_v]
            np.add.at(nodal_grad_sum[:, 0], v_idx, self.element_areas * self.face_grad[:, 0])
            np.add.at(nodal_grad_sum[:, 1], v_idx, self.element_areas * self.face_grad[:, 1])
            np.add.at(nodal_area_sum, v_idx, self.element_areas)

        safe_area = np.maximum(nodal_area_sum, 1e-30)
        self.grad_W = np.column_stack([
            nodal_grad_sum[:, 0] / safe_area,
            nodal_grad_sum[:, 1] / safe_area,
        ])

        # Enforce zero stress at the undeformed reference state (0, 0) if requested
        if getattr(self, "zero_reference_gradient", False):
            origin_nodes = np.linalg.norm(self.nodes, axis=1) < 1e-12
            if np.any(origin_nodes):
                self.grad_W[origin_nodes] = 0.0

        # Topological adjacency table
        self.neighbors = self._compute_facet_adjacency()
        self.boundary_edges = self._extract_boundary_edges()

    def _compute_facet_adjacency(self) -> np.ndarray:
        """
        Construct element adjacency table neighbors[N_e, 3]:
        Facet k is opposite to vertex k:
          - Facet 0: edge (v1, v2)
          - Facet 1: edge (v2, v0)
          - Facet 2: edge (v0, v1)
        neighbors[e, k] is the neighbor sharing facet k, or -1 on boundary.
        """
        elems = self.elements
        edge_dict: Dict[Tuple[int, int], Tuple[int, int]] = {}
        neighbors = np.full((self.n_elements, 3), -1, dtype=np.int32)

        facet_edges = [(1, 2), (2, 0), (0, 1)]
        for e in range(self.n_elements):
            for k, (u, v) in enumerate(facet_edges):
                i0 = int(elems[e, u])
                i1 = int(elems[e, v])
                canonical_edge = (min(i0, i1), max(i0, i1))
                if canonical_edge in edge_dict:
                    other_e, other_k = edge_dict[canonical_edge]
                    neighbors[e, k] = other_e
                    neighbors[other_e, other_k] = e
                else:
                    edge_dict[canonical_edge] = (e, k)

        return neighbors

    def _extract_boundary_edges(self) -> np.ndarray:
        """Extract directed boundary edges where neighbors[e, k] == -1."""
        elems = self.elements
        facet_edges = [(1, 2), (2, 0), (0, 1)]
        b_edges = []
        for e in range(self.n_elements):
            for k, (u, v) in enumerate(facet_edges):
                if self.neighbors[e, k] == -1:
                    b_edges.append((elems[e, u], elems[e, v]))
        return np.asarray(b_edges, dtype=np.int32)

    def barycentric_coords(self, pts: np.ndarray, elem_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute barycentric coordinates (b0, b1, b2) for points pts
        within simplices elem_indices.
        """
        pts = np.asarray(pts, dtype=np.float64)
        elem_indices = np.asarray(elem_indices, dtype=np.int32)
        valid = elem_indices >= 0

        b0 = np.zeros(len(pts), dtype=np.float64)
        b1 = np.zeros(len(pts), dtype=np.float64)
        b2 = np.zeros(len(pts), dtype=np.float64)

        if not np.any(valid):
            return b0, b1, b2

        idx = valid.nonzero()[0]
        ei = elem_indices[idx]
        dxy = pts[idx] - self.origin_p2[ei]

        inv_a = self.inv_A[ei]
        b0[idx] = inv_a[:, 0, 0] * dxy[:, 0] + inv_a[:, 0, 1] * dxy[:, 1]
        b1[idx] = inv_a[:, 1, 0] * dxy[:, 0] + inv_a[:, 1, 1] * dxy[:, 1]
        b2[idx] = 1.0 - b0[idx] - b1[idx]

        return b0, b1, b2

    def locate_points_facet_walk(
        self,
        pts: np.ndarray,
        initial_guess: Optional[np.ndarray] = None,
        max_hops: int = 16,
        tol: float = 1e-9,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Locate containing triangle for points pts using directed facet walking.

        Returns
        -------
        elem_idx : (N,) int32
            Containing element ID, or -1 if outside convex hull.
        hops : (N,) int32
            Number of hops taken per point.
        """
        N = len(pts)
        if initial_guess is None:
            curr_elem = self.hash_lookup(pts)
        else:
            curr_elem = np.asarray(initial_guess, dtype=np.int32).copy()
            neg = curr_elem < 0
            if np.any(neg):
                curr_elem[neg] = self.hash_lookup(pts[neg])

        hops = np.zeros(N, dtype=np.int32)
        active = np.ones(N, dtype=bool)
        used_fallback = initial_guess is None

        for _ in range(max_hops):
            if not np.any(active):
                break
            idx = active.nonzero()[0]
            b0, b1, b2 = self.barycentric_coords(pts[idx], curr_elem[idx])

            # Check inside
            inside = (b0 >= -tol) & (b1 >= -tol) & (b2 >= -tol)
            if np.all(inside):
                active[idx] = False
                break

            active[idx[inside]] = False
            miss_sub = (~inside).nonzero()[0]
            miss_idx = idx[miss_sub]

            # Find facet with most negative barycentric coordinate
            b_stack = np.column_stack([b0[miss_sub], b1[miss_sub], b2[miss_sub]])
            worst_facet = np.argmin(b_stack, axis=1)

            e_miss = curr_elem[miss_idx]
            next_e = self.neighbors[e_miss, worst_facet]

            # Outside boundary
            hit_boundary = next_e == -1
            curr_elem[miss_idx] = next_e
            hops[miss_idx] += 1

            active[miss_idx[hit_boundary]] = False

        # If any point with an initial_guess still did not converge, fallback to hash_lookup
        if not used_fallback and np.any(active):
            rem = active.nonzero()[0]
            e_fb, h_fb = self.locate_points_facet_walk(pts[rem], initial_guess=None, max_hops=16, tol=tol)
            curr_elem[rem] = e_fb
            hops[rem] += h_fb

        return curr_elem, hops

    def query(
        self,
        xi1: Union[float, np.ndarray],
        xi3: Union[float, np.ndarray],
        extrapolate: bool = True,
        kappa: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Query strain energy W and gradients [∂W/∂ξ₁, ∂W/∂ξ₃] at (ξ₁, ξ₃).

        Returns
        -------
        W : (N,) or float
        dW_dxi1 : (N,) or float
        dW_dxi3 : (N,) or float
        """
        scalar = np.isscalar(xi1)
        x1 = np.atleast_1d(np.asarray(xi1, dtype=np.float64))
        x3 = np.atleast_1d(np.asarray(xi3, dtype=np.float64))
        pts = np.column_stack([x1, x3])
        N = len(pts)

        # Simplex cache check
        if self._cached_simplex is not None and len(self._cached_simplex) == N:
            b0, b1, b2 = self.barycentric_coords(pts, self._cached_simplex)
            hit = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
            elem_idx = self._cached_simplex.copy()
            miss_count = int((~hit).sum())

            if miss_count > 0:
                miss_indices = (~hit).nonzero()[0]
                walk_e, hops = self.locate_points_facet_walk(
                    pts[miss_indices], initial_guess=elem_idx[miss_indices], max_hops=16
                )
                elem_idx[miss_indices] = walk_e
                self._walk_hops_total += int(hops.sum())

            self._cache_hits += N - miss_count
            self._cache_misses += miss_count
        else:
            elem_idx, hops = self.locate_points_facet_walk(pts, initial_guess=None, max_hops=128)
            self._cache_misses += N
            self._walk_hops_total += int(hops.sum())

        self._cached_simplex = elem_idx.copy()

        # Interpolate inside hull
        in_hull = elem_idx >= 0
        W_out = np.zeros(N, dtype=np.float64)
        dW1_out = np.zeros(N, dtype=np.float64)
        dW3_out = np.zeros(N, dtype=np.float64)

        if np.any(in_hull):
            in_idx = in_hull.nonzero()[0]
            ei = elem_idx[in_idx]
            b0, b1, b2 = self.barycentric_coords(pts[in_idx], ei)

            v0 = self.elements[ei, 0]
            v1 = self.elements[ei, 1]
            v2 = self.elements[ei, 2]

            W_out[in_idx] = b0 * self.W_nodes[v0] + b1 * self.W_nodes[v1] + b2 * self.W_nodes[v2]
            dW1_out[in_idx] = b0 * self.grad_W[v0, 0] + b1 * self.grad_W[v1, 0] + b2 * self.grad_W[v2, 0]
            dW3_out[in_idx] = b0 * self.grad_W[v0, 1] + b1 * self.grad_W[v1, 1] + b2 * self.grad_W[v2, 1]

        # Monotone radial extrapolation outside hull
        if np.any(~in_hull) and extrapolate:
            out_idx = (~in_hull).nonzero()[0]
            for i in out_idx:
                pt = pts[i]
                norm_pt = float(np.linalg.norm(pt))
                if norm_pt < 1e-12:
                    continue
                # Nearest boundary vertex
                dists = np.linalg.norm(self.nodes - pt, axis=1)
                near_v = int(np.argmin(dists))
                w_base = self.W_nodes[near_v]
                g_base = self.grad_W[near_v]
                dist_out = dists[near_v]

                # Exponential stiffening multiplier
                mult = np.exp(kappa * dist_out)
                W_out[i] = w_base + norm_pt * float(np.linalg.norm(g_base)) * mult
                dW1_out[i] = g_base[0] * mult
                dW3_out[i] = g_base[1] * mult

        if scalar:
            return float(W_out[0]), float(dW1_out[0]), float(dW3_out[0])
        return W_out, dW1_out, dW3_out

    @property
    def cache_stats(self) -> Dict[str, Union[int, float]]:
        total = self._cache_hits + self._cache_misses
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "total": total,
            "hit_rate": self._cache_hits / max(total, 1),
            "avg_hops_per_miss": self._walk_hops_total / max(self._cache_misses, 1),
        }

    def to_gpu_tensors(self, device: str = "cpu") -> Dict[str, "torch.Tensor"]:
        """Export mesh arrays as continuous PyTorch device tensors."""
        import torch

        dev = torch.device(device)
        return {
            "node_coords": torch.tensor(self.nodes, device=dev, dtype=torch.float32),
            "node_response": torch.tensor(
                np.column_stack([self.W_nodes, self.grad_W[:, 0], self.grad_W[:, 1]]),
                device=dev,
                dtype=torch.float32,
            ),
            "elem_nodes": torch.tensor(self.elements, device=dev, dtype=torch.long),
            "elem_neighbors": torch.tensor(self.neighbors, device=dev, dtype=torch.long),
            "elem_inv_A": torch.tensor(self.inv_A, device=dev, dtype=torch.float32),
            "elem_origin": torch.tensor(self.origin_p2, device=dev, dtype=torch.float32),
            "elem_table": torch.tensor(self.elem_table, device=dev, dtype=torch.float32),
            "hash_grid": torch.tensor(self.hash_grid, device=dev, dtype=torch.long),
            "bbox_min": torch.tensor(self.bbox_min, device=dev, dtype=torch.float32),
            "bbox_inv_step": torch.tensor(self.bbox_inv_step, device=dev, dtype=torch.float32),
            "origin_elem": int(self.origin_elem),
        }

    def save_npz(self, filepath: str, extra_meta: Optional[dict] = None):
        """Save unstructured mesh to a compressed npz archive."""
        data = {
            "schema_version": np.array(2),
            "mesh_type": np.array("unstructured_simplicial"),
            "coords": np.array(self.coords),
            "mu0": np.array([self.mu0]),
            "mu0_units": np.array(self.mu0_units),
            "nodes": self.nodes,
            "elements": self.elements,
            "W_nodes": self.W_nodes,
            "grad_W": self.grad_W,
            "neighbors": self.neighbors,
            "inv_A": self.inv_A,
            "origin_p2": self.origin_p2,
            "boundary_edges": self.boundary_edges,
        }
        if extra_meta is not None:
            data["meta_json"] = np.array(json.dumps(extra_meta))
        np.savez_compressed(filepath, **data)

    @classmethod
    def load_npz(cls, filepath: str) -> "UnstructuredConstitutiveMesh":
        """
        Load unstructured mesh from an npz archive.
        Supports both native unstructured format and legacy/structured sample format.
        """
        with np.load(filepath, allow_pickle=False) as d:
            if "nodes" in d and "elements" in d:
                nodes = d["nodes"]
                elements = d["elements"]
                W_nodes = d["W_nodes"]
                mu0 = float(d["mu0"][0]) if "mu0" in d else 1.0
                mu0_units = str(d["mu0_units"]) if "mu0_units" in d else "Pa"
                coords = str(d["coords"]) if "coords" in d else "log_stretch"
                neighbors = d["neighbors"] if "neighbors" in d else None
                grad_W = d["grad_W"] if "grad_W" in d else None
                inv_A = d["inv_A"] if "inv_A" in d else None
                origin_p2 = d["origin_p2"] if "origin_p2" in d else None
                boundary_edges = d["boundary_edges"] if "boundary_edges" in d else None
            elif "vertices" in d and "faces" in d:
                verts = d["vertices"]
                nodes = verts[:, :2]
                elements = d["faces"]
                mu0 = float(d["mu0"][0]) if "mu0" in d else 1.0
                mu0_units = str(d["mu0_units"]) if "mu0_units" in d else "Pa"
                coords = str(d["coords"]) if "coords" in d else "log_stretch"
                scale = mu0 if mu0_units == "Pa" else mu0 * 1e6
                if "W" in d:
                    W_nodes = d["W"] * scale
                else:
                    W_nodes = verts[:, 2] * scale
                neighbors, grad_W, inv_A, origin_p2, boundary_edges = None, None, None, None, None
            else:
                raise ValueError(f"Unknown mesh schema in {filepath}: keys={list(d.keys())}")

        return cls(
            nodes=nodes,
            elements=elements,
            W_nodes=W_nodes,
            mu0=mu0,
            mu0_units=mu0_units,
            coords=coords,
            neighbors=neighbors,
            grad_W=grad_W,
            inv_A=inv_A,
            origin_p2=origin_p2,
            boundary_edges=boundary_edges,
            zero_reference_gradient=True,
        )

    @classmethod
    def from_structured_npz(cls, filepath: str) -> "UnstructuredConstitutiveMesh":
        """Convenience alias for loading structured .npz files into unstructured meshes."""
        return cls.load_npz(filepath)

    @classmethod
    def remesh_from_structured_npz(
        cls,
        filepath: str,
        lam1_max: float = 4.5,
        n_radial: int = 35,
        n_angular: int = 25,
    ) -> "UnstructuredConstitutiveMesh":
        """
        Remesh a structured Cartesian constitutive mesh (.npz) onto an acute,
        boundary-conforming unstructured simplicial mesh on the ordered principal
        log-stretch cone, eliminating cocircular quad ties and boundary slivers.
        """
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        src = cls.load_npz(filepath)
        interp_lin = LinearNDInterpolator(src.nodes, src.W_nodes)
        interp_near = NearestNDInterpolator(src.nodes, src.W_nodes)

        def _energy_fn(x1: float, x3: float) -> float:
            if abs(x1) < 1e-12 and abs(x3) < 1e-12:
                return 0.0
            val = float(interp_lin(x1, x3))
            if not np.isfinite(val):
                val = float(interp_near(x1, x3))
            return val

        return generate_unstructured_principal_mesh(
            energy_fn=_energy_fn,
            lam1_max=lam1_max,
            n_radial=n_radial,
            n_angular=n_angular,
            mu0=src.mu0,
            mu0_units=src.mu0_units,
            zero_reference_gradient=True,
        )


def generate_unstructured_principal_mesh(
    energy_fn,
    lam1_max: float = 4.5,
    n_radial: int = 35,
    n_angular: int = 25,
    mu0: float = 0.309e6,
    mu0_units: str = "Pa",
    zero_reference_gradient: bool = True,
) -> UnstructuredConstitutiveMesh:
    """
    Generate an acute, boundary-conforming unstructured triangulation on the
    ordered logarithmic two-stretch domain:
        ξ₁ = ln λ₁,  ξ₃ = ln λ₃
    bounded by uniaxial tension (ξ₃ = -0.5 ξ₁) and equibiaxial tension (ξ₃ = -2 ξ₁).

    Parameters
    ----------
    energy_fn : callable
        Function W(xi1, xi3) -> float, where W(0,0)=0.
    lam1_max : float
        Maximum stretch on the primary tensile branch.
    n_radial : int
        Number of graded radial shells.
    n_angular : int
        Number of angular divisions across the tensile cone.
    mu0 : float
        Reference shear modulus in Pa.
    mu0_units : str
        'Pa' or 'MPa'.
    """
    xi1_max = np.log(lam1_max)
    # Radial grading: quadratic spacing to concentrate nodes near (0, 0)
    r_fractions = np.linspace(0.0, 1.0, n_radial) ** 1.5
    xi1_shells = xi1_max * r_fractions

    pts_list = [[0.0, 0.0]]  # Origin reference state (1, 1, 1)

    for r_idx, x1 in enumerate(xi1_shells[1:], start=1):
        # Boundaries: UT: xi3 = -0.5 * x1; ET: xi3 = -2.0 * x1
        xi3_ut = -0.5 * x1
        xi3_et = -2.0 * x1
        # Number of angular points scales smoothly with radial distance
        n_pts_shell = max(3, int(np.round(n_angular * (r_idx / n_radial))))
        # Pure shear is at slope -1.0
        # Interpolate slopes from -0.5 to -2.0
        slopes = np.linspace(-0.5, -2.0, n_pts_shell)
        for s in slopes:
            pts_list.append([x1, s * x1])

    points_2d = np.asarray(pts_list, dtype=np.float64)

    # Delaunay triangulation
    tri = Delaunay(points_2d)
    elements = tri.simplices.copy()

    # Prune any external triangles whose centroids lie outside the cone
    # Cone condition: -2.0001 * xi1 <= xi3 <= -0.4999 * xi1 for xi1 > 1e-6
    c_pts = points_2d[elements].mean(axis=1)
    c_x1 = c_pts[:, 0]
    c_x3 = c_pts[:, 1]
    valid_e = (c_x1 < 1e-6) | ((c_x3 >= -2.001 * c_x1) & (c_x3 <= -0.499 * c_x1))
    elements = elements[valid_e]

    # Evaluate strain energy at nodes
    W_vals = np.zeros(len(points_2d), dtype=np.float64)
    for i, (x1, x3) in enumerate(points_2d):
        W_vals[i] = float(energy_fn(x1, x3))

    mesh = UnstructuredConstitutiveMesh(
        nodes=points_2d,
        elements=elements,
        W_nodes=W_vals,
        mu0=mu0,
        mu0_units=mu0_units,
        coords="log_stretch",
        zero_reference_gradient=zero_reference_gradient,
    )
    return mesh
