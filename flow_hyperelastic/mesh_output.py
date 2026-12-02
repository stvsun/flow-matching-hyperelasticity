"""
Convert generated W(I1, I2) landscapes to constitutive meshes.

The output mesh lives in (I1, I2, W) space and can be queried
for stress and tangent at any deformation state.

Mesh format is compatible with the user's existing pcu-based
constitutive framework.
"""

import json
import warnings

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from grid_triangulation import triangulate, triangulate_cached


# Mesh file schema (save_mesh_npz / load_mesh_npz). Version 1 files carry
# only vertices, faces, I1, I2, W, mu0 (and optionally dW_dI1, dW_dI2);
# version 2 adds the units of mu0, the coordinate system of the vertices and
# a JSON metadata string.
MESH_SCHEMA_VERSION = 2
MU0_UNITS = ("Pa", "MPa")
MESH_COORDS = ("stretch", "log_stretch", "invariant")
MU0_UNITS_OVERRIDES = ("Pa", "MPa", "legacy_numeral_as_Pa")
_MU0_UNIT_TO_PA = {"Pa": 1.0, "MPa": 1.0e6, "legacy_numeral_as_Pa": 1.0}
OUT_OF_HULL_POLICIES = ("nearest", "extrapolate")


# ============================================================
# 1. Mesh construction from grid data
# ============================================================

def build_constitutive_mesh(I1_2d, I2_2d, W_2d, mask):
    """
    Triangulate the admissible (I1, I2) domain and assign W values
    to create a mesh in (I1, I2, W) space.
    
    Args:
        I1_2d: (64, 64) grid of I1 values
        I2_2d: (64, 64) grid of I2 values
        W_2d: (64, 64) energy values (zero where masked)
        mask: (64, 64) admissibility mask
    
    Returns:
        vertices: (N_v, 3) array — columns are (I1, I2, W)
        faces: (N_f, 3) array — triangle connectivity (integer indices)
    """
    # Extract valid points
    valid_i, valid_j = np.where(mask)
    n_pts = len(valid_i)
    
    I1_pts = I1_2d[valid_i, valid_j]
    I2_pts = I2_2d[valid_i, valid_j]
    W_pts = W_2d[valid_i, valid_j]
    
    # Vertices in (I1, I2, W) space
    vertices = np.column_stack([I1_pts, I2_pts, W_pts])
    
    # Delaunay triangulation in the (I1, I2) plane
    points_2d = np.column_stack([I1_pts, I2_pts])
    tri = Delaunay(points_2d)
    faces = tri.simplices  # (N_f, 3)
    
    # Filter out degenerate triangles (very elongated due to grid structure)
    # Remove triangles whose circumradius is too large relative to edge lengths
    max_edge_ratio = 3.0  # max allowed ratio of longest to shortest edge
    v0 = points_2d[faces[:, 0]]
    v1 = points_2d[faces[:, 1]]
    v2 = points_2d[faces[:, 2]]
    edge_lens = np.column_stack([
        np.linalg.norm(v1 - v0, axis=1),
        np.linalg.norm(v2 - v1, axis=1),
        np.linalg.norm(v0 - v2, axis=1),
    ])
    min_edge = edge_lens.min(axis=1)
    max_edge = edge_lens.max(axis=1)
    good = (min_edge > 1e-12) & (max_edge / np.clip(min_edge, 1e-12, None) < max_edge_ratio)
    faces = np.asarray(faces[good], dtype=np.int32)
    
    return vertices, faces


STRUCTURED_FACE_RULES = ("structured", "grid_bs")


def build_structured_mesh(I1_2d, I2_2d, W_2d, mask, log_transform=False, face_rule="structured"):
    """
    Build a structured quad->tri mesh from the grid.
    More regular than Delaunay for grid-aligned data.

    ``face_rule='structured'`` (default, bitwise the previous output): each
    valid quad cell [i,j]-[i+1,j]-[i+1,j+1]-[i,j+1] is split into two
    triangles along its [i,j]-[i+1,j+1] diagonal, and a cell with three
    valid corners gives one triangle. ``face_rule='grid_bs'``: the faces are
    the triangulation the mesh evaluators build for these vertices
    (grid_triangulation.triangulate(vertices[:, :2], 'grid_bs').simplices:
    every full cell split along its [i,j+1]-[i+1,j] diagonal, plus the
    triangles that fill the admissible boundary up to the convex hull), so a
    file's faces are the ones its queries use. The vertices are the same for
    both rules. ConstitutiveMeshModel re-triangulates the vertices in either
    case; the faces matter to anything that reads them (exported files,
    graph smoothing, plots).

    If ``log_transform=True`` the vertex coordinates are transformed
    via np.log so that a log-spaced input grid becomes uniform in the
    mesh, making triangle sizes uniform. Used by
    ``compute_stress_predictions(mesh_log_coords=True, ...)`` to
    interpolate W on the log-Hencky grid with uniform fidelity.
    Callers must transform their query points through np.log(.) to
    match and apply the 1/λ chain-rule factor when converting the
    ∂W/∂ε gradients back to ∂W/∂λ.
    """
    if face_rule not in STRUCTURED_FACE_RULES:
        raise ValueError(f"face_rule must be one of {STRUCTURED_FACE_RULES}, got {face_rule!r}")
    ny, nx = mask.shape

    # Build vertex index map
    vert_idx = -np.ones((ny, nx), dtype=int)
    valid_i, valid_j = np.where(mask)
    n_pts = len(valid_i)
    vert_idx[valid_i, valid_j] = np.arange(n_pts)

    I1_pts = I1_2d[valid_i, valid_j]
    I2_pts = I2_2d[valid_i, valid_j]
    W_pts = W_2d[valid_i, valid_j]
    if log_transform:
        # Require strictly positive coordinates (true for principal stretches)
        I1_pts = np.log(I1_pts)
        I2_pts = np.log(I2_pts)
    vertices = np.column_stack([I1_pts, I2_pts, W_pts])
    if face_rule == "grid_bs":
        faces = np.asarray(triangulate(vertices[:, :2], "grid_bs").simplices, dtype=np.int32)
        return vertices, faces

    # Build faces from grid structure (vectorised; bitwise the former loop over
    # the cells in (i, j) order). Corners of each cell [v00, v10, v11, v01]:
    corners = np.stack([vert_idx[:-1, :-1], vert_idx[1:, :-1],
                        vert_idx[1:, 1:], vert_idx[:-1, 1:]], axis=-1).reshape(-1, 4)
    valid = corners >= 0
    n_valid = valid.sum(axis=1)
    n_cell_faces = np.where(n_valid == 4, 2, np.where(n_valid == 3, 1, 0))
    n_faces = int(n_cell_faces.sum())
    if n_faces == 0:
        return vertices, np.array([], dtype=np.int32)   # shape (0,), as before
    start = np.cumsum(n_cell_faces) - n_cell_faces      # first face row of each cell
    faces = np.empty((n_faces, 3), dtype=np.int32)
    # Full quad: two triangles [v00, v10, v11], [v00, v11, v01]
    full = n_valid == 4
    quad = corners[full]
    faces[start[full]] = quad[:, [0, 1, 2]]
    faces[start[full] + 1] = quad[:, [0, 2, 3]]
    # Boundary: single triangle from the 3 valid corners, in corner order
    three = n_valid == 3
    if three.any():
        keep = np.argsort(~valid[three], axis=1, kind="stable")[:, :3]
        faces[start[three]] = np.take_along_axis(corners[three], keep, axis=1)
    return vertices, faces


# ============================================================
# 2. Stress computation from W mesh
# ============================================================

def compute_stress_from_W_grid(W_2d, I1_2d, I2_2d, mask, mu0=1.0):
    """
    Compute stress from the W(I1, I2) energy landscape using
    central finite differences (vectorized).

    The Cauchy stress for incompressible isotropic hyperelasticity is:
        sigma = 2/J * [(dW/dI1 + I1*dW/dI2)*B - dW/dI2 * B^2] - p*I

    But for the constitutive mesh, we store the derivatives directly:
        W1 = dW/dI1
        W2 = dW/dI2

    These are the "response functions" that define the material.

    Args:
        W_2d: (64, 64) energy values
        I1_2d, I2_2d: (64, 64) invariant grids
        mask: (64, 64) admissibility
        mu0: shear modulus for denormalization (if W is normalized)

    Returns:
        dW_dI1: (64, 64) partial derivative
        dW_dI2: (64, 64) partial derivative
    """
    ny, nx = mask.shape
    dW_dI1 = np.zeros_like(W_2d)
    dW_dI2 = np.zeros_like(W_2d)

    # --- Central differences in I1 direction (axis 0), interior rows ---
    valid_I1_c = mask[1:-1, :] & mask[:-2, :] & mask[2:, :]
    dI1_c = I1_2d[2:, :] - I1_2d[:-2, :]
    safe_dI1_c = np.where(np.abs(dI1_c) > 1e-12, dI1_c, 1.0)
    dW_dI1[1:-1, :] = np.where(
        valid_I1_c & (np.abs(dI1_c) > 1e-12),
        (W_2d[2:, :] - W_2d[:-2, :]) / safe_dI1_c,
        0.0,
    )

    # --- Central differences in I2 direction (axis 1), interior columns ---
    valid_I2_c = mask[:, 1:-1] & mask[:, :-2] & mask[:, 2:]
    dI2_c = I2_2d[:, 2:] - I2_2d[:, :-2]
    safe_dI2_c = np.where(np.abs(dI2_c) > 1e-12, dI2_c, 1.0)
    dW_dI2[:, 1:-1] = np.where(
        valid_I2_c & (np.abs(dI2_c) > 1e-12),
        (W_2d[:, 2:] - W_2d[:, :-2]) / safe_dI2_c,
        0.0,
    )

    # --- Forward difference at I1 bottom boundary (row 0) ---
    valid_fwd = mask[0, :] & mask[1, :]
    dI1_fwd = I1_2d[1, :] - I1_2d[0, :]
    safe_fwd = np.where(np.abs(dI1_fwd) > 1e-12, dI1_fwd, 1.0)
    dW_dI1[0, :] = np.where(
        valid_fwd & (np.abs(dI1_fwd) > 1e-12),
        (W_2d[1, :] - W_2d[0, :]) / safe_fwd,
        0.0,
    )

    # --- Backward difference at I1 top boundary (row ny-1) ---
    valid_bwd = mask[ny - 1, :] & mask[ny - 2, :]
    dI1_bwd = I1_2d[ny - 1, :] - I1_2d[ny - 2, :]
    safe_bwd = np.where(np.abs(dI1_bwd) > 1e-12, dI1_bwd, 1.0)
    dW_dI1[ny - 1, :] = np.where(
        valid_bwd & (np.abs(dI1_bwd) > 1e-12),
        (W_2d[ny - 1, :] - W_2d[ny - 2, :]) / safe_bwd,
        0.0,
    )

    # --- Forward difference at I2 left boundary (col 0) ---
    valid_left = mask[:, 0] & mask[:, 1]
    dI2_left = I2_2d[:, 1] - I2_2d[:, 0]
    safe_left = np.where(np.abs(dI2_left) > 1e-12, dI2_left, 1.0)
    dW_dI2[:, 0] = np.where(
        valid_left & (np.abs(dI2_left) > 1e-12),
        (W_2d[:, 1] - W_2d[:, 0]) / safe_left,
        0.0,
    )

    # --- Backward difference at I2 right boundary (col nx-1) ---
    valid_right = mask[:, nx - 1] & mask[:, nx - 2]
    dI2_right = I2_2d[:, nx - 1] - I2_2d[:, nx - 2]
    safe_right = np.where(np.abs(dI2_right) > 1e-12, dI2_right, 1.0)
    dW_dI2[:, nx - 1] = np.where(
        valid_right & (np.abs(dI2_right) > 1e-12),
        (W_2d[:, nx - 1] - W_2d[:, nx - 2]) / safe_right,
        0.0,
    )

    return dW_dI1, dW_dI2


def evaluate_cauchy_stress(dW_dI1_val, dW_dI2_val, F):
    """
    Compute Cauchy stress from response functions at a given 
    deformation gradient F (3x3).
    
    sigma = 2 * [dW/dI1 * B + dW/dI2 * (I1*B - B^2)] - p*I
    
    For incompressible: J=1, p is the hydrostatic pressure (Lagrange multiplier).
    We return the deviatoric part; p must be determined from boundary conditions.
    
    Args:
        dW_dI1_val: scalar dW/dI1 at the current deformation
        dW_dI2_val: scalar dW/dI2 at the current deformation
        F: (3, 3) deformation gradient
    
    Returns:
        sigma_dev: (3, 3) deviatoric Cauchy stress
    """
    B = F @ F.T  # left Cauchy-Green
    I1 = np.trace(B)
    I = np.eye(3)
    
    sigma = 2.0 * (dW_dI1_val * B + dW_dI2_val * (I1 * B - B @ B))
    
    # Deviatoric part
    sigma_dev = sigma - np.trace(sigma) / 3.0 * I
    
    return sigma_dev


# ============================================================
# 3. File I/O
# ============================================================

def save_mesh_ply(filepath, vertices, faces):
    """
    Save mesh in PLY format (compatible with pcu.load_mesh_vf).
    
    Args:
        filepath: output .ply path
        vertices: (N_v, 3) float array
        faces: (N_f, 3) int array
    """
    n_v = vertices.shape[0]
    n_f = faces.shape[0]
    
    with open(filepath, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n_v}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {n_f}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        
        for v in vertices:
            f.write(f"{v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def save_mesh_vtk(filepath, vertices, faces, scalar_data=None):
    """
    Save mesh in VTK format for ParaView visualization.
    
    Args:
        filepath: output .vtk path
        vertices: (N_v, 3) float array
        faces: (N_f, 3) int array
        scalar_data: optional dict of {name: (N_v,) array}
    """
    n_v = vertices.shape[0]
    n_f = faces.shape[0]
    
    with open(filepath, 'w') as f:
        f.write("# vtk DataFile Version 2.0\n")
        f.write("Constitutive mesh W(I1, I2)\n")
        f.write("ASCII\n")
        f.write("DATASET UNSTRUCTURED_GRID\n")
        
        f.write(f"POINTS {n_v} float\n")
        for v in vertices:
            f.write(f"{v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        
        f.write(f"CELLS {n_f} {n_f * 4}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")
        
        f.write(f"CELL_TYPES {n_f}\n")
        for _ in range(n_f):
            f.write("5\n")  # VTK_TRIANGLE
        
        if scalar_data:
            f.write(f"POINT_DATA {n_v}\n")
            for name, data in scalar_data.items():
                f.write(f"SCALARS {name} float\n")
                f.write("LOOKUP_TABLE default\n")
                for val in data:
                    f.write(f"{val:.8f}\n")


def save_mesh_npz(filepath, vertices, faces, I1_flat, I2_flat, W_flat,
                   dW_dI1_flat=None, dW_dI2_flat=None, mu0=1.0,
                   mu0_units=None, coords=None, extra_meta=None):
    """
    Save mesh data as numpy archive for direct loading in Python.
    Includes vertices, faces, and precomputed derivatives.

    Schema v2: ``mu0_units`` ('Pa' or 'MPa') and ``coords`` ('stretch' =
    physical principal stretches (lambda1, lambda3), 'log_stretch' =
    (ln lambda1, ln lambda3), 'invariant' = (I1, I2)) are written together
    with "schema_version" (= 2), plus "meta_json" when ``extra_meta``
    (JSON-serialisable dict) is given. A v2 file always carries both
    "mu0_units" and "coords" (contract C1): giving only one of them, or
    ``extra_meta`` without them, raises ValueError, because a file with
    schema_version 2 but no units would be refused by ``load_mesh_npz`` and
    one without coords would silently be read as a stretch mesh. With none of
    the three the archive has exactly the version-1 keys (legacy call,
    unchanged). ``load_mesh_npz`` refuses a file without "mu0_units" unless
    the caller states the units, because the exported rubber meshes stored mu0
    as an MPa numeral that the SI MPM solver read as Pa.
    """
    data = {
        "vertices": vertices,
        "faces": faces,
        "I1": I1_flat,
        "I2": I2_flat,
        "W": W_flat,
        "mu0": np.array([mu0]),
    }
    if dW_dI1_flat is not None:
        data["dW_dI1"] = dW_dI1_flat
    if dW_dI2_flat is not None:
        data["dW_dI2"] = dW_dI2_flat
    if mu0_units is not None or coords is not None or extra_meta is not None:
        if mu0_units is None or coords is None:
            raise ValueError(
                f"save_mesh_npz: a schema-v2 mesh needs both mu0_units and coords "
                f"(got mu0_units={mu0_units!r}, coords={coords!r}"
                f"{', extra_meta' if extra_meta is not None else ''}); pass neither "
                f"(and no extra_meta) for the legacy version-1 layout")
        if mu0_units not in MU0_UNITS:
            raise ValueError(f"mu0_units must be one of {MU0_UNITS}, got {mu0_units!r}")
        if coords not in MESH_COORDS:
            raise ValueError(f"coords must be one of {MESH_COORDS}, got {coords!r}")
        data["mu0_units"] = np.array(str(mu0_units))
        data["coords"] = np.array(str(coords))
        if extra_meta is not None:
            data["meta_json"] = np.array(json.dumps(extra_meta, sort_keys=True, default=_json_default))
        data["schema_version"] = np.array(MESH_SCHEMA_VERSION)

    np.savez_compressed(filepath, **data)


def _json_default(obj):
    """json.dumps fallback for numpy scalars / arrays in mesh metadata."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def load_mesh_npz(path, mu0_units_override=None):
    """
    Load a mesh archive written by ``save_mesh_npz`` and resolve the units of
    mu0.

    Returns a dict with keys
        vertices, faces, W, I1, I2   arrays as stored (W, I1, I2 fall back to
                                     the vertex columns when absent),
        mu0_Pa                       the shear-modulus scale in Pa (float),
        coords                       'stretch' | 'log_stretch' | 'invariant'
                                     ('stretch' when the file does not say),
        schema_version               1 (no v2 keys) or 2,
        meta                         dict from "meta_json" ({} when absent),
        mu0_units_source             'file' or 'override' (+ the file's units
                                     when an override replaced them),
        mu0_raw, mu0_units,          the stored numeral, the resolved units and
        unit_factor_to_Pa            the factor mu0_Pa / mu0_raw,
        path                         str(path).

    ``mu0_units_override``: None (use the file's "mu0_units"; a file without
    it raises ValueError), 'Pa', 'MPa', or 'legacy_numeral_as_Pa' — read the
    numeral as Pa whatever it is, i.e. reproduce the pre-2026-09-25 loaders
    bit for bit (the rubber meshes then carry mu0 ~ 0.3 Pa and the MPM
    deviatoric stress is 1e-6 of its SI value; use only to reproduce old runs).
    'Pa' / 'MPa' on a file that records the other unit raise ValueError (the
    file's units are authoritative; an MPa override on a Pa file made mu0 1e6
    too large); the same unit as the file's is accepted, and
    'legacy_numeral_as_Pa' is always accepted.
    A version-1 file without a "mu0" key is read with mu0 = 1.0 (the old
    loaders' fallback).
    """
    if mu0_units_override is not None and mu0_units_override not in MU0_UNITS_OVERRIDES:
        raise ValueError(f"mu0_units_override must be one of {MU0_UNITS_OVERRIDES} or None, "
                         f"got {mu0_units_override!r}")
    with np.load(path, allow_pickle=False) as d:
        keys = set(d.files)
        vertices = d["vertices"]
        faces = d["faces"]
        W = d["W"] if "W" in keys else vertices[:, 2].copy()
        I1 = d["I1"] if "I1" in keys else vertices[:, 0].copy()
        I2 = d["I2"] if "I2" in keys else vertices[:, 1].copy()
        mu0_raw = float(np.asarray(d["mu0"]).ravel()[0]) if "mu0" in keys else 1.0
        file_units = str(d["mu0_units"]) if "mu0_units" in keys else None
        coords = str(d["coords"]) if "coords" in keys else "stretch"
        schema_version = int(d["schema_version"]) if "schema_version" in keys else 1
        meta = json.loads(str(d["meta_json"])) if "meta_json" in keys else {}
    if file_units is not None and file_units not in MU0_UNITS:
        raise ValueError(f"{path}: unknown mu0_units {file_units!r} (expected one of {MU0_UNITS})")
    if coords not in MESH_COORDS:
        raise ValueError(f"{path}: unknown coords {coords!r} (expected one of {MESH_COORDS})")
    if mu0_units_override is None:
        if file_units is None:
            # Magnitude hint only (never applied): a rubber shear modulus is
            # ~0.1-10 MPa, so a numeral < 10 is almost certainly MPa and one
            # > 1e3 almost certainly Pa.
            if mu0_raw > 1.0e3:
                hint = f"mu0 = {mu0_raw:g} looks like a value in Pa (> 1e3)"
            elif 0.0 < mu0_raw < 10.0:
                hint = f"mu0 = {mu0_raw:g} looks like an MPa numeral (< 10)"
            else:
                hint = f"mu0 = {mu0_raw:g} does not indicate its units"
            raise ValueError(
                f"{path}: mesh file has no 'mu0_units' key (schema_version {schema_version}); "
                f"{hint}. The rubber meshes exported before 2026-09-25 store mu0 as an MPa "
                f"numeral while the MPM solver works in SI, so reading it as Pa made the "
                f"deviatoric stress 1e-6 of its intended value. State the units explicitly: "
                f"mu0_units_override='MPa' (the flow-generated ensembles), 'Pa' (meshes "
                f"written in SI, e.g. the V&V fixtures), or 'legacy_numeral_as_Pa' to "
                f"reproduce the old behaviour on purpose; or re-save the mesh with "
                f"save_mesh_npz(..., mu0_units=..., coords=...). Caution: a schema-v1 "
                f"principal-stretch mesh written by generate_flow.save_ensemble stores the "
                f"dimensional W (MPa), not W/mu0; the principal MPM adapter then gives "
                f"stresses mu0[MPa] times the intended value even with 'MPa' (e.g. 0.40x for "
                f"mu0 = 0.4 MPa). Such files must be re-generated with --mesh_schema v2 or "
                f"have W divided by mu0. Area B's rubber ensembles (generate_rubber_ensemble) "
                f"store W/mu0 and are read correctly with 'MPa'.")
        units, source = file_units, "file"
    else:
        if (file_units is not None and mu0_units_override != file_units
                and mu0_units_override != "legacy_numeral_as_Pa"):
            raise ValueError(
                f"{path}: mu0_units_override={mu0_units_override!r} contradicts the units the file "
                f"records (mu0_units={file_units!r}, mu0 = {mu0_raw:g} {file_units}). Drop the "
                f"override (the file's units are used; e.g. MATERIAL_ARGS=\"\" / no --mu0_units for "
                f"the rubber BVP drivers), or pass 'legacy_numeral_as_Pa' to reproduce the old "
                f"unit handling on purpose.")
        units = mu0_units_override
        source = "override" if file_units is None else f"override (file: {file_units})"
    factor = _MU0_UNIT_TO_PA[units]
    return {
        "vertices": vertices, "faces": faces, "W": W, "I1": I1, "I2": I2,
        "mu0_Pa": mu0_raw * factor, "coords": coords, "schema_version": schema_version,
        "meta": meta, "mu0_units_source": source,
        "mu0_raw": mu0_raw, "mu0_units": units, "unit_factor_to_Pa": factor,
        "path": str(path),
    }


# ============================================================
# 4. Constitutive mesh query interface
# ============================================================

class ConstitutiveMeshModel:
    """
    Query interface for a mesh-based hyperelastic model.
    
    Given a deformation state (via F or (I1, I2)), returns
    stress and tangent by interpolating on the constitutive mesh.
    
    This is the class that replaces LinearElastic in the MPM solver.

    Queries outside the convex hull of the vertices follow ``out_of_hull``:

    'nearest' (default here, legacy)
        W and gradient of the nearest vertex. The stress freezes at the hull
        and, because the nearest vertex changes as the query moves along the
        hull, is non-monotone along a loading path (e.g. uniaxial P decreases
        beyond lambda = 5 on an exact neo-Hookean mesh).
    'extrapolate' (the MPM loader's default)
        Principal-stretch meshes (coords 'log_stretch' or 'stretch'): the query
        is pulled back along the ray from the undeformed state to the hull
        (same deformation mode, largest strain covered by the mesh) and the
        Kirchhoff stress differences found there are continued
        self-similarly, growing as exp(kappa m) in the largest principal log
        strain m with a growth rate kappa >= 1 fitted on the ray
        (_extrapolate_outside). On a log-coordinate mesh the uniaxial,
        equibiaxial and pure-shear paths are such rays, so their nominal
        stress keeps its sign, is monotone beyond the hull and is continuous
        with the in-hull stress. Coordinates None / 'invariant': nearest hull
        point, its gradient, W continued linearly. (A second-order Taylor
        continuation from the nearest hull point was tried first and
        rejected: the nearest point slides along the hull edge while the
        frozen Hessian changes, and on the exact-NH log mesh the equibiaxial
        compression stress then moved against the loading direction by up to
        1.2 |P| between neighbouring sweep points near lambda = 0.13.)

    The 'extrapolate' continuation is derived from a potential only along
    each ray through the undeformed state (W is the integral of the stress
    along that ray). Off the ray the returned W is not the potential of the
    returned gradient: the out-of-hull stress field is not conservative
    (its Hessian is not symmetric), so the strain energy of an out-of-hull
    state, and hence an MPM energy balance, is approximate there, and a
    closed out-of-hull loading loop can do net work (about 1 % of the summed
    |dW| on a radius-0.3 log-strain loop, exact-NH log mesh). It also
    inherits, and can amplify, a non-convex in-hull surface at the hull. The
    BVP drivers record the fraction of out-of-hull particles in each energy
    evaluation (bvp_diagnostics.strain_energy_total_and_hull) so that energy
    residuals can be read accordingly.

    ``coords`` (None, 'stretch', 'log_stretch', 'invariant') only selects how
    'extrapolate' continues the surface; in-hull queries are
    coordinate-agnostic as before. With coords=None 'extrapolate' cannot tell
    a stretch mesh from a log mesh and falls back to the tangent plane, which
    is not monotone; a warning is issued on first use.
    FlowGeneratedMPMModelPrincipal sets coords on a mesh model that has none.

    ``triangulation`` selects how the vertices are triangulated (the stored
    ``faces`` are not used for queries): None (default) = the process
    default of grid_triangulation, 'grid_bs' unless changed; 'grid_bs' =
    Delaunay with every tie, in particular each tensor-grid cell, split along
    the top-left/bottom-right diagonal, independent of platform and
    round-off; 'delaunay' = qhull's own choice (legacy, bitwise the previous
    behaviour, but the cell diagonals of a tensor grid are then decided by
    round-off). The rule is ``self.triangulation``; ``self.tri.info()``
    carries the sliver and tie diagnostics. ``self.tri`` comes from
    grid_triangulation.triangulate_cached: it is shared with every model on
    the same vertices and must not be mutated (rebinding self.tri is fine).
    """

    def __init__(self, vertices, faces, mu0=1.0, out_of_hull="nearest", coords=None,
                 triangulation=None):
        """
        Args:
            vertices: (N, 3) — (I1, I2, W) coordinates
            faces: (M, 3) — triangle connectivity (stored only; the vertices
                are re-triangulated with ``triangulation``)
            mu0: shear modulus for scale
            out_of_hull: 'nearest' (legacy, bitwise the previous behaviour)
                or 'extrapolate' (monotone continuation, see class docstring)
            coords: coordinate system of the vertices, None | 'stretch' |
                'log_stretch' | 'invariant'; only used by 'extrapolate'
            triangulation: None (process default, 'grid_bs') | 'grid_bs' |
                'delaunay' (legacy); see grid_triangulation
        """
        if out_of_hull not in OUT_OF_HULL_POLICIES:
            raise ValueError(f"out_of_hull must be one of {OUT_OF_HULL_POLICIES}, got {out_of_hull!r}")
        if coords is not None and coords not in MESH_COORDS:
            raise ValueError(f"coords must be None or one of {MESH_COORDS}, got {coords!r}")
        self.vertices = vertices
        self.faces = faces
        self.mu0 = mu0
        self.out_of_hull = out_of_hull
        self.coords = coords
        self._extrap = None   # hull edges for 'extrapolate', built on first use
        self._kdtree = None   # nearest-vertex search ('nearest'), built on first use

        self.points_2d = vertices[:, :2]  # (I1, I2)
        self.W_vals = vertices[:, 2]

        # Simplex cache: stores the last simplex index per query point
        # to avoid redundant find_simplex calls when I1/I2 change slowly
        self._cached_simplex = None
        self._cache_hits = 0
        self._cache_misses = 0
        # Hull diagnostics: how often queries leave the admissible region
        self.n_queries = 0
        self.n_outside = 0
        self.max_outside_dist = 0.0
        
        # Triangulate the SAME points for fast point-location (grid_triangulation:
        # 'grid_bs' fixes the tensor-cell diagonals, 'delaunay' is qhull's
        # legacy choice); the precomputed gradients are indexed by its simplices.
        # Cached (grid_triangulation.triangulate_cached): every member and mode
        # of a grid has the same vertices; the shared object is read-only.
        self.tri = triangulate_cached(self.points_2d, triangulation)
        self.triangulation = self.tri.rule
        
        # Precompute per-face gradient of W in (I1, I2)
        # Indexed by self.tri.simplices (the triangulation's faces),
        # NOT self.faces, so query() can use them directly
        self._precompute_gradients()
    
    def _precompute_gradients(self):
        """
        For each Delaunay triangle, compute the linear gradient of W.
        W(I1, I2) ~ a*I1 + b*I2 + c within each triangle.
        dW/dI1 = a, dW/dI2 = b (constant per triangle).

        Then compute per-vertex gradients by averaging the gradients of all
        adjacent faces. At query time, vertex gradients are interpolated via
        barycentric coordinates, giving C0-continuous gradient fields (no
        stress jumps at triangle edges).

        Uses self.tri.simplices so indices align with find_simplex().

        Vectorised, bitwise the former per-face loop: the same 2x2 systems
        A g = rhs in the dtypes of points_2d / W_vals, the same determinant
        guard, one LAPACK gesv per system (batched np.linalg.solve with a
        column right-hand side) and the vertex sums accumulated in face order
        (np.bincount adds its weights sequentially).
        """
        simplices = self.tri.simplices  # use Delaunay faces
        n_faces = simplices.shape[0]
        self.face_dW_dI1 = np.zeros(n_faces)
        self.face_dW_dI2 = np.zeros(n_faces)

        P, W = self.points_2d, self.W_vals
        p0, p1, p2 = P[simplices[:, 0]], P[simplices[:, 1]], P[simplices[:, 2]]
        A = np.stack([p1 - p0, p2 - p0], axis=1)            # rows [p1 - p0], [p2 - p0]
        w0 = W[simplices[:, 0]]
        rhs = np.stack([W[simplices[:, 1]] - w0, W[simplices[:, 2]] - w0], axis=1)
        det_A = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
        # compared in float64, as abs(scalar) > 1e-20 was
        ok = np.abs(det_A).astype(np.float64, copy=False) > 1e-20
        if ok.any():
            grad = np.linalg.solve(A[ok], rhs[ok][:, :, None])[:, :, 0]
            self.face_dW_dI1[ok] = grad[:, 0]
            self.face_dW_dI2[ok] = grad[:, 1]

        # Per-vertex gradient averaging (nodal stress recovery)
        n_verts = len(self.vertices)
        idx = simplices.ravel()
        vtx_grad_count = np.maximum(np.bincount(idx, minlength=n_verts), 1)
        self.vtx_dW_dI1 = np.bincount(idx, weights=np.repeat(self.face_dW_dI1, 3),
                                      minlength=n_verts) / vtx_grad_count
        self.vtx_dW_dI2 = np.bincount(idx, weights=np.repeat(self.face_dW_dI2, 3),
                                      minlength=n_verts) / vtx_grad_count
        if getattr(self, "_tri_bary", None) is not None:
            self._enable_mpm_fastpath()
    
    def _bary_in_bounds(self, pts, simplex_idx):
        """
        Vectorized check: are query points still inside their cached simplices?

        Recomputes barycentric coordinates for each point in its cached triangle
        and tests whether all three coordinates are >= 0 (inside the triangle).
        This is O(N) arithmetic — much cheaper than find_simplex's O(N log N).

        Args:
            pts: (N, 2) query points in (I1, I2)
            simplex_idx: (N,) cached simplex indices (-1 = no cache)

        Returns:
            (N,) boolean mask — True where point is still in its cached simplex
        """
        valid = simplex_idx >= 0
        result = np.zeros(len(pts), dtype=bool)
        if not valid.any():
            return result

        vi = valid.nonzero()[0]
        si = simplex_idx[vi]
        verts = self.tri.simplices[si]
        p0 = self.points_2d[verts[:, 0]]
        p1 = self.points_2d[verts[:, 1]]
        p2 = self.points_2d[verts[:, 2]]
        p = pts[vi]

        d = ((p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) +
             (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1]))
        b0 = ((p1[:, 1] - p2[:, 1]) * (p[:, 0] - p2[:, 0]) +
              (p2[:, 0] - p1[:, 0]) * (p[:, 1] - p2[:, 1])) / d
        b1 = ((p2[:, 1] - p0[:, 1]) * (p[:, 0] - p2[:, 0]) +
              (p0[:, 0] - p2[:, 0]) * (p[:, 1] - p2[:, 1])) / d
        b2 = 1.0 - b0 - b1

        EPS = -1e-10  # small tolerance for floating-point rounding
        in_bounds = (b0 >= EPS) & (b1 >= EPS) & (b2 >= EPS)
        result[vi] = in_bounds
        return result

    def reset_counters(self):
        """Reset the hull-exit counters (cache statistics are untouched)."""
        self.n_queries = 0
        self.n_outside = 0
        self.max_outside_dist = 0.0

    @property
    def hull_stats(self):
        """Fraction of queries outside the mesh hull and the largest distance
        (mesh coordinate units) of such a query from the nearest vertex
        ('nearest' policy) or from the hull boundary ('extrapolate')."""
        return {
            "n_queries": int(self.n_queries),
            "n_outside": int(self.n_outside),
            "outside_fraction": float(self.n_outside) / max(int(self.n_queries), 1),
            "max_outside_dist": float(self.max_outside_dist),
            "out_of_hull": self.out_of_hull,
            "max_outside_dist_to": "hull" if self.out_of_hull == "extrapolate" else "nearest_vertex",
            "triangulation": self.triangulation,
        }

    def invalidate_cache(self):
        """Reset the simplex cache. Call when the mesh changes."""
        self._cached_simplex = None
        self._cache_hits = 0
        self._cache_misses = 0
        if hasattr(self, "_aux_caches"):
            self._aux_caches.clear()

    def _enable_mpm_fastpath(self):
        """Precompute per-triangle barycentric coefficients and, for a
        structured 'grid_bs' mesh, the O(1) rectilinear cell-to-triangle table
        used by MPM queries and mirror queries."""
        S = self.tri.simplices
        if len(S) == 0:
            self._tri_bary = None
            self._grid_accel = None
            self._aux_caches = {}
            return
        p0 = self.points_2d[S[:, 0]]
        p1 = self.points_2d[S[:, 1]]
        p2 = self.points_2d[S[:, 2]]
        dy12 = np.ascontiguousarray(p1[:, 1] - p2[:, 1])
        dx21 = np.ascontiguousarray(p2[:, 0] - p1[:, 0])
        dy20 = np.ascontiguousarray(p2[:, 1] - p0[:, 1])
        dx02 = np.ascontiguousarray(p0[:, 0] - p2[:, 0])
        d = np.ascontiguousarray(dy12 * dx02 + dx21 * (p0[:, 1] - p2[:, 1]))
        p2x = np.ascontiguousarray(p2[:, 0])
        p2y = np.ascontiguousarray(p2[:, 1])
        self._tri_bary = (p2x, p2y, dy12, dx21, dy20, dx02, d)
        self._aux_caches = {}
        self._grid_accel = None
        if getattr(self.tri, "rule", None) == "grid_bs":
            P = self.points_2d
            ux, ix = np.unique(P[:, 0], return_inverse=True)
            uy, iy = np.unique(P[:, 1], return_inverse=True)
            nx, ny = len(ux), len(uy)
            if nx >= 2 and ny >= 2 and nx * ny <= 4 * len(P):
                tri_ix, tri_iy = ix[S], iy[S]
                ci_min, cj_min = tri_ix.min(axis=1), tri_iy.min(axis=1)
                ci_max, cj_max = tri_ix.max(axis=1), tri_iy.max(axis=1)
                is_unit = (ci_max == ci_min + 1) & (cj_max == cj_min + 1)
                off = (tri_ix - ci_min[:, None]).sum(axis=1) + (tri_iy - cj_min[:, None]).sum(axis=1)
                cell_tri = np.full((nx - 1, ny - 1, 2), -1, dtype=np.intc)
                for t_idx in np.flatnonzero(is_unit):
                    if off[t_idx] == 2:
                        cell_tri[ci_min[t_idx], cj_min[t_idx], 0] = t_idx
                    elif off[t_idx] == 4:
                        cell_tri[ci_min[t_idx], cj_min[t_idx], 1] = t_idx
                full = (cell_tri[:, :, 0] >= 0) & (cell_tri[:, :, 1] >= 0)
                cell_tri[~full] = -1
                if np.any(full):
                    inv_dx = 1.0 / np.diff(ux)
                    inv_dy = 1.0 / np.diff(uy)
                    self._grid_accel = (ux, uy, inv_dx, inv_dy, cell_tri)

    def _locate_points(self, pts):
        """Find containing simplex indices for (M, 2) pts, using the O(1)
        structured-grid cell/backslash-diagonal lookup when enabled and
        falling back to self.tri.find_simplex on boundary/edge/outside points."""
        acc = getattr(self, "_grid_accel", None)
        if acc is None or len(pts) == 0:
            return self.tri.find_simplex(pts)
        ux, uy, inv_dx, inv_dy, cell_tri = acc
        nx, ny = len(ux), len(uy)
        qx, qy = pts[:, 0], pts[:, 1]
        ci = np.searchsorted(ux, qx, side="right") - 1
        cj = np.searchsorted(uy, qy, side="right") - 1
        in_box = (ci >= 0) & (ci < nx - 1) & (cj >= 0) & (cj < ny - 1)
        ci_c = np.clip(ci, 0, nx - 2)
        cj_c = np.clip(cj, 0, ny - 2)
        u = (qx - ux[ci_c]) * inv_dx[ci_c]
        v = (qy - uy[cj_c]) * inv_dy[cj_c]
        s = u + v
        upper = (s > 1.0).astype(np.intp)
        cand = cell_tri[ci_c, cj_c, upper]
        margin = np.where(upper == 0,
                          np.minimum(np.minimum(u, v), 1.0 - s),
                          np.minimum(np.minimum(1.0 - u, 1.0 - v), s - 1.0))
        sure = in_box & (cand >= 0) & (margin > 1e-9)
        if np.all(sure):
            return cand
        out = cand.copy()
        miss = ~sure
        out[miss] = self.tri.find_simplex(pts[miss])
        return out

    @property
    def cache_stats(self):
        """Return cache hit/miss statistics."""
        total = self._cache_hits + self._cache_misses
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "total": total,
            "hit_rate": self._cache_hits / max(total, 1),
        }

    # ------------------------------------------------------------------
    # Out-of-hull policies (vectorised; chunked to bound the temporaries)
    # ------------------------------------------------------------------
    _OUTSIDE_CHUNK = 256

    def _nearest_outside(self, q):
        """'nearest' policy for the (M, 2) outside points q: W and vertex
        gradient of the nearest vertex, plus the distance to it. A k-d tree
        proposes the 8 closest vertices; their distances are then recomputed
        with the same expression as the former per-point loop
        (np.linalg.norm(points_2d - q)) and exact ties go to the lowest vertex
        index (np.argmin's rule), so the result is bitwise the legacy one."""
        if self._kdtree is None:
            self._kdtree = cKDTree(self.points_2d)
        M = q.shape[0]
        idx = np.zeros(M, dtype=np.intp)          # non-finite queries: vertex 0, as argmin gave
        # non-finite queries: the legacy norm is inf for +-inf coordinates and
        # nan when a coordinate is nan (a nan distance never updated the maximum)
        dmin = np.where(np.any(np.isnan(q), axis=1), np.nan, np.inf)
        fin = np.all(np.isfinite(q), axis=1)
        if fin.any():
            qf = q[fin]
            k = min(8, self.points_2d.shape[0])
            _, cand = self._kdtree.query(qf, k=k)
            cand = np.asarray(cand).reshape(qf.shape[0], k)
            dd = np.linalg.norm(self.points_2d[cand] - qf[:, None, :], axis=2)
            dmin[fin] = dd.min(axis=1)
            idx[fin] = np.where(dd == dmin[fin][:, None], cand, np.iinfo(np.intp).max).min(axis=1)
        return self.W_vals[idx], self.vtx_dW_dI1[idx], self.vtx_dW_dI2[idx], dmin

    # Kirchhoff-stress growth exponent of the 'extrapolate' continuation is
    # fitted along each ray and clipped to [KAPPA_MIN, KAPPA_MAX]; KAPPA_MIN = 1
    # is what makes the nominal stress monotone (see _extrapolate_outside).
    EXTRAP_KAPPA_MIN = 1.0
    EXTRAP_KAPPA_MAX = 4.0
    EXTRAP_INSET = 0.1   # the growth exponent is fitted between the hull point and 10 % further in

    def _interp_inside(self, pts):
        """Plain in-hull barycentric query (W, (N, 2) gradient) without touching
        the simplex cache or the hull counters; NaN where a point is outside."""
        si = self.tri.find_simplex(pts)
        W = np.full(len(pts), np.nan)
        g = np.full((len(pts), 2), np.nan)
        ok = si >= 0
        if ok.any():
            T = self.tri.transform[si[ok]]
            b = np.einsum("nij,nj->ni", T[:, :2, :], pts[ok] - T[:, 2, :])
            bary = np.column_stack([b, 1.0 - b.sum(axis=1)])
            verts = self.tri.simplices[si[ok]]
            W[ok] = np.einsum("ni,ni->n", bary, self.W_vals[verts])
            g[ok, 0] = np.einsum("ni,ni->n", bary, self.vtx_dW_dI1[verts])
            g[ok, 1] = np.einsum("ni,ni->n", bary, self.vtx_dW_dI2[verts])
        return W, g

    def _build_extrapolation(self):
        """Hull edges (and their log images for a stretch mesh) for the
        'extrapolate' policy; 'radial' when the undeformed state is inside."""
        if self.coords is None:
            warnings.warn("ConstitutiveMeshModel(out_of_hull='extrapolate', coords=None): the mesh "
                          "coordinates are unknown, so out-of-hull queries use the tangent plane at "
                          "the nearest hull point, which is not monotone along loading paths. Pass "
                          "coords='log_stretch' or 'stretch' for a principal-stretch mesh (the "
                          "principal MPM adapter does this for a mesh model without coords).",
                          RuntimeWarning, stacklevel=3)
        edges = np.asarray(self.tri.convex_hull, dtype=np.intp)
        A = self.points_2d[edges[:, 0]]
        AB = self.points_2d[edges[:, 1]] - A
        L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-300)
        # Undeformed state in mesh coordinates; the rays live in log-stretch space
        centre = {"log_stretch": (0.0, 0.0), "stretch": (1.0, 1.0)}.get(self.coords)
        radial = centre is not None and self.tri.find_simplex(np.array([centre]))[0] >= 0
        if radial and self.coords == "stretch":
            radial = bool(np.all(self.points_2d > 0.0))
        A_log, AB_log = A, AB
        if radial and self.coords == "stretch":
            # log images of the hull vertices; each straight hull edge becomes a
            # curve in log space, approximated by its chord and then refined
            A_log = np.log(A)
            AB_log = np.log(self.points_2d[edges[:, 1]]) - A_log
        self._extrap = {"edges": edges, "A": A, "AB": AB, "L2": L2, "radial": radial,
                        "A_log": A_log, "AB_log": AB_log}
        return self._extrap

    def _to_log(self, x):
        """Log stretches (ln lambda1, ln lambda3) of mesh-coordinate points."""
        return x if self.coords == "log_stretch" else np.log(x)

    @staticmethod
    def _log_strain_measure(e):
        """m = max_i |ln lambda_i| over the three principal log stretches
        (e1, e3, e2 = -e1 - e3); positively homogeneous of degree one."""
        return np.max(np.abs(np.stack([e[..., 0], e[..., 1], e[..., 0] + e[..., 1]], axis=-1)), axis=-1)

    def _kirchhoff(self, x, g):
        """Principal Kirchhoff stress differences (tau_1 - tau_2, tau_3 - tau_2)
        per mu0, i.e. the gradient with respect to the log stretches."""
        return g if self.coords == "log_stretch" else g * x

    def _hull_point_nearest(self, qq):
        """Nearest point on the hull boundary: (edge index, edge parameter,
        point) for each row of qq."""
        ex = self._extrap
        A, AB, L2 = ex["A"], ex["AB"], ex["L2"]
        rel = qq[:, None, :] - A[None, :, :]
        tt = np.clip(np.einsum("mei,ei->me", rel, AB) / L2[None, :], 0.0, 1.0)
        off = rel - tt[:, :, None] * AB[None, :, :]
        e = np.argmin(np.einsum("mei,mei->me", off, off), axis=1)
        ar = np.arange(len(qq))
        return e, tt[ar, e], qq - off[ar, e]

    def _hull_point_on_ray(self, qq):
        """Intersection of the log-space ray from the undeformed state through
        each query with the hull boundary: (edge index, edge parameter, hull
        point in mesh coordinates, t* = m(x_b)/m(q)); t* = inf where no edge
        is hit. For a stretch-coordinate mesh the hull edges are straight in
        the stretches, so the chord intersection in log space is refined by
        Newton steps on ln-collinearity along the selected edge."""
        ex = self._extrap
        A, AB = ex["A_log"], ex["AB_log"]
        eq = self._to_log(qq)
        det = AB[None, :, 0] * eq[:, None, 1] - eq[:, None, 0] * AB[None, :, 1]
        ok = np.abs(det) > 1e-300
        safe = np.where(ok, det, 1.0)
        t = (AB[None, :, 0] * A[None, :, 1] - A[None, :, 0] * AB[None, :, 1]) / safe
        tau = (eq[:, None, 0] * A[None, :, 1] - eq[:, None, 1] * A[None, :, 0]) / safe
        valid = ok & (tau >= -1e-9) & (tau <= 1.0 + 1e-9) & (t > 0.0)
        t = np.where(valid, t, np.inf)
        e = np.argmin(t, axis=1)
        ar = np.arange(len(qq))
        tstar = t[ar, e]
        te = np.clip(tau[ar, e], 0.0, 1.0)
        if self.coords == "log_stretch":
            with np.errstate(invalid="ignore"):
                xb = tstar[:, None] * eq
            return e, te, xb, tstar
        # stretch mesh: solve h(tau) = e_q3 ln(P1(tau)) - e_q1 ln(P3(tau)) = 0 on the
        # physical edge P(tau) = A + tau AB (collinearity of ln P with the ray)
        Ap, ABp = ex["A"][e], ex["AB"][e]
        fin = np.isfinite(tstar)
        for _ in range(6):
            P = Ap + te[:, None] * ABp
            h = eq[:, 1] * np.log(P[:, 0]) - eq[:, 0] * np.log(P[:, 1])
            dh = eq[:, 1] * ABp[:, 0] / P[:, 0] - eq[:, 0] * ABp[:, 1] / P[:, 1]
            step = np.where(fin & (np.abs(dh) > 1e-300), h / np.where(np.abs(dh) > 1e-300, dh, 1.0), 0.0)
            te = np.clip(te - step, 0.0, 1.0)
        xb = Ap + te[:, None] * ABp
        with np.errstate(invalid="ignore", divide="ignore"):
            tstar = np.where(fin, self._log_strain_measure(np.log(xb)) / self._log_strain_measure(eq), np.inf)
        return e, te, xb, tstar

    @staticmethod
    def _stress_magnitude(t):
        """Largest principal Kirchhoff stress difference from (t1, t3)."""
        return np.max(np.abs(np.column_stack([t[:, 0], t[:, 1], t[:, 0] - t[:, 1]])), axis=1)

    def _continue_along_ray(self, qq, xb, Wb, gb, tstar):
        """Self-similar continuation beyond the hull point x_b on the log-space
        ray through the query (see _extrapolate_outside): returns W and the
        mesh-coordinate gradient at the queries qq."""
        eb = self._to_log(xb)
        tb = self._kirchhoff(xb, gb)
        e_in = (1.0 - self.EXTRAP_INSET) * eb
        x_in = e_in if self.coords == "log_stretch" else np.exp(e_in)
        _, g_in = self._interp_inside(x_in)
        t_in = self._kirchhoff(x_in, g_in)
        mb = self._log_strain_measure(eb)
        with np.errstate(divide="ignore", invalid="ignore"):
            kappa = np.log(self._stress_magnitude(tb) / self._stress_magnitude(t_in)) / (
                mb * self.EXTRAP_INSET)
        kappa = np.where(np.isfinite(kappa), kappa, self.EXTRAP_KAPPA_MIN)
        kappa = np.clip(kappa, self.EXTRAP_KAPPA_MIN, self.EXTRAP_KAPPA_MAX)
        # m is homogeneous along the ray: m(rho e_b) = rho m_b, rho_q = 1/t*
        a = kappa * mb * (1.0 / tstar - 1.0)
        t_q = tb * np.exp(a)[:, None]
        g = t_q if self.coords == "log_stretch" else t_q / qq
        # dW/drho = t(rho) . e_b with t(rho) = t_b exp(kappa m_b (rho - 1))
        W = Wb + np.einsum("mi,mi->m", tb, eb) * np.expm1(a) / (kappa * mb)
        return W, g

    def _extrapolate_outside(self, q):
        """'extrapolate' policy for the (M, 2) outside points q. Returns W, the
        two gradient components in mesh coordinates, and the distance to the
        hull.

        Principal-stretch meshes (coords 'log_stretch' or 'stretch'): in log
        stretches e = (ln lambda1, ln lambda3) the query e_q is pulled back
        along the ray from the undeformed state (e = 0) to the hull point
        e_b = t* e_q, i.e. the same deformation mode (Lode angle) at the
        largest strain the mesh covers. There the in-hull values give W_b and
        the Kirchhoff stress differences t_b = dW/de, which are continued
        self-similarly,
            t(q) = t_b * exp(kappa (m(q) - m_b)),   m = max_i |ln lambda_i|,
        with kappa the growth rate d ln|t|/dm fitted between e_b and the point
        10 % further in on the same ray, clipped to [1, 4]; W follows in closed
        form by integrating t . de along the ray. Uniaxial, equibiaxial and
        pure-shear paths are rays in log stretches, so along them the nominal
        stress is P_b * exp((c kappa -+ 1)|s - s_b|), c = dm/ds >= 1: it keeps
        its sign, is monotone in tension (kappa >= 1) and in compression, and
        is continuous with the in-hull stress at the hull. For a
        stretch-coordinate mesh the hull point is found on the (straight in
        stretches) hull edge by Newton steps (_hull_point_on_ray). Other
        coordinates (None, 'invariant'), or a query whose ray misses the hull:
        nearest hull point and its gradient, W continued linearly (tangent
        plane).
        """
        ex = self._extrap if self._extrap is not None else self._build_extrapolation()
        M = q.shape[0]
        W_o = np.empty(M)
        g_o = np.empty((M, 2))
        dist = np.empty(M)
        for s in range(0, M, self._OUTSIDE_CHUNK):
            qq = q[s:s + self._OUTSIDE_CHUNK]
            sl = slice(s, s + len(qq))
            radial = np.zeros(len(qq), dtype=bool)
            if ex["radial"]:
                e, te, xb, tstar = self._hull_point_on_ray(qq)
                radial = np.isfinite(tstar) & np.all(np.isfinite(xb), axis=1)
            if not radial.all():
                e_n, te_n, xb_n = self._hull_point_nearest(qq[~radial])
                if ex["radial"]:
                    e[~radial], te[~radial], xb[~radial] = e_n, te_n, xb_n
                else:
                    e, te, xb = e_n, te_n, xb_n
            dist[sl] = np.sqrt(np.einsum("mi,mi->m", qq - xb, qq - xb))
            edges = ex["edges"]
            i0, i1 = edges[e, 0], edges[e, 1]
            wa, wb = 1.0 - te, te
            Wb = wa * self.W_vals[i0] + wb * self.W_vals[i1]
            gb = np.column_stack([wa * self.vtx_dW_dI1[i0] + wb * self.vtx_dW_dI1[i1],
                                  wa * self.vtx_dW_dI2[i0] + wb * self.vtx_dW_dI2[i1]])
            # tangent plane (non-principal coordinates, or no ray intersection)
            W_s = Wb + np.einsum("mi,mi->m", gb, qq - xb)
            g_s = gb.copy()
            if radial.any():
                Wr, gr = self._continue_along_ray(qq[radial], xb[radial], Wb[radial], gb[radial],
                                                  tstar[radial])
                W_s[radial], g_s[radial] = Wr, gr
            W_o[sl], g_o[sl] = W_s, g_s
        return W_o, g_o[:, 0], g_o[:, 1], dist

    def _bary_coords_fast(self, pts, si):
        p2x, p2y, dy12, dx21, dy20, dx02, d = self._tri_bary
        dx = pts[:, 0] - p2x[si]
        dy = pts[:, 1] - p2y[si]
        inv_d = d[si]
        b0 = (dy12[si] * dx + dx21[si] * dy) / inv_d
        b1 = (dy20[si] * dx + dx02[si] * dy) / inv_d
        b2 = 1.0 - b0 - b1
        return b0, b1, b2

    def _interp_from_bary(self, si, b0, b1, b2, need_W=True):
        verts = self.tri.simplices[si]
        v0, v1, v2 = verts[:, 0], verts[:, 1], verts[:, 2]
        if need_W:
            W_out = b0 * self.W_vals[v0] + b1 * self.W_vals[v1] + b2 * self.W_vals[v2]
        else:
            W_out = np.zeros(len(si))
        dW1_out = b0 * self.vtx_dW_dI1[v0] + b1 * self.vtx_dW_dI1[v1] + b2 * self.vtx_dW_dI1[v2]
        dW2_out = b0 * self.vtx_dW_dI2[v0] + b1 * self.vtx_dW_dI2[v1] + b2 * self.vtx_dW_dI2[v2]
        return W_out, dW1_out, dW2_out

    def _evaluate(self, pts, simplex_idx, need_W=True):
        """W and gradients at the (N, 2) points pts whose containing simplices
        are simplex_idx (-1 = outside the hull). Returns W, dW_dI1, dW_dI2,
        the indices of the outside points and their distances (policy
        dependent, see hull_stats)."""
        N = len(pts)
        W_out = np.zeros(N)
        dW1_out = np.zeros(N)
        dW2_out = np.zeros(N)
        
        # Points inside mesh
        inside = simplex_idx >= 0
        if inside.any():
            si = simplex_idx[inside]
            verts = self.tri.simplices[si]  # (K, 3) vertex indices
            
            # Barycentric interpolation for W (vectorized)
            p0 = self.points_2d[verts[:, 0]]  # (K, 2)
            p1 = self.points_2d[verts[:, 1]]
            p2 = self.points_2d[verts[:, 2]]
            p = pts[inside]  # (K, 2)
            
            d = (p1[:, 1] - p2[:, 1]) * (p0[:, 0] - p2[:, 0]) + \
                (p2[:, 0] - p1[:, 0]) * (p0[:, 1] - p2[:, 1])
            b0 = ((p1[:, 1] - p2[:, 1]) * (p[:, 0] - p2[:, 0]) + \
                  (p2[:, 0] - p1[:, 0]) * (p[:, 1] - p2[:, 1])) / d
            b1 = ((p2[:, 1] - p0[:, 1]) * (p[:, 0] - p2[:, 0]) + \
                  (p0[:, 0] - p2[:, 0]) * (p[:, 1] - p2[:, 1])) / d
            b2 = 1.0 - b0 - b1
            
            if need_W:
                W_out[inside] = (b0 * self.W_vals[verts[:, 0]] +
                                 b1 * self.W_vals[verts[:, 1]] +
                                 b2 * self.W_vals[verts[:, 2]])

            # Gradients: interpolate vertex-averaged gradients via barycentric
            # coordinates for C0 continuity across triangle edges
            dW1_out[inside] = (b0 * self.vtx_dW_dI1[verts[:, 0]] +
                               b1 * self.vtx_dW_dI1[verts[:, 1]] +
                               b2 * self.vtx_dW_dI1[verts[:, 2]])
            dW2_out[inside] = (b0 * self.vtx_dW_dI2[verts[:, 0]] +
                               b1 * self.vtx_dW_dI2[verts[:, 1]] +
                               b2 * self.vtx_dW_dI2[verts[:, 2]])
        
        # Points outside mesh: nearest vertex ('nearest') or continuation
        # from the hull ('extrapolate'); see the class docstring
        ko = np.where(~inside)[0]
        dist = np.zeros(0)
        if ko.size:
            if self.out_of_hull == "extrapolate":
                W_o, g1_o, g2_o, dist = self._extrapolate_outside(pts[ko])
            else:
                W_o, g1_o, g2_o, dist = self._nearest_outside(pts[ko])
            W_out[ko] = W_o
            dW1_out[ko] = g1_o
            dW2_out[ko] = g2_o
        return W_out, dW1_out, dW2_out, ko, dist

    def query(self, I1, I2, need_W=True):
        """
        Query the constitutive model at given invariant values.
        Vectorized — no Python loops over query points.
        
        Args:
            I1, I2: scalar or (N,) arrays
            need_W: if False, skip interpolating W for in-hull points
        
        Returns:
            W: energy value(s)
            dW_dI1: partial derivative(s)
            dW_dI2: partial derivative(s)
        """
        scalar_input = np.isscalar(I1)
        I1_arr = np.atleast_1d(np.asarray(I1, dtype=np.float64))
        I2_arr = np.atleast_1d(np.asarray(I2, dtype=np.float64))
        pts = np.column_stack([I1_arr, I2_arr])
        N = len(pts)

        if getattr(self, "_tri_bary", None) is not None and N > 0:
            if self._cached_simplex is not None and len(self._cached_simplex) == N:
                simplex_idx = self._cached_simplex.copy()
                if (simplex_idx >= 0).all():
                    b0, b1, b2 = self._bary_coords_fast(pts, simplex_idx)
                    still_valid = (b0 >= -1e-10) & (b1 >= -1e-10) & (b2 >= -1e-10)
                    if still_valid.all():
                        self._cache_hits += N
                        self.n_queries += int(N)
                        W_out, dW1_out, dW2_out = self._interp_from_bary(simplex_idx, b0, b1, b2, need_W=need_W)
                        if scalar_input:
                            return W_out[0], dW1_out[0], dW2_out[0]
                        return W_out, dW1_out, dW2_out
                    need_search = ~still_valid
                    n_miss = int(need_search.sum())
                    simplex_idx[need_search] = self._locate_points(pts[need_search])
                    self._cache_hits += N - n_miss
                    self._cache_misses += n_miss
                    self._cached_simplex = simplex_idx.copy()
                    if (simplex_idx >= 0).all():
                        b0[need_search], b1[need_search], b2[need_search] = self._bary_coords_fast(
                            pts[need_search], simplex_idx[need_search])
                        self.n_queries += int(N)
                        W_out, dW1_out, dW2_out = self._interp_from_bary(simplex_idx, b0, b1, b2, need_W=need_W)
                        if scalar_input:
                            return W_out[0], dW1_out[0], dW2_out[0]
                        return W_out, dW1_out, dW2_out
                else:
                    still_valid = self._bary_in_bounds(pts, simplex_idx)
                    need_search = ~still_valid
                    n_miss = int(need_search.sum())
                    if n_miss > 0:
                        simplex_idx[need_search] = self._locate_points(pts[need_search])
                    self._cache_hits += N - n_miss
                    self._cache_misses += n_miss
                    self._cached_simplex = simplex_idx.copy()
            else:
                simplex_idx = self._locate_points(pts)
                self._cache_misses += N
                self._cached_simplex = simplex_idx.copy()
                if (simplex_idx >= 0).all():
                    b0, b1, b2 = self._bary_coords_fast(pts, simplex_idx)
                    self.n_queries += int(N)
                    W_out, dW1_out, dW2_out = self._interp_from_bary(simplex_idx, b0, b1, b2, need_W=need_W)
                    if scalar_input:
                        return W_out[0], dW1_out[0], dW2_out[0]
                    return W_out, dW1_out, dW2_out
        else:
            # Find containing simplex — use cache when available
            if (self._cached_simplex is not None
                    and len(self._cached_simplex) == N):
                still_valid = self._bary_in_bounds(pts, self._cached_simplex)
                simplex_idx = self._cached_simplex.copy()
                need_search = ~still_valid
                n_miss = int(need_search.sum())
                if n_miss > 0:
                    simplex_idx[need_search] = self.tri.find_simplex(pts[need_search])
                self._cache_hits += N - n_miss
                self._cache_misses += n_miss
            else:
                simplex_idx = self.tri.find_simplex(pts)
                self._cache_misses += N
            self._cached_simplex = simplex_idx.copy()
        
        W_out, dW1_out, dW2_out, ko, dist = self._evaluate(pts, simplex_idx, need_W=need_W)
        self.n_queries += int(N)
        if ko.size:
            self.n_outside += int(ko.size)
            # nan distances (nan queries) never raise the maximum; inf ones do,
            # as in the former per-point loop
            dist = dist[~np.isnan(dist)]
            if dist.size and float(dist.max()) > self.max_outside_dist:
                self.max_outside_dist = float(dist.max())

        if scalar_input:
            return W_out[0], dW1_out[0], dW2_out[0]
        return W_out, dW1_out, dW2_out

    def query_aux(self, I1, I2, need_W=True, cache_key=None, mask=None, full_n=None):
        """Same values as query() (up to the simplex chosen for a point on a
        shared edge) without touching the simplex cache or the hull counters:
        for auxiliary evaluations such as the principal adapter's mirror
        queries, which must neither thrash the per-particle cache nor count as
        particle queries in hull_stats."""
        scalar_input = np.isscalar(I1)
        I1_arr = np.atleast_1d(np.asarray(I1, dtype=np.float64))
        I2_arr = np.atleast_1d(np.asarray(I2, dtype=np.float64))
        pts = np.column_stack([I1_arr, I2_arr])
        N = len(pts)
        if getattr(self, "_tri_bary", None) is not None and N > 0:
            if cache_key is not None and mask is not None and full_n is not None:
                slot = self._aux_caches.get(cache_key)
                if slot is None or len(slot) != full_n:
                    slot = np.full(full_n, -1, dtype=np.intc)
                    self._aux_caches[cache_key] = slot
                si = slot[mask]
                if (si >= 0).all():
                    b0, b1, b2 = self._bary_coords_fast(pts, si)
                    still_valid = (b0 > 1e-9) & (b1 > 1e-9) & (b2 > 1e-9)
                    if not still_valid.all():
                        miss = ~still_valid
                        si[miss] = self._locate_points(pts[miss])
                        slot[mask] = si
                        if (si >= 0).all():
                            b0[miss], b1[miss], b2[miss] = self._bary_coords_fast(pts[miss], si[miss])
                    if (si >= 0).all():
                        W_out, dW1_out, dW2_out = self._interp_from_bary(si, b0, b1, b2, need_W=need_W)
                        if scalar_input:
                            return W_out[0], dW1_out[0], dW2_out[0]
                        return W_out, dW1_out, dW2_out
                else:
                    still_valid = self._bary_in_bounds(pts, si)
                    miss = ~still_valid
                    if miss.any():
                        si[miss] = self._locate_points(pts[miss])
                        slot[mask] = si
                    if (si >= 0).all():
                        b0, b1, b2 = self._bary_coords_fast(pts, si)
                        W_out, dW1_out, dW2_out = self._interp_from_bary(si, b0, b1, b2, need_W=need_W)
                        if scalar_input:
                            return W_out[0], dW1_out[0], dW2_out[0]
                        return W_out, dW1_out, dW2_out
                W_out, dW1_out, dW2_out, _, _ = self._evaluate(pts, si, need_W=need_W)
                if scalar_input:
                    return W_out[0], dW1_out[0], dW2_out[0]
                return W_out, dW1_out, dW2_out
            si = self._locate_points(pts)
            if (si >= 0).all():
                b0, b1, b2 = self._bary_coords_fast(pts, si)
                W_out, dW1_out, dW2_out = self._interp_from_bary(si, b0, b1, b2, need_W=need_W)
                if scalar_input:
                    return W_out[0], dW1_out[0], dW2_out[0]
                return W_out, dW1_out, dW2_out
            W_out, dW1_out, dW2_out, _, _ = self._evaluate(pts, si, need_W=need_W)
            if scalar_input:
                return W_out[0], dW1_out[0], dW2_out[0]
            return W_out, dW1_out, dW2_out
        W_out, dW1_out, dW2_out, _, _ = self._evaluate(pts, self.tri.find_simplex(pts), need_W=need_W)
        if scalar_input:
            return W_out[0], dW1_out[0], dW2_out[0]
        return W_out, dW1_out, dW2_out

    def query_principal(self, lambda1, lambda3):
        """
        Query the mesh at (lambda1, lambda3) points, returning W and gradients.

        This is used when the mesh was built in the principal stretch
        representation. The underlying barycentric interpolation is generic:
        the mesh stores 2D points + W values, regardless of whether the axes
        represent (I1, I2) or (lambda1, lambda3).

        When the mesh is in principal-stretch space, self.vtx_dW_dI1 holds
        dW/dlambda1 and self.vtx_dW_dI2 holds dW/dlambda3 (the naming is
        preserved for code compatibility).

        Args:
            lambda1, lambda3: scalar or (N,) arrays

        Returns:
            W, dW_dlambda1, dW_dlambda3
        """
        # Functionally identical to query() — barycentric interpolation is
        # coordinate-agnostic. The caller is responsible for consistency
        # between the mesh's coordinate system and the query points.
        return self.query(lambda1, lambda3)

    def evaluate_stress(self, F):
        """
        Given deformation gradient F (3x3), compute Cauchy stress.
        
        Args:
            F: (3, 3) deformation gradient
        
        Returns:
            sigma_dev: (3, 3) deviatoric Cauchy stress
        """
        B = F @ F.T
        I1 = np.trace(B)
        I2 = 0.5 * (I1**2 - np.trace(B @ B))
        
        _, dW1, dW2 = self.query(I1, I2)
        
        I = np.eye(3)
        sigma = 2.0 * (dW1 * B + dW2 * (I1 * B - B @ B))
        sigma_dev = sigma - np.trace(sigma) / 3.0 * I
        
        return sigma_dev
    
    def evaluate_stress_parallel(self, F_batch):
        """
        Vectorized stress evaluation for N deformation gradients.
        
        Args:
            F_batch: (N, 3, 3) deformation gradients
        
        Returns:
            sigma_dev: (N, 3, 3) deviatoric Cauchy stresses
        """
        N = F_batch.shape[0]
        B = np.einsum("nik,njk->nij", F_batch, F_batch)
        I1 = np.trace(B, axis1=1, axis2=2)
        I2 = 0.5 * (I1**2 - np.trace(B @ B, axis1=1, axis2=2))
        
        _, dW1, dW2 = self.query(I1, I2)
        
        I = np.eye(3)
        sigma = 2.0 * (dW1[:, None, None] * B +
                       dW2[:, None, None] * (I1[:, None, None] * B -
                                              np.einsum("nij,njk->nik", B, B)))
        tr_sigma = np.trace(sigma, axis1=1, axis2=2)
        sigma_dev = sigma - tr_sigma[:, None, None] / 3.0 * I
        
        return sigma_dev
