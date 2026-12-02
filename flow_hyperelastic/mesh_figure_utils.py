"""Shared helpers for the mesh figure / diagnostic scripts of the manuscript
(compute_h_convergence.py, compute_mesh_diagnostics.py, gen_fig3_mesh_surface.py,
gen_fig2_unet_architecture.py).

* ``setup_paths()`` puts the production sources on sys.path
  (flow_hyperelastic_v2/flow_hyperelastic, Mesh_based_representation, the
  database code, the repository root for the MPM shape functions) so the
  scripts use the production evaluators, never copies.
* ``load_db_grid(path)`` reads the grid of a curated database: both axes, the
  admissibility mask and the admissibility bounds, from the database itself
  (``I1_grid`` / ``I2_grid`` / ``admissibility_mask`` of hyperelastic_db.npz,
  via grid_identity.db_grid_record) and its metadata.json. No script assumes a
  64 x 64 linear grid.
* ``admissibility_mask(L1, L3, bounds)`` is the curation's expression
  (curate_treloar_principal_db.build_principal_grid): every principal stretch,
  lambda_2 = 1 / (lambda_1 lambda_3) included, in [lo, hi].
* ``provenance()`` records the git commit, library versions, host and time.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
FH_DIR = HERE
DB_CODE_DIR = REPO_ROOT / "hyperelastic_database"
MESH_DIR = REPO_ROOT / "mpm"


def setup_paths():
    """Production source directories at the front of sys.path (idempotent)."""
    for p in (REPO_ROOT, DB_CODE_DIR, MESH_DIR, FH_DIR):
        s = str(p)
        if s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)


def resolve_db_path(db_path):
    """``hyperelastic_db.npz`` from a path to the file or to its directory."""
    p = Path(db_path)
    if p.is_dir():
        p = p / "hyperelastic_db.npz"
    if not p.is_file():
        raise FileNotFoundError(f"database not found: {db_path}")
    return p


def _bounds_from_metadata(meta):
    b = meta.get("admissibility_bounds")
    if b is not None:
        return [float(b[0]), float(b[1])], "metadata.admissibility_bounds"
    args = meta.get("curation_args") or []
    lo = hi = None
    for i, a in enumerate(args[:-1]):
        if a == "--lam_bound_min":
            lo = float(args[i + 1])
        elif a == "--lam_bound_max":
            hi = float(args[i + 1])
    if lo is not None and hi is not None:
        return [lo, hi], "metadata.curation_args"
    return None, None


def admissibility_mask(L1, L3, bounds):
    """The curation's admissibility expression on (lambda_1, lambda_3) arrays."""
    lo, hi = float(bounds[0]), float(bounds[1])
    L2 = 1.0 / (L1 * L3)
    return ((L1 >= lo) & (L1 <= hi) & (L3 >= lo) & (L3 <= hi)
            & (L2 >= lo) & (L2 <= hi))


def load_db_grid(db_path):
    """Grid of a curated principal-stretch database.

    Returns a dict with ``axis1`` / ``axis3`` (float64 lambda_1 / lambda_3
    axes), ``mask`` (admissibility mask of the database), ``bounds`` [lo, hi]
    and ``bounds_source`` (metadata.json 'admissibility_bounds', else the
    curation arguments, else inferred as the extreme principal stretches of
    the admissible nodes, which may be tighter than the curation's bounds),
    ``mask_recomputed_matches`` (the curation expression with those bounds
    reproduces the database mask), ``record`` (grid_identity.grid_record
    without the axes: signature, spacing, n_admissible, ...), ``path`` and
    ``metadata`` (metadata.json or {}).
    """
    setup_paths()
    from grid_identity import db_grid_record, grid_summary
    p = resolve_db_path(db_path)
    rec = db_grid_record(str(p))
    if rec["representation"] != "principal_stretch":
        raise ValueError(f"{p}: representation {rec['representation']!r} is not principal_stretch")
    a1 = np.asarray(rec["x1_axis"], dtype=np.float64)
    a3 = np.asarray(rec["x2_axis"], dtype=np.float64)
    with np.load(str(p), allow_pickle=False) as z:
        mask = np.asarray(z["admissibility_mask"]).astype(bool)
    meta_path = p.parent / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    bounds, source = _bounds_from_metadata(meta)
    L1, L3 = np.meshgrid(a1, a3, indexing="ij")
    if bounds is None:
        st = np.stack([L1, 1.0 / (L1 * L3), L3])[:, mask]
        bounds, source = [float(st.min()), float(st.max())], "inferred_from_mask"
    matches = bool(np.array_equal(admissibility_mask(L1, L3, bounds), mask))
    return {"axis1": a1, "axis3": a3, "mask": mask, "bounds": [float(b) for b in bounds],
            "bounds_source": source, "mask_recomputed_matches": matches,
            "record": grid_summary(rec), "path": str(p), "metadata": meta}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    """(commit, dirty) of the repository holding this script, or (None, None)."""
    try:
        c = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        if c.returncode != 0:
            return None, None
        d = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain",
                            "--untracked-files=no"],
                           capture_output=True, text=True, timeout=10)
        return c.stdout.strip(), bool(d.stdout.strip())
    except Exception:
        return None, None


def provenance(argv=None):
    import scipy
    commit, dirty = git_commit()
    snap = os.environ.get("MS_TOOLING_SOURCE_COMMIT")
    return {"git_commit": commit or snap, "git_dirty": dirty,
            "source_snapshot_commit": snap,
            "command": " ".join([sys.executable] + list(sys.argv if argv is None else argv)),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "python": platform.python_version(), "host": socket.gethostname(),
            "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def jsonable(obj):
    """Recursively convert numpy scalars / arrays to JSON types (NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(data), indent=1, sort_keys=False) + "\n")
    os.replace(tmp, path)
    return path
