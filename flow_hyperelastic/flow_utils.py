"""
Shared utilities for the flow matching hyperelastic pipeline.

Consolidates:
  - add_bool_arg: argparse helper (was duplicated in train_flow.py & train_flow_remote.py)
  - normalize_W / denormalize_W: normalization math (was split across
    experimental_data.py and generate_flow.py)
"""

import argparse
import numpy as np


# ===================================================================
# Argparse helper
# ===================================================================

def add_bool_arg(parser, name, default, help_text=None):
    """
    Python 3.8-compatible replacement for BooleanOptionalAction.
    Accepts both dashed and underscored spellings for compatibility.
    """
    dest = name.replace("-", "_")
    alt_name = None
    if "-" in name:
        alt_name = name.replace("-", "_")
    elif "_" in name:
        alt_name = name.replace("_", "-")

    pos_flags = [f"--{name}"]
    neg_flags = [f"--no-{name}"]
    if alt_name and alt_name != name:
        pos_flags.append(f"--{alt_name}")
        neg_flags.append(f"--no-{alt_name}")

    group = parser.add_mutually_exclusive_group()
    disable_help = f"Disable {dest.replace('_', ' ')}."
    if help_text:
        disable_help = f"Disable option: {help_text}"
    group.add_argument(
        *pos_flags,
        dest=dest,
        action="store_true",
        help=help_text,
    )
    group.add_argument(
        *neg_flags,
        dest=dest,
        action="store_false",
        help=disable_help,
    )
    parser.set_defaults(**{dest: default})


# ===================================================================
# Normalization
# ===================================================================

def normalize_W(W, mu0, norm_params):
    """
    Forward normalization: physical W → standardized space.

    Pipeline:
      1. W_norm = W / mu0
      2. If transform_log: W_norm = log1p(W_norm)
      3. Standardize: W_norm = (W_norm - w_mean) / (w_std + 1e-8)

    Args:
        W: numpy array of strain energy density values (any shape)
        mu0: shear modulus (scalar)
        norm_params: dict with keys 'w_mean', 'w_std', 'transform_log'

    Returns:
        W_norm: normalized array (same shape as W)
    """
    W_norm = W / mu0
    if norm_params is not None:
        if norm_params.get("transform_log", False):
            W_norm = np.log1p(W_norm)
        W_norm = (W_norm - norm_params["w_mean"]) / (norm_params["w_std"] + 1e-8)
    return W_norm


def denormalize_W(W_norm, norm_params, mu0):
    """
    Inverse normalization: standardized → physical W.

    Exact inverse of normalize_W.

    Args:
        W_norm: numpy array in normalized space (any shape)
        norm_params: dict with keys 'w_mean', 'w_std', 'transform_log'
        mu0: shear modulus (scalar)

    Returns:
        W: physical strain energy density (same shape as W_norm)
    """
    W = W_norm.copy() if isinstance(W_norm, np.ndarray) else np.array(W_norm)
    W = W * (norm_params["w_std"] + 1e-8) + norm_params["w_mean"]
    if norm_params.get("transform_log", False):
        W = np.expm1(W)
    W = W * mu0
    return W


def infer_representation(db=None, metadata_dir=None, X1_axis=None):
    """
    "invariant" or "principal_stretch". Priority: the npz `representation`
    key, then metadata.json next to the database, then the first grid
    coordinate (invariant grids start at I1 = 3, principal grids near 0.5).
    """
    import json
    import os
    import numpy as _np
    if db is not None and hasattr(db, "files") and "representation" in db.files:
        r = db["representation"]
        return str(r.item() if getattr(r, "shape", ()) == () else r)
    if metadata_dir is not None:
        p = os.path.join(metadata_dir, "metadata.json")
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    meta = json.load(f)
                if "representation" in meta:
                    return str(meta["representation"])
            except Exception:
                pass
    if X1_axis is None and db is not None and "I1_grid" in getattr(db, "files", ()):
        X1_axis = db["I1_grid"]
    if X1_axis is not None and float(_np.asarray(X1_axis).ravel()[0]) < 2.5:
        return "principal_stretch"
    return "invariant"


# ===================================================================
# Grid identity (2026-09-25, step 2 fix 3)
# ===================================================================

GRID_SIGNATURE_SCHEME = ("sha256(axis1 as <f8 bytes | axis3 as <f8 bytes | "
                         "mask as uint8 bytes (C order, shape len(axis1) x len(axis3)) | "
                         "representation as utf-8)")


def grid_signature(axis1, axis3, mask, representation):
    """Identity of a tensor grid: sha256 hex digest of the float64
    (little-endian) bytes of ``axis1`` and ``axis3``, the uint8 bytes of the
    admissibility ``mask`` (shape ``(len(axis1), len(axis3))``, C order) and
    the ``representation`` string ("principal_stretch" / "invariant"), in
    that order (GRID_SIGNATURE_SCHEME).

    It keys on the grid only: two databases with different samples on the
    same axes, mask and representation (e.g. the shipped database and the
    ogden3 / dedup database of run C5) have the same signature. Used by the
    curation metadata, the checkpoint records (train_flow_remote.py,
    train_nn_baseline.py) and every checkpoint-vs-database check
    (grid_identity.py)."""
    import hashlib
    a1 = np.ascontiguousarray(np.asarray(axis1, dtype=np.float64).ravel(), dtype="<f8")
    a3 = np.ascontiguousarray(np.asarray(axis3, dtype=np.float64).ravel(), dtype="<f8")
    m = np.asarray(mask)
    if m.shape != (a1.size, a3.size):
        raise ValueError("mask shape %s does not match the axes (%d, %d)"
                         % (m.shape, a1.size, a3.size))
    h = hashlib.sha256()
    h.update(a1.tobytes())
    h.update(a3.tobytes())
    h.update(np.ascontiguousarray(m.astype(bool), dtype=np.uint8).tobytes())
    h.update(str(representation).encode("utf-8"))
    return h.hexdigest()


def unpack_batch(batch):
    """(W, mask, idx_or_None) from a 2- or 3-item DataLoader batch."""
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    if len(batch) == 2:
        return batch[0], batch[1], None
    raise ValueError(f"Expected a 2- or 3-item batch, got {len(batch)}")
