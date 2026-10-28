"""Treloar (1944) vulcanised natural rubber (8 % S): stretch vs nominal stress [MPa].

Primary data
------------
L.R.G. Treloar, "Stress-strain data for vulcanised rubber under various types
of deformation", Trans. Faraday Soc. 40 (1944) 59-70, as tabulated in the
tab-separated files provided by R. Ogden and distributed by the Neff group
(Univ. Duisburg-Essen): treloarjonesdata.zip, sha256
6fffbaee0b53fa0af434034990b294e791c0d9448780026a09176e5831b1c108, files
``Treloar_1944/treloar - 1944 - simple elongation.tsv``,
``... - pure shear - increasing.tsv`` and
``... - 2-dimensional extension and equivalent compression.tsv`` (column t1).
Stresses are nominal (force per undeformed area) in kg/cm^2 in the source and
are converted here with 1 kgf/cm^2 = 0.0980665 MPa. The uniaxial and
equibiaxial tables agree value for value with the reprints in Destrade,
Saccomandi & Sgura (arXiv:1608.05801, uniaxial) and the FElupe example ex14
(uniaxial and equibiaxial; stretches rounded to two decimals there).

What the names mean
-------------------
``TRELOAR_1944_FULL``      every loading point of the three tables.
``TRELOAR_UNIAXIAL``, ``TRELOAR_PURE_SHEAR``, ``TRELOAR_EQUIBIAXIAL``
                           the points whose loading path lies inside the
                           model's (lambda_1, lambda_3) grid (``in_model_grid``):
                           uniaxial to lambda 4.76 (the table jumps to 5.36),
                           pure shear to 4.97 (all points), equibiaxial to 3.03
                           (lambda_3 = lambda^-2 >= 0.10). Every consumer that
                           imports these names gets real, in-grid data.
                           These use the fixed ``MODEL_GRID`` of the shipped
                           database; ``treloar_dict('primary', grid=...)``
                           computes the in-grid subsets of any other grid
                           (e.g. a graded or extended one: with lambda_3 >=
                           0.045 all 17 equibiaxial points, 14 of them at
                           lambda >= 1.1, are in the grid).
``LEGACY_SYNTHETIC_*``     the arrays used before 2026-09-25. They are NOT
                           Treloar's measurements: they follow the data to
                           about 15 % up to lambda 2.4 and then stiffen far too
                           early (4.1x the measured uniaxial stress at 4.62).
                           Kept only to reproduce results computed with them.

Moved out of validate_treloar.py so that tests and mesh-ranking scripts can
import the arrays without importing matplotlib.
"""
import numpy as np

KGF_PER_CM2_IN_MPA = 0.0980665
SOURCE_ARCHIVE_SHA256 = "6fffbaee0b53fa0af434034990b294e791c0d9448780026a09176e5831b1c108"

# Model grid bounds (principal-stretch database): lambda_1 in [0.5, 5.0],
# lambda_3 in [0.1, 2.0], every principal stretch in [0.10, 5.0]. This is the
# legacy, hard-coded grid of the shipped wide-admit database; any other grid
# is passed explicitly (``grid=`` of in_model_grid / treloar_dict).
MODEL_GRID = {"lam1_max": 5.0, "lam3_min": 0.10, "lam_k_min": 0.10, "lam_k_max": 5.0}

# Keys of an explicit grid box (the curation flags of
# hyperelastic_database/curate_treloar_principal_db.py); same convention as
# hyperelastic_database/stress_paths.grid_box.
GRID_BOX_KEYS = ("lam1_min", "lam1_max", "lam3_min", "lam3_max",
                 "lam_bound_min", "lam_bound_max")
_AXIS_KEYS = (("axis1", "I1_grid", "lam1_axis"),
              ("axis3", "I2_grid", "lam3_axis"),
              ("mask", "admissibility_mask"))

_RAW_KGF = {
    # simple elongation (uniaxial tension)
    "uniaxial": (
        [1.00, 1.02, 1.125, 1.24, 1.39, 1.585, 1.90, 2.18, 2.42, 3.02, 3.57,
         4.03, 4.76, 5.36, 5.75, 6.15, 6.4, 6.6, 6.85, 7.05, 7.15, 7.25, 7.4,
         7.5, 7.6],
        [0.0, 0.26, 1.37, 2.30, 3.23, 4.16, 5.1, 6.0, 6.9, 8.8, 10.7,
         12.5, 16.2, 19.9, 23.6, 27.4, 31.0, 34.8, 38.5, 42.1, 45.8, 49.6, 53.3,
         57.0, 64.4]),
    # pure shear, loading branch ("increasing")
    "pure_shear": (
        [1.0, 1.03, 1.12, 1.19, 1.31, 1.46, 1.84, 2.38, 2.97, 3.47, 3.95,
         4.37, 4.69, 4.97],
        [0.0, 0.68, 1.62, 2.50, 3.39, 4.27, 6.04, 7.8, 9.6, 11.4, 13.1,
         14.9, 16.6, 18.4]),
    # 2-dimensional (equibiaxial) extension, nominal stress t1
    "equibiaxial": (
        [1.0, 1.027, 1.065, 1.115, 1.14, 1.20, 1.31, 1.42, 1.68, 1.94, 2.49,
         3.03, 3.43, 3.75, 4.07, 4.26, 4.45],
        [0.0, 0.945, 1.6, 2.42, 2.62, 3.32, 4.43, 5.18, 6.6, 7.78, 9.79,
         12.64, 14.68, 17.4, 20.1, 22.45, 24.65]),
}


def path_stretches(mode, lam):
    """Principal stretches (lambda_1, lambda_2, lambda_3) along a loading path."""
    lam = np.asarray(lam, dtype=float)
    if mode == "uniaxial":
        return lam, lam ** -0.5, lam ** -0.5
    if mode == "pure_shear":
        return lam, np.ones_like(lam), 1.0 / lam
    if mode == "equibiaxial":
        return lam, lam, lam ** -2.0
    raise ValueError("unknown mode: %r" % (mode,))


def _grid_field(grid, names):
    """First of ``names`` found in ``grid`` as a key or attribute (else None)."""
    for name in names:
        try:
            return grid[name]
        except (KeyError, TypeError, IndexError, ValueError):
            pass
        if hasattr(grid, name):
            return getattr(grid, name)
    return None


def _is_legacy_grid(grid):
    """True for a MODEL_GRID-style dict (keys lam1_max, lam3_min, lam_k_min, lam_k_max)."""
    return isinstance(grid, dict) and "lam_k_min" in grid and "lam_bound_min" not in grid


def grid_box(grid):
    """Six-number box {lam1_min, lam1_max, lam3_min, lam3_max, lam_bound_min,
    lam_bound_max} of a (lambda_1, lambda_3) grid.

    ``grid`` is a mapping with the six GRID_BOX_KEYS (continuous box: grid
    ranges and admissibility bounds), or the grid itself: axes + admissibility
    mask as a mapping / object with ``axis1``, ``axis3``, ``mask`` (e.g.
    experiment_v2.Grid), a mapping with the database keys ``I1_grid``,
    ``I2_grid``, ``admissibility_mask`` (an opened hyperelastic_db.npz), or a
    tuple (axis1, axis3, mask). For axes + mask the box is spanned by the
    ADMISSIBLE nodes (lambda_1 and lambda_3 ranges of the admissible nodes; the
    smallest / largest of all three principal stretches over them), so a
    Treloar point counted as in-grid lies among admissible nodes. The shipped
    grid gives {0.5, 5.0, 0.1, 2.0, 0.1, 5.0}. ``None`` or MODEL_GRID give
    the legacy box (lam1_min and lam3_max unchecked: -inf and +inf).
    Same convention as hyperelastic_database/stress_paths.grid_box.
    """
    if grid is None:
        grid = MODEL_GRID
    if _is_legacy_grid(grid):
        return {"lam1_min": -np.inf, "lam1_max": float(grid["lam1_max"]),
                "lam3_min": float(grid["lam3_min"]), "lam3_max": np.inf,
                "lam_bound_min": float(grid["lam_k_min"]), "lam_bound_max": float(grid["lam_k_max"])}
    if isinstance(grid, (tuple, list)) and len(grid) == 3:
        grid = {"axis1": grid[0], "axis3": grid[1], "mask": grid[2]}
    vals = [_grid_field(grid, (k,)) for k in GRID_BOX_KEYS]
    if all(v is not None for v in vals):
        box = {k: float(v) for k, v in zip(GRID_BOX_KEYS, vals)}
        if not (box["lam1_min"] <= box["lam1_max"] and box["lam3_min"] <= box["lam3_max"]
                and box["lam_bound_min"] <= box["lam_bound_max"]):
            raise ValueError("inconsistent grid box %s" % (box,))
        return box
    ax1, ax3, mask = (_grid_field(grid, names) for names in _AXIS_KEYS)
    if ax1 is None or ax3 is None or mask is None:
        raise ValueError("grid must give the six keys %s, or axes + mask (axis1/axis3/mask, "
                         "I1_grid/I2_grid/admissibility_mask, or a tuple)" % (GRID_BOX_KEYS,))
    ax1 = np.asarray(ax1, dtype=float)
    ax3 = np.asarray(ax3, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(ax1), len(ax3)):
        raise ValueError("mask shape %s != axes (%d, %d)" % (mask.shape, len(ax1), len(ax3)))
    if not mask.any():
        raise ValueError("grid has no admissible node")
    L1, L3 = np.meshgrid(ax1, ax3, indexing="ij")
    l1, l3 = L1[mask], L3[mask]
    l2 = 1.0 / (l1 * l3)
    return {"lam1_min": float(l1.min()), "lam1_max": float(l1.max()),
            "lam3_min": float(l3.min()), "lam3_max": float(l3.max()),
            "lam_bound_min": float(min(l1.min(), l2.min(), l3.min())),
            "lam_bound_max": float(max(l1.max(), l2.max(), l3.max()))}


def in_model_grid(mode, lam, grid=MODEL_GRID):
    """True where the loading path at stretch ``lam`` lies inside the model grid.

    ``grid``: MODEL_GRID (default, the legacy shipped-grid rule, evaluated
    exactly as before), ``None`` (the same), or any grid accepted by
    ``grid_box``: then lambda_1 in [lam1_min, lam1_max], lambda_3 in [lam3_min,
    lam3_max] and every principal stretch in [lam_bound_min, lam_bound_max].
    """
    if grid is None:
        grid = MODEL_GRID
    l1, l2, l3 = path_stretches(mode, lam)
    if _is_legacy_grid(grid):
        lo, hi = grid["lam_k_min"], grid["lam_k_max"]
        ok = (l1 <= grid["lam1_max"]) & (l3 >= grid["lam3_min"])
        for lk in (l1, l2, l3):
            ok &= (lk >= lo) & (lk <= hi)
        return ok
    b = grid_box(grid)
    lo, hi = b["lam_bound_min"], b["lam_bound_max"]
    ok = ((l1 >= b["lam1_min"]) & (l1 <= b["lam1_max"])
          & (l3 >= b["lam3_min"]) & (l3 <= b["lam3_max"]))
    for lk in (l1, l2, l3):
        ok &= (lk >= lo) & (lk <= hi)
    return ok


def _table(mode, in_grid_only, grid=None):
    lam = np.asarray(_RAW_KGF[mode][0], dtype=float)
    P = np.asarray(_RAW_KGF[mode][1], dtype=float) * KGF_PER_CM2_IN_MPA
    if in_grid_only:
        keep = in_model_grid(mode, lam) if grid is None else in_model_grid(mode, lam, grid)
        lam, P = lam[keep], P[keep]
    out = {"stretch": lam, "stress": P, "stress_type": "nominal", "mode": mode,
           "units": "MPa", "source": "Treloar (1944), primary tables (see module docstring)",
           "in_model_grid_only": bool(in_grid_only)}
    if in_grid_only and grid is not None and not _is_legacy_grid(grid):
        out["grid_box"] = grid_box(grid)
    return out


TRELOAR_1944_FULL = {m: _table(m, in_grid_only=False) for m in _RAW_KGF}

TRELOAR_UNIAXIAL = _table("uniaxial", in_grid_only=True)
TRELOAR_PURE_SHEAR = _table("pure_shear", in_grid_only=True)
TRELOAR_EQUIBIAXIAL = _table("equibiaxial", in_grid_only=True)


def treloar_dict(which="primary", grid=None):
    """Mode-keyed dict of tables: 'primary' (in-grid), 'full', or 'legacy_synthetic'.

    ``grid`` (only used by 'primary'): None = the legacy in-grid subsets of
    the fixed MODEL_GRID (13 / 14 / 12 points; the module constants
    TRELOAR_UNIAXIAL, ... themselves). Otherwise the points whose loading
    path lies inside that grid (``in_model_grid(mode, lam, grid)``; any form
    accepted by ``grid_box``, e.g. the database grid as (axis1, axis3,
    mask)); each table then also records its ``grid_box``. The shipped grid
    reproduces the legacy subsets; a grid reaching lambda_3 >= 0.045 keeps all
    17 equibiaxial points.
    """
    if which == "primary":
        if grid is None or grid is MODEL_GRID:
            return {"uniaxial": TRELOAR_UNIAXIAL, "pure_shear": TRELOAR_PURE_SHEAR,
                    "equibiaxial": TRELOAR_EQUIBIAXIAL}
        return {m: _table(m, in_grid_only=True, grid=grid) for m in _RAW_KGF}
    if which == "full":
        return dict(TRELOAR_1944_FULL)
    if which == "legacy_synthetic":
        return {"uniaxial": LEGACY_SYNTHETIC_UNIAXIAL, "pure_shear": LEGACY_SYNTHETIC_PURE_SHEAR,
                "equibiaxial": LEGACY_SYNTHETIC_EQUIBIAXIAL}
    raise ValueError("which must be 'primary', 'full' or 'legacy_synthetic'")


def same_subsets(a, b):
    """True when two mode-keyed table dicts hold the same stretches and stresses."""
    return (set(a) == set(b)
            and all(np.array_equal(a[m]["stretch"], b[m]["stretch"])
                    and np.array_equal(a[m]["stress"], b[m]["stress"]) for m in a))


# ---------------------------------------------------------------------------
# LEGACY SYNTHETIC ARRAYS. Not Treloar's measurements (see module docstring).
# Introduced in commits 2f54252 (2026-04-15) and 8503243 (2026-04-16); kept
# verbatim so that results computed before 2026-09-25 can be reproduced.
# ---------------------------------------------------------------------------
LEGACY_SYNTHETIC_UNIAXIAL = {
    "stretch": np.array([
        1.00, 1.02, 1.04, 1.06, 1.08, 1.10,
        1.12, 1.14, 1.18, 1.24, 1.30,
        1.38, 1.46, 1.54, 1.62, 1.70,
        1.78, 1.86, 1.94, 2.02, 2.18,
        2.42, 2.58, 2.74, 2.90, 3.02,
        3.18, 3.34, 3.50, 3.66, 3.82,
        3.98, 4.14, 4.30, 4.46, 4.62,
    ]),
    "stress": np.array([
        0.00, 0.026, 0.054, 0.080, 0.106, 0.130,
        0.152, 0.172, 0.208, 0.260, 0.302,
        0.348, 0.386, 0.414, 0.436, 0.456,
        0.474, 0.492, 0.510, 0.530, 0.574,
        0.660, 0.736, 0.824, 0.930, 1.026,
        1.178, 1.372, 1.624, 1.940, 2.340,
        2.830, 3.448, 4.200, 5.104, 6.220,
    ]),
    "stress_type": "nominal",
    "mode": "uniaxial",
}

# Pure shear: lambda1 = lam, lambda2 = 1, lambda3 = 1/lam
LEGACY_SYNTHETIC_PURE_SHEAR = {
    "stretch": np.array([
        1.00, 1.04, 1.08, 1.12, 1.18,
        1.24, 1.30, 1.38, 1.46, 1.54,
        1.62, 1.70, 1.78, 1.86, 1.94,
        2.02, 2.18, 2.42, 2.58, 2.74,
        2.90, 3.02, 3.18, 3.34, 3.50,
        3.66, 3.82, 3.98, 4.14, 4.30,
    ]),
    "stress": np.array([
        0.000, 0.059, 0.113, 0.163, 0.228,
        0.285, 0.340, 0.406, 0.459, 0.505,
        0.546, 0.582, 0.616, 0.648, 0.680,
        0.714, 0.786, 0.918, 1.024, 1.142,
        1.280, 1.398, 1.566, 1.764, 1.998,
        2.278, 2.608, 2.996, 3.448, 3.975,
    ]),
    "stress_type": "nominal",
    "mode": "pure_shear",
}

LEGACY_SYNTHETIC_EQUIBIAXIAL = {
    "stretch": np.array([
        1.00, 1.04, 1.08, 1.12, 1.18,
        1.24, 1.30, 1.38, 1.46, 1.54,
        1.62, 1.70, 1.78, 1.86, 1.94,
        2.02, 2.10, 2.18, 2.26, 2.34,
        2.42, 2.50, 2.58, 2.66,
    ]),
    "stress": np.array([
        0.00, 0.074, 0.134, 0.186, 0.244,
        0.294, 0.340, 0.394, 0.436, 0.478,
        0.516, 0.554, 0.590, 0.626, 0.666,
        0.710, 0.764, 0.826, 0.896, 0.984,
        1.088, 1.210, 1.372, 1.570,
    ]),
}
