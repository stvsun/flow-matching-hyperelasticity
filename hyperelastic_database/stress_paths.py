"""
Per-mode analytical nominal stress along canonical loading paths for the
13 Treloar-fitted hyperelastic model families.

For each sample in the Treloar database we precompute P(λ) along the
three canonical loading paths so training-time stress observations are
exact (analytical), not finite-differenced from the stored W grid. This
eliminates the FD-noise coupling between training and inference.

Modes (incompressible, nominal stress per initial area, direction 1):

  uniaxial      λ₁ = λ,  λ₂ = λ₃ = 1/√λ
    I₁ = λ² + 2/λ,  I₂ = 2λ + 1/λ²
    P = 2(λ − 1/λ²) · (∂W/∂I₁ + (1/λ)·∂W/∂I₂)

  pure shear    λ₁ = λ,  λ₂ = 1,  λ₃ = 1/λ
    I₁ = I₂ = λ² + 1 + 1/λ²
    P = 2(λ − 1/λ³) · (∂W/∂I₁ + ∂W/∂I₂)

  equibiaxial   λ₁ = λ₂ = λ,  λ₃ = 1/λ²
    I₁ = 2λ² + 1/λ⁴,  I₂ = λ⁴ + 2/λ²
    P = 2(λ − 1/λ⁵) · (∂W/∂I₁ + λ²·∂W/∂I₂)

For Ogden (native principal-stretch model) the path-parameter finite
difference dW/dλ is used directly:

  P_uni = dW/dλ,   P_ps = dW/dλ,   P_eq = dW/dλ / 2

The factor of 1/2 for equibiaxial accounts for both principal directions
contributing to the energy change rate along the path.
"""
from __future__ import annotations
import copy
import numpy as np


PATH_CONFIGS = {
    # λ caps that built the shipped wide-admit database
    # (treloar_principal_database_wideadmit: --lam_bound_min 0.10
    # --lam_bound_max 5.0, 4022 admissible pixels; see
    # scripts/run_v2_wideadmit_finetune.sh). Treloar's primary 1944 tables
    # (flow_hyperelastic/treloar_data.py, TRELOAR_1944_FULL) reach λ = 7.6
    # (uniaxial), 4.97 (pure shear) and 4.45 (equibiaxial); the in-grid
    # subsets used for conditioning (treloar_data.in_model_grid) reach 4.76,
    # 4.97 and 3.03. (The 4.62 / 4.30 / 2.66 quoted here before 2026-09-25
    # were the ends of the LEGACY_SYNTHETIC_* arrays, not Treloar's data.)
    #
    # The paths are deliberately NOT confined to the admissibility box.
    # The stress tables are analytic P(λ) evaluated per model by
    # compute_stress_paths() — never looked up on the stored W grid — so
    # entries outside the mask are legitimate values of the constitutive
    # response. The box only matters when an observation is placed on the
    # grid at training time with --obs_lambda_mode table (the default of
    # flow_hyperelastic/stress_obs.py; _nearest_admissible_pixel snaps to the
    # nearest admissible pixel). --obs_lambda_mode continuous instead draws λ
    # inside the grid and interpolates these tables (PCHIP with the exact
    # small-strain slope at λ = 1, stress_obs._table_interpolant), so
    # nothing aliases:
    #   * uniaxial / pure shear, λ_max = 6.5: the 13 of 48 entries with
    #     λ_1 ∈ (5.0, 6.5] alias onto the λ_1 = 5.0 boundary column
    #     (λ_2, λ_3 stay inside: 1/√6.5 ≈ 0.39 and 1/6.5 ≈ 0.15);
    #   * equibiaxial, λ_max = 3.0: λ_3 = 1/9 ≈ 0.111 ≥ 0.10, i.e. the
    #     whole path is admissible in the wide-admit box. (It would clip
    #     the historical [0.2, 5] box, whose equibiaxial reach is
    #     λ = 0.2^(-1/2) ≈ 2.24 — hence the old cap of 2.2 below.)
    "uniaxial":    {"lam_min": 1.0, "lam_max": 6.5, "n_pts": 48},
    "pure_shear":  {"lam_min": 1.0, "lam_max": 6.5, "n_pts": 48},
    "equibiaxial": {"lam_min": 1.0, "lam_max": 3.0, "n_pts": 48},
}

# Frozen copy of the caps that were in the committed tree before the
# 2026-09-14 reconciliation (commits ec62880 / 2275425: 4.8 / 4.8 / 2.2).
# They were NEVER used to build the shipped database (Euler's working tree
# already carried 6.5 / 6.5 / 3.0). Kept so the historical property "all
# path points lie inside [0.2, 5]^3" remains testable and so a DB variant
# can be re-curated with these caps (curate_treloar_principal_db.py
# --uni_lam_max 4.8 --ps_lam_max 4.8 --eq_lam_max 2.2).
PATH_CONFIGS_EQ22 = {
    "uniaxial":    {"lam_min": 1.0, "lam_max": 4.8, "n_pts": 48},
    "pure_shear":  {"lam_min": 1.0, "lam_max": 4.8, "n_pts": 48},
    "equibiaxial": {"lam_min": 1.0, "lam_max": 2.2, "n_pts": 48},
}


# ----------------------------------------------------------------------
# Grid-derived caps ('auto', added 2026-09-25)
# ----------------------------------------------------------------------
# The fixed caps above were chosen for the shipped 64x64 grid. A graded or
# extended grid reaches further along some paths (e.g. λ3 ≥ 0.045 puts all
# of Treloar's equibiaxial points, to λ = 4.45, inside the grid, while the
# fixed equibiaxial table stops at 3.0). ``lam_max='auto'`` derives the cap
# from the database grid instead: the largest λ whose path point lies inside
# the grid box AND has every principal stretch inside the admissibility
# bounds (grid_path_lam_max), capped for uniaxial / pure shear by the base
# config's cap (6.5 for PATH_CONFIGS; the equibiaxial path has no such cap,
# its reach is set by the grid alone). The fixed values stay the default, so
# the shipped database recipe is byte-identical.
AUTO = "auto"

# Keys of a grid box (the curation flags of curate_treloar_principal_db.py).
GRID_BOX_KEYS = ("lam1_min", "lam1_max", "lam3_min", "lam3_max",
                 "lam_bound_min", "lam_bound_max")

# (λ1, λ2, λ3) = (λ^a1, λ^a2, λ^a3) along each path (incompressible).
_PATH_EXPONENTS = {"uniaxial":    (1.0, -0.5, -0.5),
                   "pure_shear":  (1.0, 0.0, -1.0),
                   "equibiaxial": (1.0, 1.0, -2.0)}

_AXIS_KEYS = (("axis1", "I1_grid", "lam1_axis"),
              ("axis3", "I2_grid", "lam3_axis"),
              ("mask", "admissibility_mask"))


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


def grid_box(grid):
    """
    Six-number box {lam1_min, lam1_max, lam3_min, lam3_max, lam_bound_min,
    lam_bound_max} of a (λ1, λ3) database grid.

    ``grid`` is either
      * a mapping with the six GRID_BOX_KEYS (continuous: the grid ranges and
        the admissibility bounds, i.e. the curation flags --lam1_min ...
        --lam_bound_max), or
      * the grid itself: axes + admissibility mask, given as a mapping or an
        object with ``axis1`` / ``axis3`` / ``mask`` (e.g.
        flow_hyperelastic/experiment_v2.Grid), a mapping with the database
        keys ``I1_grid`` / ``I2_grid`` / ``admissibility_mask`` (an opened
        hyperelastic_db.npz), or a tuple (axis1, axis3, mask). The box is
        then spanned by the ADMISSIBLE nodes: the λ1 and λ3 ranges of the
        admissible nodes, and the smallest / largest of all three principal
        stretches over them. When the bounds fall on grid lines (shipped
        grid, graded G1 grid) this equals the continuous box; otherwise it is
        the part of it that admissible nodes cover.
    Raises ValueError for anything else or an empty mask.
    """
    if isinstance(grid, (tuple, list)) and len(grid) == 3:
        grid = {"axis1": grid[0], "axis3": grid[1], "mask": grid[2]}
    vals = [_grid_field(grid, (k,)) for k in GRID_BOX_KEYS]
    if all(v is not None for v in vals):
        box = {k: float(v) for k, v in zip(GRID_BOX_KEYS, vals)}
        if not (box["lam1_min"] <= box["lam1_max"] and box["lam3_min"] <= box["lam3_max"]
                and box["lam_bound_min"] <= box["lam_bound_max"]):
            raise ValueError(f"inconsistent grid box {box}")
        return box
    ax1, ax3, mask = (_grid_field(grid, names) for names in _AXIS_KEYS)
    if ax1 is None or ax3 is None or mask is None:
        raise ValueError(
            "grid must give the six keys %s, or axes + mask (axis1/axis3/mask, "
            "I1_grid/I2_grid/admissibility_mask, or a tuple)" % (GRID_BOX_KEYS,))
    ax1 = np.asarray(ax1, dtype=np.float64)
    ax3 = np.asarray(ax3, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(ax1), len(ax3)):
        raise ValueError(f"mask shape {mask.shape} != axes ({len(ax1)}, {len(ax3)})")
    if not mask.any():
        raise ValueError("grid has no admissible node")
    L1, L3 = np.meshgrid(ax1, ax3, indexing="ij")
    l1, l3 = L1[mask], L3[mask]
    l2 = 1.0 / (l1 * l3)
    return {"lam1_min": float(l1.min()), "lam1_max": float(l1.max()),
            "lam3_min": float(l3.min()), "lam3_max": float(l3.max()),
            "lam_bound_min": float(min(l1.min(), l2.min(), l3.min())),
            "lam_bound_max": float(max(l1.max(), l2.max(), l3.max()))}


def grid_path_lam_max(mode, grid):
    """
    Largest λ ≥ 1 up to which the ``mode`` loading path stays in the grid:
    λ1 ∈ [lam1_min, lam1_max], λ3 ∈ [lam3_min, lam3_max] and every principal
    stretch in [lam_bound_min, lam_bound_max] (``grid``: see grid_box).
    Along each path the stretches are powers of λ, so the reach is the
    closed-form minimum over the binding bounds; e.g. equibiaxial on the
    shipped grid: λ3 = λ^-2 ≥ 0.10 → 0.1^-0.5 = 3.1623. Raises ValueError
    when the undeformed state (1, 1, 1) is outside the grid.
    """
    if mode not in _PATH_EXPONENTS:
        raise ValueError(f"Unknown mode: {mode}")
    b = grid_box(grid)
    lo_b, hi_b = b["lam_bound_min"], b["lam_bound_max"]
    lo = (max(b["lam1_min"], lo_b), lo_b, max(b["lam3_min"], lo_b))
    hi = (min(b["lam1_max"], hi_b), hi_b, min(b["lam3_max"], hi_b))
    if not all(l <= 1.0 <= h for l, h in zip(lo, hi)):
        raise ValueError(f"the undeformed state lies outside the grid box {b}")
    reach = np.inf
    for a, l, h in zip(_PATH_EXPONENTS[mode], lo, hi):
        if a > 0:
            reach = min(reach, h ** (1.0 / a))
        elif a < 0:
            reach = min(reach, l ** (1.0 / a))
    return float(reach)


def parse_lam_max(text):
    """argparse ``type`` of the --*_lam_max flags: a number or 'auto'."""
    if str(text).strip().lower() == AUTO:
        return AUTO
    return float(text)


def path_configs_with(uni_lam_max=None, ps_lam_max=None, eq_lam_max=None,
                      base=PATH_CONFIGS, grid=None):
    """
    Deep copy of ``base`` (default: PATH_CONFIGS) with the per-mode
    ``lam_max`` caps overridden. ``None`` keeps the base value; the module
    constants are never mutated. Raises ValueError for a non-finite cap or
    one that is not above the mode's ``lam_min``.

    A cap may be ``'auto'``: derived from ``grid`` (required then; see
    grid_box for the accepted forms) as grid_path_lam_max(mode, grid),
    capped for uniaxial / pure shear by ``base``'s cap of that mode. An
    'auto' mode records ``"lam_max_source": "auto"`` in its config (the
    other modes' configs, and every config without 'auto', are unchanged).
    Example: the shipped grid gives 5.0 / 5.0 / 3.1623; λ1 ∈ [0.5, 5.25],
    λ3 ∈ [0.045, 2] with bounds [0.045, 5.25] gives 5.25 / 5.25 / 4.714.
    """
    cfg = copy.deepcopy(base)
    overrides = (("uniaxial", uni_lam_max),
                 ("pure_shear", ps_lam_max),
                 ("equibiaxial", eq_lam_max))
    for mode, cap in overrides:
        if cap is None:
            continue
        auto = isinstance(cap, str) and cap.strip().lower() == AUTO
        if auto:
            if grid is None:
                raise ValueError(f"{mode}: lam_max='auto' needs the database grid")
            reach = grid_path_lam_max(mode, grid)
            cap = reach if mode == "equibiaxial" else min(reach, float(base[mode]["lam_max"]))
        cap = float(cap)
        lam_min = float(cfg[mode]["lam_min"])
        if not np.isfinite(cap) or cap <= lam_min:
            raise ValueError(
                f"{mode}: lam_max must be finite and > lam_min={lam_min}, "
                f"got {cap}")
        cfg[mode]["lam_max"] = cap
        if auto:
            cfg[mode]["lam_max_source"] = AUTO
    return cfg


def path_lambdas(mode, path_configs=PATH_CONFIGS):
    """Return the λ samples for a given loading mode."""
    cfg = path_configs[mode]
    return np.linspace(cfg["lam_min"], cfg["lam_max"], cfg["n_pts"])


def mode_invariants(mode, lams):
    """(I1, I2) arrays along a loading path."""
    lams = np.asarray(lams, dtype=np.float64)
    if mode == "uniaxial":
        I1 = lams**2 + 2.0 / lams
        I2 = 2.0 * lams + 1.0 / lams**2
    elif mode == "pure_shear":
        I1 = lams**2 + 1.0 + 1.0 / lams**2
        I2 = I1.copy()
    elif mode == "equibiaxial":
        I1 = 2.0 * lams**2 + 1.0 / lams**4
        I2 = lams**4 + 2.0 / lams**2
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return I1, I2


def mode_principal_stretches(mode, lams):
    """(λ1, λ2, λ3) arrays along a loading path (incompressible)."""
    lams = np.asarray(lams, dtype=np.float64)
    if mode == "uniaxial":
        l1 = lams
        l2 = 1.0 / np.sqrt(lams)
        l3 = 1.0 / np.sqrt(lams)
    elif mode == "pure_shear":
        l1 = lams
        l2 = np.ones_like(lams)
        l3 = 1.0 / lams
    elif mode == "equibiaxial":
        l1 = lams
        l2 = lams
        l3 = 1.0 / lams**2
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return l1, l2, l3


def _analytic_invariant_stress(model, mode, lams):
    """
    Nominal stress via invariant-representation chain-rule formulas.

    Valid for any model that exposes ``dW_dI1(I1, I2)`` and
    ``dW_dI2(I1, I2)``. All 13 Treloar-fitted classes inherit FD
    fallbacks from the base class and most override with analytical
    forms.
    """
    I1, I2 = mode_invariants(mode, lams)
    # Evaluate vectorised when the model supports array input; fall back
    # to a per-point loop for safety.
    try:
        dW1 = np.asarray(model.dW_dI1(I1, I2), dtype=np.float64)
        dW2 = np.asarray(model.dW_dI2(I1, I2), dtype=np.float64)
        if dW1.shape != I1.shape or dW2.shape != I1.shape:
            raise TypeError("shape mismatch")
    except Exception:
        dW1 = np.empty_like(I1)
        dW2 = np.empty_like(I1)
        for k in range(len(I1)):
            dW1[k] = float(model.dW_dI1(float(I1[k]), float(I2[k])))
            dW2[k] = float(model.dW_dI2(float(I1[k]), float(I2[k])))

    if mode == "uniaxial":
        factor = 2.0 * (lams - 1.0 / lams**2)
        weight = 1.0 / lams
    elif mode == "pure_shear":
        factor = 2.0 * (lams - 1.0 / lams**3)
        weight = np.ones_like(lams)
    elif mode == "equibiaxial":
        factor = 2.0 * (lams - 1.0 / lams**5)
        weight = lams**2
    return factor * (dW1 + weight * dW2)


def _ogden_principal_stress(model, mode, lams):
    """
    Nominal stress for Ogden via central FD of W along the path parameter.

    Ogden is natively defined in principal stretches, so invariant-form
    evaluation would require a cubic solve per point. FD on the
    principal-stretch form is exact up to O(h²) with h=1e-6.

    Factor:  uniaxial→1,  pure_shear→1,  equibiaxial→1/2
    (equibiaxial factor of 1/2 because both principal directions
     contribute to the energy change rate along the path.)
    """
    h = 1e-6
    factor = 0.5 if mode == "equibiaxial" else 1.0

    def W_ogden_at(lam):
        l1, l2, l3 = mode_principal_stretches(mode, np.array([lam]))
        w = 0.0
        for mu_k, alpha_k in zip(model.mu_list, model.alpha_list):
            w += (mu_k / alpha_k) * (
                l1[0]**alpha_k + l2[0]**alpha_k + l3[0]**alpha_k - 3.0
            )
        return w

    lams = np.asarray(lams, dtype=np.float64)
    P = np.empty_like(lams)
    for k, lam in enumerate(lams):
        P[k] = (W_ogden_at(lam + h) - W_ogden_at(lam - h)) / (2.0 * h)
    return factor * P


def compute_stress_paths(model, mu0, path_configs=PATH_CONFIGS):
    """
    Compute P(λ)/μ₀ along all three canonical loading paths for the
    given hyperelastic model.

    Returns:
        dict with keys 'uniaxial', 'pure_shear', 'equibiaxial'. Each
        value is a dict with keys 'lams' (n_pts,) and 'P_normalized'
        (n_pts,), both float64.
    """
    # Lazy import to keep stress_paths import-safe for V&V tests that
    # don't need the Ogden class.
    from curate_treloar_db import Ogden

    result = {}
    for mode, _ in path_configs.items():
        lams = path_lambdas(mode, path_configs)
        if isinstance(model, Ogden):
            P = _ogden_principal_stress(model, mode, lams)
        else:
            P = _analytic_invariant_stress(model, mode, lams)
        result[mode] = {
            "lams": lams,
            "P_normalized": P / float(mu0),
        }
    return result


# ======================================================================
# V&V helpers — compare analytical stress against FD on a brute-force
# evaluation of the model's own W. If these agree, the stress formulas
# are internally consistent.
# ======================================================================

def fd_path_stress_reference(model, mode, lams, h=1e-5):
    """
    Finite-difference reference stress computed directly from the model's
    W evaluated along the loading path.

    For the 12 invariant-form models, evaluate model.W(I1(λ), I2(λ)) via
    central FD on λ. This is independent of the analytical ∂W/∂I* path
    and so serves as an independent oracle.

    For Ogden the invariant-form W() in curate_treloar_db.py used the
    cubic roots (which are λ²) as if they were λ; this is fixed since
    2026-09-25 (Ogden(convention='stretch'), the default; 'legacy' keeps
    the old evaluation). The reference still evaluates Ogden natively in
    principal stretches (as curate_treloar_principal_db.
    evaluate_model_on_principal_grid does): the uniaxial and equibiaxial
    paths have a double eigenvalue, i.e. they lie on the boundary of the
    (I1, I2) domain, where a central difference of W(I1, I2) is not
    defined. The step h=1e-4 differs from the in-code h=1e-6 so the
    resulting agreement is non-trivial.

    Returns P (not normalised by μ₀).
    """
    # Path-differentiation factor: 1 for uniaxial / pure-shear,
    # 1/2 for equibiaxial (both principal directions contribute to dW/dλ).
    factor = 0.5 if mode == "equibiaxial" else 1.0
    lams = np.asarray(lams, dtype=np.float64)
    P = np.empty_like(lams)

    from curate_treloar_db import Ogden  # lazy import
    if isinstance(model, Ogden):
        # Independent principal-stretch FD with a different h from the
        # in-code stress_paths._ogden_principal_stress.
        h_ogden = 1e-4
        def _W_native(lam):
            l1, l2, l3 = mode_principal_stretches(mode, np.array([lam]))
            w = 0.0
            for mu_k, alpha_k in zip(model.mu_list, model.alpha_list):
                w += (mu_k / alpha_k) * (
                    l1[0]**alpha_k + l2[0]**alpha_k + l3[0]**alpha_k - 3.0
                )
            return w
        for k, lam in enumerate(lams):
            P[k] = (_W_native(lam + h_ogden) - _W_native(lam - h_ogden)) / (2.0 * h_ogden)
        return factor * P

    for k, lam in enumerate(lams):
        I1p, I2p = mode_invariants(mode, np.array([lam + h]))
        I1m, I2m = mode_invariants(mode, np.array([lam - h]))
        # atleast_1d to handle both scalar (Ogden) and array return paths.
        Wp = float(np.atleast_1d(model.W(I1p, I2p))[0])
        Wm = float(np.atleast_1d(model.W(I1m, I2m))[0])
        P[k] = (Wp - Wm) / (2.0 * h)
    return factor * P
