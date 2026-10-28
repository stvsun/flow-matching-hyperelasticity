"""
Treloar Database Curation — Principal Stretch Representation
=============================================================
Same 13 Treloar-fitted model families as curate_treloar_db.py, but evaluated
on a (lambda1, lambda3) grid instead of (I1, I2).

Incompressibility: lambda2 = 1 / (lambda1 * lambda3)

The output npz uses the SAME keys as the invariant database so the training
pipeline works unchanged. The U-Net just sees a 64x64 grid — it doesn't know
whether the axes represent invariants or principal stretches.

Usage:
  python curate_treloar_principal_db.py --output_dir ./treloar_principal_database --n_per_model 200

Database of the canonical model (grid G3; flow_hyperelastic_v2/CANONICAL_MODEL.json
records the command, the sha256 and the grid signature):
  python curate_treloar_principal_db.py --output_dir <dir> --n_per_model 200 --N 64
      --lock_oversample 1 --seed 2026 --axis_l1_file grid_axes/G3_X14_lambda1.npy
      --axis_l3_file grid_axes/G3_X14_lambda3.npy --lam_bound_min 0.09
      --lam_bound_max 5.25 --eq_lam_max auto

Shipped wide-admit database of the submitted version (every pre-existing npz
key must stay byte-identical when this is re-run; check with
compare_db_variants.py):
  python curate_treloar_principal_db.py --output_dir ./treloar_principal_database_wideadmit
      --n_per_model 200 --N 64 --spacing linear --lam1_min 0.5 --lam1_max 5.0
      --lam3_min 0.1 --lam3_max 2.0 --lam_bound_min 0.10 --lam_bound_max 5.0
      --lock_oversample 1 --seed 2026

Stress-table lambda caps default to stress_paths.PATH_CONFIGS (6.5 / 6.5 / 3.0)
and can be overridden per mode with --uni_lam_max / --ps_lam_max / --eq_lam_max.
The caps in force are stored in the npz (key ``path_configs_json``) and in
metadata.json (``path_configs``), together with the full command line,
rejection counts, git commit, library versions and a UTC timestamp.
--dump_rejections PATH writes one {index, family_id, family, params, reason}
record per rejected model.

Per-axis spacing (2026-09-25): --spacing_l1 / --spacing_l3 {linear, log}
(default None = --spacing) build each axis with the expression of the
single-spacing grid, e.g. the graded grid G1:
  --spacing_l1 linear --spacing_l3 log --lam1_min 0.5 --lam1_max 5.25
  --lam3_min 0.09 --lam3_max 2.0 --lam_bound_min 0.09 --lam_bound_max 5.25
With a per-axis spacing the axis end nodes are pinned to the requested range
(--axis_ends exact, the default then; --axis_ends legacy = the plain
exp(linspace(log)) of --spacing log, whose first node is 0.08999999999999998
on Euler and 0.09000000000000001 on the laptop, so G1's first lambda3 column
was inadmissible on one machine only: 3787 vs 3829 pixels).
metadata.json records 'spacing' ('linear', 'log' or 'mixed'; the former
detection labelled a mixed grid 'linear'), 'spacing_per_axis'
{'lambda1', 'lambda3'}, both axes ('lambda1_axis' / 'lambda3_axis'), the
'admissibility_bounds', 'axis_ends' and the 'grid_signature'
(flow_hyperelastic/flow_utils.grid_signature: sha256 of the float64 axes, the
mask and the representation). The npz is unchanged: with the default
arguments every array and key is byte-identical to the previous recipe.

Axes from files (2026-09-26): --axis_l1_file / --axis_l3_file PATH.npy read
an axis as data (1-D, real floating point, finite, positive, strictly
increasing, --N nodes; used exactly as stored, cast to float64), for grids
that no linear / log expression gives, e.g. the graded grid G3 (the
commensurate log lattice 'X14' of the 2026-09-26 grid design, stored in
grid_axes/):
  --axis_l1_file grid_axes/G3_X14_lambda1.npy
  --axis_l3_file grid_axes/G3_X14_lambda3.npy
  --lam_bound_min 0.09 --lam_bound_max 5.25 --eq_lam_max auto
The axis range is the file's first / last node; an explicit --lam1_min ...
--lam3_max that differs from it is an error, as is --spacing_l1 /
--spacing_l3 on a file axis. metadata.json then records the spacing 'file'
for that axis and an 'axis_files' entry per file axis (absolute path, sha256
of the file, sha256 of the float64 little-endian axis bytes that
grid_signature hashes, the node count, the range and the detected spacing);
the grid signature covers the axes as for every grid. Without these options
nothing changes (the range flags still default to 0.5 / 5.0 / 0.1 / 2.0, and
metadata.json has no 'axis_files' key).

Opt-in additions (2026-09-25; the default 13-family database is unchanged --
none of its families reaches the new code paths):
  --extra_families ogden3_generic   append a three-term Ogden family drawn
      from a generic box that is NOT centred on Treloar's own Ogden fit
      (EXTRA_FAMILIES). Ogden samples are evaluated natively in principal
      stretches and their stability check uses Ogden.nominal_stress;
      --ogden_convention legacy restores the old path, which rejected every
      Ogden sample ('non-finite at lam=1.001').
      Rows of an extra family are always held to two further filters
      (they are new families, so this is their only behaviour): the strict
      table monotonicity of --strict_stability, and an energy cap,
      --extra_w_max_over_mu0 (default 'auto' = the largest W/mu0 of the
      accepted default-family rows, so a checkpoint's normalisation still
      covers the extended database; 'none' disables it).
  --dedup   drop the Haines-Wilson samples that are Isihara models
      (C11 = C02 = 0 in every default draw) and keep at most
      --dedup_max_copies rows of any normalised surface that repeats within a
      family (the 200 Neo-Hookean rows are one surface W/mu0 = (I1 - 3)/2).
  --strict_stability   also reject every sample whose stored nominal-stress
      table decreases anywhere, in any mode, over the whole table (to lambda
      6.5 / 6.5 / 3.0). The default filter only checks uniaxial tension to
      lambda = 5 and tolerates drops below 1 % per step, so 23 of the 200
      shipped Yeoh rows soften in uniaxial tension before lambda = 5 and 83
      before 6.5 (2026-09-25 review); those decreasing entries are placed on
      the grid at training time. Off by default (byte-identical database).
metadata.json carries a ``curation_options`` record (with the per-family
rejection counts) only when one of these opt-in options is used.
"""

import numpy as np
import scipy
import json, os, argparse, time
import sys, shlex, subprocess, datetime

# Import all model classes from the invariant curation script. (The unused
# module-level ``from scipy.stats.qmc import LatinHypercube`` was dropped;
# sample_lhs imports it when it samples, so this module now imports with
# scipy < 1.7 as well.)
from curate_treloar_db import (
    NeoHookean, MooneyRivlin, Yeoh, Gent, ArrudaBoyce,
    GentThomas, Carroll, Isihara, HainesWilson, HartSmith,
    Alexander, PucciSaccomandi, LopezPamies, Ogden,
    sample_lhs, perturb_log, perturb_lin,
    OGDEN_CONVENTIONS, check_monotone_path_stress,
)
from stress_paths import (compute_stress_paths, PATH_CONFIGS, path_lambdas,
                          path_configs_with)


# ============================================================
# 1. GRID IN (lambda1, lambda3) SPACE
# ============================================================

SPACINGS = ("linear", "log")
AXIS_ENDS = ("legacy", "exact")


def _axis(spacing, lam_range, N, exact_ends=False):
    """One grid axis: np.linspace (linear) or exp(np.linspace(log)) (log);
    exactly the expressions of the single-spacing grid. ``exact_ends`` sets
    the first / last node to the requested end values: a no-op for linear
    axes (np.linspace returns both ends exactly), but exp(log(0.09)) is
    0.08999999999999998 with the libm of Euler (numpy 1.24.4) and
    0.09000000000000001 on the development laptop (numpy 1.21.6), so a log
    axis starting at the admissibility bound loses or keeps its whole first
    column depending on the machine (graded grid G1: 3787 vs 3829 admissible
    pixels, measured 2026-09-25)."""
    if spacing == "log":
        axis = np.exp(np.linspace(np.log(lam_range[0]), np.log(lam_range[1]), N))
    elif spacing == "linear":
        axis = np.linspace(lam_range[0], lam_range[1], N)
    else:
        raise ValueError(f"Unknown spacing: {spacing!r}")
    if exact_ends and N > 1:
        axis[0], axis[-1] = float(lam_range[0]), float(lam_range[1])
    return axis


# Spacing label (metadata.json) of an axis read from a file.
AXIS_FILE_SPACING = "file"
# Default ranges of the computed axes (the --lam1_min ... --lam3_max defaults).
DEFAULT_LAM_RANGES = {"lam1_min": 0.5, "lam1_max": 5.0, "lam3_min": 0.1, "lam3_max": 2.0}


def axis_array_sha256(axis):
    """sha256 of the float64 little-endian bytes of an axis: exactly the bytes
    flow_utils.grid_signature hashes for it."""
    import hashlib
    a = np.ascontiguousarray(np.asarray(axis, dtype=np.float64).ravel(), dtype="<f8")
    return hashlib.sha256(a.tobytes()).hexdigest()


def load_axis_file(path, N=None, name="axis"):
    """(axis, record): a grid axis read from a .npy file (--axis_l1_file /
    --axis_l3_file, added 2026-09-26). The array must be 1-D, real floating
    point, finite, positive and strictly increasing, with ``N`` nodes when N
    is given; it is used exactly as stored (cast to float64, which is exact
    for float16 / float32 / float64). ``record`` (metadata.json 'axis_files')
    holds the absolute path, the sha256 of the file bytes, the sha256 of the
    float64 axis bytes (axis_array_sha256), the dtype, the node count, the
    first / last node and the detected spacing. Raises ValueError for
    anything else (object arrays are never unpickled)."""
    import hashlib
    path = os.path.abspath(str(path))
    with open(path, "rb") as f:
        raw = f.read()
    try:
        arr = np.load(path, allow_pickle=False)
    except ValueError as exc:
        raise ValueError(f"{name}: {path} is not a plain .npy array ({exc})")
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name}: {path} holds {type(arr).__name__}, not one .npy array")
    if arr.ndim != 1:
        raise ValueError(f"{name}: {path} has shape {arr.shape}; an axis must be 1-D")
    if arr.dtype.kind != "f":
        raise ValueError(f"{name}: {path} has dtype {arr.dtype}; an axis must be real floating point")
    a = arr.astype(np.float64)
    if a.size < 2:
        raise ValueError(f"{name}: {path} has {a.size} node(s)")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name}: {path} has non-finite nodes")
    if np.any(a <= 0.0):
        raise ValueError(f"{name}: {path} has non-positive stretches")
    if np.any(np.diff(a) <= 0.0):
        raise ValueError(f"{name}: {path} is not strictly increasing")
    if N is not None and a.size != int(N):
        raise ValueError(f"{name}: {path} has {a.size} nodes but the grid is --N {int(N)}")
    record = {"path": path,
              "sha256": hashlib.sha256(raw).hexdigest(),
              "array_sha256": axis_array_sha256(a),
              "dtype": str(arr.dtype),
              "n": int(a.size),
              "range": [float(a[0]), float(a[-1])],
              "detected_spacing": detect_axis_spacing(a)}
    return a, record


def resolve_axis_ends(axis_ends=None, spacing_l1=None, spacing_l3=None, axis_file=False):
    """'legacy' or 'exact'. None = 'exact' when a per-axis spacing or an axis
    file is given (new options, no legacy grid to reproduce), else 'legacy'
    (every pre-existing command line, including --spacing log, bit for bit).
    The value only affects computed axes; an axis read from a file is used
    as stored."""
    if axis_ends is None:
        return "exact" if (spacing_l1 is not None or spacing_l3 is not None or axis_file) else "legacy"
    if axis_ends not in AXIS_ENDS:
        raise ValueError(f"Unknown axis_ends: {axis_ends!r}")
    return axis_ends


def resolve_axis_spacings(spacing="linear", spacing_l1=None, spacing_l3=None):
    """(lambda1 spacing, lambda3 spacing): a per-axis value when given, else
    the common ``spacing`` (the pre-2026-09-25 behaviour)."""
    s1 = spacing if spacing_l1 is None else spacing_l1
    s3 = spacing if spacing_l3 is None else spacing_l3
    for s in (s1, s3):
        if s not in SPACINGS:
            raise ValueError(f"Unknown spacing: {s!r}")
    return s1, s3


def build_principal_grid(
    N=64,
    lam1_range=(0.5, 5.0),
    lam3_range=(0.1, 2.0),
    spacing="linear",
    lam_bounds=(0.2, 5.0),
    spacing_l1=None,
    spacing_l3=None,
    axis_ends=None,
    axis_l1=None,
    axis_l3=None,
):
    """
    Build a (lambda1, lambda3) grid and admissibility mask.

    Defaults reproduce the shipped v2 grid exactly (uniform spacing,
    lam1 ∈ [0.5, 5.0], lam3 ∈ [0.1, 2.0], admissibility lam_k ∈ [0.2, 5.0]).

    Non-default options (opt in via explicit kwargs):

      spacing='log' — uniform in ε = log λ. Pixel density concentrates
      near the data-rich λ ≈ 1 region and provides very fine resolution
      in the compressed regime (useful for equibiaxial λ_3 ≈ 0.14).

      spacing_l1 / spacing_l3 ('linear' / 'log'; default None = ``spacing``)
      — per-axis spacing, e.g. the graded grid G1 (linear λ1, log λ3).
      Each axis is built with the expression of the single-spacing grid.

      axis_ends ('legacy' / 'exact'; default None = 'exact' when
      spacing_l1 or spacing_l3 is given, else 'legacy') — 'exact' pins the
      first / last node of every axis to the requested range (a no-op for
      linear axes; see _axis for why log axes need it). With
      axis_ends='legacy', spacing_l1 = spacing_l3 = s equals spacing = s bit
      for bit.

      lam_bounds=(lo, hi) — tighter/looser admissibility. Every
      principal stretch λ_k must satisfy lo ≤ λ_k ≤ hi. Picking a
      symmetric bound in log (e.g. lo = 0.09, hi = 1/0.09 ≈ 11.11)
      accepts Treloar's equibiaxial tail at λ_3 = 0.141 that the
      default 0.2 threshold clips out.

      axis_l1 / axis_l3 (1-D arrays, default None; added 2026-09-26) —
      the λ1 / λ3 axis given as data (e.g. load_axis_file of
      --axis_l1_file): used as stored (float64 copy), N nodes, positive
      and strictly increasing; that axis ignores lam1_range / lam3_range,
      spacing and axis_ends, and giving spacing_l1 / spacing_l3 with it is
      an error. The mask is the same expression on the given axes.
    """
    given = {"lambda1": axis_l1, "lambda3": axis_l3}
    for name, per_axis in (("lambda1", spacing_l1), ("lambda3", spacing_l3)):
        if given[name] is not None and per_axis is not None:
            raise ValueError(f"{name}: an axis array and a per-axis spacing are exclusive")
    s1, s3 = resolve_axis_spacings(spacing, spacing_l1, spacing_l3)
    exact = resolve_axis_ends(axis_ends, spacing_l1, spacing_l3,
                              axis_file=(axis_l1 is not None or axis_l3 is not None)) == "exact"
    axes = {}
    for name, s, rng in (("lambda1", s1, lam1_range), ("lambda3", s3, lam3_range)):
        if given[name] is None:
            axes[name] = _axis(s, rng, N, exact_ends=exact)
            continue
        a = np.array(given[name], dtype=np.float64).ravel()
        if a.size != N or not np.all(np.isfinite(a)) or np.any(a <= 0.0) or np.any(np.diff(a) <= 0.0):
            raise ValueError(f"{name}: an axis array must have N={N} finite, positive, strictly "
                             f"increasing nodes (got {a.size} nodes)")
        axes[name] = a
    lambda1_grid, lambda3_grid = axes["lambda1"], axes["lambda3"]
    if axis_l1 is not None:
        s1, lam1_range = AXIS_FILE_SPACING, (float(lambda1_grid[0]), float(lambda1_grid[-1]))
    if axis_l3 is not None:
        s3, lam3_range = AXIS_FILE_SPACING, (float(lambda3_grid[0]), float(lambda3_grid[-1]))
    L1, L3 = np.meshgrid(lambda1_grid, lambda3_grid, indexing='ij')

    L2 = 1.0 / (L1 * L3)
    lo, hi = float(lam_bounds[0]), float(lam_bounds[1])
    mask = (
        (L1 >= lo) & (L1 <= hi) &
        (L3 >= lo) & (L3 <= hi) &
        (L2 >= lo) & (L2 <= hi)
    )

    label = s1 if s1 == s3 else f"lambda1 {s1} / lambda3 {s3}"
    print(f"Grid: {N}x{N} = {N*N} points ({label} spacing)")
    print(f"  lambda1 in [{lam1_range[0]}, {lam1_range[1]}]")
    print(f"  lambda3 in [{lam3_range[0]}, {lam3_range[1]}]")
    print(f"  admissibility lambda_k in [{lo:.3f}, {hi:.3f}]")
    for name, ax, rng in (("lambda1", lambda1_grid, lam1_range), ("lambda3", lambda3_grid, lam3_range)):
        if ax[0] != float(rng[0]) or ax[-1] != float(rng[1]):
            print(f"  [note] {name} axis ends {ax[0]!r} / {ax[-1]!r} differ from the requested "
                  f"{float(rng[0])!r} / {float(rng[1])!r} (legacy log axis; --axis_ends exact pins them)")
    print(f"  Admissible: {mask.sum()} points ({100*mask.sum()/N/N:.1f}%)")
    return lambda1_grid, lambda3_grid, L1, L3, mask


def principal_to_invariants_grid(L1, L3):
    """Compute (I1, I2) arrays from (lambda1, lambda3) arrays (incompressible)."""
    L2 = 1.0 / (L1 * L3)
    I1 = L1**2 + L2**2 + L3**2
    I2 = (L1 * L2)**2 + (L2 * L3)**2 + (L3 * L1)**2
    return I1, I2


# ============================================================
# 2. MODEL EVALUATION ON PRINCIPAL GRID
# ============================================================

def evaluate_model_on_principal_grid(model, L1_flat, L3_flat):
    """
    Evaluate W(I1, I2) on the principal-stretch grid.

    Converts (lambda1, lambda3) → (I1, I2), then queries the model's W.
    For Ogden-type models, uses native principal-stretch formula.
    """
    L2_flat = 1.0 / (L1_flat * L3_flat)

    if isinstance(model, Ogden):
        # Native principal-stretch evaluation (avoids cubic root-finding)
        W_out = np.zeros_like(L1_flat)
        for k in range(len(L1_flat)):
            l1, l2, l3 = float(L1_flat[k]), float(L2_flat[k]), float(L3_flat[k])
            if abs(l1 - 1.0) < 1e-10 and abs(l3 - 1.0) < 1e-10:
                W_out[k] = 0.0
                continue
            w = 0.0
            for mu_k, alpha_k in zip(model.mu_list, model.alpha_list):
                w += mu_k / alpha_k * (l1**alpha_k + l2**alpha_k + l3**alpha_k - 3.0)
            W_out[k] = w
        return W_out

    # All other models: evaluate through W(I1, I2)
    I1_flat = L1_flat**2 + L2_flat**2 + L3_flat**2
    I2_flat = (L1_flat * L2_flat)**2 + (L2_flat * L3_flat)**2 + (L3_flat * L1_flat)**2
    return model.W(I1_flat, I2_flat)


# ============================================================
# 3. STABILITY CHECK (uniaxial monotonicity, in principal space)
# ============================================================

def check_uniaxial_monotonicity_principal(model, lam_max=5.0, n_pts=50):
    """Check that nominal stress is monotonic along uniaxial path.

    Principal-stretch-native families (``model.principal_native``: Ogden with
    the default convention) are differentiated in principal stretches
    (``model.nominal_stress``), with the same criterion. Every other model,
    and Ogden with convention='legacy', goes through dW/dI1, dW/dI2 exactly
    as before; for Ogden that path finite-differences W(I1, I2) across the
    double-root boundary of the invariant domain and rejected every sample.
    None of the 13 default families is principal-native.
    """
    lams = np.linspace(1.001, lam_max, n_pts)
    if getattr(model, "principal_native", False):
        return check_monotone_path_stress(lams, model.nominal_stress("uniaxial", lams))
    P_prev = 0.0
    for lam in lams:
        l1, l3 = lam, 1.0 / np.sqrt(lam)
        l2 = 1.0 / (l1 * l3)
        I1 = l1**2 + l2**2 + l3**2
        I2 = (l1*l2)**2 + (l2*l3)**2 + (l3*l1)**2
        try:
            dW1 = model.dW_dI1(I1, I2)
            dW2 = model.dW_dI2(I1, I2)
        except Exception:
            return False, "derivative eval failed"
        if not (np.isfinite(dW1) and np.isfinite(dW2)):
            return False, f"non-finite at lam={lam:.3f}"
        P = 2.0 * (lam - 1.0 / lam**2) * (dW1 + dW2 / lam)
        if P < P_prev - 0.01 * abs(P_prev + 1e-10) and lam > 1.1:
            return False, f"non-monotonic at lam={lam:.3f}"
        P_prev = P
    return True, "OK"


def run_all_stability_checks(model):
    ok, reason = check_uniaxial_monotonicity_principal(model)
    if not ok:
        return False, reason
    return True, "All checks passed"


# ============================================================
# 4. PARAMETER SAMPLING (Treloar-centered, same as invariant version)
# ============================================================

def _log_uniform(lo, hi, u):
    """Log-uniform value on [lo, hi] for u in [0, 1]."""
    return lo * (hi / lo) ** u


def _uniform(lo, hi, u):
    """Uniform value on [lo, hi] for u in [0, 1]."""
    return lo + (hi - lo) * u


# Opt-in families (--extra_families), appended AFTER the 13 default ones so
# that family ids 0-12, their LHS seeds (seed + 100 * fid) and every default
# row stay unchanged. Each entry: key -> (family name, LHS dimension,
# builder(u, ogden_convention)).
#
#   ogden3_generic: three-term Ogden box that is not centred on Treloar's own
#   Ogden (1972) fit (mu = 0.618 / 0.00118 / -0.00981 MPa, alpha = 1.3 / 5 / -2):
#     mu1 ~ logU[0.1, 1.0] MPa,   alpha1 ~ U[0.5, 2.0]
#     mu2 ~ logU[1e-4, 1e-2] MPa, alpha2 ~ U[3, 7]
#     mu3 = -logU[1e-3, 5e-2] MPa, alpha3 ~ U[-3, -1]
#   Every draw has mu_k alpha_k > 0, i.e. a positive initial shear modulus
#   and Baker-Ericksen inequalities that hold term by term. That does NOT
#   make the nominal stress monotone in tension: with alpha1 < 1 a draw can
#   reach a limit point (e.g. mu = 0.608 / 1.05e-4 / -6.29e-3, alpha =
#   0.501 / 3.007 / -2.263 peaks in uniaxial tension at lambda = 3.51 with a
#   2.7 % drop, which the default 1 %-per-step uniaxial filter passes; about
#   0.5 % of uniform box draws soften somewhere on the stored paths). Extra
#   families are therefore always filtered with check_monotone_tables (all
#   three stored tables, whole lambda range) and the energy cap
#   (--extra_w_max_over_mu0; alpha2 up to 7 gives W/mu0 up to ~525 at the
#   lambda1 = 5 edge of the wide-admit grid, against at most ~119 for the
#   default families).
EXTRA_FAMILIES = {
    "ogden3_generic": ("Ogden-3-generic", 6, lambda u, conv: Ogden(
        [_log_uniform(0.1, 1.0, u[0]), _log_uniform(1e-4, 1e-2, u[1]),
         -_log_uniform(1e-3, 5e-2, u[2])],
        [_uniform(0.5, 2.0, u[3]), _uniform(3.0, 7.0, u[4]),
         _uniform(-3.0, -1.0, u[5])],
        convention=conv)),
}


def generate_treloar_models(n_per=200, seed=42, lock_oversample=1,
                            extra_families=None, ogden_convention="stretch"):
    """
    Generate hyperelastic model samples for every Treloar-fit family.

    ``lock_oversample`` is a multiplier (≥ 1) applied to the locking
    families — Gent, Arruda-Boyce, Pucci-Saccomandi — so they get more
    samples than the non-locking ones. Motivation: Treloar's natural
    rubber exhibits finite-chain locking, so the network's posterior
    benefits from a prior that weights locking behaviour more heavily
    at the tail. ``lock_oversample=1`` reproduces the previous equal-
    weight distribution across all 13 families.

    ``extra_families`` (default None = the 13 families only, unchanged):
    keys of EXTRA_FAMILIES appended as family ids 13, 14, ...
    ``ogden_convention`` is passed to the Ogden instances of those families
    ('legacy' reproduces the old Ogden handling, see curate_treloar_db.Ogden).
    """
    all_models = []
    family_names = []
    fid = 0

    def add_family(name, gen_fn, n_dim, oversample=1):
        nonlocal fid
        n_this = n_per * int(oversample)
        family_names.append(name)
        print(f"  [{fid}] {name}: {n_this} samples...")
        u = sample_lhs(n_this, n_dim, seed=seed + fid * 100)
        for i in range(n_this):
            m = gen_fn(u[i])
            if m is not None:
                all_models.append((m, fid))
        fid += 1

    # I1-only models — Gent, Arruda-Boyce, Pucci-Saccomandi are the
    # locking (finite-chain) models; oversample them by lock_oversample.
    add_family("Neo-Hookean", lambda u: NeoHookean(perturb_log(0.39, u[0])), 1)
    add_family("Yeoh", lambda u: Yeoh(
        perturb_log(0.163, u[0]), perturb_lin(-0.00098, u[1], 0.5),
        perturb_log(3.9e-6, u[2])), 3)
    add_family("Gent", lambda u: Gent(perturb_log(0.39, u[0]),
        perturb_lin(83.9, u[1], 0.3)), 2, oversample=lock_oversample)
    add_family("Arruda-Boyce", lambda u: ArrudaBoyce(
        perturb_log(0.27, u[0]), perturb_lin(26.5, u[1], 0.3)), 2,
        oversample=lock_oversample)
    add_family("Pucci-Saccomandi", lambda u: PucciSaccomandi(
        perturb_log(0.27, u[0]), perturb_lin(90.0, u[1], 0.3)), 2,
        oversample=lock_oversample)

    # I1, I2 models
    add_family("Mooney-Rivlin", lambda u: MooneyRivlin(
        perturb_log(0.163, u[0]), perturb_log(0.001, u[1])), 2)
    add_family("Gent-Thomas", lambda u: GentThomas(
        perturb_log(0.217, u[0]), perturb_log(0.0138, u[1])), 2)
    add_family("Carroll", lambda u: Carroll(
        perturb_log(0.15, u[0]), perturb_log(3.1e-7, u[1]),
        perturb_log(0.095, u[2])), 3)
    add_family("Isihara", lambda u: Isihara(
        perturb_log(0.163, u[0]), perturb_log(0.001, u[1]),
        perturb_log(1e-5, u[2])), 3)
    add_family("Haines-Wilson", lambda u: HainesWilson(
        perturb_log(0.163, u[0]), perturb_log(0.001, u[1]),
        perturb_lin(0.0, u[2], 0.001), perturb_log(1e-5, u[3]),
        perturb_lin(0.0, u[4], 0.0005)), 5)
    add_family("Hart-Smith", lambda u: HartSmith(
        perturb_log(0.39, u[0]), perturb_log(0.00025, u[1]),
        perturb_log(0.015, u[2])), 3)
    add_family("Alexander", lambda u: Alexander(
        perturb_log(0.164, u[0]), perturb_log(0.0014, u[1]),
        perturb_log(0.032, u[2])), 3)
    add_family("Lopez-Pamies", lambda u: LopezPamies(
        perturb_log(0.07, u[0]), perturb_lin(1.08, u[1], 0.2),
        perturb_log(0.30, u[2]), perturb_lin(0.42, u[3], 0.2)), 4)

    if len(set(extra_families or ())) != len(extra_families or ()):
        raise ValueError(f"extra_families lists a family twice: {list(extra_families)}")
    for key in (extra_families or ()):
        if key not in EXTRA_FAMILIES:
            raise ValueError(f"unknown extra family {key!r}; "
                             f"choose from {sorted(EXTRA_FAMILIES)}")
        name, n_dim, build = EXTRA_FAMILIES[key]
        add_family(name, lambda u, build=build: build(u, ogden_convention), n_dim)

    print(f"\nTotal raw instances: {len(all_models)}")
    return all_models, family_names


# ============================================================
# 4b. OPT-IN DEDUPLICATION (--dedup)
# ============================================================

def drop_isihara_form_haines_wilson(all_models):
    """
    Remove Haines-Wilson samples with C11 == C02 == 0, which are Isihara
    models. generate_treloar_models draws C11 and C02 as
    perturb_lin(0.0, u, frac) == 0.0 exactly and C10, C01, C20 from
    Isihara's centres (0.163, 0.001, 1e-5) with the same perturbation, so
    every default Haines-Wilson sample is a second Isihara sample under a
    different family label. Returns (kept_models, n_dropped).
    """
    kept, n_dropped = [], 0
    for model, fam_id in all_models:
        if isinstance(model, HainesWilson) and model.C11 == 0.0 and model.C02 == 0.0:
            n_dropped += 1
            continue
        kept.append((model, fam_id))
    return kept, n_dropped


def dedup_rows(W_all, family_all, P_stacked=None, max_copies=2, rtol=1e-6):
    """
    Indices (ascending) of the rows to keep so that no family holds more than
    ``max_copies`` rows with the same normalised surface: rows a, b of one
    family are the same when, block by block (W/mu0 and, if given, each of
    the three P/mu0 tables), max|a - b| <= rtol * max|a|. The first
    occurrences are kept.

    rtol = 1e-6: the 200 shipped Neo-Hookean rows agree to 4e-16 in W/mu0
    but only to 6.2e-8 in the stress tables (NeoHookean has no analytic
    dW_dI1, so the tables carry the h = 1e-7 central-difference noise).

    The default max_copies=2 leaves one training copy of a single-surface
    family (Neo-Hookean) after train_utils.make_stratified_split, which
    holds out ceil(val_frac * n) rows of every family -- a family reduced
    to one row would be held out entirely.
    """
    if max_copies < 1:
        raise ValueError("max_copies must be >= 1")
    blocks = [np.asarray(W_all, dtype=np.float64)]
    if P_stacked is not None:
        blocks += [np.asarray(P_stacked[m], dtype=np.float64) for m in sorted(P_stacked)]
    family_all = np.asarray(family_all)
    keep = []
    for fam in np.unique(family_all):
        reps, counts = [], []
        for i in np.where(family_all == fam)[0]:
            match = None
            if reps:
                same = np.ones(len(reps), dtype=bool)
                for blk in blocks:
                    scale = max(float(np.max(np.abs(blk[i]))), 1e-300)
                    same &= np.max(np.abs(blk[reps] - blk[i]), axis=1) <= rtol * scale
                hits = np.where(same)[0]
                if len(hits):
                    match = int(hits[0])
            if match is None:
                reps.append(i)
                counts.append(1)
                keep.append(i)
            elif counts[match] < max_copies:
                counts[match] += 1
                keep.append(i)
    return np.array(sorted(keep), dtype=np.int64)


# ============================================================
# 5. FILTER AND EVALUATE
# ============================================================

# Relative tolerance of check_monotone_tables: a step counts as a decrease
# only below -rtol * max|P| of that table. The stored tables of families
# without analytic dW/dI carry central-difference noise (6.2e-8 relative on
# the shipped Neo-Hookean rows), far below any physical softening step
# (the 48-point tables step by ~0.12 / 0.043 in lambda).
STRICT_MONOTONE_RTOL = 1e-6


def check_monotone_tables(paths, rtol=STRICT_MONOTONE_RTOL):
    """Strict stability filter (--strict_stability, and every extra family):
    each stored nominal-stress table P/mu0 must be non-decreasing over its
    whole lambda range. ``paths`` is the dict of compute_stress_paths.
    Returns (ok, reason)."""
    for mode_key, d in paths.items():
        P = np.asarray(d["P_normalized"], dtype=np.float64)
        steps = np.diff(P)
        tol = rtol * max(float(np.max(np.abs(P))), 1e-300)
        bad = np.where(steps < -tol)[0]
        if bad.size:
            lams = np.asarray(d["lams"], dtype=np.float64)
            k = int(bad[0]) + 1
            drop = float((np.maximum.accumulate(P) - P).max() / max(float(np.max(P)), 1e-300))
            return False, (f"{mode_key} decreases at lam={lams[k]:.3f} "
                           f"(max drop {100.0 * drop:.2f}% of the peak)")
    return True, "OK"

def _rejection_record(index, model, fam_id, key, detail=None):
    """
    JSON-serialisable description of one rejected sample. Cheap: the
    model instance already carries its family name and parameter dict.
    """
    try:
        params = {k: float(v) for k, v in model.params.items()}
    except Exception:
        params = {k: str(v) for k, v in getattr(model, "params", {}).items()}
    return {
        "index": int(index),
        "family_id": int(fam_id),
        "family": getattr(model, "name", type(model).__name__),
        "params": params,
        "reason": key if detail is None else f"{key}: {detail}",
    }


def evaluate_and_filter(all_models, L1_flat, L3_flat, w_max_over_mu0=500.0,
                        path_configs=PATH_CONFIGS, rejection_log=None,
                        strict_families=None, family_w_caps=None):
    """
    ``w_max_over_mu0`` rejects samples whose normalised W = W/μ₀ ever
    exceeds this ceiling anywhere on the admissible grid. With an
    expanded admissibility region (e.g. the log-Hencky 80x80 grid
    reaching λ_3 ≈ 0.09), several hyperelastic families (Gent,
    Arruda-Boyce, Pucci-Saccomandi) diverge past their locking stretch
    at the new admissibility edge — W values of 1e9+ would dominate
    normalisation. The default 500·μ₀ cap keeps the ~bounded samples
    and excludes the numerical outliers. Set to np.inf to disable
    (e.g. for the v2 narrow-grid default, which never hits this).

    ``path_configs`` fixes the λ ranges of the per-mode stress tables
    (stress_paths.PATH_CONFIGS by default; build variants with
    stress_paths.path_configs_with). It influences acceptance only
    through the finite-stress check on those tables.

    ``rejection_log`` — if a list is passed, one dict
    ``{index, family_id, family, params, reason}`` is appended for every
    rejected sample.

    Opt-in filters (both None by default: the original filter, and the
    ``reject`` dict keeps its original keys):

    ``strict_families`` — "all" or a collection of family ids whose stored
    stress tables must pass check_monotone_tables (rejection key
    "strict_monotone").
    ``family_w_caps`` — {family id: cap} on max W/mu0 over the grid, on top
    of ``w_max_over_mu0`` (rejection key "w_range"). A cap of "auto" is the
    largest max W/mu0 among the rows accepted so far from families without
    an entry, so the capped families must come after them in
    ``all_models`` (generate_treloar_models appends extra families last);
    the dict passed in is updated in place with the resolved value.

    Returns ``(W_all, mu0_all, family_all, P_stacked, reject)`` where
    ``reject`` is the dict of per-reason rejection counts (previously
    only printed). The acceptance logic and its order are unchanged.
    """
    W_all, mu0_all, family_all = [], [], []
    # Per-mode stress paths: one row per accepted sample.
    P_all = {mode: [] for mode in path_configs}
    reject = {"mu": 0, "ref": 0, "eval": 0, "nonfinite": 0,
              "negative": 0, "stability": 0, "stress_paths": 0, "w_blowup": 0}
    if strict_families is not None:
        reject["strict_monotone"] = 0
    caps = family_w_caps if family_w_caps is not None else {}
    if caps:
        reject["w_range"] = 0
    uncapped_w_max = None     # largest max W/mu0 accepted from uncapped families

    def _strict(fam_id):
        return (strict_families is not None and
                (strict_families == "all" or fam_id in strict_families))

    def _reject(idx, model, fam_id, key, detail=None):
        reject[key] += 1
        if rejection_log is not None:
            rejection_log.append(
                _rejection_record(idx, model, fam_id, key, detail))

    for idx, (model, fam_id) in enumerate(all_models):
        if idx % 500 == 0:
            print(f"  Processing {idx}/{len(all_models)}...")

        try:
            mu0 = model.shear_modulus()
        except Exception as exc:
            _reject(idx, model, fam_id, "mu", repr(exc)); continue
        if not np.isfinite(mu0) or mu0 <= 1e-15:
            _reject(idx, model, fam_id, "mu", f"mu0={mu0}"); continue

        try:
            W_ref = model.W(3.0, 3.0)
        except Exception as exc:
            _reject(idx, model, fam_id, "ref", repr(exc)); continue
        if not np.isfinite(W_ref) or abs(W_ref) > 1e-6 * mu0:
            _reject(idx, model, fam_id, "ref", f"W(3,3)={W_ref}"); continue

        stable, reason = run_all_stability_checks(model)
        if not stable:
            _reject(idx, model, fam_id, "stability", reason); continue

        try:
            W_vals = evaluate_model_on_principal_grid(model, L1_flat, L3_flat)
        except Exception as exc:
            _reject(idx, model, fam_id, "eval", repr(exc)); continue

        W_vals = np.asarray(W_vals, dtype=np.float64)
        if not np.all(np.isfinite(W_vals)):
            _reject(idx, model, fam_id, "nonfinite"); continue
        if np.any(W_vals < -1e-10 * mu0):
            _reject(idx, model, fam_id, "negative",
                    f"min W/mu0={float(np.min(W_vals)) / float(mu0):.3e}")
            continue
        # Reject samples that diverge past locking at the admissibility edge
        if np.max(W_vals / max(mu0, 1e-15)) > w_max_over_mu0:
            _reject(idx, model, fam_id, "w_blowup",
                    f"max W/mu0={float(np.max(W_vals)) / max(float(mu0), 1e-15):.3e}"
                    f" > {w_max_over_mu0}")
            continue

        w_over_mu0 = float(np.max(W_vals / max(mu0, 1e-15)))
        if fam_id in caps:
            if caps[fam_id] == "auto":
                if uncapped_w_max is None:
                    raise ValueError("family_w_caps 'auto': no uncapped family row "
                                     "was accepted before the first capped one")
                caps[fam_id] = uncapped_w_max
            if w_over_mu0 > caps[fam_id]:
                _reject(idx, model, fam_id, "w_range",
                        f"max W/mu0={w_over_mu0:.3e} > {caps[fam_id]:.3e}")
                continue

        # Compute per-mode analytical stress paths
        try:
            paths = compute_stress_paths(model, mu0, path_configs)
        except Exception as exc:
            _reject(idx, model, fam_id, "stress_paths", repr(exc)); continue
        # Reject if any stress curve has NaN / Inf
        skip = False
        for mode_key, d in paths.items():
            if not np.all(np.isfinite(d["P_normalized"])):
                skip = True; break
        if skip:
            _reject(idx, model, fam_id, "stress_paths",
                    f"non-finite P along {mode_key}")
            continue
        if _strict(fam_id):
            ok, detail = check_monotone_tables(paths)
            if not ok:
                _reject(idx, model, fam_id, "strict_monotone", detail)
                continue

        if fam_id not in caps:
            uncapped_w_max = (w_over_mu0 if uncapped_w_max is None
                              else max(uncapped_w_max, w_over_mu0))
        W_vals = np.maximum(W_vals, 0.0)
        W_all.append(W_vals / mu0)
        mu0_all.append(mu0)
        family_all.append(fam_id)
        for mode_key, d in paths.items():
            P_all[mode_key].append(d["P_normalized"])

    print(f"\nAccepted: {len(W_all)}/{len(all_models)}")
    print(f"Rejections: {reject}")
    P_stacked = {mode: np.array(P_all[mode], dtype=np.float64)
                 for mode in path_configs}
    return (np.array(W_all), np.array(mu0_all),
            np.array(family_all, dtype=np.int32), P_stacked, reject)


# ============================================================
# 6. SAVE (schema-compatible with invariant DB)
# ============================================================

def _git_commit():
    """HEAD commit of the repository containing this file, or None."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL, timeout=15)
        return out.decode("ascii", "replace").strip() or None
    except Exception:
        return None


def _flow_utils():
    """flow_hyperelastic/flow_utils.py, loaded by path (this directory does not
    import the flow package; grid_signature must be the one shared function)."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "flow_hyperelastic", "flow_utils.py")
    spec = importlib.util.spec_from_file_location("_curation_flow_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def detect_axis_spacing(axis, rtol=1e-6):
    """'log' (uniform steps in log lambda), 'linear' (uniform steps) or
    'other', with the tolerance of the former whole-grid detection."""
    a = np.asarray(axis, dtype=np.float64)
    dl = np.diff(np.log(a))
    if np.allclose(dl, dl.mean(), rtol=rtol):
        return "log"
    d = np.diff(a)
    if np.allclose(d, d.mean(), rtol=rtol):
        return "linear"
    return "other"


def grid_metadata(L1_grid, L3_grid, mask, spacing=None, lam_bounds=None,
                  representation="principal_stretch", axis_ends=None, axis_files=None):
    """Grid fields of metadata.json (added 2026-09-25; step 2, fix 3).

    ``spacing``: {'lambda1': s1, 'lambda3': s3} as requested on the command
    line; None = detected per axis from the arrays. The legacy single
    'spacing' field is the common value or 'mixed' (the former detection
    called every grid that was not log in BOTH axes 'linear').

    ``axis_files`` ({'lambda1' / 'lambda3': load_axis_file record}, only the
    file axes; added 2026-09-26) is written as 'axis_files' when given, after
    checking that each record's array_sha256 is that of the axis in use; no
    key otherwise.
    """
    if spacing is None:
        spacing = {"lambda1": detect_axis_spacing(L1_grid),
                   "lambda3": detect_axis_spacing(L3_grid)}
    s1, s3 = spacing["lambda1"], spacing["lambda3"]
    out = {
        "spacing": s1 if s1 == s3 else "mixed",
        "spacing_per_axis": {"lambda1": s1, "lambda3": s3},
        "lambda1_axis": [float(v) for v in L1_grid],
        "lambda3_axis": [float(v) for v in L3_grid],
        "admissibility_bounds": (None if lam_bounds is None
                                 else [float(lam_bounds[0]), float(lam_bounds[1])]),
        "axis_ends": axis_ends,
    }
    if axis_files:
        for name, axis in (("lambda1", L1_grid), ("lambda3", L3_grid)):
            rec = axis_files.get(name)
            if rec is not None and rec.get("array_sha256") != axis_array_sha256(axis):
                raise ValueError(f"axis_files[{name!r}] does not describe the {name} axis in use")
        out["axis_files"] = {k: dict(v) for k, v in axis_files.items() if v is not None}
    try:
        fu = _flow_utils()
        out["grid_signature"] = fu.grid_signature(L1_grid, L3_grid, mask, representation)
        out["grid_signature_scheme"] = fu.GRID_SIGNATURE_SCHEME
    except Exception as exc:   # recorded, never fatal: the npz alone defines the grid
        print(f"  [warn] grid_signature not recorded: {exc!r}")
        out["grid_signature"] = None
        out["grid_signature_scheme"] = None
    return out


_CAP_FLAGS = {"uniaxial": "--uni_lam_max", "pure_shear": "--ps_lam_max", "equibiaxial": "--eq_lam_max"}


def path_cap_warnings(path_configs, grid):
    """Warnings for fixed (non-'auto') stress-table caps beyond the grid's reach
    (stress_paths.grid_path_lam_max): those table entries lie outside the grid
    and, in --obs_lambda_mode table, alias onto its boundary column. Nothing
    is changed; e.g. PATH_CONFIGS on G3 puts 11 / 48 uniaxial and pure-shear
    entries beyond lambda_1 = 5.25."""
    from stress_paths import grid_path_lam_max
    out = []
    for mode, cfg in path_configs.items():
        if cfg.get("lam_max_source") == "auto" or mode not in _CAP_FLAGS:
            continue
        try:
            reach = grid_path_lam_max(mode, grid)
        except ValueError:            # undeformed state outside the box: nothing to compare
            continue
        if float(cfg["lam_max"]) > reach * (1.0 + 1e-12):
            n_out = int(np.sum(path_lambdas(mode, path_configs) > reach * (1.0 + 1e-12)))
            out.append(f"WARNING: {mode} cap {cfg['lam_max']} exceeds the grid's reach {reach:.4g} "
                       f"(stress_paths.grid_path_lam_max): {n_out}/{cfg['n_pts']} table entries lie outside "
                       f"the grid and alias onto its boundary in --obs_lambda_mode table; "
                       f"{_CAP_FLAGS[mode]} auto caps the table at the reach")
    return out


def save_database(output_dir, L1_grid, L3_grid, L1_2d, L3_2d, mask,
                  L1_flat, L3_flat, W_all, mu0_all, family_all, family_names,
                  P_stacked=None, path_configs=PATH_CONFIGS, rejections=None,
                  curation_args=None, curation_options=None,
                  spacing=None, lam_bounds=None, axis_ends=None, axis_files=None):
    """``curation_options`` (optional dict: extra families, Ogden convention,
    strict filter, energy caps, per-family rejections, dedup report) is
    written to metadata.json only, and only when given (the CLI passes it
    only with an opt-in option); the npz keys never depend on it.

    ``spacing`` ({'lambda1', 'lambda3'}; None = detect from the axes) and
    ``lam_bounds`` go to metadata.json only (grid_metadata): the legacy
    'spacing' field ('linear' / 'log' / 'mixed'), 'spacing_per_axis', both
    axes, the admissibility bounds and the grid_signature. The npz arrays
    and keys are unchanged (the axes are its I1_grid / I2_grid).
    ``axis_files`` (records of load_axis_file per file axis) adds the
    'axis_files' key of grid_metadata."""
    os.makedirs(output_dir, exist_ok=True)

    # Base schema (W-only, backward-compatible with existing consumers).
    save_kwargs = dict(
        I1_grid=L1_grid, I2_grid=L3_grid,
        I1_2d=L1_2d, I2_2d=L3_2d,
        admissibility_mask=mask,
        I1_flat=L1_flat, I2_flat=L3_flat,
        W_normalized=W_all,
        mu0=mu0_all,
        model_family=family_all,
        representation=np.array("principal_stretch"),
    )
    # Per-mode stress paths for the stress-conditioning redesign.
    # Shape per mode: (N_samples, K=48). Lams shared across samples.
    if P_stacked is not None:
        save_kwargs["uniaxial_P_normalized"]     = P_stacked["uniaxial"]
        save_kwargs["pure_shear_P_normalized"]   = P_stacked["pure_shear"]
        save_kwargs["equibiaxial_P_normalized"]  = P_stacked["equibiaxial"]
        save_kwargs["uniaxial_path_lams"]        = path_lambdas("uniaxial", path_configs)
        save_kwargs["pure_shear_path_lams"]      = path_lambdas("pure_shear", path_configs)
        save_kwargs["equibiaxial_path_lams"]     = path_lambdas("equibiaxial", path_configs)
    # Provenance: the exact lambda ranges the stress tables were built with
    # (0-d unicode array, like ``representation``).
    save_kwargs["path_configs_json"] = np.array(json.dumps(path_configs))

    np.savez(os.path.join(output_dir, "hyperelastic_db.npz"), **save_kwargs)

    np.save(os.path.join(output_dir, "W_train.npy"), W_all.astype(np.float32))
    np.save(os.path.join(output_dir, "mu0_train.npy"), mu0_all.astype(np.float32))
    np.save(os.path.join(output_dir, "family_train.npy"), family_all)
    np.save(os.path.join(output_dir, "grid_I1.npy"), L1_flat.astype(np.float32))
    np.save(os.path.join(output_dir, "grid_I2.npy"), L3_flat.astype(np.float32))

    grid_meta = grid_metadata(L1_grid, L3_grid, mask, spacing=spacing, lam_bounds=lam_bounds,
                              axis_ends=axis_ends, axis_files=axis_files)
    meta = {
        "representation": "principal_stretch",
        "grid_N": len(L1_grid),
        "spacing": grid_meta.pop("spacing"),
        "lambda1_range": [float(L1_grid[0]), float(L1_grid[-1])],
        "lambda3_range": [float(L3_grid[0]), float(L3_grid[-1])],
        "n_admissible": int(mask.sum()),
        "n_samples": len(W_all),
        "families": {name: int((family_all == i).sum()) for i, name in enumerate(family_names)},
        "source": "Treloar-fitted models evaluated on (lambda1, lambda3) grid",
    }
    # --- provenance (added 2026-09-14; the keys above are unchanged) ---
    if curation_args is None:
        curation_args = list(sys.argv)
    curation_args = [str(a) for a in curation_args]
    meta["path_configs"] = path_configs
    meta["curation_args"] = curation_args
    meta["curation_command"] = " ".join(
        shlex.quote(a) for a in ["python"] + curation_args)
    meta["rejections"] = (None if rejections is None
                          else {k: int(v) for k, v in rejections.items()})
    meta["git_commit"] = _git_commit()
    meta["numpy_version"] = np.__version__
    meta["scipy_version"] = scipy.__version__
    meta["created_utc"] = datetime.datetime.now(
        datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # --- grid identity (added 2026-09-25; the keys above are unchanged) ---
    meta.update(grid_meta)
    if curation_options is not None:
        meta["curation_options"] = curation_options
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved to {output_dir}/")
    print(f"  hyperelastic_db.npz: {W_all.shape[0]} samples x {W_all.shape[1]} points")
    print(f"  representation: principal_stretch")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Defaults below reproduce the shipped v2 database exactly.
    # Pass the alternative flags (e.g. --spacing log --N 80 --lam1_min 0.9
    # --lam1_max 4.72 --lam3_min 0.041 --lam3_max 1.1 --lam_bound_min 0.09
    # --lam_bound_max 11.111 --output_dir ./treloar_principal_database_log80)
    # to curate the log-Hencky 80x80 variant. The shipped wide-admit DB
    # used the defaults plus --lam_bound_min 0.10 (full command in the
    # module docstring).
    parser.add_argument("--output_dir", default="./treloar_principal_database")
    parser.add_argument("--n_per_model", type=int, default=200)
    parser.add_argument("--N", type=int, default=64)
    parser.add_argument("--spacing", choices=SPACINGS, default="linear",
                        help="Spacing of both axes (default linear = the shipped grid)")
    parser.add_argument("--spacing_l1", choices=SPACINGS, default=None,
                        help="Spacing of the lambda1 axis (default: --spacing)")
    parser.add_argument("--spacing_l3", choices=SPACINGS, default=None,
                        help="Spacing of the lambda3 axis (default: --spacing). E.g. the "
                             "graded grid G1: --spacing_l1 linear --spacing_l3 log "
                             "--lam1_max 5.25 --lam3_min 0.09 --lam_bound_min 0.09 "
                             "--lam_bound_max 5.25")
    parser.add_argument("--axis_ends", choices=AXIS_ENDS, default=None,
                        help="'exact': first / last node of each axis = the requested range "
                             "(no-op for linear axes); 'legacy': the plain exp(linspace(log)) of "
                             "--spacing log. Default: exact when --spacing_l1 / --spacing_l3 is "
                             "given, else legacy (every earlier command line bit for bit).")
    parser.add_argument("--axis_l1_file", default=None, metavar="PATH.npy",
                        help="Read the lambda1 axis from this .npy file (1-D float, --N nodes, "
                             "positive, strictly increasing; used as stored). Its first / last "
                             "node set the lambda1 range. Exclusive with --spacing_l1.")
    parser.add_argument("--axis_l3_file", default=None, metavar="PATH.npy",
                        help="Read the lambda3 axis from this .npy file (as --axis_l1_file). "
                             "E.g. the graded grid G3: --axis_l1_file grid_axes/G3_X14_lambda1.npy "
                             "--axis_l3_file grid_axes/G3_X14_lambda3.npy --lam_bound_min 0.09 "
                             "--lam_bound_max 5.25 --eq_lam_max auto")
    # Range defaults (DEFAULT_LAM_RANGES: 0.5 / 5.0 / 0.1 / 2.0) are filled in
    # after parsing, so that a value given together with an axis file can be
    # checked against the file.
    parser.add_argument("--lam1_min", type=float, default=None, help="default 0.5")
    parser.add_argument("--lam1_max", type=float, default=None, help="default 5.0")
    parser.add_argument("--lam3_min", type=float, default=None, help="default 0.1")
    parser.add_argument("--lam3_max", type=float, default=None, help="default 2.0")
    parser.add_argument("--lam_bound_min", type=float, default=0.2,
                        help="Lower bound on every principal stretch for admissibility")
    parser.add_argument("--lam_bound_max", type=float, default=5.0,
                        help="Upper bound on every principal stretch for admissibility")
    parser.add_argument("--w_max_over_mu0", type=float, default=1e30,
                        help="Reject samples whose normalised W = W/mu0 ever "
                             "exceeds this value anywhere on the admissible grid. "
                             "Default 1e30 effectively disables it (v2 behaviour). "
                             "Use 500 for expanded admissibility regions where "
                             "some models would diverge past their locking stretch.")
    parser.add_argument("--lock_oversample", type=int, default=1,
                        help="Multiplier on n_per_model for the locking families "
                             "(Gent, Arruda-Boyce, Pucci-Saccomandi). Default 1 "
                             "keeps all families equally weighted. Use >=2 to "
                             "bias the training prior toward finite-chain locking "
                             "behaviour for better tail prediction.")
    parser.add_argument("--seed", type=int, default=2026)
    # Stress-table lambda caps. None = keep stress_paths.PATH_CONFIGS
    # (the values that built the shipped wide-admit DB). 'auto' = the reach
    # of the path inside this grid (stress_paths.grid_path_lam_max on the box
    # --lam1_min..--lam3_max and --lam_bound_min/--lam_bound_max), capped at
    # the PATH_CONFIGS value for uniaxial / pure shear. Shipped-grid flags
    # give 5.0 / 5.0 / 3.162; --lam3_min 0.045 --lam_bound_min 0.045 with
    # --lam1_max 5.25 --lam_bound_max 5.25 gives equibiaxial 4.714.
    from stress_paths import parse_lam_max
    parser.add_argument("--uni_lam_max", type=parse_lam_max, default=None,
                        help="lam_max of the uniaxial stress table, a number or "
                             "'auto' (default: stress_paths.PATH_CONFIGS value "
                             f"{PATH_CONFIGS['uniaxial']['lam_max']})")
    parser.add_argument("--ps_lam_max", type=parse_lam_max, default=None,
                        help="lam_max of the pure-shear stress table, a number or "
                             "'auto' (default: stress_paths.PATH_CONFIGS value "
                             f"{PATH_CONFIGS['pure_shear']['lam_max']})")
    parser.add_argument("--eq_lam_max", type=parse_lam_max, default=None,
                        help="lam_max of the equibiaxial stress table, a number or "
                             "'auto' = the largest lambda whose path point is "
                             "admissible and inside the grid (default: "
                             "stress_paths.PATH_CONFIGS value "
                             f"{PATH_CONFIGS['equibiaxial']['lam_max']})")
    parser.add_argument("--dump_rejections", default=None, metavar="PATH",
                        help="Write a JSON list with one {index, family_id, "
                             "family, params, reason} record per rejected model")
    # Opt-in prior extensions (defaults reproduce the 13-family database).
    parser.add_argument("--extra_families", nargs="*", default=[],
                        choices=sorted(EXTRA_FAMILIES),
                        help="Families appended after the 13 defaults (ids 13, "
                             "14, ...). 'ogden3_generic': three-term Ogden box "
                             "not centred on Treloar's fit (see EXTRA_FAMILIES).")
    parser.add_argument("--ogden_convention", choices=OGDEN_CONVENTIONS,
                        default="stretch",
                        help="Ogden evaluation for --extra_families: 'stretch' "
                             "(default, principal-stretch stability check) or "
                             "'legacy' (old dW/dI path, rejects every Ogden sample).")
    parser.add_argument("--dedup", action="store_true",
                        help="Drop the Haines-Wilson samples that are Isihara "
                             "models and keep at most --dedup_max_copies rows "
                             "of any normalised surface repeated within a family.")
    parser.add_argument("--dedup_max_copies", type=int, default=2,
                        help="With --dedup: copies kept of a repeated surface "
                             "(default 2: one survives the stratified val split).")
    parser.add_argument("--dedup_rtol", type=float, default=1e-6,
                        help="With --dedup: relative sup-norm tolerance for "
                             "'same surface' (W/mu0 and the three P/mu0 tables).")
    parser.add_argument("--strict_stability", action="store_true",
                        help="Also reject every sample (all families) whose stored "
                             "P/mu0 table decreases anywhere in any mode "
                             "(check_monotone_tables). Off by default: the 13-family "
                             "database is then byte-identical. Extra families are "
                             "always held to this check.")
    parser.add_argument("--extra_w_max_over_mu0", default="auto",
                        help="Cap on max W/mu0 for the rows of --extra_families: "
                             "'auto' (default) = the largest max W/mu0 of the accepted "
                             "default-family rows, so the extended database stays in "
                             "the energy range a checkpoint was normalised on; a number; "
                             "or 'none' (no cap beyond --w_max_over_mu0).")
    args = parser.parse_args()
    if args.extra_w_max_over_mu0 not in ("auto", "none"):
        args.extra_w_max_over_mu0 = float(args.extra_w_max_over_mu0)
    # Axes from files: the range of a file axis is its first / last node.
    axis_arrays, axis_files = {}, {}
    for name, flag, per_axis, keys in (("lambda1", "--axis_l1_file", args.spacing_l1, ("lam1_min", "lam1_max")),
                                       ("lambda3", "--axis_l3_file", args.spacing_l3, ("lam3_min", "lam3_max"))):
        path = getattr(args, flag[2:])
        if path is None:
            continue
        if per_axis is not None:
            parser.error(f"{flag} and --spacing_{'l1' if name == 'lambda1' else 'l3'} are exclusive")
        try:
            axis_arrays[name], axis_files[name] = load_axis_file(path, N=args.N, name=flag)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        for key, end in zip(keys, (axis_arrays[name][0], axis_arrays[name][-1])):
            given = getattr(args, key)
            if given is not None and given != float(end):
                parser.error(f"--{key} {given!r} differs from the first / last node {float(end)!r} of {path}")
            setattr(args, key, float(end))
    for key, default in DEFAULT_LAM_RANGES.items():
        if getattr(args, key) is None:
            setattr(args, key, default)

    print("=" * 60)
    print("Treloar Database — Principal Stretch Representation")
    print("=" * 60)

    t0 = time.time()

    # Built once here and threaded explicitly through evaluate_and_filter
    # (compute_stress_paths) and save_database (path_lambdas).
    path_configs = path_configs_with(uni_lam_max=args.uni_lam_max,
                                     ps_lam_max=args.ps_lam_max,
                                     eq_lam_max=args.eq_lam_max,
                                     grid={"lam1_min": args.lam1_min,
                                           "lam1_max": args.lam1_max,
                                           "lam3_min": args.lam3_min,
                                           "lam3_max": args.lam3_max,
                                           "lam_bound_min": args.lam_bound_min,
                                           "lam_bound_max": args.lam_bound_max})
    print("\nStress-path lambda caps (lam_min, lam_max, n_pts):")
    for mode, cfg in path_configs.items():
        print(f"  {mode:<12s} {cfg['lam_min']}, {cfg['lam_max']}, {cfg['n_pts']}")
    for msg in path_cap_warnings(path_configs, {k: getattr(args, k) for k in
                                                ("lam1_min", "lam1_max", "lam3_min", "lam3_max",
                                                 "lam_bound_min", "lam_bound_max")}):
        print("  " + msg)

    print("\n1. Building (lambda1, lambda3) grid...")
    L1_grid, L3_grid, L1_2d, L3_2d, mask = build_principal_grid(
        N=args.N,
        lam1_range=(args.lam1_min, args.lam1_max),
        lam3_range=(args.lam3_min, args.lam3_max),
        spacing=args.spacing,
        lam_bounds=(args.lam_bound_min, args.lam_bound_max),
        spacing_l1=args.spacing_l1,
        spacing_l3=args.spacing_l3,
        axis_ends=args.axis_ends,
        axis_l1=axis_arrays.get("lambda1"),
        axis_l3=axis_arrays.get("lambda3"),
    )
    spacing_l1, spacing_l3 = resolve_axis_spacings(args.spacing, args.spacing_l1, args.spacing_l3)
    if "lambda1" in axis_arrays:
        spacing_l1 = AXIS_FILE_SPACING
    if "lambda3" in axis_arrays:
        spacing_l3 = AXIS_FILE_SPACING
    axis_ends = resolve_axis_ends(args.axis_ends, args.spacing_l1, args.spacing_l3,
                                  axis_file=bool(axis_arrays))
    L1_flat = L1_2d[mask]
    L3_flat = L3_2d[mask]

    print("\n2. Generating model instances...")
    all_models, family_names = generate_treloar_models(
        n_per=args.n_per_model, seed=args.seed,
        lock_oversample=args.lock_oversample,
        extra_families=args.extra_families,
        ogden_convention=args.ogden_convention)
    dedup_report = None
    if args.dedup:
        all_models, n_hw = drop_isihara_form_haines_wilson(all_models)
        dedup_report = {"haines_wilson_isihara_form_dropped": int(n_hw),
                        "max_copies": int(args.dedup_max_copies),
                        "rtol": float(args.dedup_rtol)}
        print(f"  --dedup: dropped {n_hw} Haines-Wilson samples of Isihara form")

    print("\n3. Evaluating and filtering on principal grid...")
    opt_in = bool(args.extra_families or args.dedup or args.strict_stability)
    extra_ids = list(range(len(family_names) - len(args.extra_families), len(family_names)))
    strict_families = "all" if args.strict_stability else (set(extra_ids) or None)
    family_w_caps = ({fid: args.extra_w_max_over_mu0 for fid in extra_ids}
                     if args.extra_w_max_over_mu0 != "none" else {})
    rejection_log = [] if (args.dump_rejections or opt_in) else None
    W_all, mu0_all, family_all, P_stacked, rejections = evaluate_and_filter(
        all_models, L1_flat, L3_flat, w_max_over_mu0=args.w_max_over_mu0,
        path_configs=path_configs, rejection_log=rejection_log,
        strict_families=strict_families, family_w_caps=family_w_caps or None)
    if args.dedup:
        n_before = np.bincount(family_all, minlength=len(family_names))
        keep = dedup_rows(W_all, family_all, P_stacked,
                          max_copies=args.dedup_max_copies, rtol=args.dedup_rtol)
        W_all, mu0_all, family_all = W_all[keep], mu0_all[keep], family_all[keep]
        P_stacked = {m: P[keep] for m, P in P_stacked.items()}
        n_after = np.bincount(family_all, minlength=len(family_names))
        dedup_report["rows_per_family"] = {
            name: [int(n_before[i]), int(n_after[i])]
            for i, name in enumerate(family_names)}
        print(f"  --dedup: kept {len(keep)} of {int(n_before.sum())} accepted rows")
    if args.dump_rejections:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_rejections)),
                    exist_ok=True)
        with open(args.dump_rejections, "w") as f:
            json.dump(rejection_log, f, indent=2)
        print(f"  Wrote {len(rejection_log)} rejection records to "
              f"{args.dump_rejections}")

    curation_options = None
    if opt_in:
        per_family = {}
        for rec in rejection_log:
            reason = rec["reason"].split(":", 1)[0]
            fam = per_family.setdefault(family_names[rec["family_id"]], {})
            fam[reason] = fam.get(reason, 0) + 1
        curation_options = {
            "extra_families": list(args.extra_families),
            "ogden_convention": args.ogden_convention,
            "strict_stability": ("all" if args.strict_stability
                                 else "extra_families" if extra_ids else None),
            "extra_w_max_over_mu0": {family_names[k]: v for k, v in family_w_caps.items()},
            "rejections_per_family": per_family,
            "dedup": dedup_report,
        }
        print(f"  rejections per family: {per_family}")

    print("\n4. Saving database...")
    save_database(args.output_dir, L1_grid, L3_grid, L1_2d, L3_2d, mask,
                  L1_flat, L3_flat, W_all, mu0_all, family_all, family_names,
                  P_stacked=P_stacked, path_configs=path_configs,
                  rejections=rejections, curation_args=sys.argv,
                  curation_options=curation_options,
                  spacing={"lambda1": spacing_l1, "lambda3": spacing_l3},
                  lam_bounds=(args.lam_bound_min, args.lam_bound_max),
                  axis_ends=axis_ends, axis_files=axis_files or None)

    print(f"\nDone in {time.time()-t0:.1f}s")
