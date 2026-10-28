"""
Shared helpers for building the 6-channel per-mode stress observation
representation used by the conditioning-swap redesign.

Input to the U-Net is now 8 channels:

    [x_t (1), domain_mask (1),
     P_uni (1), M_uni (1),     # uniaxial stress + presence mask
     P_ps  (1), M_ps  (1),     # pure-shear stress + presence mask
     P_eq  (1), M_eq  (1)]     # equibiaxial stress + presence mask

The helpers here build the six observation channels (P_mode, M_mode) from
a list of (mode, lambda, stress_normalized) observations:

 - training-time: `build_stress_obs_batch_from_arrays` draws random
   (mode, λ) samples from a per-sample stress-path table (precomputed during
   DB curation in stress_paths.py) and places them on the 64×64 grid.
   Options (all off by default = the legacy observation stream, bit for
   bit): ``obs_lambda_mode='continuous'`` draws λ uniformly inside the grid
   and interpolates the table (monotone cubic Hermite: PCHIP slopes, exact
   small-strain slope at λ = 1) instead of picking table entries (the
   wide-admit tables run to λ = 6.5 while the λ1 axis ends at 5, so 13 of
   the 47 drawable uniaxial and pure-shear entries alias onto the λ1 = 5
   column in table mode); ``obs_noise_rel`` / ``obs_noise_abs_mpa`` add
   Gaussian noise to the observed stress values.
 - inference-time: `build_stress_obs_from_treloar` takes raw Treloar
   (λ, P) measurements + μ_0 and places them on the grid.

Both place observations with `build_stress_observation_channels`, which
computes the (λ_1, λ_3) position of each observation and snaps it to the
nearest admissible pixel (the table-mode training stream does the same
placement through a memoised per-table-entry pixel table, bit for bit).
Two observations of one mode that land on the same
pixel collide: the first is kept (the default, unchanged), the collision is
counted in the returned stats and reported with an ObservationCollisionWarning;
``collision_policy='mean'`` (opt-in) stores their mean instead. On the shipped
grid Treloar's primary in-grid points never collide; on a finer or extended
grid (or with the full tables) neighbouring points can.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch

from stress_formulas import mode_stretches, mode_invariants, mode_coords

MODE_NAMES = ("uniaxial", "pure_shear", "equibiaxial")
N_OBS_CHANNELS = 2 * len(MODE_NAMES)   # 3 modes × (P, M) = 6
# 'table': legacy, λ = one of the stored table entries (index 1 .. K-1).
# 'continuous': λ ~ U(λ_min, λ_in_grid_max], stress interpolated on the table.
OBS_LAMBDA_MODES = ("table", "continuous")
# Interpolant of the continuous mode. 'pchip_exact_end' (default): PCHIP
# slopes at the interior nodes and the exact small-strain slope
# INITIAL_SLOPE[mode] at λ = 1. 'pchip': plain scipy PCHIP, whose one-sided
# end slope underestimates dP/dλ(1) (2.93 / 3.83 / 5.90 instead of 3 / 4 / 6
# on neo-Hookean tables), i.e. the observed stress is biased low inside the
# first table interval (shipped database, Treloar's first points λ = 1.02 /
# 1.03 / 1.027: median 1.8 / 2.5 / 0.23 %, at most 4.2 / 4.7 / 0.72 %) --
# a bias that exists only at training time, since Treloar's points at
# inference are measured values. 'pchip' reproduces the first version of
# the continuous mode.
OBS_INTERPOLANTS = ("pchip_exact_end", "pchip")
# dP/dλ at λ = 1 of the normalised tables P/μ0, μ0 = initial shear modulus
# (the curation stores P_normalized = P/model.shear_modulus()): the
# linearised incompressible response has Young's modulus 3μ0 (uniaxial),
# plane-strain modulus 4μ0 (pure shear) and 6μ0 per direction (equibiaxial,
# P = (dW/dλ)/2), for every isotropic law.
INITIAL_SLOPE = {"uniaxial": 3.0, "pure_shear": 4.0, "equibiaxial": 6.0}
# What build_stress_observation_channels stores when two observations of one
# mode snap to the same pixel: 'first' (default, the original behaviour; the
# later ones are dropped) or 'mean' (their mean stress, opt-in).
OBS_COLLISION_POLICIES = ("first", "mean")
STRESS_TRANSFORMS = ("none", "log1p")


def transform_stress(P, stress_transform="none"):
    """Transform normalised stress P/mu0 for conditioning channels.

    'none' (legacy): raw P/mu0.
    'log1p': signed log1p, sign(P) * ln(1 + |P|), matching the logarithmic
             dynamic range of the normalized energy channel x_t.
    """
    if stress_transform == "none":
        if np.isscalar(P) or getattr(P, "ndim", 0) == 0:
            return float(P)
        return np.asarray(P)
    if stress_transform == "log1p":
        if np.isscalar(P) or getattr(P, "ndim", 0) == 0:
            p = float(P)
            return float(np.sign(p) * np.log1p(abs(p)))
        arr = np.asarray(P)
        return (np.sign(arr) * np.log1p(np.abs(arr))).astype(arr.dtype, copy=False)
    raise ValueError(f"stress_transform must be one of {STRESS_TRANSFORMS}, got {stress_transform!r}")


class ObservationCollisionWarning(UserWarning):
    """Observations of one mode snapped to the same pixel (see OBS_COLLISION_POLICIES)."""


def _mode_position_principal(mode, lam):
    """(λ_1, λ_3) for a stretch λ along the given mode (principal-stretch
    representation, incompressible). Thin wrapper over
    ``stress_formulas.mode_stretches``."""
    l1, _, l3 = mode_stretches(mode, lam)
    return l1, l3


def _mode_position_invariant(mode, lam):
    """(I1, I2) for a stretch λ along the given mode (invariant
    representation, incompressible). Thin wrapper over
    ``stress_formulas.mode_invariants``."""
    return mode_invariants(mode, lam)


def _mode_position(mode, lam, representation):
    """Grid coordinates of the path point; ``stress_formulas.mode_coords``
    (any representation other than 'principal_stretch' is treated as
    'invariant', as before)."""
    if representation != "principal_stretch":
        representation = "invariant"
    return mode_coords(mode, lam, representation)


def _nearest_admissible_pixel(x1, x2, X1_grid, X2_grid, mask_2d):
    """Return (i, j) indices of the nearest admissible grid pixel to
    (x1, x2). If no pixel is admissible, returns None."""
    i = int(np.argmin(np.abs(X1_grid - x1)))
    j = int(np.argmin(np.abs(X2_grid - x2)))
    if mask_2d[i, j]:
        return i, j
    valid_i, valid_j = np.where(mask_2d)
    if valid_i.size == 0:
        return None
    h1 = max(float(np.max(np.abs(np.diff(X1_grid)))), 1e-12)
    h2 = max(float(np.max(np.abs(np.diff(X2_grid)))), 1e-12)
    dists = (((X1_grid[valid_i] - x1) / h1) ** 2 +
             ((X2_grid[valid_j] - x2) / h2) ** 2)
    nearest = int(np.argmin(dists))
    return int(valid_i[nearest]), int(valid_j[nearest])


def build_stress_observation_channels(
    obs_list, X1_grid, X2_grid, mask_2d, representation="principal_stretch",
    collision_policy="first", return_stats=False, warn_collisions=True,
    stress_transform="none",
):
    """
    Build (6, H, W) float32 tensor from a list of stress observations.

    Args:
        obs_list: list of dicts, each with keys:
            'mode'   in MODE_NAMES
            'lam'    scalar stretch
            'P'      normalised stress (i.e. P_physical / μ_0)
        X1_grid, X2_grid: (H,) and (W,) grid axes
        mask_2d: (H, W) boolean admissibility mask
        representation: 'principal_stretch' or 'invariant'
        collision_policy: what a pixel holds when several observations of
            one mode snap to it: 'first' (default, unchanged: the first
            observation in obs_list order; the later ones are dropped) or
            'mean' (opt-in: the mean of their stresses). See
            OBS_COLLISION_POLICIES.
        return_stats: also return a stats dict (below).
        warn_collisions: emit an ObservationCollisionWarning with the count
            when observations collide (default True; the random training
            stream, build_stress_obs_batch_from_arrays, passes False because
            its draws may repeat a table entry by design).
        stress_transform: 'none' (raw P/mu0) or 'log1p' (signed log1p).

    Returns:
        channels: np.ndarray (6, H, W) float32.
                  Channel order: [P_uni, M_uni, P_ps, M_ps, P_eq, M_eq].
        With return_stats=True, (channels, stats) with stats = {'n_obs',
        'n_placed' (pixels set), 'n_unplaced' (no admissible pixel),
        'n_collisions' (observations that landed on a pixel already holding
        one of the same mode), 'collision_policy', 'collisions' (one
        {'mode', 'lam', 'pixel', 'first_lam'} record per collision)}.
    """
    if collision_policy not in OBS_COLLISION_POLICIES:
        raise ValueError(f"collision_policy must be one of {OBS_COLLISION_POLICIES}, "
                         f"got {collision_policy!r}")
    if stress_transform not in STRESS_TRANSFORMS:
        raise ValueError(f"stress_transform must be one of {STRESS_TRANSFORMS}, "
                         f"got {stress_transform!r}")
    H, W = mask_2d.shape
    channels = np.zeros((N_OBS_CHANNELS, H, W), dtype=np.float32)
    first_lam = {}
    sums = {}
    collisions = []
    n_unplaced = 0

    for obs in obs_list:
        mode = obs["mode"]
        lam = float(obs["lam"])
        P = transform_stress(obs["P"], stress_transform=stress_transform)
        x1, x2 = _mode_position(mode, lam, representation)
        pix = _nearest_admissible_pixel(x1, x2, X1_grid, X2_grid, mask_2d)
        if pix is None:
            n_unplaced += 1
            continue
        i, j = pix
        ch_idx = 2 * MODE_NAMES.index(mode)
        # If multiple obs map to the same pixel, keep the first ('first')
        if channels[ch_idx + 1, i, j] == 0.0:
            channels[ch_idx,     i, j] = P
            channels[ch_idx + 1, i, j] = 1.0
            first_lam[(ch_idx, i, j)] = lam
            sums[(ch_idx, i, j)] = [P, 1]
        else:
            collisions.append({"mode": mode, "lam": lam, "pixel": (int(i), int(j)),
                               "first_lam": first_lam[(ch_idx, i, j)]})
            sums[(ch_idx, i, j)][0] += P
            sums[(ch_idx, i, j)][1] += 1
    if collision_policy == "mean":
        for (ch_idx, i, j), (total, count) in sums.items():
            if count > 1:
                channels[ch_idx, i, j] = total / count
    if collisions and warn_collisions:
        shown = "; ".join("%s lam=%.4g at pixel %s (holds lam=%.4g)"
                          % (c["mode"], c["lam"], c["pixel"], c["first_lam"]) for c in collisions[:3])
        more = "" if len(collisions) <= 3 else "; ..."
        kept = ("kept the first observation" if collision_policy == "first"
                else "stored the mean stress")
        warnings.warn(
            "build_stress_observation_channels: %d of %d observations collided with an earlier "
            "observation of the same mode on one pixel (%s%s); %s (collision_policy=%r)"
            % (len(collisions), len(obs_list), shown, more, kept, collision_policy),
            ObservationCollisionWarning, stacklevel=2)
    if return_stats:
        stats = {"n_obs": len(obs_list), "n_placed": len(sums), "n_unplaced": n_unplaced,
                 "n_collisions": len(collisions), "collision_policy": collision_policy,
                 "collisions": collisions}
        return channels, stats
    return channels


# The table-mode training stream places its draws itself (see
# build_stress_obs_batch_from_arrays) unless this name has been rebound, e.g.
# by a V&V spy that records the observation lists: then every sample goes
# through the replacement, as before.
_REFERENCE_CHANNEL_BUILDER = build_stress_observation_channels


# ─────────────────────────────────────────────────────────────
# Training-time: draw random observations from precomputed paths
# ─────────────────────────────────────────────────────────────

# Pixel of every table entry for the table-mode stream: {key: {mode: [pixel,
# None (no admissible pixel) or _PIXEL_UNSET] * K}}, filled on first use. The
# pixel is a pure function of (mode, λ, representation, grid, mask), so the
# key holds the bytes (with type, dtype and shape) of the three λ tables, the
# two axes and the mask, the representation and the two placement functions.
# A handful of entries per process (one per training database).
_TABLE_PIXEL_CACHE = {}
_TABLE_PIXEL_CACHE_MAX = 8
_PIXEL_UNSET = object()


def _array_key(a):
    try:
        arr = np.asarray(a)
    except (TypeError, ValueError, RuntimeError):   # e.g. a CUDA tensor
        return None
    if arr.dtype.hasobject:
        return None   # object arrays have no stable bytes
    return (type(a), arr.dtype.str, arr.shape, arr.tobytes())


def _table_pixel_lut(path_tables, X1_grid, X2_grid, mask_2d, representation):
    """Memoised per-(mode, table index) pixel table (see _TABLE_PIXEL_CACHE),
    or None when an input cannot be keyed by its bytes."""
    parts = [_array_key(path_tables[m][0]) for m in MODE_NAMES]
    parts += [_array_key(X1_grid), _array_key(X2_grid), _array_key(mask_2d)]
    if any(p is None for p in parts):
        return None
    key = (representation, _mode_position, _nearest_admissible_pixel) + tuple(parts)
    lut = _TABLE_PIXEL_CACHE.get(key)
    if lut is None:
        while len(_TABLE_PIXEL_CACHE) >= _TABLE_PIXEL_CACHE_MAX:
            _TABLE_PIXEL_CACHE.pop(next(iter(_TABLE_PIXEL_CACHE)))
        lut = {m: [_PIXEL_UNSET] * len(path_tables[m][0]) for m in MODE_NAMES}
        _TABLE_PIXEL_CACHE[key] = lut
    return lut


def in_grid_lambda_max(mode, lams, X1_grid, X2_grid, mask_2d,
                       representation="principal_stretch", n_scan=4001):
    """
    Largest λ in [lams[0], lams[-1]] up to which the loading path stays in
    the grid: every scanned path point from lams[0] on lies inside the axes
    box [X1 min, X1 max] × [X2 min, X2 max] AND its nearest pixel is
    admissible (the pixel _nearest_admissible_pixel would pick without
    searching). Beyond it an observation would be clipped onto a boundary
    pixel (wide-admit grid: uniaxial and pure shear stop at λ1 = 5.0,
    equibiaxial at the table end 3.0 since λ3 = λ⁻² ≥ 0.10 up to 3.16).
    Returns lams[0] if not even the first point is in the grid.
    """
    if representation != "principal_stretch":
        representation = "invariant"
    lams = np.asarray(lams, dtype=np.float64)
    X1 = np.asarray(X1_grid, dtype=np.float64)
    X2 = np.asarray(X2_grid, dtype=np.float64)
    lam_scan = np.linspace(lams[0], lams[-1], int(n_scan))
    x1, x2 = mode_coords(mode, lam_scan, representation)
    x1 = np.broadcast_to(np.asarray(x1, dtype=np.float64), lam_scan.shape)
    x2 = np.broadcast_to(np.asarray(x2, dtype=np.float64), lam_scan.shape)
    inside = ((x1 >= X1.min()) & (x1 <= X1.max()) &
              (x2 >= X2.min()) & (x2 <= X2.max()))
    i = np.argmin(np.abs(X1[None, :] - x1[:, None]), axis=1)
    j = np.argmin(np.abs(X2[None, :] - x2[:, None]), axis=1)
    ok = inside & np.asarray(mask_2d, dtype=bool)[i, j]
    if not ok[0]:
        return float(lams[0])
    n_ok = int(np.argmin(ok)) if not ok.all() else len(ok)
    return float(lam_scan[n_ok - 1])


def continuous_lambda_ranges(lams_by_mode, X1_grid, X2_grid, mask_2d,
                             representation="principal_stretch", n_scan=4001):
    """{mode: (λ_lo, λ_hi)} for obs_lambda_mode='continuous': λ_lo is the
    table's first entry (λ = 1), λ_hi = min(table end, in_grid_lambda_max).

    Raises ValueError when a path leaves the grid (or its nearest pixel is
    inadmissible) before the second table entry: the range would collapse
    to (λ_lo, ≈λ_lo) and every continuous observation would silently sit at
    λ = 1 with P = 0 (e.g. the invariant grid, whose (3, 3) corner pixel is
    not admissible)."""
    rep = "principal_stretch" if representation == "principal_stretch" else "invariant"
    ranges = {}
    for mode, lams in lams_by_mode.items():
        lams = np.asarray(lams, dtype=np.float64)
        hi = in_grid_lambda_max(mode, lams, X1_grid, X2_grid, mask_2d,
                                representation, n_scan)
        if len(lams) < 2 or hi < lams[1]:
            raise ValueError(
                f"obs_lambda_mode='continuous': the {mode} path leaves the "
                f"{rep} grid (or its nearest pixel is inadmissible) before the "
                f"second table entry (in-grid lambda max {hi:.4g}, table "
                f"{lams[0]:.4g}..{lams[-1]:.4g}); continuous observations "
                f"would all collapse onto lambda = {lams[0]:.4g}. Use "
                f"obs_lambda_mode='table' for this grid.")
        ranges[mode] = (float(lams[0]), hi)
    return ranges


def _pchip_rows(lams, P_rows, end_slope=None):
    """Monotone piecewise-cubic interpolant of each row of P_rows over lams;
    calling it with a scalar λ returns one value per row.

    end_slope=None: scipy's PCHIP (one-sided three-point slope at lams[0]).
    end_slope=s: the same PCHIP slopes at every other node and slope s at
    lams[0] (scipy CubicHermiteSpline), clipped per row to [0, 3·secant of
    the first interval] -- the Fritsch-Carlson bound, so a row that is
    monotone on the first interval stays monotone (PCHIP's own slope at
    lams[1] is at most 2·secant there on a uniform table). Rows whose first
    secant is not positive keep the PCHIP slope. Only [lams[0], lams[1]]
    differs from plain PCHIP."""
    from scipy.interpolate import PchipInterpolator
    x = np.asarray(lams, dtype=np.float64)
    y = np.asarray(P_rows, dtype=np.float64)
    pchip = PchipInterpolator(x, y, axis=1)
    if end_slope is None:
        return pchip
    from scipy.interpolate import CubicHermiteSpline
    d = pchip.derivative()(x)
    secant = (y[:, 1] - y[:, 0]) / (x[1] - x[0])
    d[:, 0] = np.where(secant > 0, np.clip(float(end_slope), 0.0, 3.0 * np.maximum(secant, 0.0)),
                       d[:, 0])
    return CubicHermiteSpline(x, y, d, axis=1)


def _table_interpolant(mode, lams, P_rows, obs_interp):
    """Interpolant of the continuous mode (see OBS_INTERPOLANTS). The exact
    end slope needs a table that starts at the reference state (λ = 1,
    P = 0); any other table falls back to plain PCHIP."""
    lams = np.asarray(lams, dtype=np.float64)
    if (obs_interp == "pchip_exact_end" and abs(lams[0] - 1.0) < 1e-9
            and np.all(np.asarray(P_rows)[:, 0] == 0.0)):
        return _pchip_rows(lams, P_rows, end_slope=INITIAL_SLOPE[mode])
    return _pchip_rows(lams, P_rows)


def build_stress_obs_batch_from_arrays(
    uniaxial_P, pure_shear_P, equibiaxial_P,
    uniaxial_lams, pure_shear_lams, equibiaxial_lams,
    sample_indices,
    X1_grid, X2_grid, mask_2d,
    n_obs_range=(3, 15), p_uncond=0.1,
    min_obs_conditional=3,
    representation="principal_stretch",
    rng=None,
    return_counts=False,
    obs_lambda_mode="table",
    lam_ranges=None,
    obs_noise_rel=0.0,
    obs_noise_abs_mpa=0.0,
    mu0=None,
    obs_interp="pchip_exact_end",
    stress_transform="none",
):
    """
    Build a batch of 6-channel stress observations for training.

    For each sample in `sample_indices`, draw a random number of
    observations with probabilities balanced across the three modes,
    pulling stress values from the per-mode path tables. With
    probability `p_uncond`, return all-zero observations (CFG null).

    Args:
        uniaxial_P, pure_shear_P, equibiaxial_P: (N_samples, K_mode)
            arrays of normalised stress from the database.
        uniaxial_lams, pure_shear_lams, equibiaxial_lams: (K_mode,) λ grids.
        sample_indices: (B,) int array of sample indices into the DB.
        X1_grid, X2_grid, mask_2d: grid info.
        obs_lambda_mode: 'table' (default, legacy) draws a table index
            k ∈ [1, K-1] (λ = 1 skipped) and uses its stored stress;
            table entries beyond the grid are snapped onto the boundary.
            'continuous' draws λ ~ U(λ_lo, λ_hi) with (λ_lo, λ_hi) from
            ``lam_ranges`` (default: continuous_lambda_ranges, i.e. inside
            the grid) and interpolates the sample's table (``obs_interp``;
            monotone, so a monotone table gives monotone observations).
            The random draws are made in the same order as in table mode
            (p_uncond, count, then mode and λ per observation).
        obs_interp: continuous-mode interpolant, 'pchip_exact_end'
            (default) or 'pchip' (see OBS_INTERPOLANTS; identical beyond
            the first table interval). Measured 2026-09-25 on the 2600
            float32 rows of the shipped wide-admit database against the
            analytic stress of the regenerated models (uni / ps / eq):
            beyond the first interval max relative error 6.6e-4 / 2.9e-3 /
            3.6e-4 for both; inside it 0.54 / 0.61 / 0.26 % (median 0.05 /
            0.03 / 0.008 %) against 5.5 / 7.3 / 3.1 % (median 0.8 / 1.3 /
            0.3 %) for plain PCHIP; at Treloar's first points λ = 1.02 /
            1.03 / 1.027 at most 0.27 / 0.39 / 0.25 % against 4.2 / 4.7 /
            0.72 % (plain PCHIP is systematically low there, median -1.8 /
            -2.5 / -0.23 %). The analytic dP/dλ(1)/μ0 of all 2600 models
            is 3 / 4 / 6 to within 6e-6. Ignored in table mode.
        obs_noise_rel, obs_noise_abs_mpa: standard deviations of Gaussian
            noise on each observed stress value: P_phys ← P_phys·(1 +
            obs_noise_rel·z₁) + obs_noise_abs_mpa·z₂ with P_phys = P·μ0
            (MPa), applied before the division by μ0 (equivalently P ←
            P·(1 + rel·z₁) + (abs/μ0)·z₂). z₁ and z₂ are drawn from ``rng``
            right after each observation's λ, only when the corresponding
            amplitude is > 0. ``mu0`` ((N_samples,) in MPa, e.g.
            dataset.mu0) is required when obs_noise_abs_mpa > 0.
        With the defaults ('table', no noise) the draws and the output are
        bit-for-bit those of the pre-2026-09-25 code.

    Returns:
        obs_tensor: (B, 6, H, W) float32 numpy array.
        When return_counts=True, returns (obs_tensor, requested_counts).
        Counts precede pixel collisions and are zero for CFG-null samples.
    """
    if rng is None:
        rng = np.random.default_rng()
    if obs_lambda_mode not in OBS_LAMBDA_MODES:
        raise ValueError(f"obs_lambda_mode must be one of {OBS_LAMBDA_MODES}, "
                         f"got {obs_lambda_mode!r}")
    if obs_noise_rel < 0 or obs_noise_abs_mpa < 0:
        raise ValueError("observation noise amplitudes must be >= 0")
    if obs_noise_abs_mpa > 0 and mu0 is None:
        raise ValueError("obs_noise_abs_mpa > 0 needs the per-sample mu0 (MPa)")
    if obs_interp not in OBS_INTERPOLANTS:
        raise ValueError(f"obs_interp must be one of {OBS_INTERPOLANTS}, got {obs_interp!r}")
    if stress_transform not in STRESS_TRANSFORMS:
        raise ValueError(f"stress_transform must be one of {STRESS_TRANSFORMS}, got {stress_transform!r}")

    B = len(sample_indices)
    H, W = mask_2d.shape
    obs_tensor = np.zeros((B, N_OBS_CHANNELS, H, W), dtype=np.float32)
    requested_counts = np.zeros(B, dtype=np.int64)

    path_tables = {
        "uniaxial":    (uniaxial_lams,    uniaxial_P),
        "pure_shear":  (pure_shear_lams,  pure_shear_P),
        "equibiaxial": (equibiaxial_lams, equibiaxial_P),
    }
    continuous = obs_lambda_mode == "continuous"
    interpolants = {}
    if continuous:
        if lam_ranges is None:
            lam_ranges = continuous_lambda_ranges(
                {m: t[0] for m, t in path_tables.items()},
                X1_grid, X2_grid, mask_2d, representation)
        for mode, (lo, hi) in lam_ranges.items():
            if not hi > lo:
                raise ValueError(f"empty continuous lambda range for {mode}: ({lo}, {hi})")
        rows = np.asarray(sample_indices)
    # Table mode: each draw's pixel comes from the memoised table and is
    # written straight into obs_tensor[b] ('first' wins), with the same
    # generator calls in the same order -- bit for bit the per-sample
    # build_stress_observation_channels call it replaces (about 4x faster at
    # B = 64, canonical recipe).
    pixel_lut = None
    if not continuous and build_stress_observation_channels is _REFERENCE_CHANNEL_BUILDER:
        pixel_lut = _table_pixel_lut(path_tables, X1_grid, X2_grid, mask_2d, representation)

    for b, sample_idx in enumerate(sample_indices):
        # CFG null conditioning
        if rng.random() < p_uncond:
            continue  # leave all zeros
        # Number of observations (at least min_obs_conditional when
        # conditioning)
        n_obs = rng.integers(
            max(n_obs_range[0], min_obs_conditional),
            n_obs_range[1] + 1,
        )
        requested_counts[b] = int(n_obs)
        # Draw observations: pick modes uniformly, then a random λ index
        obs_list = []
        out = obs_tensor[b]
        for _ in range(int(n_obs)):
            m = int(rng.integers(0, 3))
            mode = MODE_NAMES[m]
            lams_m, P_m = path_tables[mode]
            if continuous:
                lo, hi = lam_ranges[mode]
                lam = float(rng.uniform(lo, hi))
                if mode not in interpolants:
                    interpolants[mode] = _table_interpolant(mode, lams_m, P_m[rows], obs_interp)
                P = float(interpolants[mode](lam)[b])
            else:
                # Skip the λ=1 reference point (P=0 there is uninformative)
                k = int(rng.integers(1, len(lams_m)))
                lam = float(lams_m[k])
                P = float(P_m[sample_idx, k])
            if obs_noise_rel > 0:
                P = P * (1.0 + obs_noise_rel * float(rng.standard_normal()))
            if obs_noise_abs_mpa > 0:
                P = P + obs_noise_abs_mpa * float(rng.standard_normal()) / float(mu0[sample_idx])
            if pixel_lut is not None:
                pix = pixel_lut[mode][k]
                if pix is _PIXEL_UNSET:
                    x1, x2 = _mode_position(mode, lam, representation)
                    pix = pixel_lut[mode][k] = _nearest_admissible_pixel(
                        x1, x2, X1_grid, X2_grid, mask_2d)
                if pix is not None:
                    i, j = pix
                    if out[2 * m + 1, i, j] == 0.0:
                        out[2 * m, i, j] = transform_stress(P, stress_transform=stress_transform)
                        out[2 * m + 1, i, j] = 1.0
                continue
            obs_list.append({
                "mode": mode,
                "lam":  lam,
                "P":    P,
            })
        if pixel_lut is None:
            obs_tensor[b] = build_stress_observation_channels(
                obs_list, X1_grid, X2_grid, mask_2d, representation,
                warn_collisions=False, stress_transform=stress_transform,
            )
    if return_counts:
        return obs_tensor, requested_counts
    return obs_tensor


def build_stress_obs_batch_torch(
    W_batch,    # (B, 1, H, W) — unused but kept for interface compat
    domain_mask,  # (B, 1, H, W)
    dataset,    # HyperelasticDataset with per-mode path tables
    sample_indices,  # (B,) indices of the W_batch into the full dataset
    n_obs_range=(3, 15), p_uncond=0.1, min_obs_conditional=3,
    rng=None,
    return_counts=False,
    obs_lambda_mode="table",
    lam_ranges=None,
    obs_noise_rel=0.0,
    obs_noise_abs_mpa=0.0,
    obs_interp="pchip_exact_end",
    stress_transform="none",
):
    """
    Torch wrapper: build (B, 6, H, W) obs tensor on the same device as
    domain_mask. `dataset` must expose the six per-mode arrays set up
    in Phase 1 of the conditioning swap.

    `rng`: a numpy Generator. When None, one is derived from the torch RNG
    so that `torch.manual_seed` makes the observation stream reproducible
    (the pre-audit code created an unseeded generator on every call).
    With return_counts=True also return per-sample requested counts as a
    device tensor. The default tensor-only interface is unchanged.

    obs_lambda_mode / lam_ranges / obs_noise_rel / obs_noise_abs_mpa /
    obs_interp: see build_stress_obs_batch_from_arrays (defaults = legacy
    stream). The
    noise is drawn from `rng`, i.e. the trainer's per-(seed, rank, epoch)
    generator; ``dataset.mu0`` (MPa) converts the absolute noise.
    """
    if rng is None:
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
    obs_np = build_stress_obs_batch_from_arrays(
        uniaxial_P=dataset.uniaxial_P,
        pure_shear_P=dataset.pure_shear_P,
        equibiaxial_P=dataset.equibiaxial_P,
        uniaxial_lams=dataset.uniaxial_lams,
        pure_shear_lams=dataset.pure_shear_lams,
        equibiaxial_lams=dataset.equibiaxial_lams,
        sample_indices=sample_indices,
        X1_grid=dataset.I1_grid, X2_grid=dataset.I2_grid,
        mask_2d=dataset.mask_2d,
        n_obs_range=n_obs_range, p_uncond=p_uncond,
        min_obs_conditional=min_obs_conditional,
        representation=getattr(dataset, "representation", "principal_stretch"),
        rng=rng,
        return_counts=return_counts,
        obs_lambda_mode=obs_lambda_mode,
        lam_ranges=lam_ranges,
        obs_noise_rel=obs_noise_rel,
        obs_noise_abs_mpa=obs_noise_abs_mpa,
        mu0=getattr(dataset, "mu0", None) if obs_noise_abs_mpa > 0 else None,
        obs_interp=obs_interp,
        stress_transform=stress_transform,
    )
    if return_counts:
        obs_np, requested_counts = obs_np
        return (torch.from_numpy(obs_np).to(domain_mask.device, dtype=domain_mask.dtype),
                torch.from_numpy(requested_counts).to(domain_mask.device))
    return torch.from_numpy(obs_np).to(domain_mask.device, dtype=domain_mask.dtype)


# ─────────────────────────────────────────────────────────────
# Inference-time: from raw Treloar (λ, P) tuples
# ─────────────────────────────────────────────────────────────

def build_stress_obs_from_treloar(
    treloar_data,        # dict with 'uniaxial'/'pure_shear'/'equibiaxial' → (stretch, stress)
    mu0,                 # scalar estimated shear modulus for normalisation
    X1_grid, X2_grid, mask_2d,
    representation="principal_stretch",
    cond_stride=3,       # use every cond_stride-th Treloar point
    collision_policy="first",
    return_stats=False,
    stress_transform="none",
):
    """
    Build (6, H, W) observation channels from raw Treloar data at
    inference time. Each Treloar stress point (λ, P) in each mode
    becomes one observation on the grid. Points of one mode that snap to
    the same pixel collide (build_stress_observation_channels: a warning
    with the count; ``collision_policy``; ``return_stats`` also returns
    the stats dict).
    """
    obs_list = []
    for mode in MODE_NAMES:
        if mode not in treloar_data:
            continue
        d = treloar_data[mode]
        stretch = np.asarray(d["stretch"], dtype=np.float64)
        stress = np.asarray(d["stress"], dtype=np.float64)
        idx = np.arange(0, len(stretch), cond_stride)
        for k in idx:
            # Skip zero-stretch anchor
            if abs(stretch[k] - 1.0) < 1e-6:
                continue
            obs_list.append({
                "mode": mode,
                "lam":  float(stretch[k]),
                "P":    float(stress[k]) / float(mu0),
            })
    return build_stress_observation_channels(
        obs_list, X1_grid, X2_grid, mask_2d, representation,
        collision_policy=collision_policy, return_stats=return_stats,
        stress_transform=stress_transform,
    )
