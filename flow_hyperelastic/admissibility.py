"""
Admissibility checks for generated hyperelastic energy landscapes.

Physical constraints:
  - Baker-Ericksen: dW/dI1 >= 0, dW/dI2 >= 0  (thermodynamic stability)
  - Gradient monotonicity: discrete convexity along invariant axes
  - Non-negativity, reference configuration, uniaxial path monotonicity

Extracted from generate_flow.py for reuse and testability.
"""

import numpy as np


def smooth_within_domain(W_samples, mask, sigma=0.8):
    """
    Apply Gaussian smoothing to W samples within the admissible domain.

    Uses normalized convolution: smooth(W*mask) / smooth(mask) so that
    only admissible neighbors contribute to each output pixel.

    Args:
        W_samples: (N, 64, 64) denormalized energy landscapes
        mask: (64, 64) boolean admissibility mask
        sigma: Gaussian kernel width in pixels (default 0.8)

    Returns:
        W_smoothed: (N, 64, 64) smoothed landscapes
    """
    from scipy.ndimage import gaussian_filter

    W_smoothed = np.copy(W_samples)
    mask_float = mask.astype(np.float32)

    for i in range(W_samples.shape[0]):
        numerator = gaussian_filter(W_samples[i] * mask_float, sigma=sigma)
        denominator = gaussian_filter(mask_float, sigma=sigma)
        denominator = np.where(denominator > 1e-8, denominator, 1.0)
        W_smoothed[i] = np.where(mask, numerator / denominator, 0.0)

    return W_smoothed


def check_baker_ericksen(W, mask, tol_be):
    """
    Vectorized Baker-Ericksen check: dW/dI1 >= 0, dW/dI2 >= 0.
    Uses central differences with 3-point mask intersection.

    Args:
        W: (ny, nx) energy landscape array
        mask: (ny, nx) boolean admissibility mask
        tol_be: tolerance for negative gradients

    Returns:
        True if the sample FAILS the check (has violations).
    """
    # dW/dI1: central difference along axis 0 (I1 direction)
    mask_I1 = mask[1:-1, :] & mask[:-2, :] & mask[2:, :]
    diff_I1 = W[2:, :] - W[:-2, :]  # (ny-2, nx)
    if np.any(diff_I1[mask_I1] < -tol_be):
        return True

    # dW/dI2: central difference along axis 1 (I2 direction)
    mask_I2 = mask[:, 1:-1] & mask[:, :-2] & mask[:, 2:]
    diff_I2 = W[:, 2:] - W[:, :-2]  # (ny, nx-2)
    if np.any(diff_I2[mask_I2] < -tol_be):
        return True

    return False


def check_gradient_monotonicity(W, mask, tol_gm):
    """
    Vectorized gradient monotonicity check: the discrete gradient
    should not decrease along each axis (discrete convexity).

    Args:
        W: (ny, nx) energy landscape array
        mask: (ny, nx) boolean admissibility mask
        tol_gm: tolerance for gradient decrease

    Returns:
        True if the sample FAILS the check (has violations).
    """
    # I1-direction: forward differences dW[i+1] - dW[i] along axis 0
    pair_mask_I1 = mask[:-1, :] & mask[1:, :]  # (ny-1, nx)
    grad_I1 = W[1:, :] - W[:-1, :]  # (ny-1, nx)
    grad_I1 = np.where(pair_mask_I1, grad_I1, np.nan)

    # Check if consecutive gradients decrease
    d_grad_I1 = grad_I1[1:, :] - grad_I1[:-1, :]  # (ny-2, nx)
    both_valid_I1 = pair_mask_I1[:-1, :] & pair_mask_I1[1:, :]
    if np.any(d_grad_I1[both_valid_I1] < -tol_gm):
        return True

    # I2-direction: forward differences along axis 1
    pair_mask_I2 = mask[:, :-1] & mask[:, 1:]  # (ny, nx-1)
    grad_I2 = W[:, 1:] - W[:, :-1]  # (ny, nx-1)
    grad_I2 = np.where(pair_mask_I2, grad_I2, np.nan)

    d_grad_I2 = grad_I2[:, 1:] - grad_I2[:, :-1]  # (ny, nx-2)
    both_valid_I2 = pair_mask_I2[:, :-1] & pair_mask_I2[:, 1:]
    if np.any(d_grad_I2[both_valid_I2] < -tol_gm):
        return True

    return False


# Internal alias to avoid shadowing by filter_admissibility's parameter
_check_grad_mono = check_gradient_monotonicity


# Width of the loading-path region (path_neighbourhood_mask).
# 'px' (the first version): BE_PATH_RADIUS_PX median grid steps per axis, so
#   the physical width of the region follows the axes (and a log axis's
#   median step is its step near the middle of the axis, not near λ = 1):
#   1086 of 4022 px on the shipped 64x64 grid (λ1 ∈ [0.5, 5], λ3 ∈ [0.1, 2],
#   both linear; lam_max 3.5), 1555 of 3829 px on the graded G1 grid (λ1
#   linear [0.5, 5.25], λ3 log [0.09, 2]).
# 'log' (default since 2026-09-25): Euclidean distance in log-stretch
#   (Hencky) coordinates (ln λ1, ln λ3) ≤ BE_PATH_RADIUS_LOG, the same physical
#   region on every grid. 0.23 minimises the symmetric difference to the 'px'
#   region on the shipped grid over widths 0.050-0.395 (step 0.005): 990 px,
#   74 added and 170 removed (the linear-pixel tube is wider in ln λ at small
#   stretches and narrower at large ones, so no single log width reproduces
#   it); 1386 px on G1, where λ3 is sampled more densely at small stretches.
PATH_ROI_METRICS = ("log", "px")
BE_PATH_RADIUS_PX = 6.0
BE_PATH_RADIUS_LOG = 0.23


def resolve_path_roi_metric(metric, representation):
    """The metric path_neighbourhood_mask uses: ``metric``, or for None
    'log' in the principal-stretch representation and 'px' otherwise."""
    if metric is None:
        metric = "log" if representation == "principal_stretch" else "px"
    if metric not in PATH_ROI_METRICS:
        raise ValueError(f"metric must be one of {PATH_ROI_METRICS}, got {metric!r}")
    return metric


def path_neighbourhood_mask(mask, X1_2d, X2_2d, representation, lam_max=3.5, radius_px=BE_PATH_RADIUS_PX,
                            n_pts=200, metric=None, radius_log=BE_PATH_RADIUS_LOG):
    """
    Pixels near one of the three loading paths for λ ∈ [1, lam_max] — the
    region a Treloar-conditioned model is actually asked about, and the region
    MPM particles reach in the rubber BVPs. Used as an optional region of
    interest for the admissibility checks; the far corners of the wide-admit
    box (λ₂ ≈ 0.1, i.e. ten-fold compression) are excluded.

    metric: 'log' (default for the principal-stretch representation) keeps
    pixels within ``radius_log`` of a path point in (ln λ1, ln λ3), a width in
    log-stretch units that does not change with the grid; 'px' (the default
    for the invariant representation, where log-stretch does not apply, and
    the legacy option) keeps pixels within ``radius_px`` median grid steps,
    exactly as before 2026-09-25. See BE_PATH_RADIUS_LOG for the pixel counts.
    """
    from stress_formulas import mode_coords
    metric = resolve_path_roi_metric(metric, representation)
    if metric == "log" and representation != "principal_stretch":
        raise ValueError("metric='log' needs the principal-stretch representation; use metric='px'")
    mask = np.asarray(mask, dtype=bool)
    X1_2d = np.asarray(X1_2d, dtype=np.float64); X2_2d = np.asarray(X2_2d, dtype=np.float64)
    lam = np.linspace(1.0, lam_max, n_pts)
    roi = np.zeros(mask.shape, dtype=bool)
    if metric == "log":
        with np.errstate(divide="ignore", invalid="ignore"):
            e1, e2 = np.log(X1_2d)[..., None], np.log(X2_2d)[..., None]
        for mode in ("uniaxial", "pure_shear", "equibiaxial"):
            x1, x2 = mode_coords(mode, lam, representation)
            d = np.sqrt((e1 - np.log(np.asarray(x1))) ** 2 +
                        (e2 - np.log(np.asarray(x2))) ** 2).min(axis=-1)
            roi |= d <= float(radius_log)
        return roi & mask
    ax1, ax2 = X1_2d[:, 0], X2_2d[0, :]
    h1 = float(np.median(np.abs(np.diff(ax1)))); h2 = float(np.median(np.abs(np.diff(ax2))))
    for mode in ("uniaxial", "pure_shear", "equibiaxial"):
        x1, x2 = mode_coords(mode, lam, representation)
        d = np.sqrt(((X1_2d[..., None] - np.asarray(x1)) / h1) ** 2 +
                    ((X2_2d[..., None] - np.asarray(x2)) / h2) ** 2).min(axis=-1)
        roi |= d <= radius_px
    return roi & mask


def check_baker_ericksen_pairwise(W, mask, X1_2d, X2_2d, representation, tol_rel=0.02, roi=None):
    """
    Baker-Ericksen inequalities (σi − σj)(λi − λj) ≥ 0 for all three pairs,
    evaluated from central-difference derivatives of the gridded energy in
    either representation (see stress_formulas.principal_stress_differences).

    Returns (fails, worst, frac) where `worst` is the most negative product
    normalised by the stress-difference scale S = max(|σ1−σ2| + |σ3−σ2|) and
    `frac` the fraction of evaluated pixels below −tol_rel. Degenerate
    directions contribute products → 0, so finite-difference noise on the
    equibiaxial / uniaxial rays cannot reject a sample. `roi` restricts the
    check to a region of interest (see `path_neighbourhood_mask`).
    """
    from stress_formulas import principal_stress_differences
    d = principal_stress_differences(W, mask, X1_2d, X2_2d, representation)
    v = d["valid"]
    if roi is not None:
        v = v & np.asarray(roi, dtype=bool)
    if not v.any():
        return False, 0.0, 0.0
    s12, s32 = d["s12"][v], d["s32"][v]
    l1, l2, l3 = d["l1"][v], d["l2"][v], d["l3"][v]
    S = float(np.max(np.abs(s12) + np.abs(s32)))
    if S <= 1e-300:
        return False, 0.0, 0.0
    prods = np.minimum.reduce([s12 * (l1 - l2), s32 * (l3 - l2), (s12 - s32) * (l1 - l3)]) / S
    worst = float(prods.min())
    frac = float(np.mean(prods < -tol_rel))
    return worst < -tol_rel, worst, frac


def _axes_from_flats(mask, X1_flat, X2_flat):
    """Reconstruct the 1-D grid axes from the admissible-point coordinate
    arrays; rows/cols without admissible pixels are filled by linear
    inter-/extrapolation using the mean spacing of the known entries."""
    mask = np.asarray(mask, dtype=bool)
    H, Wd = mask.shape
    ii, jj = np.where(mask)
    ax1 = np.full(H, np.nan); ax2 = np.full(Wd, np.nan)
    ax1[ii] = X1_flat; ax2[jj] = X2_flat
    for ax in (ax1, ax2):
        ok = np.where(np.isfinite(ax))[0]
        if len(ok) >= 2:
            slope = np.polyfit(ok, ax[ok], 1)[0] if len(ok) > 2 else (ax[ok[1]] - ax[ok[0]]) / (ok[1] - ok[0])
            miss = np.where(~np.isfinite(ax))[0]
            inner = miss[(miss > ok[0]) & (miss < ok[-1])]
            ax[inner] = np.interp(inner, ok, ax[ok])
            lo = miss[miss < ok[0]]; hi = miss[miss > ok[-1]]
            ax[lo] = ax[ok[0]] + slope * (lo - ok[0])
            ax[hi] = ax[ok[-1]] + slope * (hi - ok[-1])
    return ax1, ax2


def _path_pixels(mask, ax1, ax2, mode, representation, lam_max=2.5, n_pts=48, max_dist_px=1.5):
    """Admissible pixels along a physical loading path: for every path point
    the nearest admissible pixel (in grid units); points whose nearest
    admissible pixel is farther than `max_dist_px` steps are dropped, and
    consecutive duplicates collapse. Loading paths on invariant grids run
    along the ragged admissible boundary, hence the 2-D nearest search."""
    from stress_formulas import mode_coords
    mask = np.asarray(mask, dtype=bool)
    lam = np.linspace(1.0, lam_max, n_pts)
    x1, x2 = mode_coords(mode, lam, representation)
    h1 = float(np.median(np.abs(np.diff(ax1)))) if len(ax1) > 1 else 1.0
    h2 = float(np.median(np.abs(np.diff(ax2)))) if len(ax2) > 1 else 1.0
    ii, jj = np.where(mask)
    out = []
    for a, b in zip(np.atleast_1d(x1), np.atleast_1d(x2)):
        gi = int(np.argmin(np.abs(ax1 - a))); gj = int(np.argmin(np.abs(ax2 - b)))
        if not mask[gi, gj]:
            d = ((ax1[ii] - a) / h1) ** 2 + ((ax2[jj] - b) / h2) ** 2
            k = int(np.argmin(d)); gi, gj = int(ii[k]), int(jj[k])
        dist = np.hypot((ax1[gi] - a) / h1, (ax2[gj] - b) / h2)
        if dist <= max_dist_px and (not out or out[-1] != (gi, gj)):
            out.append((gi, gj))
    return out


def _monotone_path_ok(W_path, W_scale):
    dW = np.diff(W_path)
    path_span = max(W_path.max() - W_path.min(), 1e-6)
    tol_drop = max(0.02 * W_scale, 0.05 * path_span)
    severe_drop = dW < -max(0.10 * path_span, tol_drop)
    mild_drop = dW < -tol_drop
    total_drop = float(-dW[mild_drop].sum()) if np.any(mild_drop) else 0.0
    return not (np.any(severe_drop) or total_drop > 0.25 * path_span)


def filter_admissibility(W_samples, mask, I1_flat, I2_flat,
                         check_gradient_monotonicity=None,  # noqa: shadowed intentionally
                         check_gradient_monotonicity_flag=None,
                         representation=None, legacy=False, tol_be=0.02,
                         X1_2d=None, X2_2d=None, roi=None, roi_lam_max=None,
                         be_max_frac=0.0, roi_metric=None):
    """
    Filter generated samples for physical admissibility.

    Physical mode (default):
      0. all admissible pixels finite
      1. W >= 0 on the admissible domain
      2. W ≈ 0 at the undeformed state ((λ1,λ3)=(1,1) or (I1,I2)=(3,3))
      3. energy non-decreasing along the uniaxial, pure-shear and equibiaxial
         loading paths, each placed with the representation's kinematics
      4. Baker-Ericksen inequalities (all three principal pairs), optionally
         restricted to a region of interest (`roi`, or `roi_lam_max` to build
         a neighbourhood of the loading paths, width set by `roi_metric`, see
         path_neighbourhood_mask) and tolerating a fraction `be_max_frac` of
         violating pixels
      5. axis-wise discrete convexity — only if check_gradient_monotonicity=True
         (it is not a polyconvexity requirement)

    legacy=True reproduces the pre-audit filter verbatim (invariant-only
    formulas, axis-wise "Baker-Ericksen", convexity on by default).

    Args:
        W_samples: (N, H, W) denormalized energy landscapes
        mask: (H, W) admissibility mask
        I1_flat, I2_flat: admissible coordinate arrays (either representation)
        representation: "invariant" | "principal_stretch" | None (inferred)
        X1_2d, X2_2d: full grid coordinate arrays (optional; reconstructed
                      from the flats when omitted)

    Returns:
        valid_indices: indices of admissible samples
        stats: filtering statistics
    """
    if check_gradient_monotonicity_flag is not None:
        check_gradient_monotonicity = check_gradient_monotonicity_flag
    if legacy:
        return _filter_admissibility_legacy(
            W_samples, mask, I1_flat, I2_flat,
            True if check_gradient_monotonicity is None else bool(check_gradient_monotonicity))
    do_grad_mono = bool(check_gradient_monotonicity) if check_gradient_monotonicity is not None else False

    from stress_formulas import reference_pixel
    mask = np.asarray(mask, dtype=bool)
    I1_flat = np.asarray(I1_flat, dtype=np.float64); I2_flat = np.asarray(I2_flat, dtype=np.float64)
    ax1, ax2 = _axes_from_flats(mask, I1_flat, I2_flat)
    if X1_2d is None or X2_2d is None:
        X1_2d, X2_2d = np.meshgrid(ax1, ax2, indexing="ij")
    if representation is None:
        from flow_utils import infer_representation
        representation = infer_representation(X1_axis=ax1)

    N = W_samples.shape[0]
    valid = np.ones(N, dtype=bool)
    reject_reasons = {
        "non_finite": 0, "W_negative": 0, "W_ref_shifted": 0, "monotonicity": 0,
        "baker_ericksen": 0, "grad_monotonicity": 0,
    }
    reference_errors = np.full(N, np.nan, dtype=np.float64)
    be_worst = np.full(N, np.nan, dtype=np.float64)
    be_frac = np.full(N, np.nan, dtype=np.float64)
    if roi is None and roi_lam_max is not None:
        # recorded as used (None = the representation's default)
        roi_metric = resolve_path_roi_metric(roi_metric, representation)
        roi = path_neighbourhood_mask(mask, X1_2d, X2_2d, representation, lam_max=float(roi_lam_max),
                                      metric=roi_metric)

    ref_i, ref_j = reference_pixel(mask, ax1, ax2, representation)
    reference_point = {"I1": float(ax1[ref_i]), "I2": float(ax2[ref_j]),
                       "x1": float(ax1[ref_i]), "x2": float(ax2[ref_j]), "pixel": (ref_i, ref_j)}
    paths = {m: _path_pixels(mask, ax1, ax2, m, representation)
             for m in ("uniaxial", "pure_shear", "equibiaxial")}
    paths = {m: p for m, p in paths.items() if len(p) >= 4}

    for i in range(N):
        W = np.asarray(W_samples[i], dtype=np.float64)
        W_valid = W[mask]
        if not np.all(np.isfinite(W_valid)):
            valid[i] = False; reject_reasons["non_finite"] += 1
            continue
        W_scale = max(np.abs(W_valid).max(), 1e-6)

        if np.any(W_valid < -0.01 * W_scale):
            valid[i] = False; reject_reasons["W_negative"] += 1
            continue

        W_ref = float(W[ref_i, ref_j])
        reference_errors[i] = abs(W_ref)
        if abs(W_ref) > 0.1 * W_scale:
            valid[i] = False; reject_reasons["W_ref_shifted"] += 1
            continue

        mono_ok = all(_monotone_path_ok(np.array([W[gi, gj] for gi, gj in p]), W_scale)
                      for p in paths.values())
        if not mono_ok:
            valid[i] = False; reject_reasons["monotonicity"] += 1
            continue

        fails, worst, frac = check_baker_ericksen_pairwise(
            W, mask, X1_2d, X2_2d, representation, tol_rel=tol_be, roi=roi)
        be_worst[i] = worst; be_frac[i] = frac
        if fails and frac > be_max_frac:
            valid[i] = False; reject_reasons["baker_ericksen"] += 1
            continue

        if do_grad_mono and _check_grad_mono(W, mask, 0.05 * W_scale):
            valid[i] = False; reject_reasons["grad_monotonicity"] += 1
            continue

    finite_ref_err = reference_errors[np.isfinite(reference_errors)]
    ref_error_stats = ({"mean_abs": float(finite_ref_err.mean()), "max_abs": float(finite_ref_err.max())}
                       if finite_ref_err.size else {"mean_abs": 0.0, "max_abs": 0.0})
    stats = {
        "total": N,
        "accepted": int(valid.sum()),
        "reject_reasons": reject_reasons,
        "acceptance_rate": float(valid.sum()) / max(N, 1),
        "reference_point": reference_point,
        "reference_error": ref_error_stats,
        "representation": representation,
        "mode": "physical",
        "paths_checked": sorted(paths.keys()),
        "be_worst": be_worst,
        "be_frac": be_frac,
        "be_tol": float(tol_be),
        "be_max_frac": float(be_max_frac),
        "roi": (None if roi is None else {"n_pixels": int(np.sum(roi)), "lam_max": roi_lam_max,
                                          "metric": roi_metric}),
    }
    return np.where(valid)[0], stats


def _filter_admissibility_legacy(W_samples, mask, I1_flat, I2_flat, _do_grad_mono=True):
    """Pre-audit filter, kept verbatim for reproducing historical numbers."""
    N = W_samples.shape[0]
    valid = np.ones(N, dtype=bool)
    reject_reasons = {
        "W_negative": 0, "W_ref_shifted": 0, "monotonicity": 0,
        "baker_ericksen": 0, "grad_monotonicity": 0,
    }
    reference_errors = np.full(N, np.nan, dtype=np.float64)

    ref_flat_idx = int(np.argmin((I1_flat - 3.0) ** 2 + (I2_flat - 3.0) ** 2))
    reference_point = {
        "I1": float(I1_flat[ref_flat_idx]),
        "I2": float(I2_flat[ref_flat_idx]),
    }

    # Precompute uniaxial path nearest-neighbor indices
    lam_test = np.linspace(1.0, 2.5, 20)
    I1_test = lam_test**2 + 2.0 / lam_test
    I2_test = 2.0 * lam_test + 1.0 / lam_test**2
    path_nn_idx = np.array([
        np.argmin((I1_flat - I1_test[k])**2 + (I2_flat - I2_test[k])**2)
        for k in range(len(lam_test))
    ])

    for i in range(N):
        W = W_samples[i]
        W_valid = W[mask]
        W_scale = max(np.abs(W_valid).max(), 1e-6)

        # Check 1: W >= 0
        if np.any(W_valid < -0.01 * W_scale):
            valid[i] = False
            reject_reasons["W_negative"] += 1
            continue

        # Check 2: W(reference near I1=3, I2=3) ~ 0
        W_ref = W_valid[ref_flat_idx]
        reference_errors[i] = abs(W_ref)
        if abs(W_ref) > 0.1 * W_scale:
            valid[i] = False
            reject_reasons["W_ref_shifted"] += 1
            continue

        # Check 3: uniaxial tension monotonicity
        W_path = W_valid[path_nn_idx]
        dW = np.diff(W_path)
        path_span = max(W_path.max() - W_path.min(), 1e-6)
        tol_drop = max(0.02 * W_scale, 0.05 * path_span)
        severe_drop = dW < -max(0.10 * path_span, tol_drop)
        mild_drop = dW < -tol_drop
        total_drop = float(-dW[mild_drop].sum()) if np.any(mild_drop) else 0.0

        if np.any(severe_drop) or total_drop > 0.25 * path_span:
            valid[i] = False
            reject_reasons["monotonicity"] += 1
            continue

        # Check 4: Baker-Ericksen (vectorized)
        tol_be = 0.02 * W_scale
        if check_baker_ericksen(W, mask, tol_be):
            valid[i] = False
            reject_reasons["baker_ericksen"] += 1
            continue

        # Check 5: Gradient monotonicity (vectorized)
        if _do_grad_mono:
            tol_gm = 0.05 * W_scale
            if _check_grad_mono(W, mask, tol_gm):
                valid[i] = False
                reject_reasons["grad_monotonicity"] += 1
                continue

    finite_ref_err = reference_errors[np.isfinite(reference_errors)]
    if finite_ref_err.size > 0:
        ref_error_stats = {
            "mean_abs": float(finite_ref_err.mean()),
            "max_abs": float(finite_ref_err.max()),
        }
    else:
        ref_error_stats = {"mean_abs": 0.0, "max_abs": 0.0}

    stats = {
        "total": N,
        "accepted": int(valid.sum()),
        "reject_reasons": reject_reasons,
        "acceptance_rate": float(valid.sum()) / N,
        "reference_point": reference_point,
        "reference_error": ref_error_stats,
        "representation": "invariant",
        "mode": "legacy",
    }
    return np.where(valid)[0], stats
