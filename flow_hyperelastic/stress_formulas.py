"""
stress_formulas.py
==================
Centralized stress computations for incompressible hyperelasticity.

Supports two equivalent representations of the strain energy density:
  1. Invariant-based: W(I1, I2)  [traditional]
  2. Principal-stretch-based: W(lambda1, lambda3)  with lambda2 = 1/(lambda1*lambda3)

Provides chain-rule conversion between the two representations and both
Cauchy stress formulations for benchmarking.

Assumes incompressibility (J = lambda1 * lambda2 * lambda3 = 1).
"""

from __future__ import annotations
import hashlib
import numpy as np
from typing import Tuple


# ===================================================================
# Kinematic conversions
# ===================================================================

def principal_to_invariants(lambda1, lambda3):
    """Compute (I1, I2) from (lambda1, lambda3) assuming incompressibility."""
    lambda2 = 1.0 / (lambda1 * lambda3)
    I1 = lambda1**2 + lambda2**2 + lambda3**2
    I2 = (lambda1 * lambda2)**2 + (lambda2 * lambda3)**2 + (lambda3 * lambda1)**2
    return I1, I2, lambda2


def invariants_to_principal(I1, I2, J=1.0):
    """
    Solve for principal stretches given (I1, I2, J=1).
    Returns (lambda1, lambda2, lambda3) sorted descending.

    The principal stretches are roots of: lambda^3 - I1*lambda^2 + I2*lambda - J = 0
    For incompressible (J=1): lambda^3 - I1*lambda^2 + I2*lambda - 1 = 0
    """
    coeffs = [1.0, -float(I1), float(I2), -float(J)]
    roots = np.roots(coeffs)
    if not np.all(np.isreal(roots)):
        return None
    lams = np.sort(np.real(roots))[::-1]
    if np.any(lams <= 0):
        return None
    return lams[0], lams[1], lams[2]


# ===================================================================
# Chain rule: dW/dI <-> dW/dlambda
# ===================================================================

def invariant_grads_to_principal(lambda1, lambda3, dW_dI1, dW_dI2):
    """
    Convert (dW/dI1, dW/dI2) to (dW/dlambda1, dW/dlambda3)
    for incompressible materials (lambda2 = 1/(lambda1*lambda3)).

    Since lambda2 depends on lambda1 and lambda3, we take TOTAL derivatives.

    I1(l1, l3) = l1^2 + l2^2 + l3^2  with l2 = 1/(l1*l3)
              = l1^2 + 1/(l1^2 * l3^2) + l3^2

    dI1/dl1 = 2*l1 - 2/(l1^3 * l3^2) = 2*l1 - 2*l2^2/l1
    dI1/dl3 = 2*l3 - 2/(l1^2 * l3^3) = 2*l3 - 2*l2^2/l3

    I2(l1, l3) = (l1*l2)^2 + (l2*l3)^2 + (l3*l1)^2
              = 1/l3^2 + 1/l1^2 + l1^2 * l3^2

    dI2/dl1 = -2/l1^3 + 2*l1*l3^2
    dI2/dl3 = -2/l3^3 + 2*l3*l1^2

    Verified against SymPy in VandV/test_principal_stretch.py.

    Returns (dW_dlambda1, dW_dlambda3).
    """
    lambda2 = 1.0 / (lambda1 * lambda3)
    # Total derivatives of invariants w.r.t. (lambda1, lambda3), accounting
    # for the constraint lambda2 = 1/(lambda1*lambda3)
    dI1_dl1 = 2.0 * lambda1 - 2.0 * lambda2**2 / lambda1
    dI1_dl3 = 2.0 * lambda3 - 2.0 * lambda2**2 / lambda3
    dI2_dl1 = -2.0 / lambda1**3 + 2.0 * lambda1 * lambda3**2
    dI2_dl3 = -2.0 / lambda3**3 + 2.0 * lambda3 * lambda1**2
    dW_dl1 = dW_dI1 * dI1_dl1 + dW_dI2 * dI2_dl1
    dW_dl3 = dW_dI1 * dI1_dl3 + dW_dI2 * dI2_dl3
    return dW_dl1, dW_dl3


# ===================================================================
# Cauchy stress — invariant formulation (current code path)
# ===================================================================

def cauchy_stress_invariant(F_batch: np.ndarray,
                            dW_dI1: np.ndarray,
                            dW_dI2: np.ndarray,
                            K: float = 150.0e9) -> np.ndarray:
    """
    Cauchy stress using invariant formulation.

    sigma = (2/J) * [dW/dI1 * B + dW/dI2 * (I1*B - B^2)]_dev + K*(J-1)*I

    Parameters
    ----------
    F_batch : (N, 3, 3)
    dW_dI1, dW_dI2 : (N,)
    K : float
        Bulk modulus penalty

    Returns
    -------
    sigma : (N, 3, 3)
    """
    B = np.einsum('nik,njk->nij', F_batch, F_batch)
    I1 = np.einsum('nii->n', B)
    B2 = np.einsum('nik,nkj->nij', B, B)
    J = np.linalg.det(F_batch)

    sig_iso = (2.0 / J[:, None, None]) * (
        dW_dI1[:, None, None] * B +
        dW_dI2[:, None, None] * (I1[:, None, None] * B - B2)
    )
    tr_iso = np.einsum('nii->n', sig_iso)
    I_mat = np.eye(3)[None]
    sig_iso -= (tr_iso / 3.0)[:, None, None] * I_mat
    sig_vol = K * (J - 1.0)[:, None, None] * I_mat
    return sig_iso + sig_vol


# ===================================================================
# Cauchy stress — principal stretch formulation (new)
# ===================================================================

def principal_cauchy_stresses(lambda1, lambda2, lambda3,
                              dW_dl1, dW_dl2, dW_dl3):
    """
    Principal Cauchy stresses in an incompressible hyperelastic material.

    sigma_i = lambda_i * dW/dlambda_i - p     (i = 1, 2, 3)

    where p is a Lagrange multiplier from incompressibility.
    Here we return the stress minus the isotropic part so that tr(sigma) = 0
    (traction-free pressure assumption, which is common for soft materials
    under boundary-driven loading).

    Returns (sigma1, sigma3) as the two independent components — sigma2 is
    determined by incompressibility.
    """
    lam_dW1 = lambda1 * dW_dl1
    lam_dW2 = lambda2 * dW_dl2
    lam_dW3 = lambda3 * dW_dl3
    # Use p = (lam_dW1 + lam_dW2 + lam_dW3) / 3 so that sigma has zero trace
    p = (lam_dW1 + lam_dW2 + lam_dW3) / 3.0
    sigma1 = lam_dW1 - p
    sigma2 = lam_dW2 - p
    sigma3 = lam_dW3 - p
    return sigma1, sigma2, sigma3


def nominal_stress_uniaxial_principal(lambda1, dW_dl1, lambda3, dW_dl3):
    """
    Nominal (engineering) stress in uniaxial tension where
    sigma3 = 0 (traction-free lateral) and lambda3 = 1/sqrt(lambda1).

    P = (lambda_1 * dW/dlambda_1 - lambda_3 * dW/dlambda_3) / lambda_1

    This form is independent of the Lagrange multiplier p.
    """
    return (lambda1 * dW_dl1 - lambda3 * dW_dl3) / lambda1


def nominal_stress_equibiaxial_principal(lambda1, dW_dl1, lambda3, dW_dl3):
    """
    Nominal stress in equibiaxial tension: lambda1=lambda2=lam, lambda3=1/lam^2.
    The thickness direction (lambda3) is traction-free.

    P = (lambda_1 * dW/dlambda_1 - lambda_3 * dW/dlambda_3) / lambda_1
    """
    return (lambda1 * dW_dl1 - lambda3 * dW_dl3) / lambda1


def nominal_stress_pure_shear_principal(lambda1, dW_dl1, lambda3, dW_dl3):
    """
    Nominal stress in pure shear: lambda1=lam, lambda2=1, lambda3=1/lam.
    The thickness direction is traction-free.

    P = (lambda_1 * dW/dlambda_1 - lambda_3 * dW/dlambda_3) / lambda_1
    """
    return (lambda1 * dW_dl1 - lambda3 * dW_dl3) / lambda1


# ===================================================================
# Analytical reference formulas (for V&V)
# ===================================================================

def nominal_stress_uniaxial_invariant(lam, dW_dI1, dW_dI2):
    """Classic invariant-form nominal stress for uniaxial tension."""
    return 2.0 * (lam - 1.0 / lam**2) * (dW_dI1 + dW_dI2 / lam)


def nominal_stress_equibiaxial_invariant(lam, dW_dI1, dW_dI2):
    """Classic invariant-form nominal stress for equibiaxial tension."""
    return 2.0 * (lam - 1.0 / lam**5) * (dW_dI1 + lam**2 * dW_dI2)


def nominal_stress_pure_shear_invariant(lam, dW_dI1, dW_dI2):
    """Classic invariant-form nominal stress for pure shear."""
    return 2.0 * (lam - 1.0 / lam**3) * (dW_dI1 + dW_dI2)


# ===================================================================
# Shared kinematics, grid placement and nominal-stress conventions
# ===================================================================
# Single source of truth for every module that maps a loading path onto
# the grid or turns reduced-energy derivatives into a nominal stress.
# Functions are dtype-agnostic (numpy arrays, torch tensors, floats).

MODES = ("uniaxial", "pure_shear", "equibiaxial")
STRESS_CONVENTIONS = ("path", "adapter", "principal_diff")


def mode_stretches(mode, lam):
    """Principal stretches (λ1, λ2, λ3) along an incompressible loading path."""
    if mode == "uniaxial":
        return lam, lam ** -0.5, lam ** -0.5
    if mode == "pure_shear":
        return lam, 1.0 + 0.0 * lam, 1.0 / lam
    if mode == "equibiaxial":
        return lam, lam, lam ** -2.0
    raise ValueError(f"Unknown mode: {mode!r}")


def mode_invariants(mode, lam):
    """(I1, I2) along an incompressible loading path."""
    if mode == "uniaxial":
        return lam ** 2 + 2.0 / lam, 2.0 * lam + lam ** -2.0
    if mode == "pure_shear":
        I = lam ** 2 + 1.0 + lam ** -2.0
        return I, I
    if mode == "equibiaxial":
        return 2.0 * lam ** 2 + lam ** -4.0, lam ** 4 + 2.0 * lam ** -2.0
    raise ValueError(f"Unknown mode: {mode!r}")


def mode_coords(mode, lam, representation):
    """Grid coordinates (x1, x2) of a path point: (λ1, λ3) or (I1, I2)."""
    if representation == "principal_stretch":
        l1, _, l3 = mode_stretches(mode, lam)
        return l1, l3
    if representation == "invariant":
        return mode_invariants(mode, lam)
    raise ValueError(f"Unknown representation: {representation!r}")


def reference_state(representation):
    """Undeformed state in grid coordinates."""
    if representation == "principal_stretch":
        return 1.0, 1.0
    if representation == "invariant":
        return 3.0, 3.0
    raise ValueError(f"Unknown representation: {representation!r}")


def reference_pixel(mask, X1_axis, X2_axis, representation):
    """(i, j) of the admissible pixel nearest the undeformed state."""
    x1r, x2r = reference_state(representation)
    ii, jj = np.where(np.asarray(mask, dtype=bool))
    d = (np.asarray(X1_axis)[ii] - x1r) ** 2 + (np.asarray(X2_axis)[jj] - x2r) ** 2
    k = int(np.argmin(d))
    return int(ii[k]), int(jj[k])


def nominal_stress_coeffs(lam, mode, convention="path"):
    """
    Coefficients (c1, c3) with  P = c1 * dW~/dλ1 + c3 * dW~/dλ3  for the reduced
    energy W~(λ1, λ3) = W(λ1, 1/(λ1 λ3), λ3).

    "path" (canonical; alias "adapter"): derivative of W~ along the loading
    path, which is also what the principal-stretch MPM adapter returns once
    degenerate principal pairs are symmetrised (traction-free closure):
        uniaxial     P = W~1 - 1/2 λ^(-3/2) W~3
        pure shear   P = W~1 - λ^(-2) W~3
        equibiaxial  P = 1/2 W~1 - λ^(-3) W~3
    "principal_diff" (legacy): P = (λ1 W~1 - λ3 W~3)/λ1 for every mode, i.e.
    (σ1 - σ3)/λ1 with only the third direction traction-free. Identical to
    "path" on an exactly isotropic surface; differs on leaky ones.
    """
    if convention in ("path", "adapter"):
        if mode == "uniaxial":
            return 1.0, -0.5 * lam ** -1.5
        if mode == "pure_shear":
            return 1.0, -(lam ** -2.0)
        if mode == "equibiaxial":
            return 0.5, -(lam ** -3.0)
        raise ValueError(f"Unknown mode: {mode!r}")
    if convention == "principal_diff":
        l1, _, l3 = mode_stretches(mode, lam)
        return 1.0, -l3 / l1
    raise ValueError(f"Unknown convention: {convention!r} (expected one of {STRESS_CONVENTIONS})")


def nominal_stress_from_reduced(W1, W3, lam, mode, convention="path"):
    """Nominal stress from reduced-energy derivatives (dW~/dλ1, dW~/dλ3)."""
    c1, c3 = nominal_stress_coeffs(lam, mode, convention)
    return c1 * W1 + c3 * W3


def nominal_stress_from_invariants(WI1, WI2, lam, mode):
    """Nominal stress from (dW/dI1, dW/dI2) along a loading path (incompressible)."""
    if mode == "uniaxial":
        return 2.0 * (lam - lam ** -2.0) * (WI1 + WI2 / lam)
    if mode == "pure_shear":
        return 2.0 * (lam - lam ** -3.0) * (WI1 + WI2)
    if mode == "equibiaxial":
        return 2.0 * (lam - lam ** -5.0) * (WI1 + lam ** 2 * WI2)
    raise ValueError(f"Unknown mode: {mode!r}")


def central_gradients(W, mask, X1_axis, X2_axis):
    """
    Masked central differences on the grid. Returns (valid, dW_dx1, dW_dx2) on
    the full grid; `valid` marks pixels whose 3-point stencils are admissible
    in both directions. Non-valid entries are zero.
    """
    W = np.asarray(W, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    X1_axis = np.asarray(X1_axis, dtype=np.float64)
    X2_axis = np.asarray(X2_axis, dtype=np.float64)
    H, Wd = W.shape
    m1 = mask[1:-1, :] & mask[:-2, :] & mask[2:, :]
    m2 = mask[:, 1:-1] & mask[:, :-2] & mask[:, 2:]
    h1 = (X1_axis[2:] - X1_axis[:-2])[:, None]
    h2 = (X2_axis[2:] - X2_axis[:-2])[None, :]
    dW1 = np.zeros((H, Wd)); dW2 = np.zeros((H, Wd))
    dW1[1:-1, :] = np.where(m1, (W[2:, :] - W[:-2, :]) / h1, 0.0)
    dW2[:, 1:-1] = np.where(m2, (W[:, 2:] - W[:, :-2]) / h2, 0.0)
    valid = np.zeros((H, Wd), dtype=bool)
    valid[1:-1, :] |= m1
    v2 = np.zeros((H, Wd), dtype=bool); v2[:, 1:-1] = m2
    valid &= v2
    return valid, dW1, dW2


_LAMBDA_FROM_INVARIANTS_CACHE = {}


def principal_stretches_from_invariants_grid(I1_2d, I2_2d, mask):
    """
    Real positive roots of t^3 - I1 t^2 + I2 t - 1 = 0 (descending) for every
    admissible pixel of an invariant grid. The roots are the eigenvalues of
    B, i.e. the SQUARED principal stretches lambda_i^2 (they sum to I1); take
    np.sqrt for the stretches. Cached per grid, keyed on a digest of the full
    I1, I2 and mask arrays.
    """
    I1_2d = np.asarray(I1_2d, dtype=np.float64); I2_2d = np.asarray(I2_2d, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    h = hashlib.sha256()
    for a in (I1_2d, I2_2d, mask):
        h.update(repr(a.shape).encode()); h.update(np.ascontiguousarray(a).tobytes())
    key = h.hexdigest()
    hit = _LAMBDA_FROM_INVARIANTS_CACHE.get(key)
    if hit is not None:
        return hit
    lam = np.full(I1_2d.shape + (3,), np.nan)
    for i, j in zip(*np.where(mask)):
        r = np.roots([1.0, -I1_2d[i, j], I2_2d[i, j], -1.0])
        r = np.real(r[np.abs(np.imag(r)) < 1e-9])
        r = np.sort(r[r > 0])[::-1]
        if len(r) == 3:
            lam[i, j] = r
    _LAMBDA_FROM_INVARIANTS_CACHE[key] = lam
    return lam


def principal_stress_differences(W_2d, mask, X1_2d, X2_2d, representation,
                                 legacy_invariant=False):
    """
    Per-pixel principal stresses differences of an isotropic incompressible
    material from a gridded energy, using central differences:
        s12 = σ1 - σ2,   s32 = σ3 - σ2
    principal_stretch: s12 = λ1 dW~/dλ1, s32 = λ3 dW~/dλ3 (λ2 = 1/(λ1 λ3)).
    invariant:         s_ij = 2 (λi² - λj²) (W1 + λk² W2), with λi² the roots
                       of principal_stretches_from_invariants_grid.
    Returns dict(valid, l1, l2, l3, s12, s32) of full-grid arrays (l_i are
    the principal stretches in both representations).
    ``legacy_invariant=True`` reproduces the invariant branch before
    2026-10-15, which took those roots for λi and squared them again
    (2 (λi⁴ - λj⁴)(W1 + λk⁴ W2), and l_i = λi²); the principal branch is
    unaffected.
    """
    X1_2d = np.asarray(X1_2d, dtype=np.float64); X2_2d = np.asarray(X2_2d, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    valid, d1, d2 = central_gradients(W_2d, mask, X1_2d[:, 0], X2_2d[0, :])
    if representation == "principal_stretch":
        l1, l3 = X1_2d, X2_2d
        l2 = 1.0 / (l1 * l3)
        s12 = l1 * d1
        s32 = l3 * d2
    elif representation == "invariant":
        sq = principal_stretches_from_invariants_grid(X1_2d, X2_2d, mask)   # λi²
        q1, q2, q3 = sq[..., 0], sq[..., 1], sq[..., 2]
        valid = valid & np.isfinite(q1)
        if legacy_invariant:
            q1, q2, q3 = q1 ** 2, q2 ** 2, q3 ** 2
        with np.errstate(invalid="ignore"):
            s12 = 2.0 * (q1 - q2) * (d1 + q3 * d2)
            s32 = 2.0 * (q3 - q2) * (d1 + q1 * d2)
        if legacy_invariant:
            l1, l2, l3 = sq[..., 0], sq[..., 1], sq[..., 2]
        else:
            l1, l2, l3 = np.sqrt(q1), np.sqrt(q2), np.sqrt(q3)
    else:
        raise ValueError(f"Unknown representation: {representation!r}")
    z = lambda a: np.where(valid, a, 0.0)
    return {"valid": valid, "l1": l1, "l2": l2, "l3": l3, "s12": z(s12), "s32": z(s32)}
