"""
Benchmark suite for validating flow matching generation quality.

Defines ground-truth hyperelastic models (B1-B6) and quantitative metrics
for Phases 2-5 of the validation plan.

Usage:
    # As a library:
    from benchmark_suite import get_benchmark, evaluate_recovery

    # As a script (run all benchmarks against a checkpoint):
    python benchmark_suite.py --checkpoint flow_checkpoints/checkpoint_best.pt \
                              --db_path hyperelastic_database/hyperelastic_db.npz
"""

import os
import warnings

import numpy as np
from collections import OrderedDict

from stress_formulas import mode_invariants, nominal_stress_from_invariants
from flow_utils import infer_representation

try:  # scipy >= 1.8 exports QhullError from scipy.spatial, older ones from scipy.spatial.qhull
    from scipy.spatial import QhullError
except ImportError:  # pragma: no cover - depends on the scipy version
    from scipy.spatial.qhull import QhullError

# Mesh-construction failures of a degenerate admissible region (as
# validate_treloar.DEGENERATE_MESH_ERRORS); anything else propagates.
DEGENERATE_MESH_ERRORS = (QhullError, ValueError)


def require_invariant_grid(I1_2d, what="benchmark_suite metrics"):
    """Raise ValueError unless the grid is an (I1, I2) grid: the benchmark
    energies are W(I1, I2), so on a principal-stretch grid (first axis
    lambda1 ~ 0.5) E_W and E_P would compare unrelated quantities."""
    rep = infer_representation(X1_axis=np.asarray(I1_2d)[:, 0])
    if rep != "invariant":
        raise ValueError(f"{what} need an (I1, I2) grid; got a {rep} grid "
                         "(use experiment_v2.py for principal-stretch models)")
    return rep


# ============================================================
# Benchmark models
# ============================================================

class BenchmarkModel:
    """Base class for benchmark hyperelastic models."""

    def __init__(self, name, family, params):
        self.name = name
        self.family = family
        self.params = params

    def W(self, I1, I2):
        raise NotImplementedError

    def dW_dI1(self, I1, I2, h=1e-7):
        return (self.W(I1 + h, I2) - self.W(I1 - h, I2)) / (2 * h)

    def dW_dI2(self, I1, I2, h=1e-7):
        return (self.W(I1, I2 + h) - self.W(I1, I2 - h)) / (2 * h)

    def shear_modulus(self):
        return 2.0 * (self.dW_dI1(3.0, 3.0) + self.dW_dI2(3.0, 3.0))

    def path_stress(self, mode, lam, stress_type='nominal'):
        """
        Stress along an incompressible loading path.

        mode: 'uniaxial' | 'pure_shear' | 'equibiaxial'
        lam: stretch ratio (scalar or array)
        stress_type: 'nominal' (1st Piola-Kirchhoff, default) or 'cauchy'
            (= P * lam for these traction-free paths).

        Kinematics and the nominal-stress chain rule come from
        ``stress_formulas.mode_invariants`` /
        ``stress_formulas.nominal_stress_from_invariants``:
            P = 2 (λ − ...) (∂W/∂I_1 + k ∂W/∂I_2),  k = 1/λ, 1, λ² per mode.
        """
        lam = np.atleast_1d(np.float64(lam))
        I1, I2 = mode_invariants(mode, lam)

        dW1 = self.dW_dI1(I1, I2)
        dW2 = self.dW_dI2(I1, I2)

        # Nominal (1st Piola-Kirchhoff) stress
        P = nominal_stress_from_invariants(dW1, dW2, lam, mode)

        if stress_type == 'cauchy':
            return P * lam
        return P

    def uniaxial_stress(self, lam, stress_type='nominal'):
        """
        Compute stress under uniaxial tension.
        lam: stretch ratio (scalar or array)
        """
        return self.path_stress('uniaxial', lam, stress_type)

    def pure_shear_stress(self, lam, stress_type='nominal'):
        """Compute stress under pure shear (lam2=1, lam3=1/lam)."""
        return self.path_stress('pure_shear', lam, stress_type)

    def equibiaxial_stress(self, lam, stress_type='nominal'):
        """Compute stress under equibiaxial tension (lam1=lam2=lam, lam3=1/lam^2)."""
        return self.path_stress('equibiaxial', lam, stress_type)


class B1_NeoHookean(BenchmarkModel):
    def __init__(self):
        super().__init__("B1-NeoHookean", "Neo-Hookean", {"mu": 0.8})
        self.mu = 0.8

    def W(self, I1, I2):
        return 0.5 * self.mu * (I1 - 3.0)


class B2_MooneyRivlin(BenchmarkModel):
    def __init__(self):
        super().__init__("B2-MooneyRivlin", "Mooney-Rivlin", {"C1": 0.5, "C2": 0.1})
        self.C1, self.C2 = 0.5, 0.1

    def W(self, I1, I2):
        return self.C1 * (I1 - 3.0) + self.C2 * (I2 - 3.0)


class B3_Yeoh(BenchmarkModel):
    def __init__(self):
        super().__init__("B3-Yeoh", "Yeoh", {"C1": 0.3, "C2": 0.05, "C3": 0.005})
        self.C1, self.C2, self.C3 = 0.3, 0.05, 0.005

    def W(self, I1, I2):
        x = I1 - 3.0
        return self.C1 * x + self.C2 * x**2 + self.C3 * x**3


class B4_Gent(BenchmarkModel):
    def __init__(self):
        super().__init__("B4-Gent", "Gent", {"mu": 0.6, "Jm": 50.0})
        self.mu, self.Jm = 0.6, 50.0

    def W(self, I1, I2):
        arg = 1.0 - (I1 - 3.0) / self.Jm
        if not np.isscalar(arg):
            arg = np.where(arg > 1e-12, arg, 1e-12)
        elif arg <= 0:
            return np.inf
        return -0.5 * self.mu * self.Jm * np.log(arg)


class B5_HainesWilson(BenchmarkModel):
    def __init__(self):
        super().__init__(
            "B5-HainesWilson", "Haines-Wilson",
            {"C10": 0.3, "C01": 0.1, "C11": 0.02, "C20": 0.01, "C02": 0.005},
        )
        self.C10, self.C01, self.C11, self.C20, self.C02 = 0.3, 0.1, 0.02, 0.01, 0.005

    def W(self, I1, I2):
        x1, x2 = I1 - 3.0, I2 - 3.0
        return (self.C10 * x1 + self.C01 * x2 + self.C11 * x1 * x2
                + self.C20 * x1**2 + self.C02 * x2**2)


def stretches_from_invariants(I1, I2, imag_tol=1e-4):
    """Principal stretches (descending, shape (..., 3)) of an incompressible
    state with invariants (I1, I2): square roots of the eigenvalues of C, the
    roots of t^3 - I1 t^2 + I2 t - 1 = 0. NaN where the roots are not real
    and positive (outside the realizable region). ``imag_tol`` (relative)
    absorbs the round-off of np.roots at repeated roots (the uniaxial and
    equibiaxial boundary, the triple root at (3, 3))."""
    I1, I2 = np.broadcast_arrays(np.asarray(I1, dtype=np.float64),
                                 np.asarray(I2, dtype=np.float64))
    a, b = I1.ravel(), I2.ravel()
    lam = np.full((a.size, 3), np.nan)
    for k in range(a.size):
        if not (np.isfinite(a[k]) and np.isfinite(b[k])):
            continue
        r = np.roots([1.0, -a[k], b[k], -1.0])
        if np.all(np.abs(r.imag) <= imag_tol * np.maximum(1.0, np.abs(r.real))) and np.all(r.real > 0):
            lam[k] = np.sqrt(np.sort(r.real)[::-1])
    return lam.reshape(I1.shape + (3,))


class B6_Ogden3(BenchmarkModel):
    """
    3-term Ogden model, Ogden's (1972) fit to Treloar's data (mu_p in MPa,
    alpha_p = 1.3, 5, -2). NOT in the (I1, I2) training database
    (out-of-distribution): with these exponents W is not a polynomial in
    (I1, I2). (The former B6 'Ogden2', alpha = +2 / -2 with mu = 0.8 / -0.1,
    was exactly Mooney-Rivlin W = 0.4 (I1 - 3) + 0.05 (I2 - 3), a database
    family, and its finite-difference shear modulus was 0.45 instead of 0.9.)

    W(I1, I2) evaluates the Ogden energy at the principal stretches of
    (I1, I2) (``stretches_from_invariants``; NaN outside the realizable
    region). Path stresses are closed-form in stretch space: the uniaxial
    and equibiaxial paths are the boundary of the realizable (I1, I2) region,
    where central differences in (I1, I2) are not defined. Shear modulus
    mu = 1/2 sum_p mu_p alpha_p (analytic).
    """

    def __init__(self):
        mus, alphas = (0.63, 0.0012, -0.01), (1.3, 5.0, -2.0)
        super().__init__("B6-Ogden3", "Ogden", {"mu": mus, "alpha": alphas})
        self.mus, self.alphas = mus, alphas

    def _W_stretches(self, lam1, lam2, lam3):
        """Evaluate W given three principal stretches."""
        val = 0.0
        for mu_k, alpha_k in zip(self.mus, self.alphas):
            val = val + (mu_k / alpha_k) * (
                lam1**alpha_k + lam2**alpha_k + lam3**alpha_k - 3.0
            )
        return val

    def W(self, I1, I2):
        lam = stretches_from_invariants(I1, I2)
        W = self._W_stretches(lam[..., 0], lam[..., 1], lam[..., 2])
        return float(W) if np.ndim(W) == 0 else W

    def shear_modulus(self):
        return 0.5 * sum(m * a for m, a in zip(self.mus, self.alphas))

    def path_stress(self, mode, lam, stress_type='nominal'):
        """Nominal stress P = dw/dlambda along the path (w the energy per
        reference volume as a function of the path stretch; half of it for
        equibiaxial, where both in-plane stresses do work)."""
        lam = np.atleast_1d(np.float64(lam))
        P = np.zeros_like(lam)
        for m, a in zip(self.mus, self.alphas):
            if mode == 'uniaxial':        # (lam, lam^-1/2, lam^-1/2)
                P = P + m * (lam**(a - 1.0) - lam**(-0.5 * a - 1.0))
            elif mode == 'pure_shear':    # (lam, 1, 1/lam)
                P = P + m * (lam**(a - 1.0) - lam**(-a - 1.0))
            elif mode == 'equibiaxial':   # (lam, lam, lam^-2)
                P = P + m * (lam**(a - 1.0) - lam**(-2.0 * a - 1.0))
            else:
                raise ValueError(f"Unknown mode: {mode!r}")
        if stress_type == 'cauchy':
            return P * lam
        return P


# ============================================================
# Benchmark registry
# ============================================================

BENCHMARKS = OrderedDict([
    ("B1", B1_NeoHookean),
    ("B2", B2_MooneyRivlin),
    ("B3", B3_Yeoh),
    ("B4", B4_Gent),
    ("B5", B5_HainesWilson),
    ("B6", B6_Ogden3),
])


def get_benchmark(name):
    """Get benchmark model by ID (B1-B6)."""
    return BENCHMARKS[name]()


def get_all_benchmarks():
    """Get all benchmark models."""
    return {k: v() for k, v in BENCHMARKS.items()}


# ============================================================
# Synthetic experimental data generation
# ============================================================

def generate_synthetic_experiment(benchmark, mode='uniaxial',
                                  stretch_points=None, stress_type='nominal'):
    """
    Generate synthetic experimental data from a benchmark model.

    Returns dict compatible with generate_flow.generate_ensemble().
    """
    if stretch_points is None:
        stretch_points = np.array([1.0, 1.2, 1.5, 2.0, 2.5])

    if mode == 'uniaxial':
        stress = benchmark.uniaxial_stress(stretch_points, stress_type)
    elif mode == 'pure_shear':
        stress = benchmark.pure_shear_stress(stretch_points, stress_type)
    elif mode == 'equibiaxial':
        stress = benchmark.equibiaxial_stress(stretch_points, stress_type)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        'mode': mode,
        'stretch': stretch_points,
        'stress': stress,
        'stress_type': stress_type,
    }


# ============================================================
# Evaluation metrics
# ============================================================

def evaluate_W_recovery(W_generated_2d, benchmark, mask, I1_2d, I2_2d):
    """
    Metric 1: W landscape recovery error.

    Args:
        W_generated_2d: (N, 64, 64) or (64, 64) generated W (physical units)
        benchmark: BenchmarkModel instance
        mask: (64, 64) admissibility mask
        I1_2d, I2_2d: (64, 64) invariant grids

    Returns:
        dict with E_W (normalized error), W_true, W_gen_mean, etc.
    """
    require_invariant_grid(I1_2d, "evaluate_W_recovery")
    if W_generated_2d.ndim == 2:
        W_generated_2d = W_generated_2d[np.newaxis, :, :]

    N = W_generated_2d.shape[0]

    # Ground truth W on grid
    W_true = benchmark.W(I1_2d, I2_2d)
    mu0 = benchmark.shear_modulus()
    W_true_norm = W_true / mu0  # consistent with database normalization

    W_true_valid = W_true[mask]
    W_scale = max(W_true_valid.max(), 1e-6)

    # Ensemble mean
    W_gen_mean = W_generated_2d.mean(axis=0)
    W_gen_std = W_generated_2d.std(axis=0) if N > 1 else np.zeros_like(W_gen_mean)

    # Normalized absolute error
    E_W = np.abs(W_gen_mean[mask] - W_true[mask]).mean() / W_scale

    # Coefficient of variation
    CoV = W_gen_std[mask].mean() / max(np.abs(W_gen_mean[mask]).mean(), 1e-8)

    return {
        "E_W": E_W,
        "CoV": CoV,
        "W_true": W_true,
        "W_gen_mean": W_gen_mean,
        "W_gen_std": W_gen_std,
        "n_ensemble": N,
    }


def evaluate_stress_recovery(W_generated_2d, benchmark, mask, I1_2d, I2_2d,
                              mode='uniaxial', lam_test=None, legacy_out_of_hull=False):
    """
    Metric 2: Stress prediction error along a deformation path.

    Evaluates nominal stress P from the generated mesh at test stretch values.

    Path points outside the mesh hull are not scored (NaN, counted in
    n_out_of_hull) instead of taking the nearest vertex's gradient: e.g. the
    default lambda = 1.1 uniaxial point (I1 = 3.03) lies below the admissible
    (I1, I2) grid, which starts at I1 = I2 ~ 3.14. E_P_interp (lambda <= 2.5)
    and E_P_extrap (lambda > 2.5) are NaN, never 0.0, when their set has no
    scored point, and when a member is non-finite at a scored point (a failed
    mesh, a NaN surface; counted in invalid_members) rather than averaging
    over the remaining members. A member whose mesh cannot be built
    (DEGENERATE_MESH_ERRORS) counts in mesh_failures and invalid_members;
    when no member's mesh was built the hull is unknown and in_hull /
    n_out_of_hull are None. (I1, I2) grids only.
    ``legacy_out_of_hull=True`` scores out-of-hull points with the mesh's
    nearest-vertex answer, as before 2026-10-15 (n_out_of_hull still counts
    them).
    """
    from mesh_output import build_structured_mesh, ConstitutiveMeshModel

    require_invariant_grid(I1_2d, "evaluate_stress_recovery")
    if W_generated_2d.ndim == 2:
        W_generated_2d = W_generated_2d[np.newaxis, :, :]

    if lam_test is None:
        lam_test = np.array([1.1, 1.3, 1.5, 2.0, 2.5, 3.0])
    lam_test = np.asarray(lam_test, dtype=np.float64)

    N = W_generated_2d.shape[0]

    # Ground truth stress
    P_true = benchmark.path_stress(mode, lam_test)

    P_scale = max(np.abs(P_true).max(), 1e-6)

    # Evaluate each ensemble member
    P_ensemble = np.full((N, len(lam_test)), np.nan)
    in_hull = np.zeros(len(lam_test), dtype=bool)
    built = np.zeros(N, dtype=bool)
    mu0 = benchmark.shear_modulus()

    for i in range(N):
        try:
            vertices, faces = build_structured_mesh(I1_2d, I2_2d,
                                                      W_generated_2d[i], mask)
            model = ConstitutiveMeshModel(vertices, faces, mu0=mu0)
        except DEGENERATE_MESH_ERRORS:
            continue
        built[i] = True

        for k, lam in enumerate(lam_test):
            # Invariants for this deformation mode
            I1_val, I2_val = mode_invariants(mode, lam)
            if model.tri.find_simplex(np.array([[I1_val, I2_val]]))[0] >= 0:
                in_hull[k] = True
            elif not legacy_out_of_hull:
                continue   # outside the mesh hull: not scored

            # Query mesh for energy derivatives
            _, dW1, dW2 = model.query(I1_val, I2_val)

            # Nominal stress from derivatives (shared chain rule)
            P_ensemble[i, k] = nominal_stress_from_invariants(
                dW1, dW2, lam, mode)

    # Stats
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN (out-of-hull) columns
        P_mean = np.nanmean(P_ensemble, axis=0)
        P_std = np.nanstd(P_ensemble, axis=0)
    scored = np.ones_like(in_hull) if legacy_out_of_hull else in_hull
    invalid = ~built | ~np.all(np.isfinite(P_ensemble[:, scored]), axis=1)

    # Separate interpolation (lam <= 2.5) and extrapolation (lam > 2.5)
    interp_mask = lam_test <= 2.5
    extrap_mask = lam_test > 2.5

    def _max_rel_err(sel):
        sel = sel & scored
        if not sel.any() or invalid.any():
            return float('nan')
        return float(np.abs(P_mean[sel] - P_true[sel]).max() / P_scale)

    E_P_interp = _max_rel_err(interp_mask)
    E_P_extrap = _max_rel_err(extrap_mask)

    return {
        "E_P_interp": E_P_interp,
        "E_P_extrap": E_P_extrap,
        "P_true": P_true,
        "P_mean": P_mean,
        "P_std": P_std,
        "P_ensemble": P_ensemble,
        "lam_test": lam_test,
        "in_hull": in_hull if built.any() else None,
        "n_out_of_hull": int((~in_hull).sum()) if built.any() else None,
        "invalid_members": int(invalid.sum()),
        "mesh_failures": int((~built).sum()),
    }


def evaluate_gradient_discontinuity(W_2d, mask, obs_mask_2d):
    """
    Phase 3 metric: Gradient Discontinuity Index (GDI).

    Measures gradient variability at observation vertices vs random vertices.
    High GDI_obs / GDI_rand indicates tearing from hard replacement.

    Args:
        W_2d: (64, 64) generated W landscape
        mask: (64, 64) domain mask
        obs_mask_2d: (64, 64) observation mask

    Returns:
        dict with GDI_obs, GDI_rand, ratio
    """
    ny, nx = mask.shape

    # Compute FD gradients at each valid interior point.
    dW_dI1 = np.full((ny, nx), np.nan)
    dW_dI2 = np.full((ny, nx), np.nan)

    for gi in range(1, ny - 1):
        for gj in range(nx):
            if mask[gi, gj] and mask[gi - 1, gj] and mask[gi + 1, gj]:
                dW_dI1[gi, gj] = (W_2d[gi + 1, gj] - W_2d[gi - 1, gj]) / 2.0

    for gi in range(ny):
        for gj in range(1, nx - 1):
            if mask[gi, gj] and mask[gi, gj - 1] and mask[gi, gj + 1]:
                dW_dI2[gi, gj] = (W_2d[gi, gj + 1] - W_2d[gi, gj - 1]) / 2.0

    finite_grad = np.isfinite(dW_dI1) & np.isfinite(dW_dI2) & mask
    if not finite_grad.any():
        return {
            "GDI_obs": 0.0,
            "GDI_rand": 0.0,
            "ratio": 1.0,
            "status": "insufficient_data",
        }

    grad_mag = np.sqrt(dW_dI1[finite_grad] ** 2 + dW_dI2[finite_grad] ** 2)
    mean_grad = float(np.mean(grad_mag))
    if (not np.isfinite(mean_grad)) or mean_grad < 1e-10:
        return {
            "GDI_obs": 0.0,
            "GDI_rand": 0.0,
            "ratio": 1.0,
            "status": "insufficient_data",
        }

    def local_gradient_variability(locs):
        """Compute mean normalized gradient std in 3x3 neighborhood of given locations."""
        gdi_vals = []
        for gi, gj in locs:
            neighborhood_grads = []
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    ni, nj = gi + di, gj + dj
                    if 0 <= ni < ny and 0 <= nj < nx and finite_grad[ni, nj]:
                        neighborhood_grads.append((dW_dI1[ni, nj], dW_dI2[ni, nj]))
            if len(neighborhood_grads) >= 3:
                ng = np.array(neighborhood_grads)
                gdi_vals.append(float(ng.std(axis=0).mean()))
        if not gdi_vals:
            return np.nan
        return float(np.mean(gdi_vals) / mean_grad)

    # Observation locations
    obs_locs = list(zip(*np.where(obs_mask_2d > 0.5)))
    GDI_obs = local_gradient_variability(obs_locs) if obs_locs else np.nan

    # Random non-observation interior locations
    interior_mask = mask & (~obs_mask_2d.astype(bool)) & finite_grad
    interior_mask[0, :] = False
    interior_mask[-1, :] = False
    interior_mask[:, 0] = False
    interior_mask[:, -1] = False
    interior = np.argwhere(interior_mask)

    n_rand = min(len(interior), max(len(obs_locs) * 5, 50))
    if n_rand > 0:
        rng = np.random.default_rng(42)
        rand_idx = rng.choice(len(interior), size=n_rand, replace=False)
        rand_locs = [(interior[k, 0], interior[k, 1]) for k in rand_idx]
        GDI_rand = local_gradient_variability(rand_locs)
    else:
        GDI_rand = np.nan

    if not np.isfinite(GDI_obs) or not np.isfinite(GDI_rand):
        return {
            "GDI_obs": 0.0 if not np.isfinite(GDI_obs) else float(GDI_obs),
            "GDI_rand": 0.0 if not np.isfinite(GDI_rand) else float(GDI_rand),
            "ratio": 1.0,
            "status": "insufficient_data",
        }

    ratio = float(GDI_obs / max(GDI_rand, 1e-10))
    return {
        "GDI_obs": float(GDI_obs),
        "GDI_rand": float(GDI_rand),
        "ratio": ratio,
        "status": "ok",
    }


# ============================================================
# Gate-check summary
# ============================================================

PHASE2_GATES = {
    "B1": {"E_W": 0.05, "E_P_interp": 0.03},
    "B2": {"E_W": 0.05, "E_P_interp": 0.03},
    "B3": {"E_W": 0.15, "E_P_interp": 0.10},
    "B4": {"E_W": 0.15, "E_P_interp": 0.10},
    "B5": {"E_W": 0.15, "E_P_interp": 0.15},
}


def check_phase2_gates(results_dict):
    """
    Check Phase 2 gate criteria against benchmark results.

    Args:
        results_dict: {benchmark_id: {"E_W": ..., "E_P_interp": ..., ...}}

    Returns:
        (all_pass, report_lines)
    """
    all_pass = True
    lines = []

    for bm_id, gates in PHASE2_GATES.items():
        if bm_id not in results_dict:
            lines.append(f"  {bm_id}: MISSING")
            all_pass = False
            continue

        r = results_dict[bm_id]
        pass_all = True
        detail = []

        for metric, threshold in gates.items():
            val = r.get(metric, float('inf'))
            ok = val <= threshold
            status = "OK" if ok else "FAIL"
            detail.append(f"{metric}={val:.4f} (thr={threshold}, {status})")
            if not ok:
                pass_all = False
                all_pass = False

        status = "PASS" if pass_all else "FAIL"
        lines.append(f"  {bm_id}: {status} — {'; '.join(detail)}")

    return all_pass, lines


# ============================================================
# CLI: run benchmarks against a checkpoint
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run benchmark evaluation suite"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--db_path", type=str, required=True)
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--n_steps", type=int, default=10)
    parser.add_argument("--benchmarks", type=str, nargs="+",
                        default=["B1", "B2", "B3", "B4", "B5"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--legacy_out_of_hull", action="store_true",
                        help="Score stress points outside the mesh hull with the nearest vertex's "
                             "gradient (the scoring before 2026-10-15)")
    args = parser.parse_args()

    from generate_flow import generate_ensemble

    db = np.load(args.db_path)
    rep = infer_representation(db, os.path.dirname(os.path.abspath(args.db_path)))
    if rep != "invariant":
        raise SystemExit(f"benchmark_suite: {args.db_path} is a {rep} database; the benchmark "
                         "energies W(I1, I2) and metrics need an (I1, I2) database")
    mask = db["admissibility_mask"]
    I1_2d = db["I1_2d"]
    I2_2d = db["I2_2d"]

    results_all = {}

    for bm_id in args.benchmarks:
        print(f"\n{'='*60}")
        print(f"Benchmark {bm_id}")
        print(f"{'='*60}")

        bm = get_benchmark(bm_id)
        exp = generate_synthetic_experiment(bm)

        print(f"Model: {bm.name}")
        print(f"mu0 = {bm.shear_modulus():.4f}")
        print(f"Experiment: 5 uniaxial points at lam=[1.0, 1.2, 1.5, 2.0, 2.5]")

        res = generate_ensemble(
            args.checkpoint, args.db_path, exp,
            n_samples=args.n_samples,
            sampling_method='conditioned',
            n_steps=args.n_steps,
            device=args.device,
        )

        W_valid = res["W_valid"]
        if len(W_valid) == 0:
            print("  WARNING: No admissible samples generated!")
            results_all[bm_id] = {"E_W": float('inf'), "E_P_interp": float('inf')}
            continue

        # Evaluate
        w_metrics = evaluate_W_recovery(W_valid, bm, mask, I1_2d, I2_2d)
        p_metrics = evaluate_stress_recovery(W_valid, bm, mask, I1_2d, I2_2d,
                                             legacy_out_of_hull=args.legacy_out_of_hull)

        print(f"\n  E_W = {w_metrics['E_W']:.4f}")
        print(f"  CoV = {w_metrics['CoV']:.4f}")
        print(f"  E_P interp = {p_metrics['E_P_interp']:.4f}")
        print(f"  E_P extrap = {p_metrics['E_P_extrap']:.4f}")
        print(f"  stress points outside the mesh hull (not scored): {p_metrics['n_out_of_hull']}, "
              f"invalid members: {p_metrics['invalid_members']}")
        print(f"  Acceptance rate = {res['filter_stats']['acceptance_rate']:.2%}")

        results_all[bm_id] = {
            "E_W": w_metrics["E_W"],
            "E_P_interp": p_metrics["E_P_interp"],
            "E_P_extrap": p_metrics["E_P_extrap"],
            "CoV": w_metrics["CoV"],
            "acceptance_rate": res["filter_stats"]["acceptance_rate"],
        }

    # Gate check
    print(f"\n{'='*60}")
    print("Phase 2 Gate Check")
    print(f"{'='*60}")
    all_pass, report = check_phase2_gates(results_all)
    for line in report:
        print(line)
    print(f"\nOverall: {'PASS — ready for Phase 3' if all_pass else 'FAIL — debug needed'}")
