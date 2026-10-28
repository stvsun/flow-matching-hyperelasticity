"""
Convert experimental stress-strain data to conditioning observations
on the (I1, I2) grid.

Supports:
  - Uniaxial tension/compression
  - Pure shear
  - Equibiaxial tension
  - General biaxial (lambda1, lambda2 specified)

Input format: arrays of (stretch, nominal_stress) or (stretch, Cauchy_stress).
Output: sparse observations on the grid for flow-matching conditioning.
"""

import os
import re
import numpy as np
try:
    from scipy.integrate import cumulative_trapezoid
except ImportError:  # SciPy<1.4 compatibility
    from scipy.integrate import cumtrapz as cumulative_trapezoid


from flow_utils import infer_representation
from stress_formulas import mode_stretches, mode_invariants, mode_coords, MODES  # noqa: F401


# ============================================================
# Deformation mode -> grid coordinate mapping (thin wrappers over
# stress_formulas, kept for backward compatibility)
# ============================================================

def uniaxial_invariants(lam):
    """Uniaxial tension/compression (incompressible): (I1, I2)."""
    return mode_invariants("uniaxial", np.asarray(lam, dtype=np.float64))


def pure_shear_invariants(lam):
    """Pure shear (incompressible): I1 == I2."""
    return mode_invariants("pure_shear", np.asarray(lam, dtype=np.float64))


def equibiaxial_invariants(lam):
    """Equibiaxial tension (incompressible): (I1, I2)."""
    return mode_invariants("equibiaxial", np.asarray(lam, dtype=np.float64))


def uniaxial_principal(lam):
    """Uniaxial (incompressible): (λ1, λ3) = (λ, 1/sqrt(λ))."""
    l1, _, l3 = mode_stretches("uniaxial", np.asarray(lam, dtype=np.float64)); return l1, l3


def pure_shear_principal(lam):
    """Pure shear (incompressible): (λ1, λ3) = (λ, 1/λ)."""
    l1, _, l3 = mode_stretches("pure_shear", np.asarray(lam, dtype=np.float64)); return l1, l3


def equibiaxial_principal(lam):
    """Equibiaxial (incompressible): (λ1, λ3) = (λ, 1/λ^2)."""
    l1, _, l3 = mode_stretches("equibiaxial", np.asarray(lam, dtype=np.float64)); return l1, l3


def general_biaxial_invariants(lam1, lam2):
    """General biaxial (incompressible): lambda3 = 1 / (lam1 * lam2)."""
    lam3 = 1.0 / (lam1 * lam2)
    I1 = lam1**2 + lam2**2 + lam3**2
    I2 = lam1**2 * lam2**2 + lam2**2 * lam3**2 + lam3**2 * lam1**2
    return I1, I2


# ============================================================
# Stress -> Energy integration
# ============================================================

# Work conjugate factor: dW = P1 dλ1 + P2 dλ2 + P3 dλ3 along each path.
# Uniaxial and pure shear do work in one direction; equibiaxial in two.
WORK_FACTOR = {"uniaxial": 1.0, "pure_shear": 1.0, "equibiaxial": 2.0}

# Neo-Hookean nominal-stress shapes P/μ along each path (small-strain slopes 3μ, 4μ, 6μ).
NH_SHAPE = {
    "uniaxial":    lambda l: l - l ** -2.0,
    "pure_shear":  lambda l: l - l ** -3.0,
    "equibiaxial": lambda l: l - l ** -5.0,
}


def _sorted_unique(lam, P):
    lam = np.asarray(lam, dtype=np.float64); P = np.asarray(P, dtype=np.float64)
    order = np.argsort(lam, kind="stable")
    ls, Ps = lam[order], P[order]
    keep = np.concatenate([[True], np.diff(ls) > 1e-12])
    if not keep.all():
        # average duplicated stretches
        u, inv = np.unique(np.round(ls, 10), return_inverse=True)
        Pu = np.array([Ps[inv == k].mean() for k in range(len(u))])
        ls, Ps = u, Pu
    return ls, Ps


def energy_interpolant(lam, P, mode="uniaxial", method="pchip"):
    """
    Callable W(λ) = factor · ∫_1^λ P(λ') dλ' built from measured (λ, P).

    method="pchip": monotone cubic interpolant of P integrated exactly
    (scipy PchipInterpolator); "trapz": cumulative trapezoid, linearly
    interpolated between samples. The undeformed anchor (λ=1, P=0) is added
    when absent so W(1) = 0 exactly.
    """
    ls, Ps = _sorted_unique(lam, P)
    if not np.any(np.abs(ls - 1.0) < 1e-9):
        ls = np.concatenate([[1.0], ls]); Ps = np.concatenate([[0.0], Ps])
        order = np.argsort(ls); ls, Ps = ls[order], Ps[order]
    factor = WORK_FACTOR[mode]
    if method == "pchip" and len(ls) >= 2:
        from scipy.interpolate import PchipInterpolator
        F = PchipInterpolator(ls, Ps, extrapolate=True).antiderivative()
        F1 = float(F(1.0))
        return lambda x: factor * (F(np.asarray(x, dtype=np.float64)) - F1)
    W_c = cumulative_trapezoid(Ps, ls, initial=0.0)
    W_c = W_c - W_c[int(np.argmin(np.abs(ls - 1.0)))]
    return lambda x: factor * np.interp(np.asarray(x, dtype=np.float64), ls, W_c)


def nominal_stress_to_energy(lam, P, mode="uniaxial", method="pchip"):
    """
    Strain energy at the measured stretches, W(λ) = factor · ∫_1^λ P dλ'
    with W(1) = 0 (factor = 2 for equibiaxial, where two directions do work).
    """
    lam = np.asarray(lam, dtype=np.float64)
    return energy_interpolant(lam, P, mode=mode, method=method)(lam)


def cauchy_stress_to_nominal(lam, sigma, mode='uniaxial'):
    """
    Convert Cauchy stress to nominal stress.

    P_11 = sigma_11 * (lambda2*lambda3) = sigma_11 / lam for all three
    incompressible modes (uniaxial, pure shear, equibiaxial per axis).
    """
    if mode in ('uniaxial', 'equibiaxial', 'pure_shear'):
        return sigma / lam
    raise ValueError(f"Unknown mode: {mode}")


def engineering_stress_to_nominal(eng_stress):
    """Engineering stress = nominal stress for 1D loading."""
    return eng_stress


def estimate_mu0_nh_fit(lam, P, mode="uniaxial", window=0.10):
    """
    Small-strain shear modulus from a least-squares fit of the mode's
    Neo-Hookean stress shape (exact for Neo-Hookean in every mode; its λ→1
    limit is the classical slope/3, slope/4, slope/6 rule). The window is
    widened only when it holds fewer than two points. Returns None when no
    tensile point exists.
    """
    lam = np.asarray(lam, dtype=np.float64); P = np.asarray(P, dtype=np.float64)
    shape = NH_SHAPE[mode]
    sel = None
    for w in (window, 0.15, 0.25, 0.5, 1.0, np.inf):
        cand = (lam > 1.0 + 1e-9) & (lam <= 1.0 + w)
        if cand.sum() >= 2 or (cand.sum() >= 1 and w >= 0.5):
            sel = cand; break
    if sel is None or not sel.any():
        return None
    p = shape(lam[sel]); den = float((p * p).sum())
    if den <= 0:
        return None
    return max(float((P[sel] * p).sum() / den), 1e-6)


def estimate_mu0_legacy(lam, P):
    """Pre-audit estimator: slope/3 of a linear fit over |λ−1| < 0.5 (any mode)."""
    lam = np.asarray(lam, dtype=np.float64); P = np.asarray(P, dtype=np.float64)
    near_ref = np.abs(lam - 1.0) < 0.5
    if near_ref.sum() >= 2:
        slope = np.polyfit(lam[near_ref] - 1.0, P[near_ref], 1)[0]
        return max(slope / 3.0, 1e-6)
    nonzero = np.abs(P) > 1e-12
    if nonzero.any():
        idx = np.where(nonzero)[0][0]
        return max(abs(P[idx]) / (3.0 * abs(lam[idx] - 1.0) + 1e-12), 1e-6)
    return 1.0


# ============================================================
# Main conversion pipeline
# ============================================================

class ExperimentalDataConverter:
    """
    Convert experimental stress-strain data to (x1, x2, W) observations on
    the database grid, in either representation.

    Example usage:
        converter = ExperimentalDataConverter("hyperelastic_database/hyperelastic_db.npz")
        obs = converter.from_uniaxial(
            stretch=np.array([1.0, 1.2, 1.5, 2.0, 2.5]),
            stress=np.array([0.0, 0.5, 1.2, 2.8, 5.1]),
            stress_type='nominal')          # or 'cauchy' or 'engineering'
        # obs contains: I1, I2 (grid coords), W values, grid indices, 2D arrays
    """

    def __init__(self, db_path, norm_params=None, representation=None,
                 mu0_method="nh_fit", mu0_override=None, mu0_window=0.10,
                 energy_method="pchip", max_snap_px=None):
        """
        Args:
            db_path: path to hyperelastic_db.npz
            norm_params: dict with 'w_mean', 'w_std', 'transform_log' from training.
            representation: "invariant" or "principal_stretch" (auto-detected if None).
            mu0_method: "nh_fit" (mode-aware small-strain fit) or "legacy_slope".
            mu0_override: use this shear modulus instead of estimating one.
            mu0_window: small-strain window (λ − 1) for the fit.
            energy_method: "pchip" or "trapz" for the stress → energy integral.
            max_snap_px: drop observations whose nearest admissible pixel is
                         farther than this many grid steps from the exact path
                         point (None keeps everything).
        """
        db = np.load(db_path)
        self.I1_grid = db["I1_grid"]  # (N,) — holds I1 or λ1 depending on representation
        self.I2_grid = db["I2_grid"]  # (N,) — holds I2 or λ3
        self.I1_2d = db["I1_2d"]      # (N, N)
        self.I2_2d = db["I2_2d"]      # (N, N)
        self.mask = db["admissibility_mask"]  # (N, N)
        self.I1_flat = db["I1_flat"]   # (n_pts,)
        self.I2_flat = db["I2_flat"]   # (n_pts,)
        self.representation = (representation if representation is not None
                               else infer_representation(db, os.path.dirname(db_path)))
        self.norm_params = norm_params
        self.mu0_method = mu0_method
        self.mu0_override = mu0_override
        self.mu0_window = float(mu0_window)
        self.energy_method = energy_method
        self.max_snap_px = max_snap_px
        assert self.mask.shape[0] == self.mask.shape[1], \
            f"Expected square admissibility mask, got {self.mask.shape}"
        self.grid_size = int(self.mask.shape[0])
        self._h1 = float(np.max(np.abs(np.diff(self.I1_grid))))
        self._h2 = float(np.max(np.abs(np.diff(self.I2_grid))))

    def _mode_coords(self, mode, lam):
        """(x1, x2) grid coordinates of a path point in this converter's representation."""
        return mode_coords(mode, np.asarray(lam, dtype=np.float64), self.representation)

    def set_norm_params(self, norm_params):
        """Set normalization parameters from training checkpoint."""
        self.norm_params = norm_params

    def _find_nearest_grid_point(self, x1_val, x2_val):
        """Nearest admissible grid point to (x1, x2)."""
        i_idx = int(np.argmin(np.abs(self.I1_grid - x1_val)))
        j_idx = int(np.argmin(np.abs(self.I2_grid - x2_val)))
        if self.mask[i_idx, j_idx]:
            return i_idx, j_idx, True
        valid_i, valid_j = np.where(self.mask)
        dists = (((self.I1_2d[valid_i, valid_j] - x1_val) / self._h1) ** 2 +
                 ((self.I2_2d[valid_i, valid_j] - x2_val) / self._h2) ** 2)
        nearest = int(np.argmin(dists))
        return int(valid_i[nearest]), int(valid_j[nearest]), True

    def _estimate_mu0(self, lam, P, mode="uniaxial"):
        """Shear modulus for normalisation (see mu0_method)."""
        if self.mu0_override is not None:
            return float(self.mu0_override)
        if self.mu0_method == "legacy_slope":
            return estimate_mu0_legacy(lam, P)
        mu = estimate_mu0_nh_fit(lam, P, mode=mode, window=self.mu0_window)
        return mu if mu is not None else estimate_mu0_legacy(lam, P)

    def _estimate_mu0_joint(self, tests):
        """One shear modulus from several modes: equal-weight mean of the
        per-mode small-strain fits (a pooled least squares would be dominated
        by the equibiaxial shape, the mode that softens earliest)."""
        if self.mu0_override is not None:
            return float(self.mu0_override)
        if self.mu0_method == "legacy_slope":
            lam_all = np.concatenate([t[1] for t in tests]); P_all = np.concatenate([t[2] for t in tests])
            return estimate_mu0_legacy(lam_all, P_all)
        vals = [estimate_mu0_nh_fit(lam, P, mode=mode, window=self.mu0_window) for mode, lam, P in tests]
        vals = [v for v in vals if v is not None]
        if not vals:
            lam_all = np.concatenate([t[1] for t in tests]); P_all = np.concatenate([t[2] for t in tests])
            return estimate_mu0_legacy(lam_all, P_all)
        return float(np.mean(vals))

    def _normalize_W(self, W, mu0):
        """Apply the same normalization used during training."""
        W_norm = W / mu0
        if self.norm_params is not None:
            if self.norm_params.get("transform_log", False):
                W_norm = np.log1p(W_norm)
            W_norm = (W_norm - self.norm_params["w_mean"]) / (
                self.norm_params["w_std"] + 1e-8
            )
        return W_norm

    def _to_nominal(self, lam, sig, stress_type, mode):
        if stress_type == 'cauchy':
            return cauchy_stress_to_nominal(lam, sig, mode=mode)
        if stress_type == 'engineering':
            return engineering_stress_to_nominal(sig)
        return sig

    def _from_single_mode(self, mode, stretch, stress, stress_type):
        lam = np.array(stretch, dtype=np.float64)
        P = self._to_nominal(lam, np.array(stress, dtype=np.float64), stress_type, mode)
        W_fn = energy_interpolant(lam, P, mode=mode, method=self.energy_method)
        W = W_fn(lam)
        mu0 = self._estimate_mu0(lam, P, mode=mode)
        x1, x2 = self._mode_coords(mode, lam)
        return self._build_observations(x1, x2, W, mu0, lam=lam,
                                        modes=[mode] * len(lam), W_fns=[W_fn] * len(lam))

    def from_uniaxial(self, stretch, stress, stress_type='nominal'):
        """
        Convert uniaxial test data to grid observations.

        Returns dict with keys: 'I1', 'I2' (grid coords), 'W_raw', 'W_normalized',
        'mu0', 'grid_i', 'grid_j', 'obs_W_2d', 'obs_mask_2d', 'n_observations',
        'lam_star', 'snap_dist_px', 'modes'.
        """
        return self._from_single_mode("uniaxial", stretch, stress, stress_type)

    def from_pure_shear(self, stretch, stress, stress_type='nominal'):
        """Convert pure shear test data."""
        return self._from_single_mode("pure_shear", stretch, stress, stress_type)

    def from_equibiaxial(self, stretch, stress, stress_type='nominal'):
        """Convert equibiaxial test data (energy = 2 ∫ P dλ)."""
        return self._from_single_mode("equibiaxial", stretch, stress, stress_type)

    def from_multiple_tests(self, test_list):
        """
        Combine observations from multiple tests.

        Args:
            test_list: list of dicts with keys 'mode', 'stretch', 'stress',
                       optional 'stress_type'.
        """
        tests, all_x1, all_x2, all_W, all_lam, all_modes, all_fns = [], [], [], [], [], [], []
        for test in test_list:
            mode = test['mode']
            lam = np.array(test['stretch'], dtype=np.float64)
            P = self._to_nominal(lam, np.array(test['stress'], dtype=np.float64),
                                 test.get('stress_type', 'nominal'), mode)
            W_fn = energy_interpolant(lam, P, mode=mode, method=self.energy_method)
            x1, x2 = self._mode_coords(mode, lam)
            tests.append((mode, lam, P))
            all_x1.append(x1); all_x2.append(x2); all_W.append(W_fn(lam)); all_lam.append(lam)
            all_modes += [mode] * len(lam); all_fns += [W_fn] * len(lam)
        mu0 = self._estimate_mu0_joint(tests)
        return self._build_observations(np.concatenate(all_x1), np.concatenate(all_x2),
                                        np.concatenate(all_W), mu0, lam=np.concatenate(all_lam),
                                        modes=all_modes, W_fns=all_fns)

    def _snap_correction(self, k, gi, gj, lam, modes, W_fns):
        """Re-evaluate W at the path point nearest the snapped pixel centre."""
        mode, fn = modes[k], W_fns[k]
        c1, c2 = float(self.I1_2d[gi, gj]), float(self.I2_2d[gi, gj])
        lam0 = float(lam[k])
        grid = np.linspace(max(0.5, lam0 - 0.5), lam0 + 0.5, 2001)
        x1, x2 = self._mode_coords(mode, grid)
        d = np.sqrt(((np.asarray(x1) - c1) / self._h1) ** 2 + ((np.asarray(x2) - c2) / self._h2) ** 2)
        kk = int(np.argmin(d))
        return float(grid[kk]), float(d[kk]), float(fn(grid[kk]))

    def _build_observations(self, I1, I2, W, mu0, lam=None, modes=None, W_fns=None):
        """
        Map (x1, x2, W) observations to the grid: snap each point to the nearest
        admissible pixel, keep one observation per pixel (the closest), and
        when the path is known move the energy value to the path point nearest
        the pixel centre so the pixel does not carry an off-path value.
        """
        I1 = np.asarray(I1, dtype=np.float64); I2 = np.asarray(I2, dtype=np.float64)
        W = np.asarray(W, dtype=np.float64)
        n_obs = len(I1)
        grid_i = np.zeros(n_obs, dtype=int); grid_j = np.zeros(n_obs, dtype=int)
        for k in range(n_obs):
            gi, gj, _ = self._find_nearest_grid_point(I1[k], I2[k])
            grid_i[k] = gi; grid_j[k] = gj

        unique_ij = {}
        for k in range(n_obs):
            key = (grid_i[k], grid_j[k])
            dist = (((I1[k] - self.I1_2d[key]) / self._h1) ** 2 +
                    ((I2[k] - self.I2_2d[key]) / self._h2) ** 2)
            if key not in unique_ij or dist < unique_ij[key][1]:
                unique_ij[key] = (k, dist)
        keep_idx = sorted(v[0] for v in unique_ij.values())

        lam_star = np.full(len(keep_idx), np.nan); snap_px = np.full(len(keep_idx), np.nan)
        W_kept = W[keep_idx].copy()
        if lam is not None and modes is not None and W_fns is not None:
            for r, k in enumerate(keep_idx):
                ls, dpx, Wc = self._snap_correction(k, grid_i[k], grid_j[k], lam, modes, W_fns)
                lam_star[r] = ls; snap_px[r] = dpx; W_kept[r] = Wc
            if self.max_snap_px is not None:
                ok = snap_px <= float(self.max_snap_px)
                keep_idx = [k for k, o in zip(keep_idx, ok) if o]
                lam_star, snap_px, W_kept = lam_star[ok], snap_px[ok], W_kept[ok]

        I1k, I2k = I1[keep_idx], I2[keep_idx]
        gi_k, gj_k = grid_i[keep_idx], grid_j[keep_idx]
        W_normalized = self._normalize_W(W_kept, mu0)

        obs_W_2d = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        obs_mask_2d = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        for r in range(len(keep_idx)):
            obs_W_2d[gi_k[r], gj_k[r]] = W_normalized[r]
            obs_mask_2d[gi_k[r], gj_k[r]] = 1.0

        return {
            "I1": I1k, "I2": I2k,
            "W_raw": W_kept, "W_normalized": W_normalized, "mu0": mu0,
            "grid_i": gi_k, "grid_j": gj_k,
            "obs_W_2d": obs_W_2d, "obs_mask_2d": obs_mask_2d,
            "n_observations": len(keep_idx),
            "lam_star": lam_star, "snap_dist_px": snap_px,
            "modes": [modes[k] for k in keep_idx] if modes is not None else None,
            "representation": self.representation,
        }


# ============================================================
# Convenience: load from CSV
# ============================================================

def _csv_is_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def load_experiment_csv(filepath, mode='uniaxial', stress_type='nominal', strain=None,
                        legacy=False):
    """
    Load one test from a CSV of rows (x, stress[, ...]), x the stretch λ or the
    engineering strain λ − 1, after an optional header line (a first line
    whose first two fields are numbers is data). Blank and '#' comment lines
    are skipped; a '#' column-name line right before headerless data is read
    as the header: as many comma fields as the data rows and a first field
    starting with strain / stretch / eps / ε / lam / λ, optionally after
    'eng' / 'eng.' / 'engineering' / 'nominal' (e.g. '# strain, stress',
    '# strain [-], stress [MPa]'); any other '#' line (a description such as
    '# Treloar (1944) stress-strain data, uniaxial tension') names nothing.

    strain: True = x is strain, False = x is stretch, None (default) = from
        the header: a first field containing 'strain' / starting with 'eps'
        or 'ε' is strain, one containing 'stretch' / starting with 'lam' or
        'λ' is stretch. Otherwise (no header, other name) x is strain when it
        holds a value <= 0 (a stretch is positive) or lies in [0, 0.5)
        throughout, else stretch; the choice is printed.
    Rows with a non-finite x or stress are dropped (printed). ValueError for
    fewer than 2 columns (in the header or the data rows), no data row, no
    finite row, or a stretch <= 0.

    legacy=True: the reader before 2026-10-15, bit for bit: the first line is
    always skipped, x is strain only when 0 <= x < 0.5 throughout (a strain
    column reaching 0.5 was read as stretches from 0, giving lambda = 0), a
    single data row raised IndexError and non-finite rows were kept.
    """
    if legacy:
        data = np.genfromtxt(filepath, delimiter=',', skip_header=1)
        if data.shape[1] < 2:
            raise ValueError("CSV must have at least 2 columns (stretch, stress)")
        stretch = data[:, 0]
        stress = data[:, 1]
        # Auto-detect if strain (small values) vs stretch (near 1.0)
        if stretch.max() < 0.5 and stretch.min() >= 0:
            print(f"  Auto-detected engineering strain -> converting to stretch")
            stretch = 1.0 + stretch
        return {'mode': mode, 'stretch': stretch, 'stress': stress, 'stress_type': stress_type}

    with open(filepath, encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    # lines other than blank and '#' comment lines (genfromtxt skips those too)
    rows = [i for i, s in enumerate(lines) if s.strip() and not s.lstrip().startswith("#")]
    if not rows:
        raise ValueError(f"{filepath}: no data rows")
    k = rows[0]
    fields = [s.strip().strip('"\'') for s in lines[k].split(',')]
    if len(fields) < 2:
        raise ValueError(f"{filepath}: CSV must have at least 2 columns (stretch or strain, stress)")
    has_header = not (_csv_is_number(fields[0]) and _csv_is_number(fields[1]))
    head = fields[0] if has_header else ""
    comment_head = False
    if not has_header and k > 0 and lines[k - 1].lstrip().startswith("#"):
        # a column-name row ('# strain, stress', '# strain [-], stress [MPa]'), not a description
        cand = [s.strip().strip('"\'') for s in lines[k - 1].lstrip().lstrip("#").split(",")]
        if len(cand) == len(fields) and re.match(
                r"(eng(ineering)?\.?\s+|nominal\s+)?(strain|stretch|eps|ε|lam|λ)", cand[0], re.I):
            head, comment_head = cand[0], True
    n_rows = len(rows) - int(has_header)
    if n_rows == 0:
        raise ValueError(f"{filepath}: no data rows")
    data = np.genfromtxt(filepath, delimiter=',', skip_header=k + int(has_header))
    if data.ndim == 1 and n_rows == 1:          # a single data row
        data = data.reshape(1, -1)
    if data.ndim != 2 or data.shape[1] < 2:     # one value per data row
        raise ValueError(f"{filepath}: CSV must have at least 2 columns (stretch or strain, stress)")
    x, stress = data[:, 0], data[:, 1]
    finite = np.isfinite(x) & np.isfinite(stress)
    if not finite.all():
        print(f"  {filepath}: dropped {int((~finite).sum())} row(s) with a non-finite value")
        x, stress = x[finite], stress[finite]
    if x.size == 0:
        raise ValueError(f"{filepath}: no row with finite (x, stress)")

    name = head.lower()
    if strain is None:
        if "strain" in name or name.startswith(("eps", "ε")):
            strain, why = True, f"header {head!r}"
        elif "stretch" in name or name.startswith(("lam", "λ")):
            strain, why = False, f"header {head!r}"
        else:
            strain = bool(np.any(x <= 0.0) or (x.max() < 0.5 and x.min() >= 0.0))
            why = ("values: a stretch is positive" if np.any(x <= 0.0) else "values")
            print(f"  {filepath}: first column read as {'strain' if strain else 'stretch'} ({why}; "
                  f"no 'strain' / 'stretch' header). Pass strain=True/False (CLI --first_column) "
                  f"to state it.")
        if comment_head and why.startswith("header"):
            print(f"  {filepath}: first column read as {'strain' if strain else 'stretch'} (from the "
                  f"'#' column-name line {head!r}). Pass strain=True/False (CLI --first_column) "
                  f"to state it.")
    stretch = 1.0 + x if strain else x
    if np.any(stretch <= 0.0):
        raise ValueError(f"{filepath}: stretch <= 0 (min {float(stretch.min()):.4g}) with the first "
                         f"column read as {'strain' if strain else 'stretch'}")

    return {
        'mode': mode,
        'stretch': stretch,
        'stress': stress,
        'stress_type': stress_type,
    }
