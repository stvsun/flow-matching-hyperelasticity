"""
Treloar-Specific Database Curation
====================================
Builds a training database from 20+ hyperelastic models fitted to Treloar's
vulcanized natural rubber data in the literature. Each model family uses
published best-fit parameters as the center, with ±20% perturbation to
create variation.

Key differences from the generic database:
  - I_max = 25.0 (covers lambda up to ~5, matching Treloar's max stretch 4.62)
  - All parameters are calibrated to Treloar's rubber, not random
  - Includes Ogden models (principal stretch formulation, converted to invariant grid)

References:
  Treloar, L.R.G. (1944) Trans. Faraday Soc. 40, 59-70
  Steinmann, Hossain & Possart (2012) Arch. Appl. Mech. 82, 1183-1217
  Marckmann & Verron (2006) Rubber Chem. Technol. 79(5), 835-858

Usage:
  python curate_treloar_db.py --output_dir ./treloar_database --n_per_model 200

Ogden (2026-09-25): ``--ogden_convention stretch`` (default) evaluates the
Ogden families correctly -- W(I1, I2) takes the square roots of the cubic's
roots (they are lambda^2) and the stability check differentiates the native
principal-stretch energy. Before this fix every Ogden sample was rejected
("non-finite derivative at lam=1.001"). ``--ogden_convention legacy``
reproduces the pre-fix database bit for bit (see ``Ogden``), metadata.json
included (the "ogden_convention" key is written only for 'stretch').
"""

import numpy as np
import json, os, argparse, time

# ============================================================
# 1. GRID AND ADMISSIBILITY (same as generic, larger domain)
# ============================================================

def build_admissibility_mask(I1_grid, I2_grid):
    NI1, NI2 = len(I1_grid), len(I2_grid)
    I1, I2 = np.meshgrid(I1_grid, I2_grid, indexing='ij')
    mask = np.zeros((NI1, NI2), dtype=bool)
    for i in range(NI1):
        for j in range(NI2):
            coeffs = [1.0, -I1[i, j], I2[i, j], -1.0]
            roots = np.roots(coeffs)
            if np.all(np.isreal(roots)):
                real_roots = np.real(roots)
                if np.all(real_roots > 1e-12):
                    mask[i, j] = True
    return I1, I2, mask


def build_evaluation_grid(N=64, I_max=25.0):
    I1_grid = np.linspace(3.0, I_max, N)
    I2_grid = np.linspace(3.0, I_max, N)
    I1, I2, mask = build_admissibility_mask(I1_grid, I2_grid)
    I1_flat = I1[mask]
    I2_flat = I2[mask]
    print(f"Grid: {N}x{N} = {N*N} points, I_max={I_max}")
    print(f"Admissible: {mask.sum()} points ({100*mask.sum()/N/N:.1f}%)")
    return I1_grid, I2_grid, I1, I2, mask, I1_flat, I2_flat


# ============================================================
# 2. MODEL BASE CLASS
# ============================================================

class HyperelasticModel:
    def __init__(self, name, params, param_names):
        self.name = name
        self.params = params
        self.param_names = param_names

    def W(self, I1, I2):
        raise NotImplementedError

    def dW_dI1(self, I1, I2, h=1e-7):
        return (self.W(I1 + h, I2) - self.W(I1 - h, I2)) / (2 * h)

    def dW_dI2(self, I1, I2, h=1e-7):
        return (self.W(I1, I2 + h) - self.W(I1, I2 - h)) / (2 * h)

    def shear_modulus(self):
        return 2.0 * (self.dW_dI1(3.0, 3.0) + self.dW_dI2(3.0, 3.0))


# ============================================================
# 3. TRELOAR-FITTED MODEL FAMILIES
# ============================================================

class NeoHookean(HyperelasticModel):
    """Treloar 1943: mu ~ 0.39 MPa"""
    def __init__(self, mu):
        super().__init__("Neo-Hookean", {"mu": mu}, ["mu"])
        self.mu = mu
    def W(self, I1, I2):
        return 0.5 * self.mu * (I1 - 3.0)


class MooneyRivlin(HyperelasticModel):
    """Mooney 1940, fitted to Treloar: C1~0.163, C2~0.001 MPa"""
    def __init__(self, C1, C2):
        super().__init__("Mooney-Rivlin", {"C1": C1, "C2": C2}, ["C1", "C2"])
        self.C1, self.C2 = C1, C2
    def W(self, I1, I2):
        return self.C1 * (I1 - 3.0) + self.C2 * (I2 - 3.0)


class Yeoh(HyperelasticModel):
    """Yeoh 1993, fitted to Treloar: C1=0.163, C2=-0.00098, C3=3.9e-6 MPa"""
    def __init__(self, C1, C2, C3):
        super().__init__("Yeoh", {"C1": C1, "C2": C2, "C3": C3}, ["C1", "C2", "C3"])
        self.C1, self.C2, self.C3 = C1, C2, C3
    def W(self, I1, I2):
        x = I1 - 3.0
        return self.C1 * x + self.C2 * x**2 + self.C3 * x**3


class Gent(HyperelasticModel):
    """Gent 1996, fitted to Treloar: mu=0.39, Jm=83.9"""
    def __init__(self, mu, Jm):
        super().__init__("Gent", {"mu": mu, "Jm": Jm}, ["mu", "Jm"])
        self.mu, self.Jm = mu, Jm
    def W(self, I1, I2):
        x = (I1 - 3.0) / self.Jm
        return np.where(x < 0.99, -0.5 * self.mu * self.Jm * np.log(1.0 - x), 1e10)


class ArrudaBoyce(HyperelasticModel):
    """Arruda & Boyce 1993, fitted to Treloar: mu=0.27, N=26.5"""
    ALPHAS = [0.5, 1.0/20, 11.0/1050, 19.0/7000, 519.0/673750]
    def __init__(self, mu, n_chain):
        super().__init__("Arruda-Boyce", {"mu": mu, "n": n_chain}, ["mu", "n"])
        self.mu, self.n = mu, n_chain
    def W(self, I1, I2):
        w = np.zeros_like(np.asarray(I1, dtype=np.float64))
        for k, alpha in enumerate(self.ALPHAS):
            w += alpha / self.n**k * (I1**( k+1) - 3.0**(k+1))
        return self.mu * w


class GentThomas(HyperelasticModel):
    """Gent & Thomas 1958, fitted to Treloar: C1=0.217, C2=0.0138 MPa"""
    def __init__(self, C1, C2):
        super().__init__("Gent-Thomas", {"C1": C1, "C2": C2}, ["C1", "C2"])
        self.C1, self.C2 = C1, C2
    def W(self, I1, I2):
        return self.C1 * (I1 - 3.0) + self.C2 * np.log(I2 / 3.0)


class Carroll(HyperelasticModel):
    """Carroll 2011, fitted to Treloar: a=0.15, b=3.1e-7, c=0.095"""
    def __init__(self, a, b, c):
        super().__init__("Carroll", {"a": a, "b": b, "c": c}, ["a", "b", "c"])
        self.a, self.b, self.c = a, b, c
    def W(self, I1, I2):
        W_val = self.a * I1 + self.b * I1**4 + self.c * np.sqrt(np.maximum(I2, 0.01))
        W_ref = self.a * 3.0 + self.b * 81.0 + self.c * np.sqrt(3.0)
        return W_val - W_ref


class Isihara(HyperelasticModel):
    """Isihara 1951, fitted to Treloar: C10=0.163, C01=0.001, C20=1e-5"""
    def __init__(self, C10, C01, C20):
        super().__init__("Isihara", {"C10": C10, "C01": C01, "C20": C20}, ["C10", "C01", "C20"])
        self.C10, self.C01, self.C20 = C10, C01, C20
    def W(self, I1, I2):
        x1, x2 = I1 - 3.0, I2 - 3.0
        return self.C10 * x1 + self.C01 * x2 + self.C20 * x1**2


class HainesWilson(HyperelasticModel):
    """Haines & Wilson 1979, fitted to Treloar"""
    def __init__(self, C10, C01, C11, C20, C02):
        super().__init__("Haines-Wilson",
                         {"C10": C10, "C01": C01, "C11": C11, "C20": C20, "C02": C02},
                         ["C10", "C01", "C11", "C20", "C02"])
        self.C10, self.C01, self.C11, self.C20, self.C02 = C10, C01, C11, C20, C02
    def W(self, I1, I2):
        x1, x2 = I1 - 3.0, I2 - 3.0
        return (self.C10*x1 + self.C01*x2 + self.C11*x1*x2 +
                self.C20*x1**2 + self.C02*x2**2)


class HartSmith(HyperelasticModel):
    """Hart-Smith 1966, fitted to Treloar: G=0.39, k1=0.00025, k2=0.015"""
    def __init__(self, G, k1, k2):
        super().__init__("Hart-Smith", {"G": G, "k1": k1, "k2": k2}, ["G", "k1", "k2"])
        self.G, self.k1, self.k2 = G, k1, k2
    def W(self, I1, I2):
        # Hart-Smith: integral form approximated as polynomial
        x = I1 - 3.0
        return self.G * (x + self.k1 * x**2 / 2) + self.k2 * np.log(I2 / 3.0)


class Alexander(HyperelasticModel):
    """Alexander 1968, fitted to Treloar: C1=0.164, C2=0.0014, k=0.032"""
    def __init__(self, C1, C2, k):
        super().__init__("Alexander", {"C1": C1, "C2": C2, "k": k}, ["C1", "C2", "k"])
        self.C1, self.C2, self.k = C1, C2, k
    def W(self, I1, I2):
        return self.C1 * (I1 - 3.0) + self.C2 * (I2 - 3.0) + self.k * (I1 - 3.0)**2


class PucciSaccomandi(HyperelasticModel):
    """Pucci & Saccomandi 2002, fitted to Treloar: mu=0.27, Jm=90"""
    def __init__(self, mu, Jm):
        super().__init__("Pucci-Saccomandi", {"mu": mu, "Jm": Jm}, ["mu", "Jm"])
        self.mu, self.Jm = mu, Jm
    def W(self, I1, I2):
        x = (I1 - 3.0) / self.Jm
        return np.where(x < 0.99, -0.5 * self.mu * self.Jm * np.log(1.0 - x), 1e10)


class LopezPamies(HyperelasticModel):
    """Lopez-Pamies 2010, fitted to Treloar: a1=0.07, m1=1.08, a2=0.30, m2=0.42"""
    def __init__(self, a1, m1, a2, m2):
        super().__init__("Lopez-Pamies", {"a1": a1, "m1": m1, "a2": a2, "m2": m2},
                         ["a1", "m1", "a2", "m2"])
        self.a1, self.m1, self.a2, self.m2 = a1, m1, a2, m2
    def W(self, I1, I2):
        # Generalized model: sum of terms 3*ai/2/mi * (I1^mi/3^mi - 1)
        w = 1.5 * self.a1 / self.m1 * ((I1 / 3.0)**self.m1 - 1.0)
        w += 1.5 * self.a2 / self.m2 * ((I2 / 3.0)**self.m2 - 1.0)
        return w


OGDEN_CONVENTIONS = ("stretch", "legacy")

# Imaginary parts up to this fraction of the largest root count as round-off.
# The uniaxial and equibiaxial paths have a double eigenvalue of C, i.e. they
# lie on the boundary of the (I1, I2) domain, and np.roots returns the double
# root as a conjugate pair with |Im| ~ 1e-9..3e-7 there (uniaxial lambda = 3:
# 4.8e-9; equibiaxial lambda = 4: 2.9e-7 against a root of 16).
_OGDEN_ROOT_IMAG_RTOL = 1e-6


class Ogden(HyperelasticModel):
    """Ogden 1972. N-term model in principal stretches.
    Evaluated on (I1, I2) grid by solving cubic for stretches.
    Treloar N=3 fit: mu=[0.617, 0.00118, -0.00981], alpha=[1.3, 5.0, -2.0]

    ``convention`` selects how the invariant interface is evaluated. The roots
    of t^3 - I1 t^2 + I2 t - 1 are the eigenvalues of C = F^T F, i.e. the
    SQUARED principal stretches.

      'stretch' (default, fixed 2026-09-25): W(I1, I2) uses their square
          roots, accepts roots whose imaginary parts are round-off (see
          _OGDEN_ROOT_IMAG_RTOL), and ``principal_native`` is True, so the
          curation stability checks differentiate the native principal-stretch
          energy (``nominal_stress``) instead of finite-differencing
          W(I1, I2) across the boundary of the invariant domain.
      'legacy': the pre-2026-09-25 code, bit for bit. The roots (lambda^2)
          are used as if they were stretches, any non-zero imaginary part
          gives NaN, and the stability checks go through dW/dI1, dW/dI2,
          which rejects every Ogden sample ('non-finite ... at lam=1.001').
    """
    def __init__(self, mu_list, alpha_list, convention="stretch"):
        if convention not in OGDEN_CONVENTIONS:
            raise ValueError(f"convention must be one of {OGDEN_CONVENTIONS}, got {convention!r}")
        n = len(mu_list)
        params = {}
        pnames = []
        for k in range(n):
            params[f"mu{k+1}"] = mu_list[k]
            params[f"alpha{k+1}"] = alpha_list[k]
            pnames.extend([f"mu{k+1}", f"alpha{k+1}"])
        super().__init__(f"Ogden-{n}", params, pnames)
        self.mu_list = np.array(mu_list)
        self.alpha_list = np.array(alpha_list)
        self.convention = convention
        # Principal-stretch-native family: the stability checks in both
        # curation scripts use nominal_stress() when this is True.
        self.principal_native = (convention == "stretch")

    def shear_modulus(self):
        """Analytical: mu = 0.5 * sum(mu_k * alpha_k) for Ogden models."""
        return 0.5 * np.sum(self.mu_list * self.alpha_list)

    def W_principal(self, l1, l2, l3):
        """Native energy sum_k mu_k/alpha_k (l1^a_k + l2^a_k + l3^a_k - 3)."""
        l1, l2, l3 = (np.asarray(x, dtype=np.float64) for x in (l1, l2, l3))
        w = np.zeros(np.broadcast(l1, l2, l3).shape)
        for mu_k, alpha_k in zip(self.mu_list, self.alpha_list):
            w = w + mu_k / alpha_k * (l1**alpha_k + l2**alpha_k + l3**alpha_k - 3.0)
        return w

    def nominal_stress(self, mode, lams):
        """Analytic nominal stress P = dW/dlambda (equibiaxial: half of it)
        along an incompressible loading path, in the units of mu_k:

          uniaxial     sum mu_k (lam^(a_k-1) - lam^(-a_k/2-1))
          pure_shear   sum mu_k (lam^(a_k-1) - lam^(-a_k-1))
          equibiaxial  sum mu_k (lam^(a_k-1) - lam^(-2a_k-1))

        Same convention as stress_paths._ogden_principal_stress (which is a
        central difference of the same energy)."""
        lams = np.asarray(lams, dtype=np.float64)
        expo = {"uniaxial": -0.5, "pure_shear": -1.0, "equibiaxial": -2.0}
        if mode not in expo:
            raise ValueError(f"Unknown mode: {mode}")
        P = np.zeros_like(lams)
        for mu_k, alpha_k in zip(self.mu_list, self.alpha_list):
            P = P + mu_k * (lams**(alpha_k - 1.0) - lams**(expo[mode] * alpha_k - 1.0))
        return P

    def W(self, I1, I2):
        I1 = np.atleast_1d(np.asarray(I1, dtype=np.float64))
        I2 = np.atleast_1d(np.asarray(I2, dtype=np.float64))
        W_out = np.zeros_like(I1)
        legacy = self.convention == "legacy"
        for idx in range(len(I1)):
            i1, i2 = float(I1[idx]), float(I2[idx])
            # At reference config (I1=3, I2=3): all stretches = 1, W = 0 exactly
            if abs(i1 - 3.0) < 1e-10 and abs(i2 - 3.0) < 1e-10:
                W_out[idx] = 0.0
                continue
            coeffs = [1.0, -i1, i2, -1.0]
            roots = np.roots(coeffs)
            if legacy:
                if not np.all(np.isreal(roots)):
                    W_out[idx] = np.nan
                    continue
            elif np.max(np.abs(np.imag(roots))) > _OGDEN_ROOT_IMAG_RTOL * np.max(np.abs(roots)):
                W_out[idx] = np.nan
                continue
            lams = np.sort(np.real(roots))[::-1]
            if np.any(lams <= 0):
                W_out[idx] = np.nan
                continue
            if not legacy:
                lams = np.sqrt(lams)     # eigenvalues of C are lambda_k^2
            w = 0.0
            for mu_k, alpha_k in zip(self.mu_list, self.alpha_list):
                w += mu_k / alpha_k * (lams[0]**alpha_k + lams[1]**alpha_k + lams[2]**alpha_k - 3.0)
            W_out[idx] = w
        return W_out if len(W_out) > 1 else W_out[0]


# ============================================================
# 4. STABILITY CHECKS (same as generic)
# ============================================================

def check_monotone_path_stress(lams, P):
    """Monotonicity criterion of the stability checks applied to precomputed
    nominal stresses P(lams): a drop of more than 1 % below the previous
    value beyond lambda = 1.1 fails, as does any non-finite value."""
    P_prev = 0.0
    for lam, P_k in zip(lams, P):
        if not np.isfinite(P_k):
            return False, f"non-finite stress at lam={lam:.3f}"
        if P_k < P_prev - 0.01 * abs(P_prev + 1e-10) and lam > 1.1:
            return False, f"non-monotonic at lam={lam:.3f}: P={P_k:.4f} < {P_prev:.4f}"
        P_prev = P_k
    return True, "OK"


def check_uniaxial_tension_monotonicity(model, lam_max=5.0, n_pts=50):
    lams = np.linspace(1.001, lam_max, n_pts)
    if getattr(model, "principal_native", False):
        # Principal-stretch-native family (Ogden, default convention): the
        # uniaxial path is on the double-root boundary of the (I1, I2)
        # domain, so dW/dI1 by central differences is not defined there.
        return check_monotone_path_stress(lams, model.nominal_stress("uniaxial", lams))
    P_prev = 0.0
    for lam in lams:
        I1 = lam**2 + 2.0 / lam
        I2 = 2.0 * lam + 1.0 / lam**2
        try:
            dW1 = model.dW_dI1(I1, I2)
            dW2 = model.dW_dI2(I1, I2)
        except:
            return False, "derivative eval failed"
        if not (np.isfinite(dW1) and np.isfinite(dW2)):
            return False, f"non-finite derivative at lam={lam:.3f}"
        P = 2.0 * (lam - 1.0 / lam**2) * (dW1 + dW2 / lam)
        if P < P_prev - 0.01 * abs(P_prev + 1e-10) and lam > 1.1:
            return False, f"non-monotonic at lam={lam:.3f}: P={P:.4f} < {P_prev:.4f}"
        P_prev = P
    return True, "OK"


def run_all_stability_checks(model):
    ok, reason = check_uniaxial_tension_monotonicity(model)
    if not ok:
        return False, reason
    return True, "All checks passed"


# ============================================================
# 5. PARAMETER SAMPLING (Treloar-centered)
# ============================================================

def sample_lhs(n, d, seed=42):
    # Imported here (it used to be a module-level import) so that the model
    # classes can be imported with scipy < 1.7, which has no scipy.stats.qmc.
    from scipy.stats.qmc import LatinHypercube
    return LatinHypercube(d=d, seed=seed).random(n=n)

def perturb_log(center, u, frac=0.3):
    """Log-uniform perturbation within [center/(1+frac), center*(1+frac)]."""
    lo, hi = center / (1 + frac), center * (1 + frac)
    if lo <= 0: lo = center * 0.5
    return lo * (hi / lo) ** u

def perturb_lin(center, u, frac=0.3):
    """Linear perturbation within [center*(1-frac), center*(1+frac)]."""
    lo, hi = center * (1 - frac), center * (1 + frac)
    return lo + (hi - lo) * u


def generate_treloar_models(n_per=200, seed=42, ogden_convention="stretch"):
    """``ogden_convention`` is passed to the three Ogden families (see
    ``Ogden``); 'legacy' reproduces the pre-2026-09-25 database."""
    all_models = []
    family_names = []
    fid = 0

    def add_family(name, gen_fn, n_dim):
        nonlocal fid
        family_names.append(name)
        print(f"  [{fid}] {name}: {n_per} samples...")
        u = sample_lhs(n_per, n_dim, seed=seed + fid * 100)
        for i in range(n_per):
            m = gen_fn(u[i])
            if m is not None:
                all_models.append((m, fid))
        fid += 1

    # --- I1-only models ---
    add_family("Neo-Hookean", lambda u: NeoHookean(perturb_log(0.39, u[0])), 1)

    add_family("Yeoh", lambda u: Yeoh(
        perturb_log(0.163, u[0]), perturb_lin(-0.00098, u[1], 0.5),
        perturb_log(3.9e-6, u[2])), 3)

    add_family("Gent", lambda u: Gent(perturb_log(0.39, u[0]),
        perturb_lin(83.9, u[1], 0.3)), 2)

    add_family("Arruda-Boyce", lambda u: ArrudaBoyce(
        perturb_log(0.27, u[0]), perturb_lin(26.5, u[1], 0.3)), 2)

    add_family("Pucci-Saccomandi", lambda u: PucciSaccomandi(
        perturb_log(0.27, u[0]), perturb_lin(90.0, u[1], 0.3)), 2)

    # --- I1, I2 models ---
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

    # --- Ogden models (principal stretch → invariant conversion) ---
    add_family("Ogden-1", lambda u: Ogden(
        [perturb_log(0.617, u[0])], [perturb_lin(1.3, u[1], 0.2)],
        convention=ogden_convention), 2)

    add_family("Ogden-2", lambda u: Ogden(
        [perturb_log(0.617, u[0]), perturb_log(0.00118, u[1])],
        [perturb_lin(1.3, u[2]), perturb_lin(5.0, u[3], 0.2)],
        convention=ogden_convention), 4)

    add_family("Ogden-3", lambda u: Ogden(
        [perturb_log(0.617, u[0]), perturb_log(0.00118, u[1]),
         perturb_log(0.00981, u[2])],
        [perturb_lin(1.3, u[3]), perturb_lin(5.0, u[4], 0.2),
         perturb_lin(-2.0, u[5], 0.2)],
        convention=ogden_convention), 6)

    print(f"\nTotal raw instances: {len(all_models)}")
    return all_models, family_names


# ============================================================
# 6. EVALUATE AND FILTER
# ============================================================

def evaluate_and_filter(all_models, I1_flat, I2_flat, mask):
    n_points = len(I1_flat)
    W_all, mu0_all, family_all = [], [], []
    reject = {"mu": 0, "ref": 0, "eval": 0, "nonfinite": 0, "negative": 0, "stability": 0}

    for idx, (model, fam_id) in enumerate(all_models):
        if idx % 500 == 0:
            print(f"  Processing {idx}/{len(all_models)}...")

        try:
            mu0 = model.shear_modulus()
        except:
            reject["mu"] += 1; continue
        if not np.isfinite(mu0) or mu0 <= 1e-15:
            reject["mu"] += 1; continue

        try:
            W_ref = model.W(3.0, 3.0)
        except:
            reject["ref"] += 1; continue
        if not np.isfinite(W_ref) or abs(W_ref) > 1e-6 * mu0:
            reject["ref"] += 1; continue

        stable, reason = run_all_stability_checks(model)
        if not stable:
            reject["stability"] += 1; continue

        try:
            W_vals = model.W(I1_flat, I2_flat)
        except:
            reject["eval"] += 1; continue

        W_vals = np.asarray(W_vals, dtype=np.float64)
        if not np.all(np.isfinite(W_vals)):
            reject["nonfinite"] += 1; continue
        if np.any(W_vals < -1e-10 * mu0):
            reject["negative"] += 1; continue

        W_vals = np.maximum(W_vals, 0.0)
        W_all.append(W_vals / mu0)
        mu0_all.append(mu0)
        family_all.append(fam_id)

    print(f"\nAccepted: {len(W_all)}/{len(all_models)}")
    print(f"Rejections: {reject}")
    return np.array(W_all), np.array(mu0_all), np.array(family_all, dtype=np.int32)


# ============================================================
# 7. SAVE DATABASE
# ============================================================

def save_database(output_dir, I1_grid, I2_grid, I1, I2, mask, I1_flat, I2_flat,
                  W_all, mu0_all, family_all, family_names, ogden_convention=None):
    os.makedirs(output_dir, exist_ok=True)

    np.savez(os.path.join(output_dir, "hyperelastic_db.npz"),
             I1_grid=I1_grid, I2_grid=I2_grid,
             I1_2d=I1, I2_2d=I2,
             admissibility_mask=mask,
             I1_flat=I1_flat, I2_flat=I2_flat,
             W_normalized=W_all,
             mu0=mu0_all,
             model_family=family_all)

    # Also save float32 training arrays
    np.save(os.path.join(output_dir, "W_train.npy"), W_all.astype(np.float32))
    np.save(os.path.join(output_dir, "mu0_train.npy"), mu0_all.astype(np.float32))
    np.save(os.path.join(output_dir, "family_train.npy"), family_all)
    np.save(os.path.join(output_dir, "grid_I1.npy"), I1_flat.astype(np.float32))
    np.save(os.path.join(output_dir, "grid_I2.npy"), I2_flat.astype(np.float32))

    meta = {
        "grid_N": len(I1_grid),
        "I_max": float(I1_grid[-1]),
        "n_admissible": int(mask.sum()),
        "n_samples": len(W_all),
        "families": {name: int((family_all == i).sum()) for i, name in enumerate(family_names)},
        "source": "Treloar-fitted models from literature",
    }
    if ogden_convention is not None:
        meta["ogden_convention"] = ogden_convention
    with open(os.path.join(output_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nSaved to {output_dir}/")
    print(f"  hyperelastic_db.npz: {W_all.shape[0]} samples x {W_all.shape[1]} points")
    print(f"  metadata.json: {json.dumps(meta['families'], indent=2)}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./treloar_database")
    parser.add_argument("--n_per_model", type=int, default=200)
    parser.add_argument("--N", type=int, default=64)
    parser.add_argument("--I_max", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ogden_convention", choices=OGDEN_CONVENTIONS, default="stretch",
                        help="'stretch' (default): Ogden W(I1, I2) from the square roots of "
                             "the cubic's roots and a principal-stretch stability check. "
                             "'legacy': the pre-2026-09-25 evaluation, which rejects every "
                             "Ogden sample (reproduces the old database bit for bit).")
    args = parser.parse_args()

    print("=" * 60)
    print("Treloar-Specific Hyperelastic Database Curation")
    print("=" * 60)

    t0 = time.time()

    print("\n1. Building evaluation grid...")
    I1_grid, I2_grid, I1, I2, mask, I1_flat, I2_flat = \
        build_evaluation_grid(N=args.N, I_max=args.I_max)

    print("\n2. Generating model instances...")
    all_models, family_names = generate_treloar_models(
        n_per=args.n_per_model, seed=args.seed,
        ogden_convention=args.ogden_convention)

    print("\n3. Evaluating and filtering...")
    W_all, mu0_all, family_all = evaluate_and_filter(
        all_models, I1_flat, I2_flat, mask)

    print("\n4. Saving database...")
    # metadata.json names the convention only for the fixed evaluation, so
    # --ogden_convention legacy reproduces the old metadata.json as well.
    save_database(args.output_dir, I1_grid, I2_grid, I1, I2, mask, I1_flat, I2_flat,
                  W_all, mu0_all, family_all, family_names,
                  ogden_convention=(None if args.ogden_convention == "legacy"
                                    else args.ogden_convention))

    print(f"\nDone in {time.time()-t0:.1f}s")
