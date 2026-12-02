"""
mpm_adapter_principal.py
=========================
MPM adapter for a constitutive mesh in the principal-stretch (lambda1, lambda3)
representation.

Given a deformation gradient F, the adapter:
  1. Computes the left Cauchy-Green tensor B = F F^T
  2. Eigendecomposes B to get principal stretches (lambda_1, lambda_2, lambda_3)
     (sqrt of eigenvalues) and eigenvectors R
  3. Queries the mesh at (lambda_1, lambda_3) for (W, dW/dlambda_1, dW/dlambda_3)
  4. Computes principal Cauchy stresses via the reduced-W formulation (see below)
  5. Rotates back to the global basis: sigma = R diag(sigma_1, sigma_2, sigma_3) R^T

Principal stress derivation
---------------------------
For an incompressible hyperelastic material with W(lambda_1, lambda_2, lambda_3)
and the constraint lambda_1 * lambda_2 * lambda_3 = 1, the principal Cauchy
stresses are sigma_i = lambda_i * dW/dlambda_i - p (i = 1, 2, 3).

If we store W as a function of only (lambda_1, lambda_3) with lambda_2 =
1/(lambda_1*lambda_3) eliminated, the "reduced" partial derivatives satisfy:

    d(W_red)/d(lambda_1) |_{lambda_3 fixed}
      = dW/dlambda_1 - (lambda_2/lambda_1) * dW/dlambda_2

Multiplying by lambda_1:

    lambda_1 * d(W_red)/d(lambda_1) = lambda_1 * dW/dlambda_1 - lambda_2 * dW/dlambda_2
                                    = sigma_1 - sigma_2

Similarly: lambda_3 * d(W_red)/d(lambda_3) = sigma_3 - sigma_2.

Combined with trace(sigma) = 3 * K * (J - 1) (near-incompressibility penalty):

    sigma_2 = K(J-1) - (1/3) * [lambda_1 * dW/dl1 + lambda_3 * dW/dl3]
    sigma_1 = K(J-1) + (2/3) * lambda_1 * dW/dl1 - (1/3) * lambda_3 * dW/dl3
    sigma_3 = K(J-1) - (1/3) * lambda_1 * dW/dl1 + (2/3) * lambda_3 * dW/dl3

Verification:
  * sigma_1 + sigma_2 + sigma_3 = 3 * K * (J-1)  [sums to volumetric]
  * sigma_1 - sigma_2 = lambda_1 * dW/dl1       [matches stored derivative]
  * sigma_3 - sigma_2 = lambda_3 * dW/dl3       [matches stored derivative]
  * At reference (lambda_i = 1, J = 1, dW = 0): all sigma = 0

Mesh coordinates
----------------
coords='stretch' (default): the mesh vertices are (lambda_1, lambda_3, W~).
coords='log_stretch': the vertices are (ln lambda_1, ln lambda_3, W~), the
mesh every reported Treloar number is computed on
(validate_treloar.compute_stress_predictions(mesh_log_coords=True),
mesh_stress_operator.MeshStressOperator(mesh_log_coords=True)); the adapter
queries at the log stretches and converts dW~/d(ln lambda) to dW~/dlambda by
1/lambda. On an exact neo-Hookean surface the log mesh lowers the equibiaxial
interpolation floor at Treloar's stretches (lambda >= 1.1) from 6.68 % to
2.38 % NRMSE (legacy synthetic stretches) and from 7.31 % to 4.62 % (1944
primary in-grid stretches); VandV/test_mpm_adapter_principal.py.

Degenerate principal pairs
--------------------------
When two principal stretches coincide, eigh orders the pair arbitrarily, so
the two principal stresses must coincide too; a leaky (not exactly
isotropic) or discretised surface does not guarantee that. Each principal
pair (a, b) gets the weight w_ab = clip(1 - |l_a - l_b| / (tol max(l_a, l_b)),
0, 1), and with the node degrees of the three weighted pairs,
c = 1 / (1 + max degree), the principal stresses s = (s_max, s_mid, s_min)
become

    s' = s - c sum_ab w_ab (s - m_ab).

blend='triple' (default): m_ab is the *mirror* stress, the principal stresses
of the state with the stretches l_a and l_b exchanged (one extra mesh query
per near-degenerate pair, ConstitutiveMeshModel.query_aux), relabelled back.
For an isotropic surface m_ab = s and nothing changes, so the physical
stress difference s_a - s_b and its slope (the small-strain shear modulus)
are kept; only the part of s_a - s_b that is symmetric under the exchange,
the isotropy leak, is removed, completely at the degenerate state and
linearly less towards the band edge. At a degenerate pair the mirror state
is the state itself, m_ab = P_ab s (the pair swapped), and s' equalises the
pair; at F = I and every triple-degenerate state s' is the mean of the three
stresses, exactly isotropic. The map is continuous in the stretches, and
trace-preserving (every m_ab carries the same K(J-1)), so the K(J-1)
closure holds. On the mesh-free exact neo-Hookean surface the simple-shear
stress equals the exact one at every strain; on the exact-NH meshes the
finite-difference shear tangent at F = I is 1.04 mu (log mesh) and 0.90 mu
(stretch mesh), against -0.04 / -0.07 mu for 'triple_average' and
-3.8e3 / +7.7e2 mu for 'sequential' (VandV/test_mpm_adapter_principal.py).
The mirror point lies off the ordered wedge l_1 >= l_2 >= l_3 by
|l_a - l_b| < tol l_a; the principal grids cover every ordering around it
(lambda_1 in [0.5, 5], lambda_3 in [0.1, 2]), and a mirror point outside
the hull follows the mesh model's out-of-hull policy. Mirror queries do not
enter the mesh model's simplex cache or hull statistics.
blend='triple_average': m_ab = P_ab s everywhere, i.e. the stresses of a
near-degenerate pair are averaged with the weight w_ab. Also exactly
isotropic at triple-degenerate states, but every deviatoric stress
difference is scaled by ~(1 - w) inside the band, so the shear modulus at
F = I is zero (simple-shear secant modulus 0.05 mu at gamma = 1e-3 with
tol = 1e-2 on the exact surface). Kept to reproduce the first 2026-09-25
implementation.
blend='sequential' is the legacy pairwise blend (max, mid) then (mid, min),
which is not symmetric, leaves an anisotropic stress at F = I on a leaky
or discretised surface, and also scales the small-strain stress
(0.41 mu at gamma = 1e-3).
"""

from __future__ import annotations

import numpy as np
from typing import Optional

from mesh_output import ConstitutiveMeshModel

_EIGH_POOL = None


def _get_eigh_pool():
    global _EIGH_POOL
    if _EIGH_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        try:
            from threadpoolctl import threadpool_limits as _threadpool_limits
            _threadpool_limits(limits=1, user_api="blas")
        except Exception:
            pass
        _EIGH_POOL = ThreadPoolExecutor(max_workers=4)
    return _EIGH_POOL


K_DEFAULT = 150.0e9  # Pa
ADAPTER_COORDS = ("stretch", "log_stretch")
BLEND_MODES = ("triple", "triple_average", "sequential")


def check_positive_jacobian(J, who="adapter"):
    """Raise FloatingPointError when any det F = J is <= 0 (inverted or
    degenerate particle). The isochoric kinematics J^(-1/3) / J^(-2/3) and
    the 1/J of the decoupled form are undefined there: numpy returns NaN
    (J < 0) or inf (J = 0), which used to reach the solver's global
    finiteness check without a cause. A NaN J (non-finite F) is left to that
    check. Shared by both MPM adapters (isochoric=True only; the legacy
    isochoric=False kinematics are unchanged)."""
    J = np.asarray(J)
    bad = J <= 0.0
    if np.any(bad):
        idx = np.flatnonzero(bad)
        raise FloatingPointError(
            f"{who}: {idx.size} of {J.size} particle(s) with det F <= 0 (min J = "
            f"{float(J[bad].min()):.4g}, first index {int(idx[0])}): the isochoric adapter is "
            f"undefined for inverted or degenerate particles (reduce the time step or check the "
            f"deformation)")


class FlowGeneratedMPMModelPrincipal:
    """
    Adapter that wraps a (lambda1, lambda3)-based constitutive mesh for MPM.

    The mesh stores W on a 2D grid whose axes are (lambda1, lambda3). The
    adapter performs principal-stretch decomposition of F at each particle
    and computes Cauchy stress in the principal basis before rotating to
    the global frame.

    Parameters
    ----------
    cmm : ConstitutiveMeshModel
        Mesh in (lambda1, lambda3, W) space (built from the principal-stretch
        database). W values should be in units of W/mu0 (dimensionless), and
        mu0 should be stored in cmm.mu0 in the units of K (Pa for the MPM
        solver; mesh_output.load_mesh_npz returns it as mu0_Pa).
    K : float
        Penalty bulk modulus (Pa) for near-incompressibility.
    isochoric : bool
        Query the reduced energy at the isochoric stretches
        lambda_bar_i = J^(-1/3) lambda_i (product exactly 1, so the mesh's
        implicit lambda_2 = 1/(lambda_1 lambda_3) is the true middle stretch)
        and carry the 1/J of the decoupled form on the deviatoric part.
        A particle with det F <= 0 then raises FloatingPointError
        (check_positive_jacobian) instead of returning NaN stresses.
        False reproduces the legacy behaviour (raw stretches, no 1/J), which
        emits spurious deviatoric stress under pure dilatation.
    degenerate_tol : float
        Relative width of the continuous blend that equalises the principal
        stresses of a near-degenerate stretch pair (|dl| < tol * l). Needed
        because eigh orders equal eigenvalues arbitrarily and a leaky surface
        would otherwise produce an in-plane stress difference in a random
        direction (equibiaxial states). 0 disables the blend (legacy).
    coords : {'stretch', 'log_stretch'}
        Coordinates of the mesh vertices: physical stretches (default, every
        mesh exported so far) or their logarithms (module docstring). Must
        agree with cmm.coords when the mesh model records it; a
        ConstitutiveMeshModel without coords (cmm.coords is None) is given
        this value, so its 'extrapolate' policy continues along the right
        rays (the value only affects out-of-hull extrapolation).
    blend : {'triple', 'triple_average', 'sequential'}
        Degenerate-pair blend (module docstring). 'triple' (default) removes
        only the isotropy leak (mirror queries), is exactly isotropic at
        F = I and keeps the small-strain shear modulus; 'triple_average'
        averages near-degenerate stresses (zero shear modulus at F = I);
        'sequential' reproduces the previous pairwise blend bit for bit. All
        are the identity when degenerate_tol <= 0.
    """

    def __init__(self, cmm: ConstitutiveMeshModel, K: float = K_DEFAULT,
                 isochoric: bool = True, degenerate_tol: float = 1e-2,
                 coords: str = "stretch", blend: str = "triple"):
        if coords not in ADAPTER_COORDS:
            raise ValueError(f"coords must be one of {ADAPTER_COORDS}, got {coords!r}")
        if blend not in BLEND_MODES:
            raise ValueError(f"blend must be one of {BLEND_MODES}, got {blend!r}")
        cmm_coords = getattr(cmm, "coords", None)
        if cmm_coords is not None and cmm_coords != coords:
            raise ValueError(f"adapter coords={coords!r} but the mesh model records coords={cmm_coords!r}")
        if cmm_coords is None and isinstance(cmm, ConstitutiveMeshModel):
            # A mesh model built without coords (the contract-C2 call) would
            # extrapolate with the non-monotone tangent plane; tell it what the
            # adapter queries it with. In-hull and 'nearest' queries do not
            # depend on coords.
            cmm.coords = coords
            cmm._extrap = None
        self.cmm = cmm
        self.K = K
        self.isochoric = bool(isochoric)
        self.degenerate_tol = float(degenerate_tol)
        self.coords = coords
        self.blend = blend
        # mu0 is the shear modulus used during normalization. W stored in
        # cmm is W_physical / mu0; derivatives are dW/dlambda in (W/mu0) units.
        # To get dimensional dW/dlambda we multiply by mu0.
        self.mu0 = float(getattr(cmm, "mu0", 1.0))
        # Provenance filled in by the MPM loader (units source, file, policy);
        # read by bvp_diagnostics.adapter_config.
        self.mesh_info = None
        if hasattr(cmm, "_enable_mpm_fastpath"):
            cmm._enable_mpm_fastpath()

    @staticmethod
    def _identity_mask(F_batch: np.ndarray):
        return ((F_batch[:, 0, 0] == 1.0) & (F_batch[:, 1, 1] == 1.0) & (F_batch[:, 2, 2] == 1.0)
                & (F_batch[:, 0, 1] == 0.0) & (F_batch[:, 0, 2] == 0.0) & (F_batch[:, 1, 0] == 0.0)
                & (F_batch[:, 1, 2] == 0.0) & (F_batch[:, 2, 0] == 0.0) & (F_batch[:, 2, 1] == 0.0))

    @staticmethod
    def _stretches_active(F_batch: np.ndarray):
        n = len(F_batch)
        if F_batch.ndim == 3 and n >= 512:
            dt = np.float32 if F_batch.dtype == np.float32 else np.float64
            lambdas = np.empty((n, 3), dtype=dt)
            eigvecs = np.empty((n, 3, 3), dtype=dt)
            edges = (0, n // 4, (2 * n) // 4, (3 * n) // 4, n)

            def _work(i):
                s, e = edges[i], edges[i + 1]
                Fc = F_batch[s:e]
                Bc = np.einsum("nik,njk->nij", Fc, Fc)
                wc, eigvecs[s:e] = np.linalg.eigh(Bc)
                lambdas[s:e] = np.sqrt(np.maximum(wc, 1e-12))

            pool = _get_eigh_pool()
            f0 = pool.submit(_work, 0)
            f1 = pool.submit(_work, 1)
            f2 = pool.submit(_work, 2)
            _work(3)
            f0.result()
            f1.result()
            f2.result()
            return lambdas, eigvecs
        B = np.einsum("nik,njk->nij", F_batch, F_batch)
        eigvals, eigvecs = np.linalg.eigh(B)  # ascending
        lambdas = np.sqrt(np.maximum(eigvals, 1e-12))
        return lambdas, eigvecs

    def get_principal_stretches(self, F_batch: np.ndarray):
        """Return (lambda_1, lambda_2, lambda_3) each (N,) ascending, plus
        rotation tensor R (N, 3, 3) whose columns are the corresponding
        eigenvectors of B = F F^T."""
        if F_batch.ndim == 3 and len(F_batch) >= 16:
            is_id = self._identity_mask(F_batch)
            if is_id.all():
                dt = np.float32 if F_batch.dtype == np.float32 else np.float64
                N = len(F_batch)
                return np.ones((N, 3), dtype=dt), np.broadcast_to(np.eye(3, dtype=dt), (N, 3, 3)).copy()
            if is_id.any():
                dt = np.float32 if F_batch.dtype == np.float32 else np.float64
                N = len(F_batch)
                act = ~is_id
                lam_act, v_act = self._stretches_active(F_batch[act])
                lambdas = np.ones((N, 3), dtype=dt)
                eigvecs = np.broadcast_to(np.eye(3, dtype=dt), (N, 3, 3)).copy()
                lambdas[act] = lam_act
                eigvecs[act] = v_act
                return lambdas, eigvecs
        return self._stretches_active(F_batch)

    def _query(self, F_batch: np.ndarray):
        """J, effective stretches (ascending), eigenvectors, and the
        dimensional reduced derivatives (dW/dl1, dW/dl3) at (l_max, l_min)."""
        if F_batch.ndim == 3 and len(F_batch) >= 16:
            is_id = self._identity_mask(F_batch)
            if is_id.all():
                dt = np.float32 if F_batch.dtype == np.float32 else np.float64
                N = len(F_batch)
                J = np.ones(N, dtype=dt)
                lambdas = np.ones((N, 3), dtype=dt)
                eigvecs = np.broadcast_to(np.eye(3, dtype=dt), (N, 3, 3)).copy()
            elif is_id.any():
                dt = np.float32 if F_batch.dtype == np.float32 else np.float64
                N = len(F_batch)
                act = ~is_id
                F_act = F_batch[act]
                J = np.ones(N, dtype=dt)
                J[act] = np.linalg.det(F_act)
                lam_act, v_act = self._stretches_active(F_act)
                lambdas = np.ones((N, 3), dtype=dt)
                eigvecs = np.broadcast_to(np.eye(3, dtype=dt), (N, 3, 3)).copy()
                lambdas[act] = lam_act
                eigvecs[act] = v_act
            else:
                J = np.linalg.det(F_batch)
                lambdas, eigvecs = self._stretches_active(F_batch)
        else:
            J = np.linalg.det(F_batch)
            lambdas, eigvecs = self._stretches_active(F_batch)
        if self.isochoric:
            check_positive_jacobian(J, type(self).__name__)
            lambdas = lambdas * (J ** (-1.0 / 3.0))[:, None]
        need_W = not getattr(self, "_skip_W", False)
        use_fast = getattr(self.cmm, "_tri_bary", None) is not None
        if self.coords == "log_stretch":
            l1, l3 = lambdas[:, 2], lambdas[:, 0]
            W, dW_de1, dW_de3 = (
                self.cmm.query(np.log(l1), np.log(l3), need_W=need_W)
                if use_fast else self.cmm.query(np.log(l1), np.log(l3))
            )
            # dW/dlambda = dW/d(ln lambda) / lambda
            return J, lambdas, eigvecs, W * self.mu0, dW_de1 / l1 * self.mu0, dW_de3 / l3 * self.mu0
        W, dW_dl1, dW_dl3 = (
            self.cmm.query(lambdas[:, 2], lambdas[:, 0], need_W=need_W)
            if use_fast else self.cmm.query(lambdas[:, 2], lambdas[:, 0])
        )
        return J, lambdas, eigvecs, W * self.mu0, dW_dl1 * self.mu0, dW_dl3 * self.mu0

    def _reduced_terms(self, l_a, l_c, J, cache_key=None, mask=None, full_n=None):
        """(t_a, t_c) = (l_a dW/dl_a, l_c dW/dl_c) mu0 (/ J when isochoric)
        from the mesh at the (isochoric) stretches (l_a, l_c), with the same
        arithmetic as cauchy_stress_batch: the principal stress differences
        s_a - s_b and s_c - s_b of the reduced form, b the implicit third
        direction. Uses query_aux (no simplex cache, no hull counters) when
        the mesh model has it."""
        q_aux = getattr(self.cmm, "query_aux", None)
        q = q_aux or self.cmm.query
        qa = np.log(l_a) if self.coords == "log_stretch" else l_a
        qc = np.log(l_c) if self.coords == "log_stretch" else l_c
        if q_aux is not None and cache_key is not None and getattr(self.cmm, "_tri_bary", None) is not None:
            _, dW_raw_a, dW_raw_c = q(qa, qc, need_W=False, cache_key=cache_key, mask=mask, full_n=full_n)
        else:
            _, dW_raw_a, dW_raw_c = q(qa, qc)
        if self.coords == "log_stretch":
            dW_a, dW_c = dW_raw_a / l_a * self.mu0, dW_raw_c / l_c * self.mu0
        else:
            dW_a, dW_c = dW_raw_a * self.mu0, dW_raw_c * self.mu0
        t_a, t_c = l_a * dW_a, l_c * dW_c
        if self.isochoric:
            t_a, t_c = t_a / J, t_c / J
        return t_a, t_c

    def rest_stress_differences(self):
        """(sigma_1 - sigma_2, sigma_3 - sigma_2) in the units of mu0 (Pa)
        that the mesh surface itself gives at the undeformed state
        lambda_1 = lambda_3 = 1 (J = 1), before any degenerate-pair blend:
        mu0 (lambda dW~/dlambda) from the mesh gradient there (query_aux: no
        simplex cache, no hull counters). Both are 0 for a stress-free
        reference. They cannot be seen in cauchy_stress_batch(I): an
        isotropic stress function returns an isotropic stress at F = I (the
        'triple' blends do), so a non-zero gradient at rest shows up instead
        as a stress jump there, s(a) ~ mu a + c sign(a) on every small-strain
        path. Read by mpm_models_3d_hyperelastic.small_strain_moduli
        (rest_offset_over_mu0)."""
        one = np.ones(1)
        t_a, t_c = self._reduced_terms(one, one, one)
        return float(t_a[0]), float(t_c[0])

    @staticmethod
    def _pair_weight(la, lb, tol):
        return np.clip(1.0 - np.abs(la - lb) / (tol * np.maximum(np.maximum(la, lb), 1e-12)), 0.0, 1.0)

    def _blend_mirror(self, dev, lam, J, tol):
        """blend='triple' (module docstring): s' = s - c sum w_ab (s - m_ab)
        with the mirror stresses m_ab. dev = (d_max, d_mid, d_min) are the
        deviatoric principal stresses (the K(J-1) part is common to s and
        every m_ab and cancels); lam = (l_max, l_mid, l_min) the stretches
        the mesh is queried at. Returns the blended deviatoric stresses."""
        d_max, d_mid, d_min = dev
        l_max, l_mid, l_min = lam
        if tol <= 0.0:
            return d_max, d_mid, d_min
        w_hm = self._pair_weight(l_max, l_mid, tol)
        w_ml = self._pair_weight(l_mid, l_min, tol)
        w_hl = self._pair_weight(l_max, l_min, tol)
        triple = (w_hm == 1.0) & (w_ml == 1.0) & (w_hl == 1.0)
        if np.all(triple):
            m = (d_max + d_mid + d_min) / 3.0
            return m, m, m
        deg = np.maximum(np.maximum(w_hm + w_hl, w_hm + w_ml), w_ml + w_hl)
        c = 1.0 / (1.0 + deg)
        corr = np.zeros((3,) + np.shape(d_max))
        full_n = int(np.size(d_max))
        # Mirror of pair (a, b): query the reduced surface at the exchanged
        # stretches (l_A, l_C) with the implicit B, then map the principal
        # stresses (s_A, s_B, s_C) of that query back to (max, mid, min):
        #   (max, mid): query (l_mid, l_min) -> (s_B, s_A, s_C)
        #   (mid, min): query (l_max, l_mid) -> (s_A, s_C, s_B)
        #   (max, min): query (l_min, l_max) -> (s_C, s_B, s_A)
        for pair_idx, (w, la, lc, perm) in enumerate(((w_hm, l_mid, l_min, (1, 0, 2)),
                                                      (w_ml, l_max, l_mid, (0, 2, 1)),
                                                      (w_hl, l_min, l_max, (2, 1, 0)))):
            k = (w > 0.0) & (~triple)
            if not np.any(k):
                continue
            t_a, t_c = self._reduced_terms(la[k], lc[k], J[k],
                                           cache_key=pair_idx, mask=k, full_n=full_n)
            s_abc = ((2.0 / 3.0) * t_a - (1.0 / 3.0) * t_c,
                     -(1.0 / 3.0) * t_a - (1.0 / 3.0) * t_c,
                     -(1.0 / 3.0) * t_a + (2.0 / 3.0) * t_c)
            for i, d in enumerate((d_max, d_mid, d_min)):
                corr[i, k] += w[k] * (d[k] - s_abc[perm[i]])
        new_max = d_max - c * corr[0]
        new_mid = d_mid - c * corr[1]
        new_min = d_min - c * corr[2]
        if np.any(triple):
            m = (d_max + d_mid + d_min) / 3.0
            new_max = np.where(triple, m, new_max)
            new_mid = np.where(triple, m, new_mid)
            new_min = np.where(triple, m, new_min)
        return new_max, new_mid, new_min

    @staticmethod
    def _blend_pair(sig_a, sig_b, lam_a, lam_b, tol):
        """Continuously equalise two principal stresses as their stretches
        become degenerate: w = 1 at |lam_a - lam_b| = 0, w = 0 beyond tol*lam_a."""
        if tol <= 0.0:
            return sig_a, sig_b
        w = np.clip(1.0 - np.abs(lam_a - lam_b) / (tol * np.maximum(lam_a, 1e-12)), 0.0, 1.0)
        m = 0.5 * (sig_a + sig_b)
        return (1.0 - w) * sig_a + w * m, (1.0 - w) * sig_b + w * m

    @staticmethod
    def _blend_triple(sig_max, sig_mid, sig_min, lam_max, lam_mid, lam_min, tol):
        """Symmetric three-pair blend s' = (I - c L_w) s (module docstring).
        Pair weight w_ab = clip(1 - |l_a - l_b| / (tol max(l_a, l_b)), 0, 1);
        c = 1 / (1 + max node degree). Where all three weights are 1 the
        three stresses are set to their mean exactly."""
        if tol <= 0.0:
            return sig_max, sig_mid, sig_min

        def weight(la, lb):
            return np.clip(1.0 - np.abs(la - lb) / (tol * np.maximum(np.maximum(la, lb), 1e-12)), 0.0, 1.0)

        w_hm = weight(lam_max, lam_mid)
        w_ml = weight(lam_mid, lam_min)
        w_hl = weight(lam_max, lam_min)
        deg = np.maximum(np.maximum(w_hm + w_hl, w_hm + w_ml), w_ml + w_hl)
        c = 1.0 / (1.0 + deg)
        new_max = sig_max - c * (w_hm * (sig_max - sig_mid) + w_hl * (sig_max - sig_min))
        new_mid = sig_mid - c * (w_hm * (sig_mid - sig_max) + w_ml * (sig_mid - sig_min))
        new_min = sig_min - c * (w_ml * (sig_min - sig_mid) + w_hl * (sig_min - sig_max))
        triple = (w_hm == 1.0) & (w_ml == 1.0) & (w_hl == 1.0)
        if np.any(triple):
            m = (sig_max + sig_mid + sig_min) / 3.0
            new_max = np.where(triple, m, new_max)
            new_mid = np.where(triple, m, new_mid)
            new_min = np.where(triple, m, new_min)
        return new_max, new_mid, new_min

    def cauchy_stress_batch(self, F_batch: np.ndarray) -> np.ndarray:
        """
        Cauchy stress for N deformation gradients.

        Parameters
        ----------
        F_batch : (N, 3, 3)

        Returns
        -------
        sigma : (N, 3, 3)
        """
        self._skip_W = True
        try:
            J, lambdas, eigvecs, _, dW_dl1, dW_dl3 = self._query(F_batch)
        finally:
            self._skip_W = False
        lam_min = lambdas[:, 0]  # lambda_3 direction (smallest)
        lam_mid = lambdas[:, 1]  # lambda_2 direction (middle)
        lam_max = lambdas[:, 2]  # lambda_1 direction (largest)

        term1 = lam_max * dW_dl1         # lambda_1 * dW/dlambda_1 = sigma_1 - sigma_2 (times J if isochoric)
        term3 = lam_min * dW_dl3         # lambda_3 * dW/dlambda_3 = sigma_3 - sigma_2
        if self.isochoric:
            term1 = term1 / J
            term3 = term3 / J
        vol = self.K * (J - 1.0)         # volumetric penalty term

        # Principal Cauchy stresses (sigma_2 in middle eigen-direction,
        # sigma_1 in largest, sigma_3 in smallest — matches our chain rule)
        sig_max = vol + (2.0 / 3.0) * term1 - (1.0 / 3.0) * term3  # sigma_1
        sig_mid = vol - (1.0 / 3.0) * term1 - (1.0 / 3.0) * term3  # sigma_2
        sig_min = vol - (1.0 / 3.0) * term1 + (2.0 / 3.0) * term3  # sigma_3

        # Degenerate pairs: equalise continuously (trace unchanged).
        if self.blend == "triple":
            # deviatoric parts from the same expressions as the mirror stresses
            dev = ((2.0 / 3.0) * term1 - (1.0 / 3.0) * term3,
                   -(1.0 / 3.0) * term1 - (1.0 / 3.0) * term3,
                   -(1.0 / 3.0) * term1 + (2.0 / 3.0) * term3)
            d_max, d_mid, d_min = self._blend_mirror(dev, (lam_max, lam_mid, lam_min), J,
                                                     self.degenerate_tol)
            sig_max, sig_mid, sig_min = vol + d_max, vol + d_mid, vol + d_min
        elif self.blend == "triple_average":
            sig_max, sig_mid, sig_min = self._blend_triple(
                sig_max, sig_mid, sig_min, lam_max, lam_mid, lam_min, self.degenerate_tol)
        else:
            sig_max, sig_mid = self._blend_pair(sig_max, sig_mid, lam_max, lam_mid, self.degenerate_tol)
            sig_mid, sig_min = self._blend_pair(sig_mid, sig_min, lam_mid, lam_min, self.degenerate_tol)

        # Principal stresses in the eigen-basis ordered ASCENDING (to match eigvecs):
        # eigvecs[:, :, 0] is direction of lam_min → sig_min
        # eigvecs[:, :, 1] is direction of lam_mid → sig_mid
        # eigvecs[:, :, 2] is direction of lam_max → sig_max
        s = np.stack([sig_min, sig_mid, sig_max], axis=1).astype(F_batch.dtype, copy=False)

        # sigma = R diag(s) R^T, sigma_il = sum_j (R_ij s_j) R_lj. Bitwise the
        # former einsum("nij,njk,nlk->nil", R, diag(s), R) (5x faster) where
        # numpy's einsum loops are compiled without FMA contraction (x86_64
        # builds, e.g. Euler's numpy 1.24.4; otherwise equal to rounding):
        # the same products (R_ij s_j) R_lj added in the order j = 0, 1, 2;
        # the "+= 0.0" is the einsum's +0-initialised accumulator (-0 -> +0).
        Rs = eigvecs * s[:, None, :]
        sig = Rs[:, :, 0, None] * eigvecs[:, None, :, 0]
        sig += 0.0
        sig += Rs[:, :, 1, None] * eigvecs[:, None, :, 1]
        sig += Rs[:, :, 2, None] * eigvecs[:, None, :, 2]

        # Symmetrize (numerical hygiene)
        sig = 0.5 * (sig + sig.transpose(0, 2, 1))
        return sig

    def strain_energy_batch(self, F_batch: np.ndarray) -> np.ndarray:
        """Strain energy per unit reference volume: mu0 * W~(isochoric
        stretches) + K/2 (J - 1)^2. Used for MPM energy-balance diagnostics."""
        J, _, _, W, _, _ = self._query(F_batch)
        return W + 0.5 * self.K * (J - 1.0) ** 2

    def __repr__(self):
        k_ratio = self.K / self.mu0 if self.mu0 else float("inf")
        return (f"FlowGeneratedMPMModelPrincipal("
                f"n_verts={self.cmm.vertices.shape[0]}, "
                f"n_faces={self.cmm.faces.shape[0]}, "
                f"mu0={self.mu0:.4g}, K={self.K:.3g}, K/mu0={k_ratio:.4g}, "
                f"isochoric={self.isochoric}, degenerate_tol={self.degenerate_tol:g}, "
                f"coords={self.coords}, blend={self.blend}, "
                f"out_of_hull={getattr(self.cmm, 'out_of_hull', 'nearest')})")
