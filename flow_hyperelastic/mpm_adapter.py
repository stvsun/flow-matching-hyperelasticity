"""
mpm_adapter.py
==============
Adapter that wraps a flow-matching-generated ConstitutiveMeshModel to satisfy
the MeshHyperelasticModel interface expected by MPMSolver3DHyperelastic.

Interface contract (from mooney_rivlin_mesh_model.py):
    get_dW_dI(I1_q, I2_q) -> (dW_dI1, dW_dI2)
    cauchy_stress_batch(F_batch) -> sigma  (N, 3, 3)

The ConstitutiveMeshModel (mesh_output.py) provides:
    query(I1, I2) -> (W, dW_dI1, dW_dI2)
    evaluate_stress_parallel(F_batch) -> sigma_dev  (deviatoric only, no J scaling)

This adapter bridges the gap by:
    1. Delegating gradient queries to the mesh model
    2. Adding J-scaling (2/J factor) for near-incompressible formulation
    3. Adding volumetric penalty K*(J-1)*I
    4. Extracting the deviatoric part
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

from mesh_output import ConstitutiveMeshModel
from mpm_adapter_principal import check_positive_jacobian

K_DEFAULT = 150.0e9  # Pa — same default as mooney_rivlin_mesh_model.py


class FlowGeneratedMPMModel:
    """
    Adapts a flow-matching-generated ConstitutiveMeshModel to the interface
    expected by MPMSolver3DHyperelastic.

    Parameters
    ----------
    cmm : ConstitutiveMeshModel
        The mesh model produced by the flow matching generation pipeline.
    K : float
        Penalty bulk modulus for near-incompressibility (Pa).
    isochoric : bool
        Evaluate dW/dI at the isochoric invariants (I1_bar = J^-2/3 I1,
        I2_bar = J^-4/3 I2) and build the deviatoric stress from B_bar, i.e.
        the standard decoupled form; a particle with det F <= 0 then raises
        FloatingPointError (check_positive_jacobian) instead of returning NaN
        stresses. False reproduces the legacy behaviour (raw invariants and B,
        then a deviatoric projection).
    W_scale : float
        Pa per unit of the stored W (the mesh gradients are multiplied by it).
        1.0 (default) means the mesh stores W in Pa and is bitwise the
        previous behaviour. The (I1, I2) meshes written by
        generate_flow.save_ensemble store the dimensional W in the units of
        their mu0 (MPa), so the MPM loader passes 1e6 for them; passing
        W_scale = 1.0 for such a mesh reproduces the legacy unit mismatch
        (deviatoric stress 1e-6 of its SI value).
    """

    def __init__(self, cmm: ConstitutiveMeshModel, K: float = K_DEFAULT, isochoric: bool = True,
                 W_scale: float = 1.0):
        self.cmm = cmm
        self.K = K
        self.isochoric = bool(isochoric)
        self.W_scale = float(W_scale)
        # Provenance filled in by the MPM loader; read by bvp_diagnostics.
        self.mesh_info = None

    def get_dW_dI(self,
                  I1_q: np.ndarray,
                  I2_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (dW/dI1, dW/dI2) at query points, matching the
        MeshHyperelasticModel.get_dW_dI signature.
        """
        _, dW1, dW2 = self.cmm.query(I1_q, I2_q)
        if self.W_scale != 1.0:
            dW1, dW2 = dW1 * self.W_scale, dW2 * self.W_scale
        return dW1, dW2

    def cauchy_stress_batch(self, F_batch: np.ndarray) -> np.ndarray:
        """
        Cauchy stress for N deformation gradients.

        Implements the same formula as MeshHyperelasticModel.cauchy_stress_batch:
            sigma = (2/J)*[dW/dI1*B + dW/dI2*(I1*B - B^2)]_dev + K*(J-1)*I
        with B replaced by B_bar = J^(-2/3) B when isochoric=True.

        Parameters
        ----------
        F_batch : (N, 3, 3)

        Returns
        -------
        sigma : (N, 3, 3)
        """
        B = np.einsum('nik,njk->nij', F_batch, F_batch)  # left Cauchy-Green
        J = np.linalg.det(F_batch)
        if self.isochoric:
            check_positive_jacobian(J, type(self).__name__)
            B = B * (J ** (-2.0 / 3.0))[:, None, None]
        I1 = np.einsum('nii->n', B)                       # tr(B)
        B2 = np.einsum('nik,nkj->nij', B, B)              # B^2
        I2 = 0.5 * (I1**2 - np.einsum('nii->n', B2))

        dW1, dW2 = self.get_dW_dI(I1, I2)

        # Isochoric (deviatoric) Cauchy stress
        sig_iso = (
            2.0 / J[:, None, None] * (
                dW1[:, None, None] * B +
                dW2[:, None, None] * (I1[:, None, None] * B - B2)
            )
        )

        # Make truly deviatoric
        tr_iso = np.einsum('nii->n', sig_iso)
        I_mat = np.eye(3)[None]
        sig_iso -= (tr_iso / 3.0)[:, None, None] * I_mat

        # Volumetric penalty
        sig_vol = self.K * (J - 1.0)[:, None, None] * I_mat

        return sig_iso + sig_vol

    @property
    def mu0(self):
        """Shear-modulus scale recorded on the mesh model (Pa when loaded by
        the MPM loader)."""
        return float(getattr(self.cmm, "mu0", 1.0))

    def __repr__(self):
        k_ratio = self.K / self.mu0 if self.mu0 else float("inf")
        return (f"FlowGeneratedMPMModel("
                f"n_verts={self.cmm.vertices.shape[0]}, "
                f"n_faces={self.cmm.faces.shape[0]}, "
                f"mu0={self.cmm.mu0:.4g}, "
                f"K={self.K:.3g}, K/mu0={k_ratio:.4g}, isochoric={self.isochoric}, "
                f"W_scale={self.W_scale:g}, "
                f"out_of_hull={getattr(self.cmm, 'out_of_hull', 'nearest')})")
