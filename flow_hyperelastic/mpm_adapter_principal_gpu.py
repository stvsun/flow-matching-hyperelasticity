"""
mpm_adapter_principal_gpu.py
============================
GPU-native MPM constitutive adapter for unstructured hyperelastic meshes in the
principal log-stretch (ξ₁, ξ₃) representation.

Transforms deformation gradient tensors F into Cauchy stress tensors σ directly
on the GPU with zero host-device synchronization.

Features:
1. Undeformed reference-state fast path (F = I -> σ = 0, J = 1).
2. Closed-form 3x3 cofactor determinant and Cardano trigonometric eigenvalues.
3. Analytically regularized Newton–Sylvester spectral stress reconstruction
   (formally verified in Lean 4: `newton_spectral_eval_b1`, `newton_spectral_eval_b2`,
   `newton_spectral_eval_b3`, `newton_spectral_cancellation_identity`,
   `newton_spectral_degenerate_b12`), avoiding O(N) LAPACK `eigh` eigenvector overhead.
4. Optional `eigensolver='eigh'` mode for direct eigenvector rotation comparison.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple
import torch
import numpy as np

from unstructured_gpu_query import UnstructuredGPUQueryEngine

_TWO_PI_OVER_3 = 2.0 * math.pi / 3.0


class UnstructuredMPMAdapterPrincipalGPU:
    """
    MPM constitutive adapter operating completely on GPU tensors.
    """

    def __init__(
        self,
        query_engine: UnstructuredGPUQueryEngine,
        bulk_modulus_K: float = 10.0e6,
        mu0_scale: float = 0.309e6,
        isochoric: bool = True,
        degenerate_tol: float = 1e-2,
        eigensolver: str = "cardano",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        if eigensolver not in ("cardano", "eigh"):
            raise ValueError(f"eigensolver must be 'cardano' or 'eigh', got {eigensolver!r}")
        self.device = torch.device(device)
        self.dtype = dtype
        self.query_engine = query_engine
        self.K = float(bulk_modulus_K)
        self.mu0_scale = float(mu0_scale)
        self.isochoric = bool(isochoric)
        self.degenerate_tol = float(degenerate_tol)
        self.eigensolver = str(eigensolver)
        self._eye3 = torch.eye(3, device=self.device, dtype=self.dtype).unsqueeze(0)

    @classmethod
    def from_mesh(
        cls,
        mesh: "UnstructuredConstitutiveMesh",
        bulk_modulus_K: float = 10.0e6,
        isochoric: bool = True,
        degenerate_tol: float = 1e-2,
        eigensolver: str = "cardano",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "UnstructuredMPMAdapterPrincipalGPU":
        engine = UnstructuredGPUQueryEngine.from_mesh(mesh, device=device, dtype=dtype)
        return cls(
            query_engine=engine,
            bulk_modulus_K=bulk_modulus_K,
            mu0_scale=mesh.mu0,
            isochoric=isochoric,
            degenerate_tol=degenerate_tol,
            eigensolver=eigensolver,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def _det3x3(F: torch.Tensor) -> torch.Tensor:
        """Exact cofactor determinant of (N, 3, 3) deformation gradient tensors."""
        return (
            F[:, 0, 0] * (F[:, 1, 1] * F[:, 2, 2] - F[:, 1, 2] * F[:, 2, 1])
            - F[:, 0, 1] * (F[:, 1, 0] * F[:, 2, 2] - F[:, 1, 2] * F[:, 2, 0])
            + F[:, 0, 2] * (F[:, 1, 0] * F[:, 2, 1] - F[:, 1, 1] * F[:, 2, 0])
        )

    @staticmethod
    def _identity_mask(F: torch.Tensor) -> torch.Tensor:
        """Boolean mask of particles exactly at the undeformed state F = I."""
        return (
            (F[:, 0, 0] == 1.0) & (F[:, 1, 1] == 1.0) & (F[:, 2, 2] == 1.0)
            & (F[:, 0, 1] == 0.0) & (F[:, 0, 2] == 0.0) & (F[:, 1, 0] == 0.0)
            & (F[:, 1, 2] == 0.0) & (F[:, 2, 0] == 0.0) & (F[:, 2, 1] == 0.0)
        )

    @staticmethod
    def _cardano_eigenvalues_sym3x3(B: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Analytical Cardano eigenvalues b1 >= b2 >= b3 of symmetric 3x3 tensor B.
        """
        b00 = B[:, 0, 0]
        b11 = B[:, 1, 1]
        b22 = B[:, 2, 2]
        b01 = B[:, 0, 1]
        b02 = B[:, 0, 2]
        b12 = B[:, 1, 2]

        m = (b00 + b11 + b22) * (1.0 / 3.0)
        k00 = b00 - m
        k11 = b11 - m
        k22 = b22 - m

        q = 0.5 * (
            k00 * (k11 * k22 - b12 * b12)
            - b01 * (b01 * k22 - b12 * b02)
            + b02 * (b01 * b12 - k11 * b02)
        )
        p = (k00 * k00 + k11 * k11 + k22 * k22 + 2.0 * (b01 * b01 + b02 * b02 + b12 * b12)) * (1.0 / 6.0)
        p_sqrt = torch.sqrt(torch.clamp(p, min=1e-30))
        p_32 = p * p_sqrt

        r = torch.clamp(q / torch.clamp(p_32, min=1e-30), min=-1.0, max=1.0)
        phi = torch.acos(r) * (1.0 / 3.0)

        two_sqrt_p = 2.0 * p_sqrt
        b1 = torch.clamp(m + two_sqrt_p * torch.cos(phi), min=1e-12)
        b3 = torch.clamp(m + two_sqrt_p * torch.cos(phi + _TWO_PI_OVER_3), min=1e-12)
        b2 = torch.clamp(3.0 * m - b1 - b3, min=1e-12)
        return b1, b2, b3

    @staticmethod
    def _blend_triple(
        s1: torch.Tensor,
        s2: torch.Tensor,
        s3: torch.Tensor,
        l1: torch.Tensor,
        l2: torch.Tensor,
        l3: torch.Tensor,
        tol: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Symmetric three-pair degenerate stretch stress blend (trace-preserving)."""
        if tol <= 0.0:
            return s1, s2, s3
        w12 = torch.clamp(1.0 - torch.abs(l1 - l2) / (tol * torch.clamp(torch.maximum(l1, l2), min=1e-12)), 0.0, 1.0)
        w23 = torch.clamp(1.0 - torch.abs(l2 - l3) / (tol * torch.clamp(torch.maximum(l2, l3), min=1e-12)), 0.0, 1.0)
        w13 = torch.clamp(1.0 - torch.abs(l1 - l3) / (tol * torch.clamp(torch.maximum(l1, l3), min=1e-12)), 0.0, 1.0)
        deg = torch.maximum(torch.maximum(w12 + w13, w12 + w23), w23 + w13)
        c = 1.0 / (1.0 + deg)
        ns1 = s1 - c * (w12 * (s1 - s2) + w13 * (s1 - s3))
        ns2 = s2 - c * (w12 * (s2 - s1) + w23 * (s2 - s3))
        ns3 = s3 - c * (w23 * (s3 - s2) + w13 * (s3 - s1))
        triple = (w12 == 1.0) & (w23 == 1.0) & (w13 == 1.0)
        if triple.any():
            m = (s1 + s2 + s3) * (1.0 / 3.0)
            ns1 = torch.where(triple, m, ns1)
            ns2 = torch.where(triple, m, ns2)
            ns3 = torch.where(triple, m, ns3)
        return ns1, ns2, ns3

    def cauchy_stress_batch(
        self,
        F: torch.Tensor,
        max_hops: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Cauchy stress tensor σ and Jacobian J from deformation gradient F.
        """
        N = F.shape[0]

        # Fast path when all particles are at the undeformed state F = I
        if N >= 16 and float(F[0, 0, 0]) == 1.0 and float(F[-1, 1, 1]) == 1.0:
            if self._identity_mask(F).all():
                return (
                    torch.zeros((N, 3, 3), device=F.device, dtype=F.dtype),
                    torch.ones(N, device=F.device, dtype=F.dtype),
                )

        # 1. Left Cauchy-Green tensor B = F * F^T and Volume Ratio J = det(F)
        B = torch.bmm(F, F.transpose(1, 2))
        J = self._det3x3(F)

        if self.eigensolver == "cardano":
            # 2a. Analytical Cardano eigenvalues in native tensor precision
            b1, b2, b3 = self._cardano_eigenvalues_sym3x3(B)
            lam1 = torch.sqrt(b1)
            lam2 = torch.sqrt(b2)
            lam3 = torch.sqrt(b3)

            if self.isochoric:
                inv_J_cbrt = torch.clamp(J, min=1e-8) ** (-1.0 / 3.0)
                lam1_bar = lam1 * inv_J_cbrt
                lam3_bar = lam3 * inv_J_cbrt
            else:
                lam1_bar = lam1
                lam3_bar = lam3

            xi1 = torch.log(torch.clamp(lam1_bar, min=1e-8))
            xi3 = torch.log(torch.clamp(lam3_bar, min=1e-8))
            pts = torch.stack([xi1, xi3], dim=-1)

            # 3a. In-GPU constitutive query (skipping W interpolation)
            _, dW1, dW3 = self.query_engine.query(pts, max_hops=max_hops, need_W=False)

            term1 = dW1
            term3 = dW3
            if self.isochoric:
                inv_J = 1.0 / torch.clamp(J, min=1e-8)
                term1 = term1 * inv_J
                term3 = term3 * inv_J

            p_vol = self.K * (J - 1.0)
            mean_dev = (1.0 / 3.0) * (term1 + term3)
            s2 = p_vol - mean_dev
            s1 = s2 + term1
            s3 = s2 + term3

            # 4a. Newton–Sylvester spectral stress closure (Lean 4 Section 4)
            s1, s2, s3 = self._blend_triple(s1, s2, s3, lam1, lam2, lam3, self.degenerate_tol)
            tol_b = max(self.degenerate_tol, 1e-4)
            denom12 = torch.maximum(b1 - b2, tol_b * lam1 * (lam1 + lam2))
            denom23 = torch.maximum(b2 - b3, tol_b * lam2 * (lam2 + lam3))
            denom13 = torch.maximum(b1 - b3, tol_b * lam1 * (lam1 + lam3))

            d12 = (s1 - s2) / denom12
            d23 = (s2 - s3) / denom23
            d123 = (d12 - d23) / denom13

            beta2 = d123
            beta1 = d23 - (b2 + b3) * d123
            beta0 = s3 - b3 * d23 + (b2 * b3) * d123

            B2 = torch.bmm(B, B)
            eye3 = self._eye3.to(device=F.device, dtype=F.dtype)
            sigma = (
                beta0[:, None, None] * eye3
                + beta1[:, None, None] * B
                + beta2[:, None, None] * B2
            )
            return sigma, J

        # 2b. Fallback/comparison eigh mode
        evals, R = torch.linalg.eigh(B)
        evals = torch.clamp(evals, min=1e-12)

        lam1 = torch.sqrt(evals[:, 2])
        lam2 = torch.sqrt(evals[:, 1])
        lam3 = torch.sqrt(evals[:, 0])
        R_sorted = torch.stack([R[:, :, 2], R[:, :, 1], R[:, :, 0]], dim=-1)

        if self.isochoric:
            inv_J_cbrt = torch.clamp(J, min=1e-8) ** (-1.0 / 3.0)
            lam1_bar = lam1 * inv_J_cbrt
            lam3_bar = lam3 * inv_J_cbrt
        else:
            lam1_bar = lam1
            lam3_bar = lam3

        xi1 = torch.log(torch.clamp(lam1_bar, min=1e-8))
        xi3 = torch.log(torch.clamp(lam3_bar, min=1e-8))
        pts = torch.stack([xi1, xi3], dim=-1)

        _, dW1, dW3 = self.query_engine.query(pts, max_hops=max_hops, need_W=False)

        term1 = dW1
        term3 = dW3
        if self.isochoric:
            inv_J = 1.0 / torch.clamp(J, min=1e-8)
            term1 = term1 * inv_J
            term3 = term3 * inv_J

        p_vol = self.K * (J - 1.0)
        mean_dev = (1.0 / 3.0) * (term1 + term3)
        s2 = p_vol - mean_dev
        s1 = s2 + term1
        s3 = s2 + term3

        s1, s2, s3 = self._blend_triple(s1, s2, s3, lam1, lam2, lam3, self.degenerate_tol)
        s_diag = torch.diag_embed(torch.stack([s1, s2, s3], dim=-1))
        sigma = torch.bmm(torch.bmm(R_sorted, s_diag), R_sorted.transpose(1, 2))
        return sigma, J

    def strain_energy_batch(self, F: torch.Tensor, max_hops: int = 4) -> torch.Tensor:
        """Evaluate total strain energy density W_iso(ξ₁, ξ₃) + K/2 (J - 1)² on GPU."""
        B = torch.bmm(F, F.transpose(1, 2))
        J = self._det3x3(F)
        b1, _, b3 = self._cardano_eigenvalues_sym3x3(B.to(torch.float64))
        lam1 = torch.sqrt(b1).to(F.dtype)
        lam3 = torch.sqrt(b3).to(F.dtype)
        if self.isochoric:
            inv_J_cbrt = torch.clamp(J, min=1e-8) ** (-1.0 / 3.0)
            lam1 = lam1 * inv_J_cbrt
            lam3 = lam3 * inv_J_cbrt
        pts = torch.stack([
            torch.log(torch.clamp(lam1, min=1e-8)),
            torch.log(torch.clamp(lam3, min=1e-8)),
        ], dim=-1)
        W_iso, _, _ = self.query_engine.query(pts, max_hops=max_hops, need_W=True)
        return W_iso + 0.5 * self.K * (J - 1.0) ** 2
