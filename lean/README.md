# Lean 4 Formal Proofs for Flow-Matching Hyperelasticity

This directory contains machine-checked Lean 4 (`v4.30.0` + Mathlib) proofs of the mathematical identities and propositions in:

> **Generative mesh-based hyperelasticity enabled by rectified flow matching**  
> WaiChing Sun

## Verified Results (`src/FlowMatchingHyperelasticity.lean`)

1. **Incompressible Principal-Stretch Reduction & Stress Differences (Section 2.1)**:
   - `principal_stress_diff_lam1`, `principal_stress_diff_lam3`: Elimination of the hydrostatic pressure $p$ via $\sigma_2 = 0$ yields $\sigma_1 - \sigma_2 = \lambda_1 \partial_{\lambda_1}\tilde{W}$ and $\sigma_3 - \sigma_2 = \lambda_3 \partial_{\lambda_3}\tilde{W}$.
   - `hasDerivAt_incompressible_pullback_lam1`, `hasDerivAt_log_stretch_pullback`, `log_stretch_derivative_eq_stress_diff`: Exact chain-rule equivalence $\partial_{\epsilon_i}\hat{W}(\epsilon_1,\epsilon_3) = \lambda_i \partial_{\lambda_i} W(\lambda_1,\lambda_3) = \sigma_i - \sigma_2$.
2. **Uniaxial Compression & Equibiaxial Tension Coincidence (Section 2.3)**:
   - `uniaxial_compression_equibiaxial_coincidence`: Uniaxial compression at stretch $\lambda \in (0,1)$ and equibiaxial tension at stretch $\lambda_{\mathrm{eb}} = \lambda^{-1/2} > 1$ produce identical ordered principal stretches and identical invariants $(I_1, I_2)$.
3. **Proposition 1 — Mode Separation on the Tensile Branch (`prop:modes`)**:
   - `prop1_common_reference_state`, `prop1_strict_ordering`, `prop1_UT_PS_disjoint`, `prop1_PS_ET_disjoint`, `prop1_UT_ET_disjoint`, `proposition_1_mode_separation`: The uniaxial tension, pure shear, and equibiaxial tension paths intersect at $(1,1)$ and are pairwise disjoint with strict vertical ordering $\lambda_3^{\mathrm{ET}}(\lambda) < \lambda_3^{\mathrm{UT}}(\lambda) < \lambda_3^{\mathrm{PS}}(\lambda)$ for all $\lambda > 1$.
4. **Proposition 2 — Baker–Ericksen Preservation (`prop:BE`)**:
   - `vertex_gradient_nonneg`, `barycentric_gradient_nonneg`, `proposition_2_baker_ericksen_preservation`: Area-weighted vertex gradient averaging and piecewise-linear barycentric interpolation preserve non-negativity of $\partial_{\epsilon_1}\hat{W}$ and $\partial_{\epsilon_3}\hat{W}$ everywhere on each triangle.
5. **Proposition 3 — Piecewise-Linear Mesh Approximation (`prop:approx`)**:
   - `barycentric_taylor_error_identity`, `proposition_3_affine_reproduction`, `proposition_3_quadratic_energy_bound`, `proposition_3_linear_gradient_bound`: Exact reproduction of affine energy functions, $\lvert W_h(\xi) - W(\xi)\rvert \le \tfrac{1}{2} M h_f^2$, and $\lVert \vec{g}(\xi) - \nabla W(\xi)\rVert \le C_1 M h$.

## Building and Auditing

```bash
lake build
lean src/AxiomAudit.lean
```

`src/AxiomAudit.lean` runs `#print axioms` on all 19 theorems to verify zero `sorryAx` dependencies.
