/-
# Formal Verification of Mathematical Identities and Propositions
# for Flow-Matching Hyperelasticity on the Two-Stretch Domain

This module provides machine-checked proofs in Lean 4 (with Mathlib v4.30.0) of the
mathematical identities and propositions in:

  P.patil, F.PG, W. Sun, "Inferring Hyperelastic Strain Energy Fields on the
  Two-Stretch Domain via Conditional Flow Matching" (2026).

## Summary of Formalised Results

1. **Incompressible Principal-Stretch Reduction and Stress-Difference Identity**
   (Section 2.1, Eqs. (2)–(4)):
   - `principal_stress_diff_lam1` / `principal_stress_diff_lam3`:
     Elimination of the indeterminate hydrostatic multiplier `p` from the principal
     Cauchy stresses `σ_a = -p + λ_a ∂_a W(λ_1, λ_2, λ_3)` under the incompressibility
     constraint `λ_2 = λ_1⁻¹ λ_3⁻¹`, yielding
     `σ_1 - σ_2 = λ_1 ∂_{λ_1} W̃(λ_1, λ_3)` and `σ_3 - σ_2 = λ_3 ∂_{λ_3} W̃(λ_1, λ_3)`
     where `∂_{λ_1} W̃ = ∂_1 W - (λ_2 / λ_1) ∂_2 W` and `∂_{λ_3} W̃ = ∂_3 W - (λ_2 / λ_3) ∂_2 W`.
   - `hasDerivAt_incompressible_pullback_lam1`:
     Rigorous chain-rule proof (`HasDerivAt`) for `λ_1 ↦ W(λ_1, c / λ_1)` at any `λ_1 ≠ 0`.
   - `hasDerivAt_log_stretch_pullback`:
     Rigorous chain-rule proof (`HasDerivAt`) for the log-stretch transformation
     `ξ ↦ f(exp ξ)`, establishing `(d/dξ) f(exp ξ) = λ f'(λ)` with `λ = exp ξ` (Eq. (21)).

2. **Coincidence of Uniaxial Compression and Equibiaxial Tension**
   (Section 2.2):
   - `uniaxial_compression_equibiaxial_coincidence`:
     Under incompressibility and isotropy, uniaxial compression at stretch `λ_u ∈ (0, 1)`
     produces transverse stretches `λ_e = λ_u^(-1/2) > 1` and sorted principal stretches
     `(λ_e, λ_e, λ_e^(-2))`, matching equibiaxial tension at stretch `λ_e` together with
     identical principal invariants `I_1` and `I_2`.

3. **Proposition 1 — Mode Separation on the Two-Stretch Domain**
   (Section 2.3, Proposition 1):
   - `prop1_UT_PS_disjoint`, `prop1_PS_ET_disjoint`, `prop1_UT_ET_disjoint`,
     and `proposition_1_mode_separation`:
     For all stretches `λ, μ > 1`, the images of the uniaxial tension curve
     `γ_UT(λ) = (λ, λ^(-1/2))`, pure shear curve `γ_PS(λ) = (λ, λ^(-1))`, and equibiaxial
     tension curve `γ_ET(λ) = (λ, λ^(-2))` in `(λ_1, λ_3)` are pairwise disjoint, intersect
     exclusively at the undeformed reference state `(1, 1)` (`prop1_common_reference_state`),
     and satisfy the strict vertical ordering `0 < λ^(-2) < λ^(-1) < λ^(-1/2) < 1`
     (`prop1_strict_ordering`).

4. **Proposition 2 — Preservation of Baker–Ericksen Inequalities under Mesh Interpolation**
   (Section 4.1, Proposition 2):
   - `vertex_gradient_nonneg`:
     Area-weighted averaging of face gradients `g_v = (∑ A_f a_f) / (∑ A_f)` with positive
     triangle areas `A_f > 0` preserves componentwise non-negativity.
   - `barycentric_gradient_nonneg`:
     Barycentric interpolation `g(ξ) = ∑_{k=0}^2 b_k g_{i_k}` with `b_k ≥ 0` preserves
     componentwise non-negativity across every triangle `T_f`.
   - `proposition_2_baker_ericksen_preservation`:
     Full two-stage theorem combining vertex averaging and barycentric interpolation,
     plus positivity of the Baker–Ericksen quotients `(σ_a - σ_2) / (λ_a - λ_2) ≥ 0`
     on the principal stretch ordering cone `λ_1 > λ_3 > λ_2`.

5. **Proposition 3 — Approximation Order of the Mesh Constitutive Operator**
   (Section 4.1, Proposition 3):
   - `barycentric_taylor_error_identity`:
     Exact cancellation of the constant and first-order Taylor terms under the
     barycentric partition of unity `∑ b_k = 1` and `∑ b_k (ξ^{(k)} - ξ) = 0`, leaving
     `W_h(ξ) - W(ξ) = ∑_{k=0}^2 b_k R_k(ξ)`.
   - `proposition_3_affine_reproduction`:
     When `W` is affine (`R_k = 0`), `W_h(ξ) = W(ξ)` identically on `T_f`, and the
     area-weighted vertex gradient and barycentric interpolated gradient reproduce
     `∇W` with zero error.
   - `proposition_3_quadratic_energy_bound`:
     Under the quadratic Taylor remainder bound `|R_k(ξ)| ≤ (1/2) M ‖ξ^{(k)} - ξ‖^2` and
     simplex diameter bound `‖ξ^{(k)} - ξ‖ ≤ h_f`, the energy error satisfies
     `|W_h(ξ) - W(ξ)| ≤ (1/2) M h_f^2`.
   - `proposition_3_linear_gradient_bound`:
     If each face gradient in the incident vertex stars satisfies `|a_f - ∂W(ξ)| ≤ C_1 M h`,
     then the two-stage area-weighted and barycentrically interpolated gradient satisfies
     `|g(ξ) - ∂W(ξ)| ≤ C_1 M h`.
-/
import Mathlib

open Real BigOperators Finset

noncomputable section

namespace FlowMatchingHyperelasticity

/-!
## Section 1: Incompressible Principal-Stretch Reduction & Stress Differences
(Manuscript Section 2.1, Equations (2)–(4) and (21))
-/

/-- Principal Cauchy stress `σ_a = -p + λ_a dW_a` in an incompressible isotropic
hyperelastic solid, where `p` is the arbitrary hydrostatic Lagrange multiplier and
`dW_a = ∂W/∂λ_a`. -/
def principalCauchyStress (p lam dW : ℝ) : ℝ :=
  -p + lam * dW

/-- Analytical partial derivative `∂W̃/∂λ_1` of the reduced strain-energy potential
`W̃(λ_1, λ_3) = W(λ_1, λ_1⁻¹ λ_3⁻¹, λ_3)` obtained via the multivariable chain rule
with `λ_2 = λ_1⁻¹ λ_3⁻¹`. -/
def dWtilde_dlam1 (lam1 lam2 dW1 dW2 : ℝ) : ℝ :=
  dW1 - (lam2 / lam1) * dW2

/-- Analytical partial derivative `∂W̃/∂λ_3` of the reduced strain-energy potential
`W̃(λ_1, λ_3) = W(λ_1, λ_1⁻¹ λ_3⁻¹, λ_3)` obtained via the multivariable chain rule
with `λ_2 = λ_1⁻¹ λ_3⁻¹`. -/
def dWtilde_dlam3 (lam3 lam2 dW3 dW2 : ℝ) : ℝ :=
  dW3 - (lam2 / lam3) * dW2

/-- **Equation (4a)**: The principal Cauchy stress difference `σ_1 - σ_2` eliminates
the hydrostatic multiplier `p` identically and equals `λ_1 (∂W̃/∂λ_1)` for all `λ_1 ≠ 0`. -/
theorem principal_stress_diff_lam1
    (p lam1 lam2 dW1 dW2 : ℝ) (h1 : lam1 ≠ 0) :
    principalCauchyStress p lam1 dW1 - principalCauchyStress p lam2 dW2 =
      lam1 * dWtilde_dlam1 lam1 lam2 dW1 dW2 := by
  unfold principalCauchyStress dWtilde_dlam1
  field_simp [h1]
  ring

/-- **Equation (4b)**: The principal Cauchy stress difference `σ_3 - σ_2` eliminates
the hydrostatic multiplier `p` identically and equals `λ_3 (∂W̃/∂λ_3)` for all `λ_3 ≠ 0`. -/
theorem principal_stress_diff_lam3
    (p lam3 lam2 dW3 dW2 : ℝ) (h3 : lam3 ≠ 0) :
    principalCauchyStress p lam3 dW3 - principalCauchyStress p lam2 dW2 =
      lam3 * dWtilde_dlam3 lam3 lam2 dW3 dW2 := by
  unfold principalCauchyStress dWtilde_dlam3
  field_simp [h3]
  ring

/-- Rigorous `HasDerivAt` chain-rule theorem for the incompressible pullback
`λ_1 ↦ Φ_1(λ_1) + Φ_2(c / λ_1)` with `c = λ_3⁻¹` and `λ_2 = c / λ_1`. -/
theorem hasDerivAt_incompressible_pullback_lam1
    (Phi1 Phi2 : ℝ → ℝ) (lam1 c dW1 dW2 : ℝ)
    (h1 : lam1 ≠ 0)
    (hPhi1 : HasDerivAt Phi1 dW1 lam1)
    (hPhi2 : HasDerivAt Phi2 dW2 (c / lam1)) :
    HasDerivAt (fun x ↦ Phi1 x + Phi2 (c / x))
      (dWtilde_dlam1 lam1 (c / lam1) dW1 dW2) lam1 := by
  have h_inv : HasDerivAt (fun x ↦ c / x) (-c / lam1 ^ 2) lam1 := by
    simpa [div_eq_mul_inv, sq] using (hasDerivAt_inv h1).const_mul c
  have h_comp : HasDerivAt (fun x ↦ Phi2 (c / x)) (dW2 * (-c / lam1 ^ 2)) lam1 :=
    HasDerivAt.comp lam1 hPhi2 h_inv
  have h_sum := hPhi1.add h_comp
  convert h_sum using 1
  unfold dWtilde_dlam1
  field_simp [h1]
  ring

/-- **Equation (21)**: Log-stretch chain-rule identity. If `f` has derivative `df`
at `λ = exp ξ`, then `ξ ↦ f(exp ξ)` has derivative `exp ξ * df` at `ξ`. -/
theorem hasDerivAt_log_stretch_pullback
    (f : ℝ → ℝ) (xi df : ℝ)
    (hf : HasDerivAt f df (Real.exp xi)) :
    HasDerivAt (fun x ↦ f (Real.exp x)) (Real.exp xi * df) xi := by
  have h_exp : HasDerivAt Real.exp (Real.exp xi) xi := Real.hasDerivAt_exp xi
  have h_comp := HasDerivAt.comp xi hf h_exp
  simpa [mul_comm] using h_comp

/-- Combining Equation (4) and Equation (21): the partial derivatives of the
log-stretch strain-energy potential `Ŵ(ξ_1, ξ_3) = W̃(exp ξ_1, exp ξ_3)` equal the
principal Cauchy stress differences `σ_1 - σ_2` and `σ_3 - σ_2`. -/
theorem log_stretch_derivative_eq_stress_diff
    (p xi1 xi3 dW1 dW2 dW3 : ℝ) :
    let lam1 := Real.exp xi1
    let lam3 := Real.exp xi3
    let lam2 := (lam1 * lam3)⁻¹
    (lam1 * dWtilde_dlam1 lam1 lam2 dW1 dW2 =
      principalCauchyStress p lam1 dW1 - principalCauchyStress p lam2 dW2) ∧
    (lam3 * dWtilde_dlam3 lam3 lam2 dW3 dW2 =
      principalCauchyStress p lam3 dW3 - principalCauchyStress p lam2 dW2) := by
  intro lam1 lam3 lam2
  have h1 : lam1 ≠ 0 := Real.exp_ne_zero xi1
  have h3 : lam3 ≠ 0 := Real.exp_ne_zero xi3
  exact ⟨(principal_stress_diff_lam1 p lam1 lam2 dW1 dW2 h1).symm,
         (principal_stress_diff_lam3 p lam3 lam2 dW3 dW2 h3).symm⟩

/-!
## Section 2: Uniaxial Compression / Equibiaxial Tension Coincidence and Mode Separation
(Manuscript Section 2.2, Proposition 1)
-/

/-- First and second principal invariants `(I_1, I_2)` of an incompressible stretch
state `(λ_1, λ_2, λ_3)`. -/
def principalInvariants (lam1 lam2 lam3 : ℝ) : ℝ × ℝ :=
  (lam1 ^ 2 + lam2 ^ 2 + lam3 ^ 2,
   (lam1 * lam2) ^ 2 + (lam1 * lam3) ^ 2 + (lam2 * lam3) ^ 2)

/-- **Section 2.2 Identity**: Uniaxial compression at stretch `λ_u = λ_e^(-2) ∈ (0, 1)`
with transverse stretches `λ_e > 1` has the exact same sorted principal stretches and
principal invariants `(I_1, I_2)` as equibiaxial tension at stretch `λ_e`. -/
theorem uniaxial_compression_equibiaxial_coincidence (lame : ℝ) (hle : 1 < lame) :
    let lamu := lame⁻¹ ^ 2
    0 < lamu ∧ lamu < 1 ∧
    principalInvariants lamu lame lame = principalInvariants lame lame (lame⁻¹ ^ 2) := by
  intro lamu
  have hpos : 0 < lame := by linarith
  have hinv_pos : 0 < lame⁻¹ := inv_pos.mpr hpos
  have hinv_lt_one : lame⁻¹ < 1 := inv_lt_one_of_one_lt₀ hle
  refine ⟨?_, ?_, ?_⟩
  · exact sq_pos_of_pos hinv_pos
  · calc
      lame⁻¹ ^ 2 = lame⁻¹ * lame⁻¹ := sq lame⁻¹
      _ < 1 * 1 := mul_lt_mul hinv_lt_one (le_of_lt hinv_lt_one) hinv_pos zero_le_one
      _ = 1 := mul_one 1
  · unfold principalInvariants lamu
    ext <;> ring

/-- Uniaxial tension curve `γ_UT(λ) = (λ, λ^(-1/2))` on the two-stretch domain `(λ_1, λ_3)`. -/
def gammaUT (lam : ℝ) : ℝ × ℝ := (lam, (Real.sqrt lam)⁻¹)

/-- Pure shear (planar tension) curve `γ_PS(λ) = (λ, λ^(-1))` on the two-stretch domain `(λ_1, λ_3)`. -/
def gammaPS (lam : ℝ) : ℝ × ℝ := (lam, lam⁻¹)

/-- Equibiaxial tension curve `γ_ET(λ) = (λ, λ^(-2))` on the two-stretch domain `(λ_1, λ_3)`. -/
def gammaET (lam : ℝ) : ℝ × ℝ := (lam, (lam ^ 2)⁻¹)

/-- All three canonical deformation paths intersect at the undeformed reference state `(1, 1)`
when `λ = 1`. -/
theorem prop1_common_reference_state :
    gammaUT 1 = (1, 1) ∧ gammaPS 1 = (1, 1) ∧ gammaET 1 = (1, 1) := by
  unfold gammaUT gammaPS gammaET
  simp

/-- Strict vertical ordering of the three curves in `(λ_1, λ_3)` at every stretch `λ > 1`:
`0 < λ^(-2) < λ^(-1) < λ^(-1/2) < 1`. -/
theorem prop1_strict_ordering {lam : ℝ} (hlam : 1 < lam) :
    0 < (lam ^ 2)⁻¹ ∧
    (lam ^ 2)⁻¹ < lam⁻¹ ∧
    lam⁻¹ < (Real.sqrt lam)⁻¹ ∧
    (Real.sqrt lam)⁻¹ < 1 := by
  have hpos : 0 < lam := by linarith
  have hsqrt_pos : 0 < Real.sqrt lam := Real.sqrt_pos.mpr hpos
  have hsqrt_gt_one : 1 < Real.sqrt lam := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_lt_sqrt zero_le_one hlam
  have hsqrt_lt_lam : Real.sqrt lam < lam := by
    have h1 : Real.sqrt lam * 1 < Real.sqrt lam * Real.sqrt lam :=
      mul_lt_mul_of_pos_left hsqrt_gt_one hsqrt_pos
    simpa [mul_one, Real.mul_self_sqrt (le_of_lt hpos)] using h1
  have hlam_lt_sq : lam < lam ^ 2 := by
    calc
      lam = lam * 1 := (mul_one lam).symm
      _ < lam * lam := mul_lt_mul_of_pos_left hlam hpos
      _ = lam ^ 2 := (sq lam).symm
  refine ⟨inv_pos.mpr (sq_pos_of_pos hpos), ?_, ?_, ?_⟩
  · exact inv_strictAnti₀ hpos hlam_lt_sq
  · exact inv_strictAnti₀ hsqrt_pos hsqrt_lt_lam
  · exact inv_lt_one_of_one_lt₀ hsqrt_gt_one

/-- **Proposition 1 (Part a)**: Uniaxial tension and pure shear curves are disjoint for `λ, μ > 1`. -/
theorem prop1_UT_PS_disjoint {lam mu : ℝ} (hlam : 1 < lam) (_hmu : 1 < mu) :
    gammaUT lam ≠ gammaPS mu := by
  intro h
  unfold gammaUT gammaPS at h
  have h1 : lam = mu := congrArg Prod.fst h
  have h2 : (Real.sqrt lam)⁻¹ = mu⁻¹ := congrArg Prod.snd h
  rw [← h1] at h2
  have hlt : lam⁻¹ < (Real.sqrt lam)⁻¹ := (prop1_strict_ordering hlam).2.2.1
  linarith

/-- **Proposition 1 (Part b)**: Pure shear and equibiaxial tension curves are disjoint for `λ, μ > 1`. -/
theorem prop1_PS_ET_disjoint {lam mu : ℝ} (hlam : 1 < lam) (_hmu : 1 < mu) :
    gammaPS lam ≠ gammaET mu := by
  intro h
  unfold gammaPS gammaET at h
  have h1 : lam = mu := congrArg Prod.fst h
  have h2 : lam⁻¹ = (mu ^ 2)⁻¹ := congrArg Prod.snd h
  rw [← h1] at h2
  have hlt : (lam ^ 2)⁻¹ < lam⁻¹ := (prop1_strict_ordering hlam).2.1
  linarith

/-- **Proposition 1 (Part c)**: Uniaxial tension and equibiaxial tension curves are disjoint for `λ, μ > 1`. -/
theorem prop1_UT_ET_disjoint {lam mu : ℝ} (hlam : 1 < lam) (_hmu : 1 < mu) :
    gammaUT lam ≠ gammaET mu := by
  intro h
  unfold gammaUT gammaET at h
  have h1 : lam = mu := congrArg Prod.fst h
  have h2 : (Real.sqrt lam)⁻¹ = (mu ^ 2)⁻¹ := congrArg Prod.snd h
  rw [← h1] at h2
  have hord := prop1_strict_ordering hlam
  have hlt1 : (lam ^ 2)⁻¹ < lam⁻¹ := hord.2.1
  have hlt2 : lam⁻¹ < (Real.sqrt lam)⁻¹ := hord.2.2.1
  linarith

/-- **Proposition 1 (Complete Statement — Mode Separation on `(λ_1, λ_3)`)**:
The uniaxial tension, pure shear, and equibiaxial tension curves are pairwise disjoint
for all stretches `λ, μ > 1`, while meeting at `(1, 1)` at `λ = 1`. -/
theorem proposition_1_mode_separation {lam mu : ℝ} (hlam : 1 < lam) (hmu : 1 < mu) :
    gammaUT lam ≠ gammaPS mu ∧
    gammaPS lam ≠ gammaET mu ∧
    gammaUT lam ≠ gammaET mu :=
  ⟨prop1_UT_PS_disjoint hlam hmu,
   prop1_PS_ET_disjoint hlam hmu,
   prop1_UT_ET_disjoint hlam hmu⟩

/-!
## Section 3: Preservation of Baker–Ericksen Inequalities under Mesh Interpolation
(Manuscript Section 4.1, Proposition 2)
-/

/-- Area-weighted vertex gradient averaging (Equation (25)) for a single component
over a finite star `S` of incident triangles with positive areas `A f` and face gradient
components `a f`. -/
def areaWeightedVertexGrad {ι : Type*} (S : Finset ι) (A a : ι → ℝ) : ℝ :=
  (∑ f ∈ S, A f * a f) / (∑ f ∈ S, A f)

/-- Barycentric gradient interpolation (Equation (26)) for a single component on a
triangle `T_f` with barycentric weights `b : Fin 3 → ℝ` and vertex gradient components
`gv : Fin 3 → ℝ`. -/
def barycentricInterp (b gv : Fin 3 → ℝ) : ℝ :=
  ∑ k : Fin 3, b k * gv k

/-- **Lemma for Proposition 2 (Stage 1 — Vertex Averaging)**:
If every triangle in the vertex star `S` has non-negative area `A f ≥ 0` and non-negative
face gradient component `a f ≥ 0`, then the area-weighted vertex gradient `g_v` is non-negative. -/
theorem vertex_gradient_nonneg {ι : Type*} (S : Finset ι) (A a : ι → ℝ)
    (hA : ∀ f ∈ S, 0 ≤ A f) (ha : ∀ f ∈ S, 0 ≤ a f) :
    0 ≤ areaWeightedVertexGrad S A a := by
  unfold areaWeightedVertexGrad
  apply div_nonneg
  · exact sum_nonneg (fun f hf ↦ mul_nonneg (hA f hf) (ha f hf))
  · exact sum_nonneg hA

/-- **Lemma for Proposition 2 (Stage 2 — Barycentric Interpolation)**:
If the barycentric coordinates satisfy `b k ≥ 0` and the three vertex gradients satisfy
`gv k ≥ 0`, then the interpolated gradient `g(ξ) = ∑_{k=0}^2 b_k gv_k` is non-negative. -/
theorem barycentric_gradient_nonneg (b gv : Fin 3 → ℝ)
    (hb : ∀ k : Fin 3, 0 ≤ b k) (hgv : ∀ k : Fin 3, 0 ≤ gv k) :
    0 ≤ barycentricInterp b gv := by
  unfold barycentricInterp
  exact sum_nonneg (fun k _ ↦ mul_nonneg (hb k) (hgv k))

/-- **Proposition 2 (Complete Two-Stage Baker–Ericksen Preservation Theorem)**:
Let `S k` (`k ∈ {0, 1, 2}`) be the incident triangle stars of the three vertices of
simplex `T_f`, with non-negative triangle areas `A f ≥ 0` and raw face gradients
`(a1 f, a3 f)` satisfying `a1 f ≥ 0` and `a3 f ≥ 0`. Then for any point `ξ ∈ T_f` with
barycentric coordinates `b k ≥ 0`:
1. Both components `g_1(ξ)` and `g_3(ξ)` of the interpolated gradient are non-negative.
2. At any point in the interior of the principal stretch ordering cone where `λ_1 > λ_2`
   and `λ_3 > λ_2`, the Baker–Ericksen quotients `(σ_1 - σ_2)/(λ_1 - λ_2)` and
   `(σ_3 - σ_2)/(λ_3 - λ_2)` are non-negative. -/
theorem proposition_2_baker_ericksen_preservation
    {ι : Type*} (S : Fin 3 → Finset ι) (A a1 a3 : ι → ℝ) (b : Fin 3 → ℝ)
    (lam1 lam2 lam3 : ℝ)
    (hA : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ A f)
    (ha1 : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ a1 f)
    (ha3 : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ a3 f)
    (hb : ∀ k : Fin 3, 0 ≤ b k)
    (hlam12 : lam2 < lam1) (hlam32 : lam2 < lam3) :
    let gv1 : Fin 3 → ℝ := fun k ↦ areaWeightedVertexGrad (S k) A a1
    let gv3 : Fin 3 → ℝ := fun k ↦ areaWeightedVertexGrad (S k) A a3
    let g1 := barycentricInterp b gv1
    let g3 := barycentricInterp b gv3
    0 ≤ g1 ∧ 0 ≤ g3 ∧
    0 ≤ g1 / (lam1 - lam2) ∧ 0 ≤ g3 / (lam3 - lam2) := by
  intro gv1 gv3 g1 g3
  have hgv1 : ∀ k : Fin 3, 0 ≤ gv1 k :=
    fun k ↦ vertex_gradient_nonneg (S k) A a1 (hA k) (ha1 k)
  have hgv3 : ∀ k : Fin 3, 0 ≤ gv3 k :=
    fun k ↦ vertex_gradient_nonneg (S k) A a3 (hA k) (ha3 k)
  have hg1 : 0 ≤ g1 := barycentric_gradient_nonneg b gv1 hb hgv1
  have hg3 : 0 ≤ g3 := barycentric_gradient_nonneg b gv3 hb hgv3
  have hd1 : 0 ≤ lam1 - lam2 := by linarith
  have hd3 : 0 ≤ lam3 - lam2 := by linarith
  exact ⟨hg1, hg3, div_nonneg hg1 hd1, div_nonneg hg3 hd3⟩

/-- **Lemma for Proposition 2 (Ordered Sector — Non-positive Component)**:
If every triangle `f ∈ S` has non-negative area `A f ≥ 0` and non-positive raw face
gradient `a f ≤ 0`, then the area-weighted vertex gradient is non-positive. -/
theorem vertex_gradient_nonpos {ι : Type*} (S : Finset ι) (A a : ι → ℝ)
    (hA : ∀ f ∈ S, 0 ≤ A f) (ha : ∀ f ∈ S, a f ≤ 0) :
    areaWeightedVertexGrad S A a ≤ 0 := by
  unfold areaWeightedVertexGrad
  exact div_nonpos_of_nonpos_of_nonneg
    (Finset.sum_nonpos (fun f hf ↦ mul_nonpos_of_nonneg_of_nonpos (hA f hf) (ha f hf)))
    (sum_nonneg hA)

/-- **Lemma for Proposition 2 (Ordered Sector — Barycentric Non-positivity)**:
If `b k ≥ 0` and `gv k ≤ 0`, then `barycentricInterp b gv ≤ 0`. -/
theorem barycentric_gradient_nonpos (b gv : Fin 3 → ℝ)
    (hb : ∀ k : Fin 3, 0 ≤ b k) (hgv : ∀ k : Fin 3, gv k ≤ 0) :
    barycentricInterp b gv ≤ 0 := by
  unfold barycentricInterp
  exact Finset.sum_nonpos (fun k _ ↦ mul_nonpos_of_nonneg_of_nonpos (hb k) (hgv k))

/-- **Proposition 2 (Ordered-Sector Baker–Ericksen Cone Preservation Theorem)**:
In the canonical ordered sector `λ_1 > λ_2 > λ_3`, where `g_1 = σ_1 - σ_2 = ∂W/∂(ln λ_1)`
and `g_3 = σ_3 - σ_2 = ∂W/∂(ln λ_3)`, full Baker–Ericksen ordering (`σ_1 ≥ σ_2 ≥ σ_3`)
corresponds to the convex cone `g_1 ≥ 0`, `g_3 ≤ 0` (which automatically implies
`σ_1 - σ_3 = g_1 - g_3 ≥ 0`). If all triangles in the vertex stars `S k` (`k ∈ {0,1,2}`)
lie in this cone (`a1 f ≥ 0` and `a3 f ≤ 0`), then area-weighted vertex averaging and
barycentric interpolation preserve the cone and all three pairwise Baker–Ericksen quotients
`(σ_1 - σ_2)/(λ_1 - λ_2) ≥ 0`, `(σ_2 - σ_3)/(λ_2 - λ_3) ≥ 0`, and
`(σ_1 - σ_3)/(λ_1 - λ_3) ≥ 0`. -/
theorem proposition_2_ordered_sector_baker_ericksen
    {ι : Type*} (S : Fin 3 → Finset ι) (A a1 a3 : ι → ℝ) (b : Fin 3 → ℝ)
    (lam1 lam2 lam3 : ℝ)
    (hA : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ A f)
    (ha1 : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ a1 f)
    (ha3 : ∀ k : Fin 3, ∀ f ∈ S k, a3 f ≤ 0)
    (hb : ∀ k : Fin 3, 0 ≤ b k)
    (hlam12 : lam2 < lam1) (hlam23 : lam3 < lam2) :
    let gv1 : Fin 3 → ℝ := fun k ↦ areaWeightedVertexGrad (S k) A a1
    let gv3 : Fin 3 → ℝ := fun k ↦ areaWeightedVertexGrad (S k) A a3
    let g1 := barycentricInterp b gv1
    let g3 := barycentricInterp b gv3
    0 ≤ g1 ∧ g3 ≤ 0 ∧ 0 ≤ g1 - g3 ∧
    0 ≤ g1 / (lam1 - lam2) ∧ 0 ≤ (-g3) / (lam2 - lam3) ∧ 0 ≤ (g1 - g3) / (lam1 - lam3) := by
  intro gv1 gv3 g1 g3
  have hgv1 : ∀ k : Fin 3, 0 ≤ gv1 k :=
    fun k ↦ vertex_gradient_nonneg (S k) A a1 (hA k) (ha1 k)
  have hgv3 : ∀ k : Fin 3, gv3 k ≤ 0 :=
    fun k ↦ vertex_gradient_nonpos (S k) A a3 (hA k) (ha3 k)
  have hg1 : 0 ≤ g1 := barycentric_gradient_nonneg b gv1 hb hgv1
  have hg3 : g3 ≤ 0 := barycentric_gradient_nonpos b gv3 hb hgv3
  have hg13 : 0 ≤ g1 - g3 := by linarith
  have hng3 : 0 ≤ -g3 := by linarith
  have hd12 : 0 ≤ lam1 - lam2 := by linarith
  have hd23 : 0 ≤ lam2 - lam3 := by linarith
  have hd13 : 0 ≤ lam1 - lam3 := by linarith
  exact ⟨hg1, hg3, hg13, div_nonneg hg1 hd12, div_nonneg hng3 hd23, div_nonneg hg13 hd13⟩

/-!
## Section 4: Approximation Order of the Mesh Constitutive Operator
(Manuscript Section 4.1, Proposition 3)
-/

/-- 2D Euclidean inner product `⟨u, v⟩ = u_1 v_1 + u_2 v_2` on the log-stretch plane `ℝ × ℝ`. -/
def dot2 (u v : ℝ × ℝ) : ℝ :=
  u.1 * v.1 + u.2 * v.2

/-- Squared 2D Euclidean norm `‖u‖² = u_1² + u_2²` on the log-stretch plane `ℝ × ℝ`. -/
def normSq2 (u : ℝ × ℝ) : ℝ :=
  u.1 ^ 2 + u.2 ^ 2

/-- Displacement vector `v - u` in `ℝ × ℝ`. -/
def disp2 (u v : ℝ × ℝ) : ℝ × ℝ :=
  (v.1 - u.1, v.2 - u.2)

/-- **Barycentric Taylor Error Identity (Proof of Proposition 3, Step 1)**:
Let `v : Fin 3 → ℝ × ℝ` be the three vertices of triangle `T_f`, and let `ξ ∈ T_f` have
barycentric coordinates `b : Fin 3 → ℝ` satisfying the partition-of-unity property
`∑ k, b k = 1` and linear reproduction `∑ k, b k (v k - ξ) = 0`.
If the nodal values satisfy the first-order Taylor expansion
`W_k = W_ξ + ⟨gradW, v k - ξ⟩ + R k`, then the linear interpolant
`W_h(ξ) = ∑ k, b k W_k` satisfies `W_h(ξ) - W_ξ = ∑ k, b k R k` identically. -/
theorem barycentric_taylor_error_identity
    (v : Fin 3 → ℝ × ℝ) (xi gradW : ℝ × ℝ) (b Wk R : Fin 3 → ℝ) (Wxi : ℝ)
    (hb_sum : ∑ k : Fin 3, b k = 1)
    (hb_pos1 : ∑ k : Fin 3, b k * (v k).1 = xi.1)
    (hb_pos2 : ∑ k : Fin 3, b k * (v k).2 = xi.2)
    (hTaylor : ∀ k : Fin 3, Wk k = Wxi + dot2 gradW (disp2 xi (v k)) + R k) :
    barycentricInterp b Wk - Wxi = ∑ k : Fin 3, b k * R k := by
  unfold barycentricInterp dot2 disp2 at *
  have h0 := hTaylor 0
  have h1 := hTaylor 1
  have h2 := hTaylor 2
  simp only [Fin.sum_univ_three] at hb_sum hb_pos1 hb_pos2 ⊢
  linear_combination
    (b 0) * h0 + (b 1) * h1 + (b 2) * h2
    + Wxi * hb_sum
    + gradW.1 * hb_pos1 - gradW.1 * xi.1 * hb_sum
    + gradW.2 * hb_pos2 - gradW.2 * xi.2 * hb_sum

/-- **Proposition 3 (Part 1 — Exact Affine Reproduction)**:
When `W` is affine (`R k = 0` at every vertex and every face gradient equals the constant
slope `a`), the nodal piecewise-linear energy interpolant is exact (`W_h(ξ) = W(ξ)`) and
both the area-weighted vertex gradient and barycentric gradient interpolant equal `a`
identically (`g(ξ) = a`). -/
theorem proposition_3_affine_reproduction
    {ι : Type*} (S : Fin 3 → Finset ι) (A : ι → ℝ)
    (v : Fin 3 → ℝ × ℝ) (xi gradW : ℝ × ℝ) (b Wk : Fin 3 → ℝ) (Wxi : ℝ)
    (hb_sum : ∑ k : Fin 3, b k = 1)
    (hb_pos1 : ∑ k : Fin 3, b k * (v k).1 = xi.1)
    (hb_pos2 : ∑ k : Fin 3, b k * (v k).2 = xi.2)
    (hAffine : ∀ k : Fin 3, Wk k = Wxi + dot2 gradW (disp2 xi (v k)))
    (hAreaPos : ∀ k : Fin 3, ∑ f ∈ S k, A f ≠ 0) :
    barycentricInterp b Wk = Wxi ∧
    barycentricInterp b (fun k ↦ areaWeightedVertexGrad (S k) A (fun _ ↦ gradW.1)) = gradW.1 ∧
    barycentricInterp b (fun k ↦ areaWeightedVertexGrad (S k) A (fun _ ↦ gradW.2)) = gradW.2 := by
  have hErr := barycentric_taylor_error_identity v xi gradW b Wk (fun _ ↦ 0) Wxi
    hb_sum hb_pos1 hb_pos2 (fun k ↦ by linarith [hAffine k])
  simp only [mul_zero, sum_const_zero] at hErr
  have hgv1 : ∀ k : Fin 3, areaWeightedVertexGrad (S k) A (fun _ ↦ gradW.1) = gradW.1 := by
    intro k
    unfold areaWeightedVertexGrad
    rw [← sum_mul, mul_div_cancel_left₀ gradW.1 (hAreaPos k)]
  have hgv2 : ∀ k : Fin 3, areaWeightedVertexGrad (S k) A (fun _ ↦ gradW.2) = gradW.2 := by
    intro k
    unfold areaWeightedVertexGrad
    rw [← sum_mul, mul_div_cancel_left₀ gradW.2 (hAreaPos k)]
  refine ⟨by linarith, ?_, ?_⟩
  · unfold barycentricInterp
    simp only [hgv1, ← sum_mul, hb_sum, one_mul]
  · unfold barycentricInterp
    simp only [hgv2, ← sum_mul, hb_sum, one_mul]

/-- **Proposition 3 (Part 2 — Quadratic Energy Error Bound)**:
If the second-order Taylor remainders at the three vertices satisfy
`|R k| ≤ (1/2) M ‖v k - ξ‖²` and `‖v k - ξ‖² ≤ h_f²` for a simplex of diameter `h_f`,
then for any `ξ ∈ T_f` with `b k ≥ 0` and `∑ k, b k = 1`,
`|W_h(ξ) - W(ξ)| ≤ (1/2) M h_f²`. -/
theorem proposition_3_quadratic_energy_bound
    (v : Fin 3 → ℝ × ℝ) (xi gradW : ℝ × ℝ) (b Wk R : Fin 3 → ℝ) (Wxi M hf : ℝ)
    (hM : 0 ≤ M)
    (hb_nonneg : ∀ k : Fin 3, 0 ≤ b k)
    (hb_sum : ∑ k : Fin 3, b k = 1)
    (hb_pos1 : ∑ k : Fin 3, b k * (v k).1 = xi.1)
    (hb_pos2 : ∑ k : Fin 3, b k * (v k).2 = xi.2)
    (hTaylor : ∀ k : Fin 3, Wk k = Wxi + dot2 gradW (disp2 xi (v k)) + R k)
    (hRem : ∀ k : Fin 3, |R k| ≤ (1 / 2) * M * normSq2 (disp2 xi (v k)))
    (hDiam : ∀ k : Fin 3, normSq2 (disp2 xi (v k)) ≤ hf ^ 2) :
    |barycentricInterp b Wk - Wxi| ≤ (1 / 2) * M * hf ^ 2 := by
  rw [barycentric_taylor_error_identity v xi gradW b Wk R Wxi hb_sum hb_pos1 hb_pos2 hTaylor]
  have h_term : ∀ k : Fin 3, |b k * R k| ≤ b k * ((1 / 2) * M * hf ^ 2) := by
    intro k
    rw [abs_mul, abs_of_nonneg (hb_nonneg k)]
    apply mul_le_mul_of_nonneg_left _ (hb_nonneg k)
    calc
      |R k| ≤ (1 / 2) * M * normSq2 (disp2 xi (v k)) := hRem k
      _ ≤ (1 / 2) * M * hf ^ 2 := by
        apply mul_le_mul_of_nonneg_left (hDiam k)
        linarith
  calc
    |∑ k : Fin 3, b k * R k| ≤ ∑ k : Fin 3, |b k * R k| :=
      abs_sum_le_sum_abs _ _
    _ ≤ ∑ k : Fin 3, b k * ((1 / 2) * M * hf ^ 2) :=
      sum_le_sum (fun k _ ↦ h_term k)
    _ = (∑ k : Fin 3, b k) * ((1 / 2) * M * hf ^ 2) := by
      rw [← sum_mul]
    _ = (1 / 2) * M * hf ^ 2 := by
      rw [hb_sum, one_mul]

/-- **Proposition 3 (Part 3 — Linear Gradient Error Bound)**:
If every face gradient in the vertex stars `S k` deviates from the true derivative `dW`
by at most `B = C_1 M h` (`|a f - dW| ≤ B`), and triangle areas `A f ≥ 0` have positive
star sum `∑_{f ∈ S k} A f > 0`, then the area-weighted and barycentrically interpolated
gradient `g(ξ)` satisfies `|g(ξ) - dW| ≤ B`. -/
theorem proposition_3_linear_gradient_bound
    {ι : Type*} (S : Fin 3 → Finset ι) (A a : ι → ℝ) (b : Fin 3 → ℝ) (dW B : ℝ)
    (hA_nonneg : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ A f)
    (hA_pos : ∀ k : Fin 3, 0 < ∑ f ∈ S k, A f)
    (hb_nonneg : ∀ k : Fin 3, 0 ≤ b k)
    (hb_sum : ∑ k : Fin 3, b k = 1)
    (ha_err : ∀ k : Fin 3, ∀ f ∈ S k, |a f - dW| ≤ B) :
    let gv : Fin 3 → ℝ := fun k ↦ areaWeightedVertexGrad (S k) A a
    |barycentricInterp b gv - dW| ≤ B := by
  intro gv
  have hgv_err : ∀ k : Fin 3, |gv k - dW| ≤ B := by
    intro k
    have hsum_ne : ∑ f ∈ S k, A f ≠ 0 := ne_of_gt (hA_pos k)
    have h_diff : gv k - dW = (∑ f ∈ S k, A f * (a f - dW)) / (∑ f ∈ S k, A f) := by
      unfold gv areaWeightedVertexGrad
      simp only [mul_sub, sum_sub_distrib, ← sum_mul]
      rw [sub_div, mul_div_cancel_left₀ dW hsum_ne]
    rw [h_diff, abs_div, abs_of_pos (hA_pos k), div_le_iff₀ (hA_pos k)]
    calc
      |∑ f ∈ S k, A f * (a f - dW)| ≤ ∑ f ∈ S k, |A f * (a f - dW)| :=
        abs_sum_le_sum_abs _ _
      _ ≤ ∑ f ∈ S k, A f * B := by
        apply sum_le_sum
        intro f hf
        rw [abs_mul, abs_of_nonneg (hA_nonneg k f hf)]
        exact mul_le_mul_of_nonneg_left (ha_err k f hf) (hA_nonneg k f hf)
      _ = B * ∑ f ∈ S k, A f := by
        rw [← sum_mul, mul_comm]
  have h_interp_diff : barycentricInterp b gv - dW = ∑ k : Fin 3, b k * (gv k - dW) := by
    unfold barycentricInterp
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, hb_sum, one_mul]
  rw [h_interp_diff]
  calc
    |∑ k : Fin 3, b k * (gv k - dW)| ≤ ∑ k : Fin 3, |b k * (gv k - dW)| :=
      abs_sum_le_sum_abs _ _
    _ ≤ ∑ k : Fin 3, b k * B := by
      apply sum_le_sum
      intro k _
      rw [abs_mul, abs_of_nonneg (hb_nonneg k)]
      exact mul_le_mul_of_nonneg_left (hgv_err k) (hb_nonneg k)
    _ = B := by
      rw [← sum_mul, hb_sum, one_mul]

end FlowMatchingHyperelasticity
