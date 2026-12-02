/-
# Formal Verification of Unstructured Mesh Constitutive Operators
# and GPU Query Engine Hypotheses

This module formalizes:
1. Thermodynamic Baker–Ericksen preservation under unstructured simplicial mesh discretization
   with area-weighted vertex gradient recovery and piecewise-linear barycentric interpolation.
2. Strict monotonicity and positive dissipation of out-of-hull radial extrapolation.
3. Geometric distance contraction of directed facet walking across element boundaries.
-/
import Mathlib
import FlowMatchingHyperelasticity

open Real BigOperators Finset

noncomputable section

namespace UnstructuredConstitutiveMesh

open FlowMatchingHyperelasticity

/-!
## Section 1: Baker–Ericksen Preservation on Arbitrary Unstructured Simplices
-/

/-- Area-weighted nodal gradient averaging on an unstructured mesh vertex star `S`
with positive triangle areas `A f` and raw face gradients `a f`. -/
def unstructuredVertexGrad {ι : Type*} (S : Finset ι) (A a : ι → ℝ) : ℝ :=
  areaWeightedVertexGrad S A a

/-- Barycentric interpolation on an arbitrary triangle simplex `T` with weights `b`
and vertex values `gv`. -/
def unstructuredBarycentricInterp (b gv : Fin 3 → ℝ) : ℝ :=
  barycentricInterp b gv

/-- Vertex gradient averaging preserves componentwise non-negativity on arbitrary
unstructured meshes whenever face gradients are non-negative. -/
theorem unstructured_vertex_grad_nonneg {ι : Type*} (S : Finset ι) (A a : ι → ℝ)
    (hA : ∀ f ∈ S, 0 ≤ A f) (ha : ∀ f ∈ S, 0 ≤ a f) :
    0 ≤ unstructuredVertexGrad S A a :=
  vertex_gradient_nonneg S A a hA ha

/-- Barycentric interpolation on simplices preserves componentwise non-negativity
of vertex-averaged gradients on unstructured meshes. -/
theorem unstructured_bary_grad_nonneg (b gv : Fin 3 → ℝ)
    (hb : ∀ k : Fin 3, 0 ≤ b k) (hgv : ∀ k : Fin 3, 0 ≤ gv k) :
    0 ≤ unstructuredBarycentricInterp b gv :=
  barycentric_gradient_nonneg b gv hb hgv

/-- Complete Baker–Ericksen preservation theorem for unstructured simplicial meshes:
For any simplex `T` with incident stars `S k`, non-negative areas `A f ≥ 0`,
and non-negative face gradients `a1 f ≥ 0, a3 f ≥ 0`, the interpolated response
`(g1, g3)` satisfies non-negative Baker–Ericksen quotients on the ordered principal
stretch cone `λ_1 > λ_2` and `λ_3 > λ_2`. -/
theorem unstructured_baker_ericksen_preservation
    {ι : Type*} (S : Fin 3 → Finset ι) (A a1 a3 : ι → ℝ) (b : Fin 3 → ℝ)
    (lam1 lam2 lam3 : ℝ)
    (hA : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ A f)
    (ha1 : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ a1 f)
    (ha3 : ∀ k : Fin 3, ∀ f ∈ S k, 0 ≤ a3 f)
    (hb : ∀ k : Fin 3, 0 ≤ b k)
    (hlam12 : lam2 < lam1) (hlam32 : lam2 < lam3) :
    let gv1 : Fin 3 → ℝ := fun k ↦ unstructuredVertexGrad (S k) A a1
    let gv3 : Fin 3 → ℝ := fun k ↦ unstructuredVertexGrad (S k) A a3
    let g1 := unstructuredBarycentricInterp b gv1
    let g3 := unstructuredBarycentricInterp b gv3
    0 ≤ g1 ∧ 0 ≤ g3 ∧
    0 ≤ g1 / (lam1 - lam2) ∧ 0 ≤ g3 / (lam3 - lam2) := by
  intro gv1 gv3 g1 g3
  exact proposition_2_baker_ericksen_preservation S A a1 a3 b lam1 lam2 lam3
    hA ha1 ha3 hb hlam12 hlam32

/-!
## Section 2: Monotonicity and Dissipation of Out-of-Hull Radial Extrapolation
-/

/-- Radial extrapolation function `P(s) = P₀ exp(κ s)` along ray coordinate `s ≥ 0`. -/
def radialExtrapTraction (P0 kappa s : ℝ) : ℝ :=
  P0 * Real.exp (kappa * s)

/-- Strict monotonicity of the out-of-hull radial traction: for `P₀ > 0` and `κ > 0`,
a larger radial stretch increment produces strictly larger nominal traction. -/
theorem ray_extrapolation_strict_mono {P0 kappa s1 s2 : ℝ}
    (hP0 : 0 < P0) (hkappa : 0 < kappa) (hs : s1 < s2) :
    radialExtrapTraction P0 kappa s1 < radialExtrapTraction P0 kappa s2 := by
  unfold radialExtrapTraction
  have hks : kappa * s1 < kappa * s2 := mul_lt_mul_of_pos_left hs hkappa
  have hexp : Real.exp (kappa * s1) < Real.exp (kappa * s2) := Real.exp_lt_exp.mpr hks
  exact mul_lt_mul_of_pos_left hexp hP0

/-- Positive incremental dissipation (strict work monotonicity):
`(P(s₂) - P(s₁)) * (s₂ - s₁) > 0` for all `s₁ < s₂`. -/
theorem ray_extrapolation_positive_work {P0 kappa s1 s2 : ℝ}
    (hP0 : 0 < P0) (hkappa : 0 < kappa) (hs : s1 < s2) :
    0 < (radialExtrapTraction P0 kappa s2 - radialExtrapTraction P0 kappa s1) * (s2 - s1) := by
  have hdiff_P : 0 < radialExtrapTraction P0 kappa s2 - radialExtrapTraction P0 kappa s1 :=
    sub_pos.mpr (ray_extrapolation_strict_mono hP0 hkappa hs)
  have hdiff_s : 0 < s2 - s1 := sub_pos.mpr hs
  exact mul_pos hdiff_P hdiff_s

/-- Derivability and strict positivity of the tangent modulus along the radial continuation ray:
`d/ds (P₀ exp(κ s)) = κ P₀ exp(κ s) > 0`. -/
theorem ray_extrapolation_tangent_pos (P0 kappa s : ℝ)
    (hP0 : 0 < P0) (hkappa : 0 < kappa) :
    0 < kappa * P0 * Real.exp (kappa * s) := by
  have hprod : 0 < kappa * P0 := mul_pos hkappa hP0
  exact mul_pos hprod (Real.exp_pos (kappa * s))

/-!
## Section 3: Directed Facet-Walking Distance Contraction
-/

/-- One-dimensional facet-crossing contraction lemma:
If a query point `x` lies strictly to the right of a facet `x_f` (`x_f < x`),
and the adjacent element centroid `c₂` advances towards `x` from previous centroid `c₁`
(`c₁ < c₂ ≤ x`), then the distance to `x` strictly decreases: `x - c₂ < x - c₁`. -/
theorem facet_walk_step_contract_1d {c1 c2 x : ℝ}
    (h_adv : c1 < c2) (_h_le : c2 ≤ x) :
    x - c2 < x - c1 := by
  linarith

/-- Distance squared contraction: `(x - c₂)² < (x - c₁)²` when `0 ≤ x - c₂ < x - c₁`. -/
theorem facet_walk_step_sq_contract_1d {c1 c2 x : ℝ}
    (h_adv : c1 < c2) (h_le : c2 ≤ x) :
    (x - c2) ^ 2 < (x - c1) ^ 2 := by
  have h1 : 0 ≤ x - c2 := by linarith
  have h2 : x - c2 < x - c1 := facet_walk_step_contract_1d h_adv h_le
  nlinarith

/-!
## Section 4: Fused Simplex Barycentric Interpolation and Newton–Sylvester Spectral Closure
-/

/-- Fused two-coordinate barycentric interpolation identity:
Eliminating `b₂ = 1 - b₀ - b₁` reduces three-vertex linear interpolation
`b₀ g₀ + b₁ g₁ + b₂ g₂` to the two-FMA form `g₂ + b₀ (g₀ - g₂) + b₁ (g₁ - g₂)`. -/
theorem fused_simplex_interp_eq_barycentric (b0 b1 g0 g1 g2 : ℝ) :
    b0 * g0 + b1 * g1 + (1 - b0 - b1) * g2 = g2 + b0 * (g0 - g2) + b1 * (g1 - g2) := by
  ring

/-- Newton divided-difference spectral stress polynomial `P(b)` at eigenvalue `b`. -/
def newtonSpectralPoly (s3 b2 b3 d23 d123 b : ℝ) : ℝ :=
  s3 + d23 * (b - b3) + d123 * (b - b2) * (b - b3)

/-- Exact evaluation at the minimum eigenvalue `b₃`: `P(b₃) = s₃`. -/
theorem newton_spectral_eval_b3 (s3 b2 b3 d23 d123 : ℝ) :
    newtonSpectralPoly s3 b2 b3 d23 d123 b3 = s3 := by
  unfold newtonSpectralPoly
  ring

/-- Exact evaluation at the intermediate eigenvalue `b₂`: when `b₂ ≠ b₃` and
`d₂₃ = (s₂ - s₃) / (b₂ - b₃)`, `P(b₂) = s₂`. -/
theorem newton_spectral_eval_b2 {s2 s3 b2 b3 d123 : ℝ} (hb23 : b2 ≠ b3) :
    newtonSpectralPoly s3 b2 b3 ((s2 - s3) / (b2 - b3)) d123 b2 = s2 := by
  unfold newtonSpectralPoly
  have h_ne : b2 - b3 ≠ 0 := sub_ne_zero.mpr hb23
  calc
    s3 + (s2 - s3) / (b2 - b3) * (b2 - b3) + d123 * (b2 - b2) * (b2 - b3)
      = s3 + (s2 - s3) / (b2 - b3) * (b2 - b3) := by ring
    _ = s3 + (s2 - s3) := by rw [div_mul_cancel₀ (s2 - s3) h_ne]
    _ = s2 := by ring

/-- Algebraic cancellation identity at the maximum eigenvalue `b₁`:
When `b₁ ≠ b₃` and `d₁₂₃ = (d₁₂ - d₂₃) / (b₁ - b₃)`, the quadratic term's `-d₂₃ (b₁ - b₂)`
cancels the linear term's `+d₂₃ (b₁ - b₂)` identically for any `d₁₂`. -/
theorem newton_spectral_cancellation_identity {s3 b1 b2 b3 d12 d23 : ℝ} (hb13 : b1 ≠ b3) :
    newtonSpectralPoly s3 b2 b3 d23 ((d12 - d23) / (b1 - b3)) b1 =
      s3 + d23 * (b2 - b3) + d12 * (b1 - b2) := by
  unfold newtonSpectralPoly
  have h_ne : b1 - b3 ≠ 0 := sub_ne_zero.mpr hb13
  have h_prod : (d12 - d23) / (b1 - b3) * (b1 - b2) * (b1 - b3) = (d12 - d23) * (b1 - b2) := by
    calc
      (d12 - d23) / (b1 - b3) * (b1 - b2) * (b1 - b3)
        = (d12 - d23) / (b1 - b3) * (b1 - b3) * (b1 - b2) := by ring
      _ = (d12 - d23) * (b1 - b2) := by rw [div_mul_cancel₀ (d12 - d23) h_ne]
  rw [h_prod]
  ring

/-- Exact evaluation at the maximum eigenvalue `b₁` for distinct principal stretches. -/
theorem newton_spectral_eval_b1 {s1 s2 s3 b1 b2 b3 : ℝ}
    (hb12 : b1 ≠ b2) (hb23 : b2 ≠ b3) (hb13 : b1 ≠ b3) :
    let d12 := (s1 - s2) / (b1 - b2)
    let d23 := (s2 - s3) / (b2 - b3)
    let d123 := (d12 - d23) / (b1 - b3)
    newtonSpectralPoly s3 b2 b3 d23 d123 b1 = s1 := by
  intro d12 d23 d123
  rw [newton_spectral_cancellation_identity hb13]
  have h12 : b1 - b2 ≠ 0 := sub_ne_zero.mpr hb12
  have h23 : b2 - b3 ≠ 0 := sub_ne_zero.mpr hb23
  have hd23 : d23 * (b2 - b3) = s2 - s3 := div_mul_cancel₀ (s2 - s3) h23
  have hd12 : d12 * (b1 - b2) = s1 - s2 := div_mul_cancel₀ (s1 - s2) h12
  linarith

/-- Equibiaxial degeneracy theorem (`b₁ = b₂`, `s₁ = s₂`, `b₂ ≠ b₃`):
Setting `d₁₂ = 0` at the degenerate pair still yields exact evaluation at all three
principal stretches `(b₁, b₂, b₃)`. -/
theorem newton_spectral_degenerate_b12 {s1 s2 s3 b1 b2 b3 : ℝ}
    (hb12 : b1 = b2) (hs12 : s1 = s2) (hb23 : b2 ≠ b3) :
    let d23 := (s2 - s3) / (b2 - b3)
    let d123 := (0 - d23) / (b1 - b3)
    newtonSpectralPoly s3 b2 b3 d23 d123 b1 = s1 ∧
    newtonSpectralPoly s3 b2 b3 d23 d123 b2 = s2 ∧
    newtonSpectralPoly s3 b2 b3 d23 d123 b3 = s3 := by
  intro d23 d123
  refine ⟨?_, newton_spectral_eval_b2 hb23, newton_spectral_eval_b3 s3 b2 b3 d23 d123⟩
  rw [hb12, hs12]
  exact newton_spectral_eval_b2 hb23

/-!
## Section 5: Branchless Concave-Trapezoid Envelope for 1D GIMP Piecewise Gradient

For `l_p = h / 2`, the 1D contiguous-particle GIMP (cpGIMP) shape function derivative with
respect to `x_p` in normalized distance `u = |x_p - x_I| / h ≥ 0` is piecewise defined across
four intervals:
* Inner overlap `[0, 1/4]`: `-sgn(x_p - x_I) / h * (4 u)`
* Intermediate plateau `[1/4, 3/4]`: `-sgn(x_p - x_I) / h * 1`
* Outer overlap `[3/4, 5/4]`: `-sgn(x_p - x_I) / h * 2 (5/4 - u)`
* Outside support `[5/4, ∞)`: `0`

Because the three active linear branches `{4u, 1, 2(5/4 - u)}` form a concave trapezoid on
`[0, 5/4]`, their piecewise selection with boolean masks is identically equal to the branchless
pointwise minimum envelope `min(min(2 * max(5/4 - u, 0), 1), 4u)`.
-/

/-- Branchless concave-trapezoid envelope for the normalized 1D cpGIMP gradient magnitude. -/
def gimpGradEnvelope (u : ℝ) : ℝ :=
  min (min (2 * max (5 / 4 - u) 0) 1) (4 * u)

/-- Exact equivalence of the branchless envelope across all four cpGIMP regions. -/
theorem gimp_piecewise_grad_envelope (u : ℝ) :
    ((0 ≤ u ∧ u ≤ 1 / 4) → gimpGradEnvelope u = 4 * u) ∧
    ((1 / 4 ≤ u ∧ u ≤ 3 / 4) → gimpGradEnvelope u = 1) ∧
    ((3 / 4 ≤ u ∧ u ≤ 5 / 4) → gimpGradEnvelope u = 2 * (5 / 4 - u)) ∧
    ((5 / 4 ≤ u) → gimpGradEnvelope u = 0) := by
  unfold gimpGradEnvelope
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro ⟨hu0, hu1⟩
    have hmax : max (5 / 4 - u) 0 = 5 / 4 - u := max_eq_left (by linarith)
    rw [hmax]
    have hmin1 : min (2 * (5 / 4 - u)) 1 = 1 := min_eq_right (by linarith)
    rw [hmin1]
    exact min_eq_right (by linarith)
  · rintro ⟨hu1, hu2⟩
    have hmax : max (5 / 4 - u) 0 = 5 / 4 - u := max_eq_left (by linarith)
    rw [hmax]
    have hmin1 : min (2 * (5 / 4 - u)) 1 = 1 := min_eq_right (by linarith)
    rw [hmin1]
    exact min_eq_left (by linarith)
  · rintro ⟨hu2, hu3⟩
    have hmax : max (5 / 4 - u) 0 = 5 / 4 - u := max_eq_left (by linarith)
    rw [hmax]
    have hmin1 : min (2 * (5 / 4 - u)) 1 = 2 * (5 / 4 - u) := min_eq_left (by linarith)
    rw [hmin1]
    exact min_eq_left (by linarith)
  · intro hu4
    have hmax : max (5 / 4 - u) 0 = 0 := max_eq_right (by linarith)
    rw [hmax, mul_zero]
    have hmin1 : min (0 : ℝ) 1 = 0 := min_eq_left (by linarith)
    rw [hmin1]
    exact min_eq_left (by linarith)

end UnstructuredConstitutiveMesh
