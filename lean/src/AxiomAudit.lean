/-
# Axiom Audit for FlowMatchingHyperelasticity

This file runs `#print axioms` on every major theorem in
`FlowMatchingHyperelasticity` to verify that all proofs depend solely on
Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`) and
never on `sorryAx`.
-/
import FlowMatchingHyperelasticity

namespace FlowMatchingHyperelasticity

#print axioms principal_stress_diff_lam1
#print axioms principal_stress_diff_lam3
#print axioms hasDerivAt_incompressible_pullback_lam1
#print axioms hasDerivAt_log_stretch_pullback
#print axioms log_stretch_derivative_eq_stress_diff
#print axioms uniaxial_compression_equibiaxial_coincidence
#print axioms prop1_common_reference_state
#print axioms prop1_strict_ordering
#print axioms prop1_UT_PS_disjoint
#print axioms prop1_PS_ET_disjoint
#print axioms prop1_UT_ET_disjoint
#print axioms proposition_1_mode_separation
#print axioms vertex_gradient_nonneg
#print axioms barycentric_gradient_nonneg
#print axioms proposition_2_baker_ericksen_preservation
#print axioms barycentric_taylor_error_identity
#print axioms proposition_3_affine_reproduction
#print axioms proposition_3_quadratic_energy_bound
#print axioms proposition_3_linear_gradient_bound

end FlowMatchingHyperelasticity
