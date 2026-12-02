# Lean 4 Formal Proofs (`lean/`)

Machine-checked Lean 4 (`v4.30.0` + `Mathlib v4.30.0`) proofs accompanying *Generative mesh-based hyperelasticity enabled by rectified flow matching* (WaiChing Sun, *CMAME*):

- `src/FlowMatchingHyperelasticity.lean`: Incompressible principal-stretch stress-difference identities, tensile mode separation (Proposition 1), ordered-sector Baker–Ericksen cone preservation under vertex-averaged gradient recovery (Proposition 2), and $\mathcal{O}(h^2)$/$\mathcal{O}(h)$ Bramble–Hilbert mesh convergence bounds (Proposition 3).
- `src/UnstructuredConstitutiveMesh.lean`: Acute unstructured simplicial admissibility, monotone radial out-of-hull continuation, directed facet walking, closed-form Newton–Sylvester spectral stress closure, and piecewise GIMP gradient bounds.
- `src/AxiomAudit.lean`: Kernel axiom audit verifying zero `sorryAx` across all exported theorems.

## Build & Verify

```bash
cd lean
lake build
lake env lean src/AxiomAudit.lean
```
