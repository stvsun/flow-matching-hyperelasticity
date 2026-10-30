# Generative Mesh-Based Hyperelasticity Enabled by Rectified Flow Matching

Minimal source code, benchmark evaluation suite, 3D explicit GIMP Material Point Method (MPM) solver, and Lean 4 formal proofs accompanying the manuscript:

> **Generative mesh-based hyperelasticity enabled by rectified flow matching**  
> WaiChing Sun  
> *Computer Methods in Applied Mechanics and Engineering*

Pretrained model checkpoints, the literature-curated training database, and cached posterior ensembles are hosted on Hugging Face:
- **Model & Dataset Archive**: [`https://huggingface.co/stvsun/flow-matching-hyperelastic`](https://huggingface.co/stvsun/flow-matching-hyperelastic)

---

## Repository Structure

- `flow_hyperelastic/` — Rectified flow-matching velocity network (`flow_unet.py`), training and ODE sampling (`flow_matching.py`, `train_flow.py`, `generate_flow.py`), triangulated $C^0$ constitutive mesh construction and $\mathcal{O}(1)$ cached simplex stress evaluator (`grid_triangulation.py`, `mesh_stress_operator.py`, `mpm_adapter_principal.py`), and cross-validation / synthetic benchmark harnesses (`experiment_v2.py`, `analyze_experiment_v2.py`, `compare_nn_vs_flow.py`).
- `hyperelastic_database/` — Literature-curated 13-family isotropic hyperelastic database generator (`curate_treloar_principal_db.py`) and logarithmically graded grid axes (`grid_axes/`).
- `Mesh_based_representation/` — 3D explicit GIMP MPM hyperelastic solver (`mpm_models_3d_hyperelastic.py`, `mpm_models_3d_hyperelastic_gpu.py`) and boundary-value problem drivers for the rubber Taylor bar impact (`mpm_rubber_taylor_bar.py`) and rubber sphere drop (`mpm_rubber_sphere_drop.py`, `mpm_sphere_refinement_study.py`).
- `mpm_core/` — Vectorized 1D/3D GIMP shape functions and boundary-plane masks (`shape_funcs.py`, `shape_funcs_3d.py`, `shape_funcs_torch.py`).
- `examples/` — Reproduced numerical outputs, posterior constitutive meshes, and summary tables for all six manuscript benchmark examples (`01_treloar_conditioning_and_cv` through `06_mpm_sphere_drop`).
- `lean/` — Machine-checked Lean 4 formal proofs (`lean/src/FlowMatchingHyperelasticity.lean` and `lean/src/AxiomAudit.lean`) of the incompressible principal-stretch stress-difference identities and Propositions 1, 2, and 3.

---

## Installation

```bash
pip install -r requirements.txt
```

Download the pretrained canonical checkpoint (`canonical/checkpoint_selected.pt`, selected at epoch 11,237) and database (`hyperelastic_treloar_Cf_G3.npz`) from [`stvsun/flow-matching-hyperelastic`](https://huggingface.co/stvsun/flow-matching-hyperelastic).

---

## Reproducing the Manuscript Results

### 1. Database Generation & Flow-Matching Training

```bash
# Generate the 13-family principal-stretch database on the 64x64 graded grid
python hyperelastic_database/curate_treloar_principal_db.py \
    --grid-spec hyperelastic_database/grid_axes/G3_X14.json \
    --out hyperelastic_treloar_Cf_G3.npz

# Stage 1: Initial training (5,600 epochs, lr=3e-4)
PYTHONPATH=flow_hyperelastic python -m train_flow \
    --data-path hyperelastic_treloar_Cf_G3.npz \
    --use-point-branch \
    --stress-loss-mode x1_hat \
    --epochs 5600 \
    --lr 3e-4 \
    --save-dir checkpoints/stage1

# Stage 2: Warm-start cosine continuation (epochs 5,601 -> 8,417, lr=5e-5)
PYTHONPATH=flow_hyperelastic python -m train_flow \
    --data-path hyperelastic_treloar_Cf_G3.npz \
    --use-point-branch \
    --stress-loss-mode x1_hat \
    --resume-from checkpoints/stage1/checkpoint_last.pt \
    --epochs 8417 \
    --lr 5e-5 \
    --save-dir checkpoints/stage2

# Stage 3: Second warm-start cosine fine-tuning (epochs 8,418 -> 12,017, lr=2e-5; canonical epoch 11,237)
PYTHONPATH=flow_hyperelastic python -m train_flow \
    --data-path hyperelastic_treloar_Cf_G3.npz \
    --use-point-branch \
    --stress-loss-mode x1_hat \
    --resume-from checkpoints/stage2/checkpoint_last.pt \
    --epochs 12017 \
    --lr 2e-5 \
    --save-dir checkpoints/flow_matching
```

### 2. Leave-One-Mode-Out Cross-Validation & Synthetic Suites

```bash
# Run Suites T (Treloar), S0 (130 laws noise-free), S1 (130 laws noisy CV), and V (held-out)
PYTHONPATH=flow_hyperelastic python -m experiment_v2 \
    --checkpoint checkpoints/flow_matching/checkpoint_selected.pt \
    --out-dir examples/03_synthetic_suites_and_ablation/harness_G3 \
    --phase all

PYTHONPATH=flow_hyperelastic python -m analyze_experiment_v2 \
    --run-dir examples/03_synthetic_suites_and_ablation/harness_G3
```

### 3. 3D Explicit GIMP MPM Boundary-Value Problems

```bash
# Example 1: Quarter-symmetric rubber Taylor bar impact (N=20 posterior ensemble + NH controls)
python Mesh_based_representation/mpm_rubber_taylor_bar.py \
    --mesh examples/01_treloar_conditioning_and_cv/ens_argon_v2_G3_s2027/sample_mean.npz \
    --v0 5.0 --mu0-MPa 0.4044 --K-MPa 10.0

# Example 2: 3D rubber sphere drop impact & 5-level spatial particle refinement
python Mesh_based_representation/mpm_sphere_refinement_study.py \
    --mesh examples/01_treloar_conditioning_and_cv/ens_argon_v2_G3_s2027/sample_mean.npz \
    --levels 0 1 2 3 4 --v0 10.0 --t-end 6.5e-4
```

### 4. Verifying the Lean 4 Formal Proofs

Requires [Lean 4](https://leanprover.github.io/) (`leanprover/lean4:v4.30.0` via `elan`):

```bash
cd lean
lake build
lean src/AxiomAudit.lean
```

All 19 theorems covering the incompressible principal-stretch reduction, uniaxial compression / equibiaxial tension coincidence, Proposition 1 (mode separation on the tensile branch), Proposition 2 (Baker–Ericksen preservation under vertex gradient averaging and barycentric interpolation), and Proposition 3 (quadratic energy and linear gradient approximation bounds) compile with zero `sorry` axioms and depend only on standard foundational axioms (`propext`, `Classical.choice`, `Quot.sound`).
