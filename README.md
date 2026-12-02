# Generative Mesh-Based Hyperelasticity Enabled by Rectified Flow Matching

[![Journal](https://img.shields.io/badge/Journal-CMAME-0055a5)](https://www.sciencedirect.com/journal/computer-methods-in-applied-mechanics-and-engineering)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights%20%26%20Database-ffcc00)](https://huggingface.co/stvsun/flow-matching-hyperelastic)
[![Lean 4](https://img.shields.io/badge/Lean%204-Formal%20Proofs-2e7d32)](lean/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Minimal, self-contained reference implementation reproducing the numerical examples in:

> **WaiChing Sun**, *Generative mesh-based hyperelasticity enabled by rectified flow matching*, **Computer Methods in Applied Mechanics and Engineering (CMAME)**.

**Pre-trained model weights, curated 2,600-law database, benchmark pools, and ensembles:**  
<https://huggingface.co/stvsun/flow-matching-hyperelastic>

---

## Overview

Identifying an isotropic hyperelastic constitutive law from sparse uniaxial, pure-shear, or equibiaxial data is ill-posed when the underlying functional form is unknown. Rather than committing to a single parametric equation, this repository learns a **rectified flow-matching prior** over strain-energy surfaces $\widetilde{W}(\lambda_1, \lambda_3)/\mu_0$ across 13 literature-calibrated elastomer families. At inference time, conditioning on sparse stress–stretch measurements generates ensembles of physically admissible potentials without retraining. Each generated potential is exported as a **triangulated constitutive mesh** in logarithmic principal stretches $(\ln\lambda_1, \ln\lambda_3)$ with Zienkiewicz–Zhu vertex-averaged gradients, replacing per-particle neural-network evaluations with an $\mathcal{O}(1)$ cached simplex lookup inside 3D explicit GIMP Material Point Method (MPM) simulations.

---

## Key Ideas

### 1. Mode Separation in Principal Stretches & Curated 13-Family Prior

In classical $(I_1, I_2)$ invariant coordinates, uniaxial tension, pure shear, and equibiaxial tension crowd tightly near the undeformed state $(3, 3)$. Formulating the reduced potential on the incompressible principal-stretch plane $(\lambda_1, \lambda_3)$ with $\lambda_2 = (\lambda_1\lambda_3)^{-1}$ separates the three tensile curves cleanly across the domain and cuts cross-mode equibiaxial error by $7.5\times$. A 2,600-surface training corpus ($13 \times 200$ Latin-hypercube draws centered on Treloar-calibrated laws) is discretized on a $64 \times 64$ logarithmically graded grid $G_3$ ($3,631$ admissible nodes).

<p align="center">
  <img src="figures/fig01_deformation_paths.png" width="49%" alt="Mode separation in invariant vs principal-stretch space"/>
  <img src="figures/fig05_database_samples.png" width="49%" alt="Curated 13-family hyperelastic database and conditioning domain"/>
</p>

### 2. Physics-Informed Conditional Rectified Flow Matching

An 8-channel FiLM-modulated 2D U-Net ($23.1\text{M}$ parameters, multi-head self-attention at $16\times 16$ and $8\times 8$) learns straight-line optimal-transport velocity fields from standard Gaussian random fields ($t = 0$) to normalized strain-energy surfaces ($t = 1$), supervised with target-space stress-gradient matching $\mathcal{L}_{\mathrm{stress}}$ ($w(t) = t^2$). At inference, 2nd-order midpoint (RK2) integration with classifier-free guidance, relaxed trajectory blending, and strict $S_3$ permutation averaging generates conditional ensembles from sparse nominal-stress observations $P_m(\lambda)/\hat{\mu}_0$.

<p align="center">
  <img src="figures/fig02_flow_matching_mechanism.png" width="96%" alt="Training and inference mechanism of conditional rectified flow matching"/>
</p>
<p align="center">
  <img src="figures/fig03_flow_matching_denoising_3d.png" width="49%" alt="3D denoising trajectory in principal-stretch energy space"/>
  <img src="figures/fig04_unet_architecture.png" width="49%" alt="8-channel FiLM U-Net velocity network architecture"/>
</p>

### 3. Simplicial Constitutive Mesh & Gradient Recovery

Each generated surface is triangulated in $(\ln\lambda_1, \ln\lambda_3)$ ($N_v = 3,631$ vertices, $N_f = 7,059$ triangles). Area-weighted Zienkiewicz–Zhu vertex gradient averaging reduces inter-element stress jumps by $2,260\times$, preserves sector-wise Baker–Ericksen ordering ($\sigma_1 \ge \sigma_2 \ge \sigma_3$), enforces exact zero prestress at $\mathbf{F} = \mathbf{I}$, and achieves $\mathcal{O}(h^2)$ energy and $\mathcal{O}(h)$ stress convergence. Closed-form Cardano roots, eigenvector-free Newton–Sylvester projectors, near-degenerate mirror blending, and 1-ring simplex caching yield $>97\%$ cache hit rates in 3D explicit MPM.

<p align="center">
  <img src="figures/fig06_mesh_energy_surface.png" width="62%" alt="Triangulated constitutive mesh and stress contours"/>
  <img src="figures/fig15_mesh_h_convergence.png" width="35%" alt="Mesh h-convergence"/>
</p>
<p align="center">
  <img src="figures/fig07_mesh_gradient_recovery.png" width="90%" alt="Piecewise-constant facet gradients vs continuous vertex-averaged gradient recovery"/>
</p>

### 4. Uncertainty Quantification, Prior-Support Diagnostics, & 3D MPM Impact

- **In-distribution & Treloar CV:** Achieves $0.29\% / 0.18\% / 0.22\%$ NRMSE on noise-free synthetic suite `S0`, $0.57\% / 0.64\% / 0.91\%$ on noisy suite `S1` (outperforming 6-parameter Ogden across all three modes with $91\text{--}92\%$ calibrated $90\%$ conformal coverage), and $1.58\% / 1.13\% / 3.01\%$ ($1.32\% / 0.94\% / 2.38\%$ with local mesh LS) on Treloar's vulcanized rubber.
- **Out-of-distribution transfer:** Linear $\hat{\mu}_0$ normalization handles arbitrary stiffness scaling analytically, while shifted-Yeoh polyurea ($\mu_0 = 5.0\text{ MPa}$) and polyurethane ($\mu_0 = 1.5\text{ MPa}$) benchmarks diagnose out-of-support cubic locking ($251\times\text{--}279\times$ training $C_{30}/\mu_0$).
- **3D Explicit GIMP MPM BVPs:** Propagates constitutive ensembles through a 3D quarter-symmetric Taylor-bar impact ($v_0 = 30\text{ m/s}$) and a 5-level Eulerian grid-refinement sphere-drop impact ($v_0 = 20\text{ m/s}$, $N_p = 925 \to 14,147$), matching analytical and exact-mesh Neo-Hookean controls within $0.12\%\text{--}0.58\%$.

<p align="center">
  <img src="figures/fig08_treloar_cv.png" width="49%" alt="Treloar 3-fold cross-validation with conformal prediction bands"/>
  <img src="figures/fig09_polyurea_transfer.png" width="49%" alt="Out-of-distribution polyurea Yeoh transfer benchmark"/>
</p>
<p align="center">
  <img src="figures/fig12_taylor_bar_3d.png" width="33%" alt="3D Taylor-bar impact mushroom foot"/>
  <img src="figures/fig13_sphere_refinement_convergence.png" width="32%" alt="Sphere-drop Eulerian grid refinement convergence"/>
  <img src="figures/fig14_sphere_surface_sigma_yy.png" width="32%" alt="3D sphere drop axial stress wave propagation and rebound"/>
</p>

*(Additional paper figures for [polyurethane transfer](figures/fig10_polyurethane_transfer.png) and [observation-density convergence $E_W, E_P$](figures/fig11a_summary_E_W.png) are also in [`figures/`](figures/).)*

---

## Installation & Weights

```bash
git clone https://github.com/stvsun/flow-matching-hyperelasticity.git
cd flow-matching-hyperelasticity
pip install -r requirements.txt
```

### Verify Installation (No Download Needed, ~10 s on CPU)

The repository includes the $82\text{ KB}$ canonical posterior-mean constitutive mesh (`data/sample_mean.npz`) and grid $G_3$ axes so mesh diagnostics and 3D MPM smoke tests run immediately:

```bash
python tests/run_smoke_tests.py
```

### Download Pre-Trained Weights & Database from Hugging Face

Download the canonical checkpoint (`argon_v2_G3_s2027_ft3600`, epoch $11,237$), the $2,600$-law database, synthetic validation/test pools, and the 20-member Treloar mesh ensemble from [`stvsun/flow-matching-hyperelastic`](https://huggingface.co/stvsun/flow-matching-hyperelastic) and verify all SHA-256 checksums against `CANONICAL_MODEL.json`:

```bash
python download_weights.py                 # downloads canonical/* + 20-member ensemble into ./weights
python download_weights.py --subset all    # also downloads nn_baseline/ and ablation/ checkpoints
```

---

## Reproducing All Numerical Examples in the Paper

Every script in [`examples/`](examples/) supports `--smoke` for a fast CPU check as well as full paper settings:

| Paper Section | Numerical Example | Command |
| :--- | :--- | :--- |
| **§6.1–§6.2** (Tables 3–4, Fig. 8) | Treloar 3-fold CV, split-conformal 90% intervals, & 20-member mesh export | `python examples/ex01_treloar_cv_and_meshes.py --device cuda` |
| **§6.3–§6.4** (Tables 5–6, Figs. 9–10) | Zero-retraining Yeoh transfer on polyurea ($\mu_0 = 5\text{ MPa}$) & polyurethane ($\mu_0 = 1.5\text{ MPa}$) | `python examples/ex02_ood_yeoh_transfer.py --device cuda` |
| **§6.5–§6.6** (Tables 7–9, Fig. 11) | Observation-density convergence $K \in \{5, 10, 15, 500\}$ & synthetic suites `S0`, `S1`, `V` | `python examples/ex03_synthetic_suites_and_K.py --device cuda` |
| **§6.7 & App. B** (Table 12, Figs. 6, 7, 15) | Mesh $h$-convergence, Baker–Ericksen cone check, $S_3$ symmetry, & closed-loop work (CPU) | `python examples/ex04_mesh_verification.py` |
| **§7.1** (Tables 10–11, Fig. 12) | 3D explicit GIMP MPM Taylor-bar impact ($v_0 = 30\text{ m/s}$, mean mesh, NH control, & 20-member UQ) | `python examples/ex05_mpm_taylor_bar.py --device torch-cpu` |
| **§7.2** (Table 12, Figs. 13–14) | 3D explicit GIMP MPM sphere drop ($v_0 = 20\text{ m/s}$, 5-level Eulerian grid & particle refinement) | `python examples/ex06_mpm_sphere_drop.py --device torch-cpu` |

### Regenerating the Database, Training from Scratch, & Formal Proofs

```bash
# Deterministic curation of the 2,600-law 13-family database on graded grid G3
python hyperelastic_database/curate_treloar_principal_db.py \
    --output_dir runs/db_G3 --n_per_model 200 --N 64 --seed 2026 \
    --axis_l1_file hyperelastic_database/grid_axes/G3_X14_lambda1.npy \
    --axis_l3_file hyperelastic_database/grid_axes/G3_X14_lambda3.npy \
    --lam_bound_min 0.09 --lam_bound_max 5.25 --eq_lam_max auto

# Train the 8-channel rectified flow U-Net (multi-GPU bf16 DDP)
torchrun --standalone --nproc_per_node=3 flow_hyperelastic/train_flow_remote.py \
    --recipe argon --data_dir weights/canonical/db --save_dir runs/train_G3 \
    --validation-data-dir weights/canonical/pools/validation

# Condition on a custom CSV stress-stretch curve (columns: stretch, nominal stress in MPa)
python flow_hyperelastic/generate_flow.py \
    --checkpoint weights/canonical/checkpoint_selected.pt \
    --db_path weights/canonical/db/hyperelastic_db.npz \
    --experiment my_uniaxial_test.csv --mode uniaxial --stress_type nominal \
    --n_samples 50 --n_steps 50 --output_dir runs/custom_material --device cpu

# Machine-check the Lean 4 formal theorems (requires elan / Lean v4.30.0)
(cd lean && lake build && lake env lean src/AxiomAudit.lean)
```

---

## Repository Structure

```text
flow-matching-hyperelasticity/
├── flow_hyperelastic/       # 8-channel FiLM U-Net, rectified flow ODE sampler, mesh exporter & benchmark harness
├── hyperelastic_database/   # 13-family Treloar-calibrated LHS database generator & graded grid G3 axes
├── mpm/                     # 3D vectorized explicit GIMP MPM solver & Taylor-bar / sphere-drop drivers
├── examples/                # Standalone scripts (ex01–ex06) reproducing every numerical study in the paper
├── figures/                 # Figures from the published manuscript illustrating the framework & benchmarks
├── data/sample_mean.npz     # Canonical posterior-mean log-stretch mesh (82 KB) for immediate CPU runs
├── lean/                    # Machine-checked Lean 4 formalization (zero sorryAx)
├── tests/                   # Fast CPU verification & smoke test suite
├── download_weights.py      # Downloader & SHA-256 verifier for https://huggingface.co/stvsun/flow-matching-hyperelastic
└── CANONICAL_MODEL.json     # Cryptographic SHA-256 provenance record of all canonical artifacts
```

---

## Citation

```bibtex
@article{sun2026generative,
  author  = {Sun, WaiChing},
  title   = {Generative mesh-based hyperelasticity enabled by rectified flow matching},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
