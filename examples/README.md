# Argon Flow-Matching Manuscript Examples (`argon_v2_G3_s2027_ft3600`)

This folder contains the full set of reproduced numerical examples, verification diagnostics, MPM boundary-value problems, figures, and tables for the manuscript *Generative mesh-based hyperelasticity enabled by rectified flow matching*, generated using the fine-tuned 12,017-epoch `argon_v2_G3_s2027_ft3600` conditional flow-matching checkpoint selected at epoch 11,237 (`Argon_flowmatching/training_record/argon_v2_G3_s2027_ft3600/`).

---

## Subfolder Organization

1. [`01_treloar_conditioning_and_cv/`](./01_treloar_conditioning_and_cv)
   - **Contents**:
     - `ens_argon_v2_G3_s2027/`: 20-member posterior constitutive mesh ensemble (`sample_000.npz`–`sample_019.npz`) and posterior mean mesh (`sample_mean.npz`) conditioned on Treloar's (1944) vulcanized rubber data ($\mu_0 = 0.4044\text{ MPa}$, $K = 10\text{ MPa}$).
     - `fig7_flow_samples.{pdf,png,json}` and `fig7_flow_samples_raw.{pdf,png,json}`: Three-fold leave-one-mode-out cross-validation on Treloar's primary dataset (`suite T`, $3\times 200$ members).
     - `mesh_energy_surface.{pdf,png}` and `mesh_energy_surface_info.json`: 3D posterior mean energy surface $W(\lambda_1,\lambda_3)$, stress-field contours, and Baker–Ericksen verification over the $64\times 64$ graded grid `G3`.
     - `database_samples.{pdf,png,json}` and `unet_architecture.{pdf,png}`: Training database realizations and U-Net schematic.
   - **Headline Results**:
     - Leave-one-mode-out Treloar NRMSE (`mesh_log` evaluator): **1.58% (uniaxial) / 1.13% (pure shear) / 3.01% (equibiaxial)** without post-hoc correction (**1.32% / 0.94% / 2.38%** with local mesh least-squares projection; compared to 6-parameter Ogden `0.95% / 0.86% / 3.71%` and Neo-Hookean `19.07% / 14.83% / 3.21%`).
     - Posterior mesh acceptance rate: **100% (`20/20`)**, with zero non-finite cells.

2. [`02_ood_polyurea_polyurethane/`](./02_ood_polyurea_polyurethane)
   - **Contents**:
     - `figures/fig_polyurea_flow_samples.{pdf,png}` and `figures/fig_polyurethane_flow_samples.{pdf,png}`: Out-of-distribution (OOD) stiffness and stiffening-shape stress tests on stiffer elastomers (polyurea with $\mu_0 = 5.0\text{ MPa}$ and polyurethane with $\mu_0 = 1.5\text{ MPa}$).
     - `tables/tab5_polyurea_fit.tex`, `tables/tab6_three_material_fit.tex`, `tables/tables.md`, `yeoh_ood_summary.json`, `yeoh_ood_metrics.csv`, `yeoh_ood_points.npz`.
   - **Headline Results**:
     - Polyurea ($\mu_0 = 5.00\text{ MPa}$, fold estimates $4.96/4.92/4.92\text{ MPa}$): NRMSE **5.62% / 3.11% / 3.56%** (vs. Neo-Hookean `7.50% / 4.82% / 5.72%`).
     - Polyurethane ($\mu_0 = 1.50\text{ MPa}$, fold estimates $1.49/1.47/1.47\text{ MPa}$): NRMSE **6.57% / 5.99% / 6.10%** (vs. Neo-Hookean `19.99% / 9.48% / 14.66%`).

3. [`03_synthetic_suites_and_ablation/`](./03_synthetic_suites_and_ablation)
   - **Contents**:
     - `harness_G3/`: Full evaluation harness outputs (`results.json`, `aggregate.csv`, `per_case.csv`, `effects.csv`, `conformal.csv`, `conformal.json`, `summary.md`, `analysis.md`, `plots/`) across suites `T`, `S0` (130 laws, noise-free), `S1` (130 laws, Treloar positions, 3-fold CV, 2% multiplicative noise), and `V` (65 validation laws).
     - `tables/`: LaTeX tables (`tab_headline_treloar.tex`, `tab_synthetic_suites.tex`, `tab_per_family.tex`, `tab_recipe_ladder.tex`, `values.json`).
   - **Headline Results**:
     - `S0` (130 laws, 10 noise-free points/mode, exact $\mu_0$): NRMSE **0.29% / 0.18% / 0.22%** (`base/none`, matching or beating 6-parameter Ogden `0.25% / 0.20% / 0.28%` in pure shear and equibiaxial tension; **0.22% / 0.12% / 0.16%** with `base/mesh_ls`, outperforming 6-parameter Ogden in all three modes), calibrated 90% coverage **0.99 / 1.00 / 1.00**.
     - `S1` (130 laws, Treloar positions, 3-fold CV, 2% multiplicative noise, estimated $\mu_0$): NRMSE **0.57% / 0.64% / 0.91%** — **outperforming the 6-parameter Ogden baseline (`0.79% / 0.84% / 2.25%`) across all three deformation modes** by $-0.22^{\ast}$, $-0.20^{\ast}$, and $-1.34^{\ast}$ percentage points, with calibrated 90% coverage **0.91 / 0.92 / 0.92**.

4. [`04_mesh_verification_and_h_convergence/`](./04_mesh_verification_and_h_convergence)
   - **Contents**:
     - `mesh_h_convergence.{pdf,png}` and `h_convergence.json`: Mesh $h$-convergence across uniform `(lambda_1, lambda_3)`, uniform `(ln lambda_1, ln lambda_3)`, and graded `G1`/`G3` meshes ($N \in \{16, 24, 32, 48, 64, 96, 128\}$).
     - `mesh_diagnostics.json`: Inter-element gradient jumps, finite-difference stress-energy consistency, and closed-loop work residuals across the 20 posterior meshes.
     - `sym_check_ArgonV2.{json,log}`: $S_3$ permutation-invariance diagnostics ($p_{90} = 1.20\times 10^{-5}$, median $1.17\times 10^{-8}$).
     - `prop2_verify.{json,log}`, `prop2_verify_tables.md`, and `be_ordered_faces_ArgonV2.{json,log}`: Verification of Proposition 2 (Baker–Ericksen inequalities in logarithmic principal stretches). On the posterior mean mesh `sample_mean.npz`, **zero** out of 2,478 triangles in the ordered sector violate Baker–Ericksen (`n_bad = 0`), and across the 20 posterior members the mean face satisfaction rate is $99.9\%$ ($98.1\% \pm 0.2\%$ after vertex averaging across the degenerate sector boundary rays).

5. [`05_mpm_taylor_bar/`](./05_mpm_taylor_bar)
   - **Contents**:
     - `taylor_000_pyvista_3d.png` and `fig9_render_report.json`: 3D PyVista rendering of the 3D GIMP Taylor impact benchmark ($v_0 = 5\text{ m/s}$, 5,000 steps, $\Delta t = 2\times 10^{-8}\text{ s}$, $h = 0.5\text{ mm}$).
     - `T_argon_v2_G3_s2027_summary.{json,txt}`, `T_argon_v2_G3_s2027_force_histories.npz`, `taylor_morphology.json`, and `tables/tab_taylor_posterior.tex`: Full 20-member posterior MPM ensemble vs. posterior mean, analytical Neo-Hookean (`nh_analytic`), and exact Neo-Hookean mesh (`nh_mesh`).
   - **Headline Results**:
     - Peak $|\sigma|_{\max} = 3.740 \pm 0.003\text{ MPa}$ (vs. $3.745\text{ MPa}$ analytical NH and $3.746\text{ MPa}$ exact NH mesh; $-0.12\%$ difference).
     - Peak wall reaction force $F = 18.44 \pm 0.06\text{ N}$ (vs. $18.55\text{ N}$ analytical NH and $18.57\text{ N}$ exact NH mesh; $-0.58\%$ difference).
     - Relative energy residual $|\Delta E|/E_0 = 0.00321 \pm 0.00001$; out-of-hull query fraction **0%** across all 20 members.

6. [`06_mpm_sphere_drop/`](./06_mpm_sphere_drop)
   - **Contents**:
     - `sphere_refinement_convergence.{pdf,png}`, `sphere_table.{json,log}`, `table11_rows.tex`, `refinement_summary_L0-3.json`, `refinement_summary_L4.json`: Five-level spatial refinement study ($s \in \{1,2,3,4,5\}$, $N_p = 925 \to 51{,}269$, $\Delta t = 10^{-7}\text{ s}$, 6,500 steps, $t_{\text{end}} = 0.65\text{ ms}$) covering impact, peak compression ($t \approx 0.145\text{ ms}$), liftoff ($t \approx 0.31\text{ ms}$), and free rebound ($e = 0.6927$).
     - `sphere_surface_sigma_yy_level4_first12.png`, `sphere_surface_sigma_yy_level4_full16.png`, and `sphere_surface_render_info.json`: 3D PyVista outer-shell axial stress $\sigma_{yy}$ visualizations on Level 4 ($N_p = 51{,}269$).
   - **Headline Results**:
     - Peak contact force converges monotonically across Levels 0–4: **$23.39, 23.95, 23.98, 24.00, 24.00\text{ N}$** (successive changes $2.40\% \to 0.13\% \to 0.07\% \to 0.011\%$; Aitken extrapolated limit $F_\infty = 24.00\text{ N}$, within $0.20\%$ of the exact Neo-Hookean mesh control $24.05\text{ N}$).

---

## Issues & Bugs Identified and Resolved

1. **Flow-Matching Architecture & Training (`Argon_flowmatching/`)**:
   - **Dual-branch spatial + SetAttention conditioning (`use_point_branch=True`)**: Replaced the spatial-blur-only encoder with a hybrid point-attention + rasterized encoder that preserves exact continuous conditioning coordinates $(\lambda_i, P_i)$ without grid quantization error.
   - **Target-space (`x_1`) auxiliary stress supervision (`stress_loss_mode="x1_hat"`)**: Replaced intermediate-state $x_t$ finite-difference supervision with single-step $\hat{x}_1 = x_t + (1-t)\hat{v}_\theta$ supervision weighted by $w(t) = t^2$, eliminating prior-noise derivative amplification at small $t$.
   - **Admissibility mask propagation (`admissible_mask` in `HyperelasticDataset`)**: Masked all finite-difference stencil losses (`stress`, `be`, `origin`, `monotonic`, `convex`) at the $64\times 64$ domain boundary and outside the convex hull to prevent artificial boundary artifacts.
   - **Exact $S_3$ group averaging (`project_s3_log_grid(..., mode="strict")`)**: Enforced full 6-permutation $S_3$ symmetrization in logarithmic stretches $(\ln\lambda_1, \ln\lambda_3)$ during inference and mesh export.

2. **MPM Solver & Benchmark Harness**:
   - **Exact grid node spacing (`grid_node_spacing="exact"`)**: Fixed off-by-one domain division $L_d / n_{\text{grid},d}$ vs. $L_d / (n_{\text{grid},d}-1)$ in `mpm_core/Driver_3d.py` and `Mesh_based_representation/Driver_3d_sphere.py`, eliminating the $\sim 2\text{--}3\%$ artificial stretch amplification and contact-time drift.
   - **Piecewise GIMP gradient (`gimp_gradient="piecewise"`) & spatial velocity gradient (`velocity_gradient="L"`)**: Enabled exact piecewise GIMP derivatives and $F_{n+1} = (I + \Delta t\,L_{n+1})F_n$ across all Taylor bar and sphere-drop runs.
   - **Symmetric lattice sampling for the sphere (`sphere_sampling="symmetric_grid"`)**: Replaced jittered octant seeding with a mid-point-offset lattice symmetrical under $x \leftrightarrow -x$ and $z \leftrightarrow -z$, eliminating asymmetric visual artifacts on the sphere surface.
   - **Evaluation harness split-conformal pipeline**: Fixed `run_jobs_AD.sh` to invoke `analyze_experiment_v2.py --run-dir $H` right after `experiment_v2.py --phase report` so `conformal.csv` is generated prior to `gen_fig_treloar_cv.py --conformal` and `make_result_tables.py`.
