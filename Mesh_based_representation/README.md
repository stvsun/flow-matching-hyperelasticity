# Mesh_based_representation: 3-D hyperelastic MPM with constitutive meshes

This folder holds the 3-D hyperelastic material point method (MPM) solver whose material model is a
constitutive mesh: a triangulated reduced energy $\tilde W(\lambda_1, \lambda_3) = W/\mu_0$ on the
incompressible manifold $\lambda_2 = 1/(\lambda_1 \lambda_3)$, exported by the flow-matching model in
[`../flow_hyperelastic_v2`](../flow_hyperelastic_v2/flow_hyperelastic/README.md). It also holds the drivers,
batch runners and analysis tools of the manuscript's rubber boundary-value problems: a Taylor bar
impact and a sphere drop.

## Contents

- [Files](#files)
- [Quick start](#quick-start)
- [Input meshes and units](#input-meshes-and-units)
- [NumPy and torch solvers](#numpy-and-torch-solvers)
- [Solver kinematics options](#solver-kinematics-options)
- [Material options](#material-options)
- [Taylor bar: mpm_rubber_taylor_bar.py](#taylor-bar-mpm_rubber_taylor_barpy)
- [Sphere-drop refinement study: mpm_sphere_refinement_study.py](#sphere-drop-refinement-study-mpm_sphere_refinement_studypy)
- [Coarse sphere drop: mpm_rubber_sphere_drop.py](#coarse-sphere-drop-mpm_rubber_sphere_droppy)
- [Batch runners](#batch-runners)
- [Analysis, plots and renderers](#analysis-plots-and-renderers)
- [Known issues and audit notes](#known-issues-and-audit-notes)
- [The legacy/ folder](#the-legacy-folder)
- [Tests](#tests)

## Files

| File | Role |
|---|---|
| `mpm_models_3d_hyperelastic.py` | `MPMSolver3DHyperelastic`: NumPy solver (per-particle loops); `load_flow_mesh_model` (mesh loader, units, K/mu0 and small-strain checks) |
| `mpm_models_3d_hyperelastic_gpu.py` | `MPMSolver3DHyperelasticGPU`: vectorized torch solver, same configuration |
| `mooney_rivlin_mesh_model.py` | Invariant Mooney–Rivlin models (analytical and mesh-based) for `hyper-model` `analytical` and `mesh-*` |
| `bvp_diagnostics.py` | Driver options shared by the three drivers (`add_material_args`, `add_kinematics_args`), energy and hull diagnostics, Hertz reference |
| `mpm_run_instrumentation.py` | Momentum wall force, contact events, Aitken limit, D4 symmetry defect, constitutive profiler |
| `mpm_rubber_taylor_bar.py` | Driver: quarter-model rubber Taylor bar on one mesh |
| `mpm_sphere_refinement_study.py` | Driver: sphere drop with particle refinement (the manuscript's sphere results) |
| `mpm_rubber_sphere_drop.py` | Driver: coarse sphere drop on the NumPy solver (ensemble runners) |
| `run_taylor_posterior.sh` | Refined Taylor bar on every member and the posterior mean of an ensemble, then the summary |
| `run_taylor_fig9.sh` | Refined Taylor bar with VTK output on one mesh, then the Fig. 9 render |
| `run_taylor_refined_ensemble.sh`, `run_rubber_ensemble.sh`, `run_rubber_ensemble_parallel.sh` | Older ensemble runners |
| `analyze_taylor_ensemble.py` | Taylor ensemble summary: momentum wall force, deceleration, front arrival, spread, `TB_*` tokens |
| `sphere_refinement_table.py` | Sphere refinement summary: per-level values, Aitken limits, Hertz/Tatara reference, `SPH_*` tokens, Fig. 13 series |
| `taylor_morphology.py` | Fig. 9 morphology numbers (layer flare, closest approach, layer pressures) |
| `make_nh_control_mesh.py` | Exact neo-Hookean control mesh on a database grid, written by the production exporter |
| `plot_rubber_bvp_ensemble.py` | Posterior histograms and time-history bands of coarse Taylor and sphere ensembles |
| `render_pyvista_3d.py`, `render_sphere_surface_pyvista.py` | PyVista renders of VTK series (Taylor Fig. 9; sphere surface Fig. 11) |
| `legacy/` | Archived prototype and superseded tools ([README](legacy/README.md)) |

## Quick start

Short smoke runs of the Taylor driver (2 steps) and of the refinement study (level 0, 20 steps) on the
tracked V&V fixture mesh (a schema-v1 file, hence `--mu0_units MPa`), writing to a scratch directory:

```bash
python Mesh_based_representation/mpm_rubber_taylor_bar.py --mesh_path flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble/best_mesh.npz --mu0_units MPa --out_dir /tmp/taylor_smoke --num_steps 2 --no_vtk
python Mesh_based_representation/mpm_sphere_refinement_study.py --mesh_path flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble/best_mesh.npz --mu0_units MPa --out_dir /tmp/sphere_smoke --device torch-cpu --levels 0 --max_steps 20
```

The fixture is a test input, not the canonical material. Real runs use the meshes exported by
`flow_hyperelastic_v2/flow_hyperelastic/generate_rubber_ensemble.py` (`sample_000.npz`, …, and the
posterior mean `sample_mean.npz`).

The scripts put `mpm_core/` and `flow_hyperelastic_v2/flow_hyperelastic/` on `sys.path` themselves, so
they run from any working directory. They need numpy and scipy; the torch solver needs torch; the
renderers need pyvista.

## Input meshes and units

The solver works in SI units: $\mu_0$ in Pa, $K$ in Pa, density in kg/m³. A mesh file (`.npz`) holds
the vertices $(\ln\lambda_1, \ln\lambda_3, \tilde W)$ (or $(\lambda_1, \lambda_3, \tilde W)$ in older files),
the faces and $\mu_0$.

- **Schema v2** (exported from 2026-09-25 on) records `mu0_units`, the coordinates and the schema version.
  The loader converts $\mu_0$ to Pa. Pass no `--mu0_units`; an override that contradicts the file is
  refused.
- **Schema v1** (older exports, including the V&V fixture `best_mesh.npz`) stores $\mu_0$ as an MPa
  numeral without units. The loader refuses it unless you pass `--mu0_units MPa`.
- `--mu0_units legacy_numeral_as_Pa` reproduces the old units bug (an MPa numeral read as Pa, so the
  shear modulus is $10^6$ times too small). It needs `--allow_unphysical_K_ratio`, because the loader
  otherwise refuses $K/\mu_0$ outside $[5, 10^5]$.

The material is

$$\Psi(F) = \mu_0\thinspace \tilde W(\bar\lambda_1, \bar\lambda_3) + \tfrac{K}{2}(J - 1)^2, \qquad \bar\lambda_a = J^{-1/3}\lambda_a,$$

evaluated through `mpm_adapter_principal.py` (`hyper-model: flow-generated-principal`). The default bulk
modulus is `--K_Pa 1e7`.

The solver's `hyper-model` key accepts only these values; any other raises `ValueError`:

| `hyper-model` | Material | Used by |
|---|---|---|
| `flow-generated-principal` | mesh $\tilde W(\lambda_1, \lambda_3)$ from `generate_rubber_ensemble.py` (`flow-mesh-path`) | the three drivers |
| `flow-generated` | mesh $W(I_1, I_2)$ from `generate_flow.save_ensemble` (`flow-mesh-path`) | legacy invariant workflow |
| `analytical` (default) | Mooney–Rivlin with a bulk penalty: `hyper-C1`, `hyper-C2`, `hyper-K` (copper-like defaults) | V&V tests, the prototype in `legacy/` |
| `mesh-coarse`, `mesh-medium`, `mesh-fine` | Mooney–Rivlin read from a Delaunay mesh of $(I_1, I_2)$ points | V&V tests, the prototype in `legacy/` |

The theory manual ([`../doc/theory_manual.md`](../doc/theory_manual.md)) gives the stress formula and the
degenerate-pair blend.

## NumPy and torch solvers

| | `MPMSolver3DHyperelastic` | `MPMSolver3DHyperelasticGPU` |
|---|---|---|
| Module | `mpm_models_3d_hyperelastic.py` | `mpm_models_3d_hyperelastic_gpu.py` |
| Driver option | `--device cpu` (Taylor default; the coarse sphere-drop driver always uses it) | `--device torch-cpu` or `--device cuda` (Taylor driver, refinement study) |
| Kernels | per-particle NumPy loops with the GIMP kernels of `mpm_core/shape_funcs_3d.py` | torch, fixed 4 × 4 × 4 GIMP stencil per particle, `index_add_` scatter |
| Precision | float64 | float64 (so MPS is not supported) |
| Constitutive update | NumPy | moves $F$ to the CPU, evaluates the NumPy material, moves the stress back |

The torch solver builds its initial state, grid and material with the NumPy class, so both read the same
configuration keys. Both explicit solvers check the time step once, at the first step, and issue one
`RuntimeWarning` when $\Delta t > \min(h)/c_p$ with $c_p = \sqrt{(K + \tfrac43 \mu_0)/\rho}$.

Both solvers impose a rigid frictionless wall ($v_y \ge 0$ on grid nodes with $y \le 0$) and symmetry
planes ($v_x = 0$ on nodes with $x \le 0$, $v_z = 0$ on nodes with $z \le 0$). The Taylor bar is a quarter
model that uses these planes. The sphere study's default `free` grid has no node on $x \le 0$ or
$z \le 0$, so the clamps do not act on the full sphere. The clamped nodes come from
`shape_funcs.plane_mask` (since 2026-10-25): under `grid-node-spacing` `exact` a node within $10^{-9} h$ of
a plane counts as on it, because `np.linspace` can leave the plane node a round-off above 0, where the old
$y \le 0$ test clamped the node one cell below instead; `legacy_linspace` keeps the old test. On the
paper's Taylor bar and sphere grids both tests select the same nodes
(`VandV/test_mpm_kinematics.py`, `VandV/test_mpm_rerun_tooling.py`).

## Solver kinematics options

All three drivers take these options (`bvp_diagnostics.add_kinematics_args`). They set solver
configuration keys of the same name and are recorded in `meta.json` under `kinematics`. The defaults are
the corrected behaviour of the 2026-10 audit. Each legacy value restores one old behaviour; which of them
an earlier run needs depends on the solver and the grid it ran on (see the recipe below the table).

| Driver option | Config key | Default | Legacy value | Meaning |
|---|---|---|---|---|
| `--velocity_gradient` | `velocity-gradient` | `L` | `legacy_transposed` | $F_{n+1} = (I + \Delta t\thinspace L)F_n$ with $L_{ij} = \sum_I v_{Ii}\thinspace\partial N_I/\partial x_j$; the legacy value uses $L^T$, as the NumPy solver did (the torch solver always used $L$) |
| `--grid_node_spacing` | `grid-node-spacing` | `exact` (but `legacy_linspace` with `--grid_nodes legacy`) | `legacy_linspace` | node spacing $h$; the legacy grid spreads $7 + \mathrm{round}(\ell/h)$ nodes over the padded length, so the spacing differs from $h$ when $\ell/h$ is not an integer |
| `--gimp_gradient` | `gimp-gradient` | `piecewise` | `legacy_sign` | GIMP gradient from the kernel region that contains $r$; the legacy `sign()` form gives $-1.5/h$ instead of $-1/h$ at the branch points $r = h/4, 3h/4$. The particles are placed nominally on these points; round-off decides whether `sign()` sees exactly 0 (see [Known issues](#known-issues-and-audit-notes)) |

To reproduce a run made before the 2026-10 audit, start from that run's own options (recorded in its
`meta.json` or `run_config.json`) and add:

- `--gimp_gradient legacy_sign`, for every run.
- `--velocity_gradient legacy_transposed`, only for a run made with the NumPy solver: `--device cpu`
  (the Taylor driver's default, used for the published Taylor-bar members and neo-Hookean controls) and
  every run of the coarse sphere-drop driver, which has no `--device` option. Never add it to a
  `torch-cpu` or `cuda` run, such as the published sphere study: the torch solver always used $L$, so
  `legacy_transposed` would change that run instead of reproducing it.
- The grid of the run. In the Taylor driver, which has no `--grid_nodes` option, add
  `--grid_node_spacing legacy_linspace` (it changes nothing when the bar dimensions are multiples of $h$,
  as in the refined bar). In the coarse sphere-drop driver, which gained `--grid_nodes` in the audit and
  whose earlier runs all used the solver's box grid, add `--grid_nodes legacy`. In the refinement study,
  keep the `--grid_nodes` mode recorded with the run. `--grid_nodes legacy` implies
  `--grid_node_spacing legacy_linspace`.

Runs made before 2026-09-25 also need the legacy material options below; the module docstrings of the
three drivers give the complete recipes. In the refinement study, `--device cpu` is the NumPy solver and
`torch-cpu` / `cuda` the torch solver; the study's own default is `cuda`.

## Material options

`bvp_diagnostics.add_material_args` (all three drivers):

| Option | Default | Legacy value (pre-2026-09-25 runs) |
|---|---|---|
| `--mu0_units {Pa,MPa,legacy_numeral_as_Pa}` | the file's units | `legacy_numeral_as_Pa` |
| `--mesh_coords {log_stretch,file}` | `log_stretch` | `file` |
| `--hyper_blend {triple,triple_average,sequential}` | `triple` | `sequential` |
| `--out_of_hull {extrapolate,nearest}` | `extrapolate` | `nearest` |
| `--allow_unphysical_K_ratio` | off | on (needed with `legacy_numeral_as_Pa`) |
| `--small_strain_check {warn,raise,off}` | `warn` | `off` (the check does not change the run) |
| `--small_strain_status {one_sided,symmetric}` | `one_sided` | `symmetric` |
| `--small_strain_accuracy_tol` | `0.25` | — |
| `--mesh_triangulation {grid_bs,delaunay}` | `grid_bs` (or `$FLOW_MESH_TRIANGULATION`) | `delaunay` |

The small-strain check evaluates secant shear and uniaxial moduli of the loaded material at strains
1e-3, 1e-2 and 5e-2 and records them in `meta.json` under `material`.

## Taylor bar: mpm_rubber_taylor_bar.py

A quarter model (symmetry planes $x = 0$ and $z = 0$) of a rubber bar moving at $v_0$ toward a rigid wall.

```bash
python Mesh_based_representation/mpm_rubber_taylor_bar.py --mesh_path <mesh.npz> --out_dir <dir>
```

| Option | Default | Notes |
|---|---|---|
| `--mesh_path`, `--out_dir` | required | |
| `--bar_length`, `--bar_width`, `--bar_depth` | 0.015, 0.0015, 0.0015 m | quarter model of a 3 × 3 × 15 mm bar |
| `--grid_spacing` | 0.001 m | the manuscript runs used 0.0005 (`run_taylor_posterior.sh`) |
| `--density`, `--v0`, `--K_Pa` | 970 kg/m³, 30 m/s, 1e7 Pa | |
| `--dt`, `--num_steps` | 1e-6 s, 5000 | the manuscript runs used 2e-8 s and 5000 steps |
| `--device {cpu,torch-cpu,cuda}` | `cpu` | `cpu` is the NumPy solver of the published runs |
| `--n_log` | 100 | logged states over the window |
| `--no_vtk`, `--frame_index_naming`, `--max_vtk_frame` | | VTK every `num_steps // 20` steps; stop after N frames |
| `--log_F` | off | store $F$ at the log cadence (`F_history`) |
| `--legacy_adapter` | off | pre-audit adapter kinematics (raw stretches, no degenerate-pair blend) |

Outputs in `--out_dir`: `qoi.npz` (histories, the total particle momentum at every step `momentum_t_s`,
`momentum_Ns`), `meta.json` (settings, `material`, `kinematics`, diagnostics) and, unless `--no_vtk`,
`rubber-taylor-#####.vtk`. The driver's `contact_force_N` is a legacy stress proxy that is identically
zero in this geometry; the wall force comes from the momentum record through
`analyze_taylor_ensemble.py`. `d_max_m` is $-\min_t \min_p y_p$, the closest approach of a particle centre
to the wall, not a displacement of the impact face.

## Sphere-drop refinement study: mpm_sphere_refinement_study.py

A sphere of radius `--radius` (3 mm) falls at `--v0` (20 m/s) onto the wall. The particles of the lower
half are subdivided $s^3$ times at level $l$ ($s = l + 1$); the background grid is not refined. The
manuscript's sphere numbers come from this script
(`manuscript/generated/gpu0/sphere/inputs/job3_sphere.sh`; device `torch-cpu`, `free` grid, symmetric
mask, levels 0–4, `--dt 1e-7 --t_end_ms 0.65 --n_frames 26`, as recorded in the `run_config.json` files
there).

```bash
python Mesh_based_representation/mpm_sphere_refinement_study.py --mesh_path <ENS>/sample_mean.npz --out_dir <dir> --device cuda --levels 0,1,2,3,4 --dt 1e-7 --t_end_ms 0.65 --n_frames 26 --vtk_levels 4
```

| Option | Default | Notes |
|---|---|---|
| `--mesh_path` (alias `--best_mesh_path`), `--out_dir` | required | |
| `--levels` | `0,1,2,3` | comma list |
| `--radius`, `--grid_spacing`, `--density`, `--v0`, `--K_Pa` | 0.003 m, 0.001 m, 970 kg/m³, 20 m/s, 1e7 Pa | |
| `--device {cuda,cpu,torch-cpu}` | `cuda` | a GPU set-up failure raises; MPS is not offered |
| `--allow_cpu_fallback` | off | run the NumPy solver when the GPU solver cannot be set up (recorded) |
| `--grid_nodes {legacy,aligned,free}` | `free` | see below |
| `--sphere_mask {symmetric,legacy}` | `symmetric` | `legacy` keeps a round-off-dependent subset of the lattice points on the sphere |
| `--dt`, `--num_steps` / `--t_end_ms` | 1e-7 s, 3750 | `--t_end_ms` overrides `--num_steps` |
| `--n_frames`, `--vtk_levels`, `--no_vtk` | 15, `none` | VTK only at the listed levels |
| `--n_log` | 100 | stress and symmetry samples over the window |
| `--force_window_us`, `--onset_us`, `--contact_frac` | 2.5, 5.0, 0.01 | momentum wall force: averaging window, onset excluded from the peak, contact threshold |
| `--axis_radius` | $h/2$ | contact-centre column |
| `--energy`, `--bench_every`, `--max_steps`, `--skip_existing`, `--print_every_s`, `--tag` | | diagnostics, smoke tests, reuse (`--skip_existing` reuses a level only when its `meta.json` has the same settings, see below) |

Grid modes (`--grid_nodes`):

- `free` (default): spacing exactly $h$, symmetric about the sphere axis, particles shifted so that no
  node has $x \le 0$ or $z \le 0$; no symmetry clamp acts on the sphere.
- `aligned`: spacing exactly $h$, the solver's node count and origin; the clamps still act.
- `legacy`: the solver's box grid of the runs before 2026-09-27 (with `legacy_linspace` spacing, which
  for $R$ = 3 mm, $h$ = 1 mm is 0.969 mm while the shape functions assume $h$), with the clamps.

With spacing $h$ the internal forces cancel, so the change of the total particle momentum is the wall
impulse; the study reports the peak of the windowed force (`peak_F_momentum_N`). `peak_F_wall_N` keeps
the pre-2026-09-27 definition for comparison only.

Outputs in `--out_dir`: `level_<l>/meta.json`, `level_<l>/qoi_slim.npz`, VTK files at `--vtk_levels`,
`refinement_summary.json` (level values) and `run_config.json` (settings, solvers per level,
kinematics).

`--skip_existing` reuses a level only when its `meta.json` matches the new run: dt, steps, grid and mask
modes, mesh path, kinematics and the record `settings` (`level_settings`: geometry, impact velocity, K, the
material options with the triangulation rule resolved, the mesh sha256 and the post-processing options),
and, when VTK is requested at that level, only a level that wrote VTK. Levels written before 2026-10-25 have
no `settings` record and are recomputed once. Levels of an earlier run in an existing
`refinement_summary.json` stay in the summary only with the same settings; the others are dropped with a
`[WARN]`, and their `meta.json` is kept.

## Coarse sphere drop: mpm_rubber_sphere_drop.py

The NumPy-solver sphere drop used by the ensemble runners (`--dt 1e-6`, `--num_steps 5000` by default).
For new work prefer `mpm_sphere_refinement_study.py --levels 0`.

```bash
python Mesh_based_representation/mpm_rubber_sphere_drop.py --mesh_path <mesh.npz> --out_dir <dir>
```

Options: `--radius`, `--grid_spacing`, `--density`, `--v0`, `--K_Pa`, `--dt`, `--num_steps`, `--no_vtk`,
`--log_F`, `--legacy_adapter`, `--frame_index_naming`, `--max_vtk_frame`, `--grid_nodes` (default
`free`, as in the study), `--force_window_us`, `--onset_us`, `--contact_frac`, and the material and
kinematics options. Outputs: `qoi.npz`, `meta.json` and `rubber-sphere-#####.vtk`.

`d_max_m` is the centre-of-mass approach after geometric contact,
$\delta = y_{cm}(0) - y_{cm}(t) - \mathrm{gap}_0$, and `peak_contact_force_N` is the momentum wall force
after the onset. The proxies of the earlier runs are kept as `d_max_legacy_m`, `contact_force_legacy_N`,
`peak_contact_force_legacy_N` and `contact_duration_legacy_s`. `meta.json` records `grid_support`: with
the default 5 ms window the rebounding sphere can leave the top of the grid.

## Batch runners

| Script | Usage | Notes |
|---|---|---|
| `run_taylor_posterior.sh` | `bash Mesh_based_representation/run_taylor_posterior.sh <ENS_DIR> <OUT_ROOT> <SET_NAME> [NUM_STEPS=5000] [DT=2e-8] [NPAR=16] [DEVICE=cpu]` | Refined bar (h = 0.5 mm) on `sample_###.npz` and `sample_mean.npz`, then `analyze_taylor_ensemble.py`. Environment: `PY`, `EXTRA` (extra driver flags), `N_LOG`, `NH_MU_PA`, `NH_MESH`. Exit status 0 (`TAYLOR_DONE`) only when every job of this run (`status.txt`), the `NH_MU_PA` control and the analysis succeed |
| `run_taylor_fig9.sh` | `bash Mesh_based_representation/run_taylor_fig9.sh <MESH.npz> <VTK_DIR> [NUM_STEPS=5000] [DT=2e-8] [DEVICE=cpu] [PNG]` | 21 VTK frames, then the PyVista montage (prints the render command when pyvista is missing). Environment: `PY`, `PY_RENDER`, `EXTRA` |
| `run_taylor_refined_ensemble.sh` | `bash Mesh_based_representation/run_taylor_refined_ensemble.sh <repo_root> <ens_dir> <out_dir> [n_samples=20] [n_parallel=20]` | older refined runner |
| `run_rubber_ensemble_parallel.sh` | `bash Mesh_based_representation/run_rubber_ensemble_parallel.sh <repo_root> <ens_dir> <results_dir> [n_samples=50] [n_parallel=16]` | coarse Taylor and sphere drop at driver defaults. Environment: `MATERIAL_ARGS` (both drivers), `SPHERE_ARGS` (sphere drop only) |
| `run_rubber_ensemble.sh` | `bash Mesh_based_representation/run_rubber_ensemble.sh <repo_root> <ens_dir> <results_dir> [n_samples=50] [taylor\|sphere\|both]` | sequential version; same environment |

The three older runners pass `$MATERIAL_ARGS` to every driver call. Its default is now empty, so the
units come from the mesh file. A schema-v1 ensemble needs `MATERIAL_ARGS="--mu0_units MPa"`. Flags that only
the sphere-drop driver accepts, such as `--grid_nodes legacy` of the pre-audit recipe, go in `SPHERE_ARGS`
(default empty), which `run_rubber_ensemble.sh` and `run_rubber_ensemble_parallel.sh` append only to the
`mpm_rubber_sphere_drop.py` calls; the Taylor driver rejects them. Their `repo_root` default is the
project's Euler checkout; pass it explicitly.

`run_taylor_posterior.sh` writes `jobs.txt`, `status.txt` (this run's `rc=` line per job) and `batch.log`
(appended over reruns) in `<OUT_ROOT>/<SET_NAME>/`. A job counts as done only with its own `rc=0` line in
`status.txt`. Any failed or missing job, a failed `NH_MU_PA` control or a failed analysis gives
`TAYLOR_FAILED <set> (member failures N, nh_analytic rc R, analysis rc A)` and exit status 1; an ensemble
directory without members fails at once.

## Analysis, plots and renderers

```bash
python Mesh_based_representation/analyze_taylor_ensemble.py --root <R> --sets <SET> --out <R>/<SET>_summary.json
python Mesh_based_representation/sphere_refinement_table.py --run canonical=<SPH> --out <SPH>/sphere_table.json --tex <SPH>/table11_rows.tex
python Mesh_based_representation/taylor_morphology.py --out <morph.json> --runs <RUN_DIR>
python Mesh_based_representation/make_nh_control_mesh.py --db <DB.npz> --out_dir <DIR> --ensemble <ENS_DIR>
python Mesh_based_representation/plot_rubber_bvp_ensemble.py --results_dir <R> --out_dir <O>
python Mesh_based_representation/mpm_run_instrumentation.py --vtk_dir <VTK_DIR> --json <out.json>
python Mesh_based_representation/render_pyvista_3d.py --vtk_dir <VTK_DIR> --out_png <png> --camera_preset taylor_side
python Mesh_based_representation/render_sphere_surface_pyvista.py --vtk_dir <VTK_DIR> --out_png <png> --color_by sigma_yy
```

- `analyze_taylor_ensemble.py` summarizes `T*_*` set directories (or `--sets`): wall force from the
  momentum record (`--force_window_us` 2, `--onset_us` 5, `--symmetry_factor` 4 for the full bar),
  deceleration, front arrival, spread over members, comparison with `--ref NAME=DIR` runs, and the
  `TB_*` tokens of `--primary`. It exits with status 2 when a run directory has no `qoi.npz`, unless
  `--allow-missing`. A run shorter than one force window (`--force_window_us`) gets no wall-force
  quantities; its record says why under `force_qoi_skipped`.
- `sphere_refinement_table.py` collects one or more studies (`--run NAME=DIR`, repeatable): particle
  counts, timings, quantities of interest, Aitken limits, Hertz reference (`--hertz_branch`), Tatara
  window, `SPH_*` tokens and the series that `manuscript/figures_src/gen_fig13_sphere_convergence.py`
  plots.
- `taylor_morphology.py` gives the Fig. 9 numbers: lateral flare per initial layer, closest approach,
  layer pressures (`--vtk_dir` adds the colour range of a VTK series).
- `make_nh_control_mesh.py` writes the exact neo-Hookean mesh on a database grid (`--ensemble` takes
  $\mu_0$ from the ensemble and checks the vertices against `sample_mean.npz`, exit status 3 on a
  mismatch; or `--mu0_MPa`).
- `plot_rubber_bvp_ensemble.py` plots coarse-ensemble posteriors and writes `summary.json`; the Taylor
  force panels use the momentum force (`--taylor_force_window_us`, `--taylor_onset_us`,
  `--taylor_symmetry_factor`), and a sphere ensemble that mixes old and new definitions is summarized per
  definition.
- `mpm_run_instrumentation.py` as a script prints the D4 lateral-symmetry defect of a sphere VTK series
  (`--field`, default `sigma_yy`; `--lower_fraction`).
- The two renderers need pyvista. `render_pyvista_3d.py` options: `--color_by {J,pressure,speed}`,
  `--camera_preset {taylor_side,sphere_3q}`, `--n_cols`, `--n_frames`, `--point_size`, `--wall_y`,
  `--printed_width_in`, `--label_pt`. `render_sphere_surface_pyvista.py` options: `--color_by`
  (`sigma_xx`, `sigma_yy`, `sigma_zz`, `tau_xy`, `tau_xz`, `tau_yz`, `pres`, `J`), `--n_cols`,
  `--n_frames`, `--outer_frac`, `--frame_range`, `--distance_factor`, `--frame_interval_us`, `--raw`,
  `--info_json`, `--printed_width_in`, `--label_pt`.

## Known issues and audit notes

- **Transposed velocity gradient (NumPy solver).** `MPMSolver3DHyperelastic` advanced $F$ with the
  transposed velocity gradient, $F_{n+1} = (I + \Delta t\thinspace L^T)F_n$; the torch solver used $L$. The
  difference is the sign of the material spin, so it matters wherever the flow rotates or shears, such as
  the foot of the Taylor bar. The manuscript's Taylor-bar members and neo-Hookean controls ran with the
  NumPy solver. The default is now $L$; on the NumPy solver, `--velocity_gradient legacy_transposed`
  together with `--gimp_gradient legacy_sign` reproduces those published runs (see the recipe under
  [Solver kinematics options](#solver-kinematics-options)). The published sphere study ran on the torch
  solver and is not affected by this item. The audit's rerun with the corrected kinematics (all 20 members and
  the posterior mean) changed peak $\sigma_1 - \sigma_3$ by +14.2 %, the $d_{max}$ magnitude by +21 %, peak
  $\lvert\sigma\rvert$ by −3.4 %, the peak force by +0.6 % and the mean-velocity ratio by +1.6 %, far above
  the 0.1–0.5 % member spread (`../flow_hyperelastic_v2/experiments/20261016_code_audit/`).
- **GIMP gradient at the branch points.** The old gradient kernels (NumPy and torch) picked the kernel
  region with `sign()`. The particles are placed nominally on the branch points $r = h/4, 3h/4$ of the
  kernel. Where round-off leaves the `sign()` argument exactly 0, the first moment
  $\sum_I x_I\thinspace\partial N_I/\partial x$ was 1.5 instead of 1, so the gradient terms along that direction
  (in the velocity gradient and the internal force) were 1.5 times too large until the particle moved off
  the point; elsewhere the two forms agree. How many particles this touched depends on the set-up.
  Comparing the two forms at the initial positions: in the published refined Taylor bar ($h$ = 0.5 mm),
  1440 of the 2160 particles (2/3) in $x$ and in $z$, and 144 (about 7 %) in $y$; at the driver default
  $h$ = 1 mm, all 270 particles in $x$ and $z$ and none in $y$. In the published sphere study (`free`
  grid, symmetric mask), no particle laterally and 196 of 925 (about 21 %) in $y$ at level 0 (1764 of
  11481 at level 2). The sphere moves in $y$ from the first step, so there the defect acted at most in
  that step and does not imply a 1.5-fold force error in the sphere results. In the Taylor bar the
  lateral terms stay affected until a particle starts to move sideways. The default is now `piecewise`;
  `--gimp_gradient legacy_sign` reproduces the old kernels.
- **Grid node spacing.** With `legacy_linspace` the node spacing differs from $h$ whenever a body
  dimension is not a multiple of $h$; then $\sum_I N_I \ne 1$ and the internal forces have a resultant.
  This affected the Taylor driver at its default 1.5 mm width with $h$ = 1 mm and every coarse sphere drop
  on the box grid. The refined Taylor bar ($h$ = 0.5 mm) is aligned.
- **Sphere-drop driver quantities.** Before the audit `mpm_rubber_sphere_drop.py` reported geometric
  proxies: `d_max` was $R - \min_p y_p$ (about $R$ whatever the material) and the contact force was the
  mean bottom-layer $\sigma_{yy}$ times a cap area, not a reaction. They are kept under the `*_legacy_*`
  keys. The manuscript's sphere numbers come from `mpm_sphere_refinement_study.py`
  (`manuscript/generated/gpu0/sphere/`) and do not use these proxies.
- **Units-bug results.** Meshes exported before 2026-09-25 store $\mu_0$ as an MPa numeral, which the
  solver of that time read as Pa, so those runs had a shear modulus $10^6$ times too small. The MPM numbers
  of that period, including the April 2026 run outputs under `flow_hyperelastic_v2/artifacts/rubber_*` and
  the MPM tables of the old README and verification manual, are invalid and must not be quoted as
  results. `analyze_taylor_ensemble.py --published` labels such an ensemble `T0_published_unitsbug`.
- **Inverted particles.** A particle with $\det F \le 0$ now stops the run with a `FloatingPointError`
  from the material adapter instead of producing NaN stresses. The drivers do not catch it.
- **Superseded tools.** `legacy/plot_sphere_refinement_convergence.py` has a biased Richardson
  extrapolation and `legacy/plot_taylor_refined_time_histories.py` hard-codes the refined-bar mass; use
  `sphere_refinement_table.py` and `analyze_taylor_ensemble.py`.

## The legacy/ folder

[`legacy/`](legacy/README.md) holds the February 2026 Mooney–Rivlin prototype (with its figures) and
plotting tools that newer scripts replace. Nothing in the current workflow imports them.

## Tests

The V&V modules for this folder are listed under "Hyperelastic MPM" in
[`../VandV/README.md`](../VandV/README.md). For example:

```bash
python VandV/run_all.py -m test_mpm_rerun_tooling
python VandV/run_all.py -m test_mpm_mesh_units
python VandV/run_all.py -m test_mpm_kinematics
```
