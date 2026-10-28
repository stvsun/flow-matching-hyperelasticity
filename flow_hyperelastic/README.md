# `flow_hyperelastic`: the flow-matching package

This package trains, samples, exports and evaluates the flow-matching prior of isotropic, incompressible
strain-energy surfaces. Given a few nominal-stress measurements in uniaxial tension, pure shear and
equibiaxial tension, the model generates an ensemble of reduced energies $\tilde W(\lambda_1,\lambda_3)$.
Each member can be exported as a constitutive mesh for the 3-D hyperelastic MPM solver in
[`../../Mesh_based_representation/`](../../Mesh_based_representation/).

Run the scripts from this directory; they import their neighbours by module name. The canonical
checkpoint, database and pools are named by [`../CANONICAL_MODEL.json`](../CANONICAL_MODEL.json) and
resolved by `canonical_model.py`. The index of the whole flow side (layout, how to get the model, dated
records) is [`../README.md`](../README.md).

- [What the model generates](#what-the-model-generates)
- [Quick start](#quick-start)
- [Module map](#module-map)
- [Conventions that matter in practice](#conventions-that-matter-in-practice)
- [Switches added by the 2026-10 audit](#switches-added-by-the-2026-10-audit)
- [Tests](#tests)

## What the model generates

For an incompressible material, $\lambda_2 = 1/(\lambda_1\lambda_3)$, and the strain energy reduces to a
function of two stretches,

$$\tilde W(\lambda_1,\lambda_3) = W\bigl(\lambda_1,\ 1/(\lambda_1\lambda_3),\ \lambda_3\bigr).$$

A database stores $\tilde W/\mu_0$ on the admissible nodes of a 64 × 64 tensor grid in
$(\lambda_1,\lambda_3)$, where $\mu_0 = 2(\partial W/\partial I_1 + \partial W/\partial I_2)$ at
$I_1 = I_2 = 3$. The network works on the standardized field

$$x = \frac{\log(1+\tilde W/\mu_0) - m}{s},$$

where $m$ and $s$ are the mean and standard deviation over the admissible nodes of the training database.
They are stored in the checkpoint's `norm_params`. A generated state maps back to the energy as
$\tilde W = \mu_0\thinspace(\exp(s\thinspace x + m) - 1)$.

**Training** is rectified flow matching (Lipman et al., ICLR 2023; Liu et al., ICLR 2023). With
$x_0 \sim \mathcal N(0, I)$, data $x_1$ and the straight path $x_t = (1-t)\thinspace x_0 + t\thinspace x_1$, the network
$v_\theta$ regresses the constant velocity $u = x_1 - x_0$ under the admissibility mask $M$:

$$\mathcal L_{\mathrm{FM}} = \frac{\sum M \odot \bigl(v_\theta(x_t, t, c) - u\bigr)^2}{\sum M}.$$

The canonical recipe adds two penalties on the reconstructed endpoint $\hat x_1 = x_t + (1-t)\thinspace v_\theta$
along the three loading paths (path convexity, weight 1; L1 stress monotonicity, weight 3). The code is in
`train_flow.py` and `train_flow_remote.py`.

**Conditioning.** The U-Net (`flow_unet.SimpleUNet2D`) has eight input channels,
`[x_t, M, P_u, M_u, P_s, M_s, P_e, M_e]`. `P_m` holds the observed nominal stress $P/\mu_0$ of mode $m$,
placed at the nearest admissible node of its path point, and `M_m` marks where an observation is present.
The path points are $(\lambda, \lambda^{-1/2})$ for uniaxial tension, $(\lambda, 1/\lambda)$ for pure shear
and $(\lambda, \lambda^{-2})$ for equibiaxial tension. The legacy 4-channel models condition on energy
values instead, `[x_t, M, W_obs, M_obs]`.

**Sampling** (`flow_matching.py`) starts from masked noise, $x(0) = M \odot \varepsilon$, integrates
$dx/dt = v_\theta$ from $t = 0$ to $1$ with midpoint steps, and resets $x \leftarrow M \odot x$ after every
step. The canonical exports use 50 steps. The MPM exporter and the evaluation harness then average each
surface over the six permutations of $(\lambda_1,\lambda_2,\lambda_3)$ (strict S3 average,
`generate_rubber_ensemble.symmetrize_s3`). In strict mode a permutation image counts at a node only where its
whole bilinear interpolation stencil lies inside the admissible grid, so near the edge of the mask fewer than
six images are averaged; the identity always counts.

**Nominal stress** along a loading path (the canonical `"path"` convention of `stress_formulas.py`) uses the
derivatives $\tilde W_{,1} = \partial\tilde W/\partial\lambda_1$ and
$\tilde W_{,3} = \partial\tilde W/\partial\lambda_3$ at the path point:

$$P_{\mathrm{uni}} = \tilde W_{,1} - \tfrac12\lambda^{-3/2}\thinspace\tilde W_{,3},\qquad
P_{\mathrm{ps}} = \tilde W_{,1} - \lambda^{-2}\thinspace\tilde W_{,3},\qquad
P_{\mathrm{eq}} = \tfrac12\tilde W_{,1} - \lambda^{-3}\thinspace\tilde W_{,3}.$$

The full formulation (admissibility, mesh export, MPM stress) is in
[`../../doc/theory_manual.md`](../../doc/theory_manual.md) and in `manuscript/main.tex`.

## Quick start

Every command below runs from `flow_hyperelastic_v2/flow_hyperelastic/`, except the Euler launcher in
step 4, which runs from the repository root. Install the dependencies from
[`requirements.txt`](requirements.txt). The exact Euler stack of the canonical runs (Python 3.8.10,
torch 2.4.1+cu121, numpy 1.24.4, scipy 1.10.1) is pinned in
[`requirements-euler.txt`](requirements-euler.txt). The U-Net needs torch 1.9 or newer (it uses
`nn.MultiheadAttention(batch_first=...)`).

### 1. Locate and verify the canonical model

```bash
python canonical_model.py show
python canonical_model.py verify
```

`verify` checks the sha256 of every file listed in the record and exits with status 1 on a mismatch;
`verify --quick` checks existence and size only. By default the files are looked up under the record's
`root`, the promoted directory on Euler. For a copy elsewhere, for example a download from the private
Hugging Face repository, set `FLOW_CANONICAL_ROOT` to that directory (see [`../README.md`](../README.md)).
`python canonical_model.py keys` lists the file keys (`checkpoint`, `db`, `db_dir`, `pools`, ...). `get`
also returns the scalar fields `root`, `name`, `label`, `run`, `epoch`, `grid_name`, `grid_signature`,
`checkpoint_sha256`, `db_sha256` and `hf_repo`.

### 2. Sample an ensemble from one test

```bash
CKPT=$(python canonical_model.py get checkpoint)
DB=$(python canonical_model.py get db)
python generate_flow.py --checkpoint "$CKPT" --db_path "$DB" --experiment my_uniaxial.csv --mode uniaxial --stress_type nominal --n_samples 200 --n_steps 50 --seed 2026 --output_dir generated_models --device cuda
```

- **Input.** A CSV file with two columns: stretch (or engineering strain) and stress in MPa. A header row is
  optional. `--first_column auto` (default) decides between stretch and strain from the header (`strain` or
  `eps` versus `stretch` or `lam`) or, without a header, from the values, and prints its choice; pass
  `--first_column stretch` or `strain` to be explicit. `--stress_type cauchy` input is converted to nominal
  stress before conditioning.
- **Sampler.** The defaults are the paper's sampler except `--n_steps`, whose default is 20; the paper uses
  50. `--seed` (default: unseeded) seeds torch and numpy before sampling and is recorded in
  `sampling_config`.
- **Output.** `model_XXXX.{ply,npz}` for every member that passes the admissibility filter,
  `model_mean.ply`, `model_std.ply` and `ensemble_stats.json`. The `.npz` files use mesh schema v2. For a
  principal-stretch model they store $\tilde W/\mu_0$ with `mu0` in MPa and `mu0_units="MPa"`, the vertices
  $(\lambda_1,\lambda_3)$ and the `grid_bs` triangulation of the grid.
- `generate_flow.py` does not apply the S3 average. To condition on several modes at once and apply it,
  call `generate_flow.generate_ensemble` with a list of tests and then
  `generate_rubber_ensemble.symmetrize_s3`; the model card [`../hf_release/README.md`](../hf_release/README.md)
  shows the snippet.

### 3. Export meshes for the MPM solver

The command of the revision's MPM runs (also in the docstring of `generate_rubber_ensemble.py`):

```bash
CKPT=$(python canonical_model.py get checkpoint)
DB=$(python canonical_model.py get db)
python generate_rubber_ensemble.py --checkpoint "$CKPT" --db_path "$DB" --n_samples 20 --n_steps 50 --output_dir ens_G3 --device cuda --seed 2026 --treloar_data primary --mesh_coords log_stretch --mesh_schema v2 --reference_patch mooney --s3_symmetrize --s3_mode strict
```

It conditions on Treloar's (1944) primary tables in all three modes (every third in-grid point) and writes
every member as `sample_XXX.npz`, their posterior mean as `sample_mean.npz`, and `ensemble_metadata.json`.
The meshes store $\tilde W/\mu_0$ with $\mu_0$ in Pa on vertices $(\ln\lambda_1, \ln\lambda_3)$. The MPM
solver reads them with `"hyper-model": "flow-generated-principal"`, through
`mpm_adapter_principal.FlowGeneratedMPMModelPrincipal`. The strict S3 average is now the default
(`--s3_symmetrize` is still accepted); `--no_s3_symmetrize` restores the old behaviour.

`select_best_treloar_mesh.py --ensemble_dir ens_G3 --output <out_dir>/best_mesh.npz --ranking <out_dir>/ranking.json`
copies the posterior-mean mesh used by the sphere refinement study and reports its stress error on the
conditioning and held-out points. It refuses to overwrite the tracked V&V fixture
`../artifacts/rubber_mpm_ensemble/best_mesh.npz` unless `--overwrite_fixture` is given.

### 4. Evaluate

Every reported flow number comes from the evaluation harness `experiment_v2.py`. Its suites are T
(Treloar's primary 1944 tables, interleaved 3-fold cross-validation per mode), S0 and S1 (130 synthetic laws
from the test pool) and V (65 validation laws, used for checkpoint selection and conformal calibration).
A smoke run checks the software only; its output goes to `<run_dir>/smoke` and must not be quoted.

```bash
CKPT=$(python canonical_model.py get checkpoint)
DB=$(python canonical_model.py get db)
POOLS=$(python canonical_model.py get pools)
python experiment_v2.py --phase all --output-root runs/harness_smoke --db-path "$DB" --data-dir "$POOLS" --checkpoint G3scratch27="$CKPT" --smoke --device cuda
python analyze_experiment_v2.py --run-dir runs/harness_smoke/smoke
```

Full runs go through [`../scripts/run_experiment_v2.sh`](../scripts/run_experiment_v2.sh) on Euler
(`generate` on a GPU, then `post`, `report` and `analyze` on CPUs). Its defaults are the canonical model's
database, pools and checkpoint, so the command below, run from the repository root on Euler, reruns the
canonical evaluation. The script's `REPO`, `PY` and `ROOT` default to the Euler layout
(`$HOME/MPM_integrated_solver`, its `flow_hyperelastic_v2/.venv` and `/raid/ws2414/experiments/$RUN_ID`);
set them for another machine.

```bash
RUN_ID=<id> GPU=0 bash flow_hyperelastic_v2/scripts/run_experiment_v2.sh all
```

The headline numbers in `CANONICAL_MODEL.json` are the cell with sampler
`base`, corrector `none` and evaluator `mesh_log`.

### 5. Train

The canonical recipe is a preset of the trainer. It fills in every trainer flag of arm `e_s2027` in
[`../scripts/run_graded_grid.sh`](../scripts/run_graded_grid.sh) except the paths and the run name
(8 channels, path penalties, $\mu_0$ augmentation, 5600 epochs, seed 2027, validation every 50 epochs);
explicit flags still win. `VandV/test_training_fixes.py` checks the preset against that script.

```bash
DBDIR=$(python canonical_model.py get db_dir)
POOLS=$(python canonical_model.py get pools)
torchrun --standalone --nproc_per_node=3 train_flow_remote.py --recipe canonical --data_dir "$DBDIR" --save_dir <new_save_dir> --validation-data-dir "$POOLS/validation"
```

- The canonical run used 3 A100 GPUs with 64 samples per rank (global batch 192; `CANONICAL_MODEL.json`
  `training_record`). The GPU count is set by `--nproc_per_node`.
- Without `--recipe` (default `legacy`) the trainer keeps its old defaults and trains the 4-channel
  energy-conditioned model.
- Random streams: torch is seeded with `--seed` plus the rank, the fixed validation draws seed only the CPU
  generator, and `DistributedSampler` shuffles with `--seed` (recorded as `rng_seeding`). The canonical run
  used the earlier scheme, which `--legacy-seeding` restores; `--recipe canonical` does not set it. GPU
  training is not bitwise reproducible under either scheme.
- The save directory must not hold an earlier run's records (`metrics.jsonl`, `run_manifest.json`, ...);
  `--allow-existing-save-dir` accepts it and moves an old `metrics.jsonl` aside instead of appending.
- Outputs: `checkpoint_best.pt` (lowest training loss), `checkpoint_best_val.pt`, `checkpoint_best_ep.pt`,
  `checkpoint_last.pt`, `checkpoint_validation_epoch<N>.pt`, `checkpoint_selected.pt` (the deployed one:
  lowest held-out equibiaxial $E_P$ among epochs within 1.02 × the best validation MSE),
  `run_manifest.json`, `metrics.jsonl` and `split_indices.json`.
- The log line reads `MaskedMSE | TotalLoss | UnmaskedMSE | LR`: `MaskedMSE` is the flow-matching MSE alone
  and `TotalLoss` includes the penalties (logs written before 2026-10 labelled the total as `MaskedMSE`;
  `../scripts/plot_training.py` reads both formats).
- `../scripts/run_remote_training.sh` is a generic multi-GPU launcher. It passes `--epochs`,
  `--batch_size` and `--num_workers` explicitly (defaults 500, 64, 16), and explicit flags override the
  recipe, so set `EPOCHS=5600 NUM_WORKERS=8` when you use it with `--recipe canonical`. Also use 3 GPUs
  (`CUDA_VISIBLE_DEVICES=<three ids>` or `NPROC_PER_NODE=3`) to keep the canonical global batch of 192: the
  script's default `CUDA_VISIBLE_DEVICES=0,1,2,4` starts 4 ranks, a global batch of 256.

The deterministic U-Net baseline is `train_nn_baseline.py` (recipe in
[`../scripts/run_nn_baseline_final.sh`](../scripts/run_nn_baseline_final.sh)).

### 6. Inspect a checkpoint

```bash
python inspect_checkpoint.py <checkpoint.pt>
```

It prints the epoch, losses, held-out $E_P$, parameter count, `norm_params`, `flow_config` and
`grid_config` as JSON.

## Module map

The **Cache** column marks the modules whose sha256 is part of the evaluation caches' identity:

- **G**: raw ensembles (`experiment_v2.GENERATION_MODULES`);
- **P**: post-processed scores (`experiment_v2.POST_MODULES`, or `representation_cv.POST_MODULES` for
  `treloar_data.py` and `representation_cv.py`).

Editing a G or P module makes the cached harness results read as stale, so the next harness run
regenerates them. `experiment_compare.code_fingerprint` (the 2026-09-24 study) hashes every `.py` file of
this directory.

### Model and sampler

| Module | Role | Cache |
|---|---|---|
| `flow_unet.py` | `SimpleUNet2D`: 2-D U-Net (64-128-256-512 channels, self-attention at 16 × 16 and 8 × 8, FiLM time conditioning); 4 or 8 input channels; 23,115,009 parameters with 8 channels | G |
| `flow_matching.py` | `FlowMatchingScheduler`: interpolant, time sampling, Euler / midpoint / CFG samplers, relaxed observation projection, optional smoothness deconvolution, endpoint readout and convexity projection | G |
| `flow_utils.py` | `add_bool_arg`, `normalize_W` / `denormalize_W`, `infer_representation`, `grid_signature`, `unpack_batch` | G |

### Data and conditioning

| Module | Role | Cache |
|---|---|---|
| `train_flow.py` | `HyperelasticDataset`, observation sampling, minibatch noise pairing, loading paths and the physics penalties shared by both trainers; its CLI is the legacy 4-channel trainer | |
| `stress_obs.py` | Builds the six stress channels from (mode, $\lambda$, $P/\mu_0$) observations; `table` and `continuous` observation modes (table mode looks the pixels up in a per-database table filled on first use) | G |
| `grid_coords.py` | Physical-coordinate to pixel maps that are exact on graded grids (fractional index) | P |
| `grid_identity.py` | Grid records and signatures of databases and checkpoints; `GridMismatchError` | |
| `grid_triangulation.py` | Deterministic triangulation of the grid (`grid_bs` default, `delaunay` legacy); `triangulate_cached` shares one read-only triangulation per point set | P |

### Physics and data

| Module | Role | Cache |
|---|---|---|
| `stress_formulas.py` | Loading-path kinematics and nominal-stress conventions (`path` canonical, `principal_diff` legacy); invariant/principal chain rules | G, P |
| `admissibility.py` | Admissibility filter: pairwise Baker–Ericksen inequalities, non-negativity, reference state, path monotonicity | P |
| `treloar_data.py` | Treloar (1944) primary tables (`TRELOAR_1944_FULL`) and their in-grid subsets; the old synthetic arrays only as `LEGACY_SYNTHETIC_*` | P |
| `experimental_data.py` | CSV reader, stress-to-energy conversion, $\mu_0$ estimate (neo-Hookean fit), observations for 4-channel models | G |

### Inference and export

| Module | Role | Cache |
|---|---|---|
| `generate_flow.py` | `load_checkpoint`, `generate_ensemble` (conditioning, grid check, sampling, admissibility views), `save_ensemble`; CLI for one CSV test | G |
| `generate_rubber_ensemble.py` | MPM mesh export of a Treloar-conditioned ensemble: strict S3 average, reference patch, schema v2, `symmetrize_s3` | P |
| `inference_corrector.py` | Optional post-sample correctors (`bilinear`, `mesh`, `mesh_ls`) and the bilinear path-stress evaluator | P |
| `mesh_output.py` | `ConstitutiveMeshModel`, mesh builders, `.ply` / `.vtk` / `.npz` writers, `load_mesh_npz` (units checks) | |
| `mesh_stress_operator.py` | Differentiable mesh query and stress operators (`MeshQueryOperator`, `MeshStressOperator`) used by the harness evaluator | P |
| `mpm_adapter_principal.py` | MPM material for $(\lambda_1,\lambda_3)$ meshes (`flow-generated-principal`): isochoric stretches, degenerate-pair blend, $J > 0$ check | |
| `mpm_adapter.py` | MPM material for invariant $(I_1, I_2)$ meshes (`flow-generated`, legacy path) | |
| `select_best_treloar_mesh.py` | Fixed benchmark mesh for the sphere refinement study (posterior mean by default) | |

### Training and provenance

| Module | Role | Cache |
|---|---|---|
| `train_flow_remote.py` | Production DDP/AMP trainer; `--recipe {legacy,canonical}`; validation, held-out $E_P$ and checkpoint selection | |
| `train_flow.py` | Legacy single-GPU 4-channel trainer (CLI); see above for its library role | |
| `train_nn_baseline.py` | Deterministic U-Net baseline (same backbone, $t = 0$, $x_t = 0$) with the flow trainer's split and selection rule | |
| `train_utils.py` | Stratified split, validation draws, RNG seeding scheme (`make_distributed_sampler`, `rng_seeding_record`), held-out path-stress metric, $\mu_0$ augmentation, `MetricsLogger` | |
| `run_manifest.py` | Environment and code provenance (`source_commit`, `code_sha256`), `atomic_torch_save`, fresh save-dir guard | |
| `measure_loss_magnitudes.py` | Loss-magnitude calibration of the penalties (`--norm-source {checkpoint,data}`) | |
| `inspect_checkpoint.py` | Prints a checkpoint's provenance without its tensors | |
| `canonical_model.py` | Reader of `../CANONICAL_MODEL.json`: `get`, `keys`, `verify`, `show` (standard library only) | |

### Evaluation

| Module | Role | Cache |
|---|---|---|
| `experiment_v2.py` | The evaluation harness: suites T, S0, S1, V and custom X; generate / post / report phases; NRMSE, CRPS, coverage, paired bootstraps | P |
| `treloar_cv.py` | Case design of the harness: cross-validation folds, noise, fold $\mu_0$, synthetic and custom cases | P |
| `analyze_experiment_v2.py` | Split-conformal calibration (fit on V) and plots of a harness run | |
| `representation_cv.py` | Rescoring of the legacy invariant checkpoints next to a principal-stretch reference under the harness protocol | P |
| `comparison_data.py` | Freezes the evaluation-only pools (validation and test laws) of a database | |
| `rebuild_comparison_pool.py` | Rebuilds a frozen pool on another grid from the same laws | |
| `experiment_compare.py` | The 2026-09-24 six-cell checkpoint × corrector study (superseded by `experiment_v2.py`) | P |
| `compare_nn_vs_flow.py` | `cv`: scores the U-Net baseline on a finished harness run's cases (manuscript protocol); without `cv`: the legacy in-sample comparison | |
| `validate_treloar.py` | Library: `compute_stress_predictions` (mesh evaluator) and smoothers. CLI: legacy Treloar check, now scored in the model's representation on held-out points (`--legacy_scoring` restores the old scoring) | |
| `verify_full.py` | Legacy reconstruction benchmark ($E_W$, $E_P$) for 4-channel invariant checkpoints only; refuses other checkpoints | |
| `benchmark_suite.py`, `benchmark_flow.py` | Legacy Phase-2 benchmarks B1–B6 and gates on invariant databases | |

### Subfolders and other files

| Path | Content |
|---|---|
| [`diag/`](diag/README.md) | Diagnostics run as modules (`python -m diag.<name>`): evaluator floors, grid maps, mode geometry, prior coverage, isotropy checks, CPU timings of the hot paths (`bench_perf`), and the 2026-09-14 audit reports |
| [`legacy/`](legacy/README.md) | Archived scripts kept for reproduction of the submitted version |
| `test_flow_smoke.py`, `test_pipeline.py`, `test_refactor_verification.py` | Package self-tests (see [Tests](#tests)) |
| `requirements.txt`, `requirements-euler.txt` | Minimum versions; the pinned Euler stack |

## Conventions that matter in practice

- **Grid identity.** Every checkpoint stores the grid it was trained on (`grid_config`: axes, mask hash,
  signature). `generate_flow` and the trainer's resume path compare it with the database they are given
  and raise `GridMismatchError` on a mismatch, unless `--allow_grid_change` is passed. The harness also
  refuses pools on another grid. The signature is the sha256 of the two axes, the mask and the
  representation name (`flow_utils.grid_signature`).
- **Representation.** The database arrays are named `I1_*` and `I2_*` for historical reasons; in a
  principal-stretch database they hold $\lambda_1$ and $\lambda_3$ (`representation = "principal_stretch"`).
- **Mesh files and units.** Schema v2 (the default of both exporters) stores $\tilde W/\mu_0$ with `mu0` and
  `mu0_units`. `generate_rubber_ensemble` writes $\mu_0$ in Pa and `generate_flow` in MPa; the MPM loader
  reads either through `mu0_units`. Legacy (schema v1) files hold the bare MPa numeral and need an explicit
  `--mu0_units` in the MPM drivers. An override that contradicts a v2 file's recorded units raises.
- **Triangulation.** `grid_bs` (default) fixes every cell diagonal; `delaunay` (qhull's round-off choice)
  reproduces the results made before 2026-09-25. Select it with `FLOW_MESH_TRIANGULATION=delaunay`, with
  `--mesh_triangulation delaunay` (for example in `generate_rubber_ensemble.py`) or with
  `--mesh-triangulation delaunay` (harness).
- **Shared triangulation.** `ConstitutiveMeshModel` and `MeshStressOperator` take their triangulation from
  `grid_triangulation.triangulate_cached`, a process-local LRU of 8 entries keyed on the resolved rule, the
  module constants and the sha256 of the points. Every model or operator on the same points shares one
  object, whose arrays are read-only: do not modify `cmm.tri` or `op.tri` in place (assigning a new object
  is fine). `clear_triangulation_cache()` empties the cache and `triangulation_cache_info()` reports hits,
  misses and size; `triangulate()` is never cached.
- **Provenance.** The trainers record the git commit through `run_manifest.source_commit`. Outside a git
  work tree it falls back to `$FLOW_SOURCE_COMMIT`, then `SNAPSHOT_COMMIT` and `SOURCE_COMMIT` at the
  repository root (`SOURCE_COMMIT` is filled in by `git archive`). They also record `code_sha256` of the
  training modules.

## Switches added by the 2026-10 audit

The defaults are the corrected behaviour. The last column gives the switch that restores the earlier
behaviour, where there is one. Rows marked (2) come from the second audit (2026-10-25). The full list, with
the MPM side, is in [`../RELEASE_NOTES.md`](../RELEASE_NOTES.md).

| Module | Change of default | Legacy switch |
|---|---|---|
| `train_flow_remote.py` | `--recipe` preset added (default `legacy`, unchanged) | `--recipe legacy` |
| `train_flow_remote.py` | A warm start that restores the optimizer now runs at `--lr` / `--weight_decay` | `--legacy-resume-optimizer-hparams` |
| `train_flow_remote.py`, `train_nn_baseline.py` (2) | The fixed validation draws seed only the CPU generator (they reseeded every CUDA generator, so rank 0's GPU stream followed `--val-seed`); `DistributedSampler` shuffles with `--seed` (it used 0). `--recipe canonical` does not imply the switch; following the canonical run's random stream needs it. GPU training is not bitwise reproducible in either scheme | `--legacy-seeding` |
| `generate_rubber_ensemble.py` | Strict S3 average on by default | `--no_s3_symmetrize` |
| `generate_flow.py` | `--seed` added (default: unseeded, unchanged); CSV columns detected by header or values | `--legacy_csv` (old CSV reader) |
| `experimental_data.py` (2) | A `#` line right before headerless CSV data is the header only when it is a column-name row (as many fields as the data, first field starting with strain, stretch, eps, lam, ε or λ, optionally after eng./nominal); the choice is printed | none needed (the old rule misread description lines); `--first_column` and `--legacy_csv` unchanged |
| `generate_flow.py` | v2 mesh files get the `grid_bs` faces of the whole grid (on G3 the old faces left 1869 of 3631 vertices uncovered) | none for v2 with the old faces; `--mesh_schema legacy` restores the pre-2026-09-25 schema-v1 files, including their faces |
| `stress_formulas.py` | Invariant-branch principal stress differences fixed (the cubic's roots are $\lambda^2$) | `principal_stress_differences(..., legacy_invariant=True)` |
| `select_best_treloar_mesh.py` | Points outside the mesh are NaN and not scored | `--out_of_hull nearest` |
| `validate_treloar.py` | CLI scores held-out points in the model's representation; strict JSON | `--legacy_scoring` |
| `benchmark_suite.py`, `benchmark_flow.py` | Out-of-hull points are NaN; empty sets give NaN, not 0 | `--legacy_out_of_hull`, `--legacy-out-of-hull` |
| `measure_loss_magnitudes.py` | Normalization taken from the checkpoint, with a grid check | `--norm-source data` |
| `diag/cache_metrics_fast`, `diag/audit_report`, `diag/before_after_report` | Caches scored against the old synthetic Treloar arrays are refused | `--allow_legacy_synthetic` |
| `diag/coverage_heldout` | `--split` is required; conditioning entries are not scored | `--legacy_random_subset`, `--score_conditioning_points` |
| `diag/coverage_heldout` (2) | Only table points whose ±0.005 stencil lies inside the grid axes are scored (on G3, 11 / 11 / 2 points are excluded) | `--score_beyond_grid` |

Behaviour changes without a switch, because the old behaviour was a crash or a wrong result: `--compile`
works; `--use-stress-obs` on a database without stress paths is refused; the isochoric MPM adapters raise
`FloatingPointError` for $\det F \le 0$ (`isochoric=False` selects the old non-isochoric kinematics, where
the check does not apply); `generate_rubber_ensemble` refuses invariant databases and
checkpoints; `verify_full` refuses 8-channel and principal-stretch checkpoints; benchmark B6 is now a genuine
three-term Ogden law (the old B6 was a Mooney–Rivlin law). Second audit: `compare_nn_vs_flow.stress_obs_channels`
builds the baseline's channels with `generate_flow._nominal_targets` (Cauchy input converted, repeated tests of
a mode kept; nominal one-test-per-mode input bitwise unchanged), and `--recipe canonical` warns when the global
batch is not 192. The performance changes of the second audit (`mesh_output`, `grid_triangulation`,
`mpm_adapter_principal`, `stress_obs`, `flow_unet`) give bitwise-identical output and need no switch.

## Tests

The package self-tests run from this directory. With no database argument they use the tracked invariant
database `../../mesh_based_elasticity/hyperelastic_db.npz`. Tests that need a missing database, or
torch 1.9 or newer for the U-Net, are skipped.

```bash
python test_flow_smoke.py
python test_pipeline.py --no-plot
python test_refactor_verification.py
```

`test_refactor_verification.py` checks that the samplers and helpers are deterministic within one process;
it compares no stored reference values. `test_pipeline.py` writes to a new temporary directory unless
`--out_dir` is given.

All three also run in the repository's V&V suite through `VandV/test_package_scripts.py`, which
`python VandV/run_all.py` (from the repository root) picks up together with the module tests of this
package (for example `test_training_fixes`, `test_inference_fixes`, `test_eval_fixes`, `test_audit2_fixes`,
`test_perf_mesh_equivalence`, `test_perf_sampling_equivalence`, `test_s3_strict`, `test_experiment_v2`,
`test_grid_identity` and `test_canonical_model`).
