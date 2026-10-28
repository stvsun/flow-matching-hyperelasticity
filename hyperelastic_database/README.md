# Training-database curation (`hyperelastic_database/`)

This folder holds the code that builds the Treloar-centred training databases of the flow model, and the
axis files that define the graded grid G3. The databases themselves are not in the repository:

- The canonical database (2600 surfaces on G3) belongs to the canonical model bundle. Its path is
  `python ../flow_hyperelastic/canonical_model.py get db`; outside Euler it comes with the private Hugging
  Face release (see [`../README.md`](../README.md)).
- The older generic invariant database (`mesh_based_elasticity/`, metadata version 2.0, 3197 surfaces of 8
  families on $`(I_1, I_2)`$), which the V&V tests and the package self-tests use, is tracked in
  [`../../mesh_based_elasticity/`](../../mesh_based_elasticity/README.md).

- [Files](#files)
- [What a database holds](#what-a-database-holds)
- [Re-curate the canonical G3 database](#re-curate-the-canonical-g3-database)
- [Prior sampling and acceptance filters](#prior-sampling-and-acceptance-filters)
- [Stress tables and their caps](#stress-tables-and-their-caps)
- [The grid G3](#the-grid-g3)
- [Checking tools](#checking-tools)
- [The invariant Treloar database](#the-invariant-treloar-database)
- [Tests](#tests)

## Files

| File | Role |
|---|---|
| `curate_treloar_principal_db.py` | Builds a $(\lambda_1, \lambda_3)$ database: the canonical G3 database, and the grids G0 and G1 of earlier runs. |
| `stress_paths.py` | Loading-path kinematics, the stress-table caps (`PATH_CONFIGS`), the grid-reach caps (`grid_path_lam_max`, `'auto'`) and the evaluation of the tables. |
| `grid_axes/` | `G3_X14_lambda1.npy` and `G3_X14_lambda3.npy` (the axes of G3, float64, 64 nodes each; these arrays are the definition of the grid) and `G3_X14.json` (how they were built, their sha256). |
| `check_treloar_coverage.py` | Do Treloar's points lie on admissible nodes of a database grid? |
| `compare_db_variants.py` | Key-by-key comparison of two `hyperelastic_db.npz` files, plus a grid-signature line. |
| `curate_treloar_db.py` | Builds the invariant $(I_1, I_2)$ Treloar database. It also defines the family classes that the principal script imports. |
| `test_stress_paths.py` | Tests of the stress tables (see [Tests](#tests)). |
| `metadata.json` | A byte-identical copy of `../../mesh_based_elasticity/metadata.json` (the generic invariant database). It is not the metadata of any database built here, and no script in the repository reads this copy. |

## What a database holds

For an incompressible material, $\lambda_2 = 1/(\lambda_1\lambda_3)$ and the strain energy reduces to
$\tilde W(\lambda_1,\lambda_3) = W(\lambda_1, 1/(\lambda_1\lambda_3), \lambda_3)$. Each law is normalized by
its small-strain shear modulus

$$\mu_0 = 2\left(\frac{\partial W}{\partial I_1} + \frac{\partial W}{\partial I_2}\right)\bigg|_{I_1 = I_2 = 3}.$$

A grid node is admissible when all three principal stretches lie in the bounds,
$\lambda_{\min} \le \lambda_k \le \lambda_{\max}$ for $k = 1, 2, 3$ (`--lam_bound_min`, `--lam_bound_max`).

`curate_treloar_principal_db.py` writes into `--output_dir`:

- `hyperelastic_db.npz`
  - `W_normalized`: $\tilde W/\mu_0$ on the admissible nodes, one row per law;
  - `mu0` (MPa) and `model_family`;
  - the grid: `I1_grid`, `I2_grid`, `I1_2d`, `I2_2d`, `I1_flat`, `I2_flat` and `admissibility_mask`. The names
    are historical: in this database the `I1_*` arrays hold $\lambda_1$ and the `I2_*` arrays hold
    $\lambda_3$ (`representation = "principal_stretch"`);
  - the stress tables `{uniaxial,pure_shear,equibiaxial}_P_normalized` ($P/\mu_0$, 48 points per law) with
    their stretches `*_path_lams`, and the caps in force (`path_configs_json`).
- `metadata.json`: the full command line, family counts, rejection counts, the caps, the axes, the grid
  signature, the git commit and the library versions.
- `W_train.npy`, `mu0_train.npy`, `family_train.npy`, `grid_I1.npy`, `grid_I2.npy`: copies of the arrays
  above, float32 except `family_train.npy` (integer family ids). The training code reads only
  `hyperelastic_db.npz` and `metadata.json`.

## Re-curate the canonical G3 database

The canonical database was built on Euler (numpy 1.24.4, scipy 1.10.1). Its command is recorded in
`../CANONICAL_MODEL.json` (`database.curation_command`). Written with the repository's axis files:

```bash
cd flow_hyperelastic_v2/hyperelastic_database
python curate_treloar_principal_db.py --output_dir <out_dir> --n_per_model 200 --N 64 --lock_oversample 1 --seed 2026 --axis_l1_file grid_axes/G3_X14_lambda1.npy --axis_l3_file grid_axes/G3_X14_lambda3.npy --lam_bound_min 0.09 --lam_bound_max 5.25 --eq_lam_max auto
```

The recorded command also passed `--dump_rejections <file>`, which only writes a log of rejected draws.
Sampling needs SciPy 1.7 or newer (`scipy.stats.qmc.LatinHypercube`).

Expected result (`../CANONICAL_MODEL.json`, sections `database` and `grid`):

| Quantity | Value |
|---|---|
| Rows | 2600: 13 families × 200, no rejection in any category |
| Admissible nodes | 3631 of 4096 |
| Grid signature | `49477989276e2c865f398b47f25f222a571e799884bde8cc8580810d40513fb8` |
| `hyperelastic_db.npz` sha256 | `22af1d2062c46e406918e27be90cbcbf29dc7255861585c10593df3760e3a534` |
| Stress-table caps | uniaxial 6.5, pure shear 6.5, equibiaxial 3.333 (`auto`) |

Compare a new build with the canonical file key by key. `--allow-keys ''` requires every key to match
(by default the six stress-table keys and `path_configs_json` are allowed to differ):

```bash
python compare_db_variants.py --ref "$(python ../flow_hyperelastic/canonical_model.py get db)" --new <out_dir>/hyperelastic_db.npz --allow-keys '' --report compare_G3.json
```

The script's docstring notes that the 48-point tables of the log-based families (Gent, Pucci–Saccomandi,
Gent–Thomas) can differ in the last bits between machines, because the central differences amplify a
one-ulp change of `np.log`. `--rtol` / `--atol` accept such differences as `CLOSE`; inspect the reported
deltas before relying on that.

Other recipes:

- The wide-admit database of the submitted model (grid G0, uniform, $[0.5, 5] \times [0.1, 2]$) is built by
  `--spacing linear --lam1_min 0.5 --lam1_max 5.0 --lam3_min 0.1 --lam3_max 2.0 --lam_bound_min 0.10 --lam_bound_max 5.0`
  with the same `--n_per_model 200 --N 64 --lock_oversample 1 --seed 2026`
  (docstring of `curate_treloar_principal_db.py`).
- The graded grids G1 and G2 are in [`../scripts/README_graded_grid.md`](../scripts/README_graded_grid.md).

## Prior sampling and acceptance filters

The 13 families are Neo-Hookean, Yeoh, Gent, Arruda–Boyce, Pucci–Saccomandi, Mooney–Rivlin, Gent–Thomas,
Carroll, Isihara, Haines–Wilson, Hart-Smith, Alexander and Lopez-Pamies (family ids 0 to 12, in this order).

- **Sampling.** Each family draws `--n_per_model` parameter sets by Latin hypercube sampling (seed
  `--seed` + 100 × family id). Each parameter is perturbed around a centre $c$ taken from published fits to
  Treloar's rubber, by ±30 % for most parameters (log-uniform on $[c/1.3,\ 1.3c]$ or uniform on
  $[0.7c,\ 1.3c]$); Yeoh's $C_2$ is uniform within ±50 %, and Lopez-Pamies' exponents $m_1$, $m_2$ within
  ±20 %. `--lock_oversample` multiplies the draws of the three locking families (Gent, Arruda–Boyce,
  Pucci–Saccomandi); the default 1 keeps 200 per family.
- **Repeated surfaces.** Haines–Wilson's $C_{11}$ and $C_{02}$ have the centre 0, so a relative perturbation
  leaves them exactly 0, and its other three parameters use Isihara's centres and ranges. Every default
  Haines–Wilson draw is therefore an Isihara law under another family label. Likewise the 200 normalized
  Neo-Hookean rows are one surface up to round-off, $W/\mu_0 = (I_1 - 3)/2$. The opt-in `--dedup` (below)
  drops the Isihara-form Haines–Wilson draws and limits repeated surfaces; the canonical database keeps them
  all.
- **Filters**, in the order the script applies them:
  1. $\mu_0$ finite and positive;
  2. $\lvert W(3,3)\rvert \le 10^{-6}\mu_0$;
  3. uniaxial nominal stress monotone on 50 stretches in $[1.001, 5]$: beyond $\lambda = 1.1$, a drop of more
     than 1 % from the previous value rejects the law;
  4. $W$ finite on every admissible node;
  5. $W \ge -10^{-10}\mu_0$;
  6. $\max W/\mu_0 \le$ `--w_max_over_mu0` (default $10^{30}$, i.e. off);
  7. finite stress tables.
- **Opt-in options** (all off by default; the default database is byte-identical without them):
  `--strict_stability` (every stored table non-decreasing), `--extra_families ogden3_generic` (a three-term
  Ogden family), `--dedup`. They are documented in the script's docstring and in
  [`../CHANGES_20260925.md`](../CHANGES_20260925.md).

## Stress tables and their caps

The tables give the nominal stress $P/\mu_0$ at 48 stretches per mode. They are computed from each law's
closed-form $W(I_1, I_2)$ with the chain rule (`stress_paths.compute_stress_paths`), not read from the stored
grid:

$$P_{\mathrm{uni}} = 2(\lambda - \lambda^{-2})\Bigl(W_{,1} + \tfrac{1}{\lambda}W_{,2}\Bigr),\quad
P_{\mathrm{ps}} = 2(\lambda - \lambda^{-3})\bigl(W_{,1} + W_{,2}\bigr),\quad
P_{\mathrm{eq}} = 2(\lambda - \lambda^{-5})\bigl(W_{,1} + \lambda^{2}W_{,2}\bigr),$$

with $W_{,a} = \partial W/\partial I_a$. No family class overrides the base-class derivatives, so
$W_{,1}$ and $W_{,2}$ are central differences of the closed-form $W$ with step $h = 10^{-7}$
(`curate_treloar_db.HyperelasticModel`). Ogden laws (opt-in only) are differentiated in principal stretches.

**Caps.** `PATH_CONFIGS` in `stress_paths.py` sets the table ranges: $\lambda \in [1, 6.5]$ for uniaxial
tension and pure shear, $[1, 3.0]$ for equibiaxial tension, 48 points each. `--uni_lam_max`, `--ps_lam_max`
and `--eq_lam_max` override a cap with a number or `auto`. `auto` is the largest stretch up to which the path
stays inside the grid (`stress_paths.grid_path_lam_max`), capped for uniaxial tension and pure shear at the
base value. On G3 the equibiaxial reach is $0.09^{-1/2} = 3.333$, because $\lambda_3 = \lambda^{-2}$ reaches
the bound 0.09 there. `PATH_CONFIGS_EQ22` keeps the caps 4.8 / 4.8 / 2.2 of the pre-2026-09-14 tree for tests
and re-curation.

**Table entries beyond the grid (documented, not changed).** The canonical database keeps the fixed caps
6.5 / 6.5 for uniaxial tension and pure shear. On G3 the $\lambda_1$ axis ends at 5.25, so 11 of the 48
uniaxial entries and 11 of the 48 pure-shear entries lie beyond the grid ($\lambda_1 = \lambda > 5.25$; the
other two stretches stay inside). The tables themselves are exact values of each law. In training with
`--obs_lambda_mode table`, the setting of the canonical recipe, an observation drawn from one of these
entries is snapped to the nearest admissible node, which lies on the $\lambda_1 = 5.25$ boundary column.
Since the 2026-10 audit, `curate_treloar_principal_db.py` prints a warning for every fixed cap beyond the
grid's reach (`path_cap_warnings`; on G3 it reports 11/48 for both modes). The canonical database is pinned
and unchanged. For a new database, `--uni_lam_max auto --ps_lam_max auto` caps both tables at the grid's
reach (5.25 on G3); in training, `--obs_lambda_mode continuous` draws stretches inside the grid instead.

## The grid G3

G3 is the 64 × 64 graded grid of the canonical model (`grid_axes/G3_X14.json`, `../CANONICAL_MODEL.json`
`grid.spec`):

- $\lambda_1 \in [0.5, 5.25]$, $\lambda_3 \in [0.09, 2]$, admissibility bounds $[0.09, 5.25]$, 3631 of 4096
  nodes admissible.
- Near the reference state both axes belong to one logarithmic lattice $\lambda = \exp(k\delta)$ with
  $\delta = \ln 2/14$: $k = -14, \dots, 11$ on $\lambda_1$ and $k = -24, \dots, 14$ on $\lambda_3$. The
  stretch $\lambda = 1$ is node 14 of the $\lambda_1$ axis and node 49 of the $\lambda_3$ axis.
- Beyond the lattice, $\lambda_1$ continues to 5.25 with a graded tail, and $\lambda_3$ runs down to 0.09 with
  nearly logarithmic intervals.
- sha256 of the files: `G3_X14_lambda1.npy` `43565f90854d0451fac602239d217a0335a9e903c0cf530149376c37e090d090`,
  `G3_X14_lambda3.npy` `3bd4c28bbd315ed33ba0815f3e77e8d1b387601577865fe8d42d1ddee812ed82`.

`--axis_l1_file` / `--axis_l3_file` read the axes exactly as stored. An explicit `--lam1_min` ... `--lam3_max`
that disagrees with a file axis is an error. The grid signature (`flow_utils.grid_signature`: sha256 of the
two float64 axes, the mask and the representation name) is written to `metadata.json`. The trainer, the
sampler and the harness compare it with the checkpoint's.

## Checking tools

```bash
python check_treloar_coverage.py <db_dir> --point-set primary --json coverage.json
```

`check_treloar_coverage.py` maps every Treloar point onto the grid, (λ, λ^-1/2), (λ, 1/λ) and (λ, λ^-2), and
counts the points that land on admissible nodes. `--point-set` chooses `primary` (Treloar's 1944 tables, the
default), `full` or `legacy_synthetic`. The default `--criterion in_grid` also requires the point to lie inside
the axes and reports snapped out-of-grid points as aliased; `nearest_pixel` is the old criterion. Exit
status: 0 all points admissible, 1 some not, 2 usage or schema error.

```bash
python compare_db_variants.py --ref <a>/hyperelastic_db.npz --new <b>/hyperelastic_db.npz --report compare.json
```

`compare_db_variants.py` exits with 0 when every key outside `--allow-keys` is identical, 1 when one differs,
and 2 on a usage error.

## The invariant Treloar database

```bash
python curate_treloar_db.py --output_dir ./treloar_database --n_per_model 200 --N 64 --I_max 25.0 --seed 2026
```

This builds the Treloar database on an $(I_1, I_2)$ grid. It has 16 families: the 13 above plus Ogden-1,
Ogden-2 and Ogden-3. `--ogden_convention stretch` (default) evaluates the Ogden laws correctly, so the Ogden
draws now pass the filter and the database has 3200 rows. Before 2026-09-25 every Ogden draw was rejected;
`--ogden_convention legacy` reproduces that database and its `metadata.json` byte for byte
([`../CHANGES_20260925.md`](../CHANGES_20260925.md)). The legacy invariant checkpoints are rescored under
the current harness protocol by `../flow_hyperelastic/representation_cv.py`.

The generic invariant database (metadata version 2.0, 3197 surfaces of 8 families) and its generator (`curate_hyperelastic_db_v2.py --output_dir ... --overwrite`,
`visualize_db.py --db_dir ... --out_dir ...`) live in [`../../mesh_based_elasticity/`](../../mesh_based_elasticity/README.md).
The copies that used to sit in this folder were removed by the reorganization (commit `5cc3555`).

## Tests

```bash
python test_stress_paths.py
```

It checks the caps of both cap sets, the `auto` caps and the override helper, $W = 0$ and $P = 0$ at
$\lambda = 1$ for the reference laws, the chain-rule tables against a finite difference of $W$ along the path,
monotone tables, the Ogden interface and the range of $P/\mu_0$. Both sides of the table check are finite
differences of the same $W$, so that test verifies the chain-rule factors, not an analytic derivative.

The V&V suite runs the same tests through `VandV/test_db_stress_paths.py` (`python VandV/run_all.py` from the
repository root). Curation itself is covered by `VandV/test_ogden_filter.py`, `VandV/test_grid_axis_files.py`,
`VandV/test_grid_identity.py` and `VandV/test_canonical_model.py` (cap warnings on G3); the curation smoke
tests need SciPy 1.7 or newer.
