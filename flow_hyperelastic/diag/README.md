# `diag/`: diagnostics of the flow-matching pipeline

Run each tool as a module from `flow_hyperelastic_v2/flow_hyperelastic/`, for example
`python -m diag.grid_map_check --out grid_map.json`. `--help` lists the options of each tool.

**Live** tools are used by the manuscript scripts (`manuscript/figures_src/compute_canonical_stats.py`,
`manuscript/generated/figtab/inputs/run_all_cpu.sh`, `manuscript/review/sym_check.py`) or by the V&V tests on
the current grids. **Archived** tools serve the 2026-09-14 audit and its Fig-7 sampler caches. They are kept
working and tested (`VandV/test_eval_fixes.py`), but no value in `manuscript/generated/registry.json` comes
from them. The **timing** tool `bench_perf.py` measures the code paths that the second audit (2026-10-25)
made faster; it writes only the optional `--json` file, and no test or manuscript script calls it.

| File | Status | What it does |
|---|---|---|
| `evaluator_floor.py` | live | Error of each stress evaluator on exact laws (neo-Hookean, Ogden 1972 Treloar fit, Gent) placed on the grid: the floor below which no model can score. |
| `grid_map_check.py` | live | Compares the fractional-index and the legacy affine physical-to-pixel maps on uniform and graded grids (floors, path lookups). |
| `mode_geometry.py` | live | Geometry of the three loading paths in $(I_1, I_2)$ and $(\lambda_1, \lambda_3)$: degeneracy, stencil availability, separation. |
| `prior_coverage.py` | live | Percentile of a measured material's $P/\mu_0$ within the database prior, for given $\mu_0$ estimates. |
| `r_eq.py` | live | Isotropy leak on the equibiaxial ray, mean $\lvert\partial\tilde W/\partial\lambda_1\rvert$ at $(\lambda, \lambda^{-2})$, for a cache, a database or a self-test. |
| `symmetry_check.py` | live | Spread of $\tilde W$ over the six permuted images of each node (cache, database or analytic laws). |
| `bench_perf.py` | timing | CPU timings (median of repeats) of the hot paths on the G3 grid: `build_structured_mesh`, `ConstitutiveMeshModel` construction with an empty and a filled triangulation cache, `compute_stress_predictions`, the principal adapter's `cauchy_stress_batch`, the training observation batch and, with `--checkpoint` (and `--db`), the U-Net forward and a short sampler run. `--json` writes the timings. It uses only functions that predate the 2026-10-25 performance changes, so it also times an older checkout. |
| `coverage_heldout.py` | archived | Held-out coverage of the conditional flow on a database's own path tables. `--split` is now required, and conditioning entries are not scored (`--legacy_random_subset`, `--score_conditioning_points` restore the old run). Since 2026-10-25 only table points whose ±0.005 central-difference stencil lies inside the grid axes are scored, because the border-clamped evaluator returns $\partial W/\partial\lambda_1 = 0$ beyond them (on G3, 11 uniaxial, 11 pure-shear and 2 equibiaxial points are excluded); `--score_beyond_grid` restores the old scoring, and the output records the excluded points. |
| `cache_metrics_fast.py` | archived | Metrics read directly from the stored curves of Fig-7 caches. It identifies the Treloar arrays a cache was scored against and refuses the old synthetic ones unless `--allow_legacy_synthetic` is given. |
| `audit_report.py` | archived | Before/after report of the 2026-09-14 audit from the cache metrics and MPM summaries (same truth-source check and switch). |
| `before_after_report.py` | archived | Before/after table with the Phase-4 acceptance criteria and a bootstrap CI (same truth-source check and switch). |
| `manifest.py` | archived | sha256 manifest of local files, optionally compared with a checksum list from Euler. |

The importance-reweighting diagnostic `reweight_ensemble.py` moved to [`../legacy/diag/`](../legacy/README.md).
