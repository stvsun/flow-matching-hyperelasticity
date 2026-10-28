# Evaluation harness v2

Status: complete.

Protocol: T = Treloar (1944) primary in-grid tables (points inside the database grid), interleaved 3-fold CV per mode (fold k conditions on index % 3 != k, scores index % 3 == k with lambda >= 1.10; the lambda = 1 anchor never conditions or scores), mu0 per fold from its conditioning points. S0 = Codex's fresh test laws in Codex's protocol (analytic mu0, noise-free). S1 = the same laws at the Treloar positions with the T folds, 2 % multiplicative noise on the conditioning stresses and estimated mu0. V = validation laws with the S1 design (selection only).

Every cell: strict S3, no smoothing, 50 midpoint steps; samplers base; correctors none, bilinear, mesh_ls. NRMSE = 100 RMSE / range with ONE range per case and mode (true stress over all scorable points), errors pooled over folds; synthetic suites average per-law values. Primary evaluator: log-mesh operator; secondary: bilinear central differences on the same points.

Baselines: Ogden basis fit (analytic space, plain weights, ridge 0.001); neo-Hookean at the conditioning-estimated modulus. Effects report a CI only with >= 5 resampling units (scored points for T, family clusters otherwise); fewer units give the delta alone (`n/a` CI).

## T: Treloar 1944 (primary in-grid, 3-fold CV)

| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |
|---|---:|---:|---:|---|---|---|---|---|---:|
| ArgonV2 base/bilinear | 1.70 | 1.24 | 2.73 | 1.52/1.14/2.70 | 2.92/2.01/2.89 | 0.18/0.47/0.33 | 1.31/0.86/1.98 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/mesh_ls | 1.43 | 0.93 | 2.15 | 1.21/0.79/2.05 | 2.81/1.88/2.81 | 0.30/0.58/0.44 | 1.00/0.55/1.35 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/none | 1.67 | 1.11 | 2.75 | 1.48/0.99/2.73 | 2.92/2.01/2.89 | 0.18/0.47/0.33 | 1.26/0.75/2.00 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 19.07 | 14.83 | 3.21 | 17.42/14.80/3.40 | 31.07/15.16/0.52 | n/a/n/a/n/a | 15.55/12.07/2.11 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.95 | 0.86 | 3.71 | 0.92/0.77/1.58 | 1.22/1.54/10.19 | n/a/n/a/n/a | 0.78/0.67/2.21 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 1.63/1.24/3.21; ArgonV2 base/mesh_ls 1.46/1.55/2.94; ArgonV2 base/none 1.63/1.36/3.17; baseline nh 18.70/14.80/4.13; baseline ogden6 0.75/1.19/3.55

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; scored points):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +17.40 [+11.16, +22.16]* | +13.72 [+9.11, +17.62]* | +0.46 [-1.62, +1.95] |
| baseline ogden6 | ArgonV2 base/none | -0.72 [-1.18, -0.26]* | -0.25 [-0.66, +0.24] | +0.96 [-1.59, +3.49] |
| ArgonV2 base/bilinear | ArgonV2 base/none | +0.03 [-0.04, +0.15] | +0.13 [+0.02, +0.31]* | -0.03 [-0.09, +0.03] |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | -0.24 [-0.49, -0.03]* | -0.18 [-0.65, +0.26] | -0.60 [-1.17, -0.25]* |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## S0: synthetic test laws, Codex protocol

| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |
|---|---:|---:|---:|---|---|---|---|---|---:|
| ArgonV2 base/bilinear | 0.68 | 0.57 | 0.66 | 0.68/0.57/0.66 | n/a/n/a/n/a | 0.87/0.88/0.92 | 0.42/0.36/0.38 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/mesh_ls | 0.34 | 0.19 | 0.25 | 0.34/0.19/0.25 | n/a/n/a/n/a | 0.87/0.92/0.92 | 0.21/0.12/0.14 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/none | 0.64 | 0.54 | 0.51 | 0.64/0.54/0.51 | n/a/n/a/n/a | 0.89/0.91/0.96 | 0.40/0.33/0.32 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 19.14 | 10.15 | 7.59 | 19.14/10.15/7.59 | n/a/n/a/n/a | n/a/n/a/n/a | 15.68/7.78/6.06 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.25 | 0.20 | 0.28 | 0.25/0.20/0.28 | n/a/n/a/n/a | n/a/n/a/n/a | 0.23/0.17/0.26 | 0.0000/0.0000 | 0.0000 |
| exact surface (evaluator floor) | 0.05 | 0.06 | 0.16 | 0.05/0.06/0.16 | n/a/n/a/n/a | n/a/n/a/n/a | 0.04/0.06/0.15 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 1.37/1.66/2.08; ArgonV2 base/mesh_ls 1.11/1.43/2.34; ArgonV2 base/none 1.27/1.53/2.39; baseline nh 19.33/10.69/8.70; baseline ogden6 0.90/1.36/2.39; exact surface (evaluator floor) 0.82/1.32/2.35

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; laws resampled by family):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +18.49 [+2.68, +45.26]* | +9.61 [+1.77, +20.82]* | +7.08 [+2.65, +13.24]* |
| baseline ogden6 | ArgonV2 base/none | -0.39 [-0.46, -0.33]* | -0.35 [-0.42, -0.27]* | -0.23 [-0.34, -0.09]* |
| ArgonV2 base/bilinear | ArgonV2 base/none | +0.04 [+0.03, +0.04]* | +0.03 [+0.03, +0.04]* | +0.14 [+0.12, +0.18]* |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | -0.30 [-0.47, -0.20]* | -0.35 [-0.45, -0.28]* | -0.26 [-0.33, -0.19]* |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## S1: synthetic test laws at Treloar positions, noisy, estimated mu0

| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |
|---|---:|---:|---:|---|---|---|---|---|---:|
| ArgonV2 base/bilinear | 0.53 | 0.64 | 0.87 | 0.43/0.55/0.61 | 0.94/1.09/1.69 | 0.94/0.85/0.74 | 0.28/0.35/0.46 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/mesh_ls | 0.62 | 0.67 | 0.82 | 0.54/0.57/0.56 | 0.92/1.09/1.67 | 0.73/0.68/0.73 | 0.37/0.36/0.41 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/none | 0.55 | 0.63 | 0.85 | 0.46/0.53/0.59 | 0.94/1.09/1.69 | 0.85/0.87/0.79 | 0.31/0.33/0.44 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 16.73 | 13.37 | 7.46 | 12.82/11.32/4.46 | 36.75/26.69/17.65 | n/a/n/a/n/a | 11.73/9.25/4.58 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.79 | 0.84 | 2.25 | 0.61/0.65/0.90 | 1.53/1.68/5.91 | n/a/n/a/n/a | 0.57/0.55/1.22 | 0.0000/0.0000 | 0.0000 |
| exact surface (evaluator floor) | 0.04 | 0.04 | 0.12 | 0.04/0.04/0.11 | 0.05/0.03/0.14 | n/a/n/a/n/a | 0.03/0.04/0.11 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 0.82/1.23/2.22; ArgonV2 base/mesh_ls 0.82/1.20/1.97; ArgonV2 base/none 0.82/1.18/2.05; baseline nh 16.75/13.54/7.63; baseline ogden6 1.09/1.14/3.05; exact surface (evaluator floor) 0.83/0.78/1.81

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; laws resampled by family):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +16.18 [+2.73, +38.59]* | +12.74 [+3.11, +25.75]* | +6.61 [+2.58, +12.16]* |
| baseline ogden6 | ArgonV2 base/none | +0.24 [+0.14, +0.37]* | +0.21 [+0.13, +0.28]* | +1.40 [+1.07, +1.84]* |
| ArgonV2 base/bilinear | ArgonV2 base/none | -0.02 [-0.03, -0.01]* | +0.01 [+0.01, +0.02]* | +0.02 [+0.01, +0.02]* |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | +0.06 [+0.04, +0.08]* | +0.04 [+0.01, +0.07]* | -0.03 [-0.06, -0.01]* |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## V: validation laws (hyper-parameter selection only; not a test result)

| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |
|---|---:|---:|---:|---|---|---|---|---|---:|
| ArgonV2 base/bilinear | 0.54 | 0.64 | 0.89 | 0.44/0.54/0.63 | 0.93/1.04/1.70 | 0.93/0.84/0.74 | 0.29/0.35/0.47 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/mesh_ls | 0.63 | 0.67 | 0.84 | 0.55/0.57/0.57 | 0.95/1.04/1.71 | 0.72/0.67/0.70 | 0.38/0.36/0.43 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/none | 0.56 | 0.63 | 0.87 | 0.47/0.53/0.60 | 0.93/1.04/1.70 | 0.85/0.87/0.78 | 0.32/0.33/0.45 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 20.98 | 14.92 | 7.50 | 16.29/12.68/4.53 | 45.65/29.60/17.70 | n/a/n/a/n/a | 14.90/10.37/4.63 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.82 | 0.84 | 1.93 | 0.63/0.68/0.86 | 1.64/1.53/4.96 | n/a/n/a/n/a | 0.59/0.58/1.10 | 0.0000/0.0000 | 0.0000 |
| exact surface (evaluator floor) | 0.04 | 0.04 | 0.12 | 0.04/0.04/0.11 | 0.05/0.03/0.14 | n/a/n/a/n/a | 0.03/0.04/0.11 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 0.83/1.26/2.29; ArgonV2 base/mesh_ls 0.85/1.25/2.03; ArgonV2 base/none 0.83/1.21/2.12; baseline nh 20.96/15.07/7.65; baseline ogden6 1.16/1.19/2.88; exact surface (evaluator floor) 0.87/0.80/1.81

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; laws resampled by family):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +20.42 [+2.89, +52.29]* | +14.29 [+3.44, +29.72]* | +6.63 [+2.67, +12.23]* |
| baseline ogden6 | ArgonV2 base/none | +0.26 [+0.08, +0.51]* | +0.22 [+0.12, +0.32]* | +1.06 [+0.83, +1.31]* |
| ArgonV2 base/bilinear | ArgonV2 base/none | -0.03 [-0.05, -0.01]* | +0.01 [+0.01, +0.02]* | +0.02 [+0.01, +0.02]* |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | +0.07 [+0.03, +0.11]* | +0.04 [+0.00, +0.07]* | -0.02 [-0.06, +0.01] |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## Provenance

Checkpoints: ArgonV2 (sha256 2336e6dd0812)
Database sha256 22af1d2062c4; code hashes, pool hashes and all options are in manifest.json (every invocation: manifests/). Per-case metrics: per_case.csv / results.json; per-point summaries: points.npz; effects with CIs for every metric and evaluator: effects.csv.

Raw ensembles behind the records, by checkpoint and generation environment: ArgonV2: device=cuda torch=2.4.1+cu121 host=EULER-Civil x724
