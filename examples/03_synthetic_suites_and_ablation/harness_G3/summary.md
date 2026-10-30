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
| ArgonV2Cont base/bilinear | 1.69 | 1.26 | 2.89 | 1.48/1.09/2.74 | 3.11/2.43/3.87 | 0.15/0.42/0.22 | 1.30/0.87/2.03 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/mesh_ls | 1.43 | 1.00 | 2.42 | 1.16/0.77/2.17 | 3.03/2.32/3.85 | 0.27/0.58/0.33 | 0.98/0.57/1.42 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/none | 1.67 | 1.15 | 2.91 | 1.45/0.95/2.77 | 3.11/2.43/3.87 | 0.15/0.42/0.22 | 1.26/0.76/2.05 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/bilinear | 1.61 | 1.25 | 2.99 | 1.45/1.15/2.89 | 2.73/2.07/3.64 | 0.09/0.44/0.22 | 1.29/0.89/2.26 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/mesh_ls | 1.32 | 0.94 | 2.38 | 1.10/0.77/2.20 | 2.68/2.01/3.54 | 0.09/0.47/0.33 | 0.95/0.57/1.52 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/none | 1.58 | 1.13 | 3.01 | 1.41/1.00/2.92 | 2.73/2.06/3.64 | 0.09/0.44/0.22 | 1.25/0.79/2.28 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 19.07 | 14.83 | 3.21 | 17.42/14.80/3.40 | 31.07/15.16/0.52 | n/a/n/a/n/a | 15.55/12.07/2.11 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.95 | 0.86 | 3.71 | 0.92/0.77/1.58 | 1.22/1.54/10.19 | n/a/n/a/n/a | 0.78/0.67/2.21 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 1.63/1.24/3.21; ArgonV2 base/mesh_ls 1.46/1.55/2.94; ArgonV2 base/none 1.63/1.36/3.17; ArgonV2Cont base/bilinear 1.64/1.29/3.48; ArgonV2Cont base/mesh_ls 1.50/1.59/3.25; ArgonV2Cont base/none 1.64/1.40/3.42; ArgonV2FT base/bilinear 1.54/1.23/3.53; ArgonV2FT base/mesh_ls 1.37/1.49/3.22; ArgonV2FT base/none 1.54/1.34/3.48; baseline nh 18.70/14.80/4.13; baseline ogden6 0.75/1.19/3.55

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; scored points):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +17.40 [+11.16, +22.16]* | +13.72 [+8.98, +17.69]* | +0.46 [-1.68, +1.98] |
| baseline nh | ArgonV2Cont base/none | +17.40 [+11.23, +22.30]* | +13.68 [+8.94, +17.49]* | +0.30 [-1.76, +1.83] |
| baseline nh | ArgonV2FT base/none | +17.49 [+11.12, +22.20]* | +13.69 [+9.10, +17.46]* | +0.20 [-1.84, +1.78] |
| baseline ogden6 | ArgonV2 base/none | -0.72 [-1.18, -0.26]* | -0.25 [-0.66, +0.26] | +0.96 [-1.61, +3.60] |
| baseline ogden6 | ArgonV2Cont base/none | -0.72 [-1.16, -0.26]* | -0.29 [-0.66, +0.20] | +0.80 [-1.75, +3.25] |
| baseline ogden6 | ArgonV2FT base/none | -0.63 [-1.08, -0.18]* | -0.27 [-0.70, +0.25] | +0.70 [-1.85, +3.23] |
| ArgonV2 base/bilinear | ArgonV2 base/none | +0.03 [-0.04, +0.15] | +0.13 [+0.02, +0.30]* | -0.03 [-0.09, +0.03] |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | -0.24 [-0.49, -0.03]* | -0.18 [-0.64, +0.28] | -0.60 [-1.18, -0.24]* |
| ArgonV2Cont base/bilinear | ArgonV2 base/bilinear | -0.00 [-0.08, +0.07] | +0.02 [-0.09, +0.15] | +0.17 [-0.18, +0.45] |
| ArgonV2Cont base/bilinear | ArgonV2Cont base/none | +0.02 [-0.04, +0.12] | +0.11 [+0.01, +0.29]* | -0.02 [-0.08, +0.03] |
| ArgonV2Cont base/mesh_ls | ArgonV2 base/mesh_ls | +0.00 [-0.07, +0.08] | +0.07 [-0.04, +0.20] | +0.27 [-0.19, +0.53] |
| ArgonV2Cont base/mesh_ls | ArgonV2Cont base/none | -0.23 [-0.47, -0.06]* | -0.15 [-0.60, +0.29] | -0.50 [-1.11, -0.19]* |
| ArgonV2Cont base/none | ArgonV2 base/none | +0.00 [-0.07, +0.07] | +0.04 [-0.07, +0.18] | +0.16 [-0.18, +0.44] |
| ArgonV2FT base/bilinear | ArgonV2 base/bilinear | -0.09 [-0.14, -0.03]* | +0.02 [-0.03, +0.06] | +0.26 [+0.06, +0.43]* |
| ArgonV2FT base/bilinear | ArgonV2FT base/none | +0.03 [-0.03, +0.12] | +0.12 [+0.02, +0.29]* | -0.02 [-0.08, +0.03] |
| ArgonV2FT base/mesh_ls | ArgonV2 base/mesh_ls | -0.11 [-0.15, -0.07]* | +0.01 [-0.06, +0.06] | +0.23 [-0.09, +0.42] |
| ArgonV2FT base/mesh_ls | ArgonV2FT base/none | -0.26 [-0.56, -0.06]* | -0.20 [-0.64, +0.19] | -0.62 [-1.31, -0.25]* |
| ArgonV2FT base/none | ArgonV2 base/none | -0.09 [-0.14, -0.01]* | +0.02 [-0.02, +0.07] | +0.26 [+0.06, +0.41]* |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## S0: synthetic test laws, Codex protocol

| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |
|---|---:|---:|---:|---|---|---|---|---|---:|
| ArgonV2 base/bilinear | 0.68 | 0.57 | 0.66 | 0.68/0.57/0.66 | n/a/n/a/n/a | 0.87/0.88/0.92 | 0.42/0.36/0.38 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/mesh_ls | 0.34 | 0.19 | 0.25 | 0.34/0.19/0.25 | n/a/n/a/n/a | 0.87/0.92/0.92 | 0.21/0.12/0.14 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/none | 0.64 | 0.54 | 0.51 | 0.64/0.54/0.51 | n/a/n/a/n/a | 0.89/0.91/0.96 | 0.40/0.33/0.32 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/bilinear | 0.65 | 0.56 | 0.62 | 0.65/0.56/0.62 | n/a/n/a/n/a | 0.87/0.87/0.93 | 0.40/0.35/0.36 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/mesh_ls | 0.34 | 0.20 | 0.20 | 0.34/0.20/0.20 | n/a/n/a/n/a | 0.87/0.90/0.94 | 0.20/0.12/0.11 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/none | 0.62 | 0.53 | 0.50 | 0.62/0.53/0.50 | n/a/n/a/n/a | 0.89/0.91/0.97 | 0.38/0.32/0.32 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/bilinear | 0.32 | 0.24 | 0.45 | 0.32/0.24/0.45 | n/a/n/a/n/a | 0.91/0.91/0.90 | 0.19/0.15/0.23 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/mesh_ls | 0.22 | 0.12 | 0.16 | 0.22/0.12/0.16 | n/a/n/a/n/a | 0.90/0.93/0.97 | 0.12/0.07/0.09 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/none | 0.29 | 0.18 | 0.22 | 0.29/0.18/0.22 | n/a/n/a/n/a | 0.96/0.99/1.00 | 0.17/0.12/0.15 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 19.14 | 10.15 | 7.59 | 19.14/10.15/7.59 | n/a/n/a/n/a | n/a/n/a/n/a | 15.68/7.78/6.06 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.25 | 0.20 | 0.28 | 0.25/0.20/0.28 | n/a/n/a/n/a | n/a/n/a/n/a | 0.23/0.17/0.26 | 0.0000/0.0000 | 0.0000 |
| exact surface (evaluator floor) | 0.05 | 0.06 | 0.16 | 0.05/0.06/0.16 | n/a/n/a/n/a | n/a/n/a/n/a | 0.04/0.06/0.15 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 1.37/1.66/2.08; ArgonV2 base/mesh_ls 1.11/1.43/2.34; ArgonV2 base/none 1.27/1.53/2.39; ArgonV2Cont base/bilinear 1.32/1.65/2.03; ArgonV2Cont base/mesh_ls 1.09/1.43/2.30; ArgonV2Cont base/none 1.23/1.53/2.35; ArgonV2FT base/bilinear 1.10/1.50/2.04; ArgonV2FT base/mesh_ls 1.02/1.39/2.33; ArgonV2FT base/none 1.05/1.40/2.35; baseline nh 19.33/10.69/8.70; baseline ogden6 0.90/1.36/2.39; exact surface (evaluator floor) 0.82/1.32/2.35

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; laws resampled by family):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +18.49 [+2.78, +45.28]* | +9.61 [+1.88, +20.61]* | +7.08 [+2.49, +13.17]* |
| baseline nh | ArgonV2Cont base/none | +18.52 [+2.54, +45.21]* | +9.62 [+1.91, +20.06]* | +7.10 [+2.40, +12.99]* |
| baseline nh | ArgonV2FT base/none | +18.85 [+3.08, +46.79]* | +9.97 [+2.19, +21.65]* | +7.38 [+2.89, +13.31]* |
| baseline ogden6 | ArgonV2 base/none | -0.39 [-0.46, -0.33]* | -0.35 [-0.41, -0.26]* | -0.23 [-0.34, -0.07]* |
| baseline ogden6 | ArgonV2Cont base/none | -0.36 [-0.44, -0.29]* | -0.33 [-0.41, -0.24]* | -0.21 [-0.33, -0.06]* |
| baseline ogden6 | ArgonV2FT base/none | -0.04 [-0.17, +0.17] | +0.02 [-0.08, +0.18] | +0.07 [-0.02, +0.19] |
| ArgonV2 base/bilinear | ArgonV2 base/none | +0.04 [+0.03, +0.04]* | +0.03 [+0.03, +0.04]* | +0.14 [+0.11, +0.18]* |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | -0.30 [-0.46, -0.20]* | -0.35 [-0.45, -0.28]* | -0.26 [-0.33, -0.19]* |
| ArgonV2Cont base/bilinear | ArgonV2 base/bilinear | -0.03 [-0.05, -0.02]* | -0.01 [-0.03, +0.00] | -0.03 [-0.05, -0.01]* |
| ArgonV2Cont base/bilinear | ArgonV2Cont base/none | +0.03 [+0.03, +0.04]* | +0.03 [+0.03, +0.04]* | +0.13 [+0.10, +0.16]* |
| ArgonV2Cont base/mesh_ls | ArgonV2 base/mesh_ls | -0.00 [-0.02, +0.02] | +0.01 [+0.00, +0.02]* | -0.05 [-0.06, -0.04]* |
| ArgonV2Cont base/mesh_ls | ArgonV2Cont base/none | -0.28 [-0.42, -0.19]* | -0.32 [-0.42, -0.26]* | -0.30 [-0.36, -0.22]* |
| ArgonV2Cont base/none | ArgonV2 base/none | -0.03 [-0.05, -0.01]* | -0.01 [-0.03, +0.00] | -0.02 [-0.04, +0.01] |
| ArgonV2FT base/bilinear | ArgonV2 base/bilinear | -0.37 [-0.55, -0.23]* | -0.33 [-0.43, -0.26]* | -0.21 [-0.25, -0.16]* |
| ArgonV2FT base/bilinear | ArgonV2FT base/none | +0.02 [+0.02, +0.03]* | +0.07 [+0.06, +0.07]* | +0.23 [+0.19, +0.26]* |
| ArgonV2FT base/mesh_ls | ArgonV2 base/mesh_ls | -0.12 [-0.21, -0.06]* | -0.07 [-0.11, -0.05]* | -0.09 [-0.10, -0.08]* |
| ArgonV2FT base/mesh_ls | ArgonV2FT base/none | -0.07 [-0.13, -0.03]* | -0.05 [-0.10, -0.03]* | -0.06 [-0.10, -0.02]* |
| ArgonV2FT base/none | ArgonV2 base/none | -0.35 [-0.55, -0.22]* | -0.36 [-0.48, -0.29]* | -0.29 [-0.36, -0.20]* |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## S1: synthetic test laws at Treloar positions, noisy, estimated mu0

| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |
|---|---:|---:|---:|---|---|---|---|---|---:|
| ArgonV2 base/bilinear | 0.53 | 0.64 | 0.87 | 0.43/0.55/0.61 | 0.94/1.09/1.69 | 0.94/0.85/0.74 | 0.28/0.35/0.46 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/mesh_ls | 0.62 | 0.67 | 0.82 | 0.54/0.57/0.56 | 0.92/1.09/1.67 | 0.73/0.68/0.73 | 0.37/0.36/0.41 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/none | 0.55 | 0.63 | 0.85 | 0.46/0.53/0.59 | 0.94/1.09/1.69 | 0.85/0.87/0.79 | 0.31/0.33/0.44 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/bilinear | 0.53 | 0.64 | 0.87 | 0.43/0.55/0.63 | 0.95/1.07/1.67 | 0.90/0.84/0.70 | 0.29/0.35/0.47 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/mesh_ls | 0.60 | 0.65 | 0.81 | 0.51/0.56/0.56 | 0.94/1.11/1.65 | 0.70/0.67/0.72 | 0.35/0.35/0.41 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/none | 0.54 | 0.63 | 0.85 | 0.44/0.53/0.60 | 0.95/1.07/1.67 | 0.85/0.81/0.74 | 0.30/0.34/0.45 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/bilinear | 0.57 | 0.65 | 0.93 | 0.47/0.56/0.67 | 0.94/1.00/1.74 | 0.69/0.67/0.50 | 0.31/0.36/0.53 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/mesh_ls | 0.59 | 0.65 | 0.88 | 0.50/0.56/0.62 | 0.93/1.05/1.73 | 0.58/0.53/0.57 | 0.34/0.36/0.47 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/none | 0.57 | 0.64 | 0.91 | 0.47/0.55/0.65 | 0.94/1.00/1.74 | 0.68/0.64/0.55 | 0.31/0.35/0.51 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 16.73 | 13.37 | 7.46 | 12.82/11.32/4.46 | 36.75/26.69/17.65 | n/a/n/a/n/a | 11.73/9.25/4.58 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.79 | 0.84 | 2.25 | 0.61/0.65/0.90 | 1.53/1.68/5.91 | n/a/n/a/n/a | 0.57/0.55/1.22 | 0.0000/0.0000 | 0.0000 |
| exact surface (evaluator floor) | 0.04 | 0.04 | 0.12 | 0.04/0.04/0.11 | 0.05/0.03/0.14 | n/a/n/a/n/a | 0.03/0.04/0.11 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 0.82/1.23/2.22; ArgonV2 base/mesh_ls 0.82/1.20/1.97; ArgonV2 base/none 0.82/1.18/2.05; ArgonV2Cont base/bilinear 0.86/1.24/2.21; ArgonV2Cont base/mesh_ls 0.86/1.20/1.93; ArgonV2Cont base/none 0.86/1.19/2.03; ArgonV2FT base/bilinear 0.82/1.18/2.38; ArgonV2FT base/mesh_ls 0.81/1.14/2.16; ArgonV2FT base/none 0.82/1.15/2.23; baseline nh 16.75/13.54/7.63; baseline ogden6 1.09/1.14/3.05; exact surface (evaluator floor) 0.83/0.78/1.81

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; laws resampled by family):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +16.18 [+2.66, +39.02]* | +12.74 [+3.49, +25.68]* | +6.61 [+2.50, +11.74]* |
| baseline nh | ArgonV2Cont base/none | +16.19 [+2.69, +38.38]* | +12.73 [+3.09, +25.37]* | +6.61 [+2.62, +12.22]* |
| baseline nh | ArgonV2FT base/none | +16.17 [+2.75, +37.47]* | +12.73 [+3.29, +24.94]* | +6.55 [+2.55, +11.92]* |
| baseline ogden6 | ArgonV2 base/none | +0.24 [+0.14, +0.38]* | +0.21 [+0.13, +0.28]* | +1.40 [+1.08, +1.84]* |
| baseline ogden6 | ArgonV2Cont base/none | +0.24 [+0.13, +0.40]* | +0.20 [+0.11, +0.29]* | +1.40 [+1.08, +1.80]* |
| baseline ogden6 | ArgonV2FT base/none | +0.22 [+0.13, +0.35]* | +0.20 [+0.12, +0.27]* | +1.34 [+1.02, +1.82]* |
| ArgonV2 base/bilinear | ArgonV2 base/none | -0.02 [-0.03, -0.01]* | +0.01 [+0.01, +0.02]* | +0.02 [+0.01, +0.02]* |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | +0.06 [+0.04, +0.08]* | +0.04 [+0.01, +0.07]* | -0.03 [-0.06, -0.01]* |
| ArgonV2Cont base/bilinear | ArgonV2 base/bilinear | +0.00 [-0.01, +0.01] | -0.00 [-0.02, +0.02] | +0.00 [-0.02, +0.02] |
| ArgonV2Cont base/bilinear | ArgonV2Cont base/none | -0.01 [-0.02, -0.01]* | +0.01 [+0.01, +0.01]* | +0.02 [+0.01, +0.02]* |
| ArgonV2Cont base/mesh_ls | ArgonV2 base/mesh_ls | -0.02 [-0.04, -0.00]* | -0.01 [-0.03, +0.01] | -0.01 [-0.03, +0.01] |
| ArgonV2Cont base/mesh_ls | ArgonV2Cont base/none | +0.05 [+0.03, +0.07]* | +0.02 [-0.01, +0.06] | -0.04 [-0.07, -0.02]* |
| ArgonV2Cont base/none | ArgonV2 base/none | -0.01 [-0.03, +0.01] | +0.00 [-0.01, +0.02] | -0.00 [-0.03, +0.02] |
| ArgonV2FT base/bilinear | ArgonV2 base/bilinear | +0.04 [+0.02, +0.06]* | +0.01 [-0.02, +0.03] | +0.06 [+0.03, +0.10]* |
| ArgonV2FT base/bilinear | ArgonV2FT base/none | -0.00 [-0.00, +0.00] | +0.01 [+0.01, +0.01]* | +0.02 [+0.01, +0.02]* |
| ArgonV2FT base/mesh_ls | ArgonV2 base/mesh_ls | -0.03 [-0.05, -0.01]* | -0.01 [-0.02, -0.00]* | +0.06 [+0.03, +0.10]* |
| ArgonV2FT base/mesh_ls | ArgonV2FT base/none | +0.02 [-0.01, +0.05] | +0.02 [-0.03, +0.05] | -0.03 [-0.05, -0.01]* |
| ArgonV2FT base/none | ArgonV2 base/none | +0.01 [-0.00, +0.03] | +0.01 [-0.02, +0.03] | +0.06 [+0.03, +0.10]* |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## V: validation laws (hyper-parameter selection only; not a test result)

| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |
|---|---:|---:|---:|---|---|---|---|---|---:|
| ArgonV2 base/bilinear | 0.54 | 0.64 | 0.89 | 0.44/0.54/0.63 | 0.93/1.04/1.70 | 0.93/0.84/0.74 | 0.29/0.35/0.47 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/mesh_ls | 0.63 | 0.67 | 0.84 | 0.55/0.57/0.57 | 0.95/1.04/1.71 | 0.72/0.67/0.70 | 0.38/0.36/0.43 | 0.0000/0.0000 | 0.0000 |
| ArgonV2 base/none | 0.56 | 0.63 | 0.87 | 0.47/0.53/0.60 | 0.93/1.04/1.70 | 0.85/0.87/0.78 | 0.32/0.33/0.45 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/bilinear | 0.55 | 0.64 | 0.89 | 0.44/0.55/0.64 | 1.00/1.03/1.68 | 0.90/0.83/0.70 | 0.29/0.35/0.48 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/mesh_ls | 0.62 | 0.66 | 0.84 | 0.52/0.56/0.57 | 1.02/1.04/1.71 | 0.69/0.66/0.70 | 0.36/0.36/0.42 | 0.0000/0.0000 | 0.0000 |
| ArgonV2Cont base/none | 0.56 | 0.63 | 0.87 | 0.46/0.54/0.61 | 1.00/1.03/1.68 | 0.84/0.81/0.74 | 0.31/0.34/0.46 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/bilinear | 0.58 | 0.66 | 0.96 | 0.49/0.56/0.70 | 1.00/1.08/1.79 | 0.65/0.65/0.47 | 0.32/0.37/0.55 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/mesh_ls | 0.60 | 0.66 | 0.92 | 0.51/0.56/0.63 | 1.00/1.06/1.79 | 0.54/0.52/0.53 | 0.35/0.37/0.49 | 0.0000/0.0000 | 0.0000 |
| ArgonV2FT base/none | 0.58 | 0.65 | 0.95 | 0.49/0.55/0.68 | 1.00/1.08/1.79 | 0.64/0.64/0.52 | 0.32/0.36/0.53 | 0.0000/0.0000 | 0.0000 |
| baseline nh | 20.98 | 14.92 | 7.50 | 16.29/12.68/4.53 | 45.65/29.60/17.70 | n/a/n/a/n/a | 14.90/10.37/4.63 | 0.0000/0.0000 | 0.0000 |
| baseline ogden6 | 0.82 | 0.84 | 1.93 | 0.63/0.68/0.86 | 1.64/1.53/4.96 | n/a/n/a/n/a | 0.59/0.58/1.10 | 0.0000/0.0000 | 0.0000 |
| exact surface (evaluator floor) | 0.04 | 0.04 | 0.12 | 0.04/0.04/0.11 | 0.05/0.03/0.14 | n/a/n/a/n/a | 0.03/0.04/0.11 | 0.0000/0.0000 | 0.0000 |

Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: ArgonV2 base/bilinear 0.83/1.26/2.29; ArgonV2 base/mesh_ls 0.85/1.25/2.03; ArgonV2 base/none 0.83/1.21/2.12; ArgonV2Cont base/bilinear 0.89/1.28/2.27; ArgonV2Cont base/mesh_ls 0.90/1.26/2.00; ArgonV2Cont base/none 0.89/1.23/2.11; ArgonV2FT base/bilinear 0.85/1.23/2.46; ArgonV2FT base/mesh_ls 0.84/1.21/2.23; ArgonV2FT base/none 0.85/1.19/2.32; baseline nh 20.96/15.07/7.65; baseline ogden6 1.16/1.19/2.88; exact surface (evaluator floor) 0.87/0.80/1.81

Paired NRMSE deltas (candidate - reference, percentage points, 95 % bootstrap CI; laws resampled by family):

| Candidate | Reference | uni | ps | eq |
|---|---|---|---|---|
| baseline nh | ArgonV2 base/none | +20.42 [+2.83, +51.05]* | +14.29 [+3.19, +29.83]* | +6.63 [+2.73, +11.72]* |
| baseline nh | ArgonV2Cont base/none | +20.42 [+2.91, +50.17]* | +14.29 [+3.35, +29.42]* | +6.63 [+2.58, +11.90]* |
| baseline nh | ArgonV2FT base/none | +20.40 [+2.66, +50.97]* | +14.26 [+3.23, +30.76]* | +6.55 [+2.48, +11.54]* |
| baseline ogden6 | ArgonV2 base/none | +0.26 [+0.08, +0.51]* | +0.22 [+0.12, +0.32]* | +1.06 [+0.81, +1.32]* |
| baseline ogden6 | ArgonV2Cont base/none | +0.26 [+0.08, +0.52]* | +0.21 [+0.11, +0.32]* | +1.06 [+0.83, +1.30]* |
| baseline ogden6 | ArgonV2FT base/none | +0.24 [+0.06, +0.49]* | +0.19 [+0.09, +0.29]* | +0.98 [+0.74, +1.23]* |
| ArgonV2 base/bilinear | ArgonV2 base/none | -0.03 [-0.05, -0.01]* | +0.01 [+0.01, +0.02]* | +0.02 [+0.01, +0.02]* |
| ArgonV2 base/mesh_ls | ArgonV2 base/none | +0.07 [+0.03, +0.11]* | +0.04 [+0.01, +0.07]* | -0.02 [-0.06, +0.01] |
| ArgonV2Cont base/bilinear | ArgonV2 base/bilinear | +0.01 [-0.00, +0.02] | +0.00 [-0.01, +0.02] | +0.00 [-0.02, +0.02] |
| ArgonV2Cont base/bilinear | ArgonV2Cont base/none | -0.01 [-0.02, -0.01]* | +0.01 [+0.01, +0.01]* | +0.02 [+0.01, +0.03]* |
| ArgonV2Cont base/mesh_ls | ArgonV2 base/mesh_ls | -0.01 [-0.03, +0.00] | -0.01 [-0.03, +0.00] | -0.01 [-0.03, +0.01] |
| ArgonV2Cont base/mesh_ls | ArgonV2Cont base/none | +0.06 [+0.03, +0.10]* | +0.03 [-0.02, +0.06] | -0.03 [-0.07, +0.00] |
| ArgonV2Cont base/none | ArgonV2 base/none | -0.00 [-0.03, +0.01] | +0.00 [-0.01, +0.02] | -0.00 [-0.02, +0.02] |
| ArgonV2FT base/bilinear | ArgonV2 base/bilinear | +0.05 [+0.02, +0.07]* | +0.02 [+0.01, +0.04]* | +0.08 [+0.03, +0.12]* |
| ArgonV2FT base/bilinear | ArgonV2FT base/none | +0.00 [-0.00, +0.00] | +0.01 [+0.01, +0.01]* | +0.01 [+0.01, +0.02]* |
| ArgonV2FT base/mesh_ls | ArgonV2 base/mesh_ls | -0.03 [-0.06, -0.00]* | -0.00 [-0.01, +0.01] | +0.07 [+0.03, +0.11]* |
| ArgonV2FT base/mesh_ls | ArgonV2FT base/none | +0.02 [+0.00, +0.04]* | +0.01 [-0.04, +0.04] | -0.03 [-0.06, -0.01]* |
| ArgonV2FT base/none | ArgonV2 base/none | +0.02 [+0.00, +0.03]* | +0.03 [+0.01, +0.05]* | +0.08 [+0.03, +0.12]* |

`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.

## Provenance

Checkpoints: ArgonV2 (sha256 2336e6dd0812), ArgonV2Cont (sha256 a8a2e12d0f11), ArgonV2FT (sha256 c0ea384b70ff)
Database sha256 22af1d2062c4; code hashes, pool hashes and all options are in manifest.json (every invocation: manifests/). Per-case metrics: per_case.csv / results.json; per-point summaries: points.npz; effects with CIs for every metric and evaluator: effects.csv.

Raw ensembles behind the records, by checkpoint and generation environment: ArgonV2: device=cuda torch=2.4.1+cu121 host=EULER-Civil x724; ArgonV2Cont: device=cuda torch=2.4.1+cu121 host=EULER-Civil x724; ArgonV2FT: device=cuda torch=2.4.1+cu121 host=EULER-Civil x724
