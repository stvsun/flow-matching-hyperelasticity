# Split-conformal calibration

Source report: complete.

q_hat fitted on V (hyper-parameter / calibration suite, never a test result) and applied unchanged to the other suites. r = |y - mean| / h with h = half-width of the central member interval (q05..q95 at 90 %, q25..q75 at 50 %). Three intervals per row: 'empirical' = the central member interval [q05, q95] itself (= cov90 / width90 of summary.md); 'raw sym.' = mean +/- h, the uncalibrated symmetric interval the conformal step rescales (differs from the empirical one when the ensemble is skewed); 'conformal' = mean +/- q_hat h. Widths are in % of the fixed per-case range. Primary (mesh_log) evaluator.

| Suite | Cell | Mode | Level | n fit | q_hat | empirical cov | raw sym. cov | conformal cov | empirical width % | raw sym. width % | conformal width % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | ArgonV2 base/bilinear | equibiaxial | 0.90 | 585 | 1.39 | 0.743 | 0.766 | 0.912 | 2.32 | 2.32 | 3.24 |
| T | ArgonV2 base/bilinear | equibiaxial | 0.90 | 585 | 1.39 | 0.333 | 0.333 | 0.407 | 2.83 | 2.83 | 3.94 |
| S0 | ArgonV2 base/bilinear | equibiaxial | 0.90 | 585 | 1.39 | 0.925 | 0.922 | 0.978 | 2.35 | 2.35 | 3.27 |
| S1 | ArgonV2 base/bilinear | equibiaxial | 0.50 | 585 | 1.45 | 0.362 | 0.358 | 0.501 | 0.96 | 0.96 | 1.39 |
| T | ArgonV2 base/bilinear | equibiaxial | 0.50 | 585 | 1.45 | 0.111 | 0.111 | 0.222 | 1.17 | 1.17 | 1.69 |
| S0 | ArgonV2 base/bilinear | equibiaxial | 0.50 | 585 | 1.45 | 0.512 | 0.517 | 0.702 | 0.95 | 0.95 | 1.39 |
| S1 | ArgonV2 base/bilinear | pure_shear | 0.90 | 780 | 1.17 | 0.854 | 0.856 | 0.916 | 2.09 | 2.09 | 2.43 |
| T | ArgonV2 base/bilinear | pure_shear | 0.90 | 780 | 1.17 | 0.472 | 0.444 | 0.528 | 1.81 | 1.81 | 2.11 |
| S0 | ArgonV2 base/bilinear | pure_shear | 0.90 | 780 | 1.17 | 0.877 | 0.876 | 0.924 | 1.75 | 1.75 | 2.04 |
| S1 | ArgonV2 base/bilinear | pure_shear | 0.50 | 780 | 1.14 | 0.425 | 0.426 | 0.485 | 0.83 | 0.83 | 0.95 |
| T | ArgonV2 base/bilinear | pure_shear | 0.50 | 780 | 1.14 | 0.417 | 0.417 | 0.417 | 0.75 | 0.75 | 0.85 |
| S0 | ArgonV2 base/bilinear | pure_shear | 0.50 | 780 | 1.14 | 0.284 | 0.331 | 0.421 | 0.76 | 0.76 | 0.87 |
| S1 | ArgonV2 base/bilinear | uniaxial | 0.90 | 715 | 0.85 | 0.940 | 0.949 | 0.887 | 1.92 | 1.92 | 1.63 |
| T | ArgonV2 base/bilinear | uniaxial | 0.90 | 715 | 0.85 | 0.182 | 0.121 | 0.091 | 1.83 | 1.83 | 1.56 |
| S0 | ArgonV2 base/bilinear | uniaxial | 0.90 | 715 | 0.85 | 0.874 | 0.860 | 0.782 | 2.03 | 2.03 | 1.72 |
| S1 | ArgonV2 base/bilinear | uniaxial | 0.50 | 715 | 0.93 | 0.568 | 0.559 | 0.525 | 0.79 | 0.79 | 0.73 |
| T | ArgonV2 base/bilinear | uniaxial | 0.50 | 715 | 0.93 | 0.091 | 0.091 | 0.091 | 0.77 | 0.77 | 0.71 |
| S0 | ArgonV2 base/bilinear | uniaxial | 0.50 | 715 | 0.93 | 0.308 | 0.347 | 0.312 | 0.83 | 0.83 | 0.77 |
| S1 | ArgonV2 base/mesh_ls | equibiaxial | 0.90 | 585 | 2.05 | 0.728 | 0.730 | 0.931 | 1.96 | 1.96 | 4.01 |
| T | ArgonV2 base/mesh_ls | equibiaxial | 0.90 | 585 | 2.05 | 0.444 | 0.444 | 0.630 | 2.82 | 2.82 | 5.78 |
| S0 | ArgonV2 base/mesh_ls | equibiaxial | 0.90 | 585 | 2.05 | 0.921 | 0.933 | 0.999 | 0.84 | 0.84 | 1.72 |
| S1 | ArgonV2 base/mesh_ls | equibiaxial | 0.50 | 585 | 1.46 | 0.375 | 0.374 | 0.514 | 0.84 | 0.84 | 1.23 |
| T | ArgonV2 base/mesh_ls | equibiaxial | 0.50 | 585 | 1.46 | 0.111 | 0.111 | 0.185 | 1.18 | 1.18 | 1.72 |
| S0 | ArgonV2 base/mesh_ls | equibiaxial | 0.50 | 585 | 1.46 | 0.521 | 0.519 | 0.695 | 0.35 | 0.35 | 0.52 |
| S1 | ArgonV2 base/mesh_ls | pure_shear | 0.90 | 780 | 2.08 | 0.680 | 0.676 | 0.896 | 1.41 | 1.41 | 2.92 |
| T | ArgonV2 base/mesh_ls | pure_shear | 0.90 | 780 | 2.08 | 0.583 | 0.583 | 0.750 | 1.27 | 1.27 | 2.64 |
| S0 | ArgonV2 base/mesh_ls | pure_shear | 0.90 | 780 | 2.08 | 0.922 | 0.920 | 0.999 | 0.75 | 0.75 | 1.56 |
| S1 | ArgonV2 base/mesh_ls | pure_shear | 0.50 | 780 | 1.75 | 0.317 | 0.322 | 0.522 | 0.56 | 0.56 | 0.98 |
| T | ArgonV2 base/mesh_ls | pure_shear | 0.50 | 780 | 1.75 | 0.167 | 0.167 | 0.556 | 0.54 | 0.54 | 0.94 |
| S0 | ArgonV2 base/mesh_ls | pure_shear | 0.50 | 780 | 1.75 | 0.487 | 0.502 | 0.812 | 0.31 | 0.31 | 0.54 |
| S1 | ArgonV2 base/mesh_ls | uniaxial | 0.90 | 715 | 3.13 | 0.726 | 0.736 | 0.885 | 1.55 | 1.55 | 4.85 |
| T | ArgonV2 base/mesh_ls | uniaxial | 0.90 | 715 | 3.13 | 0.303 | 0.242 | 0.758 | 1.61 | 1.61 | 5.05 |
| S0 | ArgonV2 base/mesh_ls | uniaxial | 0.90 | 715 | 3.13 | 0.871 | 0.860 | 1.000 | 1.11 | 1.11 | 3.46 |
| S1 | ArgonV2 base/mesh_ls | uniaxial | 0.50 | 715 | 1.44 | 0.396 | 0.404 | 0.535 | 0.63 | 0.63 | 0.91 |
| T | ArgonV2 base/mesh_ls | uniaxial | 0.50 | 715 | 1.44 | 0.061 | 0.061 | 0.091 | 0.69 | 0.69 | 0.99 |
| S0 | ArgonV2 base/mesh_ls | uniaxial | 0.50 | 715 | 1.44 | 0.449 | 0.465 | 0.637 | 0.44 | 0.44 | 0.64 |
| S1 | ArgonV2 base/none | equibiaxial | 0.90 | 585 | 1.26 | 0.791 | 0.821 | 0.908 | 2.32 | 2.32 | 2.93 |
| T | ArgonV2 base/none | equibiaxial | 0.90 | 585 | 1.26 | 0.333 | 0.333 | 0.333 | 2.83 | 2.83 | 3.57 |
| S0 | ArgonV2 base/none | equibiaxial | 0.90 | 585 | 1.26 | 0.964 | 0.959 | 0.996 | 2.32 | 2.32 | 2.93 |
| S1 | ArgonV2 base/none | equibiaxial | 0.50 | 585 | 1.37 | 0.379 | 0.374 | 0.497 | 0.96 | 0.96 | 1.32 |
| T | ArgonV2 base/none | equibiaxial | 0.50 | 585 | 1.37 | 0.111 | 0.111 | 0.222 | 1.17 | 1.17 | 1.61 |
| S0 | ArgonV2 base/none | equibiaxial | 0.50 | 585 | 1.37 | 0.534 | 0.547 | 0.720 | 0.94 | 0.94 | 1.29 |
| S1 | ArgonV2 base/none | pure_shear | 0.90 | 780 | 1.07 | 0.872 | 0.886 | 0.910 | 2.06 | 2.06 | 2.20 |
| T | ArgonV2 base/none | pure_shear | 0.90 | 780 | 1.07 | 0.472 | 0.444 | 0.472 | 1.79 | 1.79 | 1.91 |
| S0 | ArgonV2 base/none | pure_shear | 0.90 | 780 | 1.07 | 0.914 | 0.915 | 0.941 | 1.74 | 1.74 | 1.86 |
| S1 | ArgonV2 base/none | pure_shear | 0.50 | 780 | 1.13 | 0.426 | 0.430 | 0.484 | 0.82 | 0.82 | 0.93 |
| T | ArgonV2 base/none | pure_shear | 0.50 | 780 | 1.13 | 0.417 | 0.417 | 0.417 | 0.74 | 0.74 | 0.84 |
| S0 | ArgonV2 base/none | pure_shear | 0.50 | 780 | 1.13 | 0.284 | 0.344 | 0.432 | 0.75 | 0.75 | 0.85 |
| S1 | ArgonV2 base/none | uniaxial | 0.90 | 715 | 1.29 | 0.854 | 0.854 | 0.911 | 1.90 | 1.90 | 2.45 |
| T | ArgonV2 base/none | uniaxial | 0.90 | 715 | 1.29 | 0.182 | 0.121 | 0.333 | 1.82 | 1.82 | 2.35 |
| S0 | ArgonV2 base/none | uniaxial | 0.90 | 715 | 1.29 | 0.889 | 0.877 | 0.952 | 1.99 | 1.99 | 2.57 |
| S1 | ArgonV2 base/none | uniaxial | 0.50 | 715 | 1.09 | 0.497 | 0.498 | 0.533 | 0.78 | 0.78 | 0.85 |
| T | ArgonV2 base/none | uniaxial | 0.50 | 715 | 1.09 | 0.091 | 0.091 | 0.091 | 0.76 | 0.76 | 0.83 |
| S0 | ArgonV2 base/none | uniaxial | 0.50 | 715 | 1.09 | 0.310 | 0.352 | 0.398 | 0.81 | 0.81 | 0.89 |
