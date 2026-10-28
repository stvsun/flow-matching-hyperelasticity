"""
How far a reduced energy W~(lambda_1, lambda_3) departs from permutation symmetry.

For an isotropic material W is invariant under permutations of (l1, l2, l3).
The invariant representation W(I1, I2) has this by construction. The
principal-stretch representation does not: the grid is a rectangle in
(l1, l3) with l2 = 1/(l1 l3) eliminated, the same physical state appears at
up to six grid locations, and nothing forces the values to agree.

This measures the spread of W~ over the six permuted images of each pixel,
normalised by max|W~|. Exact analytic laws give the bilinear interpolation
floor; anything above that is isotropy leakage.

  python -m diag.symmetry_check --cache <fig7 npz>          # generated surfaces
  python -m diag.symmetry_check --db <principal npz> --n 20 # database ground truth
  python -m diag.symmetry_check --analytic                  # interpolation floor
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_FH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _FH not in sys.path:
    sys.path.insert(0, _FH)
from grid_coords import to_normalised  # noqa: E402

PERMS = ((0, 2), (0, 1), (1, 2), (2, 0), (2, 1), (1, 0))   # index pairs into (l1, l2, l3)


def permuted_values(W, x1_axis, x3_axis, grid_map="auto"):
    """(6, H, W) bilinear samples of W at the six permuted images, and their in-range flags.

    ``grid_map`` is the physical -> pixel map of the lookups (grid_coords):
    'auto' = fractional index of the actual axes (bitwise the legacy linear
    map on a uniform axis), 'linear' = the legacy map on any grid."""
    L1, L3 = np.meshgrid(np.asarray(x1_axis, float), np.asarray(x3_axis, float), indexing="ij")
    lam = (L1, 1.0 / (L1 * L3), L3)
    lo1, hi1 = float(x1_axis[0]), float(x1_axis[-1])
    lo3, hi3 = float(x3_axis[0]), float(x3_axis[-1])
    Wt = torch.tensor(np.asarray(W, dtype=np.float32))[None, None]
    vals, ok = [], []
    for ia, ib in PERMS:
        a, b = lam[ia], lam[ib]
        g = np.stack([to_normalised(x3_axis, b, grid_map=grid_map),
                      to_normalised(x1_axis, a, grid_map=grid_map)], -1)[None]
        v = torch.nn.functional.grid_sample(Wt, torch.tensor(g, dtype=torch.float32),
                                            mode="bilinear", padding_mode="border", align_corners=True)
        vals.append(v[0, 0].numpy())
        ok.append((a >= lo1) & (a <= hi1) & (b >= lo3) & (b <= hi3))
    return np.stack(vals), np.stack(ok)


def symmetry_spread(W, x1_axis, x3_axis, mask, require_all_six=True, grid_map="auto"):
    """Spread over the permutation orbit / max|W|, over pixels where the orbit is available."""
    V, OK = permuted_values(W, x1_axis, x3_axis, grid_map=grid_map)
    usable = np.asarray(mask, bool)[None] & OK
    n_ok = usable.sum(0)
    sel = ((n_ok == 6) if require_all_six else (n_ok >= 2)) & np.asarray(mask, bool)
    if not sel.any():
        return None
    with np.errstate(invalid="ignore"):
        Vm = np.where(usable, V, np.nan)
        spread = np.nanmax(Vm, 0) - np.nanmin(Vm, 0)
    r = spread[sel] / max(float(np.abs(np.asarray(W)[np.asarray(mask, bool)]).max()), 1e-12)
    return {"n_pixels": int(sel.sum()),
            "frac_pixels_full_orbit": float((n_ok[np.asarray(mask, bool)] == 6).mean()),
            "mean_orbit_size": float(n_ok[np.asarray(mask, bool)].mean()),
            "median": float(np.median(r)), "p90": float(np.percentile(r, 90)), "max": float(r.max())}


def _report(rows, out=None):
    print(f"  {'surface':<42} {'median':>10} {'p90':>10} {'max':>10}")
    for lab, s in rows:
        if s is None:
            print(f"  {lab:<42} {'n/a':>10}"); continue
        print(f"  {lab:<42} {s['median']:>10.2e} {s['p90']:>10.2e} {s['max']:>10.2e}")
    if rows and rows[0][1]:
        s = rows[0][1]
        print(f"\n  orbit availability: mean {s['mean_orbit_size']:.2f} of 6 permutations per pixel; "
              f"all six at {100*s['frac_pixels_full_orbit']:.1f}% of admissible pixels")
    if out:
        json.dump([{"surface": l, **(s or {})} for l, s in rows], open(out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache"); ap.add_argument("--db"); ap.add_argument("--analytic", action="store_true")
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = []
    if a.analytic or (not a.cache and not a.db):
        x1 = np.linspace(0.5, 5.0, 64); x3 = np.linspace(0.1, 2.0, 64)
        L1, L3 = np.meshgrid(x1, x3, indexing="ij"); L2 = 1 / (L1 * L3)
        mask = np.all([(l >= 0.10) & (l <= 5.0) for l in (L1, L2, L3)], axis=0)
        I1 = L1**2 + L2**2 + L3**2
        I2 = (L1*L2)**2 + (L2*L3)**2 + (L3*L1)**2
        for lab, W in (("exact Neo-Hookean (interpolation floor)", 0.5*(I1-3)*mask),
                       ("exact Mooney-Rivlin", (0.4*(I1-3)+0.1*(I2-3))*mask)):
            rows.append((lab, symmetry_spread(W, x1, x3, mask)))
    if a.db:
        d = np.load(a.db)
        mask = d["admissibility_mask"].astype(bool); x1, x3 = d["I1_grid"], d["I2_grid"]
        W2 = np.zeros((a.n,) + mask.shape); W2[:, mask] = d["W_normalized"][:a.n]
        for i in range(a.n):
            rows.append((f"database sample {i}", symmetry_spread(W2[i], x1, x3, mask)))
    if a.cache:
        d = np.load(a.cache, allow_pickle=True)
        mask = d["mask"].astype(bool); x1, x3 = d["X1_2d"][:, 0], d["X2_2d"][0, :]
        for key, lab in (("W_all_raw", "generated, post-ODE"), ("W_all_post", "generated, post-processed")):
            if key in d.files:
                for i in range(min(a.n, d[key].shape[0])):
                    rows.append((f"{lab} [{i}]", symmetry_spread(d[key][i], x1, x3, mask)))
    _report(rows, a.json)


if __name__ == "__main__":
    main()
