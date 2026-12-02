"""
Permutation symmetry of generated reduced energies W~(lambda_1, lambda_3)
(R-22, reply to R1-6).

For an isotropic material W is invariant under permutations of the principal
stretches. On the (lambda_1, lambda_3) grid (lambda_2 = 1/(lambda_1 lambda_3))
the same state appears at up to six pixels; the spread of W~ over these six
images, relative to max |W~|, measures the departure from isotropy. The images
are looked up by bilinear interpolation in the grid's own index coordinates
(diag.symmetry_check with grid_map='auto', i.e. the actual axes: uniform or
graded), so exact laws give the interpolation floor, not zero.

Sources (any combination):
  --ens_dir  an MPM export directory of generate_rubber_ensemble.py
             (sample_XXX.npz members and sample_mean.npz). Each file holds the
             admissible vertices' physical stretches (keys I1 = lambda_1,
             I2 = lambda_3), W/mu0 (key W) and, in meta_json, the grid axes
             (axis1_stretch, axis3_stretch); the grid and its mask are rebuilt
             from these, so any grid (N, graded axes) works. These surfaces are
             the exported ones: after the S3 average (if the export used
             --s3_symmetrize) and the reference-state patch.
  --cache    a sampler cache with W_all_raw (post-ODE) and/or W_all_post and
             X1_2d, X2_2d, mask (e.g. a fig7 cache): the surfaces before
             post-processing.
  --db       a principal-stretch database (I1_grid, I2_grid,
             admissibility_mask, W_normalized): the training ground truth.
The exact neo-Hookean and Mooney-Rivlin surfaces on the same axes and mask
(the interpolation floor) are always reported, once per distinct grid.

Usage:
  python manuscript/review/sym_check.py --ens_dir <ENS> [--db <DB>] [--cache <npz>] \
      [--members all|N] [--partial_orbits] [--json <out.json>]
Nodes are scored only where all six images lie in the grid unless
--partial_orbits is given (then every node with at least two images).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

# nodes whose permutation images all fall outside the mask give all-NaN slices
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

FH = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(FH)
if FH not in sys.path:
    sys.path.insert(0, FH)
from diag.symmetry_check import symmetry_spread  # noqa: E402


def analytic_surfaces(x1, x3, mask):
    """Exact neo-Hookean and Mooney-Rivlin W/mu0 on the grid (zero off the mask)."""
    L1, L3 = np.meshgrid(np.asarray(x1, float), np.asarray(x3, float), indexing="ij")
    L2 = 1.0 / (L1 * L3)
    I1 = L1 ** 2 + L2 ** 2 + L3 ** 2
    I2 = (L1 * L2) ** 2 + (L2 * L3) ** 2 + (L3 * L1) ** 2
    return {"exact neo-Hookean (interpolation floor)": 0.5 * (I1 - 3.0) * mask,
            "exact Mooney-Rivlin": (0.4 * (I1 - 3.0) + 0.1 * (I2 - 3.0)) * mask}


def _axis_index(axis, values, tol=1e-9):
    """Index of every value on the axis; raises if one is not a node."""
    axis = np.asarray(axis, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    i = np.clip(np.searchsorted(axis, v), 1, axis.size - 1)
    i = np.where(np.abs(axis[i - 1] - v) <= np.abs(axis[i] - v), i - 1, i)
    err = np.abs(axis[i] - v)
    if np.any(err > tol * np.maximum(1.0, np.abs(v))):
        raise ValueError(f"{int(np.sum(err > tol))} vertex stretches are not grid nodes (max off {err.max():.3g})")
    return i


def load_export(path):
    """(W grid (H, W) of W/mu0, axis1, axis3, mask, meta) from one exported mesh."""
    d = np.load(path, allow_pickle=True)
    if "meta_json" not in d.files:
        raise ValueError(f"{path}: no meta_json (schema-v1 export); the grid axes are unknown")
    meta = json.loads(str(d["meta_json"]))
    x1 = np.asarray(meta["axis1_stretch"], dtype=np.float64)
    x3 = np.asarray(meta["axis3_stretch"], dtype=np.float64)
    lam1, lam3 = np.asarray(d["I1"], np.float64), np.asarray(d["I2"], np.float64)
    W = np.asarray(d["W"] if "W" in d.files else d["vertices"][:, 2], dtype=np.float64)
    i, j = _axis_index(x1, lam1), _axis_index(x3, lam3)
    mask = np.zeros((x1.size, x3.size), dtype=bool)
    grid = np.zeros_like(mask, dtype=np.float64)
    mask[i, j] = True
    grid[i, j] = W
    if int(mask.sum()) != W.size:
        raise ValueError(f"{path}: {W.size} vertices map to {int(mask.sum())} distinct nodes")
    return grid, x1, x3, mask, meta


def _summary(rows):
    ok = [s for _, s in rows if s]
    if not ok:
        return None
    return {"n_surfaces": len(ok),
            "median_of_median": float(np.median([s["median"] for s in ok])),
            "median_of_p90": float(np.median([s["p90"] for s in ok])),
            "max_of_max": float(max(s["max"] for s in ok)),
            "min_of_max": float(min(s["max"] for s in ok))}


def _print(title, rows):
    print(f"\n{title}")
    print(f"  {'surface':<46} {'median':>10} {'p90':>10} {'max':>10}")
    for lab, s in rows:
        if s is None:
            print(f"  {lab:<46} {'n/a':>10}")
        else:
            print(f"  {lab:<46} {s['median']:>10.2e} {s['p90']:>10.2e} {s['max']:>10.2e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Permutation-symmetry spread of reduced energies (R-22)")
    ap.add_argument("--ens_dir", help="MPM export directory (sample_*.npz)")
    ap.add_argument("--members", default="all", help="'all' or the number of members to evaluate")
    ap.add_argument("--cache", help="sampler cache with W_all_raw / W_all_post, X1_2d, X2_2d, mask")
    ap.add_argument("--db", help="principal-stretch database (.npz)")
    ap.add_argument("--n", type=int, default=3, help="surfaces per --cache key / --db rows")
    ap.add_argument("--partial_orbits", action="store_true",
                    help="also score nodes with only 2-5 of the six images in the grid (default: only nodes "
                         "whose six images all lie in the grid)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if not (a.ens_dir or a.cache or a.db):
        ap.error("give --ens_dir, --cache and/or --db")
    all6 = not a.partial_orbits          # symmetry_spread(require_all_six=...)

    out = {"sources": {}, "floors": {}, "require_all_six": all6}
    floors_done = set()

    def floor_for(x1, x3, mask, tag):
        key = (x1.size, x3.size, float(x1[0]), float(x1[-1]), float(x3[0]), float(x3[-1]), int(mask.sum()))
        if key in floors_done:
            return
        floors_done.add(key)
        rows = [(lab, symmetry_spread(W, x1, x3, mask, all6)) for lab, W in analytic_surfaces(x1, x3, mask).items()]
        _print(f"interpolation floor on the {tag} grid ({x1.size} x {x3.size}, lambda_1 {x1[0]:.3g}..{x1[-1]:.3g}, "
               f"lambda_3 {x3[0]:.3g}..{x3[-1]:.3g}, {int(mask.sum())} admissible nodes)", rows)
        s0 = rows[0][1]
        if s0:
            print(f"  orbit availability: mean {s0['mean_orbit_size']:.2f} of 6 images per node; all six at "
                  f"{100 * s0['frac_pixels_full_orbit']:.1f} % of the admissible nodes")
        out["floors"][tag] = {"grid": {"n1": int(x1.size), "n3": int(x3.size), "x1": [float(x1[0]), float(x1[-1])],
                                       "x3": [float(x3[0]), float(x3[-1])], "n_admissible": int(mask.sum())},
                              "rows": [{"surface": l, **(s or {})} for l, s in rows]}

    if a.ens_dir:
        files = sorted(glob.glob(os.path.join(a.ens_dir, "sample_[0-9]*.npz")))
        if a.members != "all":
            files = files[:int(a.members)]
        mean_f = os.path.join(a.ens_dir, "sample_mean.npz")
        rows, meta0 = [], None
        for f in files + ([mean_f] if os.path.exists(mean_f) else []):
            W, x1, x3, mask, meta = load_export(f)
            meta0 = meta0 or meta
            floor_for(x1, x3, mask, "export")
            rows.append((os.path.basename(f).replace(".npz", ""), symmetry_spread(W, x1, x3, mask, all6)))
        pipe = (meta0 or {}).get("pipeline", {})
        title = (f"exported surfaces in {a.ens_dir} (W/mu0; s3_symmetrize={pipe.get('s3_symmetrize')}, "
                 f"s3_mode={pipe.get('s3_mode')}, reference_patch={(meta0 or {}).get('reference_patch')})")
        _print(title, rows)
        members = [r for r in rows if r[0] != "sample_mean"]
        summ = _summary(members)
        if summ:
            print(f"  members: median of medians {summ['median_of_median']:.2e}, median of p90 "
                  f"{summ['median_of_p90']:.2e}, max {summ['min_of_max']:.2e}..{summ['max_of_max']:.2e}")
        out["sources"]["ens_dir"] = {"path": os.path.abspath(a.ens_dir), "pipeline": pipe,
                                     "reference_patch": (meta0 or {}).get("reference_patch"),
                                     "rows": [{"surface": l, **(s or {})} for l, s in rows],
                                     "members_summary": summ}
    if a.cache:
        d = np.load(a.cache, allow_pickle=True)
        mask = d["mask"].astype(bool)
        x1, x3 = d["X1_2d"][:, 0], d["X2_2d"][0, :]
        floor_for(x1, x3, mask, "cache")
        rows = []
        for key, lab in (("W_all_raw", "post-ODE"), ("W_all_post", "post-processed")):
            if key in d.files:
                for i in range(min(a.n, d[key].shape[0])):
                    rows.append((f"{lab} [{i}]", symmetry_spread(d[key][i], x1, x3, mask, all6)))
        _print(f"sampler cache {a.cache}", rows)
        out["sources"]["cache"] = {"path": os.path.abspath(a.cache),
                                   "rows": [{"surface": l, **(s or {})} for l, s in rows]}
    if a.db:
        d = np.load(a.db)
        mask = d["admissibility_mask"].astype(bool)
        x1, x3 = np.asarray(d["I1_grid"], float), np.asarray(d["I2_grid"], float)
        floor_for(x1, x3, mask, "database")
        W2 = np.zeros((a.n,) + mask.shape)
        W2[:, mask] = d["W_normalized"][:a.n]
        rows = [(f"database row {i}", symmetry_spread(W2[i], x1, x3, mask, all6)) for i in range(a.n)]
        _print(f"database {a.db}", rows)
        out["sources"]["db"] = {"path": os.path.abspath(a.db), "rows": [{"surface": l, **(s or {})} for l, s in rows]}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"\nwrote {a.json}")
    return out


if __name__ == "__main__":
    main()
