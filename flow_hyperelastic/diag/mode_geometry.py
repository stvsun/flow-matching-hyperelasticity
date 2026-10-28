"""
Geometry of the standard loading modes in the two parametrisations.

Backs the representation argument of the manuscript with measurements rather than a
disjointness claim, which holds in both spaces and therefore discriminates nothing:

  1. Degeneracy location. Uniaxial and equibiaxial loading carry a repeated principal
     stretch, so the characteristic cubic t^3 - I1 t^2 + I2 t - 1 has a double root and
     they lie exactly on the discriminant curve that bounds the realisable invariants.
     In (lambda_1, lambda_3) the same loci are interior curves.
  2. Stencil availability. Whether a path point carries a full central-difference stencil
     inside the admissible region, which is what a gridded energy needs to give a stress.
  3. Resolution-relative separation. How much of each path lies within one grid cell of
     another mode, and how the pairwise separation varies along the branch. Separation
     statistics are taken over path points the grid actually contains.
  4. Domain coverage. How much of the measured stretch range each grid can represent.

  python -m diag.mode_geometry [--n 64] [--json out.json]
  python -m diag.mode_geometry --db <hyperelastic_db.npz> --points full [--json out.json]

--db      take the principal grid (axes I1_grid = lambda_1, I2_grid = lambda_3 and the
          admissibility_mask) from a curated database instead of the legacy uniform
          64 x 64 grid on [0.5, 5.0] x [0.1, 2.0] (bounds [0.10, 5.0]); a graded grid is
          measured in cells of its own axes (fractional index, grid_coords 'auto').
          With --db a Treloar point is inside the principal domain when its loading
          path is (treloar_data.in_model_grid with that grid, the rule of the
          harness's in-grid subsets); without it, when it lies in the axes' box.
--points  Treloar tables for section 5: 'legacy' (default; the module constants
          TRELOAR_UNIAXIAL, ..., i.e. the in-grid subsets of the legacy grid) or
          'full' (every point of Treloar's primary 1944 tables with lambda >= 1,
          treloar_data.TRELOAR_1944_FULL): the measured range each chart can hold.
--inv_max upper corner of the invariant box [3, inv_max]^2 (default 12, the box of the
          invariant models of the submitted version).
"""
from __future__ import annotations

import argparse
import json
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stress_formulas import mode_coords, mode_stretches, mode_invariants  # noqa: E402

MODES = ("uniaxial", "pure_shear", "equibiaxial")


def cubic_discriminant(I1, I2):
    """Of t^3 - I1 t^2 + I2 t - 1. Zero exactly when two principal stretches coincide."""
    a, b, c, d = 1.0, -I1, I2, -1.0
    return 18*a*b*c*d - 4*b**3*d + b**2*c**2 - 4*a*c**3 - 27*a**2*d**2


def invariant_grid(n=64, I_max=12.0):
    ax = np.linspace(3.0, I_max, n)
    I1, I2 = np.meshgrid(ax, ax, indexing="ij")
    mask = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            r = np.roots([1.0, -I1[i, j], I2[i, j], -1.0])
            mask[i, j] = np.all(np.abs(np.imag(r)) < 1e-9) and np.all(np.real(r) > 1e-12)
    return ax, ax, mask


def principal_grid(n=64, lam1=(0.5, 5.0), lam3=(0.1, 2.0), bounds=(0.10, 5.0)):
    a1 = np.linspace(*lam1, n); a3 = np.linspace(*lam3, n)
    L1, L3 = np.meshgrid(a1, a3, indexing="ij"); L2 = 1.0 / (L1 * L3)
    lo, hi = bounds
    mask = np.all([(l >= lo) & (l <= hi) for l in (L1, L2, L3)], axis=0)
    return a1, a3, mask


def principal_grid_from_db(db_path):
    """(axis1 = lambda_1, axis3 = lambda_3, admissibility mask) of a curated database."""
    path = os.path.join(db_path, "hyperelastic_db.npz") if os.path.isdir(db_path) else db_path
    with np.load(path, allow_pickle=False) as d:
        rep = str(d["representation"]) if "representation" in d.files else "principal_stretch"
        if rep != "principal_stretch":
            raise ValueError(f"{path}: representation {rep!r}, expected principal_stretch")
        a1 = np.asarray(d["I1_grid"], dtype=float)
        a3 = np.asarray(d["I2_grid"], dtype=float)
        mask = np.asarray(d["admissibility_mask"], dtype=bool)
    if mask.shape != (len(a1), len(a3)):
        raise ValueError(f"{path}: mask {mask.shape} does not match the axes ({len(a1)}, {len(a3)})")
    return a1, a3, mask, os.path.abspath(path)


def treloar_tables(points):
    """Mode-keyed Treloar tables for the domain-coverage section (lambda >= 1 kept by the caller)."""
    import treloar_data as td
    if points == "legacy":
        return {"uniaxial": td.TRELOAR_UNIAXIAL, "pure_shear": td.TRELOAR_PURE_SHEAR,
                "equibiaxial": td.TRELOAR_EQUIBIAXIAL}
    if points == "full":
        return dict(td.TRELOAR_1944_FULL)
    raise ValueError(f"points must be 'legacy' or 'full', not {points!r}")


def domain_coverage(mode, lam, rep, axes, principal_grid_=None):
    """Boolean per stretch: the path point lies in the chart's domain. Invariant chart and
    the legacy principal grid: the axes' box. A database principal grid (principal_grid_ =
    (axis1, axis3, mask)): treloar_data.in_model_grid, the rule of the harness subsets."""
    if rep == "principal_stretch" and principal_grid_ is not None:
        import treloar_data as td
        return np.asarray(td.in_model_grid(mode, lam, principal_grid_), dtype=bool)
    a1, a2 = axes
    x1, x2 = mode_coords(mode, lam, rep)
    return ((np.asarray(x1) >= a1[0]) & (np.asarray(x1) <= a1[-1]) &
            (np.asarray(x2) >= a2[0]) & (np.asarray(x2) <= a2[-1]))


def stencil_availability(mask, ax1, ax2, rep, lams):
    out = {}
    for mode in MODES:
        x1, x2 = mode_coords(mode, lams, rep)
        on = full = 0
        for a, b in zip(np.atleast_1d(x1), np.atleast_1d(x2)):
            i = int(np.argmin(np.abs(ax1 - a))); j = int(np.argmin(np.abs(ax2 - b)))
            if not (0 < i < mask.shape[0] - 1 and 0 < j < mask.shape[1] - 1):
                continue
            if mask[i, j]:
                on += 1
                if mask[i-1, j] and mask[i+1, j] and mask[i, j-1] and mask[i, j+1]:
                    full += 1
        n = len(np.atleast_1d(x1))
        out[mode] = {"on_admissible_pixel": on / n, "full_stencil": full / n}
    return out


def separation(ax1, ax2, rep, lams, grid_map="auto"):
    """Pairwise path separation in grid cells. ``grid_map`` (grid_coords):
    'auto' measures cells with the fractional index of the actual axes on a
    graded axis and with the legacy first-spacing division, bitwise, on a
    uniform one; 'index' uses the fractional index on every axis; 'linear'
    divides by the first spacing on any axis (legacy)."""
    from grid_coords import fractional_index, resolve_grid_map
    h1 = ax1[1] - ax1[0]; h2 = ax2[1] - ax2[0]
    m1 = resolve_grid_map(ax1, grid_map); m2 = resolve_grid_map(ax2, grid_map)

    def _cells(a, b, ax, h, method):
        if method == "linear":
            return (a[:, None] - b[None, :]) / h
        return fractional_index(ax, a)[:, None] - fractional_index(ax, b)[None, :]

    P = {m: np.stack(mode_coords(m, lams, rep), -1) for m in MODES}
    inside = lambda X: ((X[:, 0] >= ax1[0]) & (X[:, 0] <= ax1[-1]) &
                        (X[:, 1] >= ax2[0]) & (X[:, 1] <= ax2[-1]))
    pair, near = {}, {}
    for i in range(3):
        A = P[MODES[i]][inside(P[MODES[i]])]
        flag = np.zeros(len(A), bool)
        for j in range(3):
            B = P[MODES[j]][inside(P[MODES[j]])]
            if len(A) == 0 or len(B) == 0:
                continue
            D = np.sqrt(_cells(A[:, 0], B[:, 0], ax1, h1, m1) ** 2 +
                        _cells(A[:, 1], B[:, 1], ax2, h2, m2) ** 2)
            if j > i:
                pair[f"{MODES[i]}-{MODES[j]}"] = {"min_cells": float(D.min()),
                                                  "median_cells": float(np.median(D.min(axis=1)))}
            if j != i:
                flag |= D.min(axis=1) < 1.0
        near[MODES[i]] = float(flag.mean()) if len(A) else float("nan")
    return {"pairwise": pair, "fraction_within_one_cell": near}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--json", default=None)
    ap.add_argument("--db", default=None, help="principal grid (axes + mask) from this database")
    ap.add_argument("--points", default="legacy", choices=("legacy", "full"),
                    help="Treloar tables of section 5 (default legacy in-grid subsets)")
    ap.add_argument("--inv_max", type=float, default=12.0, help="invariant box [3, inv_max]^2")
    a = ap.parse_args(argv)
    rep_out = {"options": {"n": a.n, "db": a.db, "points": a.points, "inv_max": a.inv_max}}

    print("1. Where the modes sit relative to the invariant admissible boundary")
    print(f"   {'mode':<14} {'lam':>5} {'I1':>8} {'I2':>8} {'discriminant':>13}  repeated root")
    disc = []
    for mode in MODES:
        for lam in (1.5, 2.5):
            I1, I2 = mode_invariants(mode, lam)
            D = float(cubic_discriminant(I1, I2))
            print(f"   {mode:<14} {lam:>5.2f} {I1:>8.3f} {I2:>8.3f} {D:>13.3e}  {'yes' if abs(D) < 1e-9 else 'no'}")
            disc.append({"mode": mode, "lam": lam, "I1": float(I1), "I2": float(I2), "discriminant": D})
    rep_out["discriminant"] = disc
    print("   uniaxial and equibiaxial carry a repeated stretch, so they lie ON the boundary;")
    print("   in (lambda_1, lambda_3) the same loci are interior curves.\n")

    iax1, iax2, imask = invariant_grid(a.n, a.inv_max)
    if a.db:
        pax1, pax2, pmask, db_abs = principal_grid_from_db(a.db)
        pgrid = (pax1, pax2, pmask)
        rep_out["principal_grid"] = {"source": db_abs, "shape": list(pmask.shape),
                                     "lambda1_range": [float(pax1[0]), float(pax1[-1])],
                                     "lambda3_range": [float(pax2[0]), float(pax2[-1])],
                                     "n_admissible": int(pmask.sum())}
    else:
        pax1, pax2, pmask = principal_grid(a.n)
        pgrid = None
        rep_out["principal_grid"] = {"source": "legacy uniform grid (principal_grid)", "shape": list(pmask.shape),
                                     "lambda1_range": [float(pax1[0]), float(pax1[-1])],
                                     "lambda3_range": [float(pax2[0]), float(pax2[-1])],
                                     "n_admissible": int(pmask.sum())}
    rep_out["invariant_grid"] = {"box": [3.0, float(a.inv_max)], "shape": list(imask.shape),
                                 "n_admissible": int(imask.sum())}
    print(f"   principal grid: {rep_out['principal_grid']['source']} ({pmask.shape[0]} x {pmask.shape[1]}, "
          f"lambda_1 {pax1[0]:g}..{pax1[-1]:g}, lambda_3 {pax2[0]:g}..{pax2[-1]:g}); "
          f"invariant box [3, {a.inv_max:g}]^2\n")
    print(f"2. Admissible coverage: invariants {imask.sum()}/{imask.size} ({100*imask.mean():.0f} %), "
          f"principal {pmask.sum()}/{pmask.size} ({100*pmask.mean():.0f} %)\n")

    lams = np.linspace(1.05, 2.5, 60)
    si = stencil_availability(imask, iax1, iax2, "invariant", lams)
    sp = stencil_availability(pmask, pax1, pax2, "principal_stretch", lams)
    print("3. Path points with an admissible pixel and with a full central-difference stencil")
    print(f"   {'mode':<14} {'inv: on pixel':>14} {'full stencil':>13} | {'pri: on pixel':>14} {'full stencil':>13}")
    for m in MODES:
        print(f"   {m:<14} {si[m]['on_admissible_pixel']*100:>13.0f}% {si[m]['full_stencil']*100:>12.0f}%"
              f" | {sp[m]['on_admissible_pixel']*100:>13.0f}% {sp[m]['full_stencil']*100:>12.0f}%")
    rep_out["stencil"] = {"invariant": si, "principal_stretch": sp}

    print(f"\n5. Coverage of the measured stretch range by the grid domain (Treloar tables: {a.points})")
    meas = treloar_tables(a.points)
    cov = {}
    print(f"   {'mode':<14} {'measured lam range':>20} {'inv: in domain':>15} {'lam_max held':>13} | {'pri: in domain':>15} {'lam_max held':>13}")
    for mode in MODES:
        lam = np.asarray(meas[mode]["stretch"], dtype=float); lam = lam[lam >= 1.0]
        row = {"lam_min": float(lam.min()), "lam_max": float(lam.max()), "n_points": int(lam.size)}
        cells = []
        for rep, (a1, a2) in (("invariant", (iax1, iax2)), ("principal_stretch", (pax1, pax2))):
            ok = domain_coverage(mode, lam, rep, (a1, a2), pgrid)
            row[rep] = {"fraction_in_domain": float(ok.mean()), "n_in_domain": int(ok.sum()),
                        "lam_max_representable": float(lam[ok].max()) if ok.any() else float("nan")}
            cells.append(row[rep])
        print(f"   {mode:<14} {f'{lam.min():.2f} to {lam.max():.2f}':>20} {cells[0]['fraction_in_domain']*100:>14.0f}%"
              f" {cells[0]['lam_max_representable']:>13.2f} | {cells[1]['fraction_in_domain']*100:>14.0f}%"
              f" {cells[1]['lam_max_representable']:>13.2f}")
        cov[mode] = row
    rep_out["domain_coverage"] = cov

    fine = np.linspace(1.05, 2.5, 2001)
    gi = separation(iax1, iax2, "invariant", fine)
    gp = separation(pax1, pax2, "principal_stretch", fine)
    print("\n4. Resolution-relative separation over lambda in [1.05, 2.5]")
    print(f"   {'pair':<26} {'inv min':>9} {'inv median':>11} | {'pri min':>9} {'pri median':>11}")
    for k in gi["pairwise"]:
        print(f"   {k:<26} {gi['pairwise'][k]['min_cells']:>9.3f} {gi['pairwise'][k]['median_cells']:>11.2f}"
              f" | {gp['pairwise'][k]['min_cells']:>9.3f} {gp['pairwise'][k]['median_cells']:>11.2f}")
    print(f"\n   {'mode':<14} {'inv: path within 1 cell':>24} {'principal':>12}")
    for m in MODES:
        print(f"   {m:<14} {gi['fraction_within_one_cell'][m]*100:>23.1f}% {gp['fraction_within_one_cell'][m]*100:>11.1f}%")
    print("\n   Both sets of curves are pairwise disjoint away from the reference point, so")
    print("   disjointness alone does not separate the two representations; the resolvable")
    print("   fraction and the stencil availability do.")
    rep_out["separation"] = {"invariant": gi, "principal_stretch": gp}
    if a.json:
        json.dump(rep_out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
