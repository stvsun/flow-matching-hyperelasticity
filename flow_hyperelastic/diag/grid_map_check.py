"""
Physical -> pixel maps on uniform and graded grids (grid_coords.grid_map).

Measures, on exact surfaces, what the bilinear lookups of the pipeline read
with the fractional-index map ('auto', the default) and with the legacy
linear map ('linear'):

  bilinear floor   NRMSE % (uni / ps / eq) of inference_corrector.
                   evaluate_path_stress_torch (the corrector's operator and the
                   harness 'bilinear_cd' evaluator) on the exact Ogden-1972
                   surface at the Treloar scoring points: primary tables, index
                   > 0, lambda >= 1.1, retained by the production log mesh
                   (MeshStressOperator, mesh_log_coords=True) as
                   experiment_v2.Evaluators does. NRMSE = RMS(pred - exact) /
                   (max - min of the Treloar stress over the scoring points).
  path offset      max |pixel index read - pixel index of the path| (px) of the
                   training loading paths (train_flow.build_loading_paths) and
                   of the equibiaxial-isotropy lookups (build_eq_iso_grid).
  corrector        first-closure stress objective of the bilinear corrector
                   (inference_corrector.apply_inference_corrector) on the exact
                   surface with exact targets (0 up to the evaluator floor).

Grids (64 x 64):
  G0        shipped: l1 = linspace(0.5, 5), l3 = linspace(0.1, 2), bounds [0.10, 5]
  G1        linspace(0.5, 5.25) x geomspace(0.09, 2), bounds [0.09, 5.25]
            (the graded grid recommended by the 2026-09-25 basis study)
  G1_study  linspace(0.5, 5) x geomspace(0.1, 2), bounds [0.10, 5]
            (the "G1" of the blast-radius measurement, 3831 px)

CLI
    python -m diag.grid_map_check [--grids G0 G1 G1_study] [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

MODES = ("uniaxial", "pure_shear", "equibiaxial")
OGDEN72_MU = np.array([0.618, 0.00118, -0.00981])     # MPa (Ogden 1972, Treloar fit)
OGDEN72_ALPHA = np.array([1.3, 5.0, -2.0])
GRIDS = ("G0", "G1", "G1_study")


def make_grid(name):
    """dict(a1, a3, X1, X3, mask) of a named 64 x 64 grid."""
    if name == "G0":
        a1, a3, lo, hi = np.linspace(0.5, 5.0, 64), np.linspace(0.1, 2.0, 64), 0.10, 5.0
    elif name == "G1":
        a1, a3, lo, hi = np.linspace(0.5, 5.25, 64), np.geomspace(0.09, 2.0, 64), 0.09, 5.25
    elif name == "G1_study":
        a1, a3, lo, hi = np.linspace(0.5, 5.0, 64), np.geomspace(0.1, 2.0, 64), 0.10, 5.0
    else:
        raise ValueError(f"unknown grid {name!r}")
    X1, X3 = np.meshgrid(a1, a3, indexing="ij")
    X2 = 1.0 / (X1 * X3)
    mask = np.all([(X >= lo) & (X <= hi) for X in (X1, X2, X3)], axis=0)
    return {"name": name, "a1": a1, "a3": a3, "X1": X1, "X3": X3, "mask": mask}


def ogden72_W(X1, X3):
    X2 = 1.0 / (X1 * X3)
    return sum(m / a * (X1 ** a + X2 ** a + X3 ** a - 3.0)
               for m, a in zip(OGDEN72_MU, OGDEN72_ALPHA))


def ogden72_P(mode, lam):
    lam = np.asarray(lam, dtype=np.float64)[:, None]
    e = {"uniaxial": -OGDEN72_ALPHA / 2 - 1, "pure_shear": -OGDEN72_ALPHA - 1,
         "equibiaxial": -2 * OGDEN72_ALPHA - 1}[mode]
    return (OGDEN72_MU * (lam ** (OGDEN72_ALPHA - 1) - lam ** e)).sum(1)


def scoring_points(grid):
    """{mode: (lam kept, Treloar stress range)}: Treloar primary points with
    index > 0 and lambda >= 1.1 that the log mesh of ``grid`` retains."""
    import treloar_data as td
    from mesh_stress_operator import MeshStressOperator
    op = MeshStressOperator(grid["a1"], grid["a3"], grid["mask"], mesh_log_coords=True)
    tables = td.treloar_dict("primary")
    out = {}
    for mode in MODES:
        lam = np.asarray(tables[mode]["stretch"], dtype=np.float64)
        P = np.asarray(tables[mode]["stress"], dtype=np.float64)
        s = (np.arange(len(lam)) > 0) & (lam >= 1.1)
        lam_s, P_s = lam[s], P[s]
        keep = op.stress(mode, lam_s).keep_indices
        out[mode] = (lam_s[keep], float(P_s.max() - P_s.min()))
    return out


def bilinear_floor(grid, grid_map="auto", delta=0.005, points=None):
    """{mode: NRMSE %} of evaluate_path_stress_torch on the exact Ogden-1972
    surface, float64, path convention."""
    import torch
    from inference_corrector import evaluate_path_stress_torch
    points = points or scoring_points(grid)
    W = ogden72_W(grid["X1"], grid["X3"]) * grid["mask"]
    Wt = torch.from_numpy(W)[None, None]
    out = {}
    for mode in MODES:
        lam, rng = points[mode]
        with torch.no_grad():
            P = evaluate_path_stress_torch(Wt, torch.from_numpy(lam.copy()), grid["a1"], grid["a3"],
                                           mode, delta=delta, representation="principal_stretch",
                                           convention="path", grid_map=grid_map).numpy().ravel()
        ex = ogden72_P(mode, lam)
        out[mode] = float(100.0 * np.sqrt(np.mean((P - ex) ** 2)) / rng)
        out[mode + "_n"] = int(len(lam))
    return out


def _read_back(grid, coords):
    """(l1, l3, idx1, idx3) that grid_sample reads at normalised (x, y) coords."""
    from grid_coords import index_to_value, normalised_to_index
    a1, a3 = grid["a1"], grid["a3"]
    i1 = normalised_to_index(np.asarray(coords[..., 1], dtype=np.float64), len(a1))
    i3 = normalised_to_index(np.asarray(coords[..., 0], dtype=np.float64), len(a3))
    return index_to_value(a1, i1), index_to_value(a3, i3), i1, i3


def loading_path_offset(grid, grid_map="auto"):
    """Max |l3 pixel index read - l3 pixel index of the path at the l1 read|
    (px) over the three training loading paths, per path, from the float32
    tensor the training uses."""
    from grid_coords import fractional_index
    from train_flow import build_loading_paths
    pg = build_loading_paths(grid["a1"], grid["a3"], "principal_stretch", K=48,
                             grid_map=grid_map).numpy().astype(np.float64)
    l1, _l3, _i1, i3 = _read_back(grid, pg)
    fns = (lambda x: x ** -0.5, lambda x: 1.0 / x, lambda x: x ** -2.0)
    per = [float(np.max(np.abs(i3[k] - fractional_index(grid["a3"], fns[k](l1[k])))))
           for k in range(3)]
    return {"max_px": max(per), "per_path_px": per,
            "l1_range": [float(l1.min()), float(l1.max())]}


def eq_iso_offset(grid, grid_map="auto", K=20, delta=0.005, lam_min=1.05, lam_max=2.60):
    """Max pixel offset (l1, l3) of the equibiaxial-isotropy lookups from the
    intended (lambda_k -/+ delta, lambda_k^-2), float32 tensor as trained."""
    from grid_coords import fractional_index
    from train_flow import build_eq_iso_grid
    g, _ = build_eq_iso_grid(grid["a1"], grid["a3"], K=K, delta_l1=delta,
                             lam_min=lam_min, lam_max=lam_max, grid_map=grid_map)
    _l1, _l3, i1, i3 = _read_back(grid, g.numpy().astype(np.float64))
    lams = np.linspace(lam_min, lam_max, K)
    want1 = np.stack([np.clip(lams - delta, grid["a1"][0], grid["a1"][-1]),
                      np.clip(lams + delta, grid["a1"][0], grid["a1"][-1])], axis=1)
    want3 = np.repeat((lams ** -2.0)[:, None], 2, axis=1)
    return {"l1_px": float(np.max(np.abs(i1 - fractional_index(grid["a1"], want1)))),
            "l3_px": float(np.max(np.abs(i3 - fractional_index(grid["a3"], want3))))}


def corrector_first_objective(grid, grid_map="auto", points=None):
    """First-closure objective of the bilinear corrector on the exact surface
    with exact Ogden targets at the scoring points (n_iters=1, CPU)."""
    from inference_corrector import apply_inference_corrector
    points = points or scoring_points(grid)
    W = ogden72_W(grid["X1"], grid["X3"]) * grid["mask"]
    targets = {m: {"stretch": points[m][0], "stress": ogden72_P(m, points[m][0])} for m in MODES}
    _, info = apply_inference_corrector(W[None], grid["a1"], grid["a3"], grid["mask"], targets,
                                        n_iters=1, device="cpu", verbose=False,
                                        backend="bilinear", grid_map=grid_map)
    f = info["first"]
    return {"stress": f["stress"], "iso": f["iso"], "per_mode": f["per_mode"],
            "grid_map_axes": list(info["grid_map_axes"])}


def run(grids=GRIDS, verbose=True):
    out = {}
    for name in grids:
        g = make_grid(name)
        pts = scoring_points(g)
        rec = {"n_admissible": int(g["mask"].sum())}
        for gm in ("auto", "linear"):
            rec[gm] = {"bilinear_floor_pct": bilinear_floor(g, gm, points=pts),
                       "loading_path_offset": loading_path_offset(g, gm),
                       "eq_iso_offset": eq_iso_offset(g, gm),
                       "corrector_first_objective": corrector_first_objective(g, gm, points=pts)}
        out[name] = rec
        if verbose:
            for gm in ("auto", "linear"):
                r = rec[gm]
                f = r["bilinear_floor_pct"]
                print(f"{name:<9} {gm:<6} px={rec['n_admissible']}  bilinear floor % "
                      f"{f['uniaxial']:.3f} / {f['pure_shear']:.3f} / {f['equibiaxial']:.3f} "
                      f"(n {f['uniaxial_n']}/{f['pure_shear_n']}/{f['equibiaxial_n']})  "
                      f"path offset {r['loading_path_offset']['max_px']:.3g} px  "
                      f"eq-iso offset l1 {r['eq_iso_offset']['l1_px']:.3g} / l3 "
                      f"{r['eq_iso_offset']['l3_px']:.3g} px  "
                      f"corrector L_stress(0) {r['corrector_first_objective']['stress']:.4e}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grids", nargs="+", default=list(GRIDS), choices=GRIDS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import scipy
    import torch
    res = {"versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                        "torch": torch.__version__}}
    res.update(run(a.grids))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {a.out}")
    return res


if __name__ == "__main__":
    main()
