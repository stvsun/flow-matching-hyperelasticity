"""
taylor_morphology.py
====================
Measured morphology of refined Taylor-bar runs (mpm_rubber_taylor_bar.py), for
the Fig. 9 text (TB_MORPH_SENTENCE, R-11): what the render shows, in numbers.

Per run directory (qoi.npz + meta.json). Particles are assigned to their
initial layers from the driver's lattice (particle index -> (ix, iy, iz) in
meshgrid 'ij' order, spacing h/2, first centre at h/4), so the reference is
the state at t = 0 (the first logged state is not):
  * lateral flare of each initial layer at the end of the window: largest
    lateral coordinate max(x, z) of its particles over the initial one, minus 1
    (quarter model: x = z = 0 are the symmetry planes);
  * the initial height up to which the flare exceeds 5 % and 1 %;
  * closest approach of a particle centre to the wall over the logged states
    (= -d_max) and the rear-face displacement (-v0 t while the front has not
    reached the rear).
Per VTK directory (--vtk_dir, frames of run_taylor_fig9.sh; 'pressure' =
tr(sigma)/3, positive in tension): per frame, the layer-mean pressure, the
initial height up to which it is below -0.1 MPa (the compressed zone), the
share of tensile particles in the first four layers (the sign alternation at
the foot) and the 2nd / 98th percentiles (the render's colour range is the
2nd-98th percentile over all frames).

  python Mesh_based_representation/taylor_morphology.py --out <json> \
      --runs <run_dir> [<run_dir> ...] [--vtk_dir <dir>]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mpm_run_instrumentation import parse_legacy_vtk, write_json  # noqa: E402


def lattice(meta, n):
    h = float(meta.get("grid_spacing", 5e-4))
    W, L, D = (float(meta.get(k, v)) for k, v in (("bar_width", 1.5e-3), ("bar_length", 0.015),
                                                     ("bar_depth", 1.5e-3)))
    npx, npy, npz = round(2 * W / h), round(2 * L / h), round(2 * D / h)
    if npx * npy * npz != n:
        raise ValueError(f"lattice {npx}x{npy}x{npz} does not match {n} particles")
    idx = np.arange(n)
    ix, iy, iz = idx // (npy * npz), (idx // npz) % npy, idx % npz
    return h, npy, ix, iy, iz


def run_metrics(rd):
    d = np.load(os.path.join(rd, "qoi.npz"))
    meta = json.load(open(os.path.join(rd, "meta.json")))
    pT = d["final_positions_m"].astype(np.float64)
    h, npy, ix, iy, iz = lattice(meta, pT.shape[0])
    x0, y0, z0 = h / 4 + ix * h / 2, h / 4 + iy * h / 2, h / 4 + iz * h / 2
    w0 = np.maximum(x0, z0).max()
    latT = np.maximum(pT[:, 0], pT[:, 2])
    prof = np.array([latT[iy == k].max() / w0 - 1.0 for k in range(npy)])
    ylay = h / 4 + np.arange(npy) * h / 2
    k5, k1 = ylay[prof > 0.05], ylay[prof > 0.01]
    return {"mesh_path": meta.get("mesh_path"), "t_end_s": float(d["times_s"][-1]), "h_m": h,
            "half_width0_centres_mm": float(w0 * 1e3),
            "flare_first_layer": float(prof[0]), "flare_first_layer_mm": float(prof[0] * w0 * 1e3),
            "flare_max": float(prof.max()), "flare_max_layer_y0_mm": float(ylay[int(np.argmax(prof))] * 1e3),
            "flare_gt5pct_up_to_y0_mm": float(k5.max() * 1e3) if k5.size else 0.0,
            "flare_gt1pct_up_to_y0_mm": float(k1.max() * 1e3) if k1.size else 0.0,
            "flare_last_layer": float(prof[-1]),
            "closest_approach_um": float(d["pos_history"][:, :, 1].min() * 1e6),
            "d_max_um": float(d["d_max_m"]) * 1e6,
            "rear_face_disp_um": float((pT[iy == npy - 1, 1] - y0[iy == npy - 1]).mean() * 1e6),
            "peak_sig_Pa": float(np.max(d["sig_max_Pa"])), "v_ratio": float(d["coeff_restitution"]),
            "flare_profile": prof.tolist(), "layers_y0_mm": (ylay * 1e3).tolist()}


def vtk_metrics(vtk_dir, meta):
    files = sorted(glob.glob(os.path.join(vtk_dir, "*.vtk")))
    frames, allp = [], []
    for f in files:
        v = parse_legacy_vtk(f)
        p = v["pressure"]
        allp.append(p)
        h, npy, ix, iy, iz = lattice(meta, p.size)
        lay = np.array([p[iy == k].mean() for k in range(npy)])
        comp = np.flatnonzero(lay < -0.1e6)
        frames.append({"file": os.path.basename(f),
                       "p_min_MPa": float(p.min() * 1e-6), "p_max_MPa": float(p.max() * 1e-6),
                       "p_pct2_MPa": float(np.percentile(p, 2) * 1e-6), "p_pct98_MPa": float(np.percentile(p, 98) * 1e-6),
                       "compressed_zone_up_to_y0_mm": float((h / 4 + comp.max() * h / 2) * 1e3) if comp.size else 0.0,
                       "tensile_share_first4_layers": float(np.mean(p[iy < 4] > 0)),
                       "layer_mean_p_MPa": (lay * 1e-6).tolist()})
    allp = np.concatenate(allp)
    return {"dir": os.path.abspath(vtk_dir), "n_frames": len(files),
            "colour_range_MPa": [float(np.percentile(allp, 2) * 1e-6), float(np.percentile(allp, 98) * 1e-6)],
            "frames": frames}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--vtk_dir", default=None)
    a = ap.parse_args(argv)
    out = {"runs": {}}
    for rd in a.runs:
        if os.path.exists(os.path.join(rd, "qoi.npz")):
            out["runs"][os.path.abspath(rd)] = r = run_metrics(rd)
            print(rd, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()
                       if not isinstance(v, list) and k != "mesh_path"})
    if a.vtk_dir:
        meta = json.load(open(os.path.join(a.vtk_dir, "meta.json")))
        out["vtk"] = vm = vtk_metrics(a.vtk_dir, meta)
        for fr in vm["frames"][::5] + [vm["frames"][-1]]:
            print(fr["file"], {k: round(v, 3) for k, v in fr.items() if isinstance(v, float)})
        print("colour range (2nd-98th pct over frames) MPa:", vm["colour_range_MPa"])
    write_json(a.out, out)
    return out


if __name__ == "__main__":
    main()
