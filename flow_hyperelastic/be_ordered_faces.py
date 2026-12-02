#!/usr/bin/env python3
"""Where the generated surfaces themselves violate the Baker-Ericksen
inequalities in the ordered sector S_123 = {l1 >= l2 >= l3} (the sector the
MPM query evaluates): the facts behind BE_MEAN_SENTENCE of the Prop. 2 draft.

  python be_ordered_faces.py --ens ENSDIR --out OUT.json [--rel 1e-12]

For every exported mesh of ENSDIR (sample_mean.npz and sample_*.npz; schema
v2, coords log_stretch, faces as stored = grid_bs) and every triangle lying
in the closure of S_123 (no vertex strictly on the other side of a ray),
the face gradient a_f = (G1, G3) = (sigma1 - sigma2, sigma3 - sigma2) is
tested against the two inequalities of the sector, G1 >= 0 (sigma1 >= sigma2)
and G3 <= 0 (sigma2 >= sigma3), with the same relative measure as
prop2_logBE.analyse_mesh (violation / |a_f|, sampled on the barycentric
lattice, so the counts equal analyse_mesh's per_sector 'l1>l2>l3' counts).
For the violating triangles it reports which inequality fails, the distance
of the triangle (nearest vertex) to the uniaxial ray (l2 = l3) and to the
equibiaxial ray (l1 = l2) in units of the triangle's diameter, and the range
of lambda_1 over their vertices. Pure numpy + prop2_logBE; CPU, seconds.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prop2_logBE as pb  # noqa: E402

ORDERED = (1, -1, 1)          # sign pattern of l1 > l2 > l3 (prop2_logBE.strict_patterns)


def ray_distance(X, which):
    """Euclidean distance in (ln l1, ln l3) to the line l2 = l3 ('uniaxial':
    x1 + 2 x2 = 0) or l1 = l2 ('equibiaxial': 2 x1 + x2 = 0)."""
    n = np.array([1.0, 2.0]) if which == "uniaxial" else np.array([2.0, 1.0])
    return np.abs(X @ n) / np.linalg.norm(n)


def analyse(P, S, w, rel_tol=1e-12, m_sub=6):
    a_f, area = pb.face_gradients(P, S, w)
    abar = pb.vertex_gradients(S, a_f, area, len(P), "count")
    sv = pb.sign_pattern(P)
    sf, straddle = pb.face_sign_pattern(sv, S)
    in_s = (~straddle.any(axis=1)) & np.all(sf == np.array(ORDERED), axis=1)
    B = pb.barycentric_lattice(m_sub)
    X = np.einsum("qi,fid->fqd", B, P[S])
    sX = pb.sign_pattern(X)
    v = pb.be_violation(a_f[:, None, :], sX)
    floor = 1e-9 * float(np.median(np.linalg.norm(abar, axis=1)))     # analyse_mesh's scale floor
    r = v / np.maximum(np.linalg.norm(a_f, axis=1), floor)[:, None]
    bad = in_s & np.any(r > rel_tol, axis=1)
    h_f = np.max(np.stack([np.linalg.norm(P[S[:, (i + 1) % 3]] - P[S[:, i]], axis=1) for i in range(3)], 1), 1)
    out = {"n_faces_ordered_sector": int(in_s.sum()), "n_bad": int(bad.sum()),
           "n_bad_rel>1e-3": int((in_s & np.any(r > 1e-3, axis=1)).sum())}
    if bad.any():
        idx = np.flatnonzero(bad)
        G = a_f[idx]
        V = P[S[idx]]                                   # (k, 3, 2)
        du = np.min(ray_distance(V.reshape(-1, 2), "uniaxial").reshape(-1, 3), axis=1) / h_f[idx]
        de = np.min(ray_distance(V.reshape(-1, 2), "equibiaxial").reshape(-1, 3), axis=1) / h_f[idx]
        l1 = np.exp(V[:, :, 0])
        rel_face = r[idx].max(axis=1)
        out.update({
            "fails_sigma1_ge_sigma2 (G1<0)": int((G[:, 0] < 0).sum()),
            "fails_sigma2_ge_sigma3 (G3>0)": int((G[:, 1] > 0).sum()),
            "nearest_ray": {"uniaxial": int((du <= de).sum()), "equibiaxial": int((de < du).sum())},
            "dist_to_uniaxial_ray_over_h_max": float(du.max()),
            "dist_to_nearest_ray_over_h_max": float(np.minimum(du, de).max()),
            "lambda1_range": [float(l1.min()), float(l1.max())],
            "max_rel": float(rel_face.max()),
            "faces": [{"face": int(f), "lambda1_vertices": [round(float(x), 4) for x in l1[k]],
                       "G": [float(G[k, 0]), float(G[k, 1])], "rel": float(rel_face[k]),
                       "dist_uniaxial_over_h": float(du[k]), "dist_equibiaxial_over_h": float(de[k])}
                      for k, f in enumerate(idx)]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rel", type=float, default=1e-12)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.ens, "sample_[0-9]*.npz")))
    mean = os.path.join(a.ens, "sample_mean.npz")
    res = {"ens": os.path.abspath(a.ens), "rel_tol": a.rel, "meshes": {}}
    for p in ([mean] if os.path.exists(mean) else []) + files:
        with np.load(p, allow_pickle=False) as d:
            V = np.array(d["vertices"], float)
            S = np.array(d["faces"], np.int64)
            coords = str(d["coords"]) if "coords" in d.files else "stretch"
        if coords != "log_stretch":
            raise SystemExit("%s: coords %r, expected log_stretch" % (p, coords))
        res["meshes"][os.path.basename(p)] = analyse(V[:, :2], S, V[:, 2], a.rel)
        with open(p, "rb") as f:
            res["meshes"][os.path.basename(p)]["sha256"] = hashlib.sha256(f.read()).hexdigest()
    mem = [m for k, m in res["meshes"].items() if k != "sample_mean.npz"]
    if mem:
        nb = np.array([m["n_bad"] for m in mem])
        res["members_summary"] = {
            "n_members": len(mem), "n_bad_min_median_max": [int(nb.min()), float(np.median(nb)), int(nb.max())],
            "dist_to_nearest_ray_over_h_max": max((m.get("dist_to_nearest_ray_over_h_max", 0.0) for m in mem)),
            "lambda1_min": min((m["lambda1_range"][0] for m in mem if "lambda1_range" in m), default=None),
            "lambda1_max": max((m["lambda1_range"][1] for m in mem if "lambda1_range" in m), default=None),
            "max_rel": max((m.get("max_rel", 0.0) for m in mem)),
            "fails_sigma2_ge_sigma3_total": int(sum(m.get("fails_sigma2_ge_sigma3 (G3>0)", 0) for m in mem)),
            "fails_sigma1_ge_sigma2_total": int(sum(m.get("fails_sigma1_ge_sigma2 (G1<0)", 0) for m in mem))}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    m = res["meshes"].get("sample_mean.npz")
    if m:
        print("sample_mean: %d / %d ordered-sector triangles violate (rel > %g)" % (m["n_bad"], m["n_faces_ordered_sector"], a.rel))
        if m["n_bad"]:
            print({k: m[k] for k in m if k != "faces"})
    if mem:
        print("members:", res["members_summary"])
    print("wrote", a.out)
    return res


if __name__ == "__main__":
    main()
