"""
make_nh_control_mesh.py
=======================
Exact neo-Hookean control mesh on the grid of a database, written by the
production exporter (generate_rubber_ensemble.export_ensemble_meshes with its
schema-v2 defaults: log-stretch vertices, Mooney reference patch, grid_bs
faces). It is the "NH mesh" control of the Taylor bar (R-10): the same law as
the analytic control, represented on the canonical grid, so that the
difference between the two isolates the mesh representation.

  python Mesh_based_representation/make_nh_control_mesh.py --db <DB.npz> \
      --out_dir <DIR> (--ensemble <ENS_DIR> | --mu0_MPa X)

W = mu0 / 2 (lambda1^2 + lambda2^2 + lambda3^2 - 3) on the database's
admissibility mask (axes I1_2d = lambda1, I2_2d = lambda3). With --ensemble,
mu0 is the ensemble's (ensemble_metadata.json mu0_MPa), and the vertex
coordinates are checked against <ENS>/sample_mean.npz (same pixels, same
(ln lambda1, ln lambda3) columns; exit 3 otherwise). Writes
<DIR>/sample_000.npz and <DIR>/nh_control.json (mu0, grid, check, max
|W/mu0 - NH/mu0| over the vertices after the reference patch).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "flow_hyperelastic"))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nh_W_over_mu0(X1, X3):
    X2 = 1.0 / (X1 * X3)
    return 0.5 * (X1 ** 2 + X2 ** 2 + X3 ** 2 - 3.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", required=True, help="database npz (I1_2d, I2_2d, admissibility_mask)")
    ap.add_argument("--out_dir", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ensemble", help="exported ensemble dir: mu0 from ensemble_metadata.json, vertices checked")
    g.add_argument("--mu0_MPa", type=float)
    a = ap.parse_args(argv)

    db = np.load(a.db)
    X1 = np.asarray(db["I1_2d"], dtype=np.float64)
    X3 = np.asarray(db["I2_2d"], dtype=np.float64)
    mask = np.asarray(db["admissibility_mask"], dtype=bool)
    if a.ensemble:
        em = json.load(open(os.path.join(a.ensemble, "ensemble_metadata.json")))
        mu0_MPa = float(em["mu0_MPa"])
    else:
        mu0_MPa = float(a.mu0_MPa)
    W_MPa = np.where(mask, nh_W_over_mu0(X1, X3) * mu0_MPa, 0.0)

    from generate_rubber_ensemble import export_ensemble_meshes
    os.makedirs(a.out_dir, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        r = export_ensemble_meshes(W_MPa[None], X1, X3, mask, mu0_MPa, a.out_dir, write_mean=False, verbose=False,
                                   extra_meta={"kind_detail": "exact neo-Hookean control", "mu0_MPa": mu0_MPa,
                                               "grid_db": os.path.abspath(a.db)})
    path = r["members"][0]
    m = np.load(path)
    V = np.asarray(m["vertices"], dtype=np.float64)
    ref = nh_W_over_mu0(X1[mask], X3[mask])
    rec = {"mesh": os.path.abspath(path), "mu0_MPa": mu0_MPa, "mu0_Pa_file": float(np.asarray(m["mu0"]).ravel()[0]),
           "mu0_units": str(m["mu0_units"]), "coords": str(m["coords"]), "n_vertices": int(V.shape[0]),
           "db": os.path.abspath(a.db), "db_sha256": _sha256(a.db),
           "max_abs_W_over_mu0_minus_NH": float(np.max(np.abs(V[:, 2] - ref))),
           "max_abs_W_over_mu0_minus_NH_note": "after the exporter's Mooney reference patch"}
    rc = 0
    if a.ensemble:
        e = np.load(os.path.join(a.ensemble, "sample_mean.npz"))
        Ve = np.asarray(e["vertices"], dtype=np.float64)
        same = Ve.shape == V.shape and bool(np.array_equal(Ve[:, :2], V[:, :2]))
        rec.update({"ensemble": os.path.abspath(a.ensemble), "vertices_equal_ensemble_mean": same,
                    "ensemble_mu0_Pa_file": float(np.asarray(e["mu0"]).ravel()[0])})
        if not same:
            rc = 3
    with open(os.path.join(a.out_dir, "nh_control.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec, indent=2))
    if rc:
        print("[error] the control mesh's vertices differ from the ensemble's", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
