"""
Does the training prior contain the target material at its true normalisation?

Compares the distribution of normalised path stress P/mu0 over the database
samples with the measured material's P/mu0 under a given shear-modulus
estimate, and reports the percentile the material occupies. A material sitting
at the 0th percentile is outside the prior's support: no amount of conditioning
reaches it, and the model must extrapolate.

  python -m diag.prior_coverage --db <npz> --mu0 0.309 0.44 [--lams 1.5 2.0 2.5 3.0]
                                [--point-set legacy|primary|full] [--json out.json]

--point-set  the measured tables: 'legacy' (default; the module constants
             TRELOAR_UNIAXIAL, ..., the in-grid subsets of the legacy grid),
             'primary' (Treloar's primary 1944 tables restricted to the --db grid,
             treloar_data.treloar_dict('primary', grid=<db>), the points the
             harness uses) or 'full' (the whole primary tables). A stretch beyond
             the largest point of the set is skipped (no extrapolation).
The JSON also records the smallest and largest database value at each stretch
(the envelope of the prior), whether the measured value lies inside it and,
when the database has model_family, how many rows of each family lie below it
(named by the curation ids, treloar_cv.FAMILY_NAMES).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import treloar_data as td  # noqa: E402
from treloar_data import TRELOAR_UNIAXIAL, TRELOAR_PURE_SHEAR, TRELOAR_EQUIBIAXIAL  # noqa: E402

MEASURED = {"uniaxial": TRELOAR_UNIAXIAL, "pure_shear": TRELOAR_PURE_SHEAR,
            "equibiaxial": TRELOAR_EQUIBIAXIAL}


def measured_tables(point_set, db=None):
    """Mode-keyed Treloar tables of ``point_set`` (see the module docstring)."""
    if point_set == "legacy":
        return dict(MEASURED)
    if point_set == "full":
        return td.treloar_dict("full")
    if point_set == "primary":
        if db is None:
            raise ValueError("--point-set primary needs the database grid")
        grid = (np.asarray(db["I1_grid"], float), np.asarray(db["I2_grid"], float),
                np.asarray(db["admissibility_mask"], bool))
        return td.treloar_dict("primary", grid=grid)
    raise ValueError("point_set must be legacy, primary or full, not %r" % (point_set,))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--mu0", type=float, nargs="+", default=[0.309, 0.44])
    ap.add_argument("--lams", type=float, nargs="+", default=[1.5, 2.0, 2.5, 3.0, 4.0])
    ap.add_argument("--point-set", dest="point_set", default="legacy", choices=("legacy", "primary", "full"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    d = np.load(a.db)
    meas = measured_tables(a.point_set, d)
    fam = np.asarray(d["model_family"]).astype(int) if "model_family" in d.files else None
    from treloar_cv import FAMILY_NAMES    # the curation's family ids
    fam_names = dict(enumerate(FAMILY_NAMES))
    tbl = {m: (d[f"{m}_path_lams"], d[f"{m}_P_normalized"]) for m in MEASURED}
    print(f"Treloar tables: {a.point_set} (points per mode: "
          + ", ".join(f"{m} {len(meas[m]['stretch'])}" for m in MEASURED) + ")")
    hdr = f"  {'mode':<12} {'lam':>5} | {'DB 5th':>8} {'DB 50th':>8} {'DB 95th':>8} |" + \
          "".join(f" {'P/'+str(mu):>10} {'pctile':>7} |" for mu in a.mu0)
    print(f"Normalised stress P/mu0: prior ({tbl['uniaxial'][1].shape[0]} samples) vs the measured material")
    print(hdr)
    rows = []
    for mode, (lams, P) in tbl.items():
        t = meas[mode]
        for lam_t in a.lams:
            if lam_t > float(np.max(t["stretch"])):
                continue
            k = int(np.argmin(np.abs(np.asarray(lams) - lam_t)))
            fin = np.isfinite(P[:, k])
            col = P[fin, k]
            Pt = float(np.interp(lam_t, t["stretch"], t["stress"]))
            line = f"  {mode:<12} {lams[k]:>5.2f} | {np.percentile(col,5):>8.2f} {np.percentile(col,50):>8.2f} {np.percentile(col,95):>8.2f} |"
            rec = {"mode": mode, "lam": float(lams[k]), "lam_requested": float(lam_t),
                   "measured_P_MPa": Pt, "point_set": a.point_set, "n_rows": int(col.size),
                   "db_min": float(col.min()), "db_max": float(col.max()),
                   "db_p5": float(np.percentile(col, 5)), "db_p50": float(np.percentile(col, 50)),
                   "db_p95": float(np.percentile(col, 95)), "measured": {}}
            for mu in a.mu0:
                v = Pt / mu; pct = float((col < v).mean() * 100)
                line += f" {v:>10.2f} {pct:>6.0f}% |"
                rec["measured"][str(mu)] = {"normalised_stress": v, "percentile": pct,
                                            "inside_envelope": bool(col.min() <= v <= col.max())}
                if fam is not None:
                    fb = fam[fin][col < v]
                    rec["measured"][str(mu)]["rows_below_by_family"] = {
                        fam_names.get(int(f), str(int(f))): int((fb == f).sum()) for f in np.unique(fb)}
            print(line); rows.append(rec)
    if a.json:
        import json
        json.dump(rows, open(a.json, "w"), indent=1)
    return rows


if __name__ == "__main__":
    main()
