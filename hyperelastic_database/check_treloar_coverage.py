#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_treloar_coverage.py — do all Treloar (1944) points sit on admissible pixels?
===================================================================================

    python check_treloar_coverage.py <db_dir> [--point-set primary|full|legacy_synthetic]
                                     [--legacy-heredoc-points] [--json OUT]

Stand-alone port of the Phase-2 verification heredoc in
scripts/run_v2_wideadmit_finetune.sh (lines 78-121). It loads
<db_dir>/hyperelastic_db.npz, takes the (lambda_1, lambda_3) axes from
``I1_grid`` / ``I2_grid`` (the principal-stretch DB stores them under the
invariant key names) and ``admissibility_mask``, maps every Treloar stretch
lambda onto the grid with the incompressible kinematics

    uniaxial      (lambda, lambda^-1/2)
    pure shear    (lambda, 1/lambda)
    equibiaxial   (lambda, lambda^-2)

snaps to the nearest pixel on each axis (argmin |axis - value|, exactly like
the heredoc) and counts how many points land on an admissible pixel.

Criterion (--criterion):
  in_grid        (default) the point must also lie inside the axes box
                 [lambda1_min, lambda1_max] x [lambda3_min, lambda3_max].
                 Nearest-pixel snapping alone clips a point beyond the axes
                 onto the boundary column (uniaxial lambda = 7.6 lands on
                 the admissible pixel lambda1 = 5.0), so it cannot detect
                 out-of-grid data; such points are reported as ALIASED.
  nearest_pixel  the heredoc criterion (nearest pixel admissible), which
                 reproduces the pre-2026-09-25 counts. It also restores the
                 pre-2026-09-25 output layout: no "criterion" key, per-mode
                 records {n, n_admissible} only, the old per-mode stdout line
                 and the old point-set label, so for the same point set the
                 stdout and the --json file match the old script byte for
                 byte.
Both criteria agree for every point inside the axes, so 'primary',
'legacy_synthetic' and the heredoc lists give the same counts with either.
The old script at commit 64ed05d is --point-set primary --criterion
nearest_pixel; before commit a6f099e (synthetic arrays in treloar_data.py)
it is --point-set legacy_synthetic --criterion nearest_pixel.

Counting convention (same as the heredoc): every entry of every stretch
array is counted, lambda = 1 anchors included, and the result is printed as
``<n_admissible>/<n_total>``, together with the largest admissible stretch
per mode (in_grid layout only).

Point sets (--point-set; all from flow_hyperelastic/treloar_data.py):
  primary           (default) Treloar's 1944 tables restricted to the model
                    grid (TRELOAR_UNIAXIAL / _PURE_SHEAR / _EQUIBIAXIAL):
                    13 + 14 + 12 = 39 points to lambda 4.76 / 4.97 / 3.03.
                    The shipped wide-admit grid gives "39/39".
  full              every loading point of the 1944 tables
                    (TRELOAR_1944_FULL: 25 + 14 + 17 = 56 points, to lambda
                    7.6 / 4.97 / 4.45). The points beyond the grid are
                    reported as FAIL and the exit status is 1 -- expected.
  legacy_synthetic  LEGACY_SYNTHETIC_* (36 + 30 + 24 = 90 points), the
                    arrays that treloar_data.py exported under the TRELOAR_*
                    names before 2026-09-25. They are not Treloar's data;
                    with --criterion nearest_pixel this reproduces the old
                    default run ("90/90", same stdout and JSON).
--legacy-heredoc-points overrides --point-set with the heredoc's own inline
digitisation (28 + 17 + 14 = 59 points) and reproduces its "59/59" line.

Exit status: 0 if every point is admissible, 1 if any is not, 2 on usage or
schema errors (missing file / keys, non-principal-stretch representation).

Python 3.7+, numpy only.
"""
from __future__ import print_function
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_FLOW_DIR = os.path.normpath(os.path.join(_HERE, "..", "flow_hyperelastic"))

MODES = ("uniaxial", "pure_shear", "equibiaxial")

# Inline digitisation carried by scripts/run_v2_wideadmit_finetune.sh
# (lines 89-97), verbatim. Coarser than treloar_data.py; kept only so the
# historical "59/59" line can be reproduced.
LEGACY_HEREDOC_POINTS = {
    "uniaxial":    [1.0, 1.01, 1.02, 1.04, 1.08, 1.10, 1.20, 1.30, 1.40, 1.50, 1.60, 1.70,
                    1.80, 1.90, 2.00, 2.20, 2.40, 2.60, 2.80, 3.00, 3.20, 3.40, 3.60, 3.80,
                    4.00, 4.20, 4.40, 4.60],
    "pure_shear":  [1.0, 1.04, 1.06, 1.08, 1.11, 1.22, 1.33, 1.46, 1.60, 1.89, 2.17, 2.44,
                    2.87, 3.43, 3.76, 4.07, 4.26],
    "equibiaxial": [1.0, 1.04, 1.08, 1.12, 1.14, 1.20, 1.31, 1.42, 1.69, 1.95, 2.20, 2.43,
                    2.58, 2.66],
}


def principal(mode, lam):
    """(lambda_1, lambda_3) of an incompressible stretch along ``mode``."""
    if mode == "uniaxial":
        return lam, 1.0 / np.sqrt(lam)
    if mode == "pure_shear":
        return lam, 1.0 / lam
    if mode == "equibiaxial":
        return lam, 1.0 / (lam * lam)
    raise ValueError(mode)


POINT_SETS = ("primary", "full", "legacy_synthetic")


def treloar_points(legacy=False, point_set="primary"):
    """{mode: [lambda, ...]} and a label naming the source.

    ``legacy=True`` returns the heredoc lists; otherwise ``point_set`` picks
    treloar_data.treloar_dict(point_set) (see the module docstring)."""
    if legacy:
        return ({m: [float(x) for x in LEGACY_HEREDOC_POINTS[m]] for m in MODES},
                "legacy heredoc lists (run_v2_wideadmit_finetune.sh)")
    if point_set not in POINT_SETS:
        raise ValueError("point_set must be one of %s" % (POINT_SETS,))
    if _FLOW_DIR not in sys.path:
        sys.path.insert(0, _FLOW_DIR)
    from treloar_data import treloar_dict
    tables = treloar_dict(point_set)
    pts = {m: [float(x) for x in tables[m]["stretch"]] for m in MODES}
    return pts, "%s [%s]" % (os.path.join(_FLOW_DIR, "treloar_data.py"), point_set)


def load_grid(db_dir):
    """(npz path, lambda1 axis, lambda3 axis, mask, representation or None)."""
    path = os.path.join(db_dir, "hyperelastic_db.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    d = np.load(path)
    L1 = np.asarray(d["I1_grid"], dtype=np.float64)
    L3 = np.asarray(d["I2_grid"], dtype=np.float64)
    mask = np.asarray(d["admissibility_mask"]).astype(bool)
    rep = None
    if "representation" in d.files:
        rep = d["representation"].item()
        if isinstance(rep, bytes):
            rep = rep.decode("utf-8", "replace")
    else:
        meta = os.path.join(db_dir, "metadata.json")
        if os.path.isfile(meta):
            try:
                with open(meta) as f:
                    rep = json.load(f).get("representation")
            except Exception:
                rep = None
    return path, L1, L3, mask, rep


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db_dir", help="directory containing hyperelastic_db.npz")
    ap.add_argument("--point-set", dest="point_set", choices=POINT_SETS,
                    default="primary",
                    help="treloar_data.py point set: 'primary' (default, the "
                         "in-grid 1944 tables), 'full' (all 1944 points) or "
                         "'legacy_synthetic' (the pre-2026-09-25 arrays; "
                         "reproduces the old default run)")
    ap.add_argument("--legacy-heredoc-points", action="store_true",
                    help="use the 59-point inline lists of the shell heredoc "
                         "instead of treloar_data.py (reproduces '59/59')")
    ap.add_argument("--criterion", choices=("in_grid", "nearest_pixel"),
                    default="in_grid",
                    help="'in_grid' (default): inside the axes box AND nearest "
                         "pixel admissible; 'nearest_pixel': the heredoc "
                         "criterion (legacy; misses points beyond the axes)")
    ap.add_argument("--json", default=None, metavar="OUT",
                    help="also write the per-point mapping as JSON")
    args = ap.parse_args(argv)

    try:
        path, L1, L3, mask, rep = load_grid(args.db_dir)
    except (FileNotFoundError, KeyError, OSError, ValueError) as exc:
        print("[verify] ERROR: cannot load grid: %r" % (exc,), file=sys.stderr)
        return 2
    if mask.shape != (L1.size, L3.size):
        print("[verify] ERROR: mask shape %s does not match axes %dx%d"
              % (mask.shape, L1.size, L3.size), file=sys.stderr)
        return 2
    if rep is None:
        print("[verify] WARNING: no 'representation' key in the npz and no "
              "metadata.json; assuming principal_stretch")
    elif rep != "principal_stretch":
        print("[verify] ERROR: representation=%r; the (lambda1, lambda3) "
              "mapping is only meaningful for principal_stretch databases"
              % rep, file=sys.stderr)
        return 2

    print("[verify] db: %s" % path)
    print("[verify] grid shape %dx%d, admissible pixels = %d"
          % (L1.size, L3.size, int(mask.sum())))
    print("[verify] lambda1 range [%.3f, %.3f]" % (L1[0], L1[-1]))
    print("[verify] lambda3 range [%.3f, %.3f]" % (L3[0], L3[-1]))

    try:
        pts, source = treloar_points(args.legacy_heredoc_points, args.point_set)
    except ImportError as exc:
        print("[verify] ERROR: cannot import treloar_data from %s: %s"
              % (_FLOW_DIR, exc), file=sys.stderr)
        return 2
    # --criterion nearest_pixel restores the old output layout (see the
    # module docstring); 'full' has no old counterpart and keeps its label.
    legacy_layout = args.criterion == "nearest_pixel"
    if legacy_layout and not args.legacy_heredoc_points and args.point_set != "full":
        source = os.path.join(_FLOW_DIR, "treloar_data.py")
    print("[verify] point set: %s (%s)" % (
        source, ", ".join("%s %d" % (m, len(pts[m])) for m in MODES)))

    total = 0
    fail = 0
    per_mode = {}
    records = []
    for mode in MODES:
        n_ok = 0
        lam_ok_max = None
        for lam in pts[mode]:
            total += 1
            l1v, l3v = principal(mode, lam)
            i = int(np.argmin(np.abs(L1 - l1v)))
            j = int(np.argmin(np.abs(L3 - l3v)))
            pixel_ok = bool(mask[i, j])
            inside = bool(min(L1[0], L1[-1]) <= l1v <= max(L1[0], L1[-1])
                          and min(L3[0], L3[-1]) <= l3v <= max(L3[0], L3[-1]))
            ok = pixel_ok and (inside or args.criterion == "nearest_pixel")
            rec = {"mode": mode, "lam": lam, "lam1": float(l1v),
                   "lam3": float(l3v), "i": i, "j": j,
                   "pixel_lam1": float(L1[i]), "pixel_lam3": float(L3[j]),
                   "admissible": ok}
            if args.criterion == "in_grid":
                rec["inside_axes"] = inside
            records.append(rec)
            if ok:
                n_ok += 1
                lam_ok_max = lam if lam_ok_max is None else max(lam_ok_max, lam)
            elif pixel_ok:
                fail += 1
                print("[verify]   FAIL %s lam=%s: ALIASED, (%.3f, %.3f) lies "
                      "outside the axes and snaps to the admissible boundary "
                      "pixel (%.3f, %.3f)" % (mode, lam, l1v, l3v, L1[i], L3[j]))
            else:
                fail += 1
                print("[verify]   FAIL %s lam=%s: nearest pixel (%.3f, %.3f) "
                      "not admissible" % (mode, lam, L1[i], L3[j]))
        per_mode[mode] = {"n": len(pts[mode]), "n_admissible": n_ok}
        if legacy_layout:
            print("[verify]   %-12s %d/%d admissible" % (mode, n_ok, len(pts[mode])))
            continue
        per_mode[mode].update(max_admissible_lambda=lam_ok_max,
                              max_lambda=max(pts[mode]) if pts[mode] else None)
        print("[verify]   %-12s %d/%d admissible (largest admissible lambda %s of %s)"
              % (mode, n_ok, len(pts[mode]), lam_ok_max,
                 max(pts[mode]) if pts[mode] else None))
    print("[verify] Treloar coverage: %d/%d pixels admissible" % (total - fail, total))

    if args.json:
        if args.legacy_heredoc_points:
            point_set = "legacy_heredoc"
        elif legacy_layout and args.point_set != "full":
            point_set = "treloar_data"
        else:
            point_set = "treloar_data:" + args.point_set
        out = {
            "db": os.path.abspath(path),
            "grid_shape": [int(L1.size), int(L3.size)],
            "n_admissible_pixels": int(mask.sum()),
            "lambda1_range": [float(L1[0]), float(L1[-1])],
            "lambda3_range": [float(L3[0]), float(L3[-1])],
            "point_set": point_set,
            "per_mode": per_mode,
            "total": total,
            "admissible": total - fail,
            "ok": fail == 0,
            "points": records,
        }
        if not legacy_layout:
            out = dict(list(out.items())[:5] + [("criterion", args.criterion)]
                       + list(out.items())[5:])
        out_dir = os.path.dirname(os.path.abspath(args.json))
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print("[verify] json written to %s" % args.json)

    if fail:
        print("Treloar coverage check failed (%d points outside admissible region)"
              % fail, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
