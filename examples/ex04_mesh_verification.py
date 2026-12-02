#!/usr/bin/env python3
"""Example 4 (Paper §6.7 & Appendix B, Table 12, Figs. 6, 7, 15):
Constitutive mesh verification (CPU-only; runs out of the box using data/sample_mean.npz):
  1. Mesh h-convergence across N in {32, 48, 64, 96, 128} on uniform ln(lambda) & graded G3 grids
  2. Sector-wise Baker-Ericksen cone preservation (Proposition 2) on the canonical posterior-mean mesh
  3. S3 permutation invariance and inter-element gradient-jump / closed-loop work diagnostics

Usage:
    python examples/ex04_mesh_verification.py
    python examples/ex04_mesh_verification.py --smoke
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FH_DIR = REPO_ROOT / "flow_hyperelastic"
sys.path.insert(0, str(FH_DIR))


def run_cmd(cmd: list[str]) -> None:
    print("\n$", " ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], cwd=str(REPO_ROOT), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ens-dir", type=Path, default=None,
                    help="Optional 20-member ensemble dir (defaults to tracked data/sample_mean.npz)")
    ap.add_argument("--db-path", type=Path, default=REPO_ROOT / "weights" / "canonical" / "db" / "hyperelastic_db.npz",
                    help="Optional canonical DB path for G3 h-convergence family")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "ex04_mesh_verification")
    ap.add_argument("--smoke", action="store_true", help="Quick run with fewer loop steps and grid levels")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Stage an ensemble folder containing sample_mean.npz if --ens-dir was not provided
    if args.ens_dir is not None and args.ens_dir.is_dir():
        ens_dir = args.ens_dir
    else:
        ens_dir = args.out_dir / "_single_mean_ens"
        ens_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "data" / "sample_mean.npz", ens_dir / "sample_mean.npz")

    # 1. Mesh h-convergence (Appendix B, Table 12, Fig. 15)
    h_json = args.out_dir / "h_convergence.json"
    fams = "U,db" if args.db_path.is_file() else "U,G1"
    h_cmd = [
        sys.executable, FH_DIR / "compute_h_convergence.py",
        "--families", fams,
        "--N", "32,64,128" if args.smoke else "32,48,64,96,128",
        "--out", h_json,
    ]
    if args.db_path.is_file():
        h_cmd.extend(["--db_path", args.db_path])
    run_cmd(h_cmd)

    with open(h_json) as f:
        h_data = json.load(f)
    print("\n--- Mesh h-Convergence Summary (tokens) ---")
    for k, v in sorted(h_data.get("tokens", {}).items()):
        print(f"  {k}: {v}")

    # 2. Ordered-sector Baker-Ericksen cone verification on sample_mean.npz (Proposition 2)
    import prop2_logBE as pb  # noqa: E402
    d = np.load(ens_dir / "sample_mean.npz", allow_pickle=False)
    xi = np.asarray(d["vertices"][:, :2], dtype=np.float64)
    w = np.asarray(d["vertices"][:, 2], dtype=np.float64)
    faces = np.asarray(d["faces"], dtype=np.int64)
    a_face, area = pb.face_gradients(xi, faces, w)
    _ = pb.vertex_gradients(faces, a_face, area, len(xi), weights="count")
    tri_xi = xi[faces]
    # Ordered sector: lambda_1 >= lambda_2 >= lambda_3 <=> 2*xi1 + xi3 >= 0 and xi1 + 2*xi3 <= 0
    lf = pb.line_forms(tri_xi)
    in_ord = np.all(lf[:, :, 0] >= -1e-12, axis=1) & np.all(lf[:, :, 1] <= 1e-12, axis=1)
    af_ord = a_face[in_ord]
    be_face_ok = (af_ord[:, 0] >= -1e-12) & (af_ord[:, 1] <= 1e-12) & (af_ord[:, 0] - af_ord[:, 1] >= -1e-12)
    print("\n--- Ordered-Sector Baker-Ericksen Cone Check (sample_mean.npz) ---")
    print(f"  Ordered-sector triangles : {int(in_ord.sum())} / {len(faces)}")
    print(f"  Facet-gradient BE pass   : {int(be_face_ok.sum())} / {int(in_ord.sum())} "
          f"({100.0 * be_face_ok.mean():.2f}%)")

    # 3. S3 permutation invariance check
    sym_json = args.out_dir / "sym_check.json"
    run_cmd([
        sys.executable, FH_DIR / "sym_check.py",
        "--ens_dir", ens_dir,
        "--json", sym_json,
    ])

    # 4. Inter-element gradient jumps, FD mismatch, and closed-loop work residuals
    diag_json = args.out_dir / "mesh_diagnostics.json"
    diag_cmd = [
        sys.executable, FH_DIR / "compute_mesh_diagnostics.py",
        "--ens_dir", ens_dir,
        "--out", diag_json,
        "--workers", "1",
    ]
    if args.smoke:
        diag_cmd.extend(["--n", "50", "--loop_N", "400"])
    run_cmd(diag_cmd)

    print(f"\nDone. All mesh verification reports written to {args.out_dir}.")


if __name__ == "__main__":
    main()
