#!/usr/bin/env python3
"""Example 1 (Paper §6.1–§6.2, Tables 3–4, Fig. 8):
Three-fold cross-validation on Treloar's (1944) vulcanized-rubber dataset,
split-conformal 90% prediction intervals, and 20-member MPM mesh ensemble export.

Prerequisites:
    python download_weights.py

Usage:
    python examples/ex01_treloar_cv_and_meshes.py --device cuda
    python examples/ex01_treloar_cv_and_meshes.py --device cpu --smoke
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FH_DIR = REPO_ROOT / "flow_hyperelastic"


def run_cmd(cmd: list[str], cwd: Path = REPO_ROOT) -> None:
    print("\n$", " ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], cwd=str(cwd), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "ex01_treloar")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--smoke", action="store_true", help="Fast CPU/GPU smoke check with reduced sample/step counts")
    args = ap.parse_args()

    ckpt = args.weights_dir / "canonical" / "checkpoint_selected.pt"
    db = args.weights_dir / "canonical" / "db" / "hyperelastic_db.npz"
    pools = args.weights_dir / "canonical" / "pools"
    for p in (ckpt, db):
        if not p.is_file():
            raise SystemExit(f"Missing {p}. Run `python download_weights.py` first.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ens_dir = args.out_dir / "ensemble_treloar"
    harness_dir = args.out_dir / "harness_T_V"

    # 1. Export the 20-member conditional constitutive mesh ensemble + posterior mean (schema v2)
    n_samples = 4 if args.smoke else 20
    n_steps = 8 if args.smoke else 50
    run_cmd([
        sys.executable, FH_DIR / "generate_rubber_ensemble.py",
        "--checkpoint", ckpt,
        "--db_path", db,
        "--n_samples", str(n_samples),
        "--n_steps", str(n_steps),
        "--output_dir", ens_dir,
        "--device", args.device,
        "--seed", "2026",
        "--treloar_data", "primary",
        "--mesh_coords", "log_stretch",
        "--mesh_schema", "v2",
        "--reference_patch", "mooney",
        "--s3_symmetrize",
        "--s3_mode", "strict",
    ])

    # 2. Run 3-fold interleaved Treloar cross-validation (suite T) + calibration suite V
    common = [
        "--output-root", str(harness_dir),
        "--db-path", str(db),
        "--pools-root", str(pools),
        "--checkpoint", f"ArgonV2FT={ckpt}",
        "--suites", "T" if args.smoke else "T,V",
        "--samplers", "base",
        "--correctors", "none,mesh_ls",
    ]
    if args.smoke:
        common.append("--smoke")

    for phase in ("generate", "post", "report"):
        extra = ["--device", args.device] if phase == "generate" else []
        run_cmd([sys.executable, "experiment_v2.py", "--phase", phase, *extra, *common], cwd=FH_DIR)

    if not args.smoke:
        run_cmd([sys.executable, "analyze_experiment_v2.py", "--run-dir", str(harness_dir)], cwd=FH_DIR)

    print(f"\nDone. Exported meshes in {ens_dir} and CV metrics in {harness_dir}.")


if __name__ == "__main__":
    main()
