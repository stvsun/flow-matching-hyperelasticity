#!/usr/bin/env python3
"""Example 3 (Paper §6.5–§6.6, Tables 7–9, Fig. 11):
In-distribution reconstruction under varying observation density K in {5, 10, 15, 500}
and held-out 13-family synthetic benchmark suites S0 (130 laws, noise-free),
S1 (130 laws, 2% noise), and V (65 calibration laws) with split-conformal UQ.

Prerequisites:
    python download_weights.py

Usage:
    python examples/ex03_synthetic_suites_and_K.py --device cuda
    python examples/ex03_synthetic_suites_and_K.py --device cpu --smoke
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
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "ex03_synthetic")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--smoke", action="store_true", help="Fast smoke verification")
    args = ap.parse_args()

    ckpt = args.weights_dir / "canonical" / "checkpoint_selected.pt"
    db = args.weights_dir / "canonical" / "db" / "hyperelastic_db.npz"
    pools = args.weights_dir / "canonical" / "pools"
    for p in (ckpt, db, pools / "test" / "hyperelastic_db.npz"):
        if not p.is_file():
            raise SystemExit(f"Missing {p}. Run `python download_weights.py` first.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Part A: Observation-density convergence K in {5, 10, 15, 500} (Table 7, Fig. 11)
    k_dir = args.out_dir / "observation_density_K"
    run_cmd([
        sys.executable, FH_DIR / "verify_full_v2.py",
        "--checkpoint", ckpt,
        "--db_path", db,
        "--pool_dir", pools / "test",
        "--output_dir", k_dir,
        "--n_samples", "4" if args.smoke else "32",
        "--n_steps", "6" if args.smoke else "50",
        "--device", args.device,
    ])

    # Part B: Held-out 13-family suites S0, S1, V + split-conformal calibration (Table 8)
    suites_dir = args.out_dir / "suites_S0_S1_V"
    common = [
        "--output-root", str(suites_dir),
        "--db-path", str(db),
        "--pools-root", str(pools),
        "--checkpoint", f"ArgonV2FT={ckpt}",
        "--suites", "S0,S1,V",
        "--samplers", "base",
        "--correctors", "none,mesh_ls",
    ]
    if args.smoke:
        common.append("--smoke")

    for phase in ("generate", "post", "report"):
        extra = ["--device", args.device] if phase == "generate" else []
        run_cmd([sys.executable, "experiment_v2.py", "--phase", phase, *extra, *common], cwd=FH_DIR)

    if not args.smoke:
        run_cmd([sys.executable, "analyze_experiment_v2.py", "--run-dir", str(suites_dir)], cwd=FH_DIR)

    print(f"\nDone. K-convergence in {k_dir} and synthetic suites in {suites_dir}.")


if __name__ == "__main__":
    main()
