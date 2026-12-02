#!/usr/bin/env python3
"""Example 2 (Paper §6.3–§6.4, Tables 5–6, Figs. 9–10):
Zero-retraining synthetic Yeoh transfer tests under shifted stiffness and strong cubic hardening:
  - Polyurea     (mu0 = 5.00 MPa, C30/mu0 = 251x training Yeoh center)
  - Polyurethane (mu0 = 1.50 MPa, C30/mu0 = 279x training Yeoh center)

Prerequisites:
    python download_weights.py

Usage:
    python examples/ex02_ood_yeoh_transfer.py --device cuda
    python examples/ex02_ood_yeoh_transfer.py --device cpu --smoke
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FH_DIR = REPO_ROOT / "flow_hyperelastic"
SPECS_DIR = REPO_ROOT / "examples" / "specs"


def run_cmd(cmd: list[str], cwd: Path = REPO_ROOT) -> None:
    print("\n$", " ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], cwd=str(cwd), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "ex02_ood_yeoh")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--smoke", action="store_true", help="Fast 4-member / 4-step software check")
    args = ap.parse_args()

    ckpt = args.weights_dir / "canonical" / "checkpoint_selected.pt"
    db = args.weights_dir / "canonical" / "db" / "hyperelastic_db.npz"
    for p in (ckpt, db):
        if not p.is_file():
            raise SystemExit(f"Missing {p}. Run `python download_weights.py` first.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    common = [
        "--output-root", str(args.out_dir),
        "--db-path", str(db),
        "--checkpoint", f"ArgonV2FT={ckpt}",
        "--suites", "X",
        "--custom-case", f"polyurea={SPECS_DIR / 'polyurea_yeoh.json'}",
        "--custom-case", f"polyurethane={SPECS_DIR / 'polyurethane_yeoh.json'}",
        "--samplers", "base",
        "--correctors", "none",
    ]
    if args.smoke:
        common.append("--smoke")

    for phase in ("generate", "post", "report"):
        extra = ["--device", args.device] if phase == "generate" else []
        run_cmd([sys.executable, "experiment_v2.py", "--phase", phase, *extra, *common], cwd=FH_DIR)

    print(f"\nDone. OOD transfer tables and metrics written to {args.out_dir}.")


if __name__ == "__main__":
    main()
