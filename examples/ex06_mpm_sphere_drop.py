#!/usr/bin/env python3
"""Example 6 (Paper §7.2, Table 12, Figs. 13–14):
3D Explicit GIMP MPM Rubber Sphere Drop & Five-Level Mesh Refinement Study
(R = 3.0 mm, v0 = 20 m/s, Treloar posterior-mean mesh data/sample_mean.npz).

Supports both refinement protocols in Table 12:
  1. --mode eulerian (default): 5-level Eulerian background-grid refinement
     h in {1.00, 0.75, 0.60, 0.50, 0.40} mm (D/h = 6, 8, 10, 12, 15; N_p = 925 -> 14,147)
     at constant CFL = 0.104 (dt = 1.00 -> 0.40 us) to t_end = 0.36 ms.
  2. --mode particle: fixed h = 1.00 mm grid with lower-hemisphere particle subdivision
     s in {1, 2, 3, 4, 5} (N_p = 925 -> 51,269) at dt = 0.10 us to t_end = 0.65 ms.

Usage:
    python examples/ex06_mpm_sphere_drop.py --smoke                # ~1s CPU smoke check (Level 0, 25 steps)
    python examples/ex06_mpm_sphere_drop.py --device torch-cpu     # Full 5-level Eulerian refinement (~1-2 min CPU, ~37s GPU)
    python examples/ex06_mpm_sphere_drop.py --mode particle --device cuda
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MPM_DIR = REPO_ROOT / "mpm"

EULERIAN_LEVELS = [
    # (level, h_m, dt_s)
    (0, 1.00e-3, 1.00e-6),
    (1, 0.75e-3, 0.75e-6),
    (2, 0.60e-3, 0.60e-6),
    (3, 0.50e-3, 0.50e-6),
    (4, 0.40e-3, 0.40e-6),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh-path", type=Path, default=REPO_ROOT / "data" / "sample_mean.npz")
    ap.add_argument("--mode", choices=("eulerian", "particle"), default="eulerian")
    ap.add_argument("--levels", default="0,1,2,3,4", help="Comma-separated level indices (0..4)")
    ap.add_argument("--device", default="torch-cpu", choices=("torch-cpu", "cuda", "cpu"))
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "ex06_sphere_drop")
    ap.add_argument("--smoke", action="store_true", help="Fast Level-0 25-step smoke test")
    args = ap.parse_args()

    req_levels = [0] if args.smoke else [int(x) for x in args.levels.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "eulerian":
        rows = []
        for lvl, h_m, dt_s in EULERIAN_LEVELS:
            if lvl not in req_levels:
                continue
            lvl_out = args.out_dir / f"eulerian_L{lvl}"
            cmd = [
                sys.executable, str(MPM_DIR / "mpm_sphere_refinement_study.py"),
                "--mesh_path", str(args.mesh_path),
                "--out_dir", str(lvl_out),
                "--device", args.device,
                "--levels", "0",
                "--grid_spacing", str(h_m),
                "--dt", str(dt_s),
                "--t_end_ms", "0.36",
                "--n_frames", "19",
                "--vtk_levels", "none",
            ]
            if args.smoke:
                cmd.extend(["--max_steps", "25"])
            print("\n$", " ".join(cmd))
            subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

            with open(lvl_out / "level_0" / "meta.json") as f:
                meta = json.load(f)
            rows.append((lvl, h_m * 1e3, meta))

        print("\n=== Sphere-Drop Eulerian Grid Refinement Summary (Table 12) ===")
        print(f"{'Lvl':>3s}  {'h (mm)':>6s}  {'N_p':>6s}  {'F_peak (N)':>10s}  "
              f"{'sig_yy_ctr (MPa)':>16s}  {'e':>7s}  {'Time (s)':>8s}")
        for lvl, h_mm, m in rows:
            f_pk = float(m.get("peak_F_momentum_N", 0.0))
            s_ctr_pa = m.get("peak_sig_yy_axis_contact_Pa") or m.get("peak_sig_yy_axis_Pa") or 0.0
            s_ctr = abs(float(s_ctr_pa)) / 1e6
            rest = m.get("restitution_cm")
            rest_s = f"{rest:.4f}" if isinstance(rest, (int, float)) else "n/a"
            wt = float(m.get("timing", {}).get("loop_s", m.get("wall_time_s", 0.0)))
            print(f"{lvl:3d}  {h_mm:6.2f}  {int(m['n_particles']):6d}  {f_pk:10.2f}  "
                  f"{s_ctr:16.2f}  {rest_s:>7s}  {wt:8.2f}")
    else:
        part_out = args.out_dir / "particle_subdivision"
        lvl_str = ",".join(str(x) for x in req_levels)
        cmd = [
            sys.executable, str(MPM_DIR / "mpm_sphere_refinement_study.py"),
            "--mesh_path", str(args.mesh_path),
            "--out_dir", str(part_out),
            "--device", args.device,
            "--levels", lvl_str,
            "--grid_spacing", "0.001",
            "--dt", "1e-7",
            "--t_end_ms", "0.65",
            "--n_frames", "26",
            "--vtk_levels", "none",
        ]
        if args.smoke:
            cmd.extend(["--max_steps", "25"])
        print("\n$", " ".join(cmd))
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


if __name__ == "__main__":
    main()
