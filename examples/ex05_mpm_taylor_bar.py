#!/usr/bin/env python3
"""Example 5 (Paper §7.1, Tables 10–11, Fig. 12):
3D Quarter-Symmetric Explicit GIMP MPM Rubber Taylor-Bar Impact (v0 = 30 m/s).

Runs on the tracked canonical posterior-mean mesh (data/sample_mean.npz) out of the box,
alongside the same-solver analytical Neo-Hookean control. Pass --ensemble to run all
20 posterior members + exact Neo-Hookean mesh control for full Table 11 UQ statistics.

Usage:
    python examples/ex05_mpm_taylor_bar.py --smoke                # ~2s CPU smoke run (50 steps)
    python examples/ex05_mpm_taylor_bar.py --device torch-cpu     # Full 5,000-step bar + NH control
    python examples/ex05_mpm_taylor_bar.py --device cuda --ensemble weights/argon_v2_G3_s2027_ft3600/ens_argon_v2_G3_s2027_ft3600
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MPM_DIR = REPO_ROOT / "mpm"
FH_DIR = REPO_ROOT / "flow_hyperelastic"
for _p in (MPM_DIR, FH_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


class AnalyticNeoHookean:
    """Exact decoupled compressible Neo-Hookean control:
    W(F) = (mu0/2)(tr B_bar - 3) + (K/2)(J - 1)^2."""

    def __init__(self, mu0_Pa: float, K_Pa: float):
        self.mu = float(mu0_Pa)
        self.mu0 = float(mu0_Pa)
        self.K = float(K_Pa)
        self.isochoric = True
        self.degenerate_tol = 0.0
        self.blend = "analytic"
        self.coords = "analytic"
        self.mesh_info = {
            "mu0_Pa": self.mu,
            "mu0_file_value": self.mu,
            "K_Pa": self.K,
            "K_over_mu0": self.K / self.mu,
            "mesh_path": "analytic_neo_hookean",
            "mu0_units": "Pa",
            "mu0_units_source": "analytic",
            "coords": "analytic",
            "out_of_hull": "n/a",
            "blend": "analytic",
        }

    def _bbar(self, F: np.ndarray):
        J = np.linalg.det(F)
        B = np.einsum("nik,njk->nij", F, F) * (J ** (-2.0 / 3.0))[:, None, None]
        return J, B

    def cauchy_stress_batch(self, F: np.ndarray) -> np.ndarray:
        J, B = self._bbar(F)
        eye = np.eye(3)
        dev = B - (np.trace(B, axis1=1, axis2=2) / 3.0)[:, None, None] * eye
        return (self.mu / J)[:, None, None] * dev + (self.K * (J - 1.0))[:, None, None] * eye

    def strain_energy_batch(self, F: np.ndarray) -> np.ndarray:
        J, B = self._bbar(F)
        return 0.5 * self.mu * (np.trace(B, axis1=1, axis2=2) - 3.0) + 0.5 * self.K * (J - 1.0) ** 2


def run_analytic_nh_taylor(mesh_ref: Path, out_dir: Path, mu0_Pa: float,
                           num_steps: int, dt: float, device: str) -> dict:
    import mpm_models_3d_hyperelastic as mm
    import mpm_rubber_taylor_bar as tb

    orig_loader = mm.load_flow_mesh_model
    mm.load_flow_mesh_model = lambda config, K, principal=True: AnalyticNeoHookean(mu0_Pa, K)
    try:
        t_args = tb.parse_args([
            "--mesh_path", str(mesh_ref),
            "--out_dir", str(out_dir),
            "--grid_spacing", "0.0005",
            "--dt", str(dt),
            "--num_steps", str(num_steps),
            "--no_vtk",
            "--log_F",
            "--device", device,
        ])
        return tb.run_taylor_bar(t_args)
    finally:
        mm.load_flow_mesh_model = orig_loader


def peak_wall_force_N(qoi_npz: Path, window_us: float = 2.0) -> float:
    d = np.load(qoi_npz)
    t = d["momentum_t_s"]
    py = d["momentum_Ns"][:, 1]
    dt = float(t[1] - t[0])
    win = min(len(py) - 1, max(1, int(round(window_us * 1e-6 / dt))))
    return float(np.max((py[win:] - py[:-win]) / (win * dt)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh-path", type=Path, default=REPO_ROOT / "data" / "sample_mean.npz",
                    help="Constitutive mesh .npz (default: canonical posterior mean data/sample_mean.npz)")
    ap.add_argument("--ensemble", type=Path, default=None,
                    help="Optional directory with sample_000..019.npz for full 20-member ensemble UQ")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "ex05_taylor_bar")
    ap.add_argument("--device", default="torch-cpu", choices=("torch-cpu", "cuda", "cpu"))
    ap.add_argument("--dt", type=float, default=2e-8)
    ap.add_argument("--num-steps", type=int, default=5000)
    ap.add_argument("--smoke", action="store_true", help="Fast 50-step verification on CPU/GPU")
    args = ap.parse_args()

    num_steps = 50 if args.smoke else args.num_steps
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mean_out = args.out_dir / "flow_set" / "mean"
    mean_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(MPM_DIR / "mpm_rubber_taylor_bar.py"),
        "--mesh_path", str(args.mesh_path),
        "--out_dir", str(mean_out),
        "--grid_spacing", "0.0005",
        "--dt", str(args.dt),
        "--num_steps", str(num_steps),
        "--no_vtk",
        "--log_F",
        "--device", args.device,
    ]
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    with open(mean_out / "meta.json") as f:
        mean_meta = json.load(f)
    mu0_Pa = float(mean_meta["material"]["mu0_Pa"])

    # Run same-solver analytical Neo-Hookean control
    nh_out = args.out_dir / "refs" / "nh_analytic"
    nh_out.mkdir(parents=True, exist_ok=True)
    print(f"\nRunning same-solver analytical Neo-Hookean control (mu0 = {mu0_Pa / 1e6:.4f} MPa) ...")
    nh_meta = run_analytic_nh_taylor(args.mesh_path, nh_out, mu0_Pa, num_steps, args.dt, args.device)

    f_flow = peak_wall_force_N(mean_out / "qoi.npz")
    f_nh = peak_wall_force_N(nh_out / "qoi.npz")
    print("\n=== Taylor-Bar Impact Comparison (Quarter Model, v0 = 30 m/s) ===")
    print(f"  Flow Mean Mesh : peak |sigma|_max = {mean_meta['peak_sigma_max_Pa']/1e6:.3f} MPa, "
          f"peak F_wall = {f_flow:.2f} N, d_max = {mean_meta['d_max_m']*1e6:.2f} um")
    print(f"  Analytic NH    : peak |sigma|_max = {nh_meta['peak_sigma_max_Pa']/1e6:.3f} MPa, "
          f"peak F_wall = {f_nh:.2f} N, d_max = {nh_meta['d_max_m']*1e6:.2f} um")

    if args.ensemble is not None and args.ensemble.is_dir():
        members = sorted(args.ensemble.glob("sample_[0-9][0-9][0-9].npz"))
        for m in members:
            idx = m.stem.replace("sample_", "")
            m_out = args.out_dir / "flow_set" / idx
            m_out.mkdir(parents=True, exist_ok=True)
            subprocess.run([
                sys.executable, str(MPM_DIR / "mpm_rubber_taylor_bar.py"),
                "--mesh_path", str(m),
                "--out_dir", str(m_out),
                "--grid_spacing", "0.0005",
                "--dt", str(args.dt),
                "--num_steps", str(num_steps),
                "--no_vtk",
                "--log_F",
                "--device", args.device,
            ], cwd=str(REPO_ROOT), check=True)
        subprocess.run([
            sys.executable, str(MPM_DIR / "analyze_taylor_ensemble.py"),
            "--root", str(args.out_dir),
            "--sets", "flow_set",
            "--primary", "flow_set",
            "--ref", f"nh_analytic={nh_out}",
            "--out", str(args.out_dir / "taylor_ensemble_summary.json"),
        ], cwd=str(REPO_ROOT), check=True)


if __name__ == "__main__":
    main()
