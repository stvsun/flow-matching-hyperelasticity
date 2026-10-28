"""
Portable end-to-end pipeline test.

Tests everything except model training/inference:
1. Create synthetic experimental data from a known model
2. Convert to grid observations
3. Build a constitutive mesh from known W(I1, I2)
4. Query mesh-derived stresses
5. Compare against analytical ground truth

Run:
  python test_pipeline.py --no-plot
  python test_pipeline.py --db_path ../../mesh_based_elasticity/hyperelastic_db.npz --out_dir /tmp/pipeline_test

--db_path defaults to the first existing database of the candidate list of
test_refactor_verification.py (the tracked mesh_based_elasticity/hyperelastic_db.npz
included); without one the test is skipped (exit 0). --out_dir defaults to a
fresh temporary directory (nothing is written inside the repository).
VandV/test_package_scripts.py runs run_pipeline_test in-process.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

from experimental_data import ExperimentalDataConverter
from mesh_output import (
    build_structured_mesh,
    save_mesh_ply,
    save_mesh_vtk,
    compute_stress_from_W_grid,
    ConstitutiveMeshModel,
)


class MooneyRivlinRef:
    """Analytical incompressible Mooney-Rivlin reference model."""

    def __init__(self, C1=0.5, C2=0.1):
        self.C1 = float(C1)
        self.C2 = float(C2)

    def shear_modulus(self):
        return 2.0 * (self.C1 + self.C2)

    def W(self, I1, I2):
        return self.C1 * (I1 - 3.0) + self.C2 * (I2 - 3.0)


def run_pipeline_test(db_path, out_dir, no_plot=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("TEST 1: Synthetic experimental data generation")
    print("=" * 60)

    model_true = MooneyRivlinRef(C1=0.5, C2=0.1)
    mu0_true = model_true.shear_modulus()
    print(f"True model: Mooney-Rivlin, C1=0.5, C2=0.1, mu0={mu0_true:.4f} MPa")

    lam_exp = np.array([1.0, 1.1, 1.3, 1.5, 2.0, 2.5], dtype=np.float64)
    dI1_dlam = 2 * lam_exp - 2.0 / lam_exp**2
    dI2_dlam = 2.0 - 2.0 / lam_exp**3
    P_exp = model_true.C1 * dI1_dlam + model_true.C2 * dI2_dlam

    print("\n" + "=" * 60)
    print("TEST 2: Convert to grid observations")
    print("=" * 60)

    norm_params = {"w_mean": 0.0, "w_std": 1.0, "transform_log": False}
    converter = ExperimentalDataConverter(str(db_path), norm_params)
    obs = converter.from_uniaxial(stretch=lam_exp, stress=P_exp, stress_type="nominal")

    print(f"Observations mapped: N={obs['n_observations']}, mu0_est={obs['mu0']:.4f}")

    print("\n" + "=" * 60)
    print("TEST 3: Multiple experiment types")
    print("=" * 60)

    lam_shear = np.array([1.0, 1.2, 1.5, 2.0], dtype=np.float64)
    dI1_dlam_s = 2 * lam_shear - 2 / lam_shear**3
    P_shear = (model_true.C1 + model_true.C2) * dI1_dlam_s

    obs_multi = converter.from_multiple_tests(
        [
            {
                "mode": "uniaxial",
                "stretch": lam_exp,
                "stress": P_exp,
                "stress_type": "nominal",
            },
            {
                "mode": "pure_shear",
                "stretch": lam_shear,
                "stress": P_shear,
                "stress_type": "nominal",
            },
        ]
    )
    print(f"Combined observations: {obs_multi['n_observations']}")

    print("\n" + "=" * 60)
    print("TEST 4: Build constitutive mesh")
    print("=" * 60)

    db = np.load(db_path)
    I1_2d = db["I1_2d"]
    I2_2d = db["I2_2d"]
    mask = db["admissibility_mask"]
    I1_flat = db["I1_flat"]
    I2_flat = db["I2_flat"]

    W_true_2d = np.zeros_like(I1_2d)
    W_true_2d[mask] = model_true.W(I1_flat, I2_flat)

    vertices, faces = build_structured_mesh(I1_2d, I2_2d, W_true_2d, mask)
    print(f"Structured mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces")

    save_mesh_ply(str(out_dir / "true_model.ply"), vertices, faces)
    save_mesh_vtk(str(out_dir / "true_model.vtk"), vertices, faces, scalar_data={"W": vertices[:, 2]})

    print("\n" + "=" * 60)
    print("TEST 5: Stress prediction from mesh")
    print("=" * 60)

    cmm = ConstitutiveMeshModel(vertices, faces, mu0=mu0_true)

    lam_test = np.linspace(1.01, 2.5, 30)
    I1_test = lam_test**2 + 2.0 / lam_test
    I2_test = 2.0 * lam_test + 1.0 / lam_test**2

    W_query, dW1_query, dW2_query = cmm.query(I1_test, I2_test)

    W_true_test = model_true.W(I1_test, I2_test)
    dW1_true = model_true.C1 * np.ones_like(I1_test)
    dW2_true = model_true.C2 * np.ones_like(I2_test)

    P_from_mesh = dW1_query * (2 * lam_test - 2 / lam_test**2) + dW2_query * (2 - 2 / lam_test**3)
    P_true_test = model_true.C1 * (2 * lam_test - 2 / lam_test**2) + model_true.C2 * (2 - 2 / lam_test**3)

    w_err = float(np.max(np.abs(W_query - W_true_test)))
    dw1_err = float(np.max(np.abs(dW1_query - dW1_true)))
    dw2_err = float(np.max(np.abs(dW2_query - dW2_true)))
    p_rel_err = float(np.max(np.abs(P_from_mesh - P_true_test) / (np.abs(P_true_test) + 1e-12)))

    print(f"W max abs err: {w_err:.6e}")
    print(f"dW/dI1 max abs err: {dw1_err:.6e}")
    print(f"dW/dI2 max abs err: {dw2_err:.6e}")
    print(f"P max rel err: {p_rel_err:.6e}")

    assert w_err < 1e-1, f"W error too high: {w_err}"
    assert dw1_err < 2e-1, f"dW/dI1 error too high: {dw1_err}"
    assert dw2_err < 2e-1, f"dW/dI2 error too high: {dw2_err}"
    assert p_rel_err < 2e-1, f"P relative error too high: {p_rel_err}"

    print("\n" + "=" * 60)
    print("TEST 6: Cauchy stress from deformation gradient")
    print("=" * 60)

    lam_test_F = 1.5
    F = np.diag([lam_test_F, 1.0 / np.sqrt(lam_test_F), 1.0 / np.sqrt(lam_test_F)])
    sigma_dev = cmm.evaluate_stress(F)

    B = F @ F.T
    I1_F = np.trace(B)
    sigma_true = 2 * (model_true.C1 * B + model_true.C2 * (I1_F * B - B @ B))
    sigma_true_dev = sigma_true - np.trace(sigma_true) / 3 * np.eye(3)
    sigma_err = float(np.max(np.abs(sigma_dev - sigma_true_dev)))
    print(f"sigma_dev max abs err: {sigma_err:.6e}")
    assert sigma_err < 2e-1, f"Cauchy stress error too high: {sigma_err}"

    if not no_plot:
        print("\n" + "=" * 60)
        print("TEST 7: Visualization")
        print("=" * 60)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

        W_plot = np.copy(W_true_2d)
        W_plot[~mask] = np.nan

        cf = axes[0].contourf(I1_2d, I2_2d, W_plot, levels=20, cmap="viridis")
        plt.colorbar(cf, ax=axes[0], label="W")
        axes[0].set_title("True W(I1, I2)")

        dW_dI1, dW_dI2 = compute_stress_from_W_grid(W_true_2d, I1_2d, I2_2d, mask)
        dW1_plot = np.copy(dW_dI1)
        dW1_plot[~mask] = np.nan
        cf = axes[1].contourf(I1_2d, I2_2d, dW1_plot, levels=20, cmap="coolwarm")
        plt.colorbar(cf, ax=axes[1], label="dW/dI1")
        axes[1].set_title("dW/dI1")

        axes[2].plot(lam_test, P_true_test, "k-", label="true")
        axes[2].plot(lam_test, P_from_mesh, "r--", label="mesh")
        axes[2].set_title("Uniaxial stress")
        axes[2].legend()

        fig.tight_layout()
        fig.savefig(out_dir / "pipeline_validation.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_dir / 'pipeline_validation.png'}")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)


_REPO_ROOT = Path(__file__).resolve().parents[2]  # MPM_integrated_solver
DB_CANDIDATES = [   # same list as test_refactor_verification.py
    _REPO_ROOT / "flow_hyperelastic_v2" / "hyperelastic_database" / "hyperelastic_db.npz",
    _REPO_ROOT / "mesh_based_elasticity" / "hyperelastic_db.npz",
    Path(__file__).resolve().parents[1] / "hyperelastic_database" / "hyperelastic_db.npz",
]


def default_db_path():
    """First existing candidate database, or None."""
    return next((c for c in DB_CANDIDATES if c.exists()), None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Portable flow-hyperelastic pipeline test")
    parser.add_argument(
        "--db_path",
        type=Path,
        default=None,
        help="Path to hyperelastic_db.npz (default: first existing of "
             + ", ".join(str(c) for c in DB_CANDIDATES) + ")",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Directory for mesh and optional plots (default: a new temporary directory)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip visualization output (no matplotlib required)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    db_path = args.db_path or default_db_path()
    if db_path is None:
        print("SKIPPED: no hyperelastic_db.npz found in "
              + ", ".join(str(c) for c in DB_CANDIDATES) + " (pass --db_path)")
        return 0
    out_dir = args.out_dir or Path(tempfile.mkdtemp(prefix="pipeline_test_"))
    print(f"database: {db_path}\noutput:   {out_dir}")
    run_pipeline_test(db_path, out_dir, no_plot=args.no_plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
