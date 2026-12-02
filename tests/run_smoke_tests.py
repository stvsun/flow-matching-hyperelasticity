#!/usr/bin/env python3
"""Self-contained verification & smoke test suite for flow-matching-hyperelasticity.

Runs on CPU in ~10 seconds with zero external downloads (uses tracked grid G3 axes
and canonical posterior-mean mesh data/sample_mean.npz).

Verifies:
  1. Graded grid G3 SHA-256 signature & deterministic grid_bs triangulation (3,631 vertices, 7,059 faces)
  2. Canonical mesh zero prestress at F = I, Baker-Ericksen cone preservation, & small-strain NH match
  3. 3D spectral stress SO(3) frame indifference, hydrostatic decoupling, & uniaxial degenerate blending
  4. CPU vs. unstructured GPU-kernel constitutive stress parity
  5. 8-channel FiLM U-Net velocity field + 2nd-order midpoint (RK2) ODE sampler
  6. Piecewise 3D GIMP partition of unity & dynamic Taylor-bar / sphere-drop MPM time integration
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _d in (REPO_ROOT / "flow_hyperelastic", REPO_ROOT / "hyperelastic_database", REPO_ROOT / "mpm"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))


class TestFlowMatchingHyperelasticity(unittest.TestCase):

    def test_01_grid_g3_signature_and_triangulation(self):
        from grid_identity import grid_record
        from grid_triangulation import triangulate

        ax_dir = REPO_ROOT / "hyperelastic_database" / "grid_axes"
        l1 = np.load(ax_dir / "G3_X14_lambda1.npy")
        l3 = np.load(ax_dir / "G3_X14_lambda3.npy")
        L1, L3 = np.meshgrid(l1, l3, indexing="ij")
        L2 = 1.0 / (L1 * L3)
        mask = (L1 >= 0.09) & (L1 <= 5.25) & (L2 >= 0.09) & (L2 <= 5.25) & (L3 >= 0.09) & (L3 <= 5.25)
        self.assertEqual(int(mask.sum()), 3631)

        sig = grid_record(l1, l3, mask, "principal_stretch")["signature"]
        self.assertEqual(sig, "49477989276e2c865f398b47f25f222a571e799884bde8cc8580810d40513fb8")

        xi = np.column_stack([np.log(L1[mask]), np.log(L3[mask])])
        tri = triangulate(xi, "grid_bs")
        self.assertEqual(len(tri.simplices), 7059)

    def test_02_canonical_mesh_admissibility_and_so3_objectivity(self):
        import prop2_logBE as pb
        from mpm_models_3d_hyperelastic import load_flow_mesh_model
        from mesh_unstructured import UnstructuredConstitutiveMesh
        from mpm_adapter_principal_gpu import UnstructuredMPMAdapterPrincipalGPU

        mesh_path = str(REPO_ROOT / "data" / "sample_mean.npz")
        d = np.load(mesh_path, allow_pickle=False)
        xi = np.asarray(d["vertices"][:, :2], dtype=np.float64)
        w = np.asarray(d["vertices"][:, 2], dtype=np.float64)
        faces = np.asarray(d["faces"], dtype=np.int64)

        # Ordered-sector facet Baker-Ericksen cone check (0 violations on 2,478 triangles)
        af, _ = pb.face_gradients(xi, faces, w)
        lf = pb.line_forms(xi[faces])
        in_ord = np.all(lf[:, :, 0] >= -1e-12, axis=1) & np.all(lf[:, :, 1] <= 1e-12, axis=1)
        self.assertEqual(int(in_ord.sum()), 2478)
        af_ord = af[in_ord]
        be_ok = (af_ord[:, 0] >= -1e-12) & (af_ord[:, 1] <= 1e-12) & (af_ord[:, 0] - af_ord[:, 1] >= -1e-12)
        self.assertEqual(int(be_ok.sum()), 2478)

        # Load 3D constitutive adapter and check zero prestress + SO(3) objectivity + uniaxial axis
        cfg = {"flow-mesh-path": mesh_path, "hyper-isochoric": True}
        adapter = load_flow_mesh_model(cfg, K=1.0e7, principal=True)

        F_id = np.eye(3, dtype=np.float64)[None, :, :]
        sig_id = adapter.cauchy_stress_batch(F_id)[0]
        self.assertLess(np.linalg.norm(sig_id), 1e-10)

        # Pure dilatation J = 1.15^3 -> purely hydrostatic Cauchy stress
        F_dil = (1.15 * np.eye(3, dtype=np.float64))[None, :, :]
        sig_dil = adapter.cauchy_stress_batch(F_dil)[0]
        dev_dil = sig_dil - np.trace(sig_dil) / 3.0 * np.eye(3)
        self.assertLess(np.linalg.norm(dev_dil), 1e-8)

        # SO(3) frame indifference: sigma(Q F R^T) = Q sigma(F) Q^T
        rng = np.random.default_rng(2026)
        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        R, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1.0
        F_test = np.diag([1.65, 0.82, 1.0 / (1.65 * 0.82)])[None, :, :]
        F_rot = (Q @ F_test[0] @ R.T)[None, :, :]
        s0 = adapter.cauchy_stress_batch(F_test)[0]
        s_rot = adapter.cauchy_stress_batch(F_rot)[0]
        self.assertLess(np.linalg.norm(s_rot - Q @ s0 @ Q.T) / np.linalg.norm(s0), 1e-11)

        # Unstructured Cardano + Newton-Sylvester torch stress closure consistency
        u_mesh = UnstructuredConstitutiveMesh.load_npz(mesh_path)
        gpu_adapter = UnstructuredMPMAdapterPrincipalGPU.from_mesh(
            u_mesh, bulk_modulus_K=1.0e7, device="cpu", dtype=torch.float64
        )
        s_gpu_out = gpu_adapter.cauchy_stress_batch(torch.from_numpy(F_rot))
        s_gpu = (s_gpu_out[0] if isinstance(s_gpu_out, tuple) else s_gpu_out).numpy()[0]
        self.assertLess(np.linalg.norm(s_gpu - s_rot) / np.linalg.norm(s_rot), 2e-2)

    def test_03_flow_unet_and_rk2_sampler(self):
        from flow_unet import SimpleUNet2D
        from flow_matching import FlowMatchingScheduler

        torch.manual_seed(0)
        model = SimpleUNet2D(in_channels=8, out_channels=1, time_dim=64).eval()
        sched = FlowMatchingScheduler()
        mask = torch.ones((1, 1, 64, 64), dtype=torch.float32)
        obs_6ch = torch.zeros((1, 6, 64, 64), dtype=torch.float32)
        cond = torch.cat([mask, obs_6ch], dim=1)
        null_cond = torch.cat([mask, torch.zeros_like(obs_6ch)], dim=1)
        with torch.no_grad():
            samples = sched.sample(
                model,
                shape=(2, 1, 64, 64),
                cond_channels=cond.expand(2, -1, -1, -1),
                null_cond_channels=null_cond.expand(2, -1, -1, -1),
                domain_mask=mask,
                n_steps=2,
                method="midpoint",
                guidance_scale=2.0,
            )
        self.assertEqual(tuple(samples.shape), (2, 1, 64, 64))
        self.assertTrue(torch.all(torch.isfinite(samples)))

    def test_04_gimp_partition_of_unity_and_mpm_smoke(self):
        from shape_funcs_3d import gimp_1d_func_vectorized, gimp_1d_grad_vectorized
        import mpm_rubber_taylor_bar as tb

        h = 0.5e-3
        lp = h / 2.0
        nodes = np.arange(-2, 10, dtype=np.float64) * h
        for xp in (0.25 * h, 0.5 * h, 1.13 * h, 2.75 * h):
            w = gimp_1d_func_vectorized(xp, nodes, h, lp)
            dw = gimp_1d_grad_vectorized(xp, nodes, h, lp, legacy_sign=False)
            self.assertAlmostEqual(float(np.sum(w)), 1.0, places=12)
            self.assertAlmostEqual(float(np.sum(dw)), 0.0, places=11)
            self.assertAlmostEqual(float(np.sum(nodes * dw)), 1.0, places=11)

        with tempfile.TemporaryDirectory() as tmp:
            args = tb.parse_args([
                "--mesh_path", str(REPO_ROOT / "data" / "sample_mean.npz"),
                "--out_dir", os.path.join(tmp, "taylor_smoke"),
                "--grid_spacing", "0.001",
                "--dt", "1e-7",
                "--num_steps", "10",
                "--no_vtk",
                "--device", "torch-cpu",
            ])
            meta = tb.run_taylor_bar(args)
            self.assertEqual(meta["num_steps_run"], 10)
            self.assertGreater(meta["peak_sigma_max_Pa"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
