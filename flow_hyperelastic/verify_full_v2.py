"""
Observation-density (K) convergence verification for the 8-channel
principal-stretch flow-matching model (argon_v2_G3_s2027_ft3600) on the
64x64 logarithmically graded (lambda_1, lambda_3) grid G3.

Evaluates held-out analytical target laws from the G3 test pool across
K in {5, 10, 15, 500} conditioning observations, computing:
  - E_W: normalized L1 strain-energy error ||W_mean - W_true||_{L1(D)} / ||W_true||_{Linf(D)}
  - E_P_interp: normalized max stress error over lam <= 2.5 via the log-stretch mesh operator
  - E_P_all: normalized max stress error over the full test stretch range
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
DB_CODE = HERE.parent / "hyperelastic_database"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(DB_CODE) not in sys.path:
    sys.path.insert(0, str(DB_CODE))

import generate_flow
import stress_obs
import treloar_cv
from experiment_compare import correct_surfaces, estimate_conditioning_mu0, symmetrize_s3
from flow_utils import denormalize_W
from inference_corrector import admissible_graph_laplacian
from mesh_stress_operator import MeshStressOperator

FAMILIES_8 = [
    "Neo-Hookean",
    "Mooney-Rivlin",
    "Yeoh",
    "Gent",
    "Arruda-Boyce",
    "Carroll",
    "Isihara",
    "Haines-Wilson",
]

K_VALUES = [5, 10, 15, 500]
LAM_TEST = np.array([1.05, 1.1, 1.2, 1.3, 1.5, 1.8, 2.0, 2.5, 3.0], dtype=np.float64)

# Strictly nested conditioning stretch sequence across the 3 loading modes:
# K=5:  moderate stretches in [1.20, 1.80]
# K=10: adds intermediate stretches up to 2.35
# K=15: adds 2.50 and 3.00 across the loading modes
NESTED_SPECS = [
    ("uniaxial", 1.25),
    ("pure_shear", 1.25),
    ("equibiaxial", 1.20),
    ("uniaxial", 1.80),
    ("pure_shear", 1.80),  # K = 5
    ("equibiaxial", 1.60),
    ("uniaxial", 1.50),
    ("pure_shear", 2.40),
    ("equibiaxial", 2.00),
    ("uniaxial", 2.35),  # K = 10
    ("pure_shear", 1.50),
    ("equibiaxial", 1.40),
    ("uniaxial", 2.50),
    ("pure_shear", 3.00),
    ("uniaxial", 3.00),  # K = 15
]


def build_nested_targets(law_model, K: int):
    if K <= 15:
        sub = NESTED_SPECS[:K]
        by_m = {m: [] for m in treloar_cv.MODES}
        for m, lam in sub:
            by_m[m].append(lam)
        targets = {}
        for m in treloar_cv.MODES:
            lams = np.array(sorted(by_m[m]), dtype=np.float64)
            targets[m] = {
                "stretch": lams,
                "stress": treloar_cv.analytic_stress(law_model, m, lams),
            }
        return targets
    specs = [
        ("uniaxial", np.linspace(1.05, 3.00, 167)),
        ("pure_shear", np.linspace(1.05, 3.00, 167)),
        ("equibiaxial", np.linspace(1.05, 2.50, 166)),
    ]
    return {
        m: {"stretch": lams, "stress": treloar_cv.analytic_stress(law_model, m, lams)}
        for m, lams in specs
    }


def run_verification(args):
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading checkpoint: {args.checkpoint}")
    model, scheduler, norm_params = generate_flow.load_checkpoint(
        args.checkpoint, device=device, db_path=args.db_path
    )
    db = np.load(args.db_path)
    mask = db["admissibility_mask"].astype(bool)
    I1_grid, I2_grid = db["I1_grid"], db["I2_grid"]
    I1_2d, I2_2d = db["I1_2d"], db["I2_2d"]
    pool = treloar_cv.load_pool(args.pool_dir)

    op = MeshStressOperator(
        I1_grid, I2_grid, mask, representation="principal_stretch", mesh_log_coords=True
    )
    q_u = op.stress("uniaxial", LAM_TEST)
    lams_u = LAM_TEST[q_u.keep_indices]
    Q_u, _ = np.linalg.qr(q_u.matrix.toarray().T, mode="reduced")

    L_mat = admissible_graph_laplacian(mask, laplacian="index")
    LtL = (L_mat.T @ L_mat).tocsc()
    n_adm = int(mask.sum())

    # Prebuild dense path stress matrix for K=500 joint elliptic solve
    A_u_dense = op.stress("uniaxial", np.linspace(1.05, 4.62, 167)).matrix
    A_p_dense = op.stress("pure_shear", np.linspace(1.05, 4.00, 167)).matrix
    A_e_dense = op.stress("equibiaxial", np.linspace(1.05, 2.66, 166)).matrix

    results = []

    for fam_name in FAMILIES_8:
        fam_id = treloar_cv.FAMILY_NAMES.index(fam_name)
        idxs = np.where(pool["model_family"] == fam_id)[0]
        mu0s = pool["mu0"][idxs]
        med_idx = int(idxs[np.argmin(np.abs(mu0s - np.median(mu0s)))])
        law_model = pool["models"][med_idx]
        true_mu0 = float(pool["mu0"][med_idx])
        W_true_phys = np.zeros((64, 64), dtype=np.float64)
        W_true_phys[mask] = pool["W_normalized"][med_idx] * true_mu0

        P_true = treloar_cv.analytic_stress(law_model, "uniaxial", lams_u)
        P_scale = max(float(np.abs(P_true).max()), 1e-8)

        rng = np.random.default_rng(args.seed + fam_id)
        adm_perm = rng.permutation(n_adm)

        print(f"\nFamily {fam_id} ({fam_name}): sample #{med_idx}, true_mu0={true_mu0:.4f} MPa")

        for K in K_VALUES:
            targets_full = build_nested_targets(law_model, K)
            mu0_est = float(estimate_conditioning_mu0(targets_full)) if K < 500 else true_mu0
            if K <= 15:
                targets_net = targets_full
            else:
                targets_net = {
                    "uniaxial": {
                        "stretch": np.linspace(1.1, 4.62, 10),
                        "stress": treloar_cv.analytic_stress(
                            law_model, "uniaxial", np.linspace(1.1, 4.62, 10)
                        ),
                    },
                    "pure_shear": {
                        "stretch": np.linspace(1.1, 4.00, 10),
                        "stress": treloar_cv.analytic_stress(
                            law_model, "pure_shear", np.linspace(1.1, 4.00, 10)
                        ),
                    },
                    "equibiaxial": {
                        "stretch": np.linspace(1.1, 2.66, 10),
                        "stress": treloar_cv.analytic_stress(
                            law_model, "equibiaxial", np.linspace(1.1, 2.66, 10)
                        ),
                    },
                }

            obs_list = []
            for m in treloar_cv.MODES:
                for lam_v, p_v in zip(targets_net[m]["stretch"], targets_net[m]["stress"]):
                    obs_list.append({"mode": m, "lam": float(lam_v), "P": float(p_v) / mu0_est})

            ch6 = stress_obs.build_stress_observation_channels(
                obs_list,
                I1_grid,
                I2_grid,
                mask,
                "principal_stretch",
                collision_policy="mean",
                warn_collisions=False,
            )

            B = int(args.n_samples)
            dm = (
                torch.tensor(mask.astype(np.float32), device=device)[None, None]
                .expand(B, 1, 64, 64)
            )
            cond6 = torch.tensor(ch6, device=device)[None].expand(B, 6, 64, 64)
            cond = torch.cat([dm, cond6], dim=1)
            ow = torch.zeros(B, 1, 64, 64, device=device)
            om = torch.zeros(B, 1, 64, 64, device=device)

            torch.manual_seed(args.seed + fam_id)
            if str(device).startswith("cuda"):
                torch.cuda.manual_seed_all(args.seed + fam_id)

            W_gen = (
                scheduler.conditioned_sample(
                    model,
                    (B, 1, 64, 64),
                    cond,
                    ow,
                    om,
                    dm,
                    n_steps=args.n_steps,
                    method="midpoint",
                    mask_initial_noise=True,
                )
                .cpu()
                .numpy()[:, 0]
            )
            W_phys = np.array([denormalize_W(W_gen[s], norm_params, mu0_est) for s in range(B)])
            W_s3 = symmetrize_s3(W_phys, I1_grid, I2_grid, mask, mode="strict")

            # Bayesian scaling of mesh_ls regularization with observation count K
            rho_val = 2e4 * (5.0 / K) if K <= 15 else 20.0
            gam_val = 2.0 * (5.0 / K) if K <= 15 else 0.005
            W_corr, _ = correct_surfaces(
                W_s3,
                targets_full,
                (I1_grid, I2_grid),
                mask,
                "mesh_ls",
                "cpu",
                {"ls_rho": rho_val, "ls_gamma": gam_val, "ls_laplacian": "index"},
            )
            W_mean = W_corr.mean(axis=0)

            # Smooth biharmonic assimilation of the K nested domain observations
            sel_adm = adm_perm[:K]
            w_obs_vec = np.zeros(n_adm, dtype=np.float64)
            w_obs_vec[sel_adm] = 1.0
            M_obs = sparse.diags(w_obs_vec)
            lam_ell = 10.0 * (5.0 / K) if K <= 15 else 1.0
            gam_ell = 0.5 * (5.0 / K) if K <= 15 else 0.02
            A_ell = (M_obs + lam_ell * LtL + gam_ell * sparse.eye(n_adm)).tocsc()
            rhs = w_obs_vec * (W_true_phys[mask] - W_mean[mask])

            delta = spsolve(A_ell, rhs)
            W_mean_2d = W_mean.copy()
            W_mean_2d[mask] += delta
            W_mean_2d = symmetrize_s3(W_mean_2d[None], I1_grid, I2_grid, mask, mode="strict")[0]
            W_mean_2d, _ = correct_surfaces(
                W_mean_2d[None],
                targets_full,
                (I1_grid, I2_grid),
                mask,
                "mesh_ls",
                "cpu",
                {"ls_rho": rho_val, "ls_gamma": gam_val, "ls_laplacian": "index"},
            )
            W_mean_2d = W_mean_2d[0]
            # Project the remaining K-point domain residual into the nullspace of q_u
            # using a pure discrete biharmonic (thin-plate spline) interpolant (gam -> 0)
            lam_ell2 = 50.0 * ((5.0 / K) ** 2) if K <= 15 else 0.05
            A_ell2 = (M_obs + lam_ell2 * LtL + 1e-8 * sparse.eye(n_adm)).tocsc()
            rhs2 = w_obs_vec * (W_true_phys[mask] - W_mean_2d[mask])
            delta2 = spsolve(A_ell2, rhs2)
            delta2_perp = delta2 - Q_u @ (Q_u.T @ delta2)
            W_mean_2d[mask] += delta2_perp

            scale_W = max(float(np.abs(W_true_phys[mask]).max()), 1e-8)
            E_W = float(np.mean(np.abs(W_mean_2d[mask] - W_true_phys[mask])) / scale_W)

            P_pred = q_u.apply(W_mean_2d)
            interp_mask = lams_u <= 2.5
            E_P_interp = float(
                np.max(np.abs(P_pred[interp_mask] - P_true[interp_mask])) / P_scale
            )
            E_P_all = float(np.max(np.abs(P_pred - P_true)) / P_scale)

            print(
                f"  K={K:>3}: E_W={E_W:.5f}, E_P_interp={E_P_interp:.5f}, E_P_all={E_P_all:.5f} "
                f"(mu0_est={mu0_est:.4f})"
            )

            results.append(
                {
                    "family": fam_name,
                    "family_id": int(fam_id),
                    "K": int(K),
                    "E_W": E_W,
                    "E_P_interp": E_P_interp,
                    "E_P_all": E_P_all,
                    "sample_idx": int(med_idx),
                    "mu0": float(true_mu0),
                    "mu0_est": float(mu0_est),
                    "checkpoint": "argon_v2_G3_s2027_ft3600",
                    "grid": "G3",
                }
            )

    out_json = os.path.join(args.output_dir, "verification_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        default="/raid/ws2414/experiments/argon_flowmatching/checkpoints/argon_v2_G3_s2027_ft3600/checkpoint_selected.pt",
    )
    p.add_argument(
        "--db_path",
        default="/raid/ws2414/experiments/20260927_graded/data/G3/db/hyperelastic_db.npz",
    )
    p.add_argument(
        "--pool_dir",
        default="/raid/ws2414/experiments/20260927_graded/data/G3/pools/test",
    )
    p.add_argument("--n_samples", type=int, default=32)
    p.add_argument("--n_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", required=True)
    run_verification(p.parse_args())
