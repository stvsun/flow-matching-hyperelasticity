"""Unit and integration verification tests for the Argon flow-matching corrections."""
import os
import sys
import tempfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from flow_unet import SimpleUNet2D
from flow_matching import FlowMatchingScheduler
from stress_obs import (
    transform_stress,
    _nearest_admissible_pixel,
    build_stress_observation_channels,
    build_stress_obs_from_treloar,
)
from train_flow import (
    pair_noise_minibatch_ot,
    compute_path_monotonicity_loss,
    compute_path_stress_mono_L1_loss,
    build_loading_paths,
)
from train_utils import apply_mu0_augmentation
from train_flow_remote import parse_args, ARGON_RECIPE
from generate_flow import infer_checkpoint_config, load_checkpoint


def test_coord_conv_unet():
    model = SimpleUNet2D(in_channels=8, out_channels=1, time_dim=64, use_coord_conv=True)
    assert model.use_coord_conv is True
    assert model.input_conv.in_channels == 10
    x = torch.randn(2, 8, 64, 64)
    t = torch.rand(2)
    out = model(x, t)
    assert out.shape == (2, 1, 64, 64), f"Expected (2,1,64,64), got {out.shape}"
    print("[PASS] test_coord_conv_unet")


def test_midpoint_rk2_under_cfg():
    sched = FlowMatchingScheduler(device="cpu")

    class CallCounterModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x, t, class_id=None):
            self.calls += 1
            return -0.5 * x[:, :1]

    B, H, W = 2, 16, 16
    shape = (B, 1, H, W)
    dm = torch.ones(B, 1, H, W)
    cond = torch.ones(B, 7, H, W)
    null_cond = torch.zeros(B, 7, H, W)
    ow = torch.zeros(B, 1, H, W)
    om = torch.zeros(B, 1, H, W)

    # Channel CFG with midpoint and n_steps=5 should evaluate 2 stages * 2 passes * 5 steps = 20 calls
    m1 = CallCounterModel()
    sched.cfg_sample(m1, shape, cond, null_cond, dm, guidance_scale=2.0, n_steps=5, method="midpoint")
    assert m1.calls == 20, f"Expected 20 model calls for midpoint channel-CFG, got {m1.calls}"

    # Class CFG with midpoint and n_steps=5 should evaluate 2 stages * 2 passes * 5 steps = 20 calls
    m2 = CallCounterModel()
    class_id = torch.zeros(B, dtype=torch.long)
    sched.conditioned_sample(
        m2, shape, cond, ow, om, dm,
        n_steps=5, method="midpoint",
        class_id=class_id, null_class_id=13, cfg_w_class=2.0,
    )
    assert m2.calls == 20, f"Expected 20 model calls for midpoint class-CFG, got {m2.calls}"
    print("[PASS] test_midpoint_rk2_under_cfg")


def test_hungarian_ot():
    torch.manual_seed(42)
    B, H, W = 16, 16, 16
    mask = torch.ones(B, 1, H, W)
    x1 = torch.randn(B, 1, H, W)

    torch.manual_seed(123)
    x0_rank = pair_noise_minibatch_ot(x1, domain_mask=mask, enabled=True, mask_aware=True, ot_method="norm_rank")
    cost_rank = ((x1 - x0_rank) ** 2).sum().item()

    torch.manual_seed(123)
    x0_hung = pair_noise_minibatch_ot(x1, domain_mask=mask, enabled=True, mask_aware=True, ot_method="hungarian")
    cost_hung = ((x1 - x0_hung) ** 2).sum().item()

    assert cost_hung <= cost_rank + 1e-4, (
        f"Hungarian OT cost ({cost_hung:.4f}) should be <= norm-rank cost ({cost_rank:.4f})"
    )
    print(f"[PASS] test_hungarian_ot (cost_hung={cost_hung:.2f} <= cost_rank={cost_rank:.2f})")


def test_stress_transform_and_mu0_aug():
    P = np.array([-10.0, 0.0, 10.0], dtype=np.float32)
    P_log = transform_stress(P, "log1p")
    assert np.allclose(P_log, np.sign(P) * np.log1p(np.abs(P)))

    # Check mu0 augmentation consistency in log1p stress space
    B, H, W = 4, 8, 8
    mask = torch.ones(B, 1, H, W)
    W_norm = torch.zeros(B, 1, H, W)
    norm_params = {"w_mean": 0.0, "w_std": 1.0, "transform_log": True}

    raw_P = torch.tensor([0.0, 2.5, -1.5, 12.0]).view(B, 1, 1, 1).expand(B, 1, H, W)
    obs_none = torch.zeros(B, 6, H, W)
    obs_none[:, 0:1] = raw_P
    obs_none[:, 1:2] = 1.0

    obs_log1p = torch.zeros(B, 6, H, W)
    obs_log1p[:, 0:1] = torch.sign(raw_P) * torch.log1p(torch.abs(raw_P))
    obs_log1p[:, 1:2] = 1.0

    scale = np.array([0.8, 1.0, 1.25, 1.5], dtype=np.float32)
    _, aug_none = apply_mu0_augmentation(
        W_norm.clone(), obs_none.clone(), scale, norm_params, mask,
        stress_transform="none",
    )
    _, aug_log1p = apply_mu0_augmentation(
        W_norm.clone(), obs_log1p.clone(), scale, norm_params, mask,
        stress_transform="log1p",
    )
    expected_log1p = torch.sign(aug_none[:, 0:1]) * torch.log1p(torch.abs(aug_none[:, 0:1]))
    assert torch.allclose(aug_log1p[:, 0:1], expected_log1p, atol=1e-5), "mu0 augmentation mismatch in log1p space"
    print("[PASS] test_stress_transform_and_mu0_aug")


def test_nearest_admissible_pixel_isotropy():
    X1 = np.linspace(0.5, 5.0, 32)
    X2 = np.geomspace(0.09, 2.0, 32)
    mask = np.ones((32, 32), dtype=bool)
    mask[10, 10] = False
    # Must pick an axial 4-neighbor (distance 1), not the diagonal (9, 9) that Chebyshev ring order picked
    i, j = _nearest_admissible_pixel(X1[10] + 0.001, X2[10] + 0.001, X1, X2, mask)
    assert mask[i, j]
    assert abs(i - 10) + abs(j - 10) == 1, f"Expected axial 4-neighbor, got {(i, j)}"
    print("[PASS] test_nearest_admissible_pixel_isotropy")


def test_path_loss_t_weight():
    B, H, W = 4, 32, 32
    X1 = np.linspace(0.5, 5.0, H)
    X2 = np.linspace(0.1, 2.0, W)
    path_grids = build_loading_paths(X1, X2, "principal_stretch", K=24)
    v = torch.randn(B, 1, H, W, requires_grad=True)
    x_t = torch.randn(B, 1, H, W)
    t = torch.tensor([0.01, 0.2, 0.6, 0.95])
    mask = torch.ones(B, 1, H, W)
    norm_params = {"w_mean": 1.0, "w_std": 1.5, "transform_log": True}

    l_conv = compute_path_monotonicity_loss(v, x_t, t, mask, path_grids, norm_params=norm_params, t_weight=True)
    l_mono = compute_path_stress_mono_L1_loss(v, x_t, t, mask, path_grids, norm_params=norm_params, tol=1e-3, t_weight=True)
    (l_conv + l_mono).backward()
    assert v.grad is not None and torch.isfinite(v.grad).all()
    print("[PASS] test_path_loss_t_weight")


def test_argon_recipe_and_checkpoint_roundtrip():
    args = parse_args(["--recipe", "argon", "--data_dir", "/tmp/db", "--save_dir", "/tmp/save"])
    for k, v in ARGON_RECIPE.items():
        assert getattr(args, k) == v, f"Mismatch on {k}: {getattr(args, k)} != {v}"

    # Verify self-describing checkpoint round-trip with CoordConv + log1p stress transform
    model = SimpleUNet2D(in_channels=8, out_channels=1, time_dim=256, dropout=0.0, use_coord_conv=True)
    ckpt = {
        "ema_model_state": model.state_dict(),
        "norm_params": {"w_mean": 0.5, "w_std": 1.2, "transform_log": True},
        "flow_config": {
            "checkpoint_schema_version": 2,
            "in_channels": 8,
            "use_stress_obs": True,
            "use_coord_conv": True,
            "stress_transform": "log1p",
            "representation": "principal_stretch",
            "physics_loss_space": "physical",
            "loss_weights": {"lambda_smooth": 0.0},
        },
    }
    ccfg = infer_checkpoint_config(ckpt)
    assert ccfg["in_channels"] == 8
    assert ccfg["use_coord_conv"] is True
    assert ccfg["stress_transform"] == "log1p"

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        tmp_path = tf.name
    try:
        torch.save(ckpt, tmp_path)
        loaded_model, _, norm_params = load_checkpoint(tmp_path, device="cpu")
        assert loaded_model.use_coord_conv is True
        assert norm_params["stress_transform"] == "log1p"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    print("[PASS] test_argon_recipe_and_checkpoint_roundtrip")


if __name__ == "__main__":
    test_coord_conv_unet()
    test_midpoint_rk2_under_cfg()
    test_hungarian_ot()
    test_stress_transform_and_mu0_aug()
    test_nearest_admissible_pixel_isotropy()
    test_path_loss_t_weight()
    test_argon_recipe_and_checkpoint_roundtrip()
    print("ALL ARGON FLOW-MATCHING VERIFICATION TESTS PASSED.")
