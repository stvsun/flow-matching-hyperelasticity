"""
Phase 0 smoke tests for the flow matching pipeline.

Tests run on CPU with random weights — no training needed.
Validates:
  1. U-Net forward pass produces correct shapes
  2. Time embedding varies across [0, 1] (the scaling fix)
  3. FlowMatchingScheduler methods produce correct shapes, no NaN
  4. Training step computes finite loss
  5. Observation sampling produces valid masks

Tests that need SimpleUNet2D (PyTorch >= 1.9) or a hyperelastic_db.npz raise
unittest.SkipTest when that is missing (the database is looked up in the same
candidate locations as test_refactor_verification.py, the tracked
mesh_based_elasticity/hyperelastic_db.npz included). VandV/test_package_scripts.py
runs these tests in-process as part of VandV/run_all.py.

Run: python test_flow_smoke.py
"""

import sys
import inspect
import unittest
from pathlib import Path
import numpy as np
import torch

from flow_unet import SimpleUNet2D, count_parameters
from flow_matching import FlowMatchingScheduler
from train_flow import sample_sparse_observations, pair_noise_minibatch_ot
from admissibility import filter_admissibility
from benchmark_suite import evaluate_gradient_discontinuity, get_benchmark


_REPO_ROOT = Path(__file__).resolve().parents[2]  # MPM_integrated_solver
DB_CANDIDATES = [   # same list as test_refactor_verification.py
    _REPO_ROOT / "flow_hyperelastic_v2" / "hyperelastic_database" / "hyperelastic_db.npz",
    _REPO_ROOT / "mesh_based_elasticity" / "hyperelastic_db.npz",
    Path(__file__).resolve().parents[1] / "hyperelastic_database" / "hyperelastic_db.npz",
]
DB_PATH = next((c for c in DB_CANDIDATES if c.exists()), None)

# SimpleUNet2D needs nn.MultiheadAttention(batch_first=True), i.e. PyTorch >= 1.9.
_UNET_AVAILABLE = "batch_first" in inspect.signature(torch.nn.MultiheadAttention.__init__).parameters


def _require_unet():
    if not _UNET_AVAILABLE:
        raise unittest.SkipTest(f"SimpleUNet2D requires PyTorch >= 1.9 (this is {torch.__version__})")


def _require_db():
    if DB_PATH is None:
        raise unittest.SkipTest("hyperelastic_db.npz not found in "
                                + ", ".join(str(c) for c in DB_CANDIDATES))


def test_unet_shapes():
    """Test that the U-Net accepts 4-channel input and produces 1-channel output."""
    print("Test 1: U-Net shapes...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256, dropout=0.1)
    n_params = count_parameters(model)
    print(f"  Parameters: {n_params:,}")

    x = torch.randn(2, 4, 64, 64)
    t = torch.tensor([0.3, 0.7])
    out = model(x, t)

    assert out.shape == (2, 1, 64, 64), f"Expected (2,1,64,64), got {out.shape}"
    assert not torch.isnan(out).any(), "NaN in output!"
    print("  PASSED")


def test_time_embedding_varies():
    """
    CRITICAL: Verify the sinusoidal time embedding produces distinct vectors
    for different t values. If this fails, the t*1000 scaling is broken.
    """
    print("Test 2: Time embedding variation...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)

    # Extract just the time embedding module
    t_values = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 1.0])

    # We need to call time_embed directly, which expects scaled input
    # The model scales by 1000 internally in forward(), so test both paths

    # Path 1: test the raw embedding at [0, 1000]
    emb_0 = model.time_embed(t_values[:1] * 1000.0)
    emb_1 = model.time_embed(t_values[-1:] * 1000.0)
    diff_01 = (emb_0 - emb_1).abs().max().item()
    print(f"  Embedding distance t=0 vs t=1: {diff_01:.4f}")
    assert diff_01 > 0.1, f"Time embedding degenerate! max diff = {diff_01}"

    # Path 2: test that embeddings are distinct for all values
    all_embs = torch.stack([
        model.time_embed(t_values[i:i+1] * 1000.0).squeeze(0)
        for i in range(len(t_values))
    ])  # (6, 256)

    pairwise_dists = torch.cdist(all_embs.unsqueeze(0), all_embs.unsqueeze(0)).squeeze(0)
    # Off-diagonal should all be > 0
    min_offdiag = pairwise_dists[pairwise_dists > 0].min().item()
    print(f"  Min pairwise embedding distance: {min_offdiag:.4f}")
    assert min_offdiag > 0.01, f"Embeddings too similar: min dist = {min_offdiag}"

    # Path 3: verify through the full model
    x = torch.randn(1, 4, 64, 64)
    out_0 = model(x, torch.tensor([0.0]))
    out_1 = model(x, torch.tensor([1.0]))
    model_diff = (out_0 - out_1).abs().mean().item()
    print(f"  Model output diff (t=0 vs t=1): {model_diff:.6f}")
    assert model_diff > 1e-6, f"Model can't distinguish t=0 from t=1!"
    print("  PASSED")


def test_euler_sample():
    """Test Euler ODE sampling produces correct shapes and no NaN."""
    print("Test 3: Euler sampling...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)
    model.eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 4
    domain_mask = torch.ones(B, 1, 64, 64)
    cond = torch.zeros(B, 3, 64, 64)
    cond[:, 0, :, :] = 1.0  # domain mask channel

    x = scheduler.euler_sample(
        model, (B, 1, 64, 64), cond, domain_mask, n_steps=5
    )
    assert x.shape == (B, 1, 64, 64), f"Wrong shape: {x.shape}"
    assert not torch.isnan(x).any(), "NaN in Euler samples!"
    print("  PASSED")


def test_midpoint_sample():
    """Test Midpoint ODE sampling."""
    print("Test 4: Midpoint sampling...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)
    model.eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 2
    domain_mask = torch.ones(B, 1, 64, 64)
    cond = torch.zeros(B, 3, 64, 64)
    cond[:, 0, :, :] = 1.0

    x = scheduler.midpoint_sample(
        model, (B, 1, 64, 64), cond, domain_mask, n_steps=3
    )
    assert x.shape == (B, 1, 64, 64)
    assert not torch.isnan(x).any()
    print("  PASSED")


def test_conditioned_sample():
    """Test conditioned sampling enforces observations at t=1."""
    print("Test 5: Conditioned sampling with observation enforcement...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)
    model.eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 2
    domain_mask = torch.ones(B, 1, 64, 64)
    obs_values = torch.zeros(B, 1, 64, 64)
    obs_mask = torch.zeros(B, 1, 64, 64)

    # Set a few observed points with known values
    obs_values[:, 0, 10, 10] = 1.5
    obs_values[:, 0, 30, 20] = 3.0
    obs_mask[:, 0, 10, 10] = 1.0
    obs_mask[:, 0, 30, 20] = 1.0

    cond = torch.cat([domain_mask, obs_values, obs_mask], dim=1)

    x = scheduler.conditioned_sample(
        model, (B, 1, 64, 64), cond,
        obs_values, obs_mask, domain_mask,
        n_steps=5, method='euler',
    )

    # Check observations are enforced
    err_1 = abs(x[0, 0, 10, 10].item() - 1.5)
    err_2 = abs(x[0, 0, 30, 20].item() - 3.0)
    print(f"  Obs enforcement error: {err_1:.8f}, {err_2:.8f}")
    assert err_1 < 1e-5, f"Observation not enforced: error = {err_1}"
    assert err_2 < 1e-5, f"Observation not enforced: error = {err_2}"
    print("  PASSED")


def test_cfg_sample():
    """Test CFG sampling."""
    print("Test 6: CFG sampling...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)
    model.eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 2
    domain_mask = torch.ones(B, 1, 64, 64)
    cond = torch.zeros(B, 3, 64, 64)
    cond[:, 0, :, :] = 1.0
    null_cond = torch.zeros_like(cond)
    null_cond[:, 0, :, :] = 1.0

    x = scheduler.cfg_sample(
        model, (B, 1, 64, 64), cond, null_cond, domain_mask,
        guidance_scale=2.0, n_steps=3,
    )
    assert x.shape == (B, 1, 64, 64)
    assert not torch.isnan(x).any()
    print("  PASSED")


def test_training_step():
    """
    Test a single training step computes finite loss.
    This catches shape mismatches and gradient issues.
    """
    print("Test 7: Single training step...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256, dropout=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    B = 4
    W_2d = torch.randn(B, 1, 64, 64)
    domain_mask = torch.ones(B, 1, 64, 64)
    obs_W = torch.zeros(B, 1, 64, 64)
    obs_mask = torch.zeros(B, 1, 64, 64)

    # Flow matching training step
    t = torch.rand(B).clamp(1e-5, 1 - 1e-5)
    x_0 = torch.randn_like(W_2d)
    t_exp = t[:, None, None, None]
    x_t = (1.0 - t_exp) * x_0 + t_exp * W_2d
    x_t = x_t * domain_mask
    velocity_target = W_2d - x_0

    model_input = torch.cat([x_t, domain_mask, obs_W, obs_mask], dim=1)
    velocity_pred = model(model_input, t) * domain_mask

    loss = ((velocity_pred - velocity_target)**2 * domain_mask).sum() \
        / domain_mask.sum()

    assert not torch.isnan(loss), "NaN loss!"
    assert loss.item() > 0, "Zero loss (suspicious)!"
    print(f"  Loss: {loss.item():.6f}")

    optimizer.zero_grad()
    loss.backward()

    # Check gradients exist and are finite
    grad_norms = []
    for p in model.parameters():
        if p.grad is not None:
            grad_norms.append(p.grad.norm().item())
    assert len(grad_norms) > 0, "No gradients computed!"
    assert all(np.isfinite(g) for g in grad_norms), "Non-finite gradients!"
    print(f"  Grad norm range: [{min(grad_norms):.6f}, {max(grad_norms):.6f}]")

    optimizer.step()
    print("  PASSED")


def test_interpolation_properties():
    """
    Test that the flow matching interpolant has correct boundary conditions:
      x_t=0 = x_0 (noise), x_t=1 = x_1 (data)
    """
    print("Test 8: Interpolation boundary conditions...")
    scheduler = FlowMatchingScheduler(device='cpu')

    x_0 = torch.randn(4, 1, 64, 64)
    x_1 = torch.randn(4, 1, 64, 64)

    # At t=0: should be x_0
    t0 = torch.zeros(4)
    x_at_0, vel_0 = scheduler.interpolate(x_0, x_1, t0)
    err_0 = (x_at_0 - x_0).abs().max().item()
    assert err_0 < 1e-6, f"x_t=0 != x_0, error = {err_0}"

    # At t=1: should be x_1
    t1 = torch.ones(4)
    x_at_1, vel_1 = scheduler.interpolate(x_0, x_1, t1)
    err_1 = (x_at_1 - x_1).abs().max().item()
    assert err_1 < 1e-6, f"x_t=1 != x_1, error = {err_1}"

    # Velocity should be x_1 - x_0 (constant, independent of t)
    vel_err = (vel_0 - vel_1).abs().max().item()
    assert vel_err < 1e-6, f"Velocity not constant: {vel_err}"

    vel_target = x_1 - x_0
    vel_val_err = (vel_0 - vel_target).abs().max().item()
    assert vel_val_err < 1e-6, f"Velocity != x_1 - x_0: {vel_val_err}"
    print("  PASSED")


def test_domain_mask_enforcement():
    """Test that samples are zero outside the domain mask."""
    print("Test 9: Domain mask enforcement...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)
    model.eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 2
    # Create a mask that's only valid in a 32x32 center region
    domain_mask = torch.zeros(B, 1, 64, 64)
    domain_mask[:, :, 16:48, 16:48] = 1.0

    cond = torch.zeros(B, 3, 64, 64)
    cond[:, 0, :, :] = domain_mask[:, 0, :, :]

    x = scheduler.euler_sample(
        model, (B, 1, 64, 64), cond, domain_mask, n_steps=3
    )

    # Outside mask should be zero
    outside = x[:, :, :16, :].abs().max().item()
    assert outside < 1e-6, f"Nonzero outside domain mask: {outside}"
    print("  PASSED")


def test_loss_batch_invariance():
    """Masked MSE should be invariant to batch replication."""
    print("Test 10: Loss batch invariance...")
    torch.manual_seed(2026)

    pred_1 = torch.randn(1, 1, 64, 64)
    tgt_1 = torch.randn(1, 1, 64, 64)
    mask_1 = torch.zeros(1, 1, 64, 64)
    mask_1[:, :, 8:56, 8:56] = 1.0

    pred_8 = pred_1.repeat(8, 1, 1, 1)
    tgt_8 = tgt_1.repeat(8, 1, 1, 1)
    mask_8 = mask_1.repeat(8, 1, 1, 1)

    loss_1 = ((pred_1 - tgt_1) ** 2 * mask_1).sum() / mask_1.sum()
    loss_8 = ((pred_8 - tgt_8) ** 2 * mask_8).sum() / mask_8.sum()
    diff = abs(loss_1.item() - loss_8.item())
    print(f"  Loss(B=1)={loss_1.item():.6f}, Loss(B=8)={loss_8.item():.6f}")
    assert diff < 1e-6, f"Loss changed with batch size: diff={diff}"
    print("  PASSED")


def test_reference_shift_rejection():
    """A constant W shift must be rejected by the reference-energy check."""
    print("Test 11: Reference-energy shift rejection...")
    _require_db()
    db = np.load(DB_PATH)
    mask = db["admissibility_mask"]
    I1_2d = db["I1_2d"]
    I2_2d = db["I2_2d"]
    I1_flat = db["I1_flat"]
    I2_flat = db["I2_flat"]

    W_base = np.zeros_like(I1_2d)
    W_base[mask] = 0.5 * (I1_2d[mask] - 3.0) + 0.1 * (I2_2d[mask] - 3.0)
    W_shift = W_base.copy()
    W_shift[mask] += 10.0

    valid_idx, stats = filter_admissibility(
        np.stack([W_base, W_shift], axis=0),
        mask,
        I1_flat,
        I2_flat,
        check_gradient_monotonicity=True,
    )
    assert np.array_equal(valid_idx, np.array([0])), f"Unexpected valid idx: {valid_idx}"
    assert stats["reject_reasons"]["W_ref_shifted"] == 1, (
        f"Expected one reference-shift rejection, got {stats['reject_reasons']}"
    )
    print("  PASSED")


def test_monotonicity_filter_robustness():
    """Monotonicity filter should keep smooth physical curves and reject strong dips."""
    print("Test 12: Monotonicity filter robustness...")
    _require_db()
    db = np.load(DB_PATH)
    mask = db["admissibility_mask"]
    I1_2d = db["I1_2d"]
    I2_2d = db["I2_2d"]
    I1_flat = db["I1_flat"]
    I2_flat = db["I2_flat"]
    I1_grid = db["I1_grid"]
    I2_grid = db["I2_grid"]

    model = get_benchmark("B2")
    W_good = np.zeros_like(I1_2d)
    W_good[mask] = model.W(I1_flat, I2_flat)

    W_bad = W_good.copy()
    lam = np.linspace(1.8, 2.3, 10)
    I1_path = lam**2 + 2.0 / lam
    I2_path = 2.0 * lam + 1.0 / lam**2
    for i1, i2 in zip(I1_path, I2_path):
        ii = int(np.argmin(np.abs(I1_grid - i1)))
        jj = int(np.argmin(np.abs(I2_grid - i2)))
        if mask[ii, jj]:
            W_bad[ii, jj] -= 0.6

    valid_idx, stats = filter_admissibility(
        np.stack([W_good, W_bad], axis=0),
        mask,
        I1_flat,
        I2_flat,
        check_gradient_monotonicity=True,
    )
    assert np.array_equal(valid_idx, np.array([0])), f"Unexpected valid idx: {valid_idx}"
    assert stats["reject_reasons"]["monotonicity"] == 1, (
        f"Expected one monotonicity rejection, got {stats['reject_reasons']}"
    )
    print("  PASSED")


def test_gdi_finite_or_insufficient():
    """GDI output must be finite or explicitly marked insufficient."""
    print("Test 13: GDI finite/sufficient status...")
    _require_db()
    db = np.load(DB_PATH)
    mask = db["admissibility_mask"]

    rng = np.random.default_rng(2026)
    W = rng.normal(size=mask.shape)
    obs_mask = np.zeros(mask.shape, dtype=np.float32)
    valid_pts = np.argwhere(mask)
    pick = valid_pts[rng.choice(len(valid_pts), size=12, replace=False)]
    obs_mask[pick[:, 0], pick[:, 1]] = 1.0

    gdi = evaluate_gradient_discontinuity(W, mask, obs_mask)
    assert gdi["status"] in {"ok", "insufficient_data"}, f"Unexpected status: {gdi}"
    assert np.isfinite(gdi["GDI_obs"]), f"Non-finite GDI_obs: {gdi}"
    assert np.isfinite(gdi["GDI_rand"]), f"Non-finite GDI_rand: {gdi}"
    assert np.isfinite(gdi["ratio"]), f"Non-finite ratio: {gdi}"
    print("  PASSED")


def test_min_obs_enforced():
    """Conditional samples should have at least min_obs_conditional observations."""
    print("Test 14: Minimum observations enforced...")
    torch.manual_seed(2026)
    B = 32
    W_2d = torch.randn(B, 1, 64, 64)
    domain_mask = torch.ones(B, 1, 64, 64)

    _, obs_mask = sample_sparse_observations(
        W_2d,
        domain_mask,
        n_obs_range=(3, 15),
        p_uncond=0.0,
        min_obs_conditional=3,
    )
    counts = obs_mask.sum(dim=(1, 2, 3)).cpu().numpy()
    assert counts.min() >= 3, f"Found sample with too few observations: min={counts.min()}"
    print("  PASSED")


def test_ot_pairing_preserves_data_order():
    """OT pairing must not reorder x_1 samples, only x_0 pairing changes."""
    print("Test 15: OT pairing preserves data order...")
    torch.manual_seed(123)
    B = 8
    x_1 = torch.randn(B, 1, 64, 64)
    domain_mask = torch.ones(B, 1, 64, 64)
    x_1_copy = x_1.clone()

    # Reproduce the exact internal noise draw to validate permutation behavior.
    torch.manual_seed(1234)
    expected_noise = torch.randn_like(x_1)
    torch.manual_seed(1234)
    x_0 = pair_noise_minibatch_ot(
        x_1,
        domain_mask=domain_mask,
        enabled=True,
        mask_aware=True,
    )

    assert torch.equal(x_1, x_1_copy), "x_1 tensor was modified in-place"

    expected_norms = expected_noise.reshape(B, -1).norm(dim=1).sort().values
    paired_norms = x_0.reshape(B, -1).norm(dim=1).sort().values
    assert torch.allclose(expected_norms, paired_norms), "x_0 is not a pure permutation of sampled noise"

    x1_rank = torch.argsort((x_1 * domain_mask).reshape(B, -1).norm(dim=1))
    x0_rank = torch.argsort(x_0.reshape(B, -1).norm(dim=1))
    assert torch.equal(x1_rank, x0_rank), "Noise rank does not follow data rank"
    print("  PASSED")


def test_ot_pairing_deterministic_with_seed():
    """Fixed seed should produce deterministic OT pairing."""
    print("Test 16: OT pairing determinism...")
    B = 6
    x_1 = torch.randn(B, 1, 64, 64)
    domain_mask = torch.ones(B, 1, 64, 64)

    torch.manual_seed(2026)
    x0_a = pair_noise_minibatch_ot(
        x_1, domain_mask=domain_mask, enabled=True, mask_aware=True
    )
    torch.manual_seed(2026)
    x0_b = pair_noise_minibatch_ot(
        x_1, domain_mask=domain_mask, enabled=True, mask_aware=True
    )

    assert torch.allclose(x0_a, x0_b), "OT pairing changed despite fixed seed"
    print("  PASSED")


def test_relaxed_projection_endpoint():
    """Default relaxed projection should reach observation target at final step."""
    print("Test 17: Relaxed projection endpoint...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)
    model.eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 1
    domain_mask = torch.ones(B, 1, 64, 64)
    obs_values = torch.zeros(B, 1, 64, 64)
    obs_mask = torch.zeros(B, 1, 64, 64)
    obs_values[:, 0, 12, 18] = 2.5
    obs_mask[:, 0, 12, 18] = 1.0
    cond = torch.cat([domain_mask, obs_values, obs_mask], dim=1)

    x = scheduler.conditioned_sample(
        model, (B, 1, 64, 64), cond, obs_values, obs_mask, domain_mask,
        n_steps=8, method='euler',
        projection_mode='relaxed',
        projection_alpha_schedule='quadratic',
        projection_alpha_power=2.0,
        projection_alpha_min=0.0,
        projection_alpha_max=1.0,
        final_hard_obs=False,
    )
    err = abs(x[0, 0, 12, 18].item() - 2.5)
    assert err < 1e-5, f"Relaxed projection endpoint mismatch: {err}"
    print("  PASSED")


def test_relaxed_projection_not_hard_when_alpha_capped():
    """Relaxed projection should differ from hard overwrite when alpha<1."""
    print("Test 18: Relaxed projection is not hard overwrite...")

    class ZeroVelocityModel(torch.nn.Module):
        def forward(self, x, t):
            return torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device, dtype=x.dtype)

    model = ZeroVelocityModel().eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 1
    domain_mask = torch.ones(B, 1, 64, 64)
    obs_values = torch.zeros(B, 1, 64, 64)
    obs_mask = torch.zeros(B, 1, 64, 64)
    obs_values[:, 0, 20, 20] = 4.0
    obs_mask[:, 0, 20, 20] = 1.0
    cond = torch.cat([domain_mask, obs_values, obs_mask], dim=1)

    torch.manual_seed(77)
    x_relaxed = scheduler.conditioned_sample(
        model, (B, 1, 64, 64), cond, obs_values, obs_mask, domain_mask,
        n_steps=6, method='euler',
        projection_mode='relaxed',
        projection_alpha_schedule='quadratic',
        projection_alpha_power=2.0,
        projection_alpha_min=0.0,
        projection_alpha_max=0.8,
        final_hard_obs=False,
    )

    torch.manual_seed(77)
    x_hard = scheduler.conditioned_sample(
        model, (B, 1, 64, 64), cond, obs_values, obs_mask, domain_mask,
        n_steps=6, method='euler',
        projection_mode='hard',
        final_hard_obs=False,
    )

    rel_val = x_relaxed[0, 0, 20, 20].item()
    hard_val = x_hard[0, 0, 20, 20].item()
    assert abs(hard_val - 4.0) < 1e-6, "Hard mode lost exact observation enforcement"
    assert abs(rel_val - 4.0) > 1e-3, "Relaxed mode behaved like hard overwrite"
    print("  PASSED")


def test_projection_hard_backward_compatible():
    """Hard projection mode should preserve previous exact-enforcement behavior."""
    print("Test 19: Hard projection backward compatibility...")
    _require_unet()
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=256)
    model.eval()
    scheduler = FlowMatchingScheduler(device='cpu')

    B = 2
    domain_mask = torch.ones(B, 1, 64, 64)
    obs_values = torch.zeros(B, 1, 64, 64)
    obs_mask = torch.zeros(B, 1, 64, 64)
    obs_values[:, 0, 9, 11] = 1.25
    obs_mask[:, 0, 9, 11] = 1.0
    cond = torch.cat([domain_mask, obs_values, obs_mask], dim=1)
    null_cond = torch.cat([domain_mask, torch.zeros_like(obs_values), torch.zeros_like(obs_mask)], dim=1)

    x = scheduler.cfg_conditioned_sample(
        model, (B, 1, 64, 64), cond, null_cond, obs_values, obs_mask, domain_mask,
        guidance_scale=2.0,
        n_steps=5,
        projection_mode='hard',
    )
    err = abs(x[0, 0, 9, 11].item() - 1.25)
    assert err < 1e-5, f"Hard mode compatibility failed: {err}"
    print("  PASSED")


TESTS = [
    test_unet_shapes,
    test_time_embedding_varies,
    test_euler_sample,
    test_midpoint_sample,
    test_conditioned_sample,
    test_cfg_sample,
    test_training_step,
    test_interpolation_properties,
    test_domain_mask_enforcement,
    test_loss_batch_invariance,
    test_reference_shift_rejection,
    test_monotonicity_filter_robustness,
    test_gdi_finite_or_insufficient,
    test_min_obs_enforced,
    test_ot_pairing_preserves_data_order,
    test_ot_pairing_deterministic_with_seed,
    test_relaxed_projection_endpoint,
    test_relaxed_projection_not_hard_when_alpha_capped,
    test_projection_hard_backward_compatible,
]


if __name__ == "__main__":
    print("=" * 60)
    print("Flow Matching Smoke Tests (Phase 0)")
    print("=" * 60)
    print()

    passed = 0
    failed = 0
    skipped = 0
    for test_fn in TESTS:
        try:
            test_fn()
            passed += 1
        except unittest.SkipTest as e:
            print(f"  SKIPPED: {e}")
            skipped += 1
        except (Exception, SystemExit) as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            failed += 1
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {skipped} skipped")
    print("=" * 60)

    if failed > 0:
        print("\nCRITICAL: Fix failures before proceeding to Phase 1!")
        sys.exit(1)
    elif skipped > 0:
        print(f"\nNo failures; {skipped} test(s) skipped (environment). "
              "Run with PyTorch >= 1.9 and a database for the full Phase 0 gate.")
        sys.exit(0)
    else:
        print("\nAll Phase 0 gate criteria met. Ready for Phase 1 (training).")
        sys.exit(0)
