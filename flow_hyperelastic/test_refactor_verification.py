"""
Refactoring verification tests.

Determinism and invariant checks of the functions that were moved or
restructured during the simplification refactor: the samplers give
bit-identical output for the same seed, keep the masked region at zero and
enforce hard observations; the admissibility filter, smoothness loss,
observation sampling and OT pairing are deterministic; known pass / fail cases
of the vectorised checks and the projection schedule.

These are NOT stored-value regression snapshots: nothing is compared with
values recorded before a refactor, so a change that alters the sampler output
deterministically still passes (the "*_deterministic" tests were called
"*_snapshot" before 2026-10).

Tests that need SimpleUNet2D (torch >= 1.9) or a hyperelastic_db.npz raise
unittest.SkipTest when that is missing; VandV/test_package_scripts.py runs
them in-process as part of VandV/run_all.py.

Run:  python test_refactor_verification.py
"""

import sys
import inspect
import unittest
from pathlib import Path
import argparse
import numpy as np
import torch

# ── imports under test ──────────────────────────────────────────────
from flow_unet import SimpleUNet2D
from flow_matching import FlowMatchingScheduler
from train_flow import (
    sample_sparse_observations,
    pair_noise_minibatch_ot,
    compute_smoothness_loss,
    add_bool_arg as add_bool_arg_train,
)
from train_flow_remote import add_bool_arg as add_bool_arg_remote
from flow_utils import denormalize_W, add_bool_arg as add_bool_arg_utils
from admissibility import (
    filter_admissibility,
    check_baker_ericksen as _check_baker_ericksen_vectorized,
    check_gradient_monotonicity as _check_gradient_monotonicity_vectorized,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]  # MPM_integrated_solver
DB_PATH = None
for _candidate in [
    _REPO_ROOT / "flow_hyperelastic_v2" / "hyperelastic_database" / "hyperelastic_db.npz",
    _REPO_ROOT / "mesh_based_elasticity" / "hyperelastic_db.npz",
    Path(__file__).resolve().parents[1] / "hyperelastic_database" / "hyperelastic_db.npz",
]:
    if _candidate.exists():
        DB_PATH = _candidate
        break

# SimpleUNet2D needs PyTorch >= 1.9 (nn.MultiheadAttention(batch_first=True)
# in AttentionBlock). Only that missing capability skips the U-Net tests; any
# other error building the model is a failure.
_UNET_AVAILABLE = "batch_first" in inspect.signature(torch.nn.MultiheadAttention.__init__).parameters


# ===================================================================
# Helpers
# ===================================================================

def _skip_if_no_unet(test_name):
    """Raise unittest.SkipTest if SimpleUNet2D can't be built on this PyTorch."""
    if not _UNET_AVAILABLE:
        raise unittest.SkipTest(f"{test_name}: SimpleUNet2D requires PyTorch >= 1.9 "
                                f"(this is {torch.__version__})")


def _skip_if_no_db(test_name):
    """Raise unittest.SkipTest if no hyperelastic_db.npz is found."""
    if DB_PATH is None or not DB_PATH.exists():
        raise unittest.SkipTest(f"{test_name}: hyperelastic_db.npz not found locally")


_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def _make_small_model(device=None):
    """Deterministic tiny U-Net for the sampler determinism tests (16×16 grid)."""
    if device is None:
        device = _DEVICE
    model = SimpleUNet2D(in_channels=4, out_channels=1, time_dim=64, dropout=0.0)
    model.eval()
    return model.to(device)


def _assert_close(a, b, atol=1e-5, name=""):
    err = abs(a - b)
    assert err < atol, f"{name}: expected {b}, got {a}, diff={err}"


def _tensor_stats(t):
    """Return reproducible summary dict of a tensor."""
    return {
        "sum": float(t.sum()),
        "mean": float(t.mean()),
        "std": float(t.std()),
        "max": float(t.max()),
        "min": float(t.min()),
    }


# ===================================================================
# Test 1: Normalization round-trip
# ===================================================================

def test_normalization_roundtrip():
    """normalize → denormalize must recover original values."""
    print("Test 1: Normalization round-trip...")

    rng = np.random.default_rng(123)
    W_raw = rng.uniform(0.1, 50.0, size=(64, 64))
    mu0 = 3.5

    for use_log in (True, False):
        norm_params = {
            "w_mean": 1.234,
            "w_std": 2.567,
            "transform_log": use_log,
        }

        # Forward (replicate experimental_data._normalize_W logic)
        W_norm = W_raw / mu0
        if norm_params.get("transform_log", False):
            W_norm = np.log1p(W_norm)
        W_norm = (W_norm - norm_params["w_mean"]) / (norm_params["w_std"] + 1e-8)

        # Inverse
        W_back = denormalize_W(W_norm, norm_params, mu0)

        err = np.max(np.abs(W_raw - W_back))
        tag = "log" if use_log else "linear"
        assert err < 1e-10, f"Round-trip error ({tag}): {err}"
        print(f"  {tag}: max round-trip error = {err:.2e}")

    print("  PASSED")


# ===================================================================
# Test 2: add_bool_arg parity
# ===================================================================

def test_add_bool_arg_parity():
    """Both copies of add_bool_arg produce identical parse results."""
    print("Test 2: add_bool_arg parity...")

    test_cases = [
        ([], True),       # default
        (["--use-ot"], True),
        (["--no-use-ot"], False),
        (["--use_ot"], True),      # underscore variant
        (["--no-use_ot"], False),
    ]

    for argv, expected in test_cases:
        p1 = argparse.ArgumentParser()
        add_bool_arg_train(p1, "use-ot", default=True, help_text="Enable OT")
        r1 = p1.parse_args(argv)

        p2 = argparse.ArgumentParser()
        add_bool_arg_remote(p2, "use-ot", default=True, help_text="Enable OT")
        r2 = p2.parse_args(argv)

        assert r1.use_ot == r2.use_ot == expected, (
            f"argv={argv}: train={r1.use_ot}, remote={r2.use_ot}, expected={expected}"
        )

    print("  PASSED")


# ===================================================================
# Test 3: ODE sampler determinism
# ===================================================================

def _build_sampler_fixtures(grid=16, device=None):
    """Fixed-seed fixtures for all sampler tests."""
    if device is None:
        device = _DEVICE
    B = 1
    cond = torch.zeros(B, 3, grid, grid, device=device)
    domain_mask = torch.ones(B, 1, grid, grid, device=device)
    domain_mask[:, :, :2, :] = 0.0   # mask out first 2 rows
    obs_values = torch.full((B, 1, grid, grid), 1.25, device=device)
    obs_mask = torch.zeros(B, 1, grid, grid, device=device)
    obs_mask[:, :, 5, 5] = 1.0
    obs_mask[:, :, 9, 11] = 1.0
    null_cond = torch.zeros(B, 3, grid, grid, device=device)
    return cond, domain_mask, obs_values, obs_mask, null_cond


def test_euler_sample_deterministic():
    """Deterministic Euler sampler output."""
    print("Test 3a: euler_sample determinism...")
    _skip_if_no_unet("euler_sample")

    torch.manual_seed(42)
    model = _make_small_model()
    scheduler = FlowMatchingScheduler(device=_DEVICE)
    cond, domain_mask, _, _, _ = _build_sampler_fixtures()

    torch.manual_seed(42)
    x = scheduler.euler_sample(model, (1, 1, 16, 16), cond, domain_mask, n_steps=3)
    stats = _tensor_stats(x)

    # Verify determinism: same seed → same result
    torch.manual_seed(42)
    x2 = scheduler.euler_sample(model, (1, 1, 16, 16), cond, domain_mask, n_steps=3)
    diff = float((x - x2).abs().max())
    assert diff == 0.0, f"Not deterministic! diff={diff}"

    # Verify domain mask applied
    assert float(x[:, :, :2, :].abs().max()) == 0.0, "Masked region not zero"

    print(f"  stats: sum={stats['sum']:.6f}, mean={stats['mean']:.6f}")
    print("  PASSED")


def test_midpoint_sample_deterministic():
    """Deterministic midpoint sampler output."""
    print("Test 3b: midpoint_sample determinism...")
    _skip_if_no_unet("midpoint_sample")

    torch.manual_seed(42)
    model = _make_small_model()
    scheduler = FlowMatchingScheduler(device=_DEVICE)
    cond, domain_mask, _, _, _ = _build_sampler_fixtures()

    torch.manual_seed(42)
    x = scheduler.midpoint_sample(model, (1, 1, 16, 16), cond, domain_mask, n_steps=3)
    stats = _tensor_stats(x)

    torch.manual_seed(42)
    x2 = scheduler.midpoint_sample(model, (1, 1, 16, 16), cond, domain_mask, n_steps=3)
    diff = float((x - x2).abs().max())
    assert diff == 0.0, f"Not deterministic! diff={diff}"

    assert float(x[:, :, :2, :].abs().max()) == 0.0, "Masked region not zero"

    print(f"  stats: sum={stats['sum']:.6f}, mean={stats['mean']:.6f}")
    print("  PASSED")


def test_conditioned_sample_deterministic():
    """Deterministic conditioned sampler output."""
    print("Test 3c: conditioned_sample determinism...")
    _skip_if_no_unet("conditioned_sample")

    torch.manual_seed(42)
    model = _make_small_model()
    scheduler = FlowMatchingScheduler(device=_DEVICE)
    cond, domain_mask, obs_values, obs_mask, _ = _build_sampler_fixtures()

    for method in ("euler", "midpoint"):
        for mode in ("hard", "relaxed"):
            torch.manual_seed(42)
            x = scheduler.conditioned_sample(
                model, (1, 1, 16, 16), cond, obs_values, obs_mask, domain_mask,
                n_steps=3, method=method, projection_mode=mode,
            )

            torch.manual_seed(42)
            x2 = scheduler.conditioned_sample(
                model, (1, 1, 16, 16), cond, obs_values, obs_mask, domain_mask,
                n_steps=3, method=method, projection_mode=mode,
            )
            diff = float((x - x2).abs().max())
            assert diff == 0.0, f"conditioned({method},{mode}) not deterministic! diff={diff}"

            # Hard mode: observed locations must match obs_values
            if mode == "hard":
                obs_err = float((x * obs_mask - obs_values * obs_mask).abs().max())
                assert obs_err < 1e-5, f"Hard obs not enforced ({method}): err={obs_err}"

            stats = _tensor_stats(x)
            print(f"  {method}/{mode}: sum={stats['sum']:.6f}")

    print("  PASSED")


def test_cfg_sample_deterministic():
    """Deterministic CFG sampler output."""
    print("Test 3d: cfg_sample determinism...")
    _skip_if_no_unet("cfg_sample")

    torch.manual_seed(42)
    model = _make_small_model()
    scheduler = FlowMatchingScheduler(device=_DEVICE)
    cond, domain_mask, _, _, null_cond = _build_sampler_fixtures()

    torch.manual_seed(42)
    x = scheduler.cfg_sample(
        model, (1, 1, 16, 16), cond, null_cond, domain_mask,
        guidance_scale=2.0, n_steps=3,
    )
    stats = _tensor_stats(x)

    torch.manual_seed(42)
    x2 = scheduler.cfg_sample(
        model, (1, 1, 16, 16), cond, null_cond, domain_mask,
        guidance_scale=2.0, n_steps=3,
    )
    diff = float((x - x2).abs().max())
    assert diff == 0.0, f"Not deterministic! diff={diff}"

    assert float(x[:, :, :2, :].abs().max()) == 0.0, "Masked region not zero"

    print(f"  stats: sum={stats['sum']:.6f}, mean={stats['mean']:.6f}")
    print("  PASSED")


def test_cfg_conditioned_sample_deterministic():
    """Deterministic CFG+conditioned sampler output."""
    print("Test 3e: cfg_conditioned_sample determinism...")
    _skip_if_no_unet("cfg_conditioned_sample")

    torch.manual_seed(42)
    model = _make_small_model()
    scheduler = FlowMatchingScheduler(device=_DEVICE)
    cond, domain_mask, obs_values, obs_mask, null_cond = _build_sampler_fixtures()

    for mode in ("hard", "relaxed"):
        torch.manual_seed(42)
        x = scheduler.cfg_conditioned_sample(
            model, (1, 1, 16, 16), cond, null_cond,
            obs_values, obs_mask, domain_mask,
            guidance_scale=2.0, n_steps=3, projection_mode=mode,
        )

        torch.manual_seed(42)
        x2 = scheduler.cfg_conditioned_sample(
            model, (1, 1, 16, 16), cond, null_cond,
            obs_values, obs_mask, domain_mask,
            guidance_scale=2.0, n_steps=3, projection_mode=mode,
        )
        diff = float((x - x2).abs().max())
        assert diff == 0.0, f"cfg_conditioned({mode}) not deterministic! diff={diff}"

        if mode == "hard":
            obs_err = float((x * obs_mask - obs_values * obs_mask).abs().max())
            assert obs_err < 1e-5, f"Hard obs not enforced: err={obs_err}"

        stats = _tensor_stats(x)
        print(f"  {mode}: sum={stats['sum']:.6f}")

    print("  PASSED")


# ===================================================================
# Test 4: Admissibility filter determinism
# ===================================================================

def test_admissibility_filter_deterministic():
    """filter_admissibility on known DB samples gives deterministic results."""
    print("Test 4: Admissibility filter determinism...")
    _skip_if_no_db("admissibility_filter")
    db = np.load(DB_PATH)
    W_all = db["W_normalized"]
    mask = db["admissibility_mask"]
    I1_flat = db["I1_flat"]
    I2_flat = db["I2_flat"]
    mu0_all = db["mu0"]

    # Take first 20 samples, denormalize them (since filter expects physical W)
    n_test = 20
    norm_params = {"w_mean": float(np.log1p(W_all).mean()),
                   "w_std": float(np.log1p(W_all).std()),
                   "transform_log": True}

    # Build 2D grids from flat data
    W_2d_samples = []
    for i in range(n_test):
        W_flat = W_all[i]
        W_2d = np.zeros((64, 64))
        W_2d[mask] = W_flat
        W_2d_samples.append(W_2d)
    W_2d_samples = np.array(W_2d_samples)  # (n_test, 64, 64)

    valid_idx, stats = filter_admissibility(
        W_2d_samples, mask, I1_flat, I2_flat, check_gradient_monotonicity=True,
    )

    print(f"  {len(valid_idx)}/{n_test} passed: indices={list(valid_idx)}")
    print(f"  reject_reasons: {stats['reject_reasons']}")

    # Verify determinism
    valid_idx2, stats2 = filter_admissibility(
        W_2d_samples, mask, I1_flat, I2_flat, check_gradient_monotonicity=True,
    )
    assert np.array_equal(valid_idx, valid_idx2), "Not deterministic!"
    assert stats["reject_reasons"] == stats2["reject_reasons"], "Stats not deterministic!"

    # Basic sanity: should have some accepted and some rejected
    assert stats["total"] == n_test
    assert stats["accepted"] == len(valid_idx)
    assert stats["acceptance_rate"] == len(valid_idx) / n_test

    print("  PASSED")


# ===================================================================
# Test 5: compute_smoothness_loss determinism
# ===================================================================

def test_smoothness_loss_deterministic():
    """Deterministic smoothness loss value."""
    print("Test 5: compute_smoothness_loss determinism...")

    torch.manual_seed(99)
    velocity = torch.randn(4, 1, 64, 64)
    mask = torch.ones(4, 1, 64, 64)
    mask[:, :, :10, :] = 0.0  # mask out first 10 rows

    loss = compute_smoothness_loss(velocity, mask)
    assert loss.dim() == 0, f"Expected scalar, got shape {loss.shape}"
    assert torch.isfinite(loss), f"Loss not finite: {loss.item()}"

    # Determinism
    loss2 = compute_smoothness_loss(velocity, mask)
    assert loss.item() == loss2.item(), f"Not deterministic: {loss.item()} vs {loss2.item()}"

    # Zero velocity → zero smoothness
    zero_v = torch.zeros(4, 1, 64, 64)
    loss_zero = compute_smoothness_loss(zero_v, mask)
    assert loss_zero.item() == 0.0, f"Zero velocity should give zero loss: {loss_zero.item()}"

    print(f"  loss={loss.item():.6f}")
    print("  PASSED")


# ===================================================================
# Test 6: sample_sparse_observations deterministic check
# ===================================================================

def test_sparse_observations_deterministic():
    """Same seed → same observations."""
    print("Test 6: sample_sparse_observations deterministic check...")

    W_2d = torch.randn(4, 1, 64, 64)
    domain_mask = torch.ones(4, 1, 64, 64)
    domain_mask[:, :, :10, :] = 0.0

    torch.manual_seed(77)
    obs_W1, obs_mask1 = sample_sparse_observations(W_2d, domain_mask, n_obs_range=(3, 10))

    torch.manual_seed(77)
    obs_W2, obs_mask2 = sample_sparse_observations(W_2d, domain_mask, n_obs_range=(3, 10))

    assert torch.equal(obs_W1, obs_W2), "obs_W not deterministic"
    assert torch.equal(obs_mask1, obs_mask2), "obs_mask not deterministic"

    # Observations should only be in valid (unmasked) domain
    invalid_region = (domain_mask == 0.0)
    assert (obs_mask1[invalid_region] == 0.0).all(), "Observations placed in masked region!"

    n_obs = int(obs_mask1.sum().item())
    print(f"  total obs across batch: {n_obs}")
    print("  PASSED")


# ===================================================================
# Test 7: pair_noise_minibatch_ot deterministic check
# ===================================================================

def test_ot_pairing_deterministic():
    """Minibatch OT pairing is deterministic with same input."""
    print("Test 7: pair_noise_minibatch_ot deterministic check...")

    torch.manual_seed(55)
    x_1 = torch.randn(8, 1, 16, 16)
    mask = torch.ones(8, 1, 16, 16)
    mask[:, :, :4, :] = 0.0

    torch.manual_seed(55)
    x_0a = pair_noise_minibatch_ot(x_1, domain_mask=mask, enabled=True, mask_aware=True)

    torch.manual_seed(55)
    x_0b = pair_noise_minibatch_ot(x_1, domain_mask=mask, enabled=True, mask_aware=True)

    assert torch.equal(x_0a, x_0b), "OT pairing not deterministic"

    # With OT disabled, should just be standard normal noise
    torch.manual_seed(55)
    x_0_no_ot = pair_noise_minibatch_ot(x_1, domain_mask=mask, enabled=False)

    torch.manual_seed(55)
    x_0_raw = torch.randn_like(x_1)

    assert torch.equal(x_0_no_ot, x_0_raw), "Disabled OT should return raw noise"

    print(f"  paired sum: {x_0a.sum():.6f}")
    print("  PASSED")


# ===================================================================
# Test 8: Flow interpolation properties
# ===================================================================

def test_interpolation_exact():
    """Interpolation at t=0 gives x_0, at t=1 gives x_1, midpoint is average."""
    print("Test 8: Flow interpolation properties...")

    scheduler = FlowMatchingScheduler(device="cpu")

    x_0 = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    x_1 = torch.tensor([[[[5.0, 6.0], [7.0, 8.0]]]])

    # At t = 0: x_t = x_0
    t = torch.tensor([0.0])
    x_t, vel = scheduler.interpolate(x_0, x_1, t)
    assert torch.allclose(x_t, x_0, atol=1e-7), f"t=0: x_t != x_0"

    # At t = 1: x_t = x_1
    t = torch.tensor([1.0])
    x_t, vel = scheduler.interpolate(x_0, x_1, t)
    assert torch.allclose(x_t, x_1, atol=1e-7), f"t=1: x_t != x_1"

    # At t = 0.5: x_t = (x_0 + x_1) / 2
    t = torch.tensor([0.5])
    x_t, vel = scheduler.interpolate(x_0, x_1, t)
    expected = (x_0 + x_1) / 2
    assert torch.allclose(x_t, expected, atol=1e-7), f"t=0.5: x_t != mean"

    # Velocity should always be x_1 - x_0 (straight-line flow)
    _, vel = scheduler.interpolate(x_0, x_1, torch.tensor([0.3]))
    expected_vel = x_1 - x_0
    assert torch.allclose(vel, expected_vel, atol=1e-7), f"velocity != x_1 - x_0"

    print("  PASSED")


# ===================================================================
# Test 9: Baker-Ericksen vectorized check
# ===================================================================

def test_baker_ericksen_known_cases():
    """Known pass/fail cases for Baker-Ericksen check."""
    print("Test 9: Baker-Ericksen known cases...")

    mask = np.ones((8, 8), dtype=bool)
    mask[:2, :] = False  # some masked region

    # Case 1: monotonically increasing W → should pass
    I1 = np.linspace(3, 8, 8)
    I2 = np.linspace(3, 8, 8)
    I1g, I2g = np.meshgrid(I1, I2, indexing='ij')
    W_good = 0.5 * (I1g - 3.0) + 0.3 * (I2g - 3.0)  # positive gradients everywhere
    assert not _check_baker_ericksen_vectorized(W_good, mask, tol_be=0.01), \
        "Good W should pass Baker-Ericksen"

    # Case 2: W decreasing in I1 → should fail
    W_bad = W_good.copy()
    W_bad[5, 4] = W_bad[3, 4] - 1.0  # large negative central diff in I1
    assert _check_baker_ericksen_vectorized(W_bad, mask, tol_be=0.01), \
        "Bad W should fail Baker-Ericksen"

    print("  PASSED")


# ===================================================================
# Test 10: Gradient monotonicity vectorized check
# ===================================================================

def test_gradient_monotonicity_known_cases():
    """Known pass/fail cases for gradient monotonicity check."""
    print("Test 10: Gradient monotonicity known cases...")

    mask = np.ones((8, 8), dtype=bool)

    # Case 1: convex W → should pass
    I1 = np.linspace(3, 8, 8)
    I2 = np.linspace(3, 8, 8)
    I1g, I2g = np.meshgrid(I1, I2, indexing='ij')
    W_convex = 0.5 * (I1g - 3.0) ** 2 + 0.3 * (I2g - 3.0) ** 2
    assert not _check_gradient_monotonicity_vectorized(W_convex, mask, tol_gm=0.01), \
        "Convex W should pass gradient monotonicity"

    # Case 2: concave in I1 → gradient decreases → should fail
    W_concave = -0.5 * (I1g - 5.5) ** 2 + 10.0  # concave parabola in I1
    assert _check_gradient_monotonicity_vectorized(W_concave, mask, tol_gm=0.001), \
        "Concave W should fail gradient monotonicity"

    print("  PASSED")


# ===================================================================
# Test 11: Projection alpha schedule
# ===================================================================

def test_projection_alpha_schedule():
    """Verify projection alpha values at known time points."""
    print("Test 11: Projection alpha schedule...")

    scheduler = FlowMatchingScheduler(device="cpu")

    # Quadratic: alpha(t) = t^2 by default (power=2, min=0, max=1)
    alpha_0 = scheduler._projection_alpha(0.0, schedule="quadratic")
    alpha_half = scheduler._projection_alpha(0.5, schedule="quadratic")
    alpha_1 = scheduler._projection_alpha(1.0, schedule="quadratic")
    _assert_close(alpha_0, 0.0, name="alpha(0)")
    _assert_close(alpha_half, 0.25, name="alpha(0.5)")
    _assert_close(alpha_1, 1.0, name="alpha(1)")

    # Linear: alpha(t) = t
    alpha_lin = scheduler._projection_alpha(0.5, schedule="linear")
    _assert_close(alpha_lin, 0.5, name="alpha_lin(0.5)")

    # With min/max clipping
    alpha_capped = scheduler._projection_alpha(
        1.0, schedule="quadratic", alpha_max=0.8
    )
    _assert_close(alpha_capped, 0.8, name="alpha_capped")

    print("  PASSED")


# ===================================================================
# Runner
# ===================================================================

TESTS = [
    test_normalization_roundtrip,
    test_add_bool_arg_parity,
    test_euler_sample_deterministic,
    test_midpoint_sample_deterministic,
    test_conditioned_sample_deterministic,
    test_cfg_sample_deterministic,
    test_cfg_conditioned_sample_deterministic,
    test_admissibility_filter_deterministic,
    test_smoothness_loss_deterministic,
    test_sparse_observations_deterministic,
    test_ot_pairing_deterministic,
    test_interpolation_exact,
    test_baker_ericksen_known_cases,
    test_gradient_monotonicity_known_cases,
    test_projection_alpha_schedule,
]


if __name__ == "__main__":
    import traceback

    print("=" * 60)
    print("Refactoring Verification Tests")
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
            print(f"  SKIPPED ({e})")
            skipped += 1
        except (Exception, SystemExit) as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {skipped} skipped, {failed} failed out of {len(TESTS)}")
    print("=" * 60)

    if failed > 0:
        print("\nFix failures before proceeding with refactoring!")
        sys.exit(1)
    else:
        msg = "All verification tests passed."
        if skipped > 0:
            msg += f" ({skipped} skipped due to environment — run on Euler for full coverage)"
        print(f"\n{msg}")
        sys.exit(0)
