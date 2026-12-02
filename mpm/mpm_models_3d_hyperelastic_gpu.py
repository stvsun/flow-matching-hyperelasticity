"""
mpm_models_3d_hyperelastic_gpu.py
================================
GPU-accelerated 3-D hyperelastic MPM solver, API-compatible with the CPU
`MPMSolver3DHyperelastic`. Uses PyTorch tensors on CUDA (or MPS / CPU as
fallback) for all kernel operations; only the constitutive mesh query
round-trips to NumPy each step (the Delaunay barycentric search in
`ConstitutiveMeshModel` is CPU-only).

Design
------
* **Fixed 4×4×4 GIMP stencil** per particle — we rely on the driver scripts
  padding the grid with 3 ghost cells each side (which the existing
  `_initialize_domain` logic does), so every particle's stencil is a
  complete 64-node cube. The stencil index floor((x - X0)/h) assumes node
  spacing h, which the CPU grid has under 'grid-node-spacing': 'exact'.
* **Per-particle mass & volume** arrays `V0_p`, `mass_p` are first-class —
  `refine_near_contact` from `mpm_rubber_sphere_drop.py` sets them directly.
* **P2G scatter** uses `torch.Tensor.index_add_` on flat-indexed grid
  arrays — correct for atomic additions on CUDA.
* **G2P gather** uses `torch.gather` on the same flat indices.
* **Constitutive** moves `F_curr` to CPU → `mat_model.cauchy_stress_batch`
  (NumPy) → back to GPU. For the sphere-drop refinement study at 20 k
  particles the round-trip is ~1.4 MB × 2 / step = negligible.
* **BCs** mirror the CPU solver: rigid wall at y = 0 (`v_y ≥ 0`),
  optional symmetry planes on x = 0 and z = 0 (`v_x = 0`, `v_z = 0`).

Usage (drop-in):
    solver = MPMSolver3DHyperelasticGPU(config, device="cuda")
    for t in range(1, n_steps + 1):
        solver._timestepping(config, t)
"""
from __future__ import annotations
import os, sys, gc, shutil, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

try:
    import torch
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False

try:
    from numba import njit, prange
    _NUMBA_OK = True
except ImportError:
    _NUMBA_OK = False
    def njit(*args, **kwargs):
        def _dec(fn):
            return fn
        return _dec
    prange = range

# Reuse CPU particle initialisation + constitutive-selection logic from the
# existing module (avoids re-implementing the whole config → geometry →
# particle-grid pipeline).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_FLOW_DIR = os.path.join(os.path.dirname(_HERE), "flow_hyperelastic")
if _FLOW_DIR not in sys.path:
    sys.path.insert(0, _FLOW_DIR)

from mpm_models_3d_hyperelastic import MPMSolver3DHyperelastic, warn_if_cfl_exceeded
from shape_funcs import plane_mask   # <repo>/mpm_core, on sys.path via mpm_models_3d_hyperelastic

# Module-local defaults
C1_DEFAULT = 3.0e9
C2_DEFAULT = 0.6e9
K_DEFAULT = 150.0e9


# ─────────────────────────────────────────────────────────────────────────────
# Vectorized GIMP shape functions on torch tensors
# ─────────────────────────────────────────────────────────────────────────────
def _gimp_1d_func_torch(xp, x_nodes, h, lp):
    """1-D GIMP shape function, vectorized.
    xp: (N, K) — particle x (broadcast); x_nodes: (N, K) — stencil node x.
    Matches `shape_funcs_3d.gimp_1d_func_vectorized` identically, and like it
    is the cpGIMP kernel only for lp = h/2 (the value _gimp_3d_batch passes)."""
    r = (xp - x_nodes).abs()
    a = torch.clamp_min(h + lp / 2.0 - r, 0.0)
    b = torch.clamp_min(1.0 - r / h - lp / 2.0 / h, 0.0)
    c = torch.clamp_min(lp ** 2 - 4.0 * r ** 2, 0.0)
    return (
        torch.minimum((a ** 2) / (2.0 * h * lp),
                       torch.full_like(r, lp / 2.0 / h))
        + torch.minimum(b, torch.full_like(r, lp / h))
        + c / (4.0 * h * lp)
    )


def _gimp_1d_grad_torch(xp, x_nodes, h, lp, legacy_sign=False):
    """1-D GIMP gradient, vectorized. Matches `shape_funcs_3d.gimp_1d_grad_vectorized`:
    the region of r = |x_p - x_I| is selected with strict comparisons
    ('gimp-gradient': 'piecewise'); legacy_sign=True is the old sign()-based
    selection ('legacy_sign'), which adds half of two regions at a branch point."""
    r = (xp - x_nodes).abs()
    sgn_x = torch.sign(xp - x_nodes)
    a = h + lp / 2.0 - r
    if legacy_sign:
        sgn_a = 0.5 * (1.0 + torch.sign(a))
        sgn_b = 0.5 * (1.0 + torch.sign(1.0 - r / h - lp / 2.0 / h))
        sgn_a = torch.where(sgn_b > 0.9999, torch.zeros_like(r), sgn_a)
        sgn_c = 0.5 * (1.0 + torch.sign(lp / 2.0 - r))
        sgn_b = torch.where(sgn_c > 0.9999, torch.zeros_like(r), sgn_b)
    else:
        in_c = (lp / 2.0 - r) > 0.0
        in_b = ((1.0 - r / h - lp / 2.0 / h) > 0.0) & ~in_c
        in_a = (a > 0.0) & ~(in_b | in_c)
        sgn_a, sgn_b, sgn_c = (m.to(r.dtype) for m in (in_a, in_b, in_c))
    return -sgn_x * (
        sgn_a * a / (h * lp)
        + sgn_b / h
        + sgn_c * r / (0.5 * h * lp)
    )


def _gimp_3d_batch(pos, Xg, Yg, Zg, h, legacy_sign=False):
    """
    Build a 4x4x4 GIMP stencil for every particle in one batched torch op.

    Parameters
    ----------
    pos : (N, 3) torch.Tensor
    Xg, Yg, Zg : (nx,), (ny,), (nz,) torch.Tensor — 1-D grid coordinates
    h : (3,) torch.Tensor — grid spacing (hx, hy, hz)
    legacy_sign : bool — 'gimp-gradient' == 'legacy_sign' (see _gimp_1d_grad_torch)

    Returns
    -------
    flat_idx : (N, 64) torch.int64 — flattened grid-node index per stencil slot
    w        : (N, 64) torch.Tensor — shape function value
    dw       : (N, 64, 3) torch.Tensor — gradient in (x, y, z)
    valid    : (N, 64) torch.bool — whether the stencil node lies inside the grid
    """
    N = pos.shape[0]
    device = pos.device
    dtype = pos.dtype
    hx, hy, hz = h[0], h[1], h[2]
    nx, ny, nz = Xg.shape[0], Yg.shape[0], Zg.shape[0]

    # Particle-radius (half grid) for GIMP
    lp = h / 2.0

    # Base node index per axis: floor((pos - X0) / h) - 1 gives the lowest of
    # the 4-node stencil (center-of-mass offset of ~h/4 → stencil covers
    # [-h−lp, +h+lp] around the particle).
    def _stencil_indices(p, X, h_ax, n_ax):
        i0 = torch.floor((p - X[0]) / h_ax).long() - 1   # (N,)
        k = torch.arange(4, device=device, dtype=torch.int64)
        idx = i0[:, None] + k[None, :]                    # (N, 4)
        valid = (idx >= 0) & (idx < n_ax)
        idx_safe = torch.clamp(idx, 0, n_ax - 1)          # for indexing
        return idx_safe, valid

    ix, vx = _stencil_indices(pos[:, 0], Xg, hx, nx)      # (N, 4), (N, 4)
    iy, vy = _stencil_indices(pos[:, 1], Yg, hy, ny)
    iz, vz = _stencil_indices(pos[:, 2], Zg, hz, nz)

    # Node coordinates for the stencil
    x_nodes = Xg[ix]   # (N, 4)
    y_nodes = Yg[iy]
    z_nodes = Zg[iz]

    # 1-D shape functions + gradients, broadcast via pos[:, None]
    wx = _gimp_1d_func_torch(pos[:, 0:1], x_nodes, hx, lp[0])   # (N, 4)
    wy = _gimp_1d_func_torch(pos[:, 1:2], y_nodes, hy, lp[1])
    wz = _gimp_1d_func_torch(pos[:, 2:3], z_nodes, hz, lp[2])
    dwx = _gimp_1d_grad_torch(pos[:, 0:1], x_nodes, hx, lp[0], legacy_sign)  # (N, 4)
    dwy = _gimp_1d_grad_torch(pos[:, 1:2], y_nodes, hy, lp[1], legacy_sign)
    dwz = _gimp_1d_grad_torch(pos[:, 2:3], z_nodes, hz, lp[2], legacy_sign)

    # Outer-product to 3-D: flatten (4, 4, 4) → 64
    W = wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]   # (N,4,4,4)
    DWx = dwx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]
    DWy = wx[:, :, None, None] * dwy[:, None, :, None] * wz[:, None, None, :]
    DWz = wx[:, :, None, None] * wy[:, None, :, None] * dwz[:, None, None, :]
    w = W.reshape(N, 64).to(dtype)
    dw = torch.stack([DWx.reshape(N, 64), DWy.reshape(N, 64), DWz.reshape(N, 64)],
                      dim=-1).to(dtype)

    # Validity: valid in every axis
    valid = (vx[:, :, None, None] & vy[:, None, :, None] & vz[:, None, None, :])
    valid = valid.reshape(N, 64)
    # Zero out weights/gradients for invalid stencil slots.
    w = torch.where(valid, w, torch.zeros_like(w))
    dw = torch.where(valid[..., None], dw, torch.zeros_like(dw))

    # Flat grid index: ix*ny*nz + iy*nz + iz, broadcast to (N, 4, 4, 4)
    IX = ix[:, :, None, None].expand(-1, -1, 4, 4)
    IY = iy[:, None, :, None].expand(-1, 4, -1, 4)
    IZ = iz[:, None, None, :].expand(-1, 4, 4, -1)
    flat_idx = (IX * (ny * nz) + IY * nz + IZ).reshape(N, 64)
    return flat_idx, w, dw, valid


# ─────────────────────────────────────────────────────────────────────────────
# Compiled Sum-Factorized Tensor-Product GIMP + P2G + G2P Kernels (Numba CPU)
# ─────────────────────────────────────────────────────────────────────────────
@njit(fastmath=False, cache=True)
def _gimp_1d_eval_numba(pos, Xg, Yg, Zg, h, legacy_sign, base_idx, w1d, dw1d):
    """Evaluate 1-D cpGIMP weights and gradients along (x, y, z) for N particles.
    Uses the formally verified branchless concave-trapezoid envelope
    (`UnstructuredConstitutiveMesh.gimp_piecewise_grad_envelope`) when
    `legacy_sign=False`."""
    N = pos.shape[0]
    for ax in range(3):
        X_ax = Xg if ax == 0 else (Yg if ax == 1 else Zg)
        n_ax = X_ax.shape[0]
        x0 = X_ax[0]
        h_ax = h[ax]
        inv_h = 1.0 / h_ax
        lp = 0.5 * h_ax
        for p in range(N):
            xp = pos[p, ax]
            i0 = int(np.floor((xp - x0) / h_ax)) - 1
            base_idx[p, ax] = i0
            for k in range(4):
                idx = i0 + k
                if idx < 0 or idx >= n_ax:
                    w1d[p, ax, k] = 0.0
                    dw1d[p, ax, k] = 0.0
                else:
                    d = xp - X_ax[idx]
                    r = abs(d)
                    u = r * inv_h
                    a_u = max(1.25 - u, 0.0)
                    b_u = max(0.75 - u, 0.0)
                    c_u = max(0.25 - 4.0 * u * u, 0.0)
                    w1d[p, ax, k] = min(a_u * a_u, 0.25) + min(b_u, 0.5) + 0.5 * c_u
                    s = 1.0 if d > 0.0 else (-1.0 if d < 0.0 else 0.0)
                    if not legacy_sign:
                        dw1d[p, ax, k] = -s * inv_h * min(min(2.0 * a_u, 1.0), 4.0 * u)
                    else:
                        a = h_ax + 0.5 * lp - r
                        sa = 0.5 * (1.0 + (1.0 if a > 0.0 else (-1.0 if a < 0.0 else 0.0)))
                        b_arg = 1.0 - r / h_ax - 0.5 * lp / h_ax
                        sb = 0.5 * (1.0 + (1.0 if b_arg > 0.0 else (-1.0 if b_arg < 0.0 else 0.0)))
                        if sb > 0.9999:
                            sa = 0.0
                        c_arg = 0.5 * lp - r
                        sc = 0.5 * (1.0 + (1.0 if c_arg > 0.0 else (-1.0 if c_arg < 0.0 else 0.0)))
                        if sc > 0.9999:
                            sb = 0.0
                        dw1d[p, ax, k] = -s * (sa * a / (h_ax * lp) + sb / h_ax + sc * r / (0.5 * h_ax * lp))


@njit(fastmath=False, cache=True)
def _p2g_sumfact_numba(base_idx, w1d, dw1d, vel, mass_p, V0_p, J_, stress, dims, grid_m, grid_v, grid_fint):
    """Sum-factorized tensor-product P2G scatter over the 4x4x4 stencil."""
    N = base_idx.shape[0]
    nx, ny, nz = dims[0], dims[1], dims[2]
    ny_nz = ny * nz
    for p in range(N):
        ix0, iy0, iz0 = base_idx[p, 0], base_idx[p, 1], base_idx[p, 2]
        mp = mass_p[p]
        vx_p, vy_p, vz_p = vel[p, 0], vel[p, 1], vel[p, 2]
        vq = V0_p[p] * J_[p]
        t00 = vq * stress[p, 0, 0]; t01 = vq * stress[p, 0, 1]; t02 = vq * stress[p, 0, 2]
        t10 = vq * stress[p, 1, 0]; t11 = vq * stress[p, 1, 1]; t12 = vq * stress[p, 1, 2]
        t20 = vq * stress[p, 2, 0]; t21 = vq * stress[p, 2, 1]; t22 = vq * stress[p, 2, 2]

        for i in range(4):
            ix = ix0 + i
            if ix < 0 or ix >= nx:
                continue
            wi = w1d[p, 0, i]
            gi = dw1d[p, 0, i]
            base_x = ix * ny_nz
            for j in range(4):
                iy = iy0 + j
                if iy < 0 or iy >= ny:
                    continue
                wj = w1d[p, 1, j]
                gj = dw1d[p, 1, j]
                wij = wi * wj
                gx_ij = gi * wj
                gy_ij = wi * gj
                mw_ij = mp * wij

                fxy0 = gx_ij * t00 + gy_ij * t10
                fxy1 = gx_ij * t01 + gy_ij * t11
                fxy2 = gx_ij * t02 + gy_ij * t12
                fz0 = wij * t20
                fz1 = wij * t21
                fz2 = wij * t22

                base_xy = base_x + iy * nz
                for k in range(4):
                    iz = iz0 + k
                    if iz < 0 or iz >= nz:
                        continue
                    idx = base_xy + iz
                    wk = w1d[p, 2, k]
                    gk = dw1d[p, 2, k]
                    mw = mw_ij * wk
                    grid_m[idx] += mw
                    grid_v[idx, 0] += mw * vx_p
                    grid_v[idx, 1] += mw * vy_p
                    grid_v[idx, 2] += mw * vz_p
                    grid_fint[idx, 0] += wk * fxy0 + gk * fz0
                    grid_fint[idx, 1] += wk * fxy1 + gk * fz1
                    grid_fint[idx, 2] += wk * fxy2 + gk * fz2


@njit(parallel=True, fastmath=False, cache=True)
def _g2p_sumfact_numba(base_idx, w1d, dw1d, grid_v, grid_acc, dt, dims, pos, vel, F_prev, F_curr, legacy_transposed):
    """Parallel sum-factorized tensor-product G2P gather + F update over the 4x4x4 stencil."""
    N = base_idx.shape[0]
    nx, ny, nz = dims[0], dims[1], dims[2]
    ny_nz = ny * nz
    for p in prange(N):
        ix0, iy0, iz0 = base_idx[p, 0], base_idx[p, 1], base_idx[p, 2]
        f00 = F_curr[p, 0, 0]; f01 = F_curr[p, 0, 1]; f02 = F_curr[p, 0, 2]
        f10 = F_curr[p, 1, 0]; f11 = F_curr[p, 1, 1]; f12 = F_curr[p, 1, 2]
        f20 = F_curr[p, 2, 0]; f21 = F_curr[p, 2, 1]; f22 = F_curr[p, 2, 2]
        F_prev[p, 0, 0] = f00; F_prev[p, 0, 1] = f01; F_prev[p, 0, 2] = f02
        F_prev[p, 1, 0] = f10; F_prev[p, 1, 1] = f11; F_prev[p, 1, 2] = f12
        F_prev[p, 2, 0] = f20; F_prev[p, 2, 1] = f21; F_prev[p, 2, 2] = f22

        dpx = 0.0; dpy = 0.0; dpz = 0.0
        dvx = 0.0; dvy = 0.0; dvz = 0.0
        L00 = 0.0; L01 = 0.0; L02 = 0.0
        L10 = 0.0; L11 = 0.0; L12 = 0.0
        L20 = 0.0; L21 = 0.0; L22 = 0.0

        for i in range(4):
            ix = ix0 + i
            if ix < 0 or ix >= nx:
                continue
            wi = w1d[p, 0, i]
            gi = dw1d[p, 0, i]
            base_x = ix * ny_nz
            v_ww0 = 0.0; v_ww1 = 0.0; v_ww2 = 0.0
            v_gw0 = 0.0; v_gw1 = 0.0; v_gw2 = 0.0
            v_wg0 = 0.0; v_wg1 = 0.0; v_wg2 = 0.0
            a_ww0 = 0.0; a_ww1 = 0.0; a_ww2 = 0.0
            for j in range(4):
                iy = iy0 + j
                if iy < 0 or iy >= ny:
                    continue
                wj = w1d[p, 1, j]
                gj = dw1d[p, 1, j]
                base_xy = base_x + iy * nz
                vw0 = 0.0; vw1 = 0.0; vw2 = 0.0
                vg0 = 0.0; vg1 = 0.0; vg2 = 0.0
                aw0 = 0.0; aw1 = 0.0; aw2 = 0.0
                for k in range(4):
                    iz = iz0 + k
                    if iz < 0 or iz >= nz:
                        continue
                    idx = base_xy + iz
                    wk = w1d[p, 2, k]
                    gk = dw1d[p, 2, k]
                    vx = grid_v[idx, 0]; vy = grid_v[idx, 1]; vz = grid_v[idx, 2]
                    ax = grid_acc[idx, 0]; ay = grid_acc[idx, 1]; az = grid_acc[idx, 2]
                    vw0 += wk * vx; vw1 += wk * vy; vw2 += wk * vz
                    vg0 += gk * vx; vg1 += gk * vy; vg2 += gk * vz
                    aw0 += wk * ax; aw1 += wk * ay; aw2 += wk * az
                v_ww0 += wj * vw0; v_ww1 += wj * vw1; v_ww2 += wj * vw2
                v_gw0 += gj * vw0; v_gw1 += gj * vw1; v_gw2 += gj * vw2
                v_wg0 += wj * vg0; v_wg1 += wj * vg1; v_wg2 += wj * vg2
                a_ww0 += wj * aw0; a_ww1 += wj * aw1; a_ww2 += wj * aw2
            dpx += wi * v_ww0; dpy += wi * v_ww1; dpz += wi * v_ww2
            dvx += wi * a_ww0; dvy += wi * a_ww1; dvz += wi * a_ww2
            L00 += gi * v_ww0; L10 += gi * v_ww1; L20 += gi * v_ww2
            L01 += wi * v_gw0; L11 += wi * v_gw1; L21 += wi * v_gw2
            L02 += wi * v_wg0; L12 += wi * v_wg1; L22 += wi * v_wg2

        pos[p, 0] += dt * dpx; pos[p, 1] += dt * dpy; pos[p, 2] += dt * dpz
        vel[p, 0] += dt * dvx; vel[p, 1] += dt * dvy; vel[p, 2] += dt * dvz

        if legacy_transposed:
            d00 = 1.0 + dt * L00; d01 = dt * L10; d02 = dt * L20
            d10 = dt * L01; d11 = 1.0 + dt * L11; d12 = dt * L21
            d20 = dt * L02; d21 = dt * L12; d22 = 1.0 + dt * L22
        else:
            d00 = 1.0 + dt * L00; d01 = dt * L01; d02 = dt * L02
            d10 = dt * L10; d11 = 1.0 + dt * L11; d12 = dt * L12
            d20 = dt * L20; d21 = dt * L21; d22 = dt * L22
            d22 = 1.0 + dt * L22

        F_curr[p, 0, 0] = d00 * f00 + d01 * f10 + d02 * f20
        F_curr[p, 0, 1] = d00 * f01 + d01 * f11 + d02 * f21
        F_curr[p, 0, 2] = d00 * f02 + d01 * f12 + d02 * f22
        F_curr[p, 1, 0] = d10 * f00 + d11 * f10 + d12 * f20
        F_curr[p, 1, 1] = d10 * f01 + d11 * f11 + d12 * f21
        F_curr[p, 1, 2] = d10 * f02 + d11 * f12 + d12 * f22
        F_curr[p, 2, 0] = d20 * f00 + d21 * f10 + d22 * f20
        F_curr[p, 2, 1] = d20 * f01 + d21 * f11 + d22 * f21
        F_curr[p, 2, 2] = d20 * f02 + d21 * f12 + d22 * f22


# ─────────────────────────────────────────────────────────────────────────────
# GPU solver
# ─────────────────────────────────────────────────────────────────────────────
class MPMSolver3DHyperelasticGPU:
    """Drop-in GPU replacement for MPMSolver3DHyperelastic."""

    def __init__(self, config, device: str = "cuda",
                 dtype: "torch.dtype" = None):
        if not _TORCH_OK:
            raise RuntimeError("torch is not available")
        self.device = torch.device(device)
        self.dtype = dtype if dtype is not None else torch.float64

        # Reuse the CPU class solely to build the initial state (mat_model +
        # particle placement). Then move everything to GPU.
        cpu = MPMSolver3DHyperelastic(config)
        self.mat_model = cpu.mat_model
        # options parsed by the CPU constructor; the grid is the CPU grid
        self.velocity_gradient = cpu.velocity_gradient
        self.grid_node_spacing = cpu.grid_node_spacing
        self.gimp_gradient = cpu.gimp_gradient
        self.wave_speed = cpu.wave_speed
        self._cfl_checked = False
        self.spacing = np.asarray(cpu.spacing, dtype=np.float64).copy()
        self.bar_length = cpu.bar_length
        self.bar_width = cpu.bar_width
        self.bar_depth = cpu.bar_depth
        self.num_grid_dimensions = cpu.num_grid_dimensions
        # Grid coordinate arrays
        self.Xg = torch.tensor(cpu.Xg, device=self.device, dtype=self.dtype)
        self.Yg = torch.tensor(cpu.Yg, device=self.device, dtype=self.dtype)
        self.Zg = torch.tensor(cpu.Zg, device=self.device, dtype=self.dtype)
        self.grid_orig = cpu.grid_orig.copy()

        # Particle state → torch on device
        self.pos = torch.tensor(cpu.pos, device=self.device, dtype=self.dtype)
        self.pos0 = torch.tensor(cpu.pos0, device=self.device, dtype=self.dtype)
        self.vel = torch.tensor(cpu.vel, device=self.device, dtype=self.dtype)
        self.F_prev = torch.tensor(cpu.F_prev, device=self.device, dtype=self.dtype)
        self.F_curr = torch.tensor(cpu.F_curr, device=self.device, dtype=self.dtype)
        self.J_ = torch.tensor(cpu.J_, device=self.device, dtype=self.dtype)
        self.stress = torch.tensor(cpu.stress, device=self.device, dtype=self.dtype)

        # Masses/volumes: scalar defaults from CPU, also per-particle arrays
        self.V0 = float(cpu.V0)
        self.mass = float(cpu.mass)
        self.num_particles = int(cpu.num_particles)
        self.V0_p = torch.full((self.num_particles,), self.V0,
                                 device=self.device, dtype=self.dtype)
        self.mass_p = torch.full((self.num_particles,), self.mass,
                                   device=self.device, dtype=self.dtype)

        # Grid state tensors (flat-indexed)
        nx, ny, nz = self.num_grid_dimensions
        self.n_grid = nx * ny * nz
        self.grid_m = torch.zeros(self.n_grid, device=self.device, dtype=self.dtype)
        self.grid_v = torch.zeros((self.n_grid, 3), device=self.device, dtype=self.dtype)
        self.grid_acc = torch.zeros((self.n_grid, 3), device=self.device, dtype=self.dtype)
        self.grid_fint = torch.zeros((self.n_grid, 3), device=self.device, dtype=self.dtype)

        # Scalar BC helpers & preallocated 1-D stencil buffers
        self.eye3 = torch.eye(3, device=self.device, dtype=self.dtype)
        self._h = torch.tensor(self.spacing, device=self.device, dtype=self.dtype)
        self._grid_dims_np = np.asarray(self.num_grid_dimensions, dtype=np.int64)
        self._base_idx_1d = None
        self._w1d = None
        self._dw1d = None
        self._plane_cache_key = None
        self.mpm_kernel_backend = config.get("mpm-kernel-backend", "sumfact")

        # Unstructured GPU constitutive backend
        self.hyper_backend = config.get("hyper-backend", "legacy-cpu")
        self.unstructured_gpu_adapter = None
        self.constitutive_time_s = 0.0
        self.constitutive_calls = 0
        if self.hyper_backend == "gpu-unstructured":
            unstructured_mesh = config.get("unstructured-mesh")
            mesh_path = config.get("unstructured-mesh-path", config.get("flow-mesh-path"))
            if unstructured_mesh is None and mesh_path is not None:
                from mesh_unstructured import UnstructuredConstitutiveMesh
                if bool(config.get("unstructured-remesh", False)):
                    unstructured_mesh = UnstructuredConstitutiveMesh.remesh_from_structured_npz(mesh_path)
                else:
                    unstructured_mesh = UnstructuredConstitutiveMesh.load_npz(mesh_path)
            if unstructured_mesh is not None:
                from mpm_adapter_principal_gpu import UnstructuredMPMAdapterPrincipalGPU
                bulk_K = float(config.get("elasticity-K", config.get("hyper-K", K_DEFAULT)))
                isochoric = bool(config.get("hyper-isochoric", True))
                deg_tol = float(config.get("hyper-degenerate-tol", 1e-2))
                self.unstructured_gpu_adapter = UnstructuredMPMAdapterPrincipalGPU.from_mesh(
                    unstructured_mesh,
                    bulk_modulus_K=bulk_K,
                    isochoric=isochoric,
                    degenerate_tol=deg_tol,
                    device=str(self.device),
                    dtype=self.dtype,
                )

        # Initial stress via constitutive call
        self._constitutive()
        self.constitutive_time_s = 0.0
        self.constitutive_calls = 0
        if _NUMBA_OK and self.device.type == "cpu" and self.mpm_kernel_backend == "sumfact":
            self._warmup_numba_kernels()
        del cpu
        gc.collect()

    def _warmup_numba_kernels(self):
        """Trigger Numba JIT compilation for the solver's dtype during __init__."""
        np_dtype = self.pos.numpy().dtype
        b_idx = np.zeros((1, 3), dtype=np.int64)
        w1 = np.zeros((1, 3, 4), dtype=np_dtype)
        dw1 = np.zeros((1, 3, 4), dtype=np_dtype)
        p1 = self.pos[:1].numpy().copy()
        v1 = self.vel[:1].numpy().copy()
        m1 = self.mass_p[:1].numpy().copy()
        v01 = self.V0_p[:1].numpy().copy()
        j1 = self.J_[:1].numpy().copy()
        s1 = self.stress[:1].numpy().copy()
        fp1 = self.F_prev[:1].numpy().copy()
        fc1 = self.F_curr[:1].numpy().copy()
        gm = np.zeros(self.n_grid, dtype=np_dtype)
        gv = np.zeros((self.n_grid, 3), dtype=np_dtype)
        ga = np.zeros((self.n_grid, 3), dtype=np_dtype)
        gf = np.zeros((self.n_grid, 3), dtype=np_dtype)
        _gimp_1d_eval_numba(p1, self.Xg.numpy(), self.Yg.numpy(), self.Zg.numpy(),
                            self.spacing, False, b_idx, w1, dw1)
        _p2g_sumfact_numba(b_idx, w1, dw1, v1, m1, v01, j1, s1,
                           self._grid_dims_np, gm, gv, gf)
        _g2p_sumfact_numba(b_idx, w1, dw1, gv, ga, 0.0,
                           self._grid_dims_np, p1, v1, fp1, fc1, False)

    # ── After initialisation, the driver may resize per-particle arrays
    # ── via mask_to_sphere / refine_near_contact on numpy data. Sync back.
    def sync_from_numpy(self):
        """Call after the driver mutates `pos`, `pos0`, `vel`, `F_*`, `J_`,
        `stress`, `V0_p`, `mass_p`, `num_particles` as numpy arrays — typical
        after sphere-mask + local refinement. This recreates the torch
        tensors on the configured device."""
        for attr in ("pos", "pos0", "vel", "F_prev", "F_curr", "J_", "stress",
                      "V0_p", "mass_p"):
            arr = getattr(self, attr)
            if isinstance(arr, np.ndarray):
                setattr(self, attr, torch.tensor(arr, device=self.device,
                                                    dtype=self.dtype))
        self.num_particles = int(self.pos.shape[0])
        self._grid_dims_np = np.asarray(self.num_grid_dimensions, dtype=np.int64)
        self._base_idx_1d = None
        self._plane_cache_key = None
        if getattr(self, "unstructured_gpu_adapter", None) is not None:
            self.unstructured_gpu_adapter.query_engine.reset_cache()

    # ── Constitutive ─────────────────────────────────────────────────────────

    def _constitutive(self):
        """Cauchy stress + J from F_curr.
        If unstructured_gpu_adapter is active, computes entirely on GPU.
        Otherwise falls back to CPU mat_model."""
        t0 = time.perf_counter()
        if getattr(self, "unstructured_gpu_adapter", None) is not None:
            self.stress, self.J_ = self.unstructured_gpu_adapter.cauchy_stress_batch(self.F_curr)
            self.constitutive_time_s += time.perf_counter() - t0
            self.constitutive_calls += 1
            return
        F_np = self.F_curr.detach().cpu().numpy()
        stress_np = self.mat_model.cauchy_stress_batch(F_np)
        self.stress = torch.from_numpy(np.ascontiguousarray(stress_np)).to(
            device=self.device, dtype=self.dtype)
        self.J_ = torch.linalg.det(self.F_curr)
        self.constitutive_time_s += time.perf_counter() - t0
        self.constitutive_calls += 1

    # ── Grid operations ──────────────────────────────────────────────────────

    def _reset_grid(self):
        self.grid_m.zero_()
        self.grid_v.zero_()
        self.grid_acc.zero_()
        self.grid_fint.zero_()

    def _eval_gimp_1d_cpu(self):
        N = self.pos.shape[0]
        if self._base_idx_1d is None or self._base_idx_1d.shape[0] != N:
            self._base_idx_1d = torch.empty((N, 3), dtype=torch.int64)
            self._w1d = torch.empty((N, 3, 4), dtype=self.dtype)
            self._dw1d = torch.empty((N, 3, 4), dtype=self.dtype)
        self._grid_dims_np = np.asarray(self.num_grid_dimensions, dtype=np.int64)
        _gimp_1d_eval_numba(
            self.pos.numpy(),
            self.Xg.numpy(),
            self.Yg.numpy(),
            self.Zg.numpy(),
            self.spacing,
            self.gimp_gradient == "legacy_sign",
            self._base_idx_1d.numpy(),
            self._w1d.numpy(),
            self._dw1d.numpy(),
        )
        return self._base_idx_1d, self._w1d, self._dw1d

    def _p2g(self, flat_idx, w, dw):
        if _NUMBA_OK and self.device.type == "cpu" and w.ndim == 3:
            _p2g_sumfact_numba(
                flat_idx.numpy(),
                w.numpy(),
                dw.numpy(),
                self.vel.numpy(),
                self.mass_p.numpy(),
                self.V0_p.numpy(),
                self.J_.numpy(),
                self.stress.numpy(),
                self._grid_dims_np,
                self.grid_m.numpy(),
                self.grid_v.numpy(),
                self.grid_fint.numpy(),
            )
            return

        mass_p = self.mass_p                            # (N,)
        V0_p = self.V0_p
        J_ = self.J_                                     # (N,)
        v_q = V0_p * J_                                 # (N,)

        # Mass scatter: grid_m[flat_idx[n, k]] += mass_p[n] * w[n, k]
        flat = flat_idx.reshape(-1)                      # (N*64,)
        mw_2d = mass_p[:, None] * w                      # (N, 64)
        self.grid_m.index_add_(0, flat, mw_2d.reshape(-1))

        # Pre-multiply v_q * stress (N, 3, 3) before batched GEMM with dw (N, 64, 3)
        vq_stress = v_q[:, None, None] * self.stress
        vq_dwS = torch.bmm(dw, vq_stress)                # (N, 64, 3)
        if self.device.type == "cpu":
            for c in range(3):
                self.grid_v[:, c].index_add_(0, flat, (mw_2d * self.vel[:, c:c + 1]).reshape(-1))
                self.grid_fint[:, c].index_add_(0, flat, vq_dwS[:, :, c].reshape(-1))
        else:
            mwv = (mw_2d[:, :, None] * self.vel[:, None, :]).reshape(-1, 3)
            self.grid_v.index_add_(0, flat, mwv)
            self.grid_fint.index_add_(0, flat, vq_dwS.reshape(-1, 3))

    def _grid_solve(self, dt):
        # Guard against divide-by-zero on empty cells
        gm = self.grid_m.unsqueeze(-1)                   # (n_grid, 1)
        mask = gm > 1e-30
        gm_safe = torch.clamp(gm, min=1e-30)
        self.grid_acc = torch.where(mask, -self.grid_fint / gm_safe,
                                      torch.zeros_like(self.grid_fint))
        self.grid_v = torch.where(mask, self.grid_v / gm_safe,
                                    torch.zeros_like(self.grid_v))
        self.grid_v = self.grid_v + self.grid_acc * dt

        # Boundary conditions — same as CPU _grid_solve.
        grid_v_nc = self.grid_v.clone()

        # Rigid wall at y = 0: v_y clamped to max(0, v_y) via macaulay
        # Use a 3-D view into the flat grid. Nodes on or below each plane:
        # shape_funcs.plane_mask (as the CPU solver).
        nx, ny, nz = self.num_grid_dimensions
        gv = self.grid_v.view(nx, ny, nz, 3)
        h_x, h_y, h_z = self.spacing
        mode = self.grid_node_spacing
        cache_key = (id(self.Xg), id(self.Yg), id(self.Zg), mode, h_x, h_y, h_z)
        if self._plane_cache_key != cache_key:
            wall_mask = plane_mask(self.Yg, h_y, mode)
            xsym_mask = plane_mask(self.Xg, h_x, mode)
            zsym_mask = plane_mask(self.Zg, h_z, mode)
            self._idx_y = wall_mask.nonzero(as_tuple=True)[0] if wall_mask.any() else None
            self._idx_x = xsym_mask.nonzero(as_tuple=True)[0] if xsym_mask.any() else None
            self._idx_z = zsym_mask.nonzero(as_tuple=True)[0] if zsym_mask.any() else None
            self._plane_cache_key = cache_key

        if self._idx_y is not None:
            gv[:, self._idx_y, :, 1] = torch.clamp_min(gv[:, self._idx_y, :, 1], 0.0)
        if self._idx_x is not None:
            gv[self._idx_x, :, :, 0] = 0.0
        if self._idx_z is not None:
            gv[:, :, self._idx_z, 2] = 0.0

        self.grid_v = gv.reshape(self.n_grid, 3)
        # Correct acceleration for the BC-applied velocity change.
        self.grid_acc = self.grid_acc + (self.grid_v - grid_v_nc) / dt

    def _g2p(self, flat_idx, w, dw, dt):
        if _NUMBA_OK and self.device.type == "cpu" and w.ndim == 3:
            if self.F_prev.shape != self.F_curr.shape or self.F_prev.data_ptr() == self.F_curr.data_ptr():
                self.F_prev = torch.empty_like(self.F_curr)
            _g2p_sumfact_numba(
                flat_idx.numpy(),
                w.numpy(),
                dw.numpy(),
                self.grid_v.numpy(),
                self.grid_acc.numpy(),
                float(dt),
                self._grid_dims_np,
                self.pos.numpy(),
                self.vel.numpy(),
                self.F_prev.numpy(),
                self.F_curr.numpy(),
                self.velocity_gradient == "legacy_transposed",
            )
            self._constitutive()
            return

        # Before updating, stash F_prev = F_curr
        self.F_prev = self.F_curr.clone()

        # Gather grid velocity / acceleration at each particle's 64 stencil nodes
        N = self.num_particles
        flat = flat_idx.reshape(-1)                              # (N*64,)
        gv = self.grid_v.index_select(0, flat).reshape(N, 64, 3)
        ga = self.grid_acc.index_select(0, flat).reshape(N, 64, 3)

        # Fused 4-channel stencil contraction: W_all = [w, dw_x, dw_y, dw_z] of shape (N, 4, 64)
        W_all = torch.cat([w.unsqueeze(1), dw.transpose(1, 2)], dim=1)
        P_v = dt * torch.bmm(W_all, gv)                          # (N, 4, 3)
        dpos = P_v[:, 0, :]                                      # (N, 3)
        dvel = dt * torch.bmm(w.unsqueeze(1), ga).squeeze(1)     # (N, 3)
        self.pos = self.pos + dpos
        self.vel = self.vel + dvel

        # dF_q = I + dt L, L_ij = sum_k gv[k, i] dw[k, j]
        if self.velocity_gradient == "legacy_transposed":
            dFnoI = P_v[:, 1:, :]
        else:
            dFnoI = P_v[:, 1:, :].transpose(1, 2)                # (N, 3, 3)
        dF_q = dFnoI + self.eye3[None, :, :]
        self.F_curr = torch.bmm(dF_q, self.F_prev)

        # Refresh stress + J
        self._constitutive()

    # ── Time step ─────────────────────────────────────────────────────────────

    def _timestepping(self, config, t):
        if _NUMBA_OK and self.device.type == "cpu" and self.mpm_kernel_backend == "sumfact":
            flat_idx, w, dw = self._eval_gimp_1d_cpu()
        else:
            flat_idx, w, dw, _ = _gimp_3d_batch(
                self.pos, self.Xg, self.Yg, self.Zg, self._h,
                legacy_sign=self.gimp_gradient == "legacy_sign")
        dt = float(config["dt"])
        if not self._cfl_checked:
            self._cfl_checked = True
            warn_if_cfl_exceeded(dt, self.spacing, self.wave_speed, "MPMSolver3DHyperelasticGPU")
        self._reset_grid()
        self._p2g(flat_idx, w, dw)
        self._grid_solve(dt)
        self._g2p(flat_idx, w, dw, dt)

    # ── VTK output (delegates to CPU-format after copying tensors back) ──────

    def _output_vtk(self, config, t_step):
        var_names = config.get("out-var-names", ["vel", "pres", "J"])
        fname = (config["out-directory"] + config["out-vtk-format"]).format(t_step)
        N = self.num_particles

        pos = self.pos.detach().cpu().numpy()
        vel = self.vel.detach().cpu().numpy()
        stress = self.stress.detach().cpu().numpy()
        J_ = self.J_.detach().cpu().numpy()

        with open(fname, "w", encoding="utf-8") as f:
            f.write("# vtk DataFile Version 2.0\nHyperelastic MPM (GPU)\nASCII\n"
                    "DATASET UNSTRUCTURED_GRID\n")
            f.write(f"POINTS {N} float\n")
            for p in range(N):
                f.write(f"{pos[p,0]}\t{pos[p,1]}\t{pos[p,2]}\n")
            f.write(f"CELLS {N} {N*2}\n")
            for p in range(N):
                f.write(f"1\t{p}\n")
            f.write(f"CELL_TYPES {N}\n" + "1\n" * N)
            f.write(f"POINT_DATA {N}\n")

            if any(k in var_names for k in ("velocity", "vel")):
                f.write("VECTORS velocity float\n")
                for p in range(N):
                    f.write(f"{vel[p,0]}\t{vel[p,1]}\t{vel[p,2]}\n")

            if any(k in var_names for k in ("pressure", "pres")):
                pres = np.einsum("nij,ij->n", stress, np.eye(3) / 3.0)
                f.write("SCALARS pressure float\nLOOKUP_TABLE default\n")
                for p in range(N):
                    f.write(f"{pres[p]}\n")

            if any(k in var_names for k in ("volume-change", "J")):
                f.write("SCALARS volume_change float\nLOOKUP_TABLE default\n")
                for p in range(N):
                    f.write(f"{J_[p]}\n")

            _components = [("sigma_xx", 0, 0), ("sigma_yy", 1, 1),
                           ("sigma_zz", 2, 2), ("tau_xy", 0, 1),
                           ("tau_xz", 0, 2), ("tau_yz", 1, 2)]
            for name, i, j in _components:
                if name in var_names:
                    f.write(f"SCALARS {name} float\nLOOKUP_TABLE default\n")
                    for p in range(N):
                        f.write(f"{stress[p, i, j]}\n")

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def state_is_finite(self) -> bool:
        return bool(
            torch.isfinite(self.pos).all().item()
            and torch.isfinite(self.vel).all().item()
            and torch.isfinite(self.F_curr).all().item()
            and torch.isfinite(self.J_).all().item()
            and torch.isfinite(self.stress).all().item()
        )

    def impact_displacement_stats(self):
        y_disp = (self.pos[:, 1] - self.pos0[:, 1]).detach().cpu().numpy()
        y_now = self.pos[:, 1].detach().cpu().numpy()
        return dict(
            y_disp_min=float(y_disp.min()),
            y_disp_mean=float(y_disp.mean()),
            y_min=float(y_now.min()),
            y_mean=float(y_now.mean()),
        )

    def run(self, config, clc=False):
        t_steps = int(config["num-timesteps"])
        out_intv = int(config["out-interval"])
        write_out = bool(config.get("write-output", True))

        if write_out:
            if clc:
                shutil.rmtree(config["out-directory"], ignore_errors=True)
                os.makedirs(config["out-directory"], exist_ok=True)
            elif not os.path.exists(config["out-directory"]):
                os.makedirs(config["out-directory"], exist_ok=True)
            self._output_vtk(config, 0)

        for t in range(1, t_steps + 1):
            self._timestepping(config, t)
            if not self.state_is_finite():
                print(f"  [WARN] Non-finite state at step {t}")
                break
            if write_out and t % out_intv == 0:
                stats = self.impact_displacement_stats()
                print(f"  step {t:>4d}  y_min={stats['y_min']:.5f}  "
                      f"J_min={self.J_.min().item():.4f}  "
                      f"J_max={self.J_.max().item():.4f}")
                self._output_vtk(config, t)
