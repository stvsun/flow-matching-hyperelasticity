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
import os, sys, gc, shutil
import numpy as np

try:
    import torch
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False

# Reuse CPU particle initialisation + constitutive-selection logic from the
# existing module (avoids re-implementing the whole config → geometry →
# particle-grid pipeline).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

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

        # Scalar BC helpers
        self.eye3 = torch.eye(3, device=self.device, dtype=self.dtype)
        self._h = torch.tensor(self.spacing, device=self.device, dtype=self.dtype)

        # Initial stress via constitutive call
        self._constitutive()
        del cpu
        gc.collect()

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

    # ── Constitutive ─────────────────────────────────────────────────────────

    def _constitutive(self):
        """Cauchy stress + J from F_curr, via CPU mat_model (vectorised NumPy).
        Round-trip cost: O(N × 9 × 8 B) ≈ negligible."""
        F_np = self.F_curr.detach().cpu().numpy()
        stress_np = self.mat_model.cauchy_stress_batch(F_np)
        self.stress = torch.from_numpy(np.ascontiguousarray(stress_np)).to(
            device=self.device, dtype=self.dtype)
        self.J_ = torch.linalg.det(self.F_curr)

    # ── Grid operations ──────────────────────────────────────────────────────

    def _reset_grid(self):
        self.grid_m.zero_()
        self.grid_v.zero_()
        self.grid_acc.zero_()
        self.grid_fint.zero_()

    def _p2g(self, flat_idx, w, dw):
        N = self.num_particles
        mass_p = self.mass_p                            # (N,)
        V0_p = self.V0_p
        J_ = self.J_                                     # (N,)
        v_q = V0_p * J_                                 # (N,)

        # Mass scatter: grid_m[flat_idx[n, k]] += mass_p[n] * w[n, k]
        flat = flat_idx.reshape(-1)                      # (N*64,)
        mw = (mass_p[:, None] * w).reshape(-1)           # (N*64,)
        self.grid_m.index_add_(0, flat, mw)

        # Momentum scatter: grid_v[flat, :] += mass_p * w * vel
        mwv = (mass_p[:, None, None] * w[:, :, None] * self.vel[:, None, :])   # (N, 64, 3)
        self.grid_v.index_add_(0, flat, mwv.reshape(-1, 3))

        # Internal force scatter: grid_fint += v_q * (dw @ sigma)
        # dw: (N, 64, 3); stress: (N, 3, 3)
        # (dw @ sigma) has shape (N, 64, 3)
        dwS = torch.einsum("nkj,nji->nki", dw, self.stress)
        vq_dwS = (v_q[:, None, None] * dwS).reshape(-1, 3)
        self.grid_fint.index_add_(0, flat, vq_dwS)

    def _grid_solve(self, dt):
        # Guard against divide-by-zero on empty cells
        gm = self.grid_m.unsqueeze(-1)                   # (n_grid, 1)
        mask = gm > 1e-30
        self.grid_acc = torch.where(mask, -self.grid_fint / torch.clamp(gm, min=1e-30),
                                      torch.zeros_like(self.grid_fint))
        self.grid_v = torch.where(mask, self.grid_v / torch.clamp(gm, min=1e-30),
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
        wall_mask = plane_mask(self.Yg, h_y, mode)
        if wall_mask.any():
            idx_y = wall_mask.nonzero(as_tuple=True)[0]
            gv[:, idx_y, :, 1] = torch.clamp_min(gv[:, idx_y, :, 1], 0.0)

        # x = 0 symmetry: v_x = 0
        xsym_mask = plane_mask(self.Xg, h_x, mode)
        if xsym_mask.any():
            idx_x = xsym_mask.nonzero(as_tuple=True)[0]
            gv[idx_x, :, :, 0] = 0.0

        # z = 0 symmetry: v_z = 0
        zsym_mask = plane_mask(self.Zg, h_z, mode)
        if zsym_mask.any():
            idx_z = zsym_mask.nonzero(as_tuple=True)[0]
            gv[:, :, idx_z, 2] = 0.0

        self.grid_v = gv.reshape(self.n_grid, 3)
        # Correct acceleration for the BC-applied velocity change.
        self.grid_acc = self.grid_acc + (self.grid_v - grid_v_nc) / dt

    def _g2p(self, flat_idx, w, dw, dt):
        # Before updating, stash F_prev = F_curr
        self.F_prev = self.F_curr.clone()

        # Gather grid velocity / acceleration at each particle's 64 stencil nodes
        N = self.num_particles
        flat = flat_idx.reshape(-1)                              # (N*64,)
        gv = self.grid_v.index_select(0, flat).reshape(N, 64, 3)
        ga = self.grid_acc.index_select(0, flat).reshape(N, 64, 3)

        # Particle velocity + position updates (FLIP-like: dx = dt × w · v_grid;
        # dv = dt × w · a_grid)
        dpos = dt * (w[:, :, None] * gv).sum(dim=1)               # (N, 3)
        dvel = dt * (w[:, :, None] * ga).sum(dim=1)
        self.pos = self.pos + dpos
        self.vel = self.vel + dvel

        # dF_q = I + dt L, L_ij = sum_k gv[k, i] dw[k, j] (sum_I v_I (x) grad N_I);
        # F_new = dF_q @ F_prev. dw: (N, 64, 3) ; gv: (N, 64, 3)  →  (N, 3, 3).
        # "legacy_transposed" uses L^T, as the NumPy solver did before 2026-10.
        if self.velocity_gradient == "legacy_transposed":
            dFnoI = dt * torch.einsum("nki,nkj->nij", dw, gv)
        else:
            dFnoI = dt * torch.einsum("nkj,nki->nij", dw, gv)     # (N, 3, 3)
        I = self.eye3[None, :, :]
        dF_q = dFnoI + I
        self.F_curr = torch.einsum("nij,njk->nik", dF_q, self.F_prev)

        # Refresh stress + J
        self._constitutive()

    # ── Time step ─────────────────────────────────────────────────────────────

    def _timestepping(self, config, t):
        flat_idx, w, dw, _ = _gimp_3d_batch(self.pos, self.Xg, self.Yg, self.Zg, self._h,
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
