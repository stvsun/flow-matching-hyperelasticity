"""
mpm_sphere_refinement_study.py
================================
Sphere-drop particle-refinement study with a fixed constitutive mesh.

A sphere of radius R (default 3 mm) falls at v0 (default 20 m/s) onto a rigid,
frictionless wall at y = 0 (grid clamp v_y >= 0). The constitutive surface is
one exported W(lambda_1, lambda_3) mesh (``--mesh_path``, e.g. the posterior
mean ``sample_mean.npz`` of an ensemble); the particles of the lower half of
the sphere are subdivided s**3 times at level l (s = l+1); the background grid
is not refined.

  Level | s | particles (R = 3 mm, h = 1 mm)   | particles in the refined zone
        |   | symmetric mask | legacy mask     | symmetric | legacy
  ------+---+----------------+-----------------+-----------+--------
    0   | 1 |      925       |      911        |    406    |   400
    1   | 2 |    3 767       |    3 711        |  3 248    | 3 200
    2   | 3 |   11 481       |   11 311        | 10 962    | 10 800
    3   | 4 |   26 503       |   26 111        | 25 984    | 25 600
    4   | 5 |   51 269       |   50 511        | 50 750    | 50 000

Sphere mask (``--sphere_mask``): 'symmetric' (default) keeps every lattice
point with r <= R (1 + 1e-9); 'legacy' keeps r <= R, where round-off decides
which of the 30 lattice points lying exactly on the sphere are kept (16 of
them: 911 particles, not a symmetric set), bitwise the earlier runs. The
refined zone is the lower half: below the equatorial layer (symmetric), or
below the mean particle height (legacy; also excludes that layer).

Time window: ``--dt`` and either ``--num_steps`` or ``--t_end_ms`` (the
window length; num_steps = round(t_end / dt)). Output frames: ``--n_frames``
evenly spaced frames (VTK only at ``--vtk_levels``: 'none', 'all' or a comma
list, e.g. '4'; frame 00000 is the initial state). ``--max_steps`` stops every
level early (smoke tests; the record says so).

Background grid (``--grid_nodes``):
  legacy  : the solver's box grid, bitwise the runs before 2026-09-27. The
            box side 2.2 R is not a multiple of h, so the node spacing is
            (2.2 R + 6 h) / (6 + round(2.2 R / h)) (0.969 mm for R = 3 mm,
            h = 1 mm) while the shape functions use h: the GIMP weights of a
            particle sum to 1.095-1.101, their gradients do not sum to zero
            (so the internal forces have a resultant), and in free flight
            the particles move about 10 % faster than their velocity. The
            solver's symmetry clamps (v_x = 0 on nodes x <= 0, v_z = 0 on
            nodes z <= 0) act on the sphere, whose outermost particles lie
            0.25 mm from x = 0 and z = 0, inside their 1.25 h support.
  aligned : spacing exactly h, same node count and origin (the symmetry
            clamps still act on the sphere).
  free    : spacing exactly h; grid symmetric about the sphere's vertical
            axis, lateral extent +-(ceil(2.2 R / h) + 2) h, and the particles
            shifted so that no node has x <= 0 or z <= 0: no symmetry clamp
            acts, as the problem statement requires. Wall and y-nodes as
            'aligned'. (default)

Recorded per level (``level_<l>/meta.json``, ``level_<l>/qoi_slim.npz``) and
collected in ``refinement_summary.json`` (level keys only; the run's settings
are in ``run_config.json``):

* wall force from the momentum history (mpm_run_instrumentation): the total
  particle momentum is recorded every step. With spacing h ('aligned',
  'free') the internal forces cancel and the momentum change over an interval
  is the wall impulse (the lateral clamps act only in x and z); with the
  'legacy' grid it also contains the internal-force resultant.
  ``peak_F_momentum_N`` is the peak of the mean force over windows of
  ``--force_window_us`` (default 2.5 us) after ``--onset_us`` (default 5 us):
  the lowest particles lie within the support of the wall nodes from t = 0,
  so the first steps remove momentum impulsively (``onset_impulse_Ns``,
  ``peak_F_momentum_incl_onset_N``). ``peak_F_wall_N`` keeps the
  pre-2026-09-27 definition (total mass times the finite-difference
  derivative of the UNWEIGHTED mean particle velocity at the log cadence,
  from the first log sample on), which weights the light refined particles
  like the coarse ones; for comparison with earlier runs only;
* contact start (first window above ``--contact_frac`` of the peak) / end
  (first window after the peak below it) / duration; the centre-of-mass
  rebound velocity and restitution coefficient when the contact ends inside
  the window; the peak approach delta = y_cm(0) - y_cm(t) - gap0 (gap0 = the
  initial height of the sphere's lowest point);
* stresses at the log cadence, over the whole window (legacy keys) and over
  the contact phase (``*_contact_*``: until the contact ends; the whole-window
  extrema can occur after rebound): max |sigma|, the spatial range
  max sigma_1 - min sigma_3 (peak_sig_diff_Pa, as before), the largest
  per-particle sigma_1 - sigma_3, the most compressive sigma_yy over all
  particles (with the lateral distance of that particle from the axis) and at
  the contact centre (``*sig_yy_axis*``: mean sigma_yy of the particles within
  ``--axis_radius`` of the axis and within half a baseline spacing of the
  lowest of them);
* lateral symmetry: D4 defect of sigma_yy and of the displacement
  (mpm_run_instrumentation.d4_symmetry_defect; particles without a lattice
  image are counted in d4_unmatched and skipped) at each log sample, and the
  lateral momenta P_x, P_z (zero for a laterally unconstrained sphere);
* timing and cache (ConstitutiveProfiler): wall time of the time loop, of the
  constitutive update (GPU solver: including the device <-> host round trip),
  of the material evaluation and of the mesh query; the simplex-cache hit rate
  over the whole loop (the cache is reset before the first step, so the first
  step counts N misses); a cached / uncached point-location benchmark every
  ``--bench_every`` queries; VTK writing time separately;
* the material record, the hull statistics and the Hertz reference
  (bvp_diagnostics.hertz_reference) for the material actually simulated;
* the solver that ran ("solver": class, torch device and dtype, whether it
  is a CPU fallback; also in run_config.json "solvers") and the kinematics
  options ("kinematics");
* "settings" (level_settings): geometry, impact, material options, mesh
  sha256 and post-processing options. ``--skip_existing`` reuses a level only
  when these, dt, the window, the grid and mask modes, the mesh path and the
  kinematics equal the new run's; levels of an earlier run in an existing
  refinement_summary.json are kept in it only on the same condition.

Devices (``--device``): cuda (GPU solver), torch-cpu (the GPU solver's
vectorised kernels on the CPU) or cpu (the NumPy per-particle solver, slow).
A GPU set-up failure raises; ``--allow_cpu_fallback`` runs the NumPy solver
instead, and the record says so ("device": "cpu", "solver"."cpu_fallback").
MPS is not offered: the GPU solver works in float64, which MPS does not
support.

Solver kinematics (bvp_diagnostics.add_kinematics_args): --velocity_gradient
L (default) | legacy_transposed, --grid_node_spacing exact | legacy_linspace
(default exact, but legacy_linspace with --grid_nodes legacy, which is the
solver's box grid of the earlier runs), --gimp_gradient piecewise (default) |
legacy_sign (runs before the 2026-10 audit used legacy_sign).

Usage (Euler, one A100 per run; CPU smoke: --device torch-cpu --max_steps 20):
  python Mesh_based_representation/mpm_sphere_refinement_study.py \
    --mesh_path <ENS>/sample_mean.npz --out_dir <SPH> --device cuda \
    --levels 0,1,2,3,4 --dt 1e-7 --t_end_ms 0.65 --n_frames 26 --vtk_levels 4
Reproduce a run made before 2026-09-27 bit for bit (up to device round-off):
  --grid_nodes legacy --sphere_mask legacy --dt 1e-7 --num_steps 3750 --n_frames 15
  --gimp_gradient legacy_sign
  (+ --mesh_triangulation delaunay for runs made before the grid_bs default;
  --grid_nodes legacy implies --grid_node_spacing legacy_linspace). A run made
  between 2026-09-27 and the 2026-10 audit: its settings plus
  --gimp_gradient legacy_sign. Add --velocity_gradient legacy_transposed only
  for a run made with the NumPy solver (--device cpu); the torch solver
  (torch-cpu / cuda, the published study) always used L.
"""
from __future__ import annotations
import argparse, json, os, platform, socket, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "flow_hyperelastic"))

from mpm_models_3d_hyperelastic import MPMSolver3DHyperelastic
from shape_funcs import plane_mask   # <repo>/mpm_core, on sys.path via mpm_models_3d_hyperelastic
from mpm_rubber_sphere_drop import mask_to_sphere, refine_near_contact
from bvp_diagnostics import (material_options, add_material_args, material_record,
                             hertz_reference, hull_stats, add_kinematics_args,
                             kinematics_options, kinematics_record)
from mpm_run_instrumentation import (ConstitutiveProfiler, to_numpy, interval_force, momentum_contact_qoi,
                                     d4_images, d4_symmetry_defect, git_info, write_json)

GRID_MODES = ("legacy", "aligned", "free")
# no "mps": the GPU solver works in float64, which the MPS backend does not support
DEVICES = ("cuda", "cpu", "torch-cpu")


# ─────────────────────────────────────────────────────────────────────────────
def resolve_steps(args):
    """(num_steps, t_end_s): --t_end_ms overrides --num_steps."""
    dt = float(args.dt)
    if getattr(args, "t_end_ms", None):
        n = int(round(float(args.t_end_ms) * 1e-3 / dt))
    else:
        n = int(args.num_steps)
    if n < 1:
        raise ValueError(f"window of {n} steps")
    return n, n * dt


def vtk_levels(args):
    """Set of levels that write VTK (None = all)."""
    if getattr(args, "no_vtk", False):
        return set()
    spec = str(getattr(args, "vtk_levels", "none")).strip().lower()
    if spec in ("", "none"):
        return set()
    if spec == "all":
        return None
    return {int(x) for x in spec.split(",") if x.strip()}


def build_config(mesh_path, args, n_steps, write_vtk):
    """Sphere-in-box config with the full Cauchy stress tensor in the VTK."""
    box_side = 2.2 * args.radius
    out_vars = ["vel", "pres", "J",
                "sigma_xx", "sigma_yy", "sigma_zz",
                "tau_xy", "tau_xz", "tau_yz"]
    return {
        "hyper-model": "flow-generated-principal",
        "flow-mesh-path": mesh_path,
        "hyper-K": args.K_Pa,
        "grid-spacing":    args.grid_spacing,
        "grid-spacing-z":  args.grid_spacing,
        "bar-length":      box_side,
        "bar-width":       box_side,
        "bar-depth":       box_side,
        "density":         args.density,
        "v0":              args.v0,
        "dt":              args.dt,
        "num-timesteps":   n_steps,
        "out-directory":   None,       # set per level
        "out-vtk-format":  "rubber-sphere-{:05d}.vtk",
        "out-var-names":   out_vars,
        "out-interval":    max(1, n_steps // max(1, args.n_frames)),
        "write-output":    bool(write_vtk),
        # mesh units / coordinates / blend / out-of-hull policy (bvp_diagnostics
        # add_material_args; a schema-v1 mesh needs --mu0_units)
        **material_options(args),
        # velocity gradient and box-grid node spacing (add_kinematics_args)
        **kinematics_options(args),
    }


# ─────────────────────────────────────────────────────────────────────────────
def solver_record(solver):
    """Class, torch device and dtype of the solver that runs."""
    dev = getattr(solver, "device", None)
    return {"class": type(solver).__name__,
            "torch_device": None if dev is None else str(dev),
            "dtype": str(getattr(solver, "dtype", "float64 (numpy)"))}


def build_solver(config, device, allow_cpu_fallback=False, record=None):
    """GPU solver class for 'cuda' and, on the CPU, for 'torch-cpu'; the NumPy
    per-particle solver for 'cpu'. A failure to set up the GPU solver on
    'cuda' raises unless allow_cpu_fallback, which then builds the NumPy
    solver. ``record`` (dict, optional) receives the requested device, the
    device that runs ('cuda' / 'torch-cpu' / 'cpu'), solver_record() and the
    fallback error, if any."""
    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    rec = {"requested_device": device, "device": device, "cpu_fallback": False}
    solver = None
    if device in ("cuda", "torch-cpu"):
        from mpm_models_3d_hyperelastic_gpu import MPMSolver3DHyperelasticGPU
        dev = "cpu" if device == "torch-cpu" else device
        try:
            solver = MPMSolver3DHyperelasticGPU(config, device=dev)
        except Exception as e:
            if device == "torch-cpu" or not allow_cpu_fallback:
                # --allow_cpu_fallback applies to 'cuda' only; on 'torch-cpu' the
                # NumPy solver is selected explicitly with --device cpu
                hint = ("pass --allow_cpu_fallback to run the NumPy per-particle solver instead (slow)"
                        if device == "cuda" else "use --device cpu for the NumPy per-particle solver (slow)")
                print(f"[ERROR] GPU solver set-up on {device!r} failed ({e}); {hint}.")
                raise
            print(f"[WARN] GPU solver set-up on {device!r} failed ({e}); running the NumPy per-particle "
                  f"solver (--allow_cpu_fallback).")
            rec.update({"device": "cpu", "cpu_fallback": True, "fallback_error": f"{type(e).__name__}: {e}"})
    if solver is None:
        solver = MPMSolver3DHyperelastic(config)
    rec.update(solver_record(solver))
    if record is not None:
        record.update(rec)
    return solver


def apply_refinement(solver, level, radius, h_baseline, y_threshold=None):
    """Subdivide the lower half of the sphere: s = level + 1. y_threshold:
    particles with reference height below it are refined (default, legacy: the
    mean particle height, which falls on the equatorial layer up to round-off;
    that layer was not refined in the earlier runs)."""
    pos0 = to_numpy(solver.pos0)
    y_center = float(pos0[:, 1].mean()) if y_threshold is None else float(y_threshold)
    n_zone = int((pos0[:, 1] < y_center).sum())
    if level == 0:
        n = solver.num_particles
        solver.V0_p = np.full(n, solver.V0, dtype=np.float64)
        solver.mass_p = solver.V0_p * (solver.mass / solver.V0)
        return {"n_parent": n, "n_refined": 0, "n_total_new": n, "level": level,
                "subdivision": 1, "n_zone_parents": n_zone, "n_zone": n_zone, "n_child": 0}
    subdivision = level + 1
    stats = refine_near_contact(solver, y_threshold=y_center, subdivision=subdivision,
                                h_baseline=h_baseline)
    stats.update({"level": level, "subdivision": subdivision, "n_zone_parents": n_zone,
                  "n_zone": int(stats.get("n_child", 0))})
    return stats


def _set_axes(solver, Xg, Yg, Zg):
    """Replace the background-grid axes (and resize the grid arrays)."""
    nx, ny, nz = len(Xg), len(Yg), len(Zg)
    solver.num_grid_dimensions = (nx, ny, nz)
    if hasattr(solver, "device"):
        import torch
        kw = dict(device=solver.device, dtype=solver.dtype)
        solver.Xg = torch.tensor(Xg, **kw)
        solver.Yg = torch.tensor(Yg, **kw)
        solver.Zg = torch.tensor(Zg, **kw)
        solver.n_grid = nx * ny * nz
        solver.grid_m = torch.zeros(solver.n_grid, **kw)
        solver.grid_v = torch.zeros((solver.n_grid, 3), **kw)
        solver.grid_acc = torch.zeros((solver.n_grid, 3), **kw)
        solver.grid_fint = torch.zeros((solver.n_grid, 3), **kw)
    else:
        solver.Xg, solver.Yg, solver.Zg = (np.asarray(Xg, float), np.asarray(Yg, float),
                                           np.asarray(Zg, float))
        solver.grid_m = np.zeros((nx, ny, nz))
        solver.grid_v = np.zeros((nx, ny, nz, 3))
        solver.grid_acc = np.zeros_like(solver.grid_v)
        solver.grid_fint = np.zeros_like(solver.grid_v)
    solver.grid_orig = np.array([Xg[0], Yg[0], Zg[0]], dtype=np.float64)


def configure_grid(solver, mode, h, radius):
    """Background grid per ``mode`` (see the module docstring). Must run after
    the sphere mask and the refinement, before sync_from_numpy. Returns a
    record of the grid (spacings, extents, lateral clamps, particle shift)."""
    if mode not in GRID_MODES:
        raise ValueError(f"grid mode must be one of {GRID_MODES}, got {mode!r}")
    h = float(h)
    shift = 0.0
    if mode == "aligned":
        nx, ny, nz = solver.num_grid_dimensions
        _set_axes(solver, -3 * h + h * np.arange(nx), -3 * h + h * np.arange(ny),
                  -3 * h + h * np.arange(nz))
    elif mode == "free":
        pos0 = to_numpy(solver.pos0)
        cx, cz = float(pos0[:, 0].mean()), float(pos0[:, 2].mean())
        k = int(np.ceil(2.2 * radius / h)) + 2           # nodes each side of the axis
        # shift so that the lowest lateral node lies at h (> 0): no symmetry clamp
        shift = (k + 1) * h - min(cx, cz)
        cx, cz = cx + shift, cz + shift
        # in the GPU solver, pos/pos0 are numpy until sync_from_numpy
        for attr in ("pos", "pos0"):
            a = to_numpy(getattr(solver, attr)).copy()
            a[:, 0] += shift
            a[:, 2] += shift
            setattr(solver, attr, a)
        ny = solver.num_grid_dimensions[1]
        _set_axes(solver, cx + h * np.arange(-k, k + 1), -3 * h + h * np.arange(ny),
                  cz + h * np.arange(-k, k + 1))
    Xg, Yg, Zg = (to_numpy(solver.Xg), to_numpy(solver.Yg), to_numpy(solver.Zg))
    pos = to_numpy(solver.pos)
    # the nodes the solver's clamps act on (shape_funcs.plane_mask)
    hs, kmode = solver.spacing, solver.grid_node_spacing
    xc, yc, zc = (plane_mask(Xg, hs[0], kmode), plane_mask(Yg, hs[1], kmode),
                  plane_mask(Zg, hs[2], kmode))
    rec = {"mode": mode, "h": h, "particle_shift_xz_m": shift,
           "n_nodes": [int(len(Xg)), int(len(Yg)), int(len(Zg))],
           "spacing_m": [float(np.diff(Xg).mean()), float(np.diff(Yg).mean()), float(np.diff(Zg).mean())],
           "x_range_m": [float(Xg[0]), float(Xg[-1])], "y_range_m": [float(Yg[0]), float(Yg[-1])],
           "z_range_m": [float(Zg[0]), float(Zg[-1])],
           "n_x_clamp_nodes": int(xc.sum()), "n_z_clamp_nodes": int(zc.sum()),
           "n_wall_nodes": int(yc.sum()),
           # gap between the outermost particles and the clamped planes, in units of h
           # (the GIMP support reaches 1.25 h)
           "x_clamp_gap_over_h": (float((pos[:, 0].min() - Xg[xc].max()) / h)
                                  if xc.any() else None),
           "z_clamp_gap_over_h": (float((pos[:, 2].min() - Zg[zc].max()) / h)
                                  if zc.any() else None)}
    return rec


def _masses(solver):
    m = getattr(solver, "mass_p", None)
    if m is None:
        return np.full(int(solver.num_particles), float(solver.mass))
    return to_numpy(m).astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
def run_level(args, level, out_root):
    level_dir = os.path.join(out_root, f"level_{level}")
    os.makedirs(level_dir, exist_ok=True)
    n_steps, t_end = resolve_steps(args)
    vl = vtk_levels(args)
    write_vtk = (vl is None) or (level in vl)

    cfg = build_config(args.mesh_path, args, n_steps, write_vtk)
    cfg["out-directory"] = os.path.join(level_dir, "")

    print(f"\n=== Level {level} ===")
    t_setup = time.time()
    solver_rec = {}
    solver = build_solver(cfg, args.device, allow_cpu_fallback=args.allow_cpu_fallback, record=solver_rec)
    n_box = solver.num_particles
    box_centre = to_numpy(solver.pos0).mean(axis=0)          # the lattice's centre (mask centre)
    symmetric = args.sphere_mask == "symmetric"
    n_sphere = mask_to_sphere(solver, args.radius, tol=1e-9 if symmetric else None)
    sphere_pos0 = to_numpy(solver.pos0)
    mask_rec = {"mode": args.sphere_mask, "n_particles": int(n_sphere),
                "mean_offset_from_centre_m": (sphere_pos0.mean(axis=0) - box_centre).tolist()}
    # symmetric mask: refine strictly below the equatorial layer (a quarter
    # particle spacing below the centre lies between two layers)
    y_thr = (box_centre[1] - 0.125 * args.grid_spacing) if symmetric else None
    stats = apply_refinement(solver, level, args.radius, args.grid_spacing, y_threshold=y_thr)
    pos0_before = to_numpy(solver.pos0)[:, [0, 2]].mean(axis=0)
    grid_rec = configure_grid(solver, args.grid_nodes, args.grid_spacing, args.radius)
    # the lattice centre after the lateral shift of the 'free' grid
    shift_xz = to_numpy(solver.pos0)[:, [0, 2]].mean(axis=0) - pos0_before
    axis_xz = (float(box_centre[0] + shift_xz[0]), float(box_centre[2] + shift_xz[1]))
    n_final = solver.num_particles
    if hasattr(solver, "sync_from_numpy"):
        solver.sync_from_numpy()
    is_torch = hasattr(solver, "device")
    print(f"  particles: box={n_box} -> sphere={n_sphere} -> refined={n_final}; grid {grid_rec['mode']} "
          f"(spacing {grid_rec['spacing_m'][0]*1e3:.4g} mm, lateral clamp nodes x {grid_rec['n_x_clamp_nodes']}, "
          f"z {grid_rec['n_z_clamp_nodes']})")
    print(f"  refinement stats: {stats}")

    dt = float(cfg["dt"])
    frame_every = int(cfg["out-interval"])
    log_every = max(1, n_steps // max(1, int(args.n_log)))
    n_run = min(n_steps, int(args.max_steps)) if args.max_steps else n_steps

    # static particle data (reference state after mask, refinement and shift)
    m_np = _masses(solver)
    M = float(m_np.sum())
    V0_np = m_np / float(args.density)
    pos0 = to_numpy(solver.pos0).astype(np.float64)
    cx, cz = axis_xz                              # vertical axis through the mask centre
    r_perp0 = np.hypot(pos0[:, 0] - cx, pos0[:, 2] - cz)
    y_c0 = float(np.sum(m_np * pos0[:, 1]) / M)
    gap0 = float(max(float(box_centre[1]) - args.radius, 0.0))  # lowest point of the sphere above the wall
    images, _ = d4_images(pos0, centre=(cx, cz), tol=1e-4 * args.grid_spacing / (level + 1))
    n_unmatched = int(sum(int((v < 0).sum()) for v in images.values()))
    lower = pos0[:, 1] < float(box_centre[1])
    axis_r = float(args.axis_radius if args.axis_radius is not None else 0.5 * args.grid_spacing)
    axis_col = r_perp0 <= axis_r + 1e-12
    band_h = 0.5 * args.grid_spacing

    # momentum and centre-of-mass height at every step (device-side buffers)
    if is_torch:
        import torch
        m_t = solver.mass_p.detach().clone()
        mom_buf = torch.zeros((n_run + 1, 4), device=solver.device, dtype=solver.dtype)

        def record(k):
            mom_buf[k, :3] = (m_t[:, None] * solver.vel).sum(0)
            mom_buf[k, 3] = (m_t * solver.pos[:, 1]).sum()
    else:
        mom_buf = np.zeros((n_run + 1, 4))

        def record(k):
            v = np.asarray(solver.vel)
            mom_buf[k, :3] = (m_np[:, None] * v).sum(0)
            mom_buf[k, 3] = float(np.sum(m_np * np.asarray(solver.pos)[:, 1]))
    record(0)

    hist = {k: [] for k in ("times_s", "vy_mean", "sig_max", "sig1_max", "sig3_min", "sig_diff_particle",
                            "sig_yy_min", "r_perp_at_sig_yy_min", "sig_yy_axis", "y_min", "KE", "U",
                            "d4_sig_yy", "d4_disp", "d4_sig_yy_lower")}

    prof = ConstitutiveProfiler(solver, bench_every=args.bench_every).attach()
    prof.reset()
    cmm = prof.cmm
    t_setup = time.time() - t_setup

    def log_sample(t):
        stress_np = to_numpy(solver.stress)
        vel_np = to_numpy(solver.vel)
        pos_np = to_numpy(solver.pos)
        eigs = np.linalg.eigvalsh(stress_np)
        hist["times_s"].append(t * dt)
        hist["vy_mean"].append(float(vel_np[:, 1].mean()))      # unweighted (legacy F_wall)
        hist["sig_max"].append(float(np.max(np.abs(eigs))))
        hist["sig1_max"].append(float(eigs[:, 2].max()))
        hist["sig3_min"].append(float(eigs[:, 0].min()))
        hist["sig_diff_particle"].append(float((eigs[:, 2] - eigs[:, 0]).max()))
        syy = stress_np[:, 1, 1]
        k = int(np.argmin(syy))
        hist["sig_yy_min"].append(float(syy[k]))
        hist["r_perp_at_sig_yy_min"].append(float(np.hypot(pos_np[k, 0] - cx, pos_np[k, 2] - cz)))
        ya = pos_np[axis_col, 1]
        sel = np.flatnonzero(axis_col)[ya <= ya.min() + band_h] if ya.size else np.zeros(0, int)
        hist["sig_yy_axis"].append(float(syy[sel].mean()) if sel.size else float("nan"))
        hist["y_min"].append(float(pos_np[:, 1].min()))
        hist["KE"].append(float(0.5 * np.sum(m_np * np.sum(vel_np ** 2, axis=1))))
        if args.energy and hasattr(solver.mat_model, "strain_energy_batch"):
            with prof.excluded():
                u = solver.mat_model.strain_energy_batch(to_numpy(solver.F_curr).astype(np.float64))
            hist["U"].append(float(np.sum(V0_np * np.asarray(u, dtype=np.float64))))
        d = d4_symmetry_defect(images, values=syy, pos=pos_np, pos0=pos0)
        hist["d4_sig_yy"].append(d.get("value_max_rel", float("nan")))
        hist["d4_disp"].append(d.get("disp_max_rel", float("nan")))
        dl = d4_symmetry_defect(images, values=syy, subset=lower)
        hist["d4_sig_yy_lower"].append(dl.get("value_max_rel", float("nan")))

    t_vtk = 0.0
    t_diag = 0.0
    frame_count = 0
    if write_vtk:
        t0 = time.time()
        solver._output_vtk(cfg, 0)
        t_vtk += time.time() - t0
    t_start = time.time()
    t_last_print = t_start
    steps_done = 0
    for t in range(1, n_run + 1):
        solver._timestepping(cfg, t)
        record(t)
        steps_done = t
        if t % frame_every == 0 or t == n_steps:
            frame_count += 1
            if write_vtk and frame_count <= args.n_frames:
                t0 = time.time()
                solver._output_vtk(cfg, frame_count)
                t_vtk += time.time() - t0
        if t % log_every == 0 or t == n_run:
            t0 = time.time()
            log_sample(t)
            t_diag += time.time() - t0
        if time.time() - t_last_print > args.print_every_s:
            t_last_print = time.time()
            print(f"  step {t}/{n_run} ({t*dt*1e3:.4f} ms), wall {t_last_print - t_start:.1f} s", flush=True)
    wall = time.time() - t_start
    prof_sum = prof.summary(n_steps=steps_done, n_particles=n_final)
    prof.detach()

    # momentum history -> wall force, contact, rebound, approach
    mom = to_numpy(mom_buf)[:steps_done + 1].astype(np.float64)
    t_all = dt * np.arange(steps_done + 1)
    P_x, P_y, P_z, My = mom[:, 0], mom[:, 1], mom[:, 2], mom[:, 3]
    y_cm = My / M
    v_cm = P_y / M
    t_mid_step, F_step = interval_force(t_all, P_y)
    # windowed wall force; grid-contact onset: the wall nodes carry mass from
    # t = 0 (the lowest particles lie within the 1.25 h GIMP support of the
    # node at y = 0), so the first steps remove momentum impulsively; the peak
    # is taken after it (momentum_contact_qoi, shared with the sphere driver)
    onset = float(args.onset_us) * 1e-6
    mc = momentum_contact_qoi(t_all, P_y, M, args.v0, args.force_window_us * 1e-6, onset,
                              frac=args.contact_frac, gap0=gap0)
    t_mid_w, F_w, ev = mc["t_mid_s"], mc["F_N"], mc["contact"]
    onset_impulse = mc["onset_impulse_Ns"]
    t_contact_end = ev["t_end_s"] if ev.get("complete") else None
    delta = y_c0 - y_cm - gap0
    th = np.asarray(hist["times_s"])
    vy_arr = np.asarray(hist["vy_mean"])
    decel_legacy = np.gradient(vy_arr, th) if vy_arr.size >= 2 else np.zeros_like(vy_arr)
    F_legacy = np.abs(decel_legacy) * M
    sig1, sig3 = np.asarray(hist["sig1_max"]), np.asarray(hist["sig3_min"])
    syy_ax = np.asarray(hist["sig_yy_axis"])

    # time histories (slim): legacy keys first, as read by legacy/plot_sphere_refinement_convergence.py
    np.savez_compressed(
        os.path.join(level_dir, "qoi_slim.npz"),
        times_s=th, vy_mean_mps=vy_arr, decel_mps2=decel_legacy, F_wall_N=F_legacy,
        sig_max_Pa=np.asarray(hist["sig_max"]), sig1_max_Pa=sig1, sig3_min_Pa=sig3,
        sig_yy_peak_neg_Pa=np.asarray(hist["sig_yy_min"]),
        sig_diff_particle_Pa=np.asarray(hist["sig_diff_particle"]),
        sig_yy_axis_Pa=syy_ax, r_perp_at_sig_yy_min_m=np.asarray(hist["r_perp_at_sig_yy_min"]),
        y_min_m=np.asarray(hist["y_min"]), KE_J=np.asarray(hist["KE"]),
        U_J=np.asarray(hist["U"]) if hist["U"] else np.zeros(0),
        d4_sig_yy_rel=np.asarray(hist["d4_sig_yy"]), d4_sig_yy_lower_rel=np.asarray(hist["d4_sig_yy_lower"]),
        d4_disp_rel=np.asarray(hist["d4_disp"]),
        step_times_s=t_all, P_xyz_Ns=mom[:, :3], y_cm_m=y_cm,
        F_momentum_step_t_s=t_mid_step, F_momentum_step_N=F_step,
        F_momentum_t_s=t_mid_w, F_momentum_N=F_w,
    )

    k_syy = int(np.argmin(hist["sig_yy_min"])) if hist["sig_yy_min"] else 0
    k_ax = int(np.nanargmin(syy_ax)) if np.isfinite(syy_ax).any() else None
    kF = mc["k_peak"]
    # stress peaks restricted to the contact phase (t <= end of contact; the
    # whole window when the contact has not ended)
    in_c = th <= (t_contact_end if t_contact_end is not None else np.inf)

    def _cpeak(arr, fn):
        a = np.asarray(arr, dtype=np.float64)
        return float(fn(a[in_c])) if (a.size and in_c.any()) else None
    k_ax_c = (int(np.flatnonzero(in_c)[np.nanargmin(syy_ax[in_c])])
              if (in_c.any() and np.isfinite(syy_ax[in_c]).any()) else None)
    syy_min_arr = np.asarray(hist["sig_yy_min"])
    k_syy_c = int(np.flatnonzero(in_c)[np.argmin(syy_min_arr[in_c])]) if in_c.any() else None
    mat = material_record(solver)
    hz = (hertz_reference(mat["mu0_Pa"], mat["K_Pa"], args.radius, args.v0, args.density)
          if mat.get("mu0_Pa") and mat.get("K_Pa") else None)
    d4_at_peak = None
    if kF is not None and th.size:
        j = int(np.argmin(np.abs(th - t_mid_w[kF])))
        d4_at_peak = {"t_s": float(th[j]), "sig_yy_max_rel": float(hist["d4_sig_yy"][j]),
                      "sig_yy_lower_max_rel": float(hist["d4_sig_yy_lower"][j]),
                      "disp_max_rel": float(hist["d4_disp"][j])}
    meta = {
        "level": level, "subdivision": stats.get("subdivision", 1),
        "n_particles": int(n_final),
        "n_parent": int(stats.get("n_parent", n_final)),
        "n_refined": int(stats.get("n_refined", 0)),
        "n_zone_parents": int(stats.get("n_zone_parents", 0)),
        "n_zone": int(stats.get("n_zone", 0)),
        "n_child": int(stats.get("n_child", 0)),
        "dt": dt, "num_steps": n_steps, "num_steps_run": int(steps_done),
        "t_end_s": float(t_end), "t_end_run_s": float(steps_done * dt),
        "truncated": bool(steps_done < n_steps),
        "frame_index_naming": True, "frame_interval_steps": frame_every,
        "n_frames": int(args.n_frames), "max_vtk_frame": int(args.n_frames),
        "vtk_written": bool(write_vtk), "n_vtk_frames": (min(frame_count, args.n_frames) + 1) if write_vtk else 0,
        "log_every_steps": log_every, "n_log_samples": int(th.size),
        "wall_time_s": float(wall), "setup_time_s": float(t_setup),
        "vtk_time_s": float(t_vtk), "diag_time_s": float(t_diag),
        "step_time_ms": 1e3 * (wall - t_vtk - t_diag) / max(steps_done, 1),
        # --- forces ---
        "total_mass_kg": M,
        "peak_F_momentum_N": float(F_w[kF]) if kF is not None else None,
        "t_peak_F_momentum_s": float(t_mid_w[kF]) if kF is not None else None,
        "force_window_s": float(args.force_window_us * 1e-6),
        "onset_s": onset, "onset_impulse_Ns": onset_impulse,
        "onset_impulse_over_Mv0": float(abs(onset_impulse) / (M * abs(args.v0))) if args.v0 else None,
        "peak_F_momentum_incl_onset_N": float(F_w.max()) if F_w.size else None,
        "peak_F_momentum_step_N": float(F_step[t_mid_step >= onset].max()) if (t_mid_step >= onset).any() else None,
        "impulse_y_Ns": float(P_y[-1] - P_y[0]),
        "peak_F_wall_N": float(F_legacy.max()) if F_legacy.size else None,
        "peak_F_wall_definition": "legacy: total mass x |d<v_y>/dt| of the unweighted mean particle velocity at the log cadence",
        "contact": ev,
        "v_cm_end_mps": float(v_cm[-1]),
        "restitution_cm_end": float(abs(v_cm[-1]) / abs(args.v0)) if args.v0 else None,
        "KE_ratio_end": float(hist["KE"][-1] / hist["KE"][0]) if hist["KE"] and hist["KE"][0] > 0 else None,
        "gap0_m": gap0, "delta_max_cm_m": float(np.max(delta)), "t_delta_max_s": float(t_all[int(np.argmax(delta))]),
        "y_min_particles_m": float(np.min(hist["y_min"])) if hist["y_min"] else None,
        # --- stresses ---
        "peak_sig_max_Pa": float(max(hist["sig_max"])) if hist["sig_max"] else None,
        "peak_sig_diff_Pa": float(np.max(sig1 - sig3)) if sig1.size else None,
        "peak_sig_diff_definition": "spatial range: max_p sigma_1 - min_p sigma_3 (as before 2026-09-27)",
        "peak_sig_diff_particle_Pa": float(max(hist["sig_diff_particle"])) if hist["sig_diff_particle"] else None,
        "peak_sig_yy_compressive_Pa": float(abs(min(hist["sig_yy_min"]))) if hist["sig_yy_min"] else None,
        "r_perp_at_peak_sig_yy_m": float(hist["r_perp_at_sig_yy_min"][k_syy]) if hist["sig_yy_min"] else None,
        "peak_sig_yy_axis_Pa": float(abs(syy_ax[k_ax])) if k_ax is not None else None,
        "t_peak_sig_yy_axis_s": float(th[k_ax]) if k_ax is not None else None,
        "axis_radius_m": axis_r, "n_axis_particles": int(axis_col.sum()),
        # the same peaks over the contact phase only (post-rebound vibration excluded)
        "contact_phase_end_s": t_contact_end,
        "peak_sig_max_contact_Pa": _cpeak(hist["sig_max"], np.max),
        "peak_sig_diff_particle_contact_Pa": _cpeak(hist["sig_diff_particle"], np.max),
        "peak_sig_diff_contact_Pa": (float(np.max((sig1 - sig3)[in_c])) if (sig1.size and in_c.any()) else None),
        "peak_sig_yy_compressive_contact_Pa": (float(abs(syy_min_arr[k_syy_c])) if k_syy_c is not None else None),
        "t_peak_sig_yy_compressive_contact_s": (float(th[k_syy_c]) if k_syy_c is not None else None),
        "r_perp_at_peak_sig_yy_contact_m": (float(hist["r_perp_at_sig_yy_min"][k_syy_c]) if k_syy_c is not None else None),
        "peak_sig_yy_axis_contact_Pa": float(abs(syy_ax[k_ax_c])) if k_ax_c is not None else None,
        "t_peak_sig_yy_axis_contact_s": float(th[k_ax_c]) if k_ax_c is not None else None,
        # --- symmetry ---
        "symmetry": {"d4_unmatched": n_unmatched,
                     "sig_yy_max_rel": float(np.nanmax(hist["d4_sig_yy"])) if hist["d4_sig_yy"] else None,
                     "sig_yy_lower_max_rel": float(np.nanmax(hist["d4_sig_yy_lower"])) if hist["d4_sig_yy_lower"] else None,
                     "disp_max_rel": float(np.nanmax(hist["d4_disp"])) if hist["d4_disp"] else None,
                     "at_peak_force": d4_at_peak,
                     "P_x_max_abs_over_Mv0": float(np.max(np.abs(P_x)) / (M * abs(args.v0))),
                     "P_z_max_abs_over_Mv0": float(np.max(np.abs(P_z)) / (M * abs(args.v0)))},
        # --- timing, cache, hull ---
        "timing": prof_sum,
        "cache_stats": prof_sum.get("cache_stats"),
        "hull_stats": hull_stats(solver),
        "grid": grid_rec,
        "sphere_mask": mask_rec,
        "mesh_path": args.mesh_path, "best_mesh_path": args.mesh_path,
        # the device that ran (differs from device_requested only on a CPU fallback)
        "device": solver_rec["device"], "device_requested": args.device,
        "solver": solver_rec,
        "kinematics": kinematics_record(cfg),
        "material": mat,
        "hertz_reference": hz,
        # what --skip_existing compares (with dt, steps, grid, mask, mesh path, kinematics)
        "settings": level_settings(args),
    }
    write_json(os.path.join(level_dir, "meta.json"), meta)
    cs = meta["cache_stats"] or {}
    _f = lambda x, f="{:.4g}": "n/a" if x is None else f.format(x)
    print(f"  finished {steps_done} steps in {wall:.1f}s ({meta['step_time_ms']:.2f} ms/step); "
          f"peak F (momentum, {args.force_window_us:g} us, after {args.onset_us:g} us) = "
          f"{_f(meta['peak_F_momentum_N'])} N [legacy {_f(meta['peak_F_wall_N'])} N]; contact-centre sigma_yy "
          f"{_f(meta['peak_sig_yy_axis_contact_Pa'])} Pa; contact complete {ev.get('complete')}, e = "
          f"{_f(ev.get('restitution'))}; cache hit rate {_f(cs.get('hit_rate'))}; N={n_final}")
    return meta


# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mesh_path", "--best_mesh_path", dest="mesh_path", required=True,
                   help="exported W(lambda1, lambda3) mesh (.npz), e.g. <ENS>/sample_mean.npz")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--levels", default="0,1,2,3", help="comma-separated refinement levels")
    p.add_argument("--device", default="cuda", choices=DEVICES,
                   help="cuda: GPU solver; torch-cpu: the GPU solver's vectorised kernels on the "
                        "CPU; cpu: the NumPy per-particle solver (slow)")
    p.add_argument("--allow_cpu_fallback", action="store_true",
                   help="when the GPU solver cannot be set up on --device cuda, run the NumPy "
                        "per-particle solver instead of raising (recorded in meta.json)")
    p.add_argument("--radius", type=float, default=0.003)
    p.add_argument("--grid_spacing", type=float, default=0.001)
    p.add_argument("--density", type=float, default=970.0)
    p.add_argument("--v0", type=float, default=20.0)
    p.add_argument("--K_Pa", type=float, default=1.0e7)
    p.add_argument("--dt", type=float, default=1e-7)
    p.add_argument("--num_steps", type=int, default=3750)
    p.add_argument("--t_end_ms", type=float, default=None,
                   help="window length in ms (overrides --num_steps: round(t_end / dt) steps)")
    p.add_argument("--n_frames", type=int, default=15,
                   help="output frames over the window (frame interval = num_steps // n_frames)")
    p.add_argument("--vtk_levels", default="none",
                   help="levels that write VTK: 'none' (default), 'all', or a comma list such as '4'")
    p.add_argument("--no_vtk", action="store_true", help="no VTK at any level (overrides --vtk_levels)")
    p.add_argument("--n_log", type=int, default=100, help="stress/symmetry samples over the window")
    p.add_argument("--force_window_us", type=float, default=2.5,
                   help="averaging window of the momentum wall force (us); 0 = per step")
    p.add_argument("--contact_frac", type=float, default=0.01,
                   help="contact = wall force above this fraction of its peak")
    p.add_argument("--onset_us", type=float, default=5.0,
                   help="grid-contact onset excluded from the force peak (us); its impulse is recorded")
    p.add_argument("--sphere_mask", default="symmetric", choices=("symmetric", "legacy"),
                   help="symmetric (default): keep every lattice point with r <= R (1 + 1e-9), a set with "
                        "the lattice's symmetry; legacy: r <= R, where round-off decides the points on "
                        "the sphere (bitwise the earlier runs)")
    p.add_argument("--axis_radius", type=float, default=None,
                   help="lateral radius of the contact-centre column (default h/2)")
    p.add_argument("--grid_nodes", default="free", choices=GRID_MODES,
                   help="background grid: free (default), aligned or legacy (bitwise the earlier runs)")
    p.add_argument("--bench_every", type=int, default=50,
                   help="cached/uncached point-location benchmark every n query calls (0 = off)")
    p.add_argument("--energy", action="store_true",
                   help="also log the strain energy (extra mesh queries, excluded from the cache statistics)")
    p.add_argument("--max_steps", type=int, default=0, help="stop each level after this many steps (smoke test)")
    p.add_argument("--skip_existing", action="store_true",
                   help="reuse level_<l>/meta.json when it exists for the same settings: dt, window, "
                        "grid and mask modes, mesh path and kinematics, and the geometry, material, "
                        "mesh-file and post-processing settings of level_settings (and with VTK when "
                        "VTK is asked for at that level)")
    p.add_argument("--print_every_s", type=float, default=60.0)
    p.add_argument("--tag", default="", help="free text recorded in run_config.json")
    add_material_args(p)
    add_kinematics_args(p)
    return p.parse_args(argv)


def run_config(args):
    n_steps, t_end = resolve_steps(args)
    try:
        import torch
        tv = torch.__version__
        gpu = torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else None
    except Exception:
        tv, gpu = None, None
    try:
        from run_manifest import sha256_file
        mesh_sha = sha256_file(args.mesh_path)
    except Exception:
        mesh_sha = None
    kin = kinematics_options(args)
    return {"args": vars(args), "num_steps": n_steps, "t_end_s": t_end,
            "kinematics": kinematics_record(kin),
            "git": git_info(REPO_ROOT),
            "host": socket.gethostname(), "python": platform.python_version(), "torch": tv, "gpu": gpu,
            "numpy": np.__version__, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "mesh_sha256": mesh_sha, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def level_settings(args):
    """The settings of a level that the time step, window, grid and sphere
    mask modes, mesh path and kinematics (compared separately) leave open:
    geometry, impact, material options (the mesh triangulation rule resolved,
    so $FLOW_MESH_TRIANGULATION counts), the mesh file's sha256 (a mesh
    rewritten at the same path) and the post-processing options. Stored in
    each level's meta.json ("settings"); --skip_existing reuses a level only
    when it equals this record of the new run (plain JSON types, so the
    record read back from meta.json compares equal)."""
    from grid_triangulation import resolve_rule
    mo = material_options(args)
    mo["hyper-mesh-triangulation"] = resolve_rule(mo["hyper-mesh-triangulation"])
    try:
        from run_manifest import sha256_file
        mesh_sha = sha256_file(args.mesh_path)
    except Exception:
        mesh_sha = None
    return {"radius": float(args.radius), "grid_spacing": float(args.grid_spacing),
            "density": float(args.density), "v0": float(args.v0), "K_Pa": float(args.K_Pa),
            "material_options": mo, "mesh_sha256": mesh_sha,
            "force_window_us": float(args.force_window_us), "onset_us": float(args.onset_us),
            "contact_frac": float(args.contact_frac),
            "axis_radius": None if args.axis_radius is None else float(args.axis_radius),
            "n_log": int(args.n_log), "n_frames": int(args.n_frames), "energy": bool(args.energy)}


def _same_settings(meta, args, merge=False):
    """meta.json of a level matches the settings of ``args`` (levels written
    before the "settings" record existed never do). A level stopped early by
    --max_steps matches only with merge=True (a level of an earlier run kept
    in refinement_summary.json) and when this run stops at the same step."""
    n_steps, _ = resolve_steps(args)
    kin = kinematics_options(args)
    trunc_ok = (merge and bool(args.max_steps)
                and meta.get("num_steps_run") == min(n_steps, int(args.max_steps)))
    return (meta.get("dt") == float(args.dt) and meta.get("num_steps") == n_steps
            and (not meta.get("truncated") or trunc_ok)
            and meta.get("grid", {}).get("mode") == args.grid_nodes
            and meta.get("sphere_mask", {}).get("mode") == args.sphere_mask
            and meta.get("mesh_path") == args.mesh_path
            and meta.get("kinematics") == kinematics_record(kin)
            and meta.get("settings") == level_settings(args))


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    rc = run_config(args)
    rc_path = os.path.join(args.out_dir, "run_config.json")
    write_json(rc_path, rc)
    summary_path = os.path.join(args.out_dir, "refinement_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            old = {k: v for k, v in json.load(f).items() if k.startswith("level_")}
        # keep the levels of an earlier run only when they match this run's
        # settings (run_config.json now records this run's); their meta.json stays
        for k, v in old.items():
            if _same_settings(v, args, merge=True):
                summary[k] = v
            elif int(k.split("_")[1]) not in levels:
                print(f"[WARN] {k} of the existing {summary_path} was run with other settings "
                      f"(or without a settings record); dropped from the summary, its "
                      f"{k}/meta.json is kept. Rerun it with these settings or use another --out_dir.")
    vl = vtk_levels(args)
    for level in levels:
        mp = os.path.join(args.out_dir, f"level_{level}", "meta.json")
        if args.skip_existing and os.path.exists(mp):
            with open(mp) as f:
                meta = json.load(f)
            # a level without VTK is not reused when this run asks for VTK at it
            vtk_ok = bool(meta.get("vtk_written")) or not (vl is None or level in vl)
            if _same_settings(meta, args) and vtk_ok:
                print(f"=== Level {level}: reusing {mp}")
                summary[f"level_{level}"] = meta
                continue
        summary[f"level_{level}"] = run_level(args, level, args.out_dir)
        write_json(summary_path, dict(sorted(summary.items(), key=lambda kv: int(kv[0].split("_")[1]))))
        # the solver that actually ran, per level (the record above is written before any is built)
        rc.setdefault("solvers", {})[f"level_{level}"] = summary[f"level_{level}"]["solver"]
        write_json(rc_path, rc)
    # also when every level was reused (dropped earlier levels leave the file)
    write_json(summary_path, dict(sorted(summary.items(), key=lambda kv: int(kv[0].split("_")[1]))))
    print(f"\nSummary written: {summary_path}")
    return summary


if __name__ == "__main__":
    main()
