"""
Rubber Sphere Drop / Bounce BVP
================================
A rubber sphere impacts a rigid wall at v0. Simple compression/rebound
geometry — tests the mesh-based constitutive model on a confined biaxial
deformation state (the impact region expands laterally against the wall,
with the rest of the sphere in uniaxial compression).

Uses the W(lambda1, lambda3) mesh from the Treloar-trained flow matching
model. One run per ensemble member. Quantities of interest:
  - Peak approach of the centre of mass after geometric contact,
    delta = y_cm(0) - y_cm(t) - gap0 (gap0 = initial height of the sphere's
    lowest point above the wall), as in mpm_sphere_refinement_study.py
    (qoi.npz / meta.json d_max_m)
  - Wall force from the total particle momentum recorded at every step: the
    internal forces cancel on a grid of spacing h, so the momentum change over
    a window of --force_window_us is the wall impulse
    (mpm_run_instrumentation.momentum_contact_qoi, shared with the study);
    its peak after --onset_us (peak_contact_force_N) and the contact start /
    end / duration (the start is the numerical one, from the grid-contact
    onset, not the geometric touch gap0 / v0; both are in meta.json contact)
  - Rebound velocity & coefficient of restitution
  - Final shape (deformed sphere)

Approach: reuse MPMSolver3DHyperelastic with a rectangular domain large
enough to contain the sphere, then remove the particles outside the sphere
radius. The background grid is then replaced as in the refinement study
(mpm_sphere_refinement_study.configure_grid, --grid_nodes): 'free' (default)
has spacing exactly h and no node on x <= 0 or z <= 0, so the solver's
symmetry clamps (v_x = 0 on x <= 0, v_z = 0 on z <= 0) do not act on the full
sphere; 'legacy' keeps the solver's box grid, whose clamped planes lie 0.25 mm
from the sphere's outermost particles (the runs before 2026-10).

Earlier runs reported proxies, kept under legacy keys so that existing
artifacts stay interpretable: d_max_legacy_m = R - min y_p (about R whatever
the material: the lowest particle starts 0.25 mm above the wall and reaches
it in every run), contact_force_legacy_N =
|mean sigma_yy| of the particles within h of the wall times the area of a
spherical cap of depth R - min y_p (the mean bottom-layer stress times about
pi R^2, not a reaction), and the peak / contact duration thresholded on it.

Usage:
  python mpm_rubber_sphere_drop.py \
      --mesh_path ../flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble/sample_000.npz \
      --out_dir ./rubber_sphere_results/sample_000 \
      --num_steps 30000 --dt 1e-8 --mu0_units MPa

  Material options and the legacy reproduction flags are as in
  mpm_rubber_taylor_bar.py; the solver kinematics options
  (--velocity_gradient, --grid_node_spacing, --gimp_gradient) too. A run made
  before 2026-10 is reproduced with --grid_nodes legacy --gimp_gradient
  legacy_sign, plus --velocity_gradient legacy_transposed (this driver always
  runs the NumPy solver; with --grid_nodes legacy the box grid is
  the legacy np.linspace one unless --grid_node_spacing says otherwise) plus
  that run's material options (batch runners: --grid_nodes legacy goes in
  SPHERE_ARGS, the others in MATERIAL_ARGS); its
  QoIs are then the *_legacy_* keys. meta.json also carries "hertz_reference": the
  Hertz / Hunter impact numbers computed from the mu0 (Pa) and K the solver
  uses (bvp_diagnostics.hertz_reference), so reference and simulation share
  units.
"""
from __future__ import annotations
import os, sys, argparse, time, json
import numpy as np
from bvp_diagnostics import (strain_energy_total, strain_energy_total_and_hull,
                             energy_hull_summary, hull_stats, adapter_config,
                             deviatoric_dilatation_check, energy_residual,
                             material_options, add_material_args, material_record,
                             hertz_reference, add_kinematics_args, kinematics_options,
                             kinematics_record)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "mpm_core"))                    # shape_funcs_3d
sys.path.insert(0, HERE)                                                   # mpm_models_3d_hyperelastic
sys.path.insert(0, os.path.join(REPO_ROOT, "flow_hyperelastic"))

from mpm_models_3d_hyperelastic import MPMSolver3DHyperelastic


def make_sphere_config(mesh_path, args):
    """Sphere-fitted-in-box config (extra particles outside sphere deactivated later)."""
    # Box must be larger than sphere diameter
    box_side = 2.2 * args.radius
    return {
        "hyper-model": "flow-generated-principal",
        "flow-mesh-path": mesh_path,
        "hyper-K": args.K_Pa,
        "hyper-isochoric": not getattr(args, "legacy_adapter", False),
        "hyper-degenerate-tol": 0.0 if getattr(args, "legacy_adapter", False) else 1e-2,
        **material_options(args),
        **kinematics_options(args),
        "grid-spacing":    args.grid_spacing,
        "grid-spacing-z":  args.grid_spacing,
        "bar-length":      box_side,
        "bar-width":       box_side,
        "bar-depth":       box_side,
        "density":         args.density,
        "v0":              args.v0,
        "dt":              args.dt,
        "num-timesteps":   args.num_steps,
        # solver uses naive string concat for vtk paths, so ensure
        # out-directory ends with the OS separator.
        "out-directory":   os.path.join(args.out_dir, ""),
        "out-vtk-format":  "rubber-sphere-{:05d}.vtk",
        "out-var-names":   ["vel", "pres", "J"],
        "out-interval":    max(1, args.num_steps // 20),
        "write-output":    not args.no_vtk,
    }


def _to_numpy(x):
    """Return a numpy copy of `x`, whether x is a numpy ndarray or a
    (possibly CUDA) torch tensor. No-op for plain ndarrays."""
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def mask_to_sphere(solver, radius, tol=None):
    """
    Retain only particles inside a sphere of given radius, centered at the
    (box-centered) initial bounding-box centroid. Particles outside the sphere
    are removed from all state arrays.

    tol=None (default, legacy): keep r <= radius. For R = 3 mm and h = 1 mm,
    30 lattice points lie exactly on the sphere and round-off in the centroid
    and the norm decides which of them are kept (16 of the 30 in the rubber
    BVP drivers: 911 particles), so the particle set is not symmetric.
    tol > 0: keep r <= radius * (1 + tol), i.e. every point on the sphere,
    which gives a set with the lattice's symmetry (925 particles for 3 mm /
    1 mm).

    Works for both CPU (numpy state) and GPU (torch tensors) solvers; the
    mutated arrays are always numpy. Call ``solver.sync_from_numpy()`` after
    to push the trimmed state back to the device for the GPU solver.
    """
    pos0 = _to_numpy(solver.pos0)
    center = np.array([pos0[:, 0].mean(),
                        pos0[:, 1].mean(),
                        pos0[:, 2].mean()])
    r = np.linalg.norm(pos0 - center[None, :], axis=1)
    keep = r <= (radius if tol is None else radius * (1.0 + float(tol)))
    n_keep = int(keep.sum())

    # Trim every per-particle state to the sphere
    for attr in ("pos", "pos0", "vel", "F_prev", "F_curr", "J_", "stress",
                  "V0_p", "mass_p"):
        if hasattr(solver, attr):
            arr = getattr(solver, attr)
            if arr is None:
                continue
            setattr(solver, attr, _to_numpy(arr)[keep].copy())

    solver.num_particles = n_keep
    return n_keep


def refine_near_contact(solver, y_threshold, subdivision, h_baseline):
    """
    Local mesh refinement for the sphere-drop contact region.

    Every particle with pos0[:, 1] < y_threshold is subdivided into
    `subdivision**3` child particles arranged on a sub-grid centred on the
    parent. Each child inherits the parent's velocity, deformation-gradient
    history, J, and stress, and its own per-particle volume is reduced by
    `subdivision**3` (via the solver's per-particle `V0_p` array — if the
    attribute does not exist yet, it is created with the uniform value).

    Parameters
    ----------
    solver : MPMSolver3DHyperelastic or MPMSolver3DHyperelasticGPU
        Solver after ``mask_to_sphere`` has been applied.
    y_threshold : float
        Refinement region: all particles with initial y < y_threshold are
        subdivided. Example: ``y_threshold = 0.5 * sphere_diameter + h/4`` to
        refine the bottom half.
    subdivision : int (≥ 1)
        Refinement factor per axis. subdivision = 1 is a no-op. subdivision =
        k replaces every refined parent with k³ children on the sub-grid
        offsets ``(−(k−1)/2, …, +(k−1)/2) × h_baseline / (2 k)`` in each axis.
    h_baseline : float
        Grid spacing of the baseline (un-refined) configuration. The
        per-particle baseline volume is (h_baseline / 2)³.

    Returns
    -------
    dict
        {"n_parent": #, "n_child": #, "n_total_new": #, "n_refined": #}
        Mass is conserved exactly because child volumes sum to parent volume.
    """
    if subdivision < 1:
        raise ValueError("subdivision must be >= 1")
    import numpy as _np

    pos0 = _to_numpy(solver.pos0)
    n = pos0.shape[0]

    # Ensure a per-particle volume array exists; default to the uniform value.
    V0_uniform = (h_baseline / 2.0) ** 3
    if not hasattr(solver, "V0_p") or getattr(solver, "V0_p", None) is None:
        solver.V0_p = _np.full(n, V0_uniform, dtype=_np.float64)
    V0_p = _to_numpy(solver.V0_p)

    # Mass per particle follows V0_p * density; recover density from the
    # existing scalar solver.mass = V0_uniform * density.
    density = float(solver.mass) / V0_uniform

    refined_mask = pos0[:, 1] < y_threshold
    if subdivision == 1 or not refined_mask.any():
        # No-op: just convert mass to per-particle and keep V0_p consistent.
        if not hasattr(solver, "mass_p") or solver.mass_p is None:
            solver.mass_p = V0_p * density
        return {"n_parent": n, "n_child": 0, "n_total_new": n,
                "n_refined": int(refined_mask.sum())}

    keep_idx = _np.where(~refined_mask)[0]
    refine_idx = _np.where(refined_mask)[0]
    n_keep = len(keep_idx)
    n_refine = len(refine_idx)

    # Build sub-grid offsets: subdivision values per axis, centred on 0.
    # sub-cell size in each axis = h_baseline / (2 * subdivision)
    s = (h_baseline / 2.0) / subdivision  # per-child spacing
    half = (subdivision - 1) * s / 2.0
    axis = _np.linspace(-half, +half, subdivision)
    dX, dY, dZ = _np.meshgrid(axis, axis, axis, indexing="ij")
    offsets = _np.stack([dX.ravel(), dY.ravel(), dZ.ravel()], axis=1)  # (S³, 3)
    S3 = offsets.shape[0]

    # Children positions: broadcast offsets onto each refined parent.
    parent_pos  = pos0[refine_idx]                       # (M, 3)
    child_pos0  = (parent_pos[:, None, :] + offsets[None, :, :]).reshape(-1, 3)

    # Children inherit parent state (device-agnostic via _to_numpy)
    def _inherit(attr):
        arr = _to_numpy(getattr(solver, attr))
        return _np.repeat(arr[refine_idx], S3, axis=0)

    # Build new arrays: concat kept + children for every attribute
    new_pos0   = _np.concatenate([pos0[keep_idx], child_pos0], axis=0)
    new_pos    = _np.concatenate([_to_numpy(solver.pos)[keep_idx], child_pos0], axis=0)
    new_vel    = _np.concatenate([_to_numpy(solver.vel)[keep_idx], _inherit("vel")], axis=0)
    new_Fprev  = _np.concatenate([_to_numpy(solver.F_prev)[keep_idx], _inherit("F_prev")], axis=0)
    new_Fcurr  = _np.concatenate([_to_numpy(solver.F_curr)[keep_idx], _inherit("F_curr")], axis=0)
    new_J      = _np.concatenate([_to_numpy(solver.J_)[keep_idx],    _inherit("J_")], axis=0)
    new_stress = _np.concatenate([_to_numpy(solver.stress)[keep_idx], _inherit("stress")], axis=0)

    # Per-particle volumes: kept = unchanged; children = parent/S³
    child_V0 = _np.repeat(V0_p[refine_idx], S3) / S3
    new_V0_p = _np.concatenate([V0_p[keep_idx], child_V0], axis=0)
    new_mass_p = new_V0_p * density

    # Commit back to the solver
    solver.pos     = new_pos
    solver.pos0    = new_pos0
    solver.vel     = new_vel
    solver.F_prev  = new_Fprev
    solver.F_curr  = new_Fcurr
    solver.J_      = new_J
    solver.stress  = new_stress
    solver.V0_p    = new_V0_p
    solver.mass_p  = new_mass_p
    solver.num_particles = new_pos.shape[0]

    return {"n_parent": n, "n_child": n_refine * S3, "n_total_new": new_pos.shape[0],
            "n_refined": n_refine}


def _hertz_for(solver, args):
    """Hertz reference (bvp_diagnostics.hertz_reference) evaluated with the
    shear modulus the solver actually uses (Pa), so the reference and the
    simulated material share units; None if the model has no mu0."""
    rec = material_record(solver)
    if not rec.get("mu0_Pa") or not rec.get("K_Pa"):
        return None
    return hertz_reference(rec["mu0_Pa"], rec["K_Pa"], args.radius, args.v0, args.density)


def run_sphere_drop(args):
    # imported here: mpm_sphere_refinement_study imports this module
    from mpm_sphere_refinement_study import configure_grid
    from mpm_run_instrumentation import momentum_contact_qoi

    config = make_sphere_config(args.mesh_path, args)
    os.makedirs(config["out-directory"], exist_ok=True)
    solver = MPMSolver3DHyperelastic(config)

    n_total_before = solver.num_particles
    box_centre = np.asarray(solver.pos0).mean(axis=0)     # lattice centre = centre of the sphere mask
    n_sphere = mask_to_sphere(solver, args.radius)
    print(f"Sphere fit: {n_sphere}/{n_total_before} particles inside r={args.radius*1000:.1f} mm "
          f"({100*n_sphere/n_total_before:.1f}%)")
    # background grid as in the refinement study ('free': spacing h, no symmetry clamp on the sphere)
    grid_rec = configure_grid(solver, getattr(args, "grid_nodes", "free"), args.grid_spacing, args.radius)
    print(f"Background grid '{grid_rec['mode']}': spacing {grid_rec['spacing_m'][0]*1e3:.4g} mm, "
          f"symmetry-clamp nodes x {grid_rec['n_x_clamp_nodes']}, z {grid_rec['n_z_clamp_nodes']}")

    history = {"pos": [], "vel": [], "time": [],
               "sig_max": [], "contact_force": [], "U": [], "U_outside_frac": [], "F": []}
    cmm = getattr(getattr(solver, "mat_model", None), "cmm", None)
    if cmm is not None and hasattr(cmm, "reset_counters"):
        cmm.reset_counters()
    dt = float(config["dt"])
    n_steps = int(config["num-timesteps"])
    log_every = max(1, n_steps // 100)
    write_vtk = bool(config.get("write-output", True))
    vtk_every = int(config.get("out-interval", max(1, n_steps // 20)))
    max_frames = int(getattr(args, "max_vtk_frame", 0))  # 0 = unlimited
    use_frame_index = bool(getattr(args, "frame_index_naming", False))

    # Per-particle masses as the solver uses them (the scalar unless both
    # per-particle arrays are set). Total momentum (P_x, P_y, P_z) and the
    # first mass moment sum m y at every step: the wall force and the
    # centre-of-mass approach follow from them.
    if getattr(solver, "mass_p", None) is not None and getattr(solver, "V0_p", None) is not None:
        m_p = np.asarray(solver.mass_p, dtype=np.float64)
    else:
        m_p = np.full(int(solver.num_particles), float(solver.mass))
    M = float(m_p.sum())
    mom = np.zeros((n_steps + 1, 4))

    def _record(k):
        mom[k, :3] = (m_p[:, None] * np.asarray(solver.vel)).sum(0)
        mom[k, 3] = float(np.sum(m_p * np.asarray(solver.pos)[:, 1]))
    _record(0)
    n_done = 0
    # complete GIMP support (1.25 h) inside the grid: beyond it the shape
    # functions lose their partition of unity and the momentum change is no
    # longer the wall impulse alone (e.g. a rebounding sphere reaching the top)
    _h = np.asarray(solver.spacing, dtype=np.float64)
    _lo = np.array([solver.Xg[0], solver.Yg[0], solver.Zg[0]], dtype=np.float64) + 1.25 * _h
    _hi = np.array([solver.Xg[-1], solver.Yg[-1], solver.Zg[-1]], dtype=np.float64) - 1.25 * _h
    t_support_lost = None

    print(f"Sphere drop rubber simulation: {n_steps} steps, dt={dt:.2e}, "
          f"T={n_steps*dt*1e3:.2f} ms")
    t_start = time.time()

    def _maybe_write_vtk(frame_idx, step_idx):
        if not write_vtk:
            return
        if use_frame_index:
            solver._output_vtk(config, frame_idx)
        else:
            solver._output_vtk(config, step_idx)

    frame_count = 0
    _maybe_write_vtk(frame_count, 0)
    stop_early = False

    for t in range(1, n_steps + 1):
        solver._timestepping(config, t)
        _record(t)
        n_done = t

        # Frame counter: fires on out-interval whether or not VTK is written,
        # so --max_vtk_frame stops a --no_vtk run too (as in the Taylor driver).
        if t % vtk_every == 0 or t == n_steps:
            frame_count += 1
            _maybe_write_vtk(frame_count, t)
            if max_frames > 0 and frame_count >= max_frames:
                print(f"  Reached max frame {max_frames} at step {t}, stopping early.")
                stop_early = True

        if t % log_every == 0 or t == n_steps:
            pos = np.asarray(solver.pos).copy()
            vel = np.asarray(solver.vel).copy()

            stress = np.asarray(solver.stress)
            eigs = np.linalg.eigvalsh(stress)
            sig_max = float(np.max(np.abs(eigs)))

            # Legacy contact-force proxy (runs before 2026-10): |mean sigma_yy| of
            # the particles within h of the wall times a spherical-cap area
            wall_mask = pos[:, 1] < args.grid_spacing
            if wall_mask.sum() > 0:
                syy = stress[wall_mask, 1, 1]
                # Contact area ~ pi * r_contact^2 where r_contact ~ sqrt(radius^2 - (radius-d)^2)
                penetration = max(args.radius - pos[:, 1].min(), 0.0)
                r_contact = np.sqrt(max(2 * args.radius * penetration - penetration**2, 0.0))
                A_contact = max(np.pi * r_contact**2, 1e-10)
                contact_force = float(abs(syy.mean()) * A_contact)
            else:
                contact_force = 0.0
            if t_support_lost is None and np.any((pos < _lo) | (pos > _hi)):
                t_support_lost = t * dt

            history["pos"].append(pos)
            history["vel"].append(vel)
            history["time"].append(t * dt)
            history["sig_max"].append(sig_max)
            history["contact_force"].append(contact_force)
            _U_k, _U_out = strain_energy_total_and_hull(solver)
            history["U"].append(_U_k)
            history["U_outside_frac"].append(_U_out)
            if getattr(args, "log_F", False):
                history["F"].append(np.asarray(solver.F_curr, dtype=np.float32).copy())

            if t % (log_every * 5) == 0 or t == n_steps:
                elapsed = time.time() - t_start
                print(f"  t={t:5d}/{n_steps} | sim_t={t*dt*1e3:.3f} ms | "
                      f"wall={elapsed:.1f}s | sig_max={sig_max:.2e} Pa")

        if stop_early:
            break

    # QoI analysis
    pos_hist = np.asarray(history["pos"])
    vel_hist = np.asarray(history["vel"])
    times = np.asarray(history["time"])
    sig_hist = np.asarray(history["sig_max"])
    force_legacy = np.asarray(history["contact_force"])

    # Approach and wall force from the per-step momentum, as
    # mpm_sphere_refinement_study.run_level computes them
    mom = mom[:n_done + 1]
    t_all = dt * np.arange(n_done + 1)
    P_y = mom[:, 1]
    y_cm = mom[:, 3] / M
    v_cm = P_y / M
    gap0 = float(max(float(box_centre[1]) - args.radius, 0.0))   # lowest point of the sphere above the wall
    delta = y_cm[0] - y_cm - gap0
    k_d = int(np.argmax(delta))
    d_max = float(delta[k_d])
    force_window = float(args.force_window_us) * 1e-6
    # grid-contact onset: the lowest particles lie within the GIMP support of the
    # wall nodes from t = 0, so the first steps remove momentum impulsively; the
    # peak is taken after it (its impulse is recorded). contact.t_start_s is the
    # numerical contact start (first window above the threshold, onset
    # included), which precedes the geometric touch contact.t_geometric_touch_s
    onset = float(args.onset_us) * 1e-6
    mc = momentum_contact_qoi(t_all, P_y, M, args.v0, force_window, onset, frac=args.contact_frac, gap0=gap0)
    t_F, F_w, ev, kF = mc["t_mid_s"], mc["F_N"], mc["contact"], mc["k_peak"]
    onset_impulse = mc["onset_impulse_Ns"]
    peak_force = float(F_w[kF]) if kF is not None else float("nan")
    contact_duration = float(ev["duration_s"]) if ev.get("complete") else float("nan")

    # Legacy proxies (runs before 2026-10; module docstring)
    min_y = pos_hist[:, :, 1].min(axis=1)
    d_max_legacy = float(max(args.radius - min_y.min(), 0.0))
    peak_force_legacy = float(force_legacy.max())
    in_contact = force_legacy > 0.01 * peak_force_legacy
    if in_contact.any():
        contact_start = float(times[np.argmax(in_contact)])
        contact_end = float(times[len(in_contact) - 1 - np.argmax(in_contact[::-1])])
        contact_duration_legacy = contact_end - contact_start
    else:
        contact_duration_legacy = 0.0

    # Coefficient of restitution
    vy_0 = vel_hist[0, :, 1].mean()
    vy_end = vel_hist[-1, :, 1].mean()
    e = float(abs(vy_end / vy_0)) if abs(vy_0) > 1e-6 else float("nan")

    qoi = {
        "times_s": times,
        "contact_force_N": F_w,
        "contact_force_t_s": t_F,
        "sig_max_Pa": sig_hist,
        "d_max_m": d_max,
        "coeff_restitution": e,
        "peak_contact_force_N": peak_force,
        "contact_duration_s": contact_duration,
        "final_positions_m": pos_hist[-1],
        "final_velocities_mps": vel_hist[-1],
        # proxies of the runs before 2026-10 (contact_force_legacy_N at times_s)
        "d_max_legacy_m": d_max_legacy,
        "contact_force_legacy_N": force_legacy,
        "peak_contact_force_legacy_N": peak_force_legacy,
        "contact_duration_legacy_s": contact_duration_legacy,
        # per-step records
        "momentum_t_s": t_all,
        "momentum_Ns": mom[:, :3],
        "y_cm_m": y_cm,
        "delta_cm_m": delta,
    }


    # ---- audit diagnostics: energy balance, hull exits, adapter consistency ----
    _U = history["U"]
    _have_U = len(_U) > 0 and all(u is not None for u in _U)
    try:
        from bvp_diagnostics import particle_reference_volumes as _prv
        _V0 = _prv(solver)
    except Exception:
        _V0 = None
    _vel_hist = np.asarray(history["vel"])
    if _V0 is not None and len(_V0) == _vel_hist.shape[1]:
        _m_p = np.asarray(_V0, dtype=np.float64) * float(args.density)          # per-particle masses
        _KE = 0.5 * np.sum(_m_p[None, :, None] * _vel_hist ** 2, axis=(1, 2))
    else:
        _KE = None
    diag = {"adapter": adapter_config(solver), "hull_stats": hull_stats(solver),
            "log_F": bool(getattr(args, "log_F", False)), "n_logged_frames": int(len(history["time"]))}
    if _have_U and _KE is not None:
        _r = energy_residual(_KE, np.asarray(_U, dtype=np.float64))
        _k_peak = int(np.argmax(np.asarray(_U)))
        diag.update({"strain_energy_peak_J": float(np.max(_U)), "energy_residual_max": float(np.max(np.abs(_r))),
                     "energy_residual_at_peak_U": float(_r[_k_peak]), "frame_peak_U": _k_peak})
    diag.update(energy_hull_summary(history["U_outside_frac"], _U if _have_U else None))
    if history["F"]:
        _k = int(np.argmax(np.asarray(_U))) if _have_U else len(history["F"]) - 1
        try:
            diag["deviatoric_check_at_peak"] = deviatoric_dilatation_check(solver.mat_model, history["F"][_k].astype(np.float64))
        except Exception as _e:
            diag["deviatoric_check_at_peak"] = {"error": str(_e)}
    try:
        from run_manifest import sha256_file as _sha
        diag["mesh_sha256"] = _sha(args.mesh_path)
    except Exception:
        pass

    out_path = os.path.join(config["out-directory"], "qoi.npz")
    _extra = {}
    if _have_U:
        _extra["strain_energy_J"] = np.asarray(_U, dtype=np.float64)
    if history["F"]:
        _extra["F_history"] = np.asarray(history["F"], dtype=np.float32)
    np.savez_compressed(out_path,
                         pos_history=pos_hist, vel_history=vel_hist,
                         **{k: v for k, v in qoi.items() if k != "times_s"},
                         times_s=times, **_extra)

    _fin = lambda x: float(x) if np.isfinite(x) else None
    meta = {
        "mesh_path": args.mesh_path,
        "n_particles": int(n_sphere),
        "radius_m": args.radius,
        "v0_mps": args.v0,
        "dt": dt, "num_steps": n_steps, "num_steps_run": int(n_done),
        "total_sim_time_ms": float(n_steps * dt * 1e3),
        "stopped_early": bool(stop_early), "max_vtk_frame": max_frames,
        "coeff_restitution": e,
        "d_max_m": d_max,
        "t_d_max_s": float(t_all[k_d]),
        "gap0_m": gap0,
        "peak_contact_force_N": _fin(peak_force),
        "t_peak_contact_force_s": float(t_F[kF]) if kF is not None else None,
        "contact_duration_s": _fin(contact_duration),
        "contact": ev,
        "force_window_s": force_window, "onset_s": onset, "onset_impulse_Ns": onset_impulse,
        "onset_impulse_over_Mv0": float(abs(onset_impulse) / (M * abs(args.v0))) if args.v0 else None,
        "peak_contact_force_incl_onset_N": float(F_w.max()) if F_w.size else None,
        "impulse_y_Ns": float(P_y[-1] - P_y[0]),
        "total_mass_kg": M,
        "v_cm_end_mps": float(v_cm[-1]),
        "restitution_cm_end": float(abs(v_cm[-1]) / abs(args.v0)) if args.v0 else None,
        # zero to round-off when no boundary condition acts laterally ('free' grid)
        "lateral_momentum": {"P_x_max_abs_over_Mv0": float(np.max(np.abs(mom[:, 0])) / (M * abs(args.v0))),
                             "P_z_max_abs_over_Mv0": float(np.max(np.abs(mom[:, 2])) / (M * abs(args.v0)))}
        if args.v0 else None,
        "grid_support": {"complete": t_support_lost is None, "t_first_incomplete_s": t_support_lost,
                         "checked_at": "log cadence"},
        "qoi_definitions": {
            "d_max_m": "max over t of y_cm(0) - y_cm(t) - gap0 (centre-of-mass approach after geometric "
                       "contact; per step: qoi.npz delta_cm_m)",
            "peak_contact_force_N": "peak for t >= onset_s of the wall force from the per-step total "
                                    "momentum, mean over force_window_s (qoi.npz contact_force_N at "
                                    "contact_force_t_s)",
            "contact_duration_s": "contact start / end of that force (threshold contact.threshold_frac "
                                  "of the peak); null when the contact does not end in the window. The "
                                  "start is the numerical one (contact.t_start_s: first force window "
                                  "above the threshold, grid-contact onset included, usually the first "
                                  "window), not the geometric touch contact.t_geometric_touch_s "
                                  "= gap0 / |v0|",
            "legacy": "d_max_legacy_m = R - min y_p; contact_force_legacy_N = |mean sigma_yy| of the "
                      "particles within h of the wall x cap area (runs before 2026-10)"},
        "d_max_legacy_m": d_max_legacy,
        "peak_contact_force_legacy_N": peak_force_legacy,
        "contact_duration_legacy_s": contact_duration_legacy,
        "peak_sigma_max_Pa": float(sig_hist.max()),
        "grid": grid_rec,
        "kinematics": kinematics_record(config),
        "material": material_record(solver),
        "hertz_reference": _hertz_for(solver, args),
        "diagnostics": diag,
    }
    with open(os.path.join(config["out-directory"], "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone. QoI summary:")
    for k, v in meta.items():
        if k != "mesh_path":
            print(f"  {k}: {v}")
    print(f"Saved: {out_path}")
    return meta


def parse_args(argv=None):
    # Tuned for the pure-Python per-particle solver: ~200 particles (after
    # sphere mask) → ~0.08 s/step → 5000 steps → ~7 min/run.
    from mpm_sphere_refinement_study import GRID_MODES   # imported here: it imports this module
    p = argparse.ArgumentParser()
    p.add_argument("--mesh_path", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--radius", type=float, default=0.003)       # 3 mm
    p.add_argument("--grid_spacing", type=float, default=0.001) # 1 mm
    p.add_argument("--density", type=float, default=970.0)
    p.add_argument("--v0", type=float, default=20.0)
    p.add_argument("--K_Pa", type=float, default=1.0e7)
    # dt=1e-6 keeps CFL ~ 0.1 for sqrt(K/rho)=101 m/s at h=0.001 m.
    # 5000 steps => 5 ms simulated; sphere impacts wall at ~0.1 ms with v0=20 m/s
    # and then rebounds/bounces.
    p.add_argument("--dt", type=float, default=1e-6)
    p.add_argument("--num_steps", type=int, default=5000)
    p.add_argument("--no_vtk", action="store_true")
    p.add_argument("--log_F", action="store_true",
                   help="Store deformation-gradient snapshots at the log cadence (qoi.npz: F_history)")
    p.add_argument("--legacy_adapter", action="store_true",
                   help="Use the pre-audit adapter kinematics (raw stretches, no degenerate-pair blend)")
    p.add_argument("--frame_index_naming", action="store_true",
                   help="Suffix VTK files with frame index (00000..00020) rather than step number.")
    p.add_argument("--max_vtk_frame", type=int, default=0,
                   help="Stop simulation after this many output frames (0=run to num_steps); frames "
                        "are counted with --no_vtk too.")
    p.add_argument("--grid_nodes", default="free", choices=GRID_MODES,
                   help="background grid (mpm_sphere_refinement_study.configure_grid): free (default; "
                        "spacing h, no symmetry clamp acts on the sphere), aligned, or legacy (the "
                        "solver's box grid with the clamped planes x = 0, z = 0 near the sphere; the "
                        "runs before 2026-10)")
    p.add_argument("--force_window_us", type=float, default=2.5,
                   help="averaging window of the momentum wall force (us); 0 = per step")
    p.add_argument("--onset_us", type=float, default=5.0,
                   help="grid-contact onset excluded from the force peak (us); its impulse is recorded")
    p.add_argument("--contact_frac", type=float, default=0.01,
                   help="contact = wall force above this fraction of its peak")
    add_material_args(p)
    add_kinematics_args(p)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_sphere_drop(parse_args())
