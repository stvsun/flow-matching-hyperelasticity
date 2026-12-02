"""
mpm_models_3d_hyperelastic.py
==============================
MPM Taylor-bar solver for incompressible / near-incompressible hyperelastic
materials (Mooney-Rivlin).  Supports both:

    - AnalyticalMooneyRivlin   (closed-form, O(N) per time step)
    - MeshHyperelasticModel    (kernel-smoothed mesh, O(N·T) per time step)

The solver extends MPMSolver3DLinearElastic by overriding only
``constitutive_mech`` and the constructor.  Grid operations, GIMP shape
functions, boundary conditions, and output routines are inherited unchanged.

Compared to the linear-elastic solver, the only physics difference is:
    stress = model.cauchy_stress_batch(F_curr)
instead of
    stress = C : log_strain(F_curr)
"""

from __future__ import annotations

import gc
import os
import shutil
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import numpy as np

# The GIMP kernels (shape_funcs_3d) live alongside this solver in <repo>/mpm.
_MPM_CORE = os.path.dirname(os.path.abspath(__file__))
if _MPM_CORE not in sys.path:
    sys.path.append(_MPM_CORE)

from shape_funcs_3d import gimp_3d_vectorized_from_indices, gimp_preprocess_3d
from shape_funcs import (GIMP_GRADIENT_MODES, GRID_NODE_SPACING_MODES, VELOCITY_GRADIENT_MODES,
                         config_choice, grid_axis_nodes, plane_mask)
from mooney_rivlin_mesh_model import (
    AnalyticalMooneyRivlin,
    MeshHyperelasticModel,
    MooneyRivlinPointCloud,
    K_DEFAULT, C1_DEFAULT, C2_DEFAULT,
)


# ─── helpers (duplicated from mpm_models_3d_linear to stay self-contained) ──

def macaulay(x, ref_vals=None):
    if ref_vals is not None:
        return np.where(ref_vals > 0.0, x, np.zeros_like(x))
    return np.where(x > 0.0, x, np.zeros_like(x))


def safe_divide(num, den):
    mask    = den > 0.0
    den_safe = np.where(mask, den, np.ones_like(den))
    return np.where(mask, num / den_safe, np.zeros_like(num))


def p_wave_speed(model, K, density):
    """sqrt((K + 4/3 mu0) / rho) of a material model at rest: mu0 is the flow
    mesh's mu0 (mesh_info), else 2 (C1 + C2) of the Mooney-Rivlin model or of
    its point cloud (0 if neither is known); K is the model's bulk penalty."""
    mu = (getattr(model, "mesh_info", None) or {}).get("mu0_Pa")
    if mu is None:
        src = model if hasattr(model, "C1") else getattr(model, "cloud", None)
        mu = 2.0 * (float(src.C1) + float(src.C2)) if hasattr(src, "C1") else 0.0
    K = float(getattr(model, "K", K))
    return float(np.sqrt((K + 4.0 / 3.0 * float(mu)) / float(density)))


def warn_if_cfl_exceeded(dt, spacing, wave_speed, who):
    """RuntimeWarning when dt > min(h) / c_p (Courant number above 1)."""
    dt_crit = float(np.min(spacing)) / wave_speed if wave_speed > 0.0 else float("inf")
    if dt > dt_crit:
        warnings.warn(f"[{who}] dt = {dt:.4g} s exceeds min(h)/c_p = {dt_crit:.4g} s "
                      f"(c_p = {wave_speed:.4g} m/s, Courant number {dt / dt_crit:.3g}); "
                      f"the explicit update is likely unstable.", RuntimeWarning, stacklevel=3)


# ════════════════════════════════════════════════════════════════════════════
# Flow-generated mesh loader
# ════════════════════════════════════════════════════════════════════════════

K_OVER_MU0_RANGE = (5.0, 1.0e5)


def _flow_dir_on_path():
    _flow_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "flow_hyperelastic")
    if _flow_dir not in sys.path:
        sys.path.insert(0, _flow_dir)


def check_K_over_mu0(K, mu0_Pa, allow_unphysical=False, where=""):
    """Raise unless 5 <= K/mu0 <= 1e5 (mu0 in Pa). A ratio of ~3e7 is the
    signature of an MPa numeral read as Pa (K = 1e7 Pa, mu0 = 0.31 "Pa");
    a ratio below 5 is a compressible solid, not a rubber."""
    ratio = float(K) / float(mu0_Pa) if mu0_Pa else float("inf")
    lo, hi = K_OVER_MU0_RANGE
    if not (lo <= ratio <= hi):
        msg = (f"{where}K/mu0 = {ratio:.4g} (K = {float(K):.4g} Pa, mu0 = {float(mu0_Pa):.4g} Pa) "
               f"outside [{lo:g}, {hi:g}]. If mu0 is an MPa numeral set 'flow-mesh-mu0-units': 'MPa'; "
               f"set 'hyper-allow-unphysical-K-ratio': True to run anyway.")
        if not allow_unphysical:
            raise ValueError(msg)
        print(f"[MPMSolver3DHyperelastic] WARNING: {msg}")
    return ratio


SMALL_STRAIN_CHECK_MODES = ("warn", "raise", "off")
SMALL_STRAIN_AMPLITUDES = (1.0e-3, 1.0e-2, 5.0e-2)
SMALL_STRAIN_BAND = (0.5, 2.0)
SMALL_STRAIN_ACCURACY_TOL = 0.25
SMALL_STRAIN_STATUS_BASES = ("one_sided", "symmetric")
ONE_SIDED_KEYS = ("shear_pos", "shear_neg", "uniaxial_tension", "uniaxial_compression")


def _small_strain_status(vals, band):
    """'unstable' if any value is non-finite or <= 0, 'off_scale' if any lies
    outside band, else 'ok'."""
    vals = np.asarray(vals, dtype=np.float64)
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
        return "unstable"
    if np.any(vals < band[0]) or np.any(vals > band[1]):
        return "off_scale"
    return "ok"


def small_strain_moduli(model, mu0_Pa, amplitudes=SMALL_STRAIN_AMPLITUDES, band=SMALL_STRAIN_BAND,
                        accuracy_tol=SMALL_STRAIN_ACCURACY_TOL, status_basis="one_sided"):
    """Small-strain response of a material model near the undeformed state,
    in units of mu0, at the strain amplitudes a in ``amplitudes``.

    Symmetric secants (1 for a neo-Hookean solid of shear modulus mu0 in the
    small-strain limit; same keys and meaning as before):

        simple shear      G(g)/mu0      = [s_xy(g) - s_xy(-g)] / (2 g mu0),
                          F = I + g e_x (x) e_y (J = 1);
        uniaxial (J = 1)  E(e)/(3 mu0)  = [d(e) - d(-e)] / (2 * 3 e mu0),
                          d = s_xx - s_yy, F = diag(1+e, (1+e)^-1/2, (1+e)^-1/2).

    A symmetric secant cancels every stress term that is even in the strain
    (a constant prestress, a c|e| offset, a tension/compression asymmetry), so
    it can read 1 for a response that is 30 % off on each side. (For an
    isotropic model such as the flow-mesh adapters sigma(I) is isotropic, so
    there is no prestress at F = I to cancel; a gradient of the surface at
    rest instead gives a stress jump s(a) ~ mu a + c sign(a), odd in the
    strain, which raises the symmetric secants and the one-sided ratios
    alike by about c / a.) The one-sided
    ratios compare each side with the analytic neo-Hookean response of shear
    modulus mu0 at the same deformation (all exactly 1 for such a model):

        one_sided["shear_pos"][i]            = s_xy(+a) / (mu0 a),
        one_sided["shear_neg"][i]            = s_xy(-a) / (-mu0 a),
        one_sided["uniaxial_tension"][i]     = d(l) / (mu0 (l^2 - 1/l)), l = 1 + a,
        one_sided["uniaxial_compression"][i] = d(l) / (mu0 (l^2 - 1/l)), l = 1 - a.

    max_one_sided_dev = max |ratio - 1| over the four lists (inf if one is
    not finite); prestress_over_mu0 = ||dev sigma(F = I)||_F / mu0 as the
    model evaluates F = I (identically 0 for an isotropic evaluation, e.g.
    the principal adapter's default 'triple' blend; non-zero e.g. for the
    legacy 'sequential' blend or a non-isotropic model);
    rest_offset_over_mu0 = ||dev sigma||_F / mu0 of the principal stresses
    the model's surface gives at rest before any blend, for a model with
    ``rest_stress_differences()`` (FlowGeneratedMPMModelPrincipal: the mesh
    gradient at lambda_1 = lambda_3 = 1), else None. It is the stress jump
    at rest (0 for a stress-free reference); it does not enter status or
    accuracy, which already see it through the one-sided ratios.

    status: 'unstable' if any value is <= 0 or not finite, 'off_scale' if any
    lies outside ``band``, else 'ok', taken over
      status_basis='one_sided' (default): the one-sided ratios and the
          symmetric secants, so each side must pass. (The symmetric secants
          are weighted means of the one-sided ratios up to the O(a^2)
          neo-Hookean secant, so they add a failure only within O(a^2) of a
          band edge; they are included so the status is never more lenient
          than before.)
      status_basis='symmetric' (legacy): the symmetric secants only, i.e. the
          previous status bit for bit.
    status_symmetric always holds the legacy status.
    accuracy: 'accurate' if max_one_sided_dev <= accuracy_tol, else
    'inaccurate' (the loader warns, never raises, on 'inaccurate').

    The deformations of the symmetric secants are evaluated in one batch
    exactly as before (same states, same order) and F = I in a second call
    after it, so the old keys are bitwise unchanged. The model's mesh state
    (simplex cache, hull counters) is left as the caller finds it only if the
    caller resets it (load_flow_mesh_model does)."""
    if status_basis not in SMALL_STRAIN_STATUS_BASES:
        raise ValueError(f"status_basis must be one of {SMALL_STRAIN_STATUS_BASES}, got {status_basis!r}")
    amps = [float(a) for a in amplitudes]
    Fs = []
    for a in amps:
        for g in (a, -a):
            F = np.eye(3)
            F[0, 1] = g
            Fs.append(F)
        for e in (a, -a):
            l = 1.0 + e
            Fs.append(np.diag([l, l ** -0.5, l ** -0.5]))
    S = np.asarray(model.cauchy_stress_batch(np.stack(Fs)), dtype=np.float64).reshape(len(amps), 4, 3, 3)
    mu = float(mu0_Pa)
    G = [float(0.5 * (S[i, 0, 0, 1] - S[i, 1, 0, 1]) / (a * mu)) for i, a in enumerate(amps)]
    E3 = [float(0.5 * ((S[i, 2, 0, 0] - S[i, 2, 1, 1]) - (S[i, 3, 0, 0] - S[i, 3, 1, 1])) / (3.0 * a * mu))
          for i, a in enumerate(amps)]
    vals = np.array(G + E3)
    status_symmetric = _small_strain_status(vals, band)

    # one-sided: each side against the neo-Hookean (mu0) response at the same F
    def _nh_d(l):
        return mu * (l * l - 1.0 / l)
    with np.errstate(divide="ignore", invalid="ignore"):
        one = {"shear_pos": [float(S[i, 0, 0, 1] / (mu * a)) for i, a in enumerate(amps)],
               "shear_neg": [float(S[i, 1, 0, 1] / (-mu * a)) for i, a in enumerate(amps)],
               "uniaxial_tension": [float((S[i, 2, 0, 0] - S[i, 2, 1, 1]) / _nh_d(1.0 + a))
                                    for i, a in enumerate(amps)],
               "uniaxial_compression": [float((S[i, 3, 0, 0] - S[i, 3, 1, 1]) / _nh_d(1.0 - a))
                                        for i, a in enumerate(amps)]}
    one_vals = np.array([x for k in ONE_SIDED_KEYS for x in one[k]], dtype=np.float64)
    max_dev = float(np.max(np.abs(one_vals - 1.0))) if np.all(np.isfinite(one_vals)) else float("inf")
    S0 = np.asarray(model.cauchy_stress_batch(np.eye(3)[None]), dtype=np.float64).reshape(3, 3)
    prestress = float(np.linalg.norm(S0 - np.trace(S0) / 3.0 * np.eye(3)) / mu)
    rest_offset = None
    rest_fn = getattr(model, "rest_stress_differences", None)
    if callable(rest_fn):
        # principal deviator (s1, s2, s3) - mean from s1 - s2 = t1, s3 - s2 = t3
        t1, t3 = (float(x) for x in rest_fn())
        dev = np.array([2.0 * t1 - t3, -t1 - t3, 2.0 * t3 - t1]) / 3.0
        rest_offset = float(np.linalg.norm(dev) / mu)
    status_one_sided = _small_strain_status(np.concatenate([one_vals, vals]), band)
    return {"amplitudes": amps, "shear_secant_over_mu0": G, "uniaxial_secant_over_3mu0": E3,
            "min_over_mu0": float(np.min(vals)), "band": [float(band[0]), float(band[1])],
            "status": status_one_sided if status_basis == "one_sided" else status_symmetric,
            "status_basis": status_basis, "status_symmetric": status_symmetric,
            "one_sided": one, "max_one_sided_dev": max_dev, "prestress_over_mu0": prestress,
            "rest_offset_over_mu0": rest_offset,
            "accuracy": "accurate" if max_dev <= float(accuracy_tol) else "inaccurate",
            "accuracy_tol": float(accuracy_tol)}


def small_strain_one_sided_text(rec):
    """One line with the one-sided ratios of a small_strain_moduli record
    (shear +g/-g and uniaxial tension/compression per amplitude, then the
    stress offset at rest of the surface when recorded and the prestress at
    F = I unless it is 0 there, as it is for every isotropic evaluation);
    '' for a record written before they existed."""
    one = rec.get("one_sided") if isinstance(rec, dict) else None
    if not one:
        return ""
    def _pairs(a, b):
        return ", ".join(f"{x:.3g}/{y:.3g}" for x, y in zip(one[a], one[b]))
    rest = rec.get("rest_offset_over_mu0")
    tail = [] if rest is None else [f"stress offset at rest (surface gradient at lambda = 1) "
                                    f"|dev sigma|/mu0 = {rest:.3g}"]
    if rest is None or not rec["prestress_over_mu0"] <= 1e-12:
        tail.append(f"prestress |dev sigma(I)|/mu0 = {rec['prestress_over_mu0']:.3g}")
    return (f"one-sided ratio to neo-Hookean: shear +/- = {_pairs('shear_pos', 'shear_neg')}, "
            f"uniaxial tension/compression = {_pairs('uniaxial_tension', 'uniaxial_compression')}, "
            f"max |ratio - 1| = {rec['max_one_sided_dev']:.3g} ({rec.get('accuracy')}), "
            + ", ".join(tail))


def _same_faces(a, b):
    """True when two (M, 3) connectivity arrays hold the same triangles
    (vertex order within a triangle and triangle order ignored)."""
    a = np.sort(np.asarray(a, dtype=np.int64).reshape(-1, 3), axis=1)
    b = np.sort(np.asarray(b, dtype=np.int64).reshape(-1, 3), axis=1)
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]))


def load_flow_mesh_model(config, K, principal=True):
    """Build the MPM material model for a flow-generated mesh (config keys in
    MPMSolver3DHyperelastic's docstring). The mesh is read with
    mesh_output.load_mesh_npz (mu0 converted to Pa), the K/mu0 sanity check
    is applied, and the returned adapter carries a ``mesh_info`` dict with the
    provenance (units source, coordinates, blend, out-of-hull policy,
    triangulation rule and its diagnostics, whether the file's stored faces
    are the triangles the queries use)."""
    _flow_dir_on_path()
    from mesh_output import ConstitutiveMeshModel, load_mesh_npz
    from grid_triangulation import resolve_rule
    mesh_path = str(config["flow-mesh-path"])
    # None = grid_triangulation.default_rule() ('grid_bs' unless overridden)
    triangulation = resolve_rule(config.get("hyper-mesh-triangulation", None))
    units_override = config.get("flow-mesh-mu0-units", None)
    try:
        mesh = load_mesh_npz(mesh_path, mu0_units_override=units_override)
    except ValueError as e:
        raise ValueError(f"{e} [MPM config key 'flow-mesh-mu0-units'; rubber BVP drivers: "
                         f"--mu0_units]") from e
    mu0_Pa = float(mesh["mu0_Pa"])
    policy = str(config.get("hyper-out-of-hull", "extrapolate"))
    k_ratio = check_K_over_mu0(K, mu0_Pa, bool(config.get("hyper-allow-unphysical-K-ratio", False)),
                               where=f"{mesh_path}: ")
    vertices = mesh["vertices"]
    faces = mesh["faces"]
    info = {"mesh_path": mesh_path, "mu0_Pa": mu0_Pa, "mu0_file_value": mesh["mu0_raw"],
            "mu0_units": mesh["mu0_units"], "mu0_units_source": mesh["mu0_units_source"],
            "schema_version": mesh["schema_version"], "K_Pa": float(K), "K_over_mu0": k_ratio,
            "out_of_hull": policy, "coords_file": mesh["coords"]}
    if principal:
        from mpm_adapter_principal import FlowGeneratedMPMModelPrincipal
        coords_mode = str(config.get("hyper-mesh-coords", "log_stretch"))
        if coords_mode not in ("log_stretch", "file"):
            raise ValueError(f"hyper-mesh-coords must be 'log_stretch' or 'file', got {coords_mode!r}")
        coords = mesh["coords"]
        if coords not in ("stretch", "log_stretch"):
            raise ValueError(f"{mesh_path}: coords {coords!r} is not a principal-stretch mesh")
        # The principal adapter multiplies the stored W by mu0, i.e. it expects
        # W/mu0. A file that says otherwise (meta W_normalized_by_mu0 False)
        # would give stresses mu0 times off; files without the flag (every
        # schema-v1 file, area B's exports) are taken as W/mu0, as before.
        if mesh["meta"].get("W_normalized_by_mu0", True) is False:
            raise ValueError(f"{mesh_path}: meta W_normalized_by_mu0 is False (dimensional W), but "
                             f"the principal-stretch adapter needs W/mu0; re-save the mesh with "
                             f"W divided by mu0 (generate_flow.save_ensemble --mesh_schema v2 does).")
        if coords_mode == "log_stretch" and coords == "stretch":
            # Same vertices and W as build_structured_mesh(..., log_transform=True)
            vertices = np.column_stack([np.log(vertices[:, 0]), np.log(vertices[:, 1]), vertices[:, 2]])
            coords = "log_stretch"
        blend = str(config.get("hyper-blend", "triple"))
        cmm = ConstitutiveMeshModel(vertices, faces, mu0=mu0_Pa, out_of_hull=policy, coords=coords,
                                    triangulation=triangulation)
        model = FlowGeneratedMPMModelPrincipal(
            cmm, K=K, isochoric=bool(config.get("hyper-isochoric", True)),
            degenerate_tol=float(config.get("hyper-degenerate-tol", 1e-2)),
            coords=coords, blend=blend)
        info.update({"coords": coords, "blend": blend})
    else:
        from mpm_adapter import FlowGeneratedMPMModel
        if mesh["schema_version"] >= 2 and mesh["coords"] != "invariant":
            raise ValueError(f"{mesh_path}: coords {mesh['coords']!r} is not an (I1, I2) mesh")
        # generate_flow.save_ensemble stores the dimensional W in the units of its
        # mu0 (MPa); meta "W_normalized_by_mu0": True marks a mesh storing W/mu0.
        if bool(mesh["meta"].get("W_normalized_by_mu0", False)):
            W_scale = mu0_Pa
        else:
            W_scale = float(mesh["unit_factor_to_Pa"])
        cmm = ConstitutiveMeshModel(vertices, faces, mu0=mu0_Pa, out_of_hull=policy, coords="invariant",
                                    triangulation=triangulation)
        model = FlowGeneratedMPMModel(cmm, K=K, isochoric=bool(config.get("hyper-isochoric", True)),
                                      W_scale=W_scale)
        info.update({"coords": "invariant", "W_scale": W_scale})
    info.update({"triangulation": cmm.triangulation, "triangulation_info": cmm.tri.info(),
                 "triangulation_file": mesh["meta"].get("triangulation"),
                 "faces_match_triangulation": _same_faces(faces, cmm.tri.simplices)})
    check = str(config.get("hyper-small-strain-check", "warn"))
    if check not in SMALL_STRAIN_CHECK_MODES:
        raise ValueError(f"hyper-small-strain-check must be one of {SMALL_STRAIN_CHECK_MODES}, got {check!r}")
    if check != "off":
        rec = small_strain_moduli(
            model, mu0_Pa,
            accuracy_tol=float(config.get("hyper-small-strain-accuracy-tol", SMALL_STRAIN_ACCURACY_TOL)),
            status_basis=str(config.get("hyper-small-strain-status", "one_sided")))
        # leave the mesh model exactly as a fresh one (no cached simplices, no
        # counted queries), so the simulation is unchanged by the check
        cmm.reset_counters()
        cmm.invalidate_cache()
        rec["mode"] = check
        info["small_strain"] = rec
        if rec["status"] != "ok":
            msg = (f"{mesh_path}: small-strain moduli of the loaded material are {rec['status']} "
                   f"(simple-shear secant G/mu0 = "
                   + ", ".join(f"{g:.3g}" for g in rec["shear_secant_over_mu0"])
                   + "; uniaxial E/(3 mu0) = "
                   + ", ".join(f"{e:.3g}" for e in rec["uniaxial_secant_over_3mu0"])
                   + f" at strains {rec['amplitudes']}; expected ~1, band {rec['band']}; "
                   + small_strain_one_sided_text(rec) + "). "
                   f"A value <= 0 means the surface is not stable at rest; the MPM result near "
                   f"the undeformed state is then not physical. 'hyper-small-strain-check': "
                   f"'raise' refuses such a mesh, 'off' skips the check; "
                   f"'hyper-small-strain-status': 'symmetric' judges the symmetric secants only "
                   f"(legacy).")
            if check == "raise":
                raise ValueError(msg)
            print(f"[MPMSolver3DHyperelastic] WARNING: {msg}")
        elif rec["accuracy"] != "accurate":
            # accuracy never raises: it flags a response that is stable and on
            # scale but off the neo-Hookean one on at least one side (a status
            # warning above already lists the one-sided ratios and accuracy)
            print(f"[MPMSolver3DHyperelastic] WARNING: {mesh_path}: small-strain response is "
                  f"inaccurate on one side (max |ratio - 1| = {rec['max_one_sided_dev']:.3g} > "
                  f"{rec['accuracy_tol']:g}; " + small_strain_one_sided_text(rec) + "). The "
                  f"symmetric secants cancel stress terms even in the strain, so they can read "
                  f"~1 here; near rest the MPM response is off the neo-Hookean one (modulus mu0) "
                  f"on at least one side. 'hyper-small-strain-accuracy-tol' sets the threshold.")
    model.mesh_info = info
    return model


# ════════════════════════════════════════════════════════════════════════════
# MPM hyperelastic solver
# ════════════════════════════════════════════════════════════════════════════

class MPMSolver3DHyperelastic:
    """
    Generalised-interpolation MPM for 3-D Taylor-bar impact with a
    hyperelastic (Mooney-Rivlin) constitutive model.

    Parameters
    ----------
    config : dict
        Same keys as for MPMSolver3DLinearElastic, plus:
            "hyper-model"  : "analytical" | "mesh-coarse" | "mesh-medium" | "mesh-fine" | "flow-generated"
                             | "flow-generated-principal"
            "hyper-C1"     : float   (Pa)   default C1_DEFAULT
            "hyper-C2"     : float   (Pa)   default C2_DEFAULT
            "hyper-K"      : float   (Pa)   default K_DEFAULT  (bulk penalty)
            "flow-mesh-path" : str   (path to .npz mesh from flow matching generation)
            "hyper-isochoric" : bool (default True; False = legacy adapter kinematics)
            "hyper-degenerate-tol" : float (default 1e-2; 0 = legacy, no degenerate-pair blend)
        Kinematics and grid (shape_funcs; all three also apply to the torch solver):
            "velocity-gradient" : "L" (default: F <- (I + dt L) F, L_ij = sum_I v_Ii dN_I/dx_j,
                                  as the torch solver always did) | "legacy_transposed"
                                  (L^T: bitwise the NumPy runs before 2026-10; the material
                                  spin enters with the wrong sign)
            "grid-node-spacing" : "exact" (default: nodes at -3h + h*k, the spacing the GIMP
                                  weights assume; bitwise the old nodes on every axis whose
                                  body dimension is a multiple of h) | "legacy_linspace"
                                  (7 + round(len/h) nodes over [-3h, len + 3h]: spacing != h
                                  and sum_I N_I != 1 when len/h is not an integer). It also
                                  sets the wall and symmetry clamps (shape_funcs.plane_mask):
                                  "exact" clamps a plane node that np.linspace leaves at
                                  +O(1e-15 h) (e.g. len 20 mm, h 0.5 mm), "legacy_linspace"
                                  only nodes <= 0 (then the clamp acts one cell too low)
            "gimp-gradient"     : "piecewise" (default: dN/dx of the one kernel region that
                                  contains r = |x_p - x_I|) | "legacy_sign" (bitwise the runs
                                  before 2026-10: sign()-based region selection, which at the
                                  branch points r = h/4, 3h/4 -- where every particle starts --
                                  gives dN/dx = -1.5/h, i.e. L and the internal force 1.5x too
                                  large in each direction a particle has not yet moved)
        dt is compared once, at the first step, with min(h) / c_p,
        c_p = sqrt((K + 4/3 mu0) / rho) (mu0 = 2 (C1 + C2) or the flow mesh's mu0);
        a RuntimeWarning is issued when it is larger (explicit-dynamics stability).
        Flow-generated meshes (see load_flow_mesh_model; defaults are the fixed
        behaviour, the named legacy values reproduce the previous loader bit for bit):
            "flow-mesh-mu0-units" : None (default: the file's "mu0_units"; a schema-v1
                                    file without it raises) | "Pa" | "MPa" |
                                    "legacy_numeral_as_Pa" (legacy)
            "hyper-mesh-coords"   : "log_stretch" (default: a principal mesh stored in
                                    stretches is re-expressed in log stretches, the
                                    coordinates every reported stress uses) |
                                    "file" (legacy: the file's coordinates)
            "hyper-blend"         : "triple" (default: removes only the isotropy leak of a
                                    near-degenerate principal pair, keeps the small-strain
                                    shear modulus) | "triple_average" (averages the pair,
                                    zero shear modulus at F = I) | "sequential" (legacy)
            "hyper-out-of-hull"   : "extrapolate" (default) | "nearest" (legacy)
            "hyper-mesh-triangulation" : None (default: grid_triangulation's process
                                    default, "grid_bs") | "grid_bs" (every tensor-grid
                                    cell split along its top-left/bottom-right diagonal,
                                    independent of platform and round-off) | "delaunay"
                                    (legacy: qhull's round-off choice of the diagonals).
                                    Recorded, with the sliver/tie diagnostics and
                                    whether the file's faces match, in mesh_info.
            "hyper-allow-unphysical-K-ratio" : bool (default False; the loader raises
                                    unless 5 <= K/mu0 <= 1e5)
            "hyper-small-strain-check" : "warn" (default: evaluate the simple-shear and
                                    uniaxial secant moduli at strains 1e-3, 1e-2, 5e-2,
                                    record them in mesh_info["small_strain"] and warn
                                    when one is <= 0 or outside [0.5, 2] mu0) |
                                    "raise" (refuse such a mesh) | "off" (legacy: no
                                    check). The check leaves the mesh model's cache and
                                    counters as fresh, so the simulation is unchanged.
                                    It also records one-sided ratios to the neo-Hookean
                                    response (shear +g / -g, uniaxial tension / compression;
                                    small_strain_moduli), their max |ratio - 1|, the
                                    prestress |dev sigma(I)|/mu0 (0 for the isotropic
                                    'triple' blends) and, for principal meshes, the
                                    surface's stress offset at rest
                                    (rest_offset_over_mu0).
            "hyper-small-strain-status" : "one_sided" (default: warn/raise when any
                                    one-sided ratio or symmetric secant is <= 0 or outside
                                    [0.5, 2]) | "symmetric" (legacy: symmetric secants only;
                                    the record's "status_symmetric" always holds this)
            "hyper-small-strain-accuracy-tol" : float (default 0.25; warn, never raise,
                                    when a one-sided ratio is further than this from 1)
    """

    def __init__(self, config: dict):
        self.velocity_gradient = config_choice(config, "velocity-gradient", VELOCITY_GRADIENT_MODES)
        self.grid_node_spacing = config_choice(config, "grid-node-spacing", GRID_NODE_SPACING_MODES)
        self.gimp_gradient = config_choice(config, "gimp-gradient", GIMP_GRADIENT_MODES)
        C1 = float(config.get("hyper-C1", C1_DEFAULT))
        C2 = float(config.get("hyper-C2", C2_DEFAULT))
        K  = float(config.get("hyper-K",  K_DEFAULT))

        model_key = str(config.get("hyper-model", "analytical")).lower().strip()
        if model_key == "analytical":
            self.mat_model = AnalyticalMooneyRivlin(C1=C1, C2=C2, K=K)
        elif model_key == "mesh-coarse":
            cloud = MooneyRivlinPointCloud.coarse()
            self.mat_model = MeshHyperelasticModel(cloud, K=K)
        elif model_key == "mesh-medium":
            cloud = MooneyRivlinPointCloud.medium()
            self.mat_model = MeshHyperelasticModel(cloud, K=K)
        elif model_key == "mesh-fine":
            cloud = MooneyRivlinPointCloud.fine()
            self.mat_model = MeshHyperelasticModel(cloud, K=K)
        elif model_key in ("flow-generated", "flow-generated-principal"):
            # "flow-generated": (I1, I2, W) mesh from generate_flow.save_ensemble.
            # "flow-generated-principal": W(lambda1, lambda3) mesh from the
            # principal-stretch database (generate_rubber_ensemble.py).
            self.mat_model = load_flow_mesh_model(config, K, principal=(model_key == "flow-generated-principal"))
        else:
            raise ValueError(f"Unknown hyper-model: {model_key!r}")

        print(f"[MPMSolver3DHyperelastic] model = {self.mat_model}")
        _info = getattr(self.mat_model, "mesh_info", None)
        if _info:
            print(f"[MPMSolver3DHyperelastic] mu0 = {_info['mu0_Pa']:.6g} Pa "
                  f"(file value {_info['mu0_file_value']:.6g}, units {_info['mu0_units']} from "
                  f"{_info['mu0_units_source']}), K = {_info['K_Pa']:.6g} Pa, K/mu0 = {_info['K_over_mu0']:.4g}, "
                  f"coords = {_info['coords']}, out_of_hull = {_info['out_of_hull']}"
                  + (f", triangulation = {_info['triangulation']}" if "triangulation" in _info else "")
                  + (f", blend = {_info['blend']}" if "blend" in _info else "")
                  + (f", small-strain check {_info['small_strain']['status']} (G/mu0 at "
                     f"g = 1e-3: {_info['small_strain']['shear_secant_over_mu0'][0]:.3g}"
                     + (f"; one-sided {_info['small_strain']['accuracy']}, max |ratio - 1| = "
                        f"{_info['small_strain']['max_one_sided_dev']:.3g}"
                        + ("" if _info["small_strain"].get("rest_offset_over_mu0") is None else
                           f", rest offset/mu0 = {_info['small_strain']['rest_offset_over_mu0']:.3g}")
                        + f", prestress/mu0 = {_info['small_strain']['prestress_over_mu0']:.3g}"
                        if "accuracy" in _info["small_strain"] else "") + ")"
                     if "small_strain" in _info else ""))

        self._initialize_domain(config)
        self.wave_speed = p_wave_speed(self.mat_model, K, config["density"])
        self._cfl_checked = False
        ratio = [float(np.diff(g).max()) / h for g, h in zip((self.Xg, self.Yg, self.Zg), self.spacing)]
        print(f"[MPMSolver3DHyperelastic] velocity-gradient = {self.velocity_gradient}, "
              f"grid-node-spacing = {self.grid_node_spacing} "
              f"({' x '.join(str(n) for n in self.num_grid_dimensions)} nodes, node spacing / h = "
              + ", ".join(f"{r:.6g}" for r in ratio) + f"), gimp-gradient = {self.gimp_gradient}")

    # ── Domain / particle initialisation ────────────────────────────────────

    def _initialize_domain(self, config: dict):
        h_x = float(config["grid-spacing"])
        h_y = float(config["grid-spacing"])
        h_z = float(config.get("grid-spacing-z", h_x))
        self.spacing = np.array([h_x, h_y, h_z], dtype=np.float64)

        bar_length = float(config["bar-length"])
        bar_width  = float(config["bar-width"])
        bar_depth  = float(config.get("bar-depth", bar_width))
        self.bar_length = bar_length
        self.bar_width  = bar_width
        self.bar_depth  = bar_depth

        # 3 cells of padding on each side; node spacing per "grid-node-spacing"
        mode = self.grid_node_spacing
        self.Xg = grid_axis_nodes(-3.0*h_x, bar_width  + 3.0*h_x, bar_width,  h_x, mode)
        self.Yg = grid_axis_nodes(-3.0*h_y, bar_length + 3.0*h_y, bar_length, h_y, mode)
        self.Zg = grid_axis_nodes(-3.0*h_z, bar_depth  + 3.0*h_z, bar_depth,  h_z, mode)
        n_g_x, n_g_y, n_g_z = len(self.Xg), len(self.Yg), len(self.Zg)
        self.num_grid_dimensions = (n_g_x, n_g_y, n_g_z)
        self.grid_orig = np.array([self.Xg[0], self.Yg[0], self.Zg[0]])

        n_px = max(1, round(2.0 * bar_width  / h_x))
        n_py = max(1, round(2.0 * bar_length / h_y))
        n_pz = max(1, round(2.0 * bar_depth  / h_z))
        self.num_particles = n_px * n_py * n_pz

        xp = np.linspace(0.0, h_x/2.0*n_px, n_px, endpoint=False) + h_x/4.0
        yp = np.linspace(0.0, h_y/2.0*n_py, n_py, endpoint=False) + h_y/4.0
        zp = np.linspace(0.0, h_z/2.0*n_pz, n_pz, endpoint=False) + h_z/4.0
        XX, YY, ZZ = np.meshgrid(xp, yp, zp, indexing='ij')
        self.pos  = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
        self.pos0 = np.copy(self.pos)
        del XX, YY, ZZ; gc.collect()

        self.V0   = h_x * h_y * h_z / 8.0
        self.mass = self.V0 * float(config["density"])

        self.vel          = np.zeros_like(self.pos)
        self.vel[:, 1]    = -float(config["v0"])

        N = self.num_particles
        self.F_prev = np.zeros((N, 3, 3), dtype=np.float64)
        self.F_prev[:, 0, 0] = 1.0
        self.F_prev[:, 1, 1] = 1.0
        self.F_prev[:, 2, 2] = 1.0
        self.F_curr = np.copy(self.F_prev)
        self.J_     = np.ones(N, dtype=np.float64)

        self.stress = np.zeros((N, 3, 3), dtype=np.float64)

        self.grid_m    = np.zeros((n_g_x, n_g_y, n_g_z),       dtype=np.float64)
        self.grid_v    = np.zeros((n_g_x, n_g_y, n_g_z, 3),    dtype=np.float64)
        self.grid_acc  = np.zeros_like(self.grid_v)
        self.grid_fint = np.zeros_like(self.grid_v)

        self.eye3 = np.eye(3, dtype=np.float64)
        self._constitutive()

    # ── Constitutive ─────────────────────────────────────────────────────────

    def _constitutive(self):
        """Compute Cauchy stress from current F using the hyperelastic model."""
        self.stress = self.mat_model.cauchy_stress_batch(self.F_curr)
        self.J_     = np.linalg.det(self.F_curr)

    # ── Grid operations (same physics as linear-elastic solver) ──────────────

    def _reset_grid(self):
        self.grid_m.fill(0.0)
        self.grid_v.fill(0.0)
        self.grid_fint.fill(0.0)
        self.grid_acc.fill(0.0)

    def _p2g(self, shape_data, particle_node_map):
        # Per-particle mass/V0 if present (set by locally refined drivers);
        # otherwise fall back to the scalar defaults.
        use_per_p = (hasattr(self, "mass_p") and self.mass_p is not None
                      and hasattr(self, "V0_p")  and self.V0_p  is not None)
        mass_scalar = self.mass
        V0_scalar   = self.V0
        for q in range(self.num_particles):
            idx  = particle_node_map[q]
            w, dw = shape_data[q]
            mass_q = self.mass_p[q] if use_per_p else mass_scalar
            V0_q   = self.V0_p[q]   if use_per_p else V0_scalar
            v_q  = V0_q * self.J_[q]
            self.grid_m[idx]    += mass_q * w
            self.grid_v[idx]    += mass_q * np.outer(w, self.vel[q])
            self.grid_fint[idx] += v_q    * (dw @ self.stress[q])

    def _grid_solve(self, dt: float):
        gm = self.grid_m[:, :, :, None]
        self.grid_acc = safe_divide(-self.grid_fint, gm)
        self.grid_v   = safe_divide( self.grid_v,    gm)
        self.grid_v  += self.grid_acc * dt

        grid_v_nc = np.copy(self.grid_v)

        # BCs: rigid wall (y=0), symmetry planes; nodes on or below each
        # plane per shape_funcs.plane_mask
        h_x, h_y, h_z = self.spacing
        mode = self.grid_node_spacing
        wall_mask = plane_mask(self.Yg, h_y, mode)
        if wall_mask.any():
            self.grid_v[:, wall_mask, :, 1] = macaulay(
                self.grid_v[:, wall_mask, :, 1])

        x_sym = plane_mask(self.Xg, h_x, mode)
        if x_sym.any():
            self.grid_v[x_sym, :, :, 0] = 0.0

        z_sym = plane_mask(self.Zg, h_z, mode)
        if z_sym.any():
            self.grid_v[:, :, z_sym, 2] = 0.0

        self.grid_acc += (self.grid_v - grid_v_nc) / dt

    def _g2p(self, shape_data, particle_node_map, dt: float):
        self.F_prev = np.copy(self.F_curr)
        # L = sum_I v_I (x) grad N_I (gv.T @ dw); dw.T @ gv is L^T (legacy)
        transposed = self.velocity_gradient == "legacy_transposed"
        for q in range(self.num_particles):
            idx   = particle_node_map[q]
            w, dw = shape_data[q]

            gv   = self.grid_v[idx]
            ga   = self.grid_acc[idx]
            if transposed:
                dF_q = dt * np.dot(dw.T, gv) + self.eye3
            else:
                dF_q = dt * np.dot(gv.T, dw) + self.eye3

            self.pos[q]    += dt * np.dot(w, gv)
            self.F_curr[q]  = dF_q @ self.F_prev[q]
            self.vel[q]    += dt * np.dot(w, ga)

        self._constitutive()

    # ── Time step ─────────────────────────────────────────────────────────────

    def _timestepping(self, config: dict, t: int):
        h_x, h_y, h_z = self.spacing
        node_map = gimp_preprocess_3d(self.pos, self.Xg, self.Yg, self.Zg,
                                      h_x, h_y, h_z)
        legacy_sign = self.gimp_gradient == "legacy_sign"
        shape_data = [
            gimp_3d_vectorized_from_indices(
                self.pos[p], node_map[p],
                self.Xg, self.Yg, self.Zg,
                h_x, h_y, h_z, legacy_sign=legacy_sign)
            for p in range(self.num_particles)
        ]
        dt = float(config["dt"])
        if not self._cfl_checked:
            self._cfl_checked = True
            warn_if_cfl_exceeded(dt, self.spacing, self.wave_speed, "MPMSolver3DHyperelastic")
        self._reset_grid()
        self._p2g(shape_data, node_map)
        self._grid_solve(dt)
        self._g2p(shape_data, node_map, dt)

    # ── VTK output ────────────────────────────────────────────────────────────

    def _output_vtk(self, config: dict, t_step: int):
        var_names = config.get("out-var-names", ["vel", "pres", "J"])
        fname = (config["out-directory"] + config["out-vtk-format"]).format(t_step)
        N = self.num_particles

        with open(fname, "w", encoding="utf-8") as f:
            f.write("# vtk DataFile Version 2.0\nHyperelastic MPM\nASCII\n"
                    "DATASET UNSTRUCTURED_GRID\n")
            f.write(f"POINTS {N} float\n")
            for p in range(N):
                f.write(f"{self.pos[p,0]}\t{self.pos[p,1]}\t{self.pos[p,2]}\n")
            f.write(f"CELLS {N} {N*2}\n")
            for p in range(N):
                f.write(f"1\t{p}\n")
            f.write(f"CELL_TYPES {N}\n" + "1\n" * N)
            f.write(f"POINT_DATA {N}\n")

            if any(k in var_names for k in ("velocity", "vel")):
                f.write("VECTORS velocity float\n")
                for p in range(N):
                    f.write(f"{self.vel[p,0]}\t{self.vel[p,1]}\t{self.vel[p,2]}\n")

            if any(k in var_names for k in ("pressure", "pres")):
                pres = np.einsum('nij,ij->n', self.stress, self.eye3/3.0)
                f.write("SCALARS pressure float\nLOOKUP_TABLE default\n")
                for p in range(N):
                    f.write(f"{pres[p]}\n")

            if any(k in var_names for k in ("volume-change", "J")):
                f.write("SCALARS volume_change float\nLOOKUP_TABLE default\n")
                for p in range(N):
                    f.write(f"{self.J_[p]}\n")

            # Full Cauchy stress components — opt-in via var_names
            _stress_components = [
                ("sigma_xx", 0, 0),
                ("sigma_yy", 1, 1),
                ("sigma_zz", 2, 2),
                ("tau_xy",   0, 1),
                ("tau_xz",   0, 2),
                ("tau_yz",   1, 2),
            ]
            for name, i, j in _stress_components:
                if name in var_names:
                    f.write(f"SCALARS {name} float\nLOOKUP_TABLE default\n")
                    for p in range(N):
                        f.write(f"{self.stress[p, i, j]}\n")

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def state_is_finite(self) -> bool:
        return bool(
            np.isfinite(self.pos).all()    and
            np.isfinite(self.vel).all()    and
            np.isfinite(self.F_curr).all() and
            np.isfinite(self.J_).all()     and
            np.isfinite(self.stress).all()
        )

    def impact_displacement_stats(self) -> dict:
        y_disp = self.pos[:, 1] - self.pos0[:, 1]
        return dict(
            y_disp_min  = float(np.min(y_disp)),
            y_disp_mean = float(np.mean(y_disp)),
            y_min       = float(np.min(self.pos[:, 1])),
            y_mean      = float(np.mean(self.pos[:, 1])),
        )

    # ── Main run loop ─────────────────────────────────────────────────────────

    def run(self, config: dict, clc: bool = False):
        t_steps   = int(config["num-timesteps"])
        out_intv  = int(config["out-interval"])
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
                print(f"  [WARN] Non-finite state at step {t} — aborting.")
                break
            if write_out and t % out_intv == 0:
                stats = self.impact_displacement_stats()
                print(f"  step {t:>4d}  y_min={stats['y_min']:.5f} m  "
                      f"J_min={self.J_.min():.4f}  J_max={self.J_.max():.4f}")
                self._output_vtk(config, t)
