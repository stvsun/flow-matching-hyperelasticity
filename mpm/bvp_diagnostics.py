"""Diagnostics shared by the rubber BVP drivers: strain energy, energy
balance, hull-exit statistics and the deviatoric-under-dilatation check."""
from __future__ import annotations

import numpy as np


def _as_np(x):
    """numpy array of a solver attribute (numpy, or a torch tensor on any device)."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def particle_reference_volumes(solver):
    """(N,) reference volumes per particle, from whichever attribute the
    solver carries (per-particle V0_p, per-particle mass / density, or a
    scalar volume)."""
    n = int(_as_np(solver.pos).shape[0])
    V0p = getattr(solver, "V0_p", None)
    if V0p is not None:
        return _as_np(V0p).astype(np.float64).reshape(-1)[:n]
    rho = float(getattr(solver, "density", 0.0) or 0.0)
    mass_p = getattr(solver, "mass_p", None)
    if mass_p is not None and rho > 0:
        return _as_np(mass_p).astype(np.float64).reshape(-1)[:n] / rho
    for name in ("V0", "volume", "vol_p", "particle_volume"):
        v = getattr(solver, name, None)
        if v is not None:
            v = np.asarray(v, dtype=np.float64)
            return np.full(n, float(v)) if v.ndim == 0 else v.reshape(-1)[:n]
    m = getattr(solver, "mass_scalar", None) or getattr(solver, "mass", None)
    if m is not None and rho > 0 and np.ndim(m) == 0:
        return np.full(n, float(m) / rho)
    return None


def strain_energy_total(solver):
    """Total strain energy [J] = sum_p V0_p * U(F_p), or None if the material
    model does not expose strain_energy_batch."""
    mm = getattr(solver, "mat_model", None)
    if mm is None or not hasattr(mm, "strain_energy_batch"):
        return None
    V0 = particle_reference_volumes(solver)
    if V0 is None:
        return None
    F = _as_np(solver.F_curr)
    u = np.asarray(mm.strain_energy_batch(F), dtype=np.float64)
    return float(np.sum(V0 * u))


def strain_energy_total_and_hull(solver):
    """(U, outside_fraction): strain_energy_total(solver) and the fraction of
    particles whose energy query fell outside the constitutive-mesh hull
    (None when the model keeps no hull counters). Out of the hull the
    'extrapolate' continuation is energy-consistent only along rays through
    the undeformed state (mesh_output.ConstitutiveMeshModel), so an energy
    residual is only as good as this fraction is small. Makes the same mesh
    queries as strain_energy_total."""
    cmm = getattr(getattr(solver, "mat_model", None), "cmm", None)
    n0 = ((int(cmm.n_queries), int(cmm.n_outside))
          if cmm is not None and hasattr(cmm, "n_queries") and hasattr(cmm, "n_outside") else None)
    U = strain_energy_total(solver)
    if U is None or n0 is None:
        return U, None
    dq = int(cmm.n_queries) - n0[0]
    return U, (float(int(cmm.n_outside) - n0[1]) / dq if dq > 0 else None)


def energy_hull_summary(outside_fractions, U=None):
    """meta.json entries for the out-of-hull fraction of the energy
    evaluations: its maximum over the logged frames and its value at the
    frame of peak strain energy."""
    fr = [f for f in outside_fractions if f is not None]
    if not fr:
        return {}
    out = {"energy_outside_fraction_max": float(max(fr))}
    if U is not None and len(U) == len(outside_fractions) and all(u is not None for u in U):
        k = int(np.argmax(np.asarray(U, dtype=np.float64)))
        if outside_fractions[k] is not None:
            out["energy_outside_fraction_at_peak_U"] = float(outside_fractions[k])
    return out


def hull_stats(solver):
    cmm = getattr(getattr(solver, "mat_model", None), "cmm", None)
    return dict(cmm.hull_stats) if cmm is not None and hasattr(cmm, "hull_stats") else None


def adapter_config(solver):
    """Material-model settings for meta.json: adapter kinematics, blend, mesh
    coordinates, out-of-hull policy, K, mu0 (Pa when loaded by the MPM loader),
    K/mu0 and the loader's provenance record (mesh_info: units source etc.)."""
    mm = getattr(solver, "mat_model", None)
    cmm = getattr(mm, "cmm", None)
    K, mu0 = getattr(mm, "K", None), getattr(mm, "mu0", None)
    info = getattr(mm, "mesh_info", None)
    return {"class": type(mm).__name__ if mm is not None else None,
            "isochoric": getattr(mm, "isochoric", None),
            "degenerate_tol": getattr(mm, "degenerate_tol", None),
            "blend": getattr(mm, "blend", None),
            "coords": getattr(mm, "coords", getattr(cmm, "coords", None)),
            "out_of_hull": getattr(cmm, "out_of_hull", None),
            "K": K, "mu0": mu0, "mu0_Pa": (info or {}).get("mu0_Pa", mu0),
            "K_over_mu0": (float(K) / float(mu0)) if (K is not None and mu0) else None,
            "mu0_units_source": (info or {}).get("mu0_units_source"),
            "mesh_info": dict(info) if info else None}


def deviatoric_dilatation_check(mat_model, F, mu0=None, near_tol=0.01):
    """
    For a batch of deformation gradients: (a) the largest difference between
    J * dev sigma(F) and dev sigma(F_bar) with F_bar = J^-1/3 F, normalised by
    mu0 — zero for a model in the decoupled form sigma = J^-1 dev[...](F_bar)
    + K(J-1) I, i.e. an isochoric-consistent adapter — and (b) the
    largest in-plane stress difference between two principal directions whose
    stretches are within `near_tol` of each other (zero at an exactly
    degenerate pair of an isotropic model; for a near-degenerate pair an
    isotropic model keeps its physical difference, about 2 mu |ln l_a - ln l_b|
    <= 2 mu near_tol at small strain, which the default blend='triple'
    preserves). Both are reported as max over particles and as RMS.
    """
    F = np.asarray(F, dtype=np.float64)
    J = np.linalg.det(F)
    Fbar = F * (J ** (-1.0 / 3.0))[:, None, None]
    s = np.asarray(mat_model.cauchy_stress_batch(F))
    sb = np.asarray(mat_model.cauchy_stress_batch(Fbar))
    dev = lambda a: a - np.trace(a, axis1=1, axis2=2)[:, None, None] / 3.0 * np.eye(3)[None]
    dd = np.linalg.norm(J[:, None, None] * dev(s) - dev(sb), axis=(1, 2))
    mu = float(mu0 if mu0 is not None else getattr(mat_model, "mu0", 1.0) or 1.0)
    # in-plane anisotropy for near-degenerate stretch pairs
    B = np.einsum("nik,njk->nij", F, F)
    ev, R = np.linalg.eigh(B)
    lam = np.sqrt(np.maximum(ev, 1e-12))
    sig_p = np.einsum("nji,njk,nki->ni", R, s, R)          # principal-basis diagonal of sigma
    aniso = np.zeros(F.shape[0])
    for a, b in ((0, 1), (1, 2)):
        close = np.abs(lam[:, a] - lam[:, b]) <= near_tol * np.maximum(lam[:, a], 1e-12)
        aniso[close] = np.maximum(aniso[close], np.abs(sig_p[close, a] - sig_p[close, b]))
    return {"dev_dilatation_max_over_mu": float(dd.max() / mu), "dev_dilatation_rms_over_mu": float(np.sqrt(np.mean(dd ** 2)) / mu),
            "inplane_anisotropy_max_over_mu": float(aniso.max() / mu), "n_near_degenerate": int(np.sum(aniso > 0)),
            "J_min": float(J.min()), "J_max": float(J.max())}


def energy_residual(KE, U):
    """Relative residual of the total mechanical energy vs its initial value."""
    KE = np.asarray(KE, dtype=np.float64); U = np.asarray(U, dtype=np.float64)
    E0 = KE[0] + U[0]
    return (KE + U - E0) / max(abs(E0), 1e-30)


# ---------------------------------------------------------------------------
# Material options shared by the rubber BVP drivers
# ---------------------------------------------------------------------------
def add_material_args(p):
    """CLI options that select how the flow-generated mesh is read and used
    (MPMSolver3DHyperelastic config keys). Defaults are the fixed behaviour;
    the legacy values reproduce the pre-2026-09-25 runs (all of
    --mu0_units legacy_numeral_as_Pa --mesh_coords file --hyper_blend sequential
    --out_of_hull nearest --allow_unphysical_K_ratio --mesh_triangulation delaunay
    together; the default --small_strain_check warn only records and prints,
    add --small_strain_check off to skip it, or --small_strain_status symmetric
    for the pre-2026-09-25 status of the check)."""
    p.add_argument("--mu0_units", choices=("Pa", "MPa", "legacy_numeral_as_Pa"), default=None,
                   help="Units of the mesh's mu0 when the file does not record them (schema v1). "
                        "Default: use the file's 'mu0_units' and refuse a file without it. The "
                        "schema-v1 flow ensembles store MPa numerals: pass MPa. A value that "
                        "contradicts the units a schema-v2 file records is refused. "
                        "legacy_numeral_as_Pa reproduces the old unit bug.")
    p.add_argument("--mesh_coords", choices=("log_stretch", "file"), default="log_stretch",
                   help="Query a principal mesh in log stretches (default; stretch meshes are "
                        "re-expressed at load) or in the file's coordinates (legacy).")
    p.add_argument("--hyper_blend", choices=("triple", "triple_average", "sequential"), default="triple",
                   help="Degenerate principal-pair blend: symmetric three-pair leak removal with "
                        "mirror queries (default; keeps the small-strain shear modulus), the "
                        "three-pair stress average (zero shear modulus at F = I), or the legacy "
                        "sequential pairwise blend.")
    p.add_argument("--out_of_hull", choices=("extrapolate", "nearest"), default="extrapolate",
                   help="Queries outside the mesh: monotone continuation (default) or the legacy "
                        "nearest-vertex freeze.")
    p.add_argument("--allow_unphysical_K_ratio", action="store_true",
                   help="Run even if K/mu0 is outside [5, 1e5] (needed for legacy_numeral_as_Pa).")
    p.add_argument("--small_strain_check", choices=("warn", "raise", "off"), default="warn",
                   help="Secant shear / uniaxial moduli of the loaded material at strains 1e-3, "
                        "1e-2, 5e-2 (recorded in meta.json 'material'): warn (default) or raise "
                        "when one is <= 0 or outside [0.5, 2] mu0; off = legacy, no check.")
    p.add_argument("--small_strain_status", choices=("one_sided", "symmetric"), default="one_sided",
                   help="What the small-strain status judges: one_sided (default: the symmetric "
                        "secants and each side, shear +/-g and uniaxial tension / compression, "
                        "against the neo-Hookean response) or symmetric (legacy: the symmetric "
                        "secants only).")
    p.add_argument("--small_strain_accuracy_tol", type=float, default=0.25,
                   help="max |one-sided ratio - 1| above which the small-strain response is "
                        "flagged 'inaccurate' (warning only, never raises; default 0.25).")
    p.add_argument("--mesh_triangulation", choices=("grid_bs", "delaunay"), default=None,
                   help="Triangulation of the mesh vertices: grid_bs (every tensor-grid cell "
                        "split along its top-left/bottom-right diagonal, independent of platform "
                        "and round-off) or delaunay (legacy: qhull picks the diagonals of the "
                        "cocircular cells from round-off). Default: the process default of "
                        "grid_triangulation, i.e. grid_bs unless the environment variable "
                        "FLOW_MESH_TRIANGULATION names another rule (recorded in meta.json).")
    return p


def material_options(args):
    """MPMSolver3DHyperelastic config entries for the options of add_material_args."""
    return {"flow-mesh-mu0-units": getattr(args, "mu0_units", None),
            "hyper-mesh-coords": getattr(args, "mesh_coords", "log_stretch"),
            "hyper-blend": getattr(args, "hyper_blend", "triple"),
            "hyper-out-of-hull": getattr(args, "out_of_hull", "extrapolate"),
            "hyper-allow-unphysical-K-ratio": bool(getattr(args, "allow_unphysical_K_ratio", False)),
            "hyper-small-strain-check": getattr(args, "small_strain_check", "warn"),
            "hyper-small-strain-status": getattr(args, "small_strain_status", "one_sided"),
            "hyper-small-strain-accuracy-tol": float(getattr(args, "small_strain_accuracy_tol", 0.25)),
            # None = grid_triangulation's process default (grid_bs, or
            # $FLOW_MESH_TRIANGULATION); the loader records the rule it used
            "hyper-mesh-triangulation": getattr(args, "mesh_triangulation", None)}


# ---------------------------------------------------------------------------
# Solver kinematics options shared by the rubber BVP drivers
# ---------------------------------------------------------------------------
VELOCITY_GRADIENT_MODES = ("L", "legacy_transposed")
GRID_NODE_SPACING_MODES = ("exact", "legacy_linspace")
GIMP_GRADIENT_MODES = ("piecewise", "legacy_sign")


def add_kinematics_args(p):
    """CLI options for the solver's kinematics (MPMSolver3DHyperelastic config
    keys "velocity-gradient", "grid-node-spacing" and "gimp-gradient"). The
    defaults are the corrected behaviour; the legacy values reproduce the
    earlier runs (all together with the material options of add_material_args)."""
    p.add_argument("--velocity_gradient", choices=VELOCITY_GRADIENT_MODES, default="L",
                   help="Velocity gradient in the F update: L = sum_I v_I (x) grad N_I (default) or "
                        "legacy_transposed (its transpose, as in the runs before the 2026-10 audit).")
    p.add_argument("--grid_node_spacing", choices=GRID_NODE_SPACING_MODES, default=None,
                   help="Background-grid nodes of the solver's box: exact (spacing h) or "
                        "legacy_linspace (np.linspace over the padded box, spacing != h when the box "
                        "side is not a multiple of h; the earlier runs). Default: exact, except "
                        "legacy_linspace with --grid_nodes legacy where a driver has that option.")
    p.add_argument("--gimp_gradient", choices=GIMP_GRADIENT_MODES, default="piecewise",
                   help="GIMP shape-function gradient: piecewise (default; the kernel region containing "
                        "|x_p - x_I|, strict comparisons) or legacy_sign (sign()-based region selection, "
                        "as in the runs before the 2026-10 audit: dN/dx = -1.5/h instead of -1/h at the "
                        "kernel's branch points, where the particles start).")
    return p


def kinematics_options(args):
    """MPMSolver3DHyperelastic config entries for the options of
    add_kinematics_args. An unset --grid_node_spacing resolves to
    'legacy_linspace' when the driver's --grid_nodes is 'legacy' (that mode is
    the solver's own box grid of the earlier runs) and to 'exact' otherwise."""
    spacing = getattr(args, "grid_node_spacing", None)
    if spacing is None:
        spacing = "legacy_linspace" if getattr(args, "grid_nodes", None) == "legacy" else "exact"
    return {"velocity-gradient": getattr(args, "velocity_gradient", None) or "L",
            "grid-node-spacing": spacing,
            "gimp-gradient": getattr(args, "gimp_gradient", None) or "piecewise"}


def kinematics_record(config):
    """meta.json block of the kinematics options a run was configured with."""
    return {"velocity_gradient": config.get("velocity-gradient"),
            "grid_node_spacing": config.get("grid-node-spacing"),
            "gimp_gradient": config.get("gimp-gradient")}


def material_record(solver):
    """meta.json block: mu0 (Pa), K, K/mu0, coordinates, blend, out-of-hull
    policy, where the mu0 units came from and the mesh triangulation (rule,
    diagnostics, whether the file's faces are the triangles used). "small_strain"
    is the loader's small_strain_moduli record as is: the symmetric secants
    (shear_secant_over_mu0, uniaxial_secant_over_3mu0, min_over_mu0, band), the
    one-sided ratios to the neo-Hookean response ("one_sided": shear_pos /
    shear_neg / uniaxial_tension / uniaxial_compression per amplitude),
    max_one_sided_dev, prestress_over_mu0 (0 for the isotropic 'triple' blend),
    rest_offset_over_mu0 (the surface's stress offset at rest), status (status_basis; status_symmetric
    = the legacy status), accuracy and accuracy_tol; None when the check was off."""
    cfg = adapter_config(solver)
    info = cfg.get("mesh_info") or {}
    return {"mu0_Pa": cfg.get("mu0_Pa"), "K_Pa": cfg.get("K"), "K_over_mu0": cfg.get("K_over_mu0"),
            "coords": cfg.get("coords"), "blend": cfg.get("blend"), "out_of_hull": cfg.get("out_of_hull"),
            "isochoric": cfg.get("isochoric"), "degenerate_tol": cfg.get("degenerate_tol"),
            "mu0_file_value": info.get("mu0_file_value"), "mu0_units": info.get("mu0_units"),
            "mu0_units_source": info.get("mu0_units_source"), "coords_file": info.get("coords_file"),
            "mesh_schema_version": info.get("schema_version"),
            "small_strain": info.get("small_strain"),
            "triangulation": info.get("triangulation"),
            "triangulation_info": info.get("triangulation_info"),
            "faces_match_triangulation": info.get("faces_match_triangulation")}


def hertz_reference(mu0_Pa, K_Pa, radius, v0, density):
    """Hertz impact of an elastic sphere on a rigid flat (Johnson 1985 eqs.
    3.42, 11.21; Hunter 1957 contact time), with the small-strain moduli of
    the material actually simulated: E = 9 K mu/(3 K + mu), nu = (3 K - 2 mu)/
    (2 (3 K + mu)), E* = E/(1 - nu^2) (rigid wall). Everything in SI: mu0 must
    be in Pa (the loader's mu0_Pa). Also returns the incompressible limit
    E* = 4 mu, the value behind the documented reference (E* = 1.236 MPa for
    mu = 0.309 MPa)."""
    mu, K, R = float(mu0_Pa), float(K_Pa), float(radius)
    E = 9.0 * K * mu / (3.0 * K + mu)
    nu = (3.0 * K - 2.0 * mu) / (2.0 * (3.0 * K + mu))
    m = density * 4.0 / 3.0 * np.pi * R ** 3

    def _impact(E_star):
        d = (15.0 * m * v0 ** 2 / (16.0 * E_star * np.sqrt(R))) ** 0.4
        return {"E_star_Pa": float(E_star), "delta_max_m": float(d), "delta_over_R": float(d / R),
                "F_max_N": float(4.0 / 3.0 * E_star * np.sqrt(R) * d ** 1.5),
                "T_contact_s": float(2.943 * d / v0)}

    out = {"mu0_Pa": mu, "K_Pa": K, "E_Pa": float(E), "nu": float(nu), "mass_kg": float(m),
           "compressible": _impact(E / (1.0 - nu ** 2)), "incompressible": _impact(4.0 * mu),
           "note": "Hertz is formally invalid for delta/R > ~0.1 (Tatara 1989 stiffening 1.5-2x "
                   "at delta/R ~ 0.5); order-of-magnitude reference only."}
    return out
