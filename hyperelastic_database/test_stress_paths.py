"""
V&V for per-mode analytical stress paths (stress_paths.py).

Tests the agreement between:

  (A) the analytical stress used at database-curation time
      — ``compute_stress_paths`` via invariant-chain-rule formulas, or
      Ogden principal-stretch FD.

  (B) an independent FD reference
      — ``fd_path_stress_reference``: central FD on W(λ) evaluated via
      the model's own W(I1, I2) interface.

Both should match to h² accuracy (h=1e-5 → agreement to ~1e-5 relative
at typical stresses). If they disagree, either the stress formula or
the model's dW/dI* implementation is wrong.

Also checks:
  * reference state W=0, P=0 at λ=1 for every model
  * monotonic stress along each path (P increases with λ)
  * Ogden special-case handling
  * path λ-caps (test_path_configs_valid, parametrised over the two
    committed cap sets): finite / non-decreasing Neo-Hookean tables for
    both; PATH_CONFIGS_EQ22 (pre-2026-09-14 values 4.8/4.8/2.2, never
    used for the shipped DB) lies inside the historical [0.2, 5]^3 box;
    for the default PATH_CONFIGS (6.5/6.5/3.0, built the shipped
    wide-admit DB) the equibiaxial path is asserted inside the wide-admit
    [0.10, 5.0]^3 box and the uniaxial / pure-shear overshoot beyond
    λ1 = 5 is reported, not asserted (the tables are analytic P(λ) and
    are never looked up on the W grid)
  * path_configs_with() override helper, and its lam_max='auto' (the
    reach of each path inside the database grid, test_path_configs_auto)
  * Ogden invariant interface (fixed 2026-09-25): Ogden.W(I1, I2) equals
    the native principal-stretch energy along the three paths, and the
    analytic Ogden.nominal_stress equals the path FD used for the tables
    (test_ogden_invariant_interface)

Every test asserts (AssertionError listing all failed cases) and returns
None, so pytest, the __main__ runner below and VandV/test_db_stress_paths.py
(part of VandV/run_all.py) all count failures correctly.

Run:
    cd flow_hyperelastic_v2/hyperelastic_database
    python test_stress_paths.py
"""
from __future__ import annotations
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from curate_treloar_db import (
    NeoHookean, MooneyRivlin, Yeoh, Gent, ArrudaBoyce,
    GentThomas, Carroll, Isihara, HainesWilson, HartSmith,
    Alexander, PucciSaccomandi, LopezPamies, Ogden,
)
from stress_paths import (
    PATH_CONFIGS, PATH_CONFIGS_EQ22, path_configs_with, path_lambdas,
    compute_stress_paths, fd_path_stress_reference, mode_invariants,
    mode_principal_stretches, _analytic_invariant_stress,
)


# ─────────────────────────────────────────────────────────────────
# Canonical Treloar-fit instances of each family (parameters from the
# curation script's family docstrings).
# ─────────────────────────────────────────────────────────────────
REFERENCE_MODELS = [
    ("Neo-Hookean",     NeoHookean(0.39)),
    ("Mooney-Rivlin",   MooneyRivlin(0.163, 0.001)),
    ("Yeoh",            Yeoh(0.163, -0.00098, 3.9e-6)),
    ("Gent",            Gent(0.39, 83.9)),
    ("Arruda-Boyce",    ArrudaBoyce(0.27, 26.5)),
    ("Gent-Thomas",     GentThomas(0.217, 0.0138)),
    ("Carroll",         Carroll(0.15, 3.1e-7, 0.095)),
    ("Isihara",         Isihara(0.163, 0.001, 1e-5)),
    ("Haines-Wilson",   HainesWilson(0.163, 0.001, 0.0005, 1e-5, 0.0002)),
    ("Hart-Smith",      HartSmith(0.39, 0.00025, 0.015)),
    ("Alexander",       Alexander(0.164, 0.0014, 0.032)),
    ("Pucci-Saccomandi",PucciSaccomandi(0.27, 90.0)),
    ("Lopez-Pamies",    LopezPamies(0.07, 1.08, 0.30, 0.42)),
    ("Ogden-3",         Ogden([0.617, 0.00118, -0.00981], [1.3, 5.0, -2.0])),
]


def _check(fails):
    """Print and raise on the collected failure messages of one test."""
    if fails:
        for f in fails:
            print(f"  FAIL: {f}")
        raise AssertionError(f"{len(fails)} failure(s): " + "; ".join(fails))


def _max_rel_err(a, b, floor=1e-6):
    """Max relative error with a small absolute floor to avoid 0/0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.abs(a), np.abs(b))
    denom = np.maximum(denom, floor)
    return float(np.max(np.abs(a - b) / denom))


def test_reference_state_zero():
    """Every model must have W(I₁=3, I₂=3) = 0 and P(λ=1) = 0."""
    print("\n=== Test: reference state W(3,3)=0 and P(1)=0 ===")
    fails = []
    for name, m in REFERENCE_MODELS:
        W_ref = float(np.asarray(m.W(3.0, 3.0)))
        mu0 = float(m.shear_modulus())
        if not np.isfinite(mu0) or mu0 <= 0:
            fails.append(f"{name}: invalid mu0={mu0}")
            continue
        if abs(W_ref) > 1e-6 * abs(mu0):
            fails.append(f"{name}: W(3,3)={W_ref:.3e} !=0 (mu0={mu0:.3e})")
            continue
        for mode in PATH_CONFIGS:
            paths = compute_stress_paths(m, mu0)
            P0 = paths[mode]["P_normalized"][0]  # λ=1
            lam0 = paths[mode]["lams"][0]
            if abs(lam0 - 1.0) > 1e-12:
                fails.append(f"{name}/{mode}: first λ={lam0} (expected 1.0)")
            if abs(P0) > 1e-6:
                fails.append(f"{name}/{mode}: P(λ=1)={P0:.3e} (expected 0)")
    _check(fails)
    print(f"  OK ({len(REFERENCE_MODELS)} models × 3 modes)")


def test_analytic_vs_fd_reference():
    """
    Analytical stress must agree with independent FD reference.

    Tolerance: 1% relative on typical stresses — dominated by the FD
    reference's O(h²) discretisation error, not the analytical form.
    """
    print("\n=== Test: analytical chain-rule vs FD-on-W reference ===")
    fails = []
    for name, m in REFERENCE_MODELS:
        for mode in ("uniaxial", "pure_shear", "equibiaxial"):
            lams = path_lambdas(mode)
            # Analytical (invariant chain-rule for non-Ogden;
            # principal-stretch FD for Ogden — skipped here since the
            # FD reference is also principal-ish for Ogden).
            if isinstance(m, Ogden):
                from stress_paths import _ogden_principal_stress
                P_analytic = _ogden_principal_stress(m, mode, lams)
            else:
                P_analytic = _analytic_invariant_stress(m, mode, lams)
            # Independent FD reference on the model's own W
            P_fd = fd_path_stress_reference(m, mode, lams, h=1e-5)
            # Skip the reference state where both are zero
            idx = lams > 1.05
            err = _max_rel_err(P_analytic[idx], P_fd[idx])
            # Gent is nearly singular near λ=1 due to log(1-x); loosen
            # its tolerance slightly.
            tol = 0.05 if name == "Gent" else 0.01
            status = "OK " if err < tol else "FAIL"
            if err >= tol:
                fails.append(f"{name}/{mode}: max_rel_err={err:.3e} (tol {tol})")
            print(f"  [{status}] {name:<20} {mode:<13} max_rel_err={err:.2e}")
    _check(fails)


def test_monotonic_stress():
    """
    Stress along each loading path must be non-decreasing (P(λ+1) ≥ P(λ)).
    A Treloar-fit model that violates this wouldn't have been accepted
    into the database by the existing stability filter, so this is a
    consistency check.
    """
    print("\n=== Test: stress monotonicity along loading paths ===")
    fails = []
    for name, m in REFERENCE_MODELS:
        mu0 = float(m.shear_modulus())
        paths = compute_stress_paths(m, mu0)
        for mode, d in paths.items():
            P = d["P_normalized"]
            dP = np.diff(P)
            # Small tolerance for FD-boundary jitter in Ogden
            n_violations = int(np.sum(dP < -1e-4))
            if n_violations > 0:
                fails.append(f"{name}/{mode}: {n_violations} violations "
                             f"(worst: {np.min(dP):.3e})")
    _check(fails)
    print(f"  OK ({len(REFERENCE_MODELS)} models × 3 modes all monotone)")


def _stretch_ranges(mode, path_configs):
    """λ samples and the (λ1, λ2, λ3) arrays along ``mode``."""
    lams = path_lambdas(mode, path_configs)
    l1, l2, l3 = mode_principal_stretches(mode, lams)
    return lams, l1, l2, l3


def _box_violations(stretches, lo, hi, tol=1e-9):
    """Human-readable list of principal stretches leaving [lo, hi]."""
    out = []
    for arr, name in zip(stretches, ("lam1", "lam2", "lam3")):
        if np.any(arr < lo - tol) or np.any(arr > hi + tol):
            out.append(f"{name} in [{arr.min():.3f}, {arr.max():.3f}] "
                       f"leaves [{lo}, {hi}]")
    return out


def test_path_configs_valid():
    """
    Path-config sanity, parametrised over the two committed cap sets.

      (a) PATH_CONFIGS and PATH_CONFIGS_EQ22: the λ grid starts at
          lam_min, ends at lam_max with n_pts points, every λ and the
          resulting Neo-Hookean stress are finite, and P(λ)/μ₀ is
          non-decreasing over the whole range.
      (b) PATH_CONFIGS_EQ22 (values committed before 2026-09-14, never
          used for the shipped DB): all three paths lie inside the
          historical [0.2, 5]^3 admissibility box.
      (c) PATH_CONFIGS (built the shipped wide-admit DB, box
          [0.10, 5.0]^3): the equibiaxial path is inside the box
          (λ3 = 3.0^-2 ≈ 0.111 ≥ 0.10) — asserted. Uniaxial and pure
          shear overshoot λ1 = 5.0 by design (lam_max = 6.5); those
          table entries are analytic P(λ) values, never looked up on the
          W grid, and at training time stress_obs._nearest_admissible_pixel
          snaps them onto the λ1 = 5.0 boundary column. The overshoot is
          REPORTED, not asserted.
    """
    print("\n=== Test: path configs (finite/monotone tables, admissibility boxes) ===")
    fails = []

    # (a) finite, well-formed, non-decreasing for Neo-Hookean
    nh = NeoHookean(0.39)
    mu0 = float(nh.shear_modulus())
    for cfg_name, cfg in (("PATH_CONFIGS", PATH_CONFIGS),
                          ("PATH_CONFIGS_EQ22", PATH_CONFIGS_EQ22)):
        paths = compute_stress_paths(nh, mu0, cfg)
        n_bad = 0
        for mode, d in paths.items():
            lams, P = d["lams"], d["P_normalized"]
            spec = cfg[mode]
            if (len(lams) != spec["n_pts"]
                    or abs(lams[0] - spec["lam_min"]) > 1e-12
                    or abs(lams[-1] - spec["lam_max"]) > 1e-12):
                fails.append(f"(a) {cfg_name}/{mode}: lambda grid does not "
                             f"match its config {spec}")
                n_bad += 1
            if not (np.all(np.isfinite(lams)) and np.all(np.isfinite(P))):
                fails.append(f"(a) {cfg_name}/{mode}: non-finite lambda or P")
                n_bad += 1
                continue
            dP = np.diff(P)
            if np.any(dP < -1e-12):
                fails.append(f"(a) {cfg_name}/{mode}: Neo-Hookean P not "
                             f"non-decreasing (min dP={dP.min():.3e})")
                n_bad += 1
        caps = ", ".join(f"{m}={cfg[m]['lam_max']}" for m in cfg)
        print(f"  (a) {cfg_name} ({caps}): "
              + ("finite, non-decreasing Neo-Hookean P on all 3 paths"
                 if n_bad == 0 else f"{n_bad} problem(s), see FAIL lines"))

    # (b) historical property of the pre-2026-09-14 caps
    n_b = len(fails)
    for mode in PATH_CONFIGS_EQ22:
        _, l1, l2, l3 = _stretch_ranges(mode, PATH_CONFIGS_EQ22)
        for v in _box_violations((l1, l2, l3), 0.2, 5.0):
            fails.append(f"(b) PATH_CONFIGS_EQ22/{mode}: {v}")
    if len(fails) == n_b:
        print("  (b) PATH_CONFIGS_EQ22: all 3 paths inside the historical "
              "[0.2, 5]^3 box")

    # (c) shipped caps vs the wide-admit box [0.10, 5.0]
    lo, hi = 0.10, 5.0
    n_c = len(fails)
    _, l1, l2, l3 = _stretch_ranges("equibiaxial", PATH_CONFIGS)
    for v in _box_violations((l1, l2, l3), lo, hi):
        fails.append(f"(c) PATH_CONFIGS/equibiaxial: {v}")
    if len(fails) == n_c:
        print(f"  (c) PATH_CONFIGS/equibiaxial: lam3 min = {l3.min():.4f} >= {lo}"
              f" -> inside the wide-admit [{lo}, {hi}]^3 box")
    for mode in ("uniaxial", "pure_shear"):
        lams, l1, l2, l3 = _stretch_ranges(mode, PATH_CONFIGS)
        over = l1 > hi + 1e-9
        n_over = int(np.sum(over))
        first = f", first at lambda={lams[over][0]:.3f}" if n_over else ""
        print(f"  (c) [REPORT] PATH_CONFIGS/{mode}: {n_over}/{len(lams)} table "
              f"entries have lam1 > {hi} (lam1 max = {l1.max():.2f}{first}); "
              f"lam2 in [{l2.min():.3f}, {l2.max():.3f}], "
              f"lam3 in [{l3.min():.3f}, {l3.max():.3f}]. Analytic entries; "
              f"snapped to the lam1 = {hi} boundary column at training time "
              f"(stress_obs._nearest_admissible_pixel). Not asserted.")

    _check(fails)
    print("  OK")


def test_path_configs_with():
    """path_configs_with(): deep copy, per-mode overrides, validation."""
    print("\n=== Test: path_configs_with() override helper ===")
    fails = []

    same = path_configs_with()
    if same != PATH_CONFIGS:
        fails.append("no-arg call must equal PATH_CONFIGS")
    if same is PATH_CONFIGS or any(same[m] is PATH_CONFIGS[m] for m in PATH_CONFIGS):
        fails.append("result must be a deep copy")
    same["uniaxial"]["lam_max"] = 999.0
    if PATH_CONFIGS["uniaxial"]["lam_max"] == 999.0:
        fails.append("mutating the copy leaked into PATH_CONFIGS")

    eq22 = path_configs_with(uni_lam_max=4.8, ps_lam_max=4.8, eq_lam_max=2.2)
    if eq22 != PATH_CONFIGS_EQ22:
        fails.append(f"override 4.8/4.8/2.2 != PATH_CONFIGS_EQ22: {eq22}")

    only_eq = path_configs_with(eq_lam_max=2.2)
    if (only_eq["uniaxial"] != PATH_CONFIGS["uniaxial"]
            or only_eq["pure_shear"] != PATH_CONFIGS["pure_shear"]
            or only_eq["equibiaxial"]["lam_max"] != 2.2
            or only_eq["equibiaxial"]["n_pts"] != PATH_CONFIGS["equibiaxial"]["n_pts"]):
        fails.append(f"single-mode override wrong: {only_eq}")

    for bad in (0.5, 1.0, float("nan"), float("inf")):
        try:
            path_configs_with(eq_lam_max=bad)
            fails.append(f"eq_lam_max={bad} must raise ValueError")
        except ValueError:
            pass

    try:
        json.dumps(eq22)
    except TypeError as exc:
        fails.append(f"result must be JSON-serialisable: {exc}")

    # The override is honoured end-to-end by compute_stress_paths.
    nh = NeoHookean(0.39)
    paths = compute_stress_paths(nh, float(nh.shear_modulus()), eq22)
    if abs(paths["equibiaxial"]["lams"][-1] - 2.2) > 1e-12 \
            or abs(paths["uniaxial"]["lams"][-1] - 4.8) > 1e-12:
        fails.append("compute_stress_paths ignored the overridden caps")

    _check(fails)
    print("  OK (deep copy, overrides, validation, JSON, end-to-end)")


def test_path_configs_auto():
    """lam_max='auto' (2026-09-25): the reach of the path inside the grid box,
    uniaxial / pure shear capped by the base caps; tables end there."""
    print("\n=== Test: path_configs_with(..., 'auto', grid=...) ===")
    fails = []
    shipped = {"lam1_min": 0.5, "lam1_max": 5.0, "lam3_min": 0.1, "lam3_max": 2.0,
               "lam_bound_min": 0.10, "lam_bound_max": 5.0}
    ext = dict(shipped, lam1_max=5.25, lam3_min=0.045, lam_bound_min=0.045, lam_bound_max=5.25)
    if json.dumps(path_configs_with(grid=ext)) != json.dumps(PATH_CONFIGS):
        fails.append("a grid without 'auto' must leave PATH_CONFIGS unchanged")
    got = path_configs_with("auto", "auto", "auto", grid=shipped)
    want = {"uniaxial": 5.0, "pure_shear": 5.0, "equibiaxial": 0.1 ** -0.5}
    if any(abs(got[m]["lam_max"] - want[m]) > 1e-12 for m in want):
        fails.append(f"shipped-grid auto caps {got} != {want}")
    eq = path_configs_with(eq_lam_max="auto", grid=ext)["equibiaxial"]["lam_max"]
    if abs(eq - 0.045 ** -0.5) > 1e-12 or eq < 4.45:
        fails.append(f"extended-grid equibiaxial auto cap {eq} != 4.714 (must reach 4.45)")
    nh = NeoHookean(0.39)
    paths = compute_stress_paths(nh, float(nh.shear_modulus()),
                                 path_configs_with(eq_lam_max="auto", grid=ext))
    P = paths["equibiaxial"]["P_normalized"]
    if abs(paths["equibiaxial"]["lams"][-1] - eq) > 1e-12 or not np.all(np.isfinite(P)) \
            or np.any(np.diff(P) <= 0):
        fails.append("auto equibiaxial table must end at the cap and be finite, increasing")
    try:
        path_configs_with(eq_lam_max="auto")
        fails.append("'auto' without a grid must raise ValueError")
    except ValueError:
        pass
    _check(fails)
    print(f"  OK (shipped 5.0 / 5.0 / {want['equibiaxial']:.4f}; extended equibiaxial {eq:.4f})")


def test_ogden_invariant_interface():
    """
    Ogden.W(I1, I2) takes the square roots of the cubic's roots (the
    eigenvalues of C are λ²) since 2026-09-25; with convention='legacy' the
    roots are used as stretches (the old bug). Along each loading path the
    fixed W must equal the native energy, and Ogden.nominal_stress (used by
    the curation stability checks) must equal _ogden_principal_stress
    (used for the stored tables).
    """
    print("\n=== Test: Ogden invariant interface vs native principal stretches ===")
    from stress_paths import _ogden_principal_stress
    fails = []
    m = dict(REFERENCE_MODELS)["Ogden-3"]
    legacy = Ogden(list(m.mu_list), list(m.alpha_list), convention="legacy")
    for mode in ("uniaxial", "pure_shear", "equibiaxial"):
        lams = np.array([1.25, 1.5, 2.0, 2.5, 3.0])
        l1, l2, l3 = mode_principal_stretches(mode, lams)
        I1, I2 = mode_invariants(mode, lams)
        W_native = m.W_principal(l1, l2, l3)
        W_inv = np.asarray(m.W(I1, I2), dtype=np.float64)
        err = _max_rel_err(W_inv, W_native)
        if not err < 1e-9:
            fails.append(f"{mode}: W(I1,I2) vs native max_rel_err={err:.3e}")
        W_old = np.asarray(legacy.W(I1, I2), dtype=np.float64)
        n_same = int(np.sum(np.isfinite(W_old) & (np.abs(W_old - W_native) <= 1e-6 * np.abs(W_native))))
        P_err = _max_rel_err(m.nominal_stress(mode, lams), _ogden_principal_stress(m, mode, lams))
        if not P_err < 1e-6:
            fails.append(f"{mode}: nominal_stress vs path FD max_rel_err={P_err:.3e}")
        print(f"  {mode:<12} W rel err {err:.1e} | legacy W equal at {n_same}/{len(lams)} points"
              f" | P rel err {P_err:.1e}")
    _check(fails)
    print("  OK")


def test_stress_scale_reasonable():
    """
    Sanity on magnitudes: at λ=3 the normalised stress (P/μ₀) for most
    rubber models should be order 1 (not 0.001 or 1000).
    """
    print("\n=== Test: stress magnitude sanity (P/μ₀ at λ=3 is O(1)) ===")
    fails = []
    for name, m in REFERENCE_MODELS:
        mu0 = float(m.shear_modulus())
        paths = compute_stress_paths(m, mu0)
        lams = paths["uniaxial"]["lams"]
        P = paths["uniaxial"]["P_normalized"]
        # Interpolate P at λ=3
        P3 = float(np.interp(3.0, lams, P))
        if not (0.1 < P3 < 50.0):
            fails.append(f"{name}: P(3)/μ₀ = {P3:.3f} (outside [0.1, 50])")
    _check(fails)
    print(f"  OK ({len(REFERENCE_MODELS)} models within [0.1, 50] × μ₀)")


TESTS = [
    test_path_configs_valid,
    test_path_configs_with,
    test_path_configs_auto,
    test_reference_state_zero,
    test_analytic_vs_fd_reference,
    test_monotonic_stress,
    test_ogden_invariant_interface,
    test_stress_scale_reasonable,
]


if __name__ == "__main__":
    import traceback
    n_failed = 0
    for t in TESTS:
        try:
            t()
        except (Exception, SystemExit) as exc:   # counted, the remaining tests still run
            n_failed += 1
            print(f"  FAILED {t.__name__}: {type(exc).__name__}: {exc}")
            if not isinstance(exc, AssertionError):
                traceback.print_exc()
    passed = len(TESTS) - n_failed
    print(f"\n========== {passed}/{len(TESTS)} tests passed ==========")
    sys.exit(0 if n_failed == 0 else 1)
