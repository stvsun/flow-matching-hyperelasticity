"""
Evaluator floor — representational error of the grid + the stress evaluators
on EXACT energies. Generalises debug_exercises/ex_H_interp_floor.py.

Laws (placed exactly on the principal grid, masked like the pipeline does):
    Neo-Hookean       W~/mu = 1/2 (I1 - 3)                        (mu = 1)
    Ogden(Treloar)    W = sum_p mu_p/alpha_p (l1^a + l2^a + l3^a - 3),
                      mu = (0.63, 0.0012, -0.01) MPa, alpha = (1.3, 5.0, -2.0)
    Gent(Jm=500)      W~/mu = -(Jm/2) ln(1 - (I1 - 3)/Jm)          (mu = 1)
Evaluators:
    bilinear+FD       inference_corrector.evaluate_path_stress_torch (the corrector's operator)
    mesh_linear       ConstitutiveMeshModel on the linear-lambda mesh
    mesh_log          ConstitutiveMeshModel on the log-lambda mesh (Option B)
    mesh_log_S3       generate_rubber_ensemble._apply_s3_symmetrise, then the log-lambda mesh
Lambda sets:
    treloar           Treloar (1944) points with lambda >= 1.1 per mode (the metric points)
    uniform40         40 uniform points per mode: uni [1.05, 4.6], ps [1.05, 4.8], eq [1.05, 2.66]
Metric: NRMSE in % of the truth's stress range over the finite predictions
(mesh evaluators return NaN outside their triangulation), path convention.

Reference (ex_H, Neo-Hookean, uniform40, uni/ps/eq):
    bilinear+FD 0.59/0.79/7.11   mesh_linear 0.10/0.12/5.34   mesh_log 0.17/0.15/2.08

CLI
    python -m diag.evaluator_floor [--db hyperelastic_db.npz] [--out floor.json] [--check_truth]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

from stress_formulas import (  # noqa: E402
    mode_stretches, mode_invariants, nominal_stress_from_reduced,
    nominal_stress_from_invariants, MODES,
)
from inference_corrector import evaluate_path_stress_torch  # noqa: E402
from mesh_output import build_structured_mesh, ConstitutiveMeshModel  # noqa: E402
from treloar_data import (TRELOAR_UNIAXIAL, TRELOAR_PURE_SHEAR,  # noqa: E402
                          TRELOAR_EQUIBIAXIAL)

OGDEN_MU = (0.63, 0.0012, -0.01)     # MPa
OGDEN_ALPHA = (1.3, 5.0, -2.0)
GENT_JM = 500.0
LAWS = ("Neo-Hookean", "Ogden(Treloar)", "Gent(Jm=500)")
EVALUATORS = ("bilinear+FD", "mesh_linear", "mesh_log", "mesh_log_S3")
EVALUATOR_LABELS = {"bilinear+FD": "bilinear+FD", "mesh_linear": "mesh linear-lam",
                    "mesh_log": "mesh log-lam", "mesh_log_S3": "mesh log-lam + S3"}
LAM_SETS = ("treloar", "uniform40")
UNIFORM_RANGES = {"uniaxial": (1.05, 4.6), "pure_shear": (1.05, 4.8), "equibiaxial": (1.05, 2.66)}
TRELOAR = {"uniaxial": TRELOAR_UNIAXIAL, "pure_shear": TRELOAR_PURE_SHEAR,
           "equibiaxial": TRELOAR_EQUIBIAXIAL}
METRIC_LAM_MIN = 1.1
# Neo-Hookean, uniform40 (uni, ps, eq), 2 dp, as printed by
# debug_exercises/ex_H_interp_floor.py on the committed tree (092a29d,
# scipy 1.4.1). bilinear+FD is exact arithmetic; the two mesh evaluators
# average per-face gradients over scipy's Delaunay triangulation of a REGULAR
# grid, whose diagonal choice is a Qhull tie-break, so their floors move with
# the scipy version — the plan quoted 5.34 (linear) / 2.08 (log) for eq from
# an earlier environment (EX_H_PLAN_QUOTED); those are reported for reference.
EX_H_REFERENCE = {
    "bilinear+FD": (0.59, 0.79, 7.11),
    "mesh_linear": (0.10, 0.12, 5.72),
    "mesh_log": (0.15, 0.14, 1.97),
}
EX_H_PLAN_QUOTED = {
    "bilinear+FD": (0.59, 0.79, 7.11),
    "mesh_linear": (0.10, 0.12, 5.34),
    "mesh_log": (0.17, 0.15, 2.08),
}


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------
def default_grid(N=64, lam1=(0.5, 5.0), lam3=(0.1, 2.0), bounds=(0.10, 5.0)):
    """Shipped wide-admit principal grid (debug_exercises/common.principal_grid)."""
    L1ax = np.linspace(lam1[0], lam1[1], N)
    L3ax = np.linspace(lam3[0], lam3[1], N)
    L1, L3 = np.meshgrid(L1ax, L3ax, indexing="ij")
    L2 = 1.0 / (L1 * L3)
    lo, hi = bounds
    mask = ((L1 >= lo) & (L1 <= hi) & (L3 >= lo) & (L3 <= hi) & (L2 >= lo) & (L2 <= hi))
    return {"L1ax": L1ax, "L3ax": L3ax, "L1": L1, "L3": L3, "mask": mask,
            "source": "default", "N": int(N), "bounds": list(bounds)}


def grid_from_db(db_path):
    db = np.load(db_path, allow_pickle=True)
    L1ax = np.asarray(db["I1_grid"], dtype=np.float64)
    L3ax = np.asarray(db["I2_grid"], dtype=np.float64)
    if float(L1ax[0]) > 2.5:
        raise SystemExit(f"{db_path}: invariant (I1, I2) grid — the floor needs a principal-stretch DB")
    mask = np.asarray(db["admissibility_mask"], dtype=bool)
    L1, L3 = np.meshgrid(L1ax, L3ax, indexing="ij")
    return {"L1ax": L1ax, "L3ax": L3ax, "L1": L1, "L3": L3, "mask": mask,
            "source": str(db_path), "N": int(mask.shape[0]), "bounds": None}


# ---------------------------------------------------------------------------
# Exact laws
# ---------------------------------------------------------------------------
def reduced_energy(law, L1, L3):
    L1 = np.asarray(L1, dtype=np.float64); L3 = np.asarray(L3, dtype=np.float64)
    L2 = 1.0 / (L1 * L3)
    I1 = L1 ** 2 + L2 ** 2 + L3 ** 2
    if law == "Neo-Hookean":
        return 0.5 * (I1 - 3.0)
    if law == "Gent(Jm=500)":
        return -0.5 * GENT_JM * np.log(1.0 - (I1 - 3.0) / GENT_JM)
    if law == "Ogden(Treloar)":
        W = np.zeros_like(L1)
        for m, a in zip(OGDEN_MU, OGDEN_ALPHA):
            W = W + m / a * (L1 ** a + L2 ** a + L3 ** a - 3.0)
        return W
    raise ValueError(law)


def true_stress(law, mode, lam):
    """Closed-form nominal stress along the path (P per loaded direction)."""
    lam = np.asarray(lam, dtype=np.float64)
    if law == "Neo-Hookean":
        return nominal_stress_from_invariants(0.5, 0.0, lam, mode)
    if law == "Gent(Jm=500)":
        I1, _ = mode_invariants(mode, lam)
        WI1 = 0.5 * GENT_JM / (GENT_JM - (I1 - 3.0))
        return nominal_stress_from_invariants(WI1, 0.0, lam, mode)
    if law == "Ogden(Treloar)":
        P = np.zeros_like(lam)
        for m, a in zip(OGDEN_MU, OGDEN_ALPHA):
            if mode == "uniaxial":
                P = P + m * (lam ** (a - 1.0) - lam ** (-a / 2.0 - 1.0))
            elif mode == "pure_shear":
                P = P + m * (lam ** (a - 1.0) - lam ** (-a - 1.0))
            elif mode == "equibiaxial":
                P = P + m * (lam ** (a - 1.0) - lam ** (-2.0 * a - 1.0))
            else:
                raise ValueError(mode)
        return P
    raise ValueError(law)


def true_stress_fd(law, mode, lam, h=1e-6):
    """Independent check of true_stress: derivative of the exact reduced energy
    along the path (P = dW/dlam; equibiaxial: 1/2 dW/dlam per direction)."""
    lam = np.asarray(lam, dtype=np.float64)

    def W_path(l):
        l1, _, l3 = mode_stretches(mode, l)
        return reduced_energy(law, l1, l3)
    d = (W_path(lam + h) - W_path(lam - h)) / (2.0 * h)
    return 0.5 * d if mode == "equibiaxial" else d


# ---------------------------------------------------------------------------
# Lambda sets and metric
# ---------------------------------------------------------------------------
def lam_sets():
    out = {"treloar": {}, "uniform40": {}}
    for mode in MODES:
        st = np.asarray(TRELOAR[mode]["stretch"], dtype=np.float64)
        out["treloar"][mode] = st[st >= METRIC_LAM_MIN]
        lo, hi = UNIFORM_RANGES[mode]
        out["uniform40"][mode] = np.linspace(lo, hi, 40)
    return out


def nrmse(P, Pt):
    """% of the truth's range, over finite predictions (ex_H definition)."""
    P = np.asarray(P, dtype=np.float64); Pt = np.asarray(Pt, dtype=np.float64)
    ok = np.isfinite(P)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean((P[ok] - Pt[ok]) ** 2)) / (Pt[ok].max() - Pt[ok].min()) * 100.0)


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------
def mesh_path_stress(cmm, lams, mode, log_mesh):
    """ex_H.mesh_path_stress with the shared 'path' formulas."""
    P = np.full(len(lams), np.nan)
    for k, lam in enumerate(lams):
        lam = float(lam)
        l1, _, l3 = mode_stretches(mode, lam)
        x1, x2 = (np.log(l1), np.log(l3)) if log_mesh else (l1, l3)
        if cmm.tri.find_simplex(np.array([[x1, x2]]))[0] < 0:
            continue
        _, d1, d2 = cmm.query(x1, x2)
        d1 = float(np.asarray(d1).ravel()[0]); d2 = float(np.asarray(d2).ravel()[0])
        if log_mesh:      # dW/d(eps) = lam dW/dlam
            W1, W3 = d1 / l1, d2 / l3
        else:
            W1, W3 = d1, d2
        P[k] = nominal_stress_from_reduced(W1, W3, lam, mode, "path")
    return P


class _Evaluator:
    """One (law, evaluator) pair: builds the surface/mesh once, evaluates many lambda sets."""

    def __init__(self, law, evaluator, grid):
        self.law, self.evaluator = law, evaluator
        g = grid
        self.L1ax, self.L3ax = g["L1ax"], g["L3ax"]
        mask = g["mask"]
        W = reduced_energy(law, g["L1"], g["L3"]) * mask
        if evaluator == "bilinear+FD":
            self.Wt = torch.tensor(W, dtype=torch.float32)[None, None]
        elif evaluator == "mesh_linear":
            self.cmm = ConstitutiveMeshModel(*build_structured_mesh(g["L1"], g["L3"], W, mask), mu0=1.0)
        elif evaluator == "mesh_log":
            self.cmm = ConstitutiveMeshModel(
                *build_structured_mesh(g["L1"], g["L3"], W, mask, log_transform=True), mu0=1.0)
        elif evaluator == "mesh_log_S3":
            from generate_rubber_ensemble import _apply_s3_symmetrise
            Ws3 = _apply_s3_symmetrise(W[None].astype(np.float32), g["L1"], g["L3"], mask)[0] * mask
            self.cmm = ConstitutiveMeshModel(
                *build_structured_mesh(g["L1"], g["L3"], Ws3, mask, log_transform=True), mu0=1.0)
        else:
            raise ValueError(evaluator)

    def stress(self, mode, lams):
        lams = np.asarray(lams, dtype=np.float64)
        if self.evaluator == "bilinear+FD":
            return evaluate_path_stress_torch(
                self.Wt, torch.tensor(lams, dtype=torch.float32), self.L1ax, self.L3ax, mode,
            )[0].numpy().astype(np.float64)
        return mesh_path_stress(self.cmm, lams, mode, log_mesh=self.evaluator != "mesh_linear")


def run(grid, laws=LAWS, evaluators=EVALUATORS, sets=None, verbose=True):
    sets = sets or lam_sets()
    results = {}
    for law in laws:
        results[law] = {}
        for ev in evaluators:
            E = _Evaluator(law, ev, grid)
            results[law][ev] = {}
            for name, per_mode in sets.items():
                results[law][ev][name] = {}
                for mode in MODES:
                    lams = per_mode[mode]
                    P = E.stress(mode, lams)
                    results[law][ev][name][mode] = nrmse(P, true_stress(law, mode, lams))
    if verbose:
        print_table(results, sets)
    return results


def print_table(results, sets):
    set_names = list(sets.keys())
    hdr = f"  {'law':<16}{'evaluator':<20}"
    for s in set_names:
        hdr += f"|{s + ' NRMSE % (uni / ps / eq)':^30}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for law, per_ev in results.items():
        for ev, per_set in per_ev.items():
            line = f"  {law:<16}{EVALUATOR_LABELS.get(ev, ev):<20}"
            for s in set_names:
                v = per_set[s]
                line += f"| {v['uniaxial']:8.2f}  {v['pure_shear']:8.2f}  {v['equibiaxial']:8.2f}  "
            print(line)


def check_ex_h(results, tol=0.005):
    """True if the Neo-Hookean / uniform40 numbers reproduce ex_H (current
    tree) to 2 dp; the plan-quoted values are printed alongside."""
    nh = results.get("Neo-Hookean", {})
    ok = True
    for ev, ref in EX_H_REFERENCE.items():
        if ev not in nh:
            continue
        got = [nh[ev]["uniform40"][m] for m in MODES]
        agree = all(abs(round(g, 2) - r) < tol for g, r in zip(got, ref))
        ok &= agree
        plan = EX_H_PLAN_QUOTED[ev]
        plan_agree = all(abs(round(g, 2) - r) < tol for g, r in zip(got, plan))
        print(f"  ex_H check {EVALUATOR_LABELS[ev]:<20} got {got[0]:.2f}/{got[1]:.2f}/{got[2]:.2f}  "
              f"ex_H@HEAD {ref[0]:.2f}/{ref[1]:.2f}/{ref[2]:.2f} {'OK' if agree else 'MISMATCH'}  "
              f"| plan-quoted {plan[0]:.2f}/{plan[1]:.2f}/{plan[2]:.2f} "
              f"{'OK' if plan_agree else 'differs (Delaunay tie-break / scipy version)'}")
    return bool(ok)


def check_truth(sets, tol=1e-6):
    """Closed-form truths vs FD of the exact energies (relative RMS)."""
    ok = True
    for law in LAWS:
        for mode in MODES:
            lams = sets["uniform40"][mode]
            a = true_stress(law, mode, lams); b = true_stress_fd(law, mode, lams)
            rel = float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))
            ok &= rel < tol
            print(f"  truth check {law:<16}{mode:<12} rel RMS(closed-form − FD) = {rel:.2e}")
    return bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=str, default=None, help="take the grid/mask from this principal DB npz")
    ap.add_argument("--out", type=str, default=None, help="write the floor table as JSON")
    ap.add_argument("--laws", nargs="*", default=list(LAWS), choices=list(LAWS))
    ap.add_argument("--evaluators", nargs="*", default=list(EVALUATORS), choices=list(EVALUATORS))
    ap.add_argument("--check_truth", action="store_true", help="verify closed-form truths by FD")
    args = ap.parse_args(argv)

    grid = grid_from_db(args.db) if args.db else default_grid()
    sets = lam_sets()
    print(f"[evaluator_floor] grid: {grid['source']}, N={grid['N']}, "
          f"lam1 [{grid['L1ax'][0]:.3g}, {grid['L1ax'][-1]:.3g}], "
          f"lam3 [{grid['L3ax'][0]:.3g}, {grid['L3ax'][-1]:.3g}], "
          f"{int(grid['mask'].sum())} admissible px")
    truth_ok = check_truth(sets) if args.check_truth else None
    results = run(grid, laws=args.laws, evaluators=args.evaluators, sets=sets)
    exh_ok = check_ex_h(results) if ("Neo-Hookean" in args.laws and grid["source"] == "default") else None

    out = {
        "grid": {"source": grid["source"], "N": grid["N"], "bounds": grid["bounds"],
                 "lam1_range": [float(grid["L1ax"][0]), float(grid["L1ax"][-1])],
                 "lam3_range": [float(grid["L3ax"][0]), float(grid["L3ax"][-1])],
                 "n_admissible": int(grid["mask"].sum())},
        "laws": {"Ogden(Treloar)": {"mu_MPa": list(OGDEN_MU), "alpha": list(OGDEN_ALPHA)},
                 "Gent(Jm=500)": {"mu": 1.0, "Jm": GENT_JM}, "Neo-Hookean": {"mu": 1.0}},
        "lam_sets": {"treloar": {m: sets["treloar"][m].tolist() for m in MODES},
                     "uniform40": {m: [float(sets["uniform40"][m][0]), float(sets["uniform40"][m][-1]), 40]
                                   for m in MODES}},
        "metric": "NRMSE % of the truth's stress range over finite predictions, 'path' convention",
        "evaluator_labels": EVALUATOR_LABELS,
        "results": results,
        "ex_H_reference_NH_uniform40": {k: list(v) for k, v in EX_H_REFERENCE.items()},
        "ex_H_plan_quoted_NH_uniform40": {k: list(v) for k, v in EX_H_PLAN_QUOTED.items()},
        "reproduces_ex_H": exh_ok,
        "truth_check_passed": truth_ok,
    }
    if args.out:
        from run_manifest import write_json
        write_json(out, args.out)
        print(f"[evaluator_floor] wrote {args.out}")
    return out


if __name__ == "__main__":
    main()
