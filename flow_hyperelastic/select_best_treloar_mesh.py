"""
select_best_treloar_mesh.py
============================
Choose the single W(λ₁, λ₃) mesh of a rubber ensemble that serves as the
fixed constitutive benchmark for the sphere-drop refinement study.

Default (2026-09-25): the POSTERIOR MEAN
  The output is the posterior-mean mesh ``sample_mean.npz`` written by
  generate_rubber_ensemble.py. For an ensemble directory that predates it,
  the mean of the member W values is built here (all members share vertices
  and faces). No Treloar point is used to choose it. Its E_P on the
  conditioning points and on the held-out points is written to the JSON for
  information only.

Legacy member selection (--legacy_select)
  Ranks the members by E_P and copies the winner. It now scores ONLY the
  conditioning points (the points the ensemble was conditioned on); the
  pre-2026-09-25 script scored every Treloar point, i.e. selected on the test
  data. ``--select_points all --out_of_hull nearest`` (with
  ``--treloar_data legacy_synthetic`` for the old tables) reproduces that
  selection bit-for-bit.

Conditioning / held-out split (--treloar_data auto, the default)
  The Treloar tables and the conditioning indices are read from the
  ensemble's own record (``conditioning_record``): ensemble_metadata.json
  ``conditioning.treloar_data`` / ``.indices`` (generate_rubber_ensemble.py
  since 2026-09-25), else ``pipeline.treloar_data`` in the meshes' meta_json,
  else the conditioning counts of an older ensemble_metadata.json (every third
  point of the legacy synthetic tables is 12/10/8 points, of the primary
  in-grid tables 5/5/4). With no record at all the split is ASSUMED (every
  third point of the legacy synthetic tables for schema-v1 meshes, of the
  primary tables otherwise) and the report says so. An explicit
  ``--treloar_data`` that disagrees with a recorded value is refused for
  conditioning-point selection (it would select on points the ensemble was
  not conditioned on) and otherwise warned about and labelled in the report.

For each scored mesh and Treloar mode (uniaxial, pure shear, equibiaxial):
  - Query the mesh on the principal-stretch path of that mode
    (``stress_formulas.mode_stretches``); meshes in log-stretch coordinates
    (schema v2, coords='log_stretch') are queried at (ln λ₁, ln λ₃) and their
    gradients converted by 1/λ.
  - Compute nominal stress P = μ₀ · (c₁ ∂W̃/∂λ₁ + c₃ ∂W̃/∂λ₃) with the
    coefficients of ``stress_formulas.nominal_stress_coeffs`` under the
    chosen ``--convention``:
        path (default)   uniaxial     P = W̃₁ − ½ λ^(-3/2) W̃₃
                         pure shear   P = W̃₁ − λ^(-2) W̃₃
                         equibiaxial  P = ½ W̃₁ − λ^(-3) W̃₃
        principal_diff   P = (λ₁ W̃₁ − λ₃ W̃₃) / λ₁   (legacy; identical
                         to `path` on an exactly isotropic surface).
  - Points whose query lands outside the mesh (its triangulated convex hull)
    are not scored (P = NaN; --out_of_hull nan, the default since
    2026-10-15). Before, they were scored with the mesh model's out-of-hull
    value (the nearest vertex's gradient: --out_of_hull nearest, legacy).
  - E_P = max|P_pred − P_exp| / max|P_exp| over the scored points with λ > 1
    (inf when fewer than 3 points are scored).
  total_error = sum of the three E_P's.

Usage (write the outputs to a directory of your own: the tracked
flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble/best_mesh.npz and
best_mesh_ranking.json are V&V fixtures, and --output / --ranking refuse to
overwrite them without --overwrite_fixture):
  python select_best_treloar_mesh.py \
      --ensemble_dir <ens_dir> \
      --output       <out_dir>/best_mesh.npz \
      --ranking      <out_dir>/best_mesh_ranking.json \
      [--convention path|principal_diff] [--legacy_select [--select_points all]]
      [--treloar_data auto|primary|legacy_synthetic] [--out_of_hull nan|nearest]
"""
from __future__ import annotations
import argparse, glob, json, os, shutil, sys
from pathlib import Path
import numpy as np

# Put flow_hyperelastic on sys.path for ConstitutiveMeshModel + TRELOAR_*
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from mesh_output import ConstitutiveMeshModel
from stress_formulas import mode_stretches, nominal_stress_from_reduced
from treloar_data import (  # canonical location; avoids importing matplotlib
    TRELOAR_UNIAXIAL, TRELOAR_PURE_SHEAR, TRELOAR_EQUIBIAXIAL, treloar_dict,
)

COND_STRIDE = 3          # conditioning = every third Treloar point per mode
MODES = ("uniaxial", "pure_shear", "equibiaxial")
OUT_OF_HULL = ("nan", "nearest")
# Tracked V&V fixtures that main() does not overwrite unless asked to.
FIXTURE_MESH = HERE.parent / "artifacts" / "rubber_mpm_ensemble" / "best_mesh.npz"
FIXTURE_RANKING = FIXTURE_MESH.with_name("best_mesh_ranking.json")


# ─────────────────────────────────────────────────────────────────────────────
# Principal-stretch paths (λ₁, λ₃) for each Treloar mode
# ─────────────────────────────────────────────────────────────────────────────
def principal_path(mode, lam):
    """Return (λ₁, λ₃) at stretch lam for the given loading mode."""
    l1, _, l3 = mode_stretches(mode, lam)
    return l1, l3


def nominal_stress_principal(cmm, mu0, mode, lam_arr, convention="path", coords="stretch",
                             out_of_hull="nan"):
    """
    Compute nominal stress P(lam) in MPa from the reduced-energy derivatives
    (∂W̃/∂λ₁, ∂W̃/∂λ₃) of the mesh:
        P = μ₀ · stress_formulas.nominal_stress_from_reduced(W̃₁, W̃₃, λ, mode, convention)
    ``mu0`` in MPa. ``convention`` is 'path' (canonical) or 'principal_diff'
    (legacy (λ₁ W̃₁ − λ₃ W̃₃)/λ₁). ``coords`` is the mesh vertex coordinate
    system: 'stretch' queries cmm.query(λ₁, λ₃); 'log_stretch' queries
    cmm.query(ln λ₁, ln λ₃) and applies ∂W̃/∂λ = (∂W̃/∂ln λ)/λ.
    ``out_of_hull``: 'nan' (default) returns NaN where the query lands
    outside the mesh's triangulation (cmm.tri.find_simplex < 0); 'nearest'
    (legacy) returns the mesh model's own out-of-hull value there (the
    nearest vertex's gradient for ConstitutiveMeshModel's default policy).
    NaN also where the gradients are not finite. Errors of the mesh model
    propagate (before 2026-10-15 every exception became a NaN point).
    """
    if coords not in ("stretch", "log_stretch"):
        raise ValueError(f"unsupported mesh coords {coords!r}")
    if out_of_hull not in OUT_OF_HULL:
        raise ValueError(f"out_of_hull must be one of {OUT_OF_HULL}, got {out_of_hull!r}")
    P = np.full(len(lam_arr), np.nan)
    for k, lam in enumerate(lam_arr):
        l1, l3 = principal_path(mode, lam)
        q1, q3 = (np.log(l1), np.log(l3)) if coords == "log_stretch" else (l1, l3)
        if out_of_hull == "nan" and int(cmm.tri.find_simplex(np.array([[q1, q3]], dtype=np.float64))[0]) < 0:
            continue
        if coords == "log_stretch":
            _, dW_de1, dW_de3 = cmm.query(q1, q3)
            dW_dl1, dW_dl3 = dW_de1 / l1, dW_de3 / l3
        else:
            _, dW_dl1, dW_dl3 = cmm.query(q1, q3)
        if not (np.isfinite(dW_dl1) and np.isfinite(dW_dl3)):
            continue
        # ConstitutiveMeshModel stores W normalized by mu0 → multiply back.
        P[k] = mu0 * nominal_stress_from_reduced(dW_dl1, dW_dl3, lam, mode, convention)
    return P


def e_p(P_pred, P_exp, lam=None):
    """Maximum-relative-error metric: max|pred - exp| / max|exp|.

    ``lam=None`` (legacy) skips the first point (Treloar's λ = 1, P = 0);
    with ``lam`` every point at λ ≤ 1 is skipped, so subsets that do not
    start at λ = 1 (held-out points) keep their first point.
    """
    P_pred = np.asarray(P_pred, dtype=float); P_exp = np.asarray(P_exp, dtype=float)
    if lam is None:
        keep = np.arange(len(P_exp)) > 0  # skip λ = 1 (P = 0)
    else:
        keep = np.asarray(lam, dtype=float) > 1.0 + 1e-12
    mask = np.isfinite(P_pred) & keep
    if mask.sum() < 3:
        return float("inf")
    num = float(np.max(np.abs(P_pred[mask] - P_exp[mask])))
    den = float(np.max(np.abs(P_exp[mask])))
    return num / max(den, 1e-12)


def split_indices(n, stride=COND_STRIDE, cond=None):
    """(conditioning, held-out) indices of an n-point Treloar table: every
    ``stride``-th point, or the given conditioning indices ``cond``."""
    if cond is None:
        cond = np.arange(0, n, stride)
    else:
        cond = np.unique(np.asarray(cond, dtype=int))
        if cond.size and (cond[0] < 0 or cond[-1] >= n):
            raise ValueError(f"conditioning indices {cond.tolist()} outside a {n}-point table")
    return cond, np.setdiff1d(np.arange(n), cond)


TRELOAR_TABLES = ("primary", "legacy_synthetic")


def _every_third_counts(which):
    """{mode: number of every-third conditioning points} of a Treloar table set."""
    tre = treloar_dict(which)
    return {m: int(len(split_indices(len(tre[m]["stretch"]))[0])) for m in MODES}


def _mesh_meta(path):
    """(meta_json dict or {}, schema-v2 flag) of a mesh file; ({}, None) if unreadable."""
    try:
        with np.load(path) as d:
            meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
            return meta, ("mu0_units" in d.files or "schema_version" in d.files)
    except Exception:
        return {}, None


def conditioning_record(ensemble_dir, mesh_paths=()):
    """What the ensemble in ``ensemble_dir`` was conditioned on.

    Returns dict(treloar_data, indices ({mode: [int]} or None = every third
    point), source (str), assumed (bool)). Sources, first match wins:
      1. ensemble_metadata.json ``conditioning.treloar_data`` (+ ``indices``);
      2. ``pipeline.treloar_data`` in the meta_json of ``mesh_paths``;
      3. the ``conditioning`` counts (uniaxial_n, pure_shear_n, equibiaxial_n)
         of an older ensemble_metadata.json, matched to the every-third counts
         of each table set (legacy synthetic 12/10/8, primary 5/5/4);
      4. nothing recorded: assumed='legacy_synthetic' for schema-v1 meshes
         (the pre-2026-09-25 exporter), 'primary' for schema-v2 ones.
    """
    meta_path = os.path.join(ensemble_dir, "ensemble_metadata.json")
    cond = None
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            cond = json.load(f).get("conditioning")
    if isinstance(cond, dict) and cond.get("treloar_data") in TRELOAR_TABLES:
        idx = cond.get("indices")
        idx = ({m: [int(i) for i in idx[m]] for m in MODES}
               if isinstance(idx, dict) and all(m in idx for m in MODES) else None)
        return {"treloar_data": cond["treloar_data"], "indices": idx,
                "source": "ensemble_metadata.json conditioning.treloar_data", "assumed": False}
    first_v2 = None
    for pth in mesh_paths:
        if not os.path.isfile(pth):
            continue
        meta, v2 = _mesh_meta(pth)
        first_v2 = v2 if first_v2 is None else first_v2
        which = (meta.get("pipeline") or {}).get("treloar_data")
        if which in TRELOAR_TABLES:
            return {"treloar_data": which, "indices": None, "assumed": False,
                    "source": f"meta_json pipeline.treloar_data of {os.path.basename(pth)}"}
    if isinstance(cond, dict) and all(f"{m}_n" in cond for m in MODES):
        counts = {m: int(cond[f"{m}_n"]) for m in MODES}
        hits = [w for w in TRELOAR_TABLES if _every_third_counts(w) == counts]
        if len(hits) == 1:
            return {"treloar_data": hits[0], "indices": None, "assumed": False,
                    "source": f"inferred from ensemble_metadata.json conditioning counts {counts}"}
    which = "primary" if first_v2 else "legacy_synthetic"
    return {"treloar_data": which, "indices": None, "assumed": True,
            "source": (f"ASSUMED (no record of the conditioning data; "
                       f"{'schema-v2' if first_v2 else 'schema-v1'} meshes)")}


def resolve_split(record, requested="auto"):
    """(tables, conditioning indices or None, label, is_conditioning_set, warning).

    ``requested`` is --treloar_data: 'auto' follows ``record``; an explicit
    value replaces an assumed record; against a recorded value that differs
    the every-third split of the requested tables is used and labelled as NOT
    the conditioning set (``warning`` says so)."""
    if requested not in ("auto",) + TRELOAR_TABLES:
        raise ValueError(f"treloar_data must be 'auto' or one of {TRELOAR_TABLES}")
    rec_which = record["treloar_data"]
    which = rec_which if requested == "auto" else requested
    if record["assumed"]:
        if requested == "auto":
            return (which, None, f"ASSUMED conditioning set (every third {which} point; "
                                 f"{record['source']})", True, None)
        return (which, None, f"conditioning set as stated by --treloar_data {which} (every "
                             f"third point; the ensemble records none)", True, None)
    if which == rec_which:
        return (which, record["indices"],
                f"conditioning set of the ensemble ({which} tables; {record['source']})",
                True, None)
    warning = (f"--treloar_data {which} disagrees with the ensemble's record ({rec_which}, "
               f"{record['source']}): its every-third points are NOT the points the ensemble "
               f"was conditioned on")
    label = (f"every third {which} point, NOT the conditioning set (the ensemble was "
             f"conditioned on {rec_which})")
    return which, None, label, False, warning


# ─────────────────────────────────────────────────────────────────────────────
# Mesh loading (schema v1 / v2)
# ─────────────────────────────────────────────────────────────────────────────
def load_mesh_for_scoring(path, legacy_mu0_units="MPa"):
    """(ConstitutiveMeshModel, mu0 in MPa, coords) of a mesh file.

    Schema-v2 files (with ``mu0_units``) go through mesh_output.load_mesh_npz
    (contract C1). Files without ``mu0_units`` carry the bare numeral that
    generate_rubber_ensemble.py wrote in MPa; it is used as-is when
    ``legacy_mu0_units='MPa'`` (the legacy interpretation, bit-for-bit) or
    divided by 1e6 for 'Pa'.
    """
    with np.load(path) as d:
        has_units = "mu0_units" in d.files
        if not has_units:
            mu0_num = float(d["mu0"][0]) if d["mu0"].ndim > 0 else float(d["mu0"])
            coords = str(d["coords"]) if "coords" in d.files else "stretch"
            vertices, faces = d["vertices"], d["faces"]
    if has_units:
        from mesh_output import load_mesh_npz
        m = load_mesh_npz(path)
        vertices, faces, coords = m["vertices"], m["faces"], str(m["coords"])
        mu0_MPa = float(m["mu0_Pa"]) * 1e-6
    elif legacy_mu0_units == "MPa":
        mu0_MPa = mu0_num
    elif legacy_mu0_units == "Pa":
        mu0_MPa = mu0_num * 1e-6
    else:
        raise ValueError("legacy_mu0_units must be 'MPa' or 'Pa'")
    cmm = ConstitutiveMeshModel(vertices, faces, mu0=mu0_MPa)
    return cmm, mu0_MPa, coords


def mesh_curves(path, convention="path", treloar=None, legacy_mu0_units="MPa", out_of_hull="nan"):
    """{mode: (λ, P_pred [MPa], P_exp [MPa])} of one mesh on the Treloar tables
    (P_pred NaN outside the mesh unless out_of_hull='nearest')."""
    tre = treloar if treloar is not None else treloar_dict("primary")
    cmm, mu0, coords = load_mesh_for_scoring(path, legacy_mu0_units)
    out = {}
    for name in MODES:
        lam = np.asarray(tre[name]["stretch"], dtype=float)
        P_pred = nominal_stress_principal(cmm, mu0, name, lam, convention, coords=coords,
                                          out_of_hull=out_of_hull)
        out[name] = (lam, P_pred, np.asarray(tre[name]["stress"], dtype=float))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def score_sample(path, convention="path", points="all", treloar=None,
                 legacy_mu0_units="MPa", cond_idx=None, out_of_hull="nan"):
    """Load a sample .npz and compute {mode: E_P} + total error.

    points: 'all' (legacy: every Treloar point), 'conditioning' (the
    conditioning set: ``cond_idx[mode]`` when given, else every third point)
    or 'heldout' (the others). out_of_hull: 'nan' (default: points outside
    the mesh are not scored) or 'nearest' (legacy).
    """
    if points not in ("all", "conditioning", "heldout"):
        raise ValueError("points must be 'all', 'conditioning' or 'heldout'")
    if treloar is None:
        treloar = {"uniaxial": TRELOAR_UNIAXIAL, "pure_shear": TRELOAR_PURE_SHEAR,
                   "equibiaxial": TRELOAR_EQUIBIAXIAL}
    curves = mesh_curves(path, convention, treloar, legacy_mu0_units, out_of_hull)
    per_mode = {}
    for name, (lam, P_pred, P_exp) in curves.items():
        if points == "all":
            per_mode[name] = e_p(P_pred, P_exp)
            continue
        cond, held = split_indices(len(lam), cond=None if cond_idx is None else cond_idx[name])
        idx = cond if points == "conditioning" else held
        per_mode[name] = e_p(P_pred[idx], P_exp[idx], lam=lam[idx])
    return per_mode, sum(per_mode.values())


def build_mean_mesh(member_paths, out_path):
    """Posterior mean of member meshes that share vertices[:, :2] and faces:
    W̃ averaged over the members whose W is finite; every other key is copied
    from the first member (meta_json, if present, is updated). Returns the
    number of members averaged."""
    with np.load(member_paths[0]) as d0:
        first = {k: d0[k] for k in d0.files}
    Ws = []
    for pth in member_paths:
        with np.load(pth) as d:
            if not (np.array_equal(d["vertices"][:, :2], first["vertices"][:, :2])
                    and np.array_equal(d["faces"], first["faces"])):
                raise ValueError(f"{pth}: vertices/faces differ from {member_paths[0]}; "
                                 "cannot average W over different meshes")
            if not np.array_equal(np.ravel(d["mu0"]), np.ravel(first["mu0"])):
                raise ValueError(f"{pth}: mu0 differs from {member_paths[0]}")
            if np.all(np.isfinite(d["vertices"][:, 2])):
                Ws.append(np.asarray(d["vertices"][:, 2], dtype=np.float64))
    if not Ws:
        raise ValueError("no member has a finite W")
    W_mean = np.mean(Ws, axis=0)
    out = dict(first)
    out["vertices"] = np.array(first["vertices"], dtype=np.float64, copy=True)
    out["vertices"][:, 2] = W_mean
    out["W"] = W_mean.astype(np.asarray(first["W"]).dtype, copy=False)
    if "meta_json" in out:
        meta = json.loads(str(out["meta_json"]))
        meta.update({"kind": "posterior_mean", "n_members": len(Ws),
                     "built_by": "select_best_treloar_mesh.build_mean_mesh"})
        meta.pop("member_index", None)
        out["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(out_path, **out)
    return len(Ws)


def _row_scores(path, convention, treloar, legacy_mu0_units, cond_idx=None, out_of_hull="nan"):
    """E_P per mode on conditioning, held-out and all points of one mesh."""
    out = {}
    for pts in ("conditioning", "heldout", "all"):
        per_mode, total = score_sample(path, convention, pts, treloar, legacy_mu0_units,
                                       cond_idx=cond_idx, out_of_hull=out_of_hull)
        out[pts] = {"per_mode": {k: float(v) for k, v in per_mode.items()},
                    "total_error": float(total)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ensemble_dir", required=True,
                    help="Directory with sample_XXX.npz files (and sample_mean.npz).")
    p.add_argument("--output", required=True,
                    help="Path for the chosen mesh (copy of the posterior mean by default).")
    p.add_argument("--ranking", required=True,
                    help="Path for the JSON report (scores; member ranking with --legacy_select).")
    p.add_argument("--convention", choices=("path", "principal_diff"), default="path",
                    help="Nominal-stress convention for the principal-stretch "
                         "chain rule (stress_formulas.nominal_stress_coeffs). "
                         "'path' (default) is canonical; 'principal_diff' is the "
                         "legacy (l1*W1 - l3*W3)/l1 form.")
    p.add_argument("--legacy_select", action="store_true",
                    help="Select the member with the lowest E_P instead of the posterior mean.")
    p.add_argument("--select_points", choices=("conditioning", "all"), default="conditioning",
                    help="--legacy_select only: score the conditioning points (default; the "
                         "ensemble's recorded conditioning set) or all Treloar points (legacy: "
                         "selects on the held-out test data).")
    p.add_argument("--treloar_data", choices=("auto",) + TRELOAR_TABLES, default="auto",
                    help="Treloar tables to score on: 'auto' (default) = the tables and "
                         "conditioning indices the ensemble records (see conditioning_record); "
                         "'primary' (1944 in-grid points) or 'legacy_synthetic' (the "
                         "pre-2026-09-25 invented arrays, legacy) to state them. A value that "
                         "disagrees with the record is refused for conditioning-point selection.")
    p.add_argument("--legacy_mu0_units", choices=("MPa", "Pa"), default="MPa",
                    help="Unit of the bare mu0 numeral in files without mu0_units "
                         "(generate_rubber_ensemble.py wrote MPa).")
    p.add_argument("--out_of_hull", choices=OUT_OF_HULL, default="nan",
                    help="Treloar points whose query lies outside the mesh: 'nan' (default) = not "
                         "scored; 'nearest' (legacy, before 2026-10-15) = scored with the nearest "
                         "vertex's gradient.")
    p.add_argument("--overwrite_fixture", action="store_true",
                    help="Allow --output / --ranking to be the tracked V&V fixtures "
                         "flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble/best_mesh.npz / "
                         "best_mesh_ranking.json (refused by default).")
    args = p.parse_args(argv)
    for flag, path, fixture in (("--output", args.output, FIXTURE_MESH),
                                ("--ranking", args.ranking, FIXTURE_RANKING)):
        if not args.overwrite_fixture and os.path.realpath(path) == os.path.realpath(str(fixture)):
            p.error(f"{flag} {path} is the tracked V&V fixture {fixture}; write to another path "
                    "(or pass --overwrite_fixture to regenerate it on purpose)")

    samples = sorted(glob.glob(os.path.join(args.ensemble_dir, "sample_[0-9]*.npz")))
    mean_path = os.path.join(args.ensemble_dir, "sample_mean.npz")
    record = conditioning_record(args.ensemble_dir, [mean_path] + samples)
    which, cond_idx, split_label, is_cond, warning = resolve_split(record, args.treloar_data)
    if warning is not None:
        if args.legacy_select and args.select_points == "conditioning":
            p.error(warning + "; selecting on them would select on data outside the "
                    "conditioning set. Use --treloar_data auto (or "
                    f"{record['treloar_data']}).")
        print(f"WARNING: {warning}.")
    tre = treloar_dict(which)
    split = {"treloar_data": which, "requested": args.treloar_data,
             "conditioning_record": record, "conditioning_label": split_label,
             "is_conditioning_set": bool(is_cond),
             "conditioning_indices": (cond_idx if cond_idx is not None else
                                      {m: split_indices(len(tre[m]["stretch"]))[0].tolist()
                                       for m in MODES})}
    print(f"Treloar data: {which}; conditioning/held-out split: {split_label}")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if not args.legacy_select:
        if os.path.isfile(mean_path):
            source = "sample_mean.npz (generate_rubber_ensemble.py)"
            shutil.copy(mean_path, args.output)
        else:
            if not samples:
                raise SystemExit(f"No sample_mean.npz or sample_*.npz under {args.ensemble_dir}")
            n = build_mean_mesh(samples, args.output)
            source = f"mean of {n} member meshes (built here; no sample_mean.npz)"
        scores = _row_scores(args.output, args.convention, tre, args.legacy_mu0_units,
                             cond_idx=cond_idx, out_of_hull=args.out_of_hull)
        print(f"=== Posterior-mean mesh ({source}) ===")
        for pts in ("conditioning", "heldout"):
            s = scores[pts]
            print(f"   E_P on {pts:12s} points: total {s['total_error']:.4f}  {s['per_mode']}")
        print(f"   copied to   = {args.output}")
        report = {"selection": "posterior_mean", "source": source,
                  "convention": args.convention, "treloar_data": which, "split": split,
                  "out_of_hull": args.out_of_hull, "scores": scores,
                  "note": ("Scores are reported only; no Treloar point was used to choose this "
                           f"mesh. 'conditioning' = {split_label}; 'heldout' = the other "
                           f"{which} points.")}
        with open(args.ranking, "w") as f:
            json.dump(report, f, indent=2)
        print(f"   report at   = {args.ranking}")
        return report

    if not samples:
        raise SystemExit(f"No sample_*.npz under {args.ensemble_dir}")
    pts = args.select_points
    scored_on = (f"conditioning points only ({split_label})" if pts == "conditioning" else
                 f"ALL {which} Treloar points, including the held-out ones (legacy; selects "
                 f"on test data)")
    print(f"Scoring {len(samples)} samples on {scored_on} "
          f"(convention={args.convention}, data={which})...")

    rows = []
    for pth in samples:
        sid = os.path.basename(pth).replace("sample_", "").replace(".npz", "")
        try:
            per_mode, total = score_sample(pth, convention=args.convention, points=pts,
                                           treloar=tre, legacy_mu0_units=args.legacy_mu0_units,
                                           cond_idx=cond_idx, out_of_hull=args.out_of_hull)
        except Exception as e:
            print(f"  [SKIP] sample_{sid}: {e}")
            rows.append({"sample": sid, "path": pth, "per_mode": None,
                           "total_error": float("inf")})
            continue
        rows.append({
            "sample": sid, "path": pth,
            "per_mode": {k: float(v) for k, v in per_mode.items()},
            "total_error": float(total),
        })
        print(f"  sample_{sid}: E_P_total = {total:.4f}  "
              f"(uni={per_mode['uniaxial']:.3f}, "
              f"ps={per_mode['pure_shear']:.3f}, "
              f"eq={per_mode['equibiaxial']:.3f})")

    rows.sort(key=lambda r: r["total_error"])
    best = rows[0]
    print(f"\n=== Best mesh: sample_{best['sample']} (scored on {scored_on}) ===")
    print(f"   total_error = {best['total_error']:.4f}")
    print(f"   per-mode    = {best['per_mode']}")

    shutil.copy(best["path"], args.output)
    print(f"   copied to   = {args.output}")

    report = {"convention": args.convention, "best": best, "ranking": rows,
              "selection": "member", "scored_points": pts, "scored_on": scored_on,
              "treloar_data": which, "split": split, "out_of_hull": args.out_of_hull}
    with open(args.ranking, "w") as f:
        json.dump(report, f, indent=2)
    print(f"   ranking at  = {args.ranking}")
    return report


if __name__ == "__main__":
    main()
