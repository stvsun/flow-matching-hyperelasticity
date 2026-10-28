"""Rebuild a frozen comparison pool for another database from the SAME laws.

comparison_data.py freezes fresh, evaluation-only draws of the thirteen-family
prior against ONE training database: the surfaces live on that database's
grid and every subset's metadata carries its sha256. Two consumers depend on
that:

  * train_flow_remote.py --validation-data-dir (the frozen validation pool)
    refuses a pool whose metadata source_db_sha256 is not the training
    database's, and one on another grid;
  * experiment_v2.py (suites S0 / S1 / V) refuses pools on another grid than
    --db-path (check_pool_grid).

So a model trained on a new database (a graded grid, or another prior on the
same grid, like run C5) could not be validated or scored on the laws C3 was.
This script rebuilds the pool for the new database without drawing anything:

    python rebuild_comparison_pool.py --pool-dir OLD_DATA_DIR \\
        --db-path NEW_DB_DIR/hyperelastic_db.npz --output-dir NEW_DATA_DIR

For every law of every subset (validation, test) the family id, parameter
record, sample id and record metadata are copied; the model is reconstructed
from the parameter record (treloar_cv.reconstruct_model, which must
round-trip) and

  mu0                        model.shear_modulus() (must reproduce the stored
                             value to 1e-12 relative),
  W_normalized               re-evaluated on the NEW grid and mask, through
                             curate_treloar_principal_db.evaluate_and_filter
                             (the code path of comparison_data: max(W, 0)/mu0),
  <mode>_P_normalized        the evaluation tables at the OLD pool's path
                             lambdas (its path_configs_json), re-evaluated
                             analytically (stress_paths.compute_stress_paths)
                             and required to reproduce the stored tables to
                             --rtol (relative to the table maximum); the
                             frozen values are kept (see below),
  original_<mode>_*          the tables at the NEW database's path lambdas,
  physical_W_sha256          float32 physical W on the new mask,
  grid arrays                I1_grid, I2_grid, admissibility_mask and
                             representation of the new database, I1_2d / I2_2d
                             their meshgrid, I1_flat / I2_flat the masked
                             coordinates.

Conditioning indices, sample ids, params_json, evaluation_only and the
evaluation path configuration are copied unchanged, so the harness builds
the same cases (same case ids, folds, noise seeds, scored truth) and a
graded-grid model is scored on exactly the laws of C3. Every subset's
metadata.json gets source_db_sha256 = the new database and a "rebuilt_from"
record; manifest.json keeps the old manifest's fields and adds "rebuild"
(old manifest / pool / database hashes, both grid signatures, per-law notes).

A law that fails a grid-dependent curation filter on the new grid
(negative or capped W, non-finite stress table at the new path lambdas) stays
in the pool -- dropping it would renumber the harness case ids -- and is
listed under rebuild.grid_filter_notes; its surface is evaluated directly
(same expression). A non-finite surface is an error.

Where the evaluation points are unchanged (the evaluation tables always;
W_normalized when grid and mask are identical; original_* when the new
database's path lambdas are the frozen ones) the re-evaluation is only a
check -- it must reproduce the frozen values (tables --rtol, default 1e-7;
W 1e-12; relative to the maximum) -- and the frozen values are stored: the
tables of log / finite-difference families move by ~1e-9 relative between
two evaluations of the same law in one process (1.4e-9 measured for a
Gent-Thomas equibiaxial table on the development laptop; AVX512 np.log and
the h = 1e-7 central difference, see compare_db_variants.py).
Hence rebuilding for the database the pool was frozen against, or for
another database on the same grid (run C5's), reproduces every array bit
for bit (VandV/test_grid_identity.py); only metadata.json and manifest.json
gain the rebuild record. The largest re-evaluation deviations are recorded
(manifest rebuild.reevaluation). Nothing is ever written into
--pool-dir; an existing, non-empty --output-dir is refused.

--check-overlap (default auto): the new database's candidate laws are
regenerated from its metadata curation_args (seed, n_per_model,
lock_oversample, extra_families, ogden_convention; needs scipy.stats.qmc) and
no pool law may be among them (parameter records, as comparison_data's
deduplication). 'auto' records "not checked" with the reason when that is
impossible; 'require' raises instead; 'off' skips it.
"""
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

DB_CODE = Path(__file__).resolve().parents[1] / "hyperelastic_database"
if str(DB_CODE) not in sys.path:
    sys.path.insert(0, str(DB_CODE))

MODES = ("uniaxial", "pure_shear", "equibiaxial")
SUBSETS = ("validation", "test")


def _file_sha256(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _array_sha256(array, dtype="<f4"):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def _curation_option(args, name, default, cast):
    if name in args:
        return cast(args[args.index(name) + 1])
    return default


def _curation_list(args, name):
    if name not in args:
        return []
    out = []
    for token in args[args.index(name) + 1:]:
        if token.startswith("--"):
            break
        out.append(token)
    return out


def source_path_configs(db):
    """Stress-table configuration of a database, from its <mode>_path_lams
    (as comparison_data does); verified to reproduce the stored lambdas,
    falling back to its path_configs_json."""
    from stress_paths import path_lambdas
    cfg = {m: {"lam_min": float(db[m + "_path_lams"][0]), "lam_max": float(db[m + "_path_lams"][-1]),
               "n_pts": int(len(db[m + "_path_lams"]))} for m in MODES}
    if all(np.array_equal(path_lambdas(m, cfg), db[m + "_path_lams"]) for m in MODES):
        return cfg
    if "path_configs_json" in db:
        cfg = json.loads(str(np.asarray(db["path_configs_json"]).item()))
        if all(np.array_equal(path_lambdas(m, cfg), db[m + "_path_lams"]) for m in MODES):
            return cfg
    raise ValueError("cannot reproduce the database's stress-table lambdas from a path configuration")


def overlap_check(pool_keys, db_meta, mode="auto"):
    """No pool law among the new database's candidate draws (see module
    docstring). Returns a record; raises for mode 'require' when impossible
    and always when an overlap is found."""
    if mode == "off":
        return {"checked": False, "reason": "--check-overlap off"}
    args = [str(a) for a in (db_meta or {}).get("curation_args") or []]
    try:
        if not args:
            raise RuntimeError("the database metadata records no curation_args")
        from curate_treloar_principal_db import generate_treloar_models
        from comparison_data import parameter_key, parameter_record
        recipe = {"n_per": _curation_option(args, "--n_per_model", 200, int),
                  "seed": _curation_option(args, "--seed", 2026, int),
                  "lock_oversample": _curation_option(args, "--lock_oversample", 1, int),
                  "extra_families": _curation_list(args, "--extra_families"),
                  "ogden_convention": _curation_option(args, "--ogden_convention", "stretch", str)}
        with contextlib.redirect_stdout(io.StringIO()):
            models, _ = generate_treloar_models(**recipe)
    except Exception as exc:
        if mode == "require":
            raise RuntimeError("--check-overlap require: %s" % exc)
        return {"checked": False, "reason": "%s: %s" % (type(exc).__name__, exc)}
    seen = {parameter_key(parameter_record(m, f)) for m, f in models}
    hits = sorted(k for k in pool_keys if k in seen)
    if hits:
        raise ValueError("%d pool law(s) are among the new database's training draws, e.g. %s"
                         % (len(hits), hits[0]))
    return {"checked": True, "n_candidates": len(models), "recipe": recipe, "overlaps": 0}


def _rel_dev(new, old):
    new, old = np.asarray(new, dtype=np.float64), np.asarray(old, dtype=np.float64)
    if new.shape != old.shape:
        return float("inf")
    d = float(np.max(np.abs(new - old))) if new.size else 0.0
    return d / max(float(np.max(np.abs(old))) if old.size else 0.0, 1e-300)


def rebuild_subset(subset_dir, db, db_mask, db_x1, db_x3, src_paths, w_cap, rtol, w_rtol=1e-12):
    """Arrays, metadata and notes of one rebuilt subset (see module docstring).

    Every value is re-evaluated from the law. Where the evaluation points are
    unchanged -- the evaluation tables always, W_normalized when the grid and
    mask are identical, original_* when the database's path lambdas are the
    frozen pool's -- the frozen values are kept once the re-evaluation
    reproduces them (tables to ``rtol``, W to ``w_rtol``, both relative to the
    maximum): the stress tables of log / finite-difference families move by
    ~1e-9 relative from one evaluation to the next (compare_db_variants.py,
    AVX512 np.log), and keeping them makes a same-grid rebuild bitwise the
    frozen pool. Otherwise the re-evaluated values are stored."""
    import treloar_cv
    from curate_treloar_principal_db import evaluate_and_filter, evaluate_model_on_principal_grid
    from stress_paths import compute_stress_paths, path_lambdas
    pool = treloar_cv.load_pool(subset_dir, verify=True)
    meta_path = Path(subset_dir) / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    eval_cfg = json.loads(str(np.asarray(pool["path_configs_json"]).item()))
    for m in MODES:
        if not np.array_equal(path_lambdas(m, eval_cfg), pool[m + "_path_lams"]):
            raise ValueError("%s: path_configs_json does not reproduce %s_path_lams" % (subset_dir, m))
    same_grid = (np.array_equal(np.asarray(pool["I1_grid"]), np.asarray(db["I1_grid"]))
                 and np.array_equal(np.asarray(pool["I2_grid"]), np.asarray(db["I2_grid"]))
                 and np.array_equal(np.asarray(pool["admissibility_mask"], dtype=bool), db_mask))
    same_src = {m: ("original_" + m + "_path_lams" in pool
                    and np.array_equal(pool["original_" + m + "_path_lams"], db[m + "_path_lams"]))
                for m in MODES}
    x1, x3 = db_x1[db_mask], db_x3[db_mask]
    rows, notes = [], []
    dev = {"W_normalized": 0.0, "eval": {m: 0.0 for m in MODES}, "original": {m: 0.0 for m in MODES}}
    for i, (model, family) in enumerate(zip(pool["models"], pool["model_family"])):
        sid = str(pool["sample_ids"][i])
        rejected = []
        with contextlib.redirect_stdout(io.StringIO()):
            W, mu, fam, paths, _ = evaluate_and_filter(
                [(model, int(family))], x1, x3, w_max_over_mu0=w_cap,
                path_configs=src_paths, rejection_log=rejected)
        if len(W):
            w_row, mu0, original = W[0], float(mu[0]), {m: paths[m][0] for m in MODES}
        else:
            mu0 = float(model.shear_modulus())
            w_vals = np.asarray(evaluate_model_on_principal_grid(model, x1, x3), dtype=np.float64)
            if not np.all(np.isfinite(w_vals)):
                raise ValueError("law %s (%s): non-finite energy on the new grid" % (sid, model.name))
            w_row = np.maximum(w_vals, 0.0) / mu0
            src = compute_stress_paths(model, mu0, src_paths)
            original = {m: np.asarray(src[m]["P_normalized"], dtype=np.float64) for m in MODES}
            notes.append({"sample_id": sid, "pool_index": i, "family": model.name,
                          "curation_filter": [r["reason"] for r in rejected]})
        if abs(mu0 - float(pool["mu0"][i])) > 1e-12 * max(abs(float(pool["mu0"][i])), 1.0):
            raise ValueError("law %s: shear modulus does not reproduce" % sid)
        mu0 = pool["mu0"][i]
        if same_grid:
            d = _rel_dev(w_row, pool["W_normalized"][i])
            if not d <= w_rtol:
                raise ValueError("law %s: W on the unchanged grid does not reproduce (%.3e)" % (sid, d))
            dev["W_normalized"] = max(dev["W_normalized"], d)
            w_row = pool["W_normalized"][i]
        ev = compute_stress_paths(model, float(mu0), eval_cfg)
        tables = {}
        for m in MODES:
            d = _rel_dev(ev[m]["P_normalized"], pool[m + "_P_normalized"][i])
            if not d <= rtol:
                raise ValueError("law %s: %s evaluation table does not reproduce (%.3e)" % (sid, m, d))
            dev["eval"][m] = max(dev["eval"][m], d)
            tables[m] = pool[m + "_P_normalized"][i]
            if same_src[m]:
                old = pool["original_" + m + "_P_normalized"][i]
                d = _rel_dev(original[m], old)
                if not d <= rtol:
                    raise ValueError("law %s: original %s table does not reproduce (%.3e)" % (sid, m, d))
                dev["original"][m] = max(dev["original"][m], d)
                original[m] = old
        rows.append((w_row, mu0, tables, original))
    arrays = {"I1_grid": db["I1_grid"], "I2_grid": db["I2_grid"],
              "admissibility_mask": db["admissibility_mask"], "representation": db["representation"],
              "I1_2d": db_x1, "I2_2d": db_x3, "I1_flat": db_x1[db_mask], "I2_flat": db_x3[db_mask],
              "path_configs_json": pool["path_configs_json"],
              "evaluation_only": pool.get("evaluation_only", np.array(True)),
              "W_normalized": np.stack([r[0] for r in rows]),
              "mu0": np.asarray(pool["mu0"]),
              "model_family": np.asarray(pool["model_family"]),
              "sample_ids": pool["sample_ids"], "params_json": pool["params_json"],
              "physical_W_sha256": np.array([_array_sha256(r[0] * r[1], "<f4") for r in rows])}
    for m in MODES:
        arrays[m + "_path_lams"] = pool[m + "_path_lams"]
        arrays[m + "_P_normalized"] = np.stack([r[2][m] for r in rows])
        arrays[m + "_conditioning_indices"] = pool[m + "_conditioning_indices"]
        arrays["original_" + m + "_path_lams"] = db[m + "_path_lams"]
        arrays["original_" + m + "_P_normalized"] = np.stack([r[3][m] for r in rows])
    records = [dict(r) for r in meta.get("records", [])]
    for rec, h in zip(records, arrays["physical_W_sha256"]):
        if rec.get("physical_W_sha256") != str(h):
            rec["physical_W_sha256_frozen_grid"] = rec.get("physical_W_sha256")
            rec["physical_W_sha256"] = str(h)
    kept = {"W_normalized": bool(same_grid), "evaluation_tables": True,
            "original_tables": {m: bool(same_src[m]) for m in MODES}}
    return arrays, meta, records, notes, {"max_rel_dev": dev, "kept_frozen_values": kept}, pool


def rebuild_pool(pool_dir, db_path, output_dir, subsets=SUBSETS, rtol=1e-7, check_overlap="auto"):
    """Rebuild ``pool_dir`` (comparison_data.py layout) for ``db_path`` into
    ``output_dir``; returns the new manifest."""
    from grid_identity import db_grid_record
    pool_dir, db_path, output_dir = Path(pool_dir), Path(db_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite a comparison pool: {}".format(output_dir))
    if output_dir.resolve() == pool_dir.resolve():
        raise ValueError("--output-dir must differ from --pool-dir")
    with np.load(str(db_path), allow_pickle=False) as archive:
        db = {key: archive[key].copy() for key in archive.files}
    if str(db.get("representation", "")) != "principal_stretch":
        raise ValueError("Only principal-stretch databases are supported")
    db_meta_path = db_path.parent / "metadata.json"
    db_meta = json.loads(db_meta_path.read_text()) if db_meta_path.is_file() else {}
    db_mask = np.asarray(db["admissibility_mask"], dtype=bool)
    db_x1, db_x3 = np.meshgrid(db["I1_grid"], db["I2_grid"], indexing="ij")
    src_paths = source_path_configs(db)
    w_cap = _curation_option([str(a) for a in db_meta.get("curation_args") or []],
                             "--w_max_over_mu0", 1e30, float)
    new_grid = db_grid_record(str(db_path))
    old_manifest_path = pool_dir / "manifest.json"
    old_manifest = json.loads(old_manifest_path.read_text()) if old_manifest_path.is_file() else {}
    built, pool_keys, all_notes, eval_devs, old_grids = {}, set(), {}, {}, {}
    from comparison_data import parameter_key, parameter_record
    for subset in subsets:
        arrays, meta, records, notes, eval_dev, pool = rebuild_subset(
            pool_dir / subset, db, db_mask, db_x1, db_x3, src_paths, w_cap, rtol)
        old_grids[subset] = db_grid_record(str(pool_dir / subset / "hyperelastic_db.npz"))["signature"]
        for model, fam in zip(pool["models"], pool["model_family"]):
            pool_keys.add(parameter_key(parameter_record(model, fam)))
        built[subset] = (arrays, meta, records)
        all_notes[subset], eval_devs[subset] = notes, eval_dev
    overlap = overlap_check(pool_keys, db_meta, check_overlap)
    db_sha = _file_sha256(db_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rebuild = {"from_pool_dir": str(pool_dir.resolve()),
               "from_manifest_sha256": _file_sha256(old_manifest_path) if old_manifest_path.is_file() else None,
               "frozen_against": {"source_db_sha256": old_manifest.get("source_db_sha256"),
                                  "source_db_path": old_manifest.get("source_db_path")},
               "db_path": str(db_path.resolve()), "db_sha256": db_sha,
               "db_grid_signature": new_grid["signature"], "db_grid": {k: v for k, v in new_grid.items()
                                                                     if k not in ("x1_axis", "x2_axis")},
               "frozen_grid_signature": old_grids, "same_grid": all(v == new_grid["signature"]
                                                                    for v in old_grids.values()),
               "source_path_configs": src_paths, "w_max_over_mu0": w_cap,
               "reevaluation": eval_devs, "table_rtol": rtol, "w_rtol": 1e-12,
               "grid_filter_notes": all_notes, "overlap_check": overlap,
               "tool_sha256": _file_sha256(__file__), "numpy_version": np.__version__,
               "created_utc": created}
    manifest = dict(old_manifest)
    manifest.update({"source_db_sha256": db_sha, "source_db_path": str(db_path.resolve()),
                     "subsets": dict(old_manifest.get("subsets") or {}), "rebuild": rebuild})
    for subset, (arrays, meta, records) in built.items():
        target = output_dir / subset
        target.mkdir()
        np.savez(str(target / "hyperelastic_db.npz"), **arrays)
        new_meta = dict(meta)
        new_meta.update({"records": records, "source_db_sha256": db_sha,
                         "grid_signature": new_grid["signature"],
                         "rebuilt_from": {"pool_dir": str((pool_dir / subset).resolve()),
                                          "db_sha256": _file_sha256(pool_dir / subset / "hyperelastic_db.npz"),
                                          "metadata_sha256": (_file_sha256(pool_dir / subset / "metadata.json")
                                                              if (pool_dir / subset / "metadata.json").is_file()
                                                              else None),
                                          "frozen_source_db_sha256": meta.get("source_db_sha256"),
                                          "created_utc": created}})
        (target / "metadata.json").write_text(json.dumps(new_meta, indent=2, sort_keys=True) + "\n")
        manifest["subsets"][subset] = dict(manifest["subsets"].get(subset) or {},
                                           n_samples=int(len(arrays["sample_ids"])),
                                           sample_ids=[str(s) for s in arrays["sample_ids"]],
                                           db_sha256=_file_sha256(target / "hyperelastic_db.npz"),
                                           metadata_sha256=_file_sha256(target / "metadata.json"))
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool-dir", required=True, help="existing pool (manifest.json, validation/, test/)")
    parser.add_argument("--db-path", required=True, help="new database's hyperelastic_db.npz")
    parser.add_argument("--output-dir", required=True, help="new pool directory (must not exist or be empty)")
    parser.add_argument("--subsets", default=",".join(SUBSETS), help="comma-separated (default validation,test)")
    parser.add_argument("--rtol", type=float, default=1e-7,
                        help="re-evaluated evaluation tables vs the stored ones (relative to the maximum)")
    parser.add_argument("--check-overlap", choices=("auto", "require", "off"), default="auto")
    args = parser.parse_args(argv)
    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    bad = [s for s in subsets if s not in SUBSETS]
    if bad or not subsets:
        parser.error("--subsets: choose from %s" % ",".join(SUBSETS))
    manifest = rebuild_pool(args.pool_dir, args.db_path, args.output_dir, subsets=subsets,
                            rtol=args.rtol, check_overlap=args.check_overlap)
    r = manifest["rebuild"]
    print(json.dumps({"subsets": {k: {kk: v[kk] for kk in ("n_samples", "db_sha256")}
                                  for k, v in manifest["subsets"].items() if k in subsets},
                      "source_db_sha256": manifest["source_db_sha256"],
                      "same_grid": r["same_grid"], "db_grid_signature": r["db_grid_signature"],
                      "grid_filter_notes": {k: len(v) for k, v in r["grid_filter_notes"].items()},
                      "reevaluation": r["reevaluation"],
                      "overlap_check": r["overlap_check"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
