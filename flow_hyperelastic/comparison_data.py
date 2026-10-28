"""Freeze new, evaluation-only draws from the existing thirteen-family prior.

This does not expand the training prior.  Both subsets use the source grid and
parameter sampling recipe, and must use the trained checkpoint's normalization.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

DB_CODE = Path(__file__).resolve().parents[1] / "hyperelastic_database"
if str(DB_CODE) not in sys.path:
    sys.path.insert(0, str(DB_CODE))

from curate_treloar_principal_db import generate_treloar_models, evaluate_and_filter
from stress_paths import compute_stress_paths, path_lambdas

MODES = ("uniaxial", "pure_shear", "equibiaxial")
# Codex's evaluation-pool protocol: the stored stress tables of both subsets
# (test and validation) are 101-point paths from lambda 1.1 to 4.62 / 4.0 /
# 2.66 (uniaxial / pure shear / equibiaxial); experiment_v2 suite S0 scores
# them with conditioning indices CONDITIONING_INDICES, while S1 and V reuse
# only the pool's laws at Treloar positions. The ends are those of the
# retired LEGACY_SYNTHETIC_* arrays of treloar_data.py, not Treloar's data
# (equibiaxial 2.66 lies inside the shipped grid, whose equibiaxial reach is
# 0.10^-1/2 = 3.16). They define the frozen pool and are kept UNCHANGED: they
# do not follow a graded or extended database grid (the Treloar positions of
# T / S1 / V do; treloar_cv derives them from the grid). Other paths make a
# new pool.
EVAL_PATH_CONFIGS = {
    "uniaxial": {"lam_min": 1.1, "lam_max": 4.62, "n_pts": 101},
    "pure_shear": {"lam_min": 1.1, "lam_max": 4.0, "n_pts": 101},
    "equibiaxial": {"lam_min": 1.1, "lam_max": 2.66, "n_pts": 101},
}
CONDITIONING_INDICES = np.array([0, 11, 22, 33, 44, 55, 66, 77, 88, 100], dtype=np.int64)


def array_sha256(array, dtype="<f8"):
    arr = np.ascontiguousarray(array, dtype=dtype)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parameter_record(model, family):
    return {"family_id": int(family),
            "params": {str(k): float(v) for k, v in sorted(model.params.items())}}


def parameter_key(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def split_per_family(families, n_validation=5, seed=20260925):
    rng = np.random.default_rng(seed)
    validation, test = [], []
    families = np.asarray(families)
    for family in np.unique(families):
        idx = rng.permutation(np.flatnonzero(families == family))
        if len(idx) <= n_validation:
            raise ValueError("Each family needs validation and test samples")
        validation.extend(idx[:n_validation].tolist())
        test.extend(idx[n_validation:].tolist())
    return np.array(sorted(validation), dtype=int), np.array(sorted(test), dtype=int)


def _source_recipe(db, metadata):
    """Read the original sampling seed/count, including pre-manifest shipped DBs."""
    families, counts = np.unique(db["model_family"], return_counts=True)
    if not np.array_equal(families, np.arange(13)):
        raise ValueError("Comparison requires the shipped thirteen-family principal database")
    args = metadata.get("curation_args", [])
    def option(name, default, cast=int):
        if name in args:
            return cast(args[args.index(name) + 1])
        return default
    return (option("--seed", 2026), option("--n_per_model", int(counts.max())),
            option("--w_max_over_mu0", 1e30, float))


def create_comparison_data(db_path, output_dir, seed=20260924, split_seed=20260925,
                           n_per_family=15, n_validation=5):
    db_path, output_dir = Path(db_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Refusing to overwrite a comparison pool: {}".format(output_dir))
    if not 0 < n_validation < n_per_family:
        raise ValueError("Require 0 < n_validation < n_per_family")
    with np.load(str(db_path), allow_pickle=False) as archive:
        source = {key: archive[key].copy() for key in archive.files}
    if str(source.get("representation", "")) != "principal_stretch":
        raise ValueError("Only principal-stretch source databases are supported")
    meta_path = db_path.parent / "metadata.json"
    source_meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    original_seed, original_count, original_w_cap = _source_recipe(source, source_meta)
    # Older archives did not retain parameters. Reconstruct the exact original
    # sampling recipe rather than assuming a different seed implies no overlap.
    with contextlib.redirect_stdout(io.StringIO()):
        original_models, family_names = generate_treloar_models(
            n_per=original_count, seed=original_seed, lock_oversample=1)
    parameter_seen = {parameter_key(parameter_record(m, f)) for m, f in original_models}
    physical_source = source["W_normalized"] * source["mu0"][:, None]
    physical_seen = {array_sha256(w, "<f4") for w in physical_source}
    original_physical = set(physical_seen)
    mask = np.asarray(source["admissibility_mask"], dtype=bool)
    x1, x2 = np.meshgrid(source["I1_grid"], source["I2_grid"], indexing="ij")
    source_paths = {mode: {"lam_min": float(source[mode + "_path_lams"][0]),
                           "lam_max": float(source[mode + "_path_lams"][-1]),
                           "n_pts": int(len(source[mode + "_path_lams"]))}
                    for mode in MODES}
    # Verify the reconstructed parameter provenance against every accepted
    # source surface, modulus, family and stress table. A wrong default seed,
    # rejection cap, or source-code change must stop the experiment here.
    with contextlib.redirect_stdout(io.StringIO()):
        check_W, check_mu, check_family, check_paths, _ = evaluate_and_filter(
            original_models, x1[mask], x2[mask], w_max_over_mu0=original_w_cap,
            path_configs=source_paths)
    reconstructed = {"W_normalized": check_W, "mu0": check_mu, "model_family": check_family}
    reconstructed.update({m + "_P_normalized": check_paths[m] for m in MODES})
    identity = {}
    for key, value in reconstructed.items():
        # Compare in the archive's storage precision (current shipped archive
        # is float64). This also supports an explicitly downcast source archive.
        identical = value.shape == source[key].shape and np.array_equal(value.astype(source[key].dtype), source[key])
        identity[key] = bool(identical)
        if not identical:
            raise ValueError("Original recipe does not reconstruct source {} exactly; cannot certify parameter deduplication".format(key))
    rows, records, rejections = [], [], []
    counts = np.zeros(13, dtype=int)
    # Fixed-size deterministic batches keep resampling bounded if curation
    # rejects a draw; each batch uses the unchanged LHS parameter ranges.
    for round_index in range(20):
        with contextlib.redirect_stdout(io.StringIO()):
            candidates, names = generate_treloar_models(
                n_per=max(2 * n_per_family, 30), seed=seed + round_index * 100000,
                lock_oversample=1)
        if names != family_names:
            raise RuntimeError("The source family recipe changed")
        for candidate_index, (model, family) in enumerate(candidates):
            if counts[family] >= n_per_family:
                continue
            record = parameter_record(model, family)
            pkey = parameter_key(record)
            if pkey in parameter_seen:
                rejections.append({"round": round_index, "candidate": candidate_index,
                                   "reason": "parameter_duplicate", **record})
                continue
            rejected = []
            with contextlib.redirect_stdout(io.StringIO()):
                W, mu, fam, original_paths, _ = evaluate_and_filter(
                    [(model, family)], x1[mask], x2[mask], w_max_over_mu0=original_w_cap,
                    path_configs=source_paths, rejection_log=rejected)
            if not len(W):
                rejections.extend(rejected)
                continue
            phash = array_sha256(W[0] * mu[0], "<f4")
            if phash in physical_seen:
                rejections.append({"round": round_index, "candidate": candidate_index,
                                   "reason": "physical_W_duplicate", **record})
                continue
            eval_paths = compute_stress_paths(model, float(mu[0]), EVAL_PATH_CONFIGS)
            if not all(np.isfinite(eval_paths[m]["P_normalized"]).all() for m in MODES):
                rejections.append({"reason": "nonfinite_evaluation_path", **record})
                continue
            sid = "fresh-{}-f{:02d}-{:03d}".format(seed, family, counts[family])
            record.update({"sample_id": sid, "parameter_sha256": hashlib.sha256(pkey.encode()).hexdigest(),
                           "physical_W_sha256": phash, "round": round_index,
                           "candidate_index": candidate_index})
            rows.append((W[0], float(mu[0]), family, original_paths, eval_paths))
            records.append(record)
            parameter_seen.add(pkey)
            physical_seen.add(phash)
            counts[family] += 1
        if np.all(counts == n_per_family):
            break
    if not np.all(counts == n_per_family):
        raise RuntimeError("Could not fill all families after 20 batches: {}".format(counts.tolist()))
    families = np.array([r[2] for r in rows], dtype=np.int32)
    val_idx, test_idx = split_per_family(families, n_validation, split_seed)
    base = {key: source[key] for key in ("I1_grid", "I2_grid", "admissibility_mask", "representation")}
    base.update(I1_2d=x1, I2_2d=x2, I1_flat=x1[mask], I2_flat=x2[mask],
                path_configs_json=np.array(json.dumps(EVAL_PATH_CONFIGS, sort_keys=True)),
                evaluation_only=np.array(True))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": 1, "evaluation_only": True, "seed": seed, "split_seed": split_seed,
                "source_db_sha256": file_sha256(db_path), "source_db_path": str(db_path.resolve()),
                "source_parameter_seed": original_seed, "source_n_per_family": original_count,
                "source_w_max_over_mu0": original_w_cap, "source_reconstruction_identity": identity,
                "source_parameter_records": len(parameter_seen) - len(rows),
                "original_physical_hash_count": len(original_physical),
                "deduplication": "family/parameter JSON and float32 physical W on the full source mask",
                "normalization": "use the shipped checkpoint; never fit statistics on this pool",
                "families": family_names, "paths": EVAL_PATH_CONFIGS,
                "conditioning_indices": CONDITIONING_INDICES.tolist(), "subsets": {},
                "generator_sha256": file_sha256(__file__),
                "curation_recipe_sha256": file_sha256(DB_CODE / "curate_treloar_principal_db.py"),
                "numpy_version": np.__version__, "rejections": rejections}
    for subset, indices in (("validation", val_idx), ("test", test_idx)):
        target = output_dir / subset
        target.mkdir()
        selected = [rows[int(i)] for i in indices]
        rec = [records[int(i)] for i in indices]
        arrays = dict(base)
        arrays.update(W_normalized=np.stack([r[0] for r in selected]),
                      mu0=np.array([r[1] for r in selected]), model_family=families[indices],
                      sample_ids=np.array([r["sample_id"] for r in rec]),
                      params_json=np.array([json.dumps(r["params"], sort_keys=True) for r in rec]),
                      physical_W_sha256=np.array([r["physical_W_sha256"] for r in rec]))
        for mode in MODES:
            arrays[mode + "_path_lams"] = path_lambdas(mode, EVAL_PATH_CONFIGS)
            arrays[mode + "_P_normalized"] = np.stack([r[4][mode]["P_normalized"] for r in selected])
            arrays[mode + "_conditioning_indices"] = CONDITIONING_INDICES.copy()
            arrays["original_" + mode + "_path_lams"] = source[mode + "_path_lams"]
            arrays["original_" + mode + "_P_normalized"] = np.stack([r[3][mode][0] for r in selected])
        np.savez(str(target / "hyperelastic_db.npz"), **arrays)
        metadata = {"representation": "principal_stretch", "subset": subset,
                    "evaluation_only": True, "seed": seed, "split_seed": split_seed,
                    "n_samples": len(selected), "records": rec,
                    "source_db_sha256": manifest["source_db_sha256"]}
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        manifest["subsets"][subset] = {"n_samples": len(selected),
                                         "sample_ids": [r["sample_id"] for r in rec],
                                         "db_sha256": file_sha256(target / "hyperelastic_db.npz"),
                                         "metadata_sha256": file_sha256(target / "metadata.json")}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = create_comparison_data(args.db_path, args.output_dir)
    print(json.dumps({"subsets": result["subsets"], "source_db_sha256": result["source_db_sha256"]}, indent=2))
