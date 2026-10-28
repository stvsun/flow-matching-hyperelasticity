"""Reproducible six-cell comparison of checkpoints and stress correctors.

The shipped, control and improved checkpoints each supply ONE raw ensemble per
case. Both correctors receive exactly that ensemble after the same S3 average.
Only conditioning observations enter generation, modulus estimation or the
corrector. Primary scores use held-out points and unprojected log-mesh stress.
No ensemble member is discarded, including failed or inadmissible predictions.

Run on the compute host, after comparison_data.py and checkpoint preparation::

    python experiment_compare.py --experiment-dir RUN --db-path DB \
        --shipped-checkpoint SHIPPED --control-checkpoint CONTROL \
        --improved-checkpoint IMPROVED --device cuda

Each atomic cache has an input signature and a verified content checksum.
Interrupted runs resume only from caches matching code, data and checkpoints.

Since 2026-09-25 two inputs of this study changed upstream and are options:
``--s3-mode`` (default 'strict', the mask-aware S3 now used in production;
'legacy' = the zero-filled average this study was run with) and
``--treloar-data`` (default 'primary', Treloar's 1944 tables; 'legacy_synthetic'
= the invented arrays of treloar_data.LEGACY_SYNTHETIC_*). The 2026-09-24
study is reproduced with ``--s3-mode legacy --treloar-data legacy_synthetic``
(on the same code and checkpoints). The maintained harness is experiment_v2.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import subprocess
import time
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np


MODES = ("uniaxial", "pure_shear", "equibiaxial")
CHECKPOINTS = ("shipped", "control", "improved")
BACKENDS = ("bilinear", "mesh")
PHYSICAL_FAILURE_KEYS = ("invalid_outputs", "be_failures", "nonfinite_members",
                         "negative_energy_failures", "reference_failures",
                         "energy_path_monotonicity_failures", "raw_stress_monotonicity_failures")
SCHEMA_VERSION = 1
SYNTHETIC_CONDITIONING = np.array([0, 11, 22, 33, 44, 55, 66, 77, 88, 100])
CORRECTOR = dict(n_iters=5, lambda_anchor=1.0, lambda_iso_eq=1.0,
                 lambda_stress_uni=1.0, lambda_stress_ps=1.0,
                 lambda_stress_eq=5.0, smoothstep_lo=1.5, smoothstep_hi=2.2,
                 representation="principal_stretch", convention="path",
                 mesh_log_coords=True)


def primary_scale(suite):
    return "analytic_mu0" if suite == "synthetic" else "conditioning_mu0"


def json_safe(value):
    """Strict JSON: absent numerical results are null, never NaN/Infinity."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def canonical(value):
    return json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _unique_temp(path):
    """A temporary file next to ``path`` whose name is unique to this writer
    (the former fixed '<name>.tmp' let concurrent writers of one path replace
    each other's temporary file and crash with FileNotFoundError)."""
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    os.chmod(temp, 0o644)       # mkstemp creates 0600; keep the former file mode
    return Path(temp)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _unique_temp(path)
    try:
        temp.write_text(json.dumps(json_safe(value), indent=2, sort_keys=True,
                                   allow_nan=False) + "\n", encoding="utf-8")
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()


def save_cache(path, identity, arrays, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _unique_temp(path)
    try:
        with open(temp, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(str(temp), str(path))
    finally:
        if temp.exists():
            temp.unlink()
    atomic_json(path.with_suffix(".json"), {
        "schema_version": SCHEMA_VERSION, "signature": signature(identity),
        "identity": identity, "sha256": sha256_file(path), "metadata": metadata,
    })


def load_cache(path, identity):
    """A missing, corrupt, stale or partially written cache is a cache miss."""
    path = Path(path)
    try:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["signature"] != signature(identity) or meta["sha256"] != sha256_file(path):
            return None
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in data.files}
        return arrays, meta["metadata"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def code_fingerprint():
    here = Path(__file__).resolve().parent
    # Include transitive local inference/normalization/admissibility dependencies.
    return {p.name: sha256_file(p) for p in sorted(here.glob("*.py"))}


def conditioning_targets(case):
    return {mode: {"stretch": case["paths"][mode]["stretch"][case["paths"][mode]["conditioning_indices"]],
                   "stress": case["paths"][mode]["stress"][case["paths"][mode]["conditioning_indices"]]}
            for mode in MODES}


def estimate_conditioning_mu0(targets):
    """Freeze the existing joint NH estimator using conditioning points only."""
    from experimental_data import estimate_mu0_nh_fit, estimate_mu0_legacy
    values = [estimate_mu0_nh_fit(targets[m]["stretch"], targets[m]["stress"], mode=m)
              for m in MODES]
    values = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
    if values:
        return float(np.mean(values))
    lam = np.concatenate([targets[m]["stretch"] for m in MODES])
    stress = np.concatenate([targets[m]["stress"] for m in MODES])
    result = float(estimate_mu0_legacy(lam, stress))
    if not np.isfinite(result) or result <= 0:
        raise ValueError("Conditioning observations do not determine a positive modulus")
    return result


def load_cases(test_path, smoke=False, treloar_data="primary"):
    """``treloar_data``: 'primary' (default; treloar_data.TRELOAR_*, the in-grid
    1944 tables) or 'legacy_synthetic' (the arrays of the 2026-09-24 study)."""
    from treloar_data import treloar_dict
    if treloar_data not in ("primary", "legacy_synthetic"):
        raise ValueError("treloar_data must be 'primary' or 'legacy_synthetic'")
    treloar = treloar_dict(treloar_data)
    paths = {m: {"stretch": np.asarray(treloar[m]["stretch"], dtype=float),
                 "stress": np.asarray(treloar[m]["stress"], dtype=float),
                 "conditioning_indices": np.arange(0, len(treloar[m]["stretch"]), 3)} for m in MODES}
    template = {"suite": "treloar", "paths": paths, "family": "experimental"}
    frozen_mu = estimate_conditioning_mu0(conditioning_targets(template))
    cases = []
    for scale_name, mu in (("conditioning_mu0", frozen_mu), ("legacy_mu0", 0.309)):
        for seed in ((2026,) if smoke else (2026, 2027, 2028)):
            case = dict(template, case_id="treloar_%s_seed%d" % (scale_name, seed),
                        seed=seed, mu0=mu, scale=scale_name, n_members=2 if smoke else 200)
            cases.append(case)
    with np.load(test_path, allow_pickle=False) as data:
        n_cases = len(data["sample_ids"])
        if not smoke and n_cases != 130:
            raise ValueError("Expected 130 fresh synthetic test materials, got %d" % n_cases)
        for index in range(min(n_cases, 2) if smoke else n_cases):
            mu = float(data["mu0"][index])
            path_data = {}
            for mode in MODES:
                cond = np.asarray(data[mode + "_conditioning_indices"], dtype=int)
                if not np.array_equal(cond, SYNTHETIC_CONDITIONING):
                    raise ValueError("Fresh test conditioning indices do not match the frozen protocol")
                lams = np.asarray(data[mode + "_path_lams"], dtype=float)
                if len(lams) != 101:
                    raise ValueError("Fresh test paths must contain 101 points")
                path_data[mode] = {"stretch": lams,
                                   "stress": np.asarray(data[mode + "_P_normalized"][index], dtype=float) * mu,
                                   "conditioning_indices": cond}
            case = dict(case_id="synthetic_%03d" % index, sample_id=str(data["sample_ids"][index]),
                        suite="synthetic", family=int(data["model_family"][index]),
                        seed=20260926, paths=path_data, true_mu0=mu,
                        mu0=mu, scale="analytic_mu0", n_members=2 if smoke else 32)
            cases.append(case)
    return cases


def symmetrize_s3(W, axis1, axis3, mask, mode="strict"):
    """Production S3 average, shared without changes by all six cells.

    Reuse the existing implementation to avoid introducing a third intervention
    through a changed interpolator or mask policy during this comparison.
    ``mode``: 'strict' (default, the production S3 since 2026-09-25) or
    'legacy' (the zero-filled average of the 2026-09-24 study, bitwise).
    """
    from generate_rubber_ensemble import _apply_s3_symmetrise
    l1, l3 = np.meshgrid(axis1, axis3, indexing="ij")
    return _apply_s3_symmetrise(W, l1, l3, mask, mode=mode)


def isotonic_curve(values):
    """Unweighted pool-adjacent-violators; invalid curves remain invalid."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        return values.copy()
    levels, sizes = [], []
    for value in values:
        levels.append(float(value)); sizes.append(1)
        while len(levels) >= 2 and levels[-2] > levels[-1]:
            count = sizes[-2] + sizes[-1]
            pooled = (levels[-2] * sizes[-2] + levels[-1] * sizes[-1]) / count
            levels[-2:] = [pooled]; sizes[-2:] = [count]
    return np.repeat(levels, sizes)


def curve_metrics(curves, truth):
    """Strict ensemble metrics: an invalid member invalidates aggregate scores."""
    curves = np.asarray(curves, dtype=float)
    truth = np.asarray(truth, dtype=float)
    out = {"n_members": int(curves.shape[0]), "n_points": int(truth.size),
           "invalid_members": int(np.sum(~np.all(np.isfinite(curves), axis=1)))}
    keys = ("nrmse_pct", "max_error", "max_error_pct", "coverage50", "coverage90",
            "width50", "width90", "width50_pct", "width90_pct")
    if truth.size == 0 or not np.isfinite(curves).all() or not np.isfinite(truth).all():
        out.update({key: None for key in keys})
        return out
    mean = np.mean(curves, axis=0)
    scale = max(float(np.ptp(truth)), 1e-12)
    error = mean - truth
    out.update(nrmse_pct=float(100 * np.sqrt(np.mean(error ** 2)) / scale),
               max_error=float(np.max(np.abs(error))),
               max_error_pct=float(100 * np.max(np.abs(error)) / scale))
    for level in (50, 90):
        low, high = np.percentile(curves, [50 - level / 2, 50 + level / 2], axis=0)
        out["coverage%d" % level] = float(np.mean((truth >= low) & (truth <= high)))
        out["width%d" % level] = float(np.mean(high - low))
        out["width%d_pct" % level] = float(100 * np.mean(high - low) / scale)
    return out


def physical_metrics(W, mask, x1, x3):
    """Report the filter and independently evaluate BE for every finite member.

    The existing filter short-circuits on negativity/monotonicity; counting its
    BE rejection reason alone would hide BE failures in those same members.
    """
    from admissibility import (filter_admissibility, check_baker_ericksen_pairwise,
                               check_gradient_monotonicity, _path_pixels, _monotone_path_ok)
    from stress_formulas import reference_pixel
    valid, stats = filter_admissibility(W, mask, x1[mask], x3[mask],
                                         representation="principal_stretch", X1_2d=x1, X2_2d=x3)
    finite = np.all(np.isfinite(W[:, mask]), axis=1)
    be_failures, be_fractions = 0, []
    independent = dict(negative_energy_failures=0, reference_failures=0,
                       energy_path_monotonicity_failures=0, axis_convexity_diagnostic_failures=0)
    axis1, axis3 = x1[:, 0], x3[0, :]
    ref_i, ref_j = reference_pixel(mask, axis1, axis3, "principal_stretch")
    paths = [_path_pixels(mask, axis1, axis3, mode, "principal_stretch") for mode in MODES]
    paths = [p for p in paths if len(p) >= 4]
    for surface in W[finite]:
        scale = max(float(np.abs(surface[mask]).max()), 1e-6)
        independent["negative_energy_failures"] += int(np.any(surface[mask] < -0.01 * scale))
        independent["reference_failures"] += int(abs(surface[ref_i, ref_j]) > 0.1 * scale)
        independent["energy_path_monotonicity_failures"] += int(not all(
            _monotone_path_ok(np.array([surface[i, j] for i, j in points]), scale) for points in paths))
        # This old axis-wise second-difference test is only a diagnostic; it is
        # not a necessary constitutive stability condition and is not gated.
        independent["axis_convexity_diagnostic_failures"] += int(check_gradient_monotonicity(surface, mask, 0.05 * scale))
        fails, _, fraction = check_baker_ericksen_pairwise(
            surface, mask, x1, x3, "principal_stretch", tol_rel=0.02)
        be_failures += int(fails)
        be_fractions.append(float(fraction))
    return {"n_members": len(W), "nonfinite_members": int(np.sum(~finite)),
            "invalid_outputs": int(len(W) - len(valid)), "be_failures": be_failures,
            "be_unevaluable": int(np.sum(~finite)), "be_fraction_mean": float(np.mean(be_fractions)) if be_fractions else None,
            "filter_reject_reasons": stats["reject_reasons"],
            "be_tol_relative": 0.02, "invalid_members_are_retained": True,
            "independent_checks": True, "axis_convexity_is_acceptance_criterion": False,
            **independent}


def evaluate_surfaces(W, prior, case, operator, mask, x1, x3):
    rows, payload, domains = [], {}, {}
    physics = physical_metrics(W, mask, x1, x3)
    raw_nonmono = np.zeros(len(W), dtype=bool)
    raw_nonmono_by_mode = {}
    for mode in MODES:
        path = case["paths"][mode]
        query = operator.stress(mode, path["stretch"], convention="path")
        curves = np.asarray(query.apply(W), dtype=float)
        curves[~np.all(np.isfinite(W[:, mask]), axis=1)] = np.nan
        keep = np.asarray(query.keep_indices, dtype=int)
        conditioned = np.isin(keep, path["conditioning_indices"])
        unused = ~conditioned
        eligible = path["stretch"][keep] >= 1.1 if case.get("suite") == "treloar" else np.ones(len(keep), dtype=bool)
        heldout = unused & eligible
        projected = np.array([isotonic_curve(curve) for curve in curves])
        truth = path["stress"][keep]
        payload[mode + "_curves_raw"] = curves
        payload[mode + "_curves_isotonic"] = projected
        payload[mode + "_keep_indices"] = keep
        payload[mode + "_truth"] = truth
        payload[mode + "_stretch"] = path["stretch"][keep]
        payload[mode + "_conditioning_indices"] = path["conditioning_indices"]
        domains[mode] = {"kept_original_indices": keep,
                         "excluded_original_indices": query.excluded_indices,
                         "heldout_original_indices": keep[heldout],
                         "excluded_below_threshold_original_indices": keep[unused & ~eligible],
                         "heldout_min_stretch": 1.1 if case.get("suite") == "treloar" else None,
                         "conditioning_original_indices": path["conditioning_indices"]}
        finite = np.isfinite(curves).all(axis=1)
        tol = 1e-8 * max(float(np.max(np.abs(truth))) if truth.size else 0.0, 1.0)
        for projection, predictions in (("raw", curves), ("isotonic", projected)):
            nonmono = np.any(np.diff(predictions, axis=1) < -tol, axis=1) if predictions.shape[1] > 1 else np.zeros(len(W), bool)
            if projection == "raw":
                raw_nonmono |= nonmono & finite
                raw_nonmono_by_mode[mode] = int(np.sum(nonmono & finite))
            for split, select in (("heldout", heldout), ("conditioning", conditioned)):
                row = curve_metrics(predictions[:, select], truth[select])
                row.update(mode=mode, projection=projection, split=split,
                           monotonicity_failures=int(np.sum(nonmono & finite)),
                           monotonicity_unevaluable=int(np.sum(~finite)))
                rows.append(row)
    numerator = np.linalg.norm((W - prior)[:, mask], axis=1)
    denominator = np.maximum(np.linalg.norm(prior[:, mask], axis=1), 1e-12)
    correction = numerator / denominator
    physics["relative_correction_mean"] = float(np.mean(correction))
    physics["relative_correction_max"] = float(np.max(correction))
    physics["raw_stress_monotonicity_failures"] = int(np.sum(raw_nonmono))
    physics["raw_stress_monotonicity_failures_by_mode"] = raw_nonmono_by_mode
    return rows, payload, domains, physics


def checkpoint_generation(checkpoint, db_path, case, device, steps):
    import torch
    import generate_flow
    targets = conditioning_targets(case)
    experiments = [dict(mode=mode, stress_type="nominal", **targets[mode]) for mode in MODES]
    # Network construction consumes RNG even though checkpoint weights replace
    # its initialization. Warm the run-local loader cache BEFORE reseeding so a
    # resumed raw case samples identical noise whether the model was cached or
    # newly constructed. generate_ensemble calls this same positional cache key.
    generate_flow.load_checkpoint(checkpoint, device)
    np.random.seed(case["seed"])
    torch.manual_seed(case["seed"])
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(case["seed"])
    result = generate_flow.generate_ensemble(
        checkpoint, db_path, experiments, n_samples=case["n_members"], n_steps=steps,
        sampling_method="conditioned", smooth_sigma=0.0,
        mu0_method="nh_fit", mu0_override=case["mu0"],
        projection_mode="relaxed", projection_alpha_min=0.3,
        projection_alpha_max=1.0, final_hard_obs=True,
        mask_initial_noise=True, device=device, verbose=False)
    return result["W_all"], result["sampling_config"]


def correct_surfaces(prior, targets, axes, mask, backend, device, config):
    from inference_corrector import apply_inference_corrector
    finite = np.all(np.isfinite(prior[:, mask]), axis=1)
    output = prior.copy()
    info = {"retained_invalid_input_indices": np.flatnonzero(~finite).tolist()}
    if finite.any():
        corrected, diagnostics = apply_inference_corrector(
            prior[finite], axes[0], axes[1], mask, targets,
            backend=backend, device=device, verbose=False, **config)
        output[finite] = corrected
        info.update(diagnostics)
    return output, info


def strict_mean(values):
    if not values or any(v is None or not np.isfinite(v) for v in values):
        return None
    return float(np.mean(values))


def aggregate_results(records):
    aggregate = []
    keys = ("suite", "scale", "checkpoint", "backend", "mode", "projection", "split")
    groups = {}
    for record in records:
        for row in record["metrics"]:
            merged = dict(row, **{k: record[k] for k in ("suite", "scale", "checkpoint", "backend")})
            groups.setdefault(tuple(merged[k] for k in keys), []).append(merged)
    metrics = ("nrmse_pct", "max_error", "max_error_pct", "coverage50", "coverage90",
               "width50", "width90", "width50_pct", "width90_pct")
    for key, values in sorted(groups.items()):
        row = dict(zip(keys, key))
        row["n_cases"] = len(values)
        for metric in metrics:
            row[metric] = strict_mean([v[metric] for v in values])
        row["invalid_members"] = sum(v["invalid_members"] for v in values)
        row["monotonicity_failures"] = sum(v["monotonicity_failures"] for v in values)
        aggregate.append(row)
    return aggregate


def comparison_effects(aggregate, records, smoke=False):
    lookup = {(r["suite"], r["scale"], r["checkpoint"], r["backend"], r["mode"]): r
              for r in aggregate if r["projection"] == "raw" and r["split"] == "heldout"}
    comparisons = [("matched_vs_bilinear_" + c, (c, "bilinear"), (c, "mesh")) for c in CHECKPOINTS]
    comparisons += [("improved_vs_control_" + b, ("control", b), ("improved", b)) for b in BACKENDS]
    comparisons += [("extra_training_control_vs_shipped_" + b, ("shipped", b), ("control", b)) for b in BACKENDS]
    comparisons += [("combined_vs_shipped", ("shipped", "bilinear"), ("improved", "mesh"))]
    effects = []
    for name, baseline, candidate in comparisons:
        row = {"comparison": name, "effect_kind": "paired_comparison", "baseline": baseline, "candidate": candidate}
        for suite in ("treloar", "synthetic"):
            for mode in MODES:
                a = lookup.get((suite, primary_scale(suite)) + baseline + (mode,), {}).get("nrmse_pct")
                b = lookup.get((suite, primary_scale(suite)) + candidate + (mode,), {}).get("nrmse_pct")
                row[suite + "_" + mode + "_delta_pp"] = None if a is None or b is None else b - a
        for metric in PHYSICAL_FAILURE_KEYS:
            for suite in ("treloar", "synthetic"):
                counts = []
                for cell in (baseline, candidate):
                    counts.append(sum(r["physics"][metric] for r in records
                                      if (r["checkpoint"], r["backend"]) == cell and
                                      r["scale"] == primary_scale(suite) and r["suite"] == suite))
                row[suite + "_" + metric + "_delta"] = counts[1] - counts[0]
        for suite in ("treloar", "synthetic"):
            for mode in MODES:
                counts = []
                for cell in (baseline, candidate):
                    counts.append(sum(r["physics"]["raw_stress_monotonicity_failures_by_mode"][mode]
                                      for r in records if (r["checkpoint"], r["backend"]) == cell and
                                      r["scale"] == primary_scale(suite) and r["suite"] == suite))
                row[suite + "_" + mode + "_monotonicity_delta"] = counts[1] - counts[0]
        eq = row["treloar_equibiaxial_delta_pp"]
        others = [row["treloar_" + m + "_delta_pp"] for m in ("uniaxial", "pure_shear")]
        fresh = [row["synthetic_" + m + "_delta_pp"] for m in MODES]
        row["acceptance_criteria"] = {
            "treloar_equibiaxial_improved_at_least_0_5pp": eq is not None and eq <= -0.5,
            "other_treloar_modes_regress_at_most_0_5pp": all(v is not None and v <= 0.5 for v in others),
            "fresh_mean_nrmse_improved": all(v is not None for v in fresh) and sum(v for v in fresh if v is not None) < 0,
            "no_additional_invalid_outputs": all(row[s + "_invalid_outputs_delta"] <= 0 for s in ("treloar", "synthetic")),
            "no_increased_be_failures": all(row[s + "_be_failures_delta"] <= 0 for s in ("treloar", "synthetic")),
            "no_additional_nonfinite_members": all(row[s + "_nonfinite_members_delta"] <= 0 for s in ("treloar", "synthetic")),
            "no_additional_negative_energy_failures": all(row[s + "_negative_energy_failures_delta"] <= 0 for s in ("treloar", "synthetic")),
            "no_additional_reference_failures": all(row[s + "_reference_failures_delta"] <= 0 for s in ("treloar", "synthetic")),
            "no_additional_energy_path_monotonicity_failures": all(row[s + "_energy_path_monotonicity_failures_delta"] <= 0 for s in ("treloar", "synthetic")),
            "no_additional_raw_stress_monotonicity_failures": all(row[s + "_" + m + "_monotonicity_delta"] <= 0 for s in ("treloar", "synthetic") for m in MODES),
        }
        row["accepted"] = bool(not smoke and all(row["acceptance_criteria"].values()))
        row["smoke_only"] = bool(smoke)
        effects.append(row)
    interaction = {"comparison": "training_x_corrector_interaction", "effect_kind": "interaction",
                   "definition": "(improved_mesh - control_mesh) - (improved_bilinear - control_bilinear)",
                   "accepted": None, "acceptance_criteria": {}, "smoke_only": bool(smoke)}
    by_name = {row["comparison"]: row for row in effects}
    mesh_gain = by_name["improved_vs_control_mesh"]
    bilinear_gain = by_name["improved_vs_control_bilinear"]
    for key in mesh_gain:
        if key.endswith("_delta_pp") or key.endswith("_delta"):
            a, b = mesh_gain[key], bilinear_gain[key]
            interaction[key] = None if a is None or b is None else a - b
    effects.append(interaction)
    return effects


def write_csv(path, rows):
    if not rows:
        return
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: canonical(value) if isinstance(value, (dict, list, tuple)) else value
                         for key, value in row.items()} for row in rows)


def write_plots(out_dir, aggregate, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = [(c, b) for c in CHECKPOINTS for b in BACKENDS]
    labels = [c + "\n" + b for c, b in cells]
    for suite in ("treloar", "synthetic"):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
        for ax, mode in zip(axes, MODES):
            selected = {(r["checkpoint"], r["backend"]): r for r in aggregate
                        if r["suite"] == suite and r["scale"] == primary_scale(suite) and
                        r["projection"] == "raw" and r["split"] == "heldout" and r["mode"] == mode}
            values = [selected.get(cell, {}).get("nrmse_pct") for cell in cells]
            ax.bar(np.arange(6), [np.nan if v is None else v for v in values],
                   color=["#9bb9d5", "#245d87"] * 3)
            ax.set_xticks(np.arange(6)); ax.set_xticklabels(labels, fontsize=8)
            ax.set_title(mode.replace("_", " ")); ax.set_ylabel("Held-out NRMSE (%)")
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle(suite.title() + ": unprojected log-mesh stress")
        fig.savefig(out_dir / (suite + "_six_cells.png"), dpi=180)
        plt.close(fig)
    # A directly inspectable uncertainty-band plot for the first primary Treloar seed.
    primary = [r for r in records if r["suite"] == "treloar" and r["scale"] == "conditioning_mu0" and r["seed"] == 2026]
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), constrained_layout=True)
    for column, backend in enumerate(BACKENDS):
        for row_index, mode in enumerate(MODES):
            ax = axes[row_index, column]
            for record in primary:
                if record["backend"] != backend:
                    continue
                with np.load(record["score_cache"], allow_pickle=False) as cache:
                    curves = cache[mode + "_curves_raw"]
                    x, truth = cache[mode + "_stretch"], cache[mode + "_truth"]
                    if np.isfinite(curves).all():
                        low, high = np.percentile(curves, [5, 95], axis=0)
                        line, = ax.plot(x, curves.mean(axis=0), label=record["checkpoint"])
                        ax.fill_between(x, low, high, alpha=0.12, color=line.get_color())
                    else:
                        ax.plot([], [], label=record["checkpoint"] + " (invalid)")
                    if record["checkpoint"] == "shipped":
                        cond = np.isin(cache[mode + "_keep_indices"], cache[mode + "_conditioning_indices"])
                        scored = (~cond) & (x >= 1.1)
                        ax.scatter(x[scored], truth[scored], s=15, c="black", marker="x", label="scored held out")
                        below = (~cond) & (x < 1.1)
                        ax.scatter(x[below], truth[below], s=12, c="gray", marker=".", label="unused, below cutoff")
                        ax.scatter(x[cond], truth[cond], s=15, facecolors="none", edgecolors="black", label="conditioning")
            ax.set_title(mode.replace("_", " ") + " / " + backend)
            ax.set_xlabel("Stretch"); ax.set_ylabel("Nominal stress (MPa)"); ax.legend(fontsize=7)
    fig.savefig(out_dir / "treloar_curves_90pct.png", dpi=180)
    plt.close(fig)


def write_report(out_dir, records, manifest, smoke=False, complete=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    aggregate = aggregate_results(records)
    effects = comparison_effects(aggregate, records, smoke=smoke or not complete)
    result = {"schema_version": SCHEMA_VERSION, "complete": complete,
              "smoke_only": smoke, "manifest": manifest, "aggregate": aggregate,
              "effects": effects, "records": records}
    atomic_json(out_dir / "results.json", result)
    write_csv(out_dir / "aggregate.csv", aggregate)
    per_case = []
    for record in records:
        for row in record["metrics"]:
            merged = dict(row, **{k: record[k] for k in ("case_id", "checkpoint", "backend", "suite", "scale", "family", "seed")})
            merged.update({k: record[k] for k in ("generation_and_s3_seconds", "corrector_seconds", "evaluation_seconds")})
            merged.update({k: record["physics"][k] for k in ("nonfinite_members", "invalid_outputs", "be_failures",
                                                            "be_unevaluable", "be_fraction_mean", "relative_correction_mean", "relative_correction_max")})
            merged.update({k: record["physics"][k] for k in PHYSICAL_FAILURE_KEYS})
            merged["axis_convexity_diagnostic_failures"] = record["physics"]["axis_convexity_diagnostic_failures"]
            per_case.append(merged)
    write_csv(out_dir / "per_case.csv", per_case)
    write_csv(out_dir / "effects.csv", effects)
    lines = ["# Checkpoint and corrector comparison", "",
             "Status: %s%s." % ("complete" if complete else "partial; resumable", " (smoke test; no acceptance claim)" if smoke else ""), "",
             "Primary scores use unprojected log-mesh path stress at held-out observations (Treloar λ ≥ 1.1). "
             "Conditioning uses every third Treloar point and the frozen 10/101 synthetic indices. "
             "Treloar modulus estimation and both correctors see conditioning observations only; synthetic cases use their analytical shear modulus. "
             "S3 averaging is shared, and both correctors receive identical raw members. "
             "Invalid members remain in all caches; any nonfinite member makes ensemble metrics unavailable. "
             "Out-of-hull path indices are explicitly recorded rather than extrapolated.", "",
             "NRMSE = 100 × RMSE / held-out stress range; max error is reported in MPa and as a percentage of that range. "
             "Coverage and width use central 50% and 90% empirical intervals. "
             "Isotonic-projected results and the 0.309 MPa Treloar modulus are secondary only.", "",
             "| Suite | Checkpoint | Corrector | Uniaxial NRMSE % | Pure shear NRMSE % | Equibiaxial NRMSE % |", "|---|---|---|---:|---:|---:|"]
    for suite in ("treloar", "synthetic"):
        for checkpoint, backend in itertools.product(CHECKPOINTS, BACKENDS):
            values = []
            for mode in MODES:
                match = [r for r in aggregate if r["suite"] == suite and r["scale"] == primary_scale(suite) and
                         r["checkpoint"] == checkpoint and r["backend"] == backend and r["mode"] == mode and
                         r["projection"] == "raw" and r["split"] == "heldout"]
                val = match[0]["nrmse_pct"] if match else None
                values.append("unavailable" if val is None else "%.3f" % val)
            lines.append("| %s | %s | %s | %s |" % (suite, checkpoint, backend, " | ".join(values)))
    lines += ["", "## Paired effects and acceptance", "",
              "Negative error differences favour the candidate. Acceptance requires at least 0.5 percentage-point "
              "Treloar equibiaxial improvement, at most 0.5-point regression in either other mode, improved fresh synthetic mean NRMSE, "
              "and no additional invalid outputs or BE failures.", ""]
    for effect in effects:
        if effect["effect_kind"] == "interaction":
            values = [effect.get("treloar_" + m + "_delta_pp") for m in MODES]
            display = ", ".join("unavailable" if v is None else "%+.3f" % v for v in values)
            lines.append("- **Training × corrector interaction:** %s. Treloar NRMSE differences of differences "
                         "(uniaxial, pure shear, equibiaxial): %s percentage points. A negative value means "
                         "the training improvement is larger with the matched corrector." % (effect["definition"], display))
            continue
        status = "passes" if effect["accepted"] else "does not establish acceptance"
        failed = [k for k, v in effect["acceptance_criteria"].items() if not v]
        lines.append("- **%s:** %s. Criteria not met: %s." %
                     (effect["comparison"], status, ", ".join(failed) if failed else ("none; smoke/partial run" if smoke or not complete else "none")))
    lines += ["", "## Physical diagnostics and cost", "",
              "Strict admissibility is reported independently of prediction accuracy. BE is checked on every finite member, "
              "including those rejected earlier for a different reason. Negativity, reference energy and energy-path monotonicity "
              "are also counted independently, and no increase in any category or any mode's raw-stress monotonicity failures is allowed. "
              "Axis-wise discrete convexity is a diagnostic only, not a necessary stability condition. "
              "The S3/flow cost is shared by the two backends and must not be counted twice.", "",
              "| Suite | Checkpoint | Corrector | Invalid outputs | BE failures | Nonfinite | Mean correction / prior norm | Corrector seconds |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for suite in ("treloar", "synthetic"):
        for checkpoint, backend in itertools.product(CHECKPOINTS, BACKENDS):
            subset = [r for r in records if r["suite"] == suite and r["scale"] == primary_scale(suite)
                      and r["checkpoint"] == checkpoint and r["backend"] == backend]
            if not subset:
                continue
            counts = [sum(r["physics"][k] for r in subset) for k in ("invalid_outputs", "be_failures", "nonfinite_members")]
            correction = strict_mean([r["physics"]["relative_correction_mean"] for r in subset])
            lines.append("| %s | %s | %s | %d | %d | %d | %s | %.2f |" %
                         (suite, checkpoint, backend, counts[0], counts[1], counts[2],
                          "unavailable" if correction is None else "%.5f" % correction,
                          sum(r["corrector_seconds"] for r in subset)))
    lines += ["", "All per-case metrics, correction sizes, runtimes, physical failure counts, source identities and "
              "curve-domain indices are in `results.json`; `per_case.csv` and `aggregate.csv` provide tabular exports. "
              "Caches retain raw, S3, corrected surfaces and unprojected/projected curves.", ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    if complete:
        write_manuscript_wording(out_dir, aggregate, effects, smoke)
        write_plots(out_dir, aggregate, records)


def write_manuscript_wording(out_dir, aggregate, effects, smoke):
    """Draft language populated only from this run; never promotes smoke results."""
    paragraphs = ["# Suggested manuscript wording", ""]
    if smoke:
        paragraphs += ["This was a reduced software smoke test. Its numerical results must not be used as material-validation evidence.", ""]
        (out_dir / "manuscript_wording.md").write_text("\n".join(paragraphs), encoding="utf-8")
        return
    paragraphs += [
        "We compared three checkpoints (the shipped model, a control fine-tune, and an improved fine-tune) "
        "with two inference correctors: the previous bilinear operator and an operator matching the deployed "
        "constitutive mesh's recovered gradients. Within each checkpoint and case, both correctors received "
        "identical generated surfaces and the same S3 postprocessing. The flow used 50 midpoint steps "
        "(100 vector-field evaluations per member). Corrector weights and iteration counts were fixed across cells.", "",
        "Treloar observations were split before inference: every third point in each deformation mode was used "
        "for conditioning, modulus estimation and correction, and the remaining in-domain points with λ ≥ 1.1 were held out "
        "for scoring. We used three independent ensembles of 200 members. A secondary analysis fixed the shear "
        "modulus to 0.309 MPa. Generalization was tested on 130 newly sampled analytical materials, with 32 "
        "members per material, the known analytical modulus, 10 conditioning points and 91 held-out points "
        "on each of three loading paths. Primary predictions used unprojected log-mesh path stress; isotonic "
        "projection was assessed separately. Invalid members were retained and out-of-domain indices were reported explicitly.", "",
    ]
    if not smoke:
        selected = {(r["checkpoint"], r["backend"], r["mode"]): r for r in aggregate
                    if r["suite"] == "treloar" and r["scale"] == "conditioning_mu0" and
                    r["projection"] == "raw" and r["split"] == "heldout"}
        def formatted(cell, metric):
            values = [selected.get(cell + (m,), {}).get(metric) for m in MODES]
            return ", ".join("unavailable" if v is None else "%.3f" % v for v in values)
        paragraphs += [
            "For uniaxial, pure-shear and equibiaxial loading respectively, mean held-out Treloar NRMSE "
            "was %s%% for the shipped model with the bilinear corrector and %s%% for the improved model "
            "with the matched corrector. NRMSE is normalized by each held-out stress range." %
            (formatted(("shipped", "bilinear"), "nrmse_pct"), formatted(("improved", "mesh"), "nrmse_pct")), "",
            "The corresponding empirical 90%% interval coverages were %s and %s (fractions of held-out points). "
            "These are observed ensemble coverage rates, not a guarantee of Bayesian calibration." %
            (formatted(("shipped", "bilinear"), "coverage90"), formatted(("improved", "mesh"), "coverage90")), "",
        ]
        combined = [e for e in effects if e["comparison"] == "combined_vs_shipped"][0]
        if combined["accepted"]:
            paragraphs += ["The combined intervention met the prespecified criteria: at least a 0.5-percentage-point "
                           "equibiaxial NRMSE reduction, no regression larger than 0.5 points in the other two Treloar modes, "
                           "a reduction in fresh-synthetic mean NRMSE, and no increase in invalid outputs or Baker-Ericksen failures.", ""]
        else:
            paragraphs += ["The combined intervention did not satisfy all prespecified acceptance criteria. "
                           "The full six-cell results and paired effects are reported to distinguish the effect of "
                           "training changes from that of the inference operator; a better fit in one loading mode "
                           "does not by itself establish an overall improvement.", ""]
    paragraphs += [
        "Matching the inference operator addresses a discrepancy between the correction loss and the reported mesh stress. "
        "It does not establish that recovered mesh gradients are the exact derivative of the interpolated energy, "
        "nor does checking Baker-Ericksen inequalities prove rank-one convexity, polyconvexity or strong ellipticity. "
        "The evidence concerns the tested isotropic hyperelastic laws and loading paths; it does not establish rate-dependent, "
        "history-dependent or arbitrary out-of-domain polymer response.", "",
    ]
    (out_dir / "manuscript_wording.md").write_text("\n".join(paragraphs), encoding="utf-8")


def run(args):
    import torch
    import scipy
    import generate_flow
    from mesh_stress_operator import MeshStressOperator
    # Reuse the currently active checkpoint across cases without retaining three
    # models on the GPU. This cache is process-local and does not modify files.
    generate_flow.load_checkpoint = lru_cache(maxsize=1)(generate_flow.load_checkpoint)
    root = Path(args.experiment_dir).resolve()
    test_path = root / "data" / "test" / "hyperelastic_db.npz"
    checkpoints = {name: Path(getattr(args, name + "_checkpoint")).resolve() for name in CHECKPOINTS}
    for path in [Path(args.db_path), test_path] + list(checkpoints.values()):
        if not path.is_file():
            raise FileNotFoundError(str(path))
    with np.load(args.db_path, allow_pickle=False) as db:
        mask = np.asarray(db["admissibility_mask"], dtype=bool)
        axis1, axis3 = np.asarray(db["I1_grid"], dtype=float), np.asarray(db["I2_grid"], dtype=float)
        x1, x3 = np.meshgrid(axis1, axis3, indexing="ij")
        if not np.array_equal(x1, db["I1_2d"]) or not np.array_equal(x3, db["I2_2d"]):
            raise ValueError("Database axes and stored grid coordinates differ; exact mesh geometry is required")
    s3_mode = getattr(args, "s3_mode", "strict")
    cases = load_cases(test_path, smoke=args.smoke, treloar_data=getattr(args, "treloar_data", "primary"))
    steps = 2 if args.smoke else 50
    config = dict(CORRECTOR)
    if args.smoke:
        config["n_iters"] = 1
    source_code = code_fingerprint()
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).parent), universal_newlines=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    environment = {"device": args.device, "python": platform.python_version(),
                   "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
                   "cuda": torch.version.cuda,
                   "device_name": torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") else platform.machine()}
    manifest = {"schema_version": SCHEMA_VERSION, "db_sha256": sha256_file(args.db_path),
                "test_sha256": sha256_file(test_path), "code": source_code,
                "checkpoints": {key: {"path": str(path), "sha256": sha256_file(path)} for key, path in checkpoints.items()},
                "git_commit": revision, "environment": environment, "smoke": args.smoke,
                "steps": steps, "ode_method": "midpoint", "ode_network_evaluations_per_member": 2 * steps,
                "s3_implementation": "generate_rubber_ensemble._apply_s3_symmetrise (mode s3_mode)",
                "s3_mode": s3_mode, "treloar_data": getattr(args, "treloar_data", "primary"),
                "corrector": config, "cases": cases}
    output = root / ("comparison_smoke" if args.smoke else "comparison")
    atomic_json(output / "manifest.json", manifest)
    operator = MeshStressOperator(axis1, axis3, mask, representation="principal_stretch", mesh_log_coords=True)
    records = []
    total = len(CHECKPOINTS) * len(cases) * len(BACKENDS)
    for checkpoint_name in CHECKPOINTS:
        for case in cases:
            base = {"schema": SCHEMA_VERSION, "code": source_code, "case": case,
                    "db": manifest["db_sha256"], "test": manifest["test_sha256"],
                    "checkpoint": manifest["checkpoints"][checkpoint_name]["sha256"],
                    "steps": steps, "environment": environment, "s3_mode": s3_mode}
            folder = output / "caches" / checkpoint_name / case["case_id"]
            raw_path = folder / "raw.npz"
            cached = load_cache(raw_path, base)
            if cached is None:
                start = time.perf_counter()
                raw, sampling = checkpoint_generation(str(checkpoints[checkpoint_name]), args.db_path, case, args.device, steps)
                prior = symmetrize_s3(raw, axis1, axis3, mask, mode=s3_mode)
                raw_meta = {"generation_and_s3_seconds": time.perf_counter() - start,
                            "sampling_config": sampling, "n_members": len(raw)}
                save_cache(raw_path, base, {"W_raw": raw, "W_s3": prior,
                                           "mask": mask, "axis1": axis1, "axis3": axis3}, raw_meta)
            else:
                arrays, raw_meta = cached
                raw, prior = arrays["W_raw"], arrays["W_s3"]
            raw_hash = sha256_file(raw_path)
            for backend in BACKENDS:
                identity = dict(base, raw_sha256=raw_hash, backend=backend, corrector=config)
                post_path = folder / (backend + ".npz")
                cached = load_cache(post_path, identity)
                if cached is None:
                    start = time.perf_counter()
                    post, info = correct_surfaces(prior, conditioning_targets(case), (axis1, axis3), mask,
                                                   backend, args.device, config)
                    post_meta = {"corrector_seconds": time.perf_counter() - start, "corrector_info": info}
                    save_cache(post_path, identity, {"W_post": post}, post_meta)
                else:
                    arrays, post_meta = cached
                    post = arrays["W_post"]
                score_path = folder / (backend + "_scores.npz")
                score_identity = dict(identity, post_sha256=sha256_file(post_path), metric_version=1)
                cached = load_cache(score_path, score_identity)
                if cached is None:
                    start = time.perf_counter()
                    rows, curves, domains, physics = evaluate_surfaces(post, prior, case, operator, mask, x1, x3)
                    score_meta = {"metrics": rows, "domains": domains, "physics": physics,
                                  "evaluation_seconds": time.perf_counter() - start}
                    save_cache(score_path, score_identity, curves, score_meta)
                else:
                    _, score_meta = cached
                record = {key: case[key] for key in ("case_id", "suite", "scale", "family", "seed", "mu0")}
                record.update(checkpoint=checkpoint_name, backend=backend,
                              raw_cache=str(raw_path), post_cache=str(post_path), score_cache=str(score_path),
                              raw_sha256=raw_hash, post_sha256=sha256_file(post_path),
                              **score_meta, **post_meta, **raw_meta)
                records.append(json_safe(record))
                atomic_json(folder / (backend + "_result.json"), record)
                print("[%d/%d] %s %s %s" % (len(records), total, checkpoint_name, case["case_id"], backend), flush=True)
            # A complete six-cell report is assembled when all checkpoints finish;
            # partial reports make interrupted runs auditable before resuming.
            write_report(output, records, manifest, smoke=args.smoke, complete=False)
    write_report(output, records, manifest, smoke=args.smoke, complete=True)
    print("Comparison written to %s" % output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--db-path", required=True)
    for name in CHECKPOINTS:
        parser.add_argument("--" + name + "-checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Two members, two steps and two synthetic cases; never claims acceptance.")
    parser.add_argument("--s3-mode", dest="s3_mode", choices=("strict", "legacy", "renorm"), default="strict",
                        help="S3 policy (generate_rubber_ensemble.symmetrize_s3); legacy = the 2026-09-24 study.")
    parser.add_argument("--treloar-data", dest="treloar_data", choices=("primary", "legacy_synthetic"),
                        default="primary",
                        help="Treloar tables of the treloar suite; legacy_synthetic = the 2026-09-24 study.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
