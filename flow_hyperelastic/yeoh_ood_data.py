"""Measured inputs of manuscript Figs 6 / 7 and Tables 5 / 6 (polyurea and polyurethane, R-15).

Reads an experiment_v2.py run that scored the synthetic Yeoh laws as custom
law cases (suites X_<name>, --custom-case) and the reference harness run of
the same checkpoint (T and V), and writes, CPU only:

  yeoh_ood_summary.json  every number of the figures / tables / placeholders
                         (per material: NRMSE u/s/e of the ensemble mean and of
                         the baselines and the floor, raw and split-conformal
                         90 % coverage, mu0 per fold, member selected on the
                         conditioning points, N-member subsample, residual
                         signs, per-seed spread; the Treloar row of the same
                         checkpoint; provenance and checks);
  yeoh_ood_points.npz    per material and mode the held-out points with the
                         ensemble pooled over seeds (mean, quantiles,
                         calibrated band), the conditioning-only and
                         out-of-grid points, and the Ogden-6 prediction;
  yeoh_ood_metrics.csv   one row per (material, cell, evaluator, mode).

Definitions (identical to the harness):
  * NRMSE = 100 RMSE / range of the ensemble mean over the held-out points of
    the 3-fold CV (every scorable point predicted by the fold that does not
    condition on it), one range per material and mode, seed-averaged
    (experiment_v2 aggregate.csv);
  * raw coverage = fraction of held-out values inside the central 90 % member
    interval [q05, q95] of each seed's ensemble (experiment_v2 cov90 =
    analyze_experiment_v2 'empirical_coverage');
  * calibrated coverage = split conformal: q_hat fitted on the fit suite (V)
    of the reference harness, interval mean +/- q_hat h, h = (q95 - q05) / 2
    (analyze_experiment_v2.conformal_table, applied unchanged to the
    custom suites; the Treloar row is recomputed the same way and checked
    against the harness conformal.csv);
  * the figure bands pool the members of all seeds (e.g. 3 x 200 = 600 per
    point); the calibrated band is pooled mean +/- q_hat h_pooled;
  * member selected on the conditioning points: per seed and fold the member
    with the smallest conditioning-point RMSE (residuals divided by the
    mode's range, pooled over the three modes); its held-out predictions are
    pooled over the folds and scored like the mean (in-sample selection is
    avoided: the selection never sees a scored point);
  * subsample: the first N members of each seed's ensemble (--n-sub).

Checks (raise unless --no-verify): the checkpoint file's sha256 equals the
one both runs recorded, the database's sha256 equals both runs' database,
every post cache used matches its sidecar sha256, and the per-seed member
means rebuilt from the post caches reproduce points.npz (written by the
report, which loads every cache through its signature) to 1e-9. Protocol
(raise unless --allow-protocol-mismatch): the two runs agree in steps, S3
mode, triangulation, folds, scoring threshold, Treloar subset, baseline
options and sampler settings, and in the hashes of every generation /
scoring module except the custom-case support itself (experiment_v2.py,
treloar_cv.py, analyze_experiment_v2.py); the differences are recorded in
the summary either way.

Usage (Euler, CPU; from the repository snapshot of the run):
    CUDA_VISIBLE_DEVICES="" python manuscript/figures_src/yeoh_ood_data.py \
        --custom-dir /raid/.../yeoh_run --harness-dir /raid/.../harness_FINAL \
        --checkpoint G1scratch26=/raid/.../checkpoint_selected.pt \
        --db-path /raid/.../db/hyperelastic_db.npz --out-dir /raid/.../yeoh_run/ms
then gen_fig6_fig7_yeoh.py and gen_tab5_tab6_yeoh.py on --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
FH_DIR = HERE
DB_CODE = REPO_ROOT / "hyperelastic_database"
for _p in (FH_DIR, DB_CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_experiment_v2 as an  # noqa: E402
import experiment_v2 as ev2  # noqa: E402
import treloar_cv as tc  # noqa: E402
from experiment_compare import json_safe, sha256_file  # noqa: E402

MODES = tc.MODES
SUMMARY_SCHEMA = "yeoh_ood_summary/1"
METRICS = ("nrmse", "nrmse_interp", "nrmse_extrap", "nrmse_bias", "cov50", "cov90", "width90_pct",
           "crps_pct", "max_err_pct", "nrmse_median", "nrmse_sd_over_records", "n_points_total",
           "n_excluded_total", "n_cases", "n_records", "be_member_median_full", "be_mean_surface_full")
# placeholder prefixes of the revision plan (section 3.1): PUA_* polyurea, PU_* polyurethane
DEFAULT_TOKEN_PREFIX = {"polyurea": "PUA", "polyurethane": "PU"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_run(run_dir):
    """results.json, manifest.json, cases.json and points.npz of an experiment_v2 run."""
    run_dir = Path(run_dir)
    out = {"dir": run_dir}
    for name in ("results", "manifest", "cases"):
        path = run_dir / (name + ".json")
        if not path.is_file():
            raise FileNotFoundError("%s: no %s.json (run --phase report first)" % (run_dir, name))
        out[name] = json.loads(path.read_text(encoding="utf-8"))
    out["points"] = an.load_points(run_dir)
    return out


def _arrayify_case(case):
    """cases.json entry (lists) -> the array layout experiment_v2 uses."""
    c = dict(case)
    c["modes"] = {m: {"stretch": np.asarray(d["stretch"], dtype=np.float64),
                      "stress": np.asarray(d["stress"], dtype=np.float64),
                      "scorable": np.asarray(d["scorable"], dtype=np.int64), "range": float(d["range"])}
                  for m, d in case["modes"].items()}
    folds = []
    for f in case["folds"]:
        fm = {}
        for m, d in f["modes"].items():
            fm[m] = {"cond_idx": np.asarray(d["cond_idx"], dtype=np.int64),
                     "score_idx": np.asarray(d["score_idx"], dtype=np.int64),
                     "cond_stretch": np.asarray(d["cond_stretch"], dtype=np.float64),
                     "cond_stress": np.asarray(d["cond_stress"], dtype=np.float64),
                     "cond_max_stretch": float(d["cond_max_stretch"])}
        folds.append(dict(f, modes=fm))
    c["folds"] = folds
    return c


def checkpoint_sha(manifest, name):
    ck = (manifest.get("checkpoints") or {}).get(name)
    if ck is None:
        raise KeyError("checkpoint %r not in the run (has %s)" % (name, sorted(manifest.get("checkpoints") or {})))
    return ck["sha256"]


def verify_inputs(custom, harness, ckpt_name, ckpt_path, harness_ckpt, db_path, verify=True):
    """sha256 checks of checkpoint and database against both runs; returns the provenance record."""
    rec = {"checkpoint_name": ckpt_name, "harness_checkpoint_name": harness_ckpt,
           "checkpoint_path": str(ckpt_path), "db_path": str(db_path),
           "custom_checkpoint_sha256": checkpoint_sha(custom["manifest"], ckpt_name),
           "harness_checkpoint_sha256": checkpoint_sha(harness["manifest"], harness_ckpt),
           "custom_db_sha256": custom["manifest"].get("db_sha256"),
           "harness_db_sha256": harness["manifest"].get("db_sha256")}
    rec["checkpoint_sha256"] = sha256_file(ckpt_path) if ckpt_path is not None else None
    rec["db_sha256"] = sha256_file(db_path)
    problems = []
    if rec["custom_checkpoint_sha256"] != rec["harness_checkpoint_sha256"]:
        problems.append("the two runs used different checkpoints")
    if rec["checkpoint_sha256"] is not None and rec["checkpoint_sha256"] != rec["custom_checkpoint_sha256"]:
        problems.append("--checkpoint file differs from the checkpoint of the runs")
    if not rec["db_sha256"] == rec["custom_db_sha256"] == rec["harness_db_sha256"]:
        problems.append("--db-path differs from the database of the runs")
    rec["problems"] = problems
    if problems and verify:
        raise ValueError("; ".join(problems))
    return rec


# Options that must agree between the custom run and the reference harness for
# the T row and the V-fitted q_hat to describe the same protocol.
PROTOCOL_KEYS = ("steps", "s3_mode", "mesh_triangulation", "n_folds", "min_score_stretch", "treloar_subset",
                 "nh_mu0", "ogden", "bilinear_delta", "be_tol_rel")
# Harness modules allowed to differ between the runs: the custom-case support itself.
CODE_ALLOWED_TO_DIFFER = ("experiment_v2.py", "treloar_cv.py", "analyze_experiment_v2.py")


def protocol_check(custom, harness, sampler):
    """Differences of protocol options and of generation / scoring code between the two runs."""
    cc, hc = custom["results"]["config"], harness["results"]["config"]
    diffs = {k: [cc.get(k), hc.get(k)] for k in PROTOCOL_KEYS if cc.get(k) != hc.get(k)}
    sc, sh = (cc.get("sampler_configs") or {}).get(sampler), (hc.get("sampler_configs") or {}).get(sampler)
    if sc != sh:
        diffs["sampler_configs." + sampler] = [sc, sh]
    code_c, code_h = custom["manifest"].get("code") or {}, harness["manifest"].get("code") or {}
    modules = set(ev2.GENERATION_MODULES + ev2.POST_MODULES) - set(CODE_ALLOWED_TO_DIFFER)
    code = sorted(m for m in modules if code_c.get(m) != code_h.get(m))
    return {"options": diffs, "code": code}


def grid_record(db_path):
    """Grid axes read from the database (never assumed): sizes, ranges, spacing test, admissible nodes."""
    with np.load(str(db_path), allow_pickle=False) as db:
        ax1 = np.asarray(db["I1_grid"], dtype=np.float64)
        ax3 = np.asarray(db["I2_grid"], dtype=np.float64)
        mask = np.asarray(db["admissibility_mask"], dtype=bool)

    def spacing(ax):
        if np.allclose(np.diff(ax), np.diff(ax).mean(), rtol=1e-9, atol=0):
            return "linear"
        if np.all(ax > 0) and np.allclose(np.diff(np.log(ax)), np.diff(np.log(ax)).mean(), rtol=1e-9, atol=0):
            return "logarithmic"
        return "graded"
    return {"axis1": ax1, "axis3": ax3, "mask": mask,
            "record": {"n1": int(len(ax1)), "n3": int(len(ax3)), "lam1_range": [float(ax1[0]), float(ax1[-1])],
                       "lam3_range": [float(ax3[0]), float(ax3[-1])], "lam1_spacing": spacing(ax1),
                       "lam3_spacing": spacing(ax3), "n_admissible": int(mask.sum())}}


# ---------------------------------------------------------------------------
# Member-level quantities from the post caches
# ---------------------------------------------------------------------------

def load_fold_arrays(run_dir, ckpt, sampler, case, seed, corrector, verify=True):
    """Post-cache arrays of every fold of (case, seed); sidecar sha256 checked."""
    folds = []
    for k in range(case["n_folds"]):
        path = ev2.post_path(Path(run_dir), ckpt, sampler, case, k, seed, corrector)
        side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if verify and side.get("sha256") != sha256_file(path):
            raise ValueError("post cache %s does not match its sidecar" % path)
        with np.load(str(path), allow_pickle=False) as z:
            folds.append({k2: z[k2].copy() for k2 in z.files})
    return folds


def _point_rows(points, suite, ckpt, sampler, corrector, evaluator, mode, seed=None):
    sel = ((points["suite"] == suite) & (points["checkpoint"] == ckpt) & (points["sampler"] == sampler)
           & (points["corrector"] == corrector) & (points["evaluator"] == evaluator) & (points["mode"] == mode))
    if seed is not None:
        sel &= points["seed"] == int(seed)
    order = np.argsort(points["idx"][sel], kind="stable")
    return {k: v[sel][order] for k, v in points.items()}


def member_analysis(custom, case, ckpt, sampler, corrector, evaluator, seeds, n_sub, verify=True):
    """Pooled ensembles, member selected on conditioning points, subsample, per mode."""
    per_seed = {}
    for seed in seeds:
        folds = load_fold_arrays(custom["dir"], ckpt, sampler, case, seed, corrector, verify)
        per_seed[seed] = folds
    out = {}
    ranges = {m: case["modes"][m]["range"] for m in MODES}
    # member selected on the conditioning points: one choice per (seed, fold), all modes pooled.
    # Columns outside the evaluator's hull are NaN for every member and are ignored; a member
    # that is non-finite anywhere else is never chosen.
    chosen = {}
    for seed, folds in per_seed.items():
        for k, arrays in enumerate(folds):
            n_members = arrays["pred__%s__%s" % (evaluator, MODES[0])].shape[0]
            score, count = np.zeros(n_members), 0
            usable = np.ones(n_members, dtype=bool)
            for m in MODES:
                cp = arrays["cpred__%s__%s" % (evaluator, m)]
                pr = arrays["pred__%s__%s" % (evaluator, m)]
                obs = np.asarray(case["folds"][k]["modes"][m]["cond_stress"], dtype=np.float64)
                cols = np.any(np.isfinite(cp), axis=0)
                usable &= np.all(np.isfinite(cp[:, cols]), axis=1)
                usable &= np.all(np.isfinite(pr[:, np.any(np.isfinite(pr), axis=0)]), axis=1)
                r = ((np.where(np.isfinite(cp[:, cols]), cp[:, cols], 0.0) - obs[None, cols]) / ranges[m]) ** 2
                score += r.sum(axis=1)
                count += int(cols.sum())
            rmse = np.where(usable, np.sqrt(score / max(count, 1)), np.inf)
            chosen[(seed, k)] = {"member": int(np.argmin(rmse)), "cond_rmse_pct": float(100 * np.min(rmse)),
                                 "n_cond_points": int(count)}
    for m in MODES:
        pooled, sel_nrmse, sub_nrmse, full_nrmse, means, valid_all = [], [], [], [], {}, None
        for seed, folds in per_seed.items():
            pm = ev2.pooled_mode(case, folds, evaluator, m)
            pred, truth = pm["pred"], pm["truth"]
            rows = _point_rows(custom["points"], case["suite"], ckpt, sampler, corrector, evaluator, m, seed)
            if not np.array_equal(rows["idx"], pm["idx"]):
                raise ValueError("%s %s seed %s: points.npz and post caches score different points"
                                 % (case["suite"], m, seed))
            valid = rows["valid"].astype(bool)
            valid_all = valid if valid_all is None else valid_all & valid
            mean = pred.mean(axis=0)
            dev = float(np.max(np.abs(mean[valid] - rows["mean"][valid]))) if valid.any() else 0.0
            if verify and dev > 1e-9 * max(1.0, float(np.max(np.abs(truth)))):
                raise ValueError("%s %s seed %s: post caches do not reproduce points.npz (max |d mean| %g)"
                                 % (case["suite"], m, seed, dev))
            means[seed] = dev
            pooled.append(pred)
            rng = ranges[m]
            # selected member per fold, pooled over folds in table order
            fold_of = pm["fold"]
            sel_pred = np.empty(pred.shape[1])
            for k in range(case["n_folds"]):
                sel_pred[fold_of == k] = pred[chosen[(seed, k)]["member"], fold_of == k]

            def nrm(p, valid=valid, truth=truth, rng=rng):
                return float(100.0 * np.sqrt(np.mean((p[valid] - truth[valid]) ** 2)) / rng)
            sel_nrmse.append(nrm(sel_pred))
            sub_nrmse.append(nrm(pred[:min(n_sub, pred.shape[0])].mean(axis=0)))
            full_nrmse.append(nrm(mean))
        P = np.concatenate(pooled, axis=0)
        P = np.where(np.isfinite(P), P, np.nan)
        with warnings.catch_warnings():     # columns outside the hull are all-NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.nanpercentile(P, [5, 25, 50, 75, 95], axis=0)
            mean_all = np.nanmean(P, axis=0)
        out[m] = {"idx": pm["idx"], "stretch": pm["stretch"], "truth": pm["truth"], "fold": pm["fold"],
                  "extrap": pm["extrap"], "valid": valid_all, "n_members_pooled": int(P.shape[0]),
                  "mean": mean_all, "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3], "q95": q[4],
                  "member_cond_nrmse_by_seed": sel_nrmse, "member_cond_nrmse": float(np.mean(sel_nrmse)),
                  "subsample_nrmse_by_seed": sub_nrmse, "subsample_nrmse": float(np.mean(sub_nrmse)),
                  "full_nrmse_by_seed": full_nrmse, "max_abs_mean_check_by_seed": means}
    out["chosen_members"] = {"%s_f%d" % key: v for key, v in chosen.items()}
    return out


# ---------------------------------------------------------------------------
# Aggregates, conformal
# ---------------------------------------------------------------------------

def aggregate_row(results, suite, ckpt, sampler, corrector, evaluator, mode):
    for r in results["aggregate"]:
        if (r["suite"], r["checkpoint"], r["sampler"], r["corrector"], r["evaluator"], r["mode"]) == \
                (suite, ckpt, sampler, corrector, evaluator, mode):
            return {k: r.get(k) for k in METRICS}
    return None


def cell_rows(results, suite, ckpt, sampler, corrector, evaluators):
    """{label: {evaluator: {mode: metrics}}} for the flow cell, the baselines and the floor."""
    cells = {"flow": (ckpt, sampler, corrector), "ogden6": ("-", "baseline", "ogden6"),
             "nh": ("-", "baseline", "nh"), "floor": ("-", "exact", "surface")}
    out = {}
    for label, (c, s, r) in cells.items():
        evs = {}
        for ev in evaluators + (("analytic",) if label in ("ogden6", "nh") else ()):
            modes = {m: aggregate_row(results, suite, c, s, r, ev, m) for m in MODES}
            if all(v is not None for v in modes.values()):
                evs[ev] = modes
        if evs:
            out[label] = evs
    return out


def merged_points(harness, custom, harness_ckpt, ckpt, sampler, corrector, suites_custom, fit_suite):
    """Harness fit-suite and T points plus the custom points of one flow cell, the
    harness checkpoint relabelled to the custom run's name (one cell for conformal_table)."""
    parts = []
    hp = harness["points"]
    sel = ((hp["kind"] == "flow") & (hp["checkpoint"] == harness_ckpt) & (hp["sampler"] == sampler)
           & (hp["corrector"] == corrector) & np.isin(hp["suite"], [fit_suite, "T"]))
    parts.append({k: v[sel] for k, v in hp.items()})
    cp = custom["points"]
    sel = ((cp["kind"] == "flow") & (cp["checkpoint"] == ckpt) & (cp["sampler"] == sampler)
           & (cp["corrector"] == corrector) & np.isin(cp["suite"], list(suites_custom)))
    parts.append({k: v[sel] for k, v in cp.items()})
    keys = set(parts[0]) & set(parts[1])
    merged = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    merged["checkpoint"] = np.full(len(merged["idx"]), ckpt)
    return merged


def conformal_rows(merged, fit_suite, apply_suites, level, evaluator):
    rows = an.conformal_table(merged, fit_suite, tuple(apply_suites), levels=(level,))
    return {(r["suite"], r["mode"]): r for r in rows if r["evaluator"] == evaluator}


def harness_conformal_check(harness, harness_ckpt, sampler, corrector, evaluator, level, rows):
    """Largest |difference| between the recomputed T rows and the harness conformal.csv."""
    path = harness["dir"] / "conformal.csv"
    if not path.is_file():
        return None
    diffs = []
    with open(path, newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if (r["checkpoint"], r["sampler"], r["corrector"], r["evaluator"], r["suite"]) != \
                    (harness_ckpt, sampler, corrector, evaluator, "T") or abs(float(r["level"]) - level) > 1e-12:
                continue
            mine = rows.get(("T", r["mode"]))
            if mine is None:
                continue
            for key in ("q_hat", "empirical_coverage", "conformal_coverage"):
                if r[key] not in ("", "None") and mine[key] is not None:
                    diffs.append(abs(float(r[key]) - float(mine[key])))
    return max(diffs) if diffs else None


def treloar_mu0(harness, db_path, grid):
    """mu0 of Treloar's rubber: the harness T folds, and the NH toe fit (T estimator) to every
    third in-grid primary point (the MPM export convention of the revision plan, X8)."""
    from experiment_compare import estimate_conditioning_mu0
    cfg = dict(harness["results"]["config"], db_path=str(db_path))
    tgrid = ev2.treloar_grid(cfg, {"axis1": grid["axis1"], "axis3": grid["axis3"], "mask": grid["mask"]})
    tables, _ = tc.treloar_tables("primary", tgrid)
    third = {m: {"stretch": np.asarray(t["stretch"])[::3], "stress": np.asarray(t["stress"])[::3]}
             for m, t in tables.items()}
    t_case = next((c for c in harness["results"]["cases"] if c["suite"] == "T"), None)
    folds = [] if t_case is None else [float(v) for v in t_case["fold_mu0"]]
    return {"every_third_in_grid": float(estimate_conditioning_mu0(third)),
            "fold_estimates": folds, "fold_mean": float(np.mean(folds)) if folds else None,
            "in_grid_points": {m: int(len(t["stretch"])) for m, t in tables.items()},
            "in_grid_max_stretch": {m: float(np.max(t["stretch"])) for m, t in tables.items()}}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _triple(values, spec="%.2f"):
    return "/".join("n/a" if v is None else spec % v for v in values)


def analyse(custom_dir, harness_dir, ckpt_name, ckpt_path, db_path, harness_ckpt=None, materials=None,
            sampler="base", corrector="none", evaluator=ev2.PRIMARY_EVALUATOR, level=0.9, fit_suite="V",
            n_sub=50, token_prefix=None, verify=True, allow_protocol_mismatch=False):
    custom = load_run(custom_dir)
    harness = custom if harness_dir is None or Path(harness_dir) == Path(custom_dir) else load_run(harness_dir)
    harness_ckpt = harness_ckpt or ckpt_name
    prov = verify_inputs(custom, harness, ckpt_name, ckpt_path, harness_ckpt, db_path, verify)
    prov["protocol_differences"] = protocol_check(custom, harness, sampler)
    if (prov["protocol_differences"]["options"] or prov["protocol_differences"]["code"]) \
            and not allow_protocol_mismatch:
        raise ValueError("custom run and harness differ in protocol %s (--allow-protocol-mismatch to "
                         "record it instead)" % prov["protocol_differences"])
    grid = grid_record(db_path)
    token_prefix = dict(DEFAULT_TOKEN_PREFIX, **(token_prefix or {}))
    cases = {s: _arrayify_case(v[0]) for s, v in custom["cases"].items() if tc.is_custom_suite(s) and v}
    if materials:
        wanted = {tc.custom_suite(m) for m in materials}
        missing = wanted - set(cases)
        if missing:
            raise KeyError("materials not in the run: %s" % sorted(missing))
        cases = {s: c for s, c in cases.items() if s in wanted}
    if not cases:
        raise ValueError("%s has no custom suites (run experiment_v2 with --custom-case)" % custom_dir)
    ccfg = custom["results"]["config"]
    merged = merged_points(harness, custom, harness_ckpt, ckpt_name, sampler, corrector, tuple(cases), fit_suite)
    conf = conformal_rows(merged, fit_suite, tuple(cases) + ("T",), level, evaluator)
    summary = {"schema": SUMMARY_SCHEMA, "level": level, "fit_suite": fit_suite, "evaluator": evaluator,
               "cell": {"checkpoint": ckpt_name, "sampler": sampler, "corrector": corrector},
               "smoke": bool(custom["results"].get("smoke_only") or harness["results"].get("smoke_only")),
               "complete": {"custom": bool(custom["results"].get("complete")),
                            "harness": bool(harness["results"].get("complete"))},
               "provenance": dict(prov, custom_dir=str(custom["dir"]), harness_dir=str(harness["dir"]),
                                  grid=grid["record"],
                                  custom_git=custom["manifest"].get("git"),
                                  harness_git=harness["manifest"].get("git"),
                                  custom_code_experiment_v2=custom["manifest"].get("code", {}).get("experiment_v2.py"),
                                  harness_code_experiment_v2=harness["manifest"].get("code", {}).get("experiment_v2.py")),
               "materials": {}, "tokens": {}}
    arrays = {}
    csv_rows = []
    for suite, case in cases.items():
        name = case["custom"]["name"]
        seeds = [int(s) for s in ccfg["seeds"][suite]]
        cells = cell_rows(custom["results"], suite, ckpt_name, sampler, corrector, (evaluator, "bilinear_cd"))
        if "flow" not in cells or evaluator not in cells["flow"]:
            raise ValueError("%s: the report has no %s %s/%s record (run post and report)"
                             % (suite, ckpt_name, sampler, corrector))
        mem = member_analysis(custom, case, ckpt_name, sampler, corrector, evaluator, seeds, n_sub, verify)
        folds = case["folds"]
        mat = {"suite": suite, "label": case["custom"]["label"], "law": case["custom"]["law"],
               "true_mu0": case["true_mu0"],
               "mu0_fold_estimates": [float(f["mu0_estimate"]) for f in folds],
               "mu0_generation": [float(f["mu0"]) for f in folds],
               "seeds": seeds, "members_per_seed": int(ccfg["members"][suite]),
               "noise_rel": float(folds[0].get("noise_rel", 0.0)),
               "n_table": {m: int(len(case["modes"][m]["stretch"])) for m in MODES},
               "n_data": {m: int(np.sum(np.abs(case["modes"][m]["stretch"] - 1.0) > tc.ANCHOR_TOL)) for m in MODES},
               "n_scored": {m: int(len(case["modes"][m]["scorable"])) for m in MODES},
               "n_dropped_out_of_grid": {m: int(len(case["custom"]["dropped_out_of_grid"][m]["stretch"]))
                                         for m in MODES},
               "stretch_max": {m: float(case["modes"][m]["stretch"].max()) for m in MODES},
               "range": {m: case["modes"][m]["range"] for m in MODES},
               "cells": cells, "conformal": {}, "member_cond_nrmse": {}, "subsample_nrmse": {},
               "subsample_members": int(n_sub), "per_seed_nrmse": {}, "residual": {},
               "chosen_members": mem["chosen_members"]}
        mat["mu0_estimate_mean"] = float(np.mean(mat["mu0_fold_estimates"]))
        if mat["true_mu0"]:
            mat["mu0_estimate_rel_error"] = float(mat["mu0_estimate_mean"] / mat["true_mu0"] - 1.0)
        for m in MODES:
            md = mem[m]
            row = conf.get((suite, m))
            mat["conformal"][m] = None if row is None else {
                k: row[k] for k in ("q_hat", "n_fit", "n_points", "empirical_coverage", "empirical_width_pct",
                                    "raw_sym_coverage", "raw_sym_width_pct", "conformal_coverage",
                                    "conformal_width_pct")}
            mat["member_cond_nrmse"][m] = md["member_cond_nrmse"]
            mat["subsample_nrmse"][m] = md["subsample_nrmse"]
            mat["per_seed_nrmse"][m] = md["full_nrmse_by_seed"]
            resid = (md["mean"] - md["truth"])[md["valid"]]
            mat["residual"][m] = {"n": int(resid.size), "frac_over": float(np.mean(resid > 0)) if resid.size else None,
                                  "single_signed": bool(resid.size and (np.all(resid > 0) or np.all(resid < 0))),
                                  "mean_pct": float(100 * np.mean(resid) / case["modes"][m]["range"])
                                  if resid.size else None}
            q_hat = None if row is None else row["q_hat"]
            half = (md["q95"] - md["q05"]) / 2.0
            cal = (np.full_like(half, np.nan) if q_hat is None or not np.isfinite(q_hat)
                   else float(q_hat) * np.maximum(half, 1e-12))
            key = "%s__%s__" % (name, m)
            for k in ("stretch", "truth", "fold", "extrap", "valid", "mean", "q05", "q25", "q50", "q75", "q95"):
                arrays[key + k] = np.asarray(md[k])
            arrays[key + "cal_lo"] = md["mean"] - cal
            arrays[key + "cal_hi"] = md["mean"] + cal
            og = _point_rows(custom["points"], suite, "-", "baseline", "ogden6", evaluator, m)
            arrays[key + "ogden6_mean"] = og["mean"] if len(og["idx"]) else np.full(len(md["idx"]), np.nan)
            lam, P = case["modes"][m]["stretch"], case["modes"][m]["stress"]
            cond_only = np.setdiff1d(np.arange(len(lam)), case["modes"][m]["scorable"])
            arrays[key + "cond_only_stretch"], arrays[key + "cond_only_stress"] = lam[cond_only], P[cond_only]
            dr = case["custom"]["dropped_out_of_grid"][m]
            arrays[key + "dropped_stretch"] = np.asarray(dr["stretch"], dtype=np.float64)
            arrays[key + "dropped_stress"] = np.asarray(dr["stress"], dtype=np.float64)
            for label, evs in cells.items():
                for ev, modes in evs.items():
                    csv_rows.append(dict({"material": name, "suite": suite, "cell": label, "evaluator": ev,
                                          "mode": m}, **(modes[m] or {})))
        summary["materials"][name] = mat
        prefix = token_prefix.get(name)
        if prefix:
            flow = cells["flow"][evaluator]
            summary["tokens"].update(material_tokens(prefix, mat, flow, cells, evaluator))
    # Treloar row of the same checkpoint (reference harness)
    t_cells = cell_rows(harness["results"], "T", harness_ckpt, sampler, corrector, (evaluator,))
    summary["treloar"] = {"cells": t_cells,
                          "conformal": {m: None if conf.get(("T", m)) is None else {
                              k: conf[("T", m)][k] for k in ("q_hat", "n_fit", "n_points", "empirical_coverage",
                                                             "raw_sym_coverage", "conformal_coverage",
                                                             "conformal_width_pct")} for m in MODES},
                          "mu0": treloar_mu0(harness, db_path, grid),
                          "conformal_check_max_abs_diff": harness_conformal_check(
                              harness, harness_ckpt, sampler, corrector, evaluator, level, conf)}
    return summary, arrays, csv_rows


def material_tokens(prefix, mat, flow, cells, evaluator):
    """Placeholder values of one material (revision plan section 3.1, PUA_* / PU_*)."""
    conf = mat["conformal"]
    tok = {
        prefix + "_NRMSE": _triple([flow[m]["nrmse"] for m in MODES]),
        prefix + "_NRMSE_INTERP": _triple([flow[m]["nrmse_interp"] for m in MODES]),
        prefix + "_NRMSE_EXTRAP": _triple([flow[m]["nrmse_extrap"] for m in MODES]),
        prefix + "_NRMSE_BIAS": _triple([flow[m]["nrmse_bias"] for m in MODES]),
        prefix + "_MAXERR": _triple([flow[m]["max_err_pct"] for m in MODES]),
        prefix + "_COV90_RAW": _triple([None if conf[m] is None else conf[m]["empirical_coverage"] for m in MODES]),
        prefix + "_COV90_CAL": _triple([None if conf[m] is None else conf[m]["conformal_coverage"] for m in MODES]),
        prefix + "_WIDTH90_CAL": _triple([None if conf[m] is None else conf[m]["conformal_width_pct"]
                                          for m in MODES]),
        prefix + "_MU0_EST": "%.2f" % mat["mu0_estimate_mean"],
        prefix + "_MU0_EST_FOLDS": "/".join("%.2f" % v for v in mat["mu0_fold_estimates"]),
        prefix + "_MU0_TRUE": "n/a" if mat["true_mu0"] is None else "%.2f" % mat["true_mu0"],
        prefix + "_NPTS": "/".join(str(mat["n_data"][m]) for m in MODES),
        prefix + "_NSCORED": "/".join(str(mat["n_scored"][m]) for m in MODES),
        prefix + "_MEMBER_COND": _triple([mat["member_cond_nrmse"][m] for m in MODES]),
        prefix + "_NSUB_NRMSE": _triple([mat["subsample_nrmse"][m] for m in MODES]),
        prefix + "_NSUB": str(mat["subsample_members"]),
        prefix + "_N_MEMBERS": "%d x %d" % (len(mat["seeds"]), mat["members_per_seed"]),
        prefix + "_OVERPRED_FRAC": _triple([mat["residual"][m]["frac_over"] for m in MODES]),
    }
    for label, key in (("ogden6", "_NRMSE_OG6"), ("nh", "_NRMSE_NH"), ("floor", "_FLOOR")):
        if label in cells and evaluator in cells[label]:
            tok[prefix + key] = _triple([cells[label][evaluator][m]["nrmse"] for m in MODES])
    return tok


def write_outputs(out_dir, summary, arrays, csv_rows):
    from experiment_compare import atomic_json, write_csv
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "yeoh_ood_summary.json", summary)
    np.savez_compressed(str(out_dir / "yeoh_ood_points.npz"), **arrays)
    write_csv(out_dir / "yeoh_ood_metrics.csv", [json_safe(r) for r in csv_rows])
    return [out_dir / n for n in ("yeoh_ood_summary.json", "yeoh_ood_points.npz", "yeoh_ood_metrics.csv")]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--custom-dir", required=True, help="experiment_v2 run with the custom suites (or its smoke/)")
    p.add_argument("--harness-dir", default=None,
                   help="reference harness run of the same checkpoint with T and the fit suite (default: --custom-dir)")
    p.add_argument("--checkpoint", required=True, metavar="NAME=PATH",
                   help="checkpoint name in the custom run and its file (sha256 checked against both runs)")
    p.add_argument("--harness-checkpoint", default=None, help="its name in the harness run (default: NAME)")
    p.add_argument("--db-path", required=True, help="database of both runs (sha256 checked; grid axes read from it)")
    p.add_argument("--materials", default=None, help="comma list of custom case names (default: all)")
    p.add_argument("--sampler", default="base")
    p.add_argument("--corrector", default="none")
    p.add_argument("--evaluator", default=ev2.PRIMARY_EVALUATOR)
    p.add_argument("--level", type=float, default=0.9)
    p.add_argument("--fit-suite", default="V")
    p.add_argument("--n-sub", type=int, default=50, help="subsample size per seed (the N = 50 comparison)")
    p.add_argument("--token-prefix", action="append", default=[], metavar="NAME=PREFIX",
                   help="placeholder prefix of a material (defaults: polyurea=PUA, polyurethane=PU)")
    p.add_argument("--no-verify", action="store_true",
                   help="record the checksum / reproduction checks instead of raising")
    p.add_argument("--allow-protocol-mismatch", action="store_true",
                   help="record, instead of refusing, differences of protocol options (steps, S3, "
                        "triangulation, folds, ...) or generation / scoring code between the two runs "
                        "(e.g. a smoke custom run against a full harness)")
    p.add_argument("--out-dir", required=True)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if "=" not in args.checkpoint:
        raise SystemExit("--checkpoint expects NAME=PATH")
    name, path = args.checkpoint.split("=", 1)
    prefixes = dict(item.split("=", 1) for item in args.token_prefix)
    summary, arrays, rows = analyse(
        args.custom_dir, args.harness_dir, name, path, args.db_path, args.harness_checkpoint,
        None if args.materials is None else [m for m in args.materials.split(",") if m],
        args.sampler, args.corrector, args.evaluator, args.level, args.fit_suite, args.n_sub, prefixes,
        verify=not args.no_verify, allow_protocol_mismatch=args.allow_protocol_mismatch)
    files = write_outputs(args.out_dir, summary, arrays, rows)
    for name, mat in summary["materials"].items():
        flow = mat["cells"]["flow"][summary["evaluator"]]
        print("%s: NRMSE %s; cal. cov90 %s; mu0 est %.3f (true %s)" % (
            name, _triple([flow[m]["nrmse"] for m in MODES]),
            _triple([None if mat["conformal"][m] is None else mat["conformal"][m]["conformal_coverage"]
                     for m in MODES]), mat["mu0_estimate_mean"], mat["true_mu0"]))
    if summary["smoke"]:
        print("SMOKE inputs: software check only, no number may be quoted")
    print("wrote " + ", ".join(str(f) for f in files))


if __name__ == "__main__":
    main()
