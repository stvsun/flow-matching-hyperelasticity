"""Evaluation harness v2: rank sampler / corrector interventions on the corrected target.

Replaces the scoring target of experiment_compare.py (Codex, 2026-09-24) by
Treloar's primary 1944 tables and adds noisy, estimated-modulus synthetic
analogues; reuses its cache, modulus-estimator and corrector pieces by import.

Suites (treloar_cv.py builds the cases):
  T   Treloar primary in-grid tables, interleaved 3-fold CV per mode (fold k
      conditions on index % 3 != k, scores index % 3 == k with lambda >= 1.1;
      the lambda = 1 anchor never conditions or scores), mu0 per fold from its
      conditioning points only. Default 200 members x seeds 2026/2027/2028.
      In-grid = the loading path lies inside the --db-path grid (default
      ``--treloar-subset grid``) or, with ``--treloar-subset legacy``, the
      fixed MODEL_GRID subsets (13 / 14 / 12 points), which the shipped grid
      reproduces exactly. S1 / V use the same Treloar positions.
  S0  Codex's 130 fresh synthetic test laws in Codex's protocol (noise-free,
      analytic mu0, 10/101 conditioning). Default 64 members x seed 20260926.
  S1  The same laws at the Treloar positions with the T folds, 2 % multiplicative
      noise on the conditioning stresses, mu0 estimated. 64 x 1.
  V   Codex's 65 validation laws with the S1 design: hyper-parameter
      selection only, never a test result. 64 x 1.
  X_<name>
      Custom law cases, one suite each (``--custom-case NAME=SPEC.json``,
      repeatable; selected with ``--suites ...,X`` and by default when given):
      stress tables of a material outside the database (e.g. the synthetic
      Yeoh polyurea / polyurethane of Sections 6.3-6.4), from a law of one of
      the 13 families plus stretches, or explicit tables
      (treloar_cv.custom_case, schema custom_law_case/1). Scored exactly like
      T: in-grid points, interleaved folds, per-fold mu0 from the
      conditioning points, point bootstrap for the effects, Ogden-6 / NH
      baselines, and the exact law's surface as evaluator floor when a law is
      given. --custom-members / --custom-seeds (default: T's). Standard
      suites, their jobs, shards and cache identities are unchanged by
      adding custom cases.

Cells: sampler {base, deconv (deconv_lambda 0.1, readout_t 0.96)} x corrector
{none, bilinear (Codex's 5-iteration L-BFGS, conditioning targets), mesh_ls
(ls_rho, ls_gamma)}; strict S3 for every cell, no smoothing, 50 midpoint
steps. Baselines on the same folds: a six-term Ogden basis least-squares fit
(exponents -2, -1, 1, 2, 3, 4, ridge 1e-3, conditioning points only, from a
zero energy) and neo-Hookean at the fold's conditioning-estimated mu0 (also
in S0, where the flow cells keep Codex's analytic mu0; ``--nh-mu0
generation`` = the modulus the flow was generated with, the first version's
behaviour). Synthetic suites also score the exact analytic surface (the
evaluator floor).

Evaluators: 'mesh_log' (primary; mesh_stress_operator.MeshStressOperator with
mesh_log_coords=True, the operator behind every reported number; its
triangulation rule, ``--mesh-triangulation`` grid_bs (deterministic cell
diagonals; the default unless $FLOW_MESH_TRIANGULATION names another rule) or
delaunay (legacy qhull choice), recorded as resolved in the config, applies to every mesh
operator of the run, i.e. also the mesh_ls corrector and the mesh-space Ogden
fit, and is part of every post / baseline cache identity) and
'bilinear_cd' (secondary; bilinear central differences,
inference_corrector.evaluate_path_stress_torch, on the points the primary
retains). Baselines are also scored 'analytic' (closed-form stress of the
fitted law).

Metrics per mode and cell (treloar_cv fixes one NRMSE denominator per case
and mode = range of the true stress over all scorable points; errors pool
over folds): NRMSE of the ensemble mean, its interpolation-only and
extrapolation-only parts (scored stretch above the fold's largest
conditioning stretch), bias-only NRMSE (MSE minus the Monte-Carlo variance
of the mean, var/n), 50 / 90 % central-interval coverage and width, CRPS in %
of range, and the strict-S3 discrete Baker-Ericksen violating fraction of the
members (median, max) and of the mean surface over the full grid, the ordered
wedge lambda1 >= lambda2 >= lambda3 and the loading-path region. Paired
bootstrap 95 % CIs for every delta: scored points for T, laws resampled by
family clusters for S0 / S1 / V; no CI (delta only) below
``--min-bootstrap-units`` (5) resampling units, e.g. the single extrapolated
Treloar point per mode (1 = the first version, which reported a collapsed
[delta, delta] interval there).

Execution (see scripts/run_experiment_v2.sh for the Euler invocation):
    python experiment_v2.py --phase generate --device cuda --output-root ROOT \
        --db-path DB --data-dir DATA --checkpoint shipped=CKPT [--checkpoint name=CKPT ...]
    CUDA_VISIBLE_DEVICES="" python experiment_v2.py --phase post --device cpu --shard 0/4 ...
    CUDA_VISIBLE_DEVICES="" python experiment_v2.py --phase report --device cpu ...
Raw ensembles are generated once per (checkpoint, sampler, suite, case,
fold, seed) and cached (npz + sha256 sidecar, experiment_compare.save_cache);
S3, correctors and scoring run on CPU from those caches. Every cache has an
input signature, so interrupted runs resume and stale caches regenerate. The
generation device and software versions are provenance, recorded in each raw
cache's metadata and summarised in results.json, NOT part of its signature:
ensembles generated on the GPU are found by CPU post-processing. The report
loads every cache through its signature too, so a report with other options
or code than the post phase lists the cells as stale instead of relabelling
old numbers. Without ``--allow-partial`` the process exits with status 3 when
post finds a raw cache missing or the report is partial.
``--smoke`` (2 cases per synthetic suite, 4 members, one T seed, 4 steps,
200 bootstrap draws) writes to ROOT/smoke and never supports a claim.

Outputs in ROOT (or ROOT/smoke): results.json, per_case.csv, aggregate.csv,
effects.csv (paired deltas vs base/none on the same checkpoint, vs the first
checkpoint in the same cell, and baselines vs base/none), summary.md,
points.npz (per-point ensemble summaries for analyze_experiment_v2.py),
manifests/<utc>_<phases>[_shard]_pid.json (one per invocation: options,
code / checkpoint / data hashes, environment) and manifest.json (written by
unsharded invocations: the latest one plus a summary of every invocation).

Grid identity (2026-09-25): every --checkpoint is compared with the grid of
--db-path when the run context is built (every phase): by grid signature, or
for legacy checkpoints through their inferred linear axes / grid size (with a
warning). A checkpoint trained on another grid raises
grid_identity.GridMismatchError; the outcome is recorded per checkpoint in the
manifest (checkpoints.<name>.grid; not part of any cache identity), and
generate_flow.generate_ensemble repeats the check before sampling. The pools
(--data-dir) must be on the --db-path grid (check_pool_grid); for a database
on another grid rebuild them from the SAME laws with
rebuild_comparison_pool.py (same parameters and sample ids, analytic stresses
re-evaluated, surfaces on the new grid).
"""
import argparse
import contextlib
import functools
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

import grid_triangulation
import treloar_cv
from admissibility import BE_PATH_RADIUS_LOG, BE_PATH_RADIUS_PX, PATH_ROI_METRICS
from experiment_compare import json_safe, load_cache, save_cache, sha256_file, signature, write_csv

HERE = Path(__file__).resolve().parent
DB_CODE = HERE.parent / "hyperelastic_database"

# 2: device / environment moved out of the raw-cache identity (provenance only),
# per-fold mu0_estimate in the cases, per-invocation manifests.
SCHEMA_VERSION = 2
METRIC_VERSION = 1
MODES = treloar_cv.MODES
SUITES = treloar_cv.SUITES
SYNTHETIC_SUITES = treloar_cv.SYNTHETIC_SUITES
# --suites selector of every --custom-case (suites X_<name>, after SUITES).
CUSTOM_SELECTOR = "X"
SAMPLERS = ("base", "deconv")
CORRECTORS = ("none", "bilinear", "mesh_ls")
REFERENCE_CELL = ("base", "none")
EVALUATORS = ("mesh_log", "bilinear_cd")
PRIMARY_EVALUATOR = "mesh_log"
BASELINES = ("ogden6", "nh")
FLOOR = "exact"
REGIONS = ("full", "wedge", "path")
BE_TOL_REL = 0.02
BILINEAR_DELTA = 0.005
DEFAULT_LAMBDA_SMOOTH = 0.1   # train_flow*.py --lambda_smooth default
# Fewest resampling units (scored points for T, family clusters otherwise) for
# which a bootstrap CI is reported; with fewer, the percentile interval is
# degenerate ([delta, delta] for one unit) and only the delta is reported.
MIN_BOOTSTRAP_UNITS = 5
NH_MU0_SOURCES = ("estimate", "generation")
# --treloar-subset: 'grid' = in-grid points of the --db-path grid, 'legacy' =
# the fixed MODEL_GRID subsets of treloar_data (identical on the shipped grid).
TRELOAR_SUBSETS = ("grid", "legacy")
EXIT_PARTIAL = 3
OGDEN_BASIS_ALPHAS = (-2.0, -1.0, 1.0, 2.0, 3.0, 4.0)
MODE_WEIGHTS_151 = {"uniaxial": 1.0, "pure_shear": 1.0, "equibiaxial": 5.0}
_PATH_EXPONENT = {"uniaxial": -0.5, "pure_shear": -1.0, "equibiaxial": -2.0}
EFFECT_METRICS = ("nrmse", "nrmse_interp", "nrmse_extrap", "nrmse_bias", "crps_pct", "cov90",
                  "width90_pct")
METRIC_KEYS = ("nrmse", "nrmse_interp", "nrmse_extrap", "nrmse_bias", "cov50", "cov90",
               "width50_pct", "width90_pct", "crps_pct", "max_err_pct", "nrmse_cond_obs")
COUNT_KEYS = ("n_points", "n_interp", "n_extrap", "n_excluded", "n_members", "invalid_members")

# Modules whose content determines a raw ensemble / a post-processed score.
GENERATION_MODULES = ("generate_flow.py", "flow_matching.py", "flow_unet.py", "experimental_data.py",
                      "stress_obs.py", "flow_utils.py", "stress_formulas.py")
POST_MODULES = ("experiment_v2.py", "treloar_cv.py", "experiment_compare.py",
                "generate_rubber_ensemble.py", "inference_corrector.py", "mesh_stress_operator.py",
                "admissibility.py", "stress_formulas.py", "grid_triangulation.py",
                # inference_corrector (bilinear_cd evaluator, mesh_ls corrector)
                # maps stretches to pixels through grid_coords
                "grid_coords.py")
MANIFEST_MODULES = tuple(sorted(set(GENERATION_MODULES + POST_MODULES + (
    "analyze_experiment_v2.py", "comparison_data.py", "treloar_data.py", "mesh_output.py",
    "grid_identity.py", "rebuild_comparison_pool.py"))))
MANIFEST_DB_MODULES = ("stress_paths.py", "curate_treloar_db.py", "curate_treloar_principal_db.py")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _int_list(text):
    return [int(v) for v in str(text).split(",") if v.strip()]


def _name_list(allowed):
    def parse(text):
        names = [v.strip() for v in str(text).split(",") if v.strip()]
        bad = [n for n in names if n not in allowed]
        if bad or not names:
            raise argparse.ArgumentTypeError("choose from %s, got %s" % (",".join(allowed), text))
        return names
    return parse


def _optional_float(text):
    return None if str(text).lower() in ("none", "off") else float(text)


def _float_or_auto(text):
    return "auto" if str(text).lower() == "auto" else float(text)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("generate", "post", "report", "all"), default="all")
    p.add_argument("--output-root", required=True,
                   help="run directory, e.g. /raid/ws2414/experiments/<run_id>")
    p.add_argument("--db-path", required=True,
                   help="training database (grid, mask, normalisation context of generate_flow)")
    p.add_argument("--data-dir", default=None,
                   help="Codex's comparison pool (test/ and validation/); needed for S0/S1/V")
    p.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH",
                   help="repeatable; the first is the reference checkpoint of the effects")
    p.add_argument("--suites", type=_name_list(SUITES + (CUSTOM_SELECTOR,)), default=None,
                   help="default %s (plus %s when --custom-case is given); %s = every --custom-case"
                        % (",".join(SUITES), CUSTOM_SELECTOR, CUSTOM_SELECTOR))
    p.add_argument("--custom-case", action="append", default=[], metavar="NAME=SPEC.json",
                   help="repeatable: a custom law case scored like T as suite X_NAME "
                        "(treloar_cv.custom_case, schema %s)" % treloar_cv.CUSTOM_SPEC_SCHEMA)
    p.add_argument("--custom-members", type=int, default=None,
                   help="members of the custom suites (default: --t-members)")
    p.add_argument("--custom-seeds", type=_int_list, default=None,
                   help="seeds of the custom suites (default: --t-seeds)")
    p.add_argument("--samplers", type=_name_list(SAMPLERS), default=list(SAMPLERS))
    p.add_argument("--correctors", type=_name_list(CORRECTORS), default=list(CORRECTORS))
    p.add_argument("--deconv-lambda", type=_float_or_auto, default=0.1,
                   help="'deconv' sampler: the checkpoint's lambda_smooth, or 'auto' = read it per "
                        "checkpoint from flow_config.loss_weights (unrecorded -> the training default "
                        "%g, recorded as such in the manifest)" % DEFAULT_LAMBDA_SMOOTH)
    p.add_argument("--readout-t", type=_optional_float, default=0.96,
                   help="'deconv' sampler: endpoint readout time (none = off)")
    p.add_argument("--steps", type=int, default=50, help="midpoint steps (2 network calls each)")
    p.add_argument("--s3-mode", choices=("strict", "renorm", "legacy"), default="strict",
                   help="S3 average of every cell; 'legacy' = Codex's frozen production S3")
    p.add_argument("--ls-rho", type=float, default=1e4)
    p.add_argument("--ls-gamma", type=float, default=1.0)
    p.add_argument("--ls-laplacian", choices=("index", "log"), default="index")
    p.add_argument("--t-members", type=int, default=200)
    p.add_argument("--t-seeds", type=_int_list, default=[2026, 2027, 2028])
    p.add_argument("--synthetic-members", type=int, default=64, help="S0, S1 and V")
    p.add_argument("--synthetic-seeds", type=_int_list, default=[20260926], help="S0, S1 and V")
    p.add_argument("--max-cases", type=int, default=None, help="first N laws per synthetic suite")
    p.add_argument("--per-family", type=int, default=None,
                   help="first N laws of every family per synthetic suite (quick subsets)")
    p.add_argument("--n-folds", type=int, default=treloar_cv.DEFAULT_N_FOLDS)
    p.add_argument("--min-score-stretch", type=float, default=treloar_cv.DEFAULT_MIN_SCORE_STRETCH)
    p.add_argument("--noise-rel", type=float, default=treloar_cv.DEFAULT_NOISE_REL,
                   help="S1/V multiplicative noise on the conditioning stresses")
    p.add_argument("--noise-seed", type=int, default=treloar_cv.DEFAULT_NOISE_SEED)
    p.add_argument("--ogden-ridge", type=float, default=1e-3)
    p.add_argument("--ogden-fit-space", choices=("analytic", "mesh"), default="analytic",
                   help="fit the basis stresses in closed form (baseline_treloar.py) or through "
                        "the primary evaluator (exp_h_final.py Basis)")
    p.add_argument("--ogden-weights", choices=("plain", "mode_mean"), default="plain",
                   help="'plain' = unweighted squares; 'mode_mean' = 1/1/5 weights over per-mode means")
    p.add_argument("--nh-mu0", choices=NH_MU0_SOURCES, default="estimate",
                   help="neo-Hookean baseline modulus: 'estimate' = the fold's conditioning-only "
                        "estimate in every suite; 'generation' = the modulus the flow was generated "
                        "with (analytic in S0; the first version's behaviour)")
    p.add_argument("--mesh-triangulation", choices=grid_triangulation.RULES, default=None,
                   help="triangulation of every mesh operator (evaluator, mesh_ls corrector, "
                        "mesh-space Ogden fit): grid_bs (every grid cell split along its "
                        "top-left/bottom-right diagonal, platform independent) or delaunay (legacy: "
                        "qhull's round-off choice). Default: the process default, grid_bs unless "
                        "$FLOW_MESH_TRIANGULATION names another rule; the rule used is recorded "
                        "in the config and is part of the post / baseline cache identity")
    p.add_argument("--be-roi-lam-max", type=float, default=3.5,
                   help="loading-path region of the BE check (admissibility.path_neighbourhood_mask)")
    p.add_argument("--be-roi-metric", choices=PATH_ROI_METRICS, default="log",
                   help="width of the loading-path BE region: 'log' = %.2f in log-stretch units "
                        "(grid independent; default), 'px' = %g median grid steps (the first "
                        "version: 1086 px on the shipped grid vs 990 with 'log')"
                        % (BE_PATH_RADIUS_LOG, BE_PATH_RADIUS_PX))
    p.add_argument("--treloar-subset", choices=TRELOAR_SUBSETS, default="grid",
                   help="Treloar points of suite T and the S1 / V positions: 'grid' = those whose "
                        "loading path lies inside the --db-path grid (default); 'legacy' = the "
                        "fixed MODEL_GRID subsets (13 / 14 / 12 points) for comparability across "
                        "grids. Identical on the shipped grid.")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=20260925)
    p.add_argument("--min-bootstrap-units", type=int, default=MIN_BOOTSTRAP_UNITS,
                   help="report a CI only with at least this many resampling units (points for T, "
                        "family clusters otherwise); 1 = the first version (a single unit gives a "
                        "collapsed [delta, delta] interval)")
    p.add_argument("--device", default="cuda",
                   help="generation device (provenance only, not part of any cache signature); "
                        "post-processing is CPU")
    p.add_argument("--shard", default="0/1", help="i/n: this process handles jobs j with j %% n == i")
    p.add_argument("--allow-partial", action="store_true",
                   help="exit 0 even when post finds raw caches missing or the report is partial "
                        "(default: exit status %d)" % EXIT_PARTIAL)
    p.add_argument("--smoke", action="store_true",
                   help="2 cases per synthetic suite, 4 members, one T seed, 4 steps; never a claim")
    return p


def config_from_args(args):
    """Plain, JSON-serialisable configuration (the smoke overrides applied)."""
    checkpoints = []
    for spec in args.checkpoint:
        if "=" not in spec:
            raise ValueError("--checkpoint expects NAME=PATH, got %r" % spec)
        name, path = spec.split("=", 1)
        if not re.match(r"^[A-Za-z0-9_.-]+$", name) or name in [c[0] for c in checkpoints]:
            raise ValueError("invalid or duplicate checkpoint name %r" % name)
        checkpoints.append((name, str(Path(path).expanduser())))
    shard_i, shard_n = (int(v) for v in str(args.shard).split("/"))
    if not 0 <= shard_i < shard_n:
        raise ValueError("--shard must be i/n with 0 <= i < n")
    custom = load_custom_cases(args.custom_case)
    cfg = {
        "output_root": str(Path(args.output_root).expanduser()),
        "db_path": str(Path(args.db_path).expanduser()),
        "data_dir": None if args.data_dir is None else str(Path(args.data_dir).expanduser()),
        "checkpoints": checkpoints, "suites": resolve_suites(args.suites, custom),
        "samplers": list(args.samplers), "correctors": list(args.correctors),
        "sampler_configs": {"base": {"deconv_lambda": 0.0, "readout_t": None},
                            "deconv": {"deconv_lambda": args.deconv_lambda,
                                       "readout_t": args.readout_t}},
        "steps": int(args.steps), "s3_mode": args.s3_mode,
        "ls": {"ls_rho": float(args.ls_rho), "ls_gamma": float(args.ls_gamma),
               "ls_laplacian": args.ls_laplacian},
        "members": {"T": int(args.t_members), "S0": int(args.synthetic_members),
                    "S1": int(args.synthetic_members), "V": int(args.synthetic_members)},
        "seeds": {"T": list(args.t_seeds), "S0": list(args.synthetic_seeds),
                  "S1": list(args.synthetic_seeds), "V": list(args.synthetic_seeds)},
        "max_cases": args.max_cases, "per_family": args.per_family, "n_folds": int(args.n_folds),
        "min_score_stretch": float(args.min_score_stretch),
        "noise_rel": float(args.noise_rel), "noise_seed": int(args.noise_seed),
        "ogden": {"alphas": list(OGDEN_BASIS_ALPHAS), "ridge": float(args.ogden_ridge),
                  "fit_space": args.ogden_fit_space, "weights": args.ogden_weights},
        "nh_mu0": args.nh_mu0,
        # the rule actually used (None = process default: grid_bs or $FLOW_MESH_TRIANGULATION)
        "mesh_triangulation": grid_triangulation.resolve_rule(args.mesh_triangulation),
        "be_roi_lam_max": float(args.be_roi_lam_max), "be_roi_metric": args.be_roi_metric,
        "treloar_subset": args.treloar_subset, "be_tol_rel": BE_TOL_REL,
        "bilinear_delta": BILINEAR_DELTA,
        "bootstrap": int(args.bootstrap), "bootstrap_seed": int(args.bootstrap_seed),
        "min_bootstrap_units": max(int(args.min_bootstrap_units), 1),
        "device": args.device, "shard": [shard_i, shard_n], "smoke": bool(args.smoke),
        "allow_partial": bool(args.allow_partial),
    }
    if custom:
        # only with --custom-case, so the configuration of a standard run is unchanged
        cfg["custom_cases"] = custom
        for cc in custom:
            cfg["members"][cc["suite"]] = int(args.t_members if args.custom_members is None
                                              else args.custom_members)
            cfg["seeds"][cc["suite"]] = list(args.t_seeds if args.custom_seeds is None else args.custom_seeds)
    if args.smoke:
        cfg["members"] = {s: 4 for s in cfg["members"]}
        cfg["seeds"]["T"] = cfg["seeds"]["T"][:1]
        cfg["seeds"].update({s: cfg["seeds"][s][:1] for s in SYNTHETIC_SUITES})
        cfg["seeds"].update({cc["suite"]: cfg["seeds"][cc["suite"]][:1] for cc in custom})
        cfg["max_cases"] = 2 if args.max_cases is None else min(2, args.max_cases)
        cfg["steps"] = min(cfg["steps"], 4)
        cfg["bootstrap"] = min(cfg["bootstrap"], 200)
    if any(s in cfg["suites"] for s in SYNTHETIC_SUITES) and cfg["data_dir"] is None:
        raise ValueError("--data-dir is required for the S0/S1/V suites")
    return cfg


def load_custom_cases(items):
    """[{name, suite, spec_path, spec_sha256, spec}] of the --custom-case NAME=SPEC.json options
    (specs validated by treloar_cv.validate_custom_spec)."""
    out, seen = [], set()
    for item in items or ():
        if "=" not in item:
            raise ValueError("--custom-case expects NAME=SPEC.json, got %r" % item)
        name, path = item.split("=", 1)
        treloar_cv.check_custom_name(name)
        if name in seen:
            raise ValueError("duplicate custom case name %r" % name)
        seen.add(name)
        path = Path(path).expanduser()
        spec = json.loads(path.read_text(encoding="utf-8"))
        treloar_cv.validate_custom_spec(spec)
        out.append({"name": name, "suite": treloar_cv.custom_suite(name), "spec_path": str(path),
                    "spec_sha256": sha256_file(path), "spec": spec})
    return out


def resolve_suites(requested, custom):
    """Suites of the run: ``requested`` (None = SUITES) with the selector X
    replaced by the custom suites; X is the default when custom cases are
    given, and custom cases and X require each other."""
    names = [cc["suite"] for cc in custom]
    if requested is None:
        return list(SUITES) + names
    if CUSTOM_SELECTOR in requested and not custom:
        raise ValueError("--suites %s needs at least one --custom-case" % CUSTOM_SELECTOR)
    if custom and CUSTOM_SELECTOR not in requested:
        raise ValueError("--custom-case given but %s is not in --suites" % CUSTOM_SELECTOR)
    return [s for s in requested if s != CUSTOM_SELECTOR] + (names if CUSTOM_SELECTOR in requested else [])


def case_suites(cases):
    """Loop order of every phase: SUITES, then the custom suites of ``cases``
    in their --custom-case order (so the jobs of the standard suites, and
    their shard assignment, do not change when custom cases are added)."""
    return SUITES + tuple(s for s in cases if s not in SUITES)


def has_floor(case):
    """True when a case has an exact surface (evaluator floor): synthetic pool
    laws, and custom cases given by a law."""
    if case["suite"] in SYNTHETIC_SUITES:
        return True
    return treloar_cv.is_custom_suite(case["suite"]) and (case.get("custom") or {}).get("law") is not None


def point_bootstrap_suite(suite):
    """Suites whose effects resample scored points (one material: T and the custom suites)."""
    return suite == "T" or treloar_cv.is_custom_suite(suite)


def run_dir(cfg):
    root = Path(cfg["output_root"])
    return root / "smoke" if cfg["smoke"] else root


def corrector_config(name, cfg):
    """Keyword arguments of experiment_compare.correct_surfaces for one corrector."""
    if name == "none":
        return {}
    if name == "bilinear":
        from experiment_compare import CORRECTOR
        return dict(CORRECTOR)
    if name == "mesh_ls":
        return dict(representation="principal_stretch", convention="path", **cfg["ls"])
    raise ValueError("unknown corrector %r" % (name,))


def module_hashes(names, directory=HERE):
    return {n: sha256_file(Path(directory) / n) for n in names if (Path(directory) / n).is_file()}


@contextlib.contextmanager
def _atomic_target(path):
    """Yield a unique temporary path next to ``path`` and move it into place.

    experiment_compare.atomic_json uses the fixed name ``<file>.tmp``, so two
    processes writing one shared file (concurrent post shards) can move each
    other's temporary file away and crash; mkstemp names never collide.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        yield temp
        os.chmod(temp, 0o644)
        os.replace(temp, str(path))
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def atomic_json_unique(path, value):
    """experiment_compare.atomic_json (same format) with a per-call temporary file."""
    with _atomic_target(path) as temp:
        with open(temp, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n")


# ---------------------------------------------------------------------------
# Grid, evaluators, Baker-Ericksen regions
# ---------------------------------------------------------------------------

class Grid:
    """Axes, mask and BE regions of the production principal-stretch grid.

    ``be_roi_metric``: width of the 'path' region (admissibility.
    path_neighbourhood_mask): 'log' (default, log-stretch units, the same
    physical region on any grid) or 'px' (median grid steps, the first
    version). Part of the grid signature, so post caches follow it."""

    def __init__(self, axis1, axis3, mask, be_roi_lam_max=3.5, be_roi_metric="log"):
        from admissibility import path_neighbourhood_mask
        self.axis1 = np.asarray(axis1, dtype=np.float64)
        self.axis3 = np.asarray(axis3, dtype=np.float64)
        self.mask = np.asarray(mask, dtype=bool)
        self.X1, self.X3 = np.meshgrid(self.axis1, self.axis3, indexing="ij")
        L2 = 1.0 / (self.X1 * self.X3)
        self.regions = {
            "full": None,
            "wedge": self.mask & (self.X1 >= L2) & (L2 >= self.X3),
            "path": path_neighbourhood_mask(self.mask, self.X1, self.X3, "principal_stretch",
                                            lam_max=be_roi_lam_max, metric=be_roi_metric),
        }
        self.signature = signature({"axis1": self.axis1, "axis3": self.axis3,
                                    "mask": self.mask.astype(int), "be_roi_lam_max": be_roi_lam_max,
                                    "be_roi_metric": be_roi_metric})

    @classmethod
    def from_db(cls, db_path, be_roi_lam_max=3.5, be_roi_metric="log"):
        with np.load(str(db_path), allow_pickle=False) as db:
            axis1 = np.asarray(db["I1_grid"], dtype=np.float64)
            axis3 = np.asarray(db["I2_grid"], dtype=np.float64)
            mask = np.asarray(db["admissibility_mask"], dtype=bool)
            x1, x3 = np.meshgrid(axis1, axis3, indexing="ij")
            if "I1_2d" in db.files and (not np.array_equal(x1, db["I1_2d"])
                                        or not np.array_equal(x3, db["I2_2d"])):
                raise ValueError("database axes and stored grid coordinates differ")
        return cls(axis1, axis3, mask, be_roi_lam_max, be_roi_metric)


class Evaluators:
    """Path-stress evaluators of gridded energies.

    ``predict(name, W, mode, lams)`` returns (N, K) nominal stresses; columns
    whose stretch lies outside the primary log mesh's hull are NaN for EVERY
    evaluator (they are excluded from scoring, never extrapolated), so both
    evaluators score the same points.
    """

    def __init__(self, grid, bilinear_delta=BILINEAR_DELTA, triangulation=None):
        from mesh_stress_operator import MeshStressOperator
        self.grid = grid
        self.delta = float(bilinear_delta)
        self.op = MeshStressOperator(grid.axis1, grid.axis3, grid.mask,
                                     representation="principal_stretch", mesh_log_coords=True,
                                     triangulation=triangulation)
        self.triangulation = self.op.triangulation
        self._queries = {}

    def query(self, mode, lams):
        lams = np.asarray(lams, dtype=np.float64)
        key = (mode, lams.tobytes())
        if key not in self._queries:
            self._queries[key] = self.op.stress(mode, lams, convention="path")
        return self._queries[key]

    def retained(self, mode, lams):
        keep = np.zeros(len(np.atleast_1d(lams)), dtype=bool)
        keep[self.query(mode, lams).keep_indices] = True
        return keep

    def predict(self, name, W, mode, lams):
        W = np.asarray(W, dtype=np.float64)
        lams = np.atleast_1d(np.asarray(lams, dtype=np.float64))
        out = np.full((W.shape[0], len(lams)), np.nan)
        if not len(lams):
            return out
        q = self.query(mode, lams)
        keep = q.keep_indices
        if name == "mesh_log":
            out[:, keep] = np.asarray(q.apply(W), dtype=np.float64)
        elif name == "bilinear_cd":
            import torch
            from inference_corrector import evaluate_path_stress_torch
            with torch.no_grad():
                Wt = torch.from_numpy(np.ascontiguousarray(W))[:, None]
                P = evaluate_path_stress_torch(Wt, torch.from_numpy(lams[keep].copy()),
                                               self.grid.axis1, self.grid.axis3, mode,
                                               delta=self.delta, representation="principal_stretch",
                                               convention="path")
            out[:, keep] = P.numpy().astype(np.float64).reshape(W.shape[0], -1)
        else:
            raise ValueError("unknown evaluator %r" % (name,))
        return out


def baker_ericksen(W, grid, tol_rel=BE_TOL_REL):
    """Per member (fails, fraction) in every region; NaN for non-finite members."""
    from admissibility import check_baker_ericksen_pairwise
    W = np.asarray(W, dtype=np.float64)
    out = {}
    finite = np.all(np.isfinite(W[:, grid.mask]), axis=1)
    for region in REGIONS:
        frac = np.full(len(W), np.nan)
        fails = np.zeros(len(W), dtype=bool)
        for i in np.flatnonzero(finite):
            f, _, fr = check_baker_ericksen_pairwise(W[i], grid.mask, grid.X1, grid.X3,
                                                     "principal_stretch", tol_rel=tol_rel,
                                                     roi=grid.regions[region])
            fails[i], frac[i] = bool(f), float(fr)
        out[region] = (fails, frac)
    return out


# ---------------------------------------------------------------------------
# Baselines (analytic energies scored like every cell)
# ---------------------------------------------------------------------------

def ogden_basis_stress(mode, lams, alphas=OGDEN_BASIS_ALPHAS):
    """(K, n_alpha) nominal path stress of phi_a = (l1^a + l2^a + l3^a - 3)/a
    ('path' convention; equibiaxial per direction)."""
    lam = np.asarray(lams, dtype=np.float64)[:, None]
    a = np.asarray(alphas, dtype=np.float64)[None, :]
    return lam ** (a - 1.0) - lam ** (_PATH_EXPONENT[mode] * a - 1.0)


def ogden_basis_energy(grid, alphas=OGDEN_BASIS_ALPHAS):
    """(n_alpha, H, W) basis energies on the grid (zero outside the mask)."""
    L1, L3 = grid.X1, grid.X3
    L2 = 1.0 / (L1 * L3)
    return np.stack([(L1 ** a + L2 ** a + L3 ** a - 3.0) / a * grid.mask for a in alphas])


def fit_ogden_basis(targets, alphas=OGDEN_BASIS_ALPHAS, ridge=1e-3, weights="plain",
                    fit_space="analytic", evaluators=None):
    """Ridge least squares of W = sum_k a_k phi_k (from a zero energy) to the
    conditioning stresses only.

    ``fit_space='analytic'`` uses the closed-form basis stresses (prototype
    verify_quantify_M7/baseline_treloar.py); 'mesh' pushes the gridded basis
    through the primary evaluator (postproc/exp_h_final.py ``Basis``).
    ``weights='plain'`` weights every point 1; 'mode_mean' weights mode m by
    omega_m / K_m with omega = 1/1/5. Returns the coefficients (MPa).
    """
    alphas = tuple(float(a) for a in alphas)
    G = np.zeros((len(alphas), len(alphas)))
    r = np.zeros(len(alphas))
    phi = ogden_basis_energy(evaluators.grid, alphas) if fit_space == "mesh" else None
    for mode in MODES:
        lam = np.asarray(targets[mode]["stretch"], dtype=np.float64)
        P = np.asarray(targets[mode]["stress"], dtype=np.float64)
        if not len(lam):
            continue
        if fit_space == "analytic":
            B = ogden_basis_stress(mode, lam, alphas)
        elif fit_space == "mesh":
            keep = evaluators.retained(mode, lam)
            B = np.asarray(evaluators.query(mode, lam).apply(phi), dtype=np.float64).T
            lam, P = lam[keep], P[keep]
        else:
            raise ValueError("fit_space must be 'analytic' or 'mesh'")
        if weights == "plain":
            om = 1.0
        elif weights == "mode_mean":
            om = MODE_WEIGHTS_151[mode] / max(len(lam), 1)
        else:
            raise ValueError("weights must be 'plain' or 'mode_mean'")
        G += om * B.T @ B
        r += om * B.T @ P
    return np.linalg.solve(G + float(ridge) * np.eye(len(alphas)), r)


def basis_surface(grid, coeffs, alphas):
    return np.tensordot(np.asarray(coeffs, dtype=np.float64), ogden_basis_energy(grid, alphas), axes=1)


def nh_baseline_mu0(fold, source="estimate"):
    """Neo-Hookean baseline modulus of one fold: its conditioning-only estimate
    ('estimate', every suite) or the modulus the flow was generated with
    ('generation': analytic in S0, the first version's behaviour)."""
    if source == "estimate":
        return float(fold["mu0_estimate"])
    if source == "generation":
        return float(fold["mu0"])
    raise ValueError("nh_mu0 must be one of %s" % (NH_MU0_SOURCES,))


def baseline_laws(targets, mu0, cfg_ogden, evaluators):
    """{name: (alphas, coefficients)} of the two baselines of one fold
    (``mu0`` = the neo-Hookean modulus, see nh_baseline_mu0)."""
    a = fit_ogden_basis(targets, cfg_ogden["alphas"], cfg_ogden["ridge"], cfg_ogden["weights"],
                        cfg_ogden["fit_space"], evaluators)
    # Neo-Hookean W = mu0/2 (I1 - 3) = mu0 * phi_2.
    return {"ogden6": (tuple(cfg_ogden["alphas"]), a), "nh": ((2.0,), np.array([float(mu0)]))}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def crps_ensemble(pred, truth):
    """CRPS of the empirical member distribution at every point:
    mean|X - y| - (1/2) mean|X - X'| (Gneiting & Raftery 2007, energy form),
    with sum_ij |x_i - x_j| = 2 sum_k (2k - n + 1) x_(k) on sorted members."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    n = pred.shape[0]
    xs = np.sort(pred, axis=0)
    w = (2.0 * np.arange(n) - n + 1.0)[:, None]
    return np.mean(np.abs(pred - truth[None, :]), axis=0) - np.sum(w * xs, axis=0) / n ** 2


def point_summaries(pred, truth):
    """Per-point ensemble summaries (mean, sd, quantiles, CRPS, bias term)."""
    pred = np.asarray(pred, dtype=np.float64)
    n = pred.shape[0]
    q = np.percentile(pred, [5, 25, 50, 75, 95], axis=0)
    var = pred.var(axis=0, ddof=1) if n > 1 else np.zeros(pred.shape[1])
    mean = pred.mean(axis=0)
    return {"mean": mean, "sd": np.sqrt(var), "q05": q[0], "q25": q[1], "q50": q[2],
            "q75": q[3], "q95": q[4], "crps": crps_ensemble(pred, truth),
            "sq_err": (mean - truth) ** 2, "bias_sq": (mean - truth) ** 2 - var / n}


def ensemble_metrics(pred, truth, value_range, extrap=None, retained=None,
                     cond_pred=None, cond_obs=None):
    """Metrics of one pooled (members x points) prediction on a fixed range.

    Columns with ``retained`` False (outside the evaluator's hull) are
    dropped and counted; a member that is non-finite at any retained point
    makes every metric unavailable (None), as in experiment_compare.
    """
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    n_all = truth.size
    retained = np.ones(n_all, dtype=bool) if retained is None else np.asarray(retained, dtype=bool)
    extrap = np.zeros(n_all, dtype=bool) if extrap is None else np.asarray(extrap, dtype=bool)
    pred, truth, extrap = pred[:, retained], truth[retained], extrap[retained]
    n = pred.shape[0]
    out = {"n_points": int(truth.size), "n_interp": int((~extrap).sum()), "n_extrap": int(extrap.sum()),
           "n_excluded": int(n_all - truth.size), "n_members": int(n),
           "invalid_members": int(np.sum(~np.all(np.isfinite(pred), axis=1)))}
    out.update({k: None for k in METRIC_KEYS})
    rng = float(value_range)
    if truth.size == 0 or out["invalid_members"] or not np.isfinite(truth).all() or rng <= 0:
        return out
    s = point_summaries(pred, truth)
    err_sq = s["sq_err"]

    def nrmse(sel, values=err_sq):
        if not np.any(sel):
            return None
        return float(100.0 * np.sqrt(max(float(np.mean(values[sel])), 0.0)) / rng)

    everything = np.ones(truth.size, dtype=bool)
    out.update(nrmse=nrmse(everything), nrmse_interp=nrmse(~extrap), nrmse_extrap=nrmse(extrap),
               nrmse_bias=nrmse(everything, s["bias_sq"]),
               crps_pct=float(100.0 * np.mean(s["crps"]) / rng),
               max_err_pct=float(100.0 * np.sqrt(np.max(err_sq)) / rng))
    if n > 1:
        for level, (lo, hi) in ((50, (s["q25"], s["q75"])), (90, (s["q05"], s["q95"]))):
            out["cov%d" % level] = float(np.mean((truth >= lo) & (truth <= hi)))
            out["width%d_pct" % level] = float(100.0 * np.mean(hi - lo) / rng)
    if cond_pred is not None and cond_obs is not None:
        cp = np.asarray(cond_pred, dtype=np.float64)
        co = np.asarray(cond_obs, dtype=np.float64)
        ok = np.all(np.isfinite(cp), axis=0)
        if ok.any() and np.all(np.isfinite(cp[:, ok])):
            out["nrmse_cond_obs"] = float(100.0 * np.sqrt(np.mean((cp[:, ok].mean(0) - co[ok]) ** 2)) / rng)
    return out


# ---------------------------------------------------------------------------
# Cases and jobs
# ---------------------------------------------------------------------------

def treloar_grid(cfg, grid=None):
    """Grid whose in-grid Treloar points T and S1 / V use: ``grid`` (the
    --db-path grid; read from cfg['db_path'] when not given) for
    cfg['treloar_subset'] == 'grid' (the default, also for configurations
    written before the option existed), None (the legacy MODEL_GRID subsets)
    for 'legacy'."""
    subset = cfg.get("treloar_subset", "grid")
    if subset == "legacy":
        return None
    if subset != "grid":
        raise ValueError("treloar_subset must be one of %s, got %r" % (TRELOAR_SUBSETS, subset))
    if grid is None:
        with np.load(str(cfg["db_path"]), allow_pickle=False) as db:
            grid = {"axis1": np.asarray(db["I1_grid"], dtype=np.float64),
                    "axis3": np.asarray(db["I2_grid"], dtype=np.float64),
                    "mask": np.asarray(db["admissibility_mask"], dtype=bool)}
    return grid


def build_cases(cfg, grid=None):
    """{suite: [case]} for the configured suites, and the pools used.

    ``grid``: the --db-path Grid (read from cfg['db_path'] when omitted and
    needed); see treloar_grid for which Treloar points it selects (and which
    points of a custom case lie in the grid)."""
    cases, pools = {}, {}
    tgrid = None
    custom = [cc for cc in cfg.get("custom_cases", []) if cc["suite"] in cfg["suites"]]
    if any(s in cfg["suites"] for s in ("T", "S1", "V")) or custom:
        tgrid = treloar_grid(cfg, grid)
    if "T" in cfg["suites"]:
        cases["T"] = [treloar_cv.treloar_case("primary", cfg["n_folds"], cfg["min_score_stretch"],
                                              grid=tgrid)]
    for suite in SYNTHETIC_SUITES:
        if suite not in cfg["suites"]:
            continue
        subset = treloar_cv.POOL_SUBSETS[suite]
        if subset not in pools:
            pools[subset] = treloar_cv.load_pool(Path(cfg["data_dir"]) / subset)
        cases[suite] = treloar_cv.synthetic_cases(
            pools[subset], suite, n_folds=cfg["n_folds"], min_score_stretch=cfg["min_score_stretch"],
            noise_rel=cfg["noise_rel"], noise_seed=cfg["noise_seed"], max_cases=cfg["max_cases"],
            per_family=cfg.get("per_family"), grid=tgrid)
    for cc in custom:
        cases[cc["suite"]] = [treloar_cv.custom_case(cc["name"], cc["spec"], cfg["n_folds"],
                                                     cfg["min_score_stretch"], cfg["noise_seed"],
                                                     grid=tgrid)]
    return cases, pools


def check_pool_grid(pools, grid):
    for name, pool in pools.items():
        if (not np.array_equal(np.asarray(pool["I1_grid"], dtype=np.float64), grid.axis1)
                or not np.array_equal(np.asarray(pool["I2_grid"], dtype=np.float64), grid.axis3)
                or not np.array_equal(np.asarray(pool["admissibility_mask"], dtype=bool), grid.mask)):
            raise ValueError("pool %s was built on a different grid than --db-path; rebuild the pool "
                             "for this database from the same laws with rebuild_comparison_pool.py "
                             "--pool-dir <old data dir> --db-path <db> --output-dir <new data dir>" % name)


def checkpoint_grid_check(path, db_path, log=print):
    """Grid of checkpoint ``path`` vs the grid of ``db_path`` (grid_identity).

    Raises grid_identity.GridMismatchError when the checkpoint was trained on
    another grid. Legacy checkpoints (no grid signature) are compared through
    their inferred linear axes or their grid size, with a logged warning. A
    file torch cannot read (test stubs) is recorded as 'unreadable' and
    logged; generate_flow.load_checkpoint would refuse it anyway. Returns the
    record stored in the manifest (checkpoints.<name>.grid)."""
    from grid_identity import (check_checkpoint_grid, db_grid_record, db_normalization_fn,
                               load_checkpoint_grid_record)
    db_rec = db_grid_record(str(db_path))
    try:
        rec = load_checkpoint_grid_record(path)
    except Exception as exc:
        log("[warning] checkpoint %s: grid record unreadable (%s); grid not checked"
            % (path, type(exc).__name__))
        return {"status": "unreadable", "source": None, "checkpoint_signature": None,
                "db_signature": db_rec["signature"]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = check_checkpoint_grid(rec, db_rec, label="checkpoint %s" % path, flag="(no override in the harness)",
                                    db_normalization=db_normalization_fn(str(db_path)))
    for w in caught:
        log("[warning] %s" % w.message)
    return {"status": res["status"], "source": res["source"], "compared": res["compared"],
            "checkpoint_signature": rec.get("signature"), "db_signature": db_rec["signature"]}


def generation_seed(seed, fold):
    """torch / numpy seed of one ensemble. Independent of checkpoint, sampler and
    case (common random numbers, as in experiment_compare); fold 0 = ``seed``."""
    return int(seed) + 1009 * int(fold)


def sampler_available(context, ckpt, sampler):
    """False for the 'deconv' cell of a checkpoint whose 'auto' lambda was
    refused (resolve_deconv_lambda); the reason is in context / the manifest."""
    if sampler != "deconv" or context is None:
        return True
    entry = context.get("deconv_lambda", {}).get(ckpt)
    return entry is None or entry["value"] is not None


def ensemble_jobs(cfg, cases, context=None):
    """Deterministic list of (checkpoint, sampler, suite, case index, fold, seed);
    cells refused by sampler_available are left out. The jobs of the custom
    suites follow every job of the standard suites, so adding custom cases
    leaves the standard jobs and their shard assignment unchanged."""
    jobs = []
    suites = case_suites(cases)
    for group in (suites[:len(SUITES)], suites[len(SUITES):]):
        for ckpt, _ in cfg["checkpoints"]:
            for sampler in cfg["samplers"]:
                if not sampler_available(context, ckpt, sampler):
                    continue
                for suite in group:
                    for ci, case in enumerate(cases.get(suite, [])):
                        for k in range(case["n_folds"]):
                            for seed in cfg["seeds"][suite]:
                                jobs.append((ckpt, sampler, suite, ci, k, int(seed)))
    return jobs


def _shard(items, cfg):
    i, n = cfg["shard"]
    return [item for j, item in enumerate(items) if j % n == i]


def raw_path(root, ckpt, sampler, case, k, seed):
    return (root / "caches" / "raw" / ckpt / sampler / case["suite"] / case["case_id"]
            / ("f%d_s%d.npz" % (k, seed)))


def post_path(root, ckpt, sampler, case, k, seed, corrector):
    return (root / "caches" / "post" / ckpt / sampler / case["suite"] / case["case_id"]
            / ("f%d_s%d__%s.npz" % (k, seed, corrector)))


def baseline_path(root, case):
    return root / "caches" / "baselines" / case["suite"] / (case["case_id"] + ".npz")


def checkpoint_loss_weights(checkpoint_path):
    """flow_config.loss_weights of a checkpoint ({} when not recorded)."""
    import torch
    try:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:   # torch < 1.13 has no weights_only argument
        ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    config = ckpt.get("flow_config") if isinstance(ckpt, dict) else None
    return dict((config or {}).get("loss_weights") or {})


def resolve_deconv_lambda(checkpoint_path, requested):
    """(value, source) of the 'deconv' sampler's lambda for one checkpoint.

    A number is used as given. 'auto' reads the checkpoint's
    flow_config.loss_weights through generate_flow.deconv_lambda_from_loss_weights.
    Only a checkpoint that does not record lambda_smooth at all (the shipped
    stage-3 checkpoint) gets the training default. A fine-tune with
    --lambda_smooth 0 resolves to 0 (no deconvolution). A checkpoint that
    generate_flow refuses (a nonzero quadratic velocity penalty, where
    (I + lambda G) over-corrects) resolves to value None: its 'deconv' cell is
    skipped and the refusal is the recorded source. Hinge-penalty warnings are
    appended to the source.
    """
    if requested != "auto":
        return float(requested), "option"
    import generate_flow
    weights = checkpoint_loss_weights(checkpoint_path)
    if "lambda_smooth" not in weights:
        return DEFAULT_LAMBDA_SMOOTH, "training default (not recorded in the checkpoint)"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = float(generate_flow.deconv_lambda_from_loss_weights(weights, source=str(checkpoint_path)))
        except ValueError as exc:
            return None, "refused, deconv cell skipped: %s" % exc
    source = "checkpoint flow_config"
    if caught:
        source += " (warning: %s)" % "; ".join(str(w.message) for w in caught)
    return value, source


def generation_kwargs(cfg, sampler, deconv_lambda=None):
    """generate_ensemble keywords of one sampler; ``deconv_lambda`` is the value
    resolved for the checkpoint (resolve_deconv_lambda) when the option is 'auto'.
    The device is not among them: it is provenance, passed to generate_raw
    separately and kept out of the raw-cache signature."""
    sc = cfg["sampler_configs"][sampler]
    lam = sc["deconv_lambda"] if deconv_lambda is None else deconv_lambda
    if lam == "auto":
        raise ValueError("resolve deconv_lambda='auto' per checkpoint first")
    return dict(sampling_method="conditioned", n_steps=int(cfg["steps"]), smooth_sigma=0.0,
                mu0_method="nh_fit", projection_mode="relaxed", projection_alpha_min=0.3,
                projection_alpha_max=1.0, final_hard_obs=True, mask_initial_noise=True,
                deconv_lambda=float(lam), readout_t=sc["readout_t"],
                corrector_backend="none")


def checkpoint_generation_kwargs(cfg, context, ckpt, sampler):
    lam = context["deconv_lambda"][ckpt]["value"] if sampler == "deconv" else None
    return generation_kwargs(cfg, sampler, lam)


def raw_identity(cfg, context, ckpt, sampler, case, k, seed):
    """Signature inputs of one raw ensemble. The generation device, torch
    version and host are provenance (``generation_provenance`` in the cache
    metadata), not identity: post-processing on another device or in another
    environment must find the ensembles generated on the GPU."""
    fold = case["folds"][k]
    return {"schema": SCHEMA_VERSION, "kind": "raw",
            "checkpoint_sha256": context["checkpoints"][ckpt]["sha256"],
            "db_sha256": context["db_sha256"], "suite": case["suite"], "case_id": case["case_id"],
            "fold": k, "experiments": treloar_cv.fold_experiments(case, k), "mu0": fold["mu0"],
            "n_members": cfg["members"][case["suite"]], "generation_seed": generation_seed(seed, k),
            "kwargs": checkpoint_generation_kwargs(cfg, context, ckpt, sampler),
            "code": context["generation_code"]}


def generation_provenance(device):
    """Where and with what one raw ensemble was generated (cache metadata only)."""
    import torch
    return {"device": str(device), "torch": torch.__version__,
            "cuda": getattr(torch.version, "cuda", None), "numpy": np.__version__,
            "python": platform.python_version(), "host": platform.node(),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}


def provenance_label(prov):
    if not prov:
        return "unrecorded"
    return "device=%s torch=%s host=%s" % (prov.get("device"), prov.get("torch"), prov.get("host"))


@contextlib.contextmanager
def checkpoint_loader(loader=None):
    """Route generate_flow.load_checkpoint through a one-entry cache (and an
    optional replacement loader, e.g. a stub velocity model in tests)."""
    import generate_flow
    original = generate_flow.load_checkpoint
    generate_flow.load_checkpoint = functools.lru_cache(maxsize=1)(loader or original)
    try:
        yield generate_flow.load_checkpoint
    finally:
        generate_flow.load_checkpoint = original


def generate_raw(ckpt_path, db_path, case, k, seed, n_members, kwargs, device="cpu"):
    """One raw ensemble (physical W, MPa) of fold k via generate_flow.generate_ensemble."""
    import torch
    import generate_flow
    # Warm the loader cache before seeding: building the network consumes RNG
    # (experiment_compare.checkpoint_generation does the same).
    generate_flow.load_checkpoint(ckpt_path, device)
    s = generation_seed(seed, k)
    np.random.seed(s)
    torch.manual_seed(s)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(s)
    console = io.StringIO()
    with contextlib.redirect_stdout(console):   # generate_ensemble prints filter warnings
        result = generate_flow.generate_ensemble(
            ckpt_path, db_path, treloar_cv.fold_experiments(case, k), n_samples=int(n_members),
            mu0_override=float(case["folds"][k]["mu0"]), verbose=False, device=device, **kwargs)
    meta = {"sampling_config": result["sampling_config"], "console": console.getvalue()[-2000:],
            "n_observations": int(result["observations"]["n_observations"]),
            "mu0_used": float(result["observations"]["mu0"]),
            "filter_acceptance_rate": float(result["filter_stats"]["acceptance_rate"]),
            "generation_provenance": generation_provenance(device)}
    return np.asarray(result["W_all"], dtype=np.float64), meta


def run_generate(cfg, context, cases, loader=None, log=print):
    """Generate (or verify cached) raw ensembles of this shard. Returns counts."""
    root = run_dir(cfg)
    counts = {"generated": 0, "cached": 0}
    ckpt_paths = dict(cfg["checkpoints"])
    with checkpoint_loader(loader):
        for ckpt, sampler, suite, ci, k, seed in _shard(ensemble_jobs(cfg, cases, context), cfg):
            case = cases[suite][ci]
            path = raw_path(root, ckpt, sampler, case, k, seed)
            identity = raw_identity(cfg, context, ckpt, sampler, case, k, seed)
            if load_cache(path, identity) is not None:
                counts["cached"] += 1
                continue
            start = time.perf_counter()
            W, meta = generate_raw(ckpt_paths[ckpt], cfg["db_path"], case, k, seed, cfg["members"][suite],
                                   checkpoint_generation_kwargs(cfg, context, ckpt, sampler),
                                   device=cfg["device"])
            meta["generation_seconds"] = time.perf_counter() - start
            save_cache(path, identity, {"W_raw": W}, meta)
            counts["generated"] += 1
            log("[generate] %s %s %s f%d s%d (%.1fs)" % (ckpt, sampler, case["case_id"], k, seed,
                                                       meta["generation_seconds"]))
    return counts


# ---------------------------------------------------------------------------
# Post-processing: S3, correctors, scoring
# ---------------------------------------------------------------------------

def score_fold(W, case, k, evaluators, grid, prior=None):
    """Arrays of one fold's surfaces: member predictions at the scored and the
    conditioning points (both evaluators), per-member BE and correction size."""
    arrays = {}
    fold = case["folds"][k]
    for ev in EVALUATORS:
        for mode in MODES:
            fm = fold["modes"][mode]
            lam = np.asarray(case["modes"][mode]["stretch"], dtype=np.float64)
            arrays["pred__%s__%s" % (ev, mode)] = evaluators.predict(ev, W, mode, lam[fm["score_idx"]])
            arrays["cpred__%s__%s" % (ev, mode)] = evaluators.predict(ev, W, mode, fm["cond_stretch"])
    finite = np.all(np.isfinite(W[:, grid.mask]), axis=1)
    arrays["finite"] = finite
    for region, (fails, frac) in baker_ericksen(W, grid).items():
        arrays["be_fails__" + region] = fails
        arrays["be_frac__" + region] = frac
    mean_surface = W[finite].mean(axis=0, keepdims=True) if finite.any() else np.full((1,) + W.shape[1:], np.nan)
    for region, (_, frac) in baker_ericksen(mean_surface, grid).items():
        arrays["be_mean_frac__" + region] = frac
    if prior is not None:
        num = np.linalg.norm((W - prior)[:, grid.mask], axis=1)
        den = np.maximum(np.linalg.norm(prior[:, grid.mask], axis=1), 1e-12)
        arrays["correction_rel"] = num / den
    return arrays


def _corrector_summary(info):
    keep = ("backend", "n_closure_calls", "first", "last", "mesh_log_coords", "ls_rho", "ls_gamma",
            "ls_laplacian", "retained_invalid_input_indices")
    out = {k: info.get(k) for k in keep if k in info}
    out["target_excluded"] = {m: len(d.get("excluded_indices", [])) for m, d in (info.get("target_domain") or {}).items()}
    return out


def evaluator_identity(triangulation=None):
    """What fixes a mesh-evaluated score besides the code hashes: the primary
    evaluator and the triangulation rule of every mesh operator in the run
    (grid_triangulation; None = the process default). Part of every post and
    baseline cache identity, so predictions post-processed with another
    triangulation (e.g. the pre-grid_bs qhull diagonals, whose identities
    carry no rule) are never reused."""
    return {"primary": PRIMARY_EVALUATOR, "mesh_log_coords": True,
            "triangulation": grid_triangulation.resolve_rule(triangulation)}


def _context_evaluator(context):
    return context.get("evaluator") or evaluator_identity()


def post_identity(cfg, context, raw_meta_signature, raw_sha, case, k, corrector):
    fold = case["folds"][k]
    return {"schema": SCHEMA_VERSION, "kind": "post", "metric_version": METRIC_VERSION,
            "evaluator": _context_evaluator(context),
            "raw_signature": raw_meta_signature, "raw_sha256": raw_sha,
            "s3_mode": cfg["s3_mode"], "corrector": corrector,
            "corrector_config": corrector_config(corrector, cfg),
            "targets": treloar_cv.fold_targets(case, k),
            "scored": {m: case["modes"][m]["stretch"][fold["modes"][m]["score_idx"]] for m in MODES},
            "grid": context["grid_signature"], "be_tol_rel": cfg["be_tol_rel"],
            "bilinear_delta": cfg["bilinear_delta"], "code": context["post_code"]}


def run_post(cfg, context, cases, grid, evaluators, log=print):
    """S3 + correctors + scoring of every cached raw ensemble of this shard."""
    from experiment_compare import correct_surfaces
    from generate_rubber_ensemble import symmetrize_s3
    root = run_dir(cfg)
    counts = {"computed": 0, "cached": 0, "missing_raw": 0}
    for ckpt, sampler, suite, ci, k, seed in _shard(ensemble_jobs(cfg, cases, context), cfg):
        case = cases[suite][ci]
        rpath = raw_path(root, ckpt, sampler, case, k, seed)
        rid = raw_identity(cfg, context, ckpt, sampler, case, k, seed)
        if not rpath.is_file():
            counts["missing_raw"] += 1
            continue
        raw_sha = sha256_file(rpath)
        pending = []
        for corrector in cfg["correctors"]:
            ppath = post_path(root, ckpt, sampler, case, k, seed, corrector)
            ident = post_identity(cfg, context, signature(rid), raw_sha, case, k, corrector)
            if load_cache(ppath, ident) is None:
                pending.append((corrector, ppath, ident))
            else:
                counts["cached"] += 1
        if not pending:
            continue
        cached = load_cache(rpath, rid)
        if cached is None:
            counts["missing_raw"] += 1
            continue
        W_raw = cached[0]["W_raw"]
        start = time.perf_counter()
        prior = np.asarray(symmetrize_s3(W_raw, grid.X1, grid.X3, grid.mask, mode=cfg["s3_mode"]),
                           dtype=np.float64)
        s3_seconds = time.perf_counter() - start
        targets = treloar_cv.fold_targets(case, k)
        for corrector, ppath, ident in pending:
            start = time.perf_counter()
            if corrector == "none":
                W, info = prior, {"backend": "none"}
            else:
                W, info = correct_surfaces(prior, targets, (grid.axis1, grid.axis3), grid.mask,
                                           corrector, "cpu", corrector_config(corrector, cfg))
                W = np.asarray(W, dtype=np.float64)
            corr_seconds = time.perf_counter() - start
            start = time.perf_counter()
            arrays = score_fold(W, case, k, evaluators, grid, prior=prior)
            meta = {"corrector_info": _corrector_summary(info), "s3_seconds": s3_seconds,
                    "corrector_seconds": corr_seconds, "scoring_seconds": time.perf_counter() - start,
                    "generation_seconds": cached[1].get("generation_seconds"),
                    "generation_provenance": cached[1].get("generation_provenance")}
            save_cache(ppath, ident, arrays, meta)
            counts["computed"] += 1
        log("[post] %s %s %s f%d s%d (%d correctors)" % (ckpt, sampler, case["case_id"], k, seed, len(pending)))
    return counts


def baseline_identity(cfg, context, case):
    ident = {"schema": SCHEMA_VERSION, "kind": "baselines", "metric_version": METRIC_VERSION,
             "evaluator": _context_evaluator(context),
             "case": case, "ogden": cfg["ogden"], "nh_mu0": cfg["nh_mu0"], "grid": context["grid_signature"],
             "pool": context["pools"].get(treloar_cv.POOL_SUBSETS.get(case["suite"])),
             "be_tol_rel": cfg["be_tol_rel"], "bilinear_delta": cfg["bilinear_delta"],
             "code": context["post_code"]}
    if treloar_cv.is_custom_suite(case["suite"]) and has_floor(case):
        # the floor of a custom law is evaluated on the grid by the database code
        ident["law_code"] = module_hashes(MANIFEST_DB_MODULES, DB_CODE)
    return ident


def run_baselines(cfg, context, cases, pools, grid, evaluators, log=print):
    """Baseline fits and the exact-surface floor for every case of this shard (CPU)."""
    root = run_dir(cfg)
    counts = {"computed": 0, "cached": 0}
    items = [(suite, ci) for suite in case_suites(cases) for ci in range(len(cases.get(suite, [])))]
    for suite, ci in _shard(items, cfg):
        case = cases[suite][ci]
        path = baseline_path(root, case)
        ident = baseline_identity(cfg, context, case)
        if load_cache(path, ident) is not None:
            counts["cached"] += 1
            continue
        arrays, meta = {}, {"coefficients": {}}
        exact = None
        if suite in SYNTHETIC_SUITES:
            pool = pools[treloar_cv.POOL_SUBSETS[suite]]
            exact = treloar_cv.exact_surface(pool, case["pool_index"], grid.mask)[None]
        elif has_floor(case):
            exact = treloar_cv.custom_exact_surface(case, grid.X1, grid.X3, grid.mask)[None]
        for k, fold in enumerate(case["folds"]):
            laws = baseline_laws(treloar_cv.fold_targets(case, k), nh_baseline_mu0(fold, cfg["nh_mu0"]),
                                 cfg["ogden"], evaluators)
            surfaces = {name: basis_surface(grid, a, alphas)[None] for name, (alphas, a) in laws.items()}
            meta["coefficients"]["f%d" % k] = {name: {"alphas": list(alphas), "coeffs": a.tolist()}
                                               for name, (alphas, a) in laws.items()}
            if exact is not None:
                surfaces[FLOOR] = exact
            for name, W in surfaces.items():
                scored = score_fold(W, case, k, evaluators, grid)
                for key, value in scored.items():
                    arrays["%s__%s__f%d" % (name, key, k)] = value
                if name in laws:
                    alphas, a = laws[name]
                    for mode in MODES:
                        fm = fold["modes"][mode]
                        lam = np.asarray(case["modes"][mode]["stretch"], dtype=np.float64)
                        for prefix, lams in (("pred", lam[fm["score_idx"]]), ("cpred", fm["cond_stretch"])):
                            P = ogden_basis_stress(mode, lams, alphas) @ a
                            arrays["%s__%s__analytic__%s__f%d" % (name, prefix, mode, k)] = P[None]
        save_cache(path, ident, arrays, meta)
        counts["computed"] += 1
    if counts["computed"]:
        log("[baselines] %d cases computed, %d cached" % (counts["computed"], counts["cached"]))
    return counts


# ---------------------------------------------------------------------------
# Assembly of per-case records and per-point rows
# ---------------------------------------------------------------------------

def _read_sidecar(path):
    try:
        return json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_post(root, cfg, context, ckpt, sampler, case, k, seed, corrector):
    """((arrays, metadata), None) of one post cache computed with the CURRENT
    options, code and raw-ensemble identity, else (None, reason).

    The expected post identity is rebuilt from the current configuration; only
    the raw archive's sha256 is taken from the stored identity, and when the
    raw sidecar is present it must still record that sha256 (a raw ensemble
    regenerated after post-processing makes its post caches stale). Reasons:
    'absent' (no cache) or 'stale' (other options / code / raw, or corrupt).
    """
    ppath = post_path(root, ckpt, sampler, case, k, seed, corrector)
    stored = _read_sidecar(ppath)
    if stored is None or not ppath.is_file():
        return None, "absent"
    raw_sha = (stored.get("identity") or {}).get("raw_sha256")
    raw_sig = signature(raw_identity(cfg, context, ckpt, sampler, case, k, seed))
    raw_meta = _read_sidecar(raw_path(root, ckpt, sampler, case, k, seed))
    if raw_meta is not None and raw_meta.get("signature") == raw_sig and raw_meta.get("sha256") != raw_sha:
        return None, "stale"
    loaded = load_cache(ppath, post_identity(cfg, context, raw_sig, raw_sha, case, k, corrector))
    return (loaded, None) if loaded is not None else (None, "stale")


def load_baselines(root, cfg, context, case):
    """((arrays, metadata), None) of a case's baseline cache for the current
    options and code, else (None, 'absent' | 'stale')."""
    path = baseline_path(root, case)
    loaded = load_cache(path, baseline_identity(cfg, context, case))
    if loaded is not None:
        return loaded, None
    return None, ("stale" if path.is_file() else "absent")


def pooled_mode(case, fold_arrays, evaluator, mode):
    """One mode's fold predictions pooled in table-index order.

    ``fold_arrays[k]`` holds ``pred__<evaluator>__<mode>`` (members x scored
    points of fold k) and ``cpred__...`` (conditioning points). Returns
    dict(pred, idx, stretch, truth, fold, extrap, cpred, cond_obs).
    """
    md = case["modes"][mode]
    lam = np.asarray(md["stretch"], dtype=np.float64)
    P = np.asarray(md["stress"], dtype=np.float64)
    parts, cparts, idx, fold_id, extrap, cobs = [], [], [], [], [], []
    for k, arrays in enumerate(fold_arrays):
        fm = case["folds"][k]["modes"][mode]
        si = np.asarray(fm["score_idx"], dtype=int)
        parts.append(arrays["pred__%s__%s" % (evaluator, mode)])
        cparts.append(arrays["cpred__%s__%s" % (evaluator, mode)])
        cobs.append(np.asarray(fm["cond_stress"], dtype=np.float64))
        idx.append(si)
        fold_id.append(np.full(len(si), k))
        extrap.append(lam[si] > fm["cond_max_stretch"] + 1e-12)
    idx = np.concatenate(idx)
    order = np.argsort(idx, kind="stable")
    return {"pred": np.concatenate(parts, axis=1)[:, order], "idx": idx[order],
            "stretch": lam[idx[order]], "truth": P[idx[order]],
            "fold": np.concatenate(fold_id)[order], "extrap": np.concatenate(extrap)[order],
            "cpred": np.concatenate(cparts, axis=1), "cond_obs": np.concatenate(cobs)}


def record_from_folds(case, fold_arrays, evaluator_names, evaluators, head):
    """Per-mode metrics of every evaluator, physics, and the per-point rows."""
    record = dict(head)
    record["metrics"] = {}
    points = []
    for ev in evaluator_names:
        record["metrics"][ev] = {}
        for mode in MODES:
            pm = pooled_mode(case, fold_arrays, ev, mode)
            retained = evaluators.retained(mode, pm["stretch"])
            record["metrics"][ev][mode] = ensemble_metrics(
                pm["pred"], pm["truth"], case["modes"][mode]["range"], pm["extrap"], retained,
                pm["cpred"], pm["cond_obs"])
            ok = retained & np.all(np.isfinite(pm["pred"]), axis=0)
            s = point_summaries(np.where(np.isfinite(pm["pred"]), pm["pred"], 0.0), pm["truth"])
            points.append(dict(s, evaluator=ev, mode=mode, idx=pm["idx"], stretch=pm["stretch"],
                               truth=pm["truth"], fold=pm["fold"], extrap=pm["extrap"], valid=ok,
                               range=case["modes"][mode]["range"], n_members=pm["pred"].shape[0]))
    record["physics"] = physics_summary(fold_arrays)
    return record, points


def physics_summary(fold_arrays):
    """Member-pooled BE statistics, mean-surface BE (mean over folds), correction size."""
    out = {}
    finite = np.concatenate([a["finite"] for a in fold_arrays])
    out["n_members_total"] = int(finite.size)
    out["nonfinite_members"] = int((~finite).sum())
    for region in REGIONS:
        frac = np.concatenate([a["be_frac__" + region] for a in fold_arrays])
        fails = np.concatenate([a["be_fails__" + region] for a in fold_arrays])
        good = np.isfinite(frac)
        out["be_member_median_" + region] = float(np.median(frac[good])) if good.any() else None
        out["be_member_max_" + region] = float(np.max(frac[good])) if good.any() else None
        out["be_fail_members_" + region] = int(fails[good].sum())
        mean_frac = [float(a["be_mean_frac__" + region][0]) for a in fold_arrays]
        out["be_mean_surface_" + region] = (float(np.mean(mean_frac))
                                            if np.all(np.isfinite(mean_frac)) else None)
    if all("correction_rel" in a for a in fold_arrays):
        rel = np.concatenate([a["correction_rel"] for a in fold_arrays])
        out["correction_rel_mean"] = float(np.nanmean(rel)) if rel.size else None
        out["correction_rel_max"] = float(np.nanmax(rel)) if rel.size else None
    return out


def assemble(cfg, cases, evaluators, context):
    """Per-case records and per-point rows from the caches.

    Every cache is loaded through its signature for the CURRENT options and
    code (load_post, load_baselines), so a report never labels numbers
    computed under other settings with the current ones. Returns (records,
    point_rows, missing, extras): ``missing`` heads carry a ``reason``
    ('absent' | 'stale'); ``extras`` holds the skipped cells and the
    generation provenance of the raw ensembles behind the records.
    """
    root = run_dir(cfg)
    records, point_rows, missing = [], [], []
    provenance = {}
    skipped = [{"checkpoint": ckpt, "sampler": sampler,
                "reason": context["deconv_lambda"][ckpt]["source"]}
               for ckpt, _ in cfg["checkpoints"] for sampler in cfg["samplers"]
               if not sampler_available(context, ckpt, sampler)]
    for suite in case_suites(cases):
        for case in cases.get(suite, []):
            base_head = {"suite": suite, "case_id": case["case_id"], "family": case["family"],
                         "family_name": case["family_name"], "sample_id": case["sample_id"],
                         "fold_mu0": [f["mu0"] for f in case["folds"]],
                         "fold_mu0_estimate": [f.get("mu0_estimate") for f in case["folds"]],
                         "true_mu0": case["true_mu0"]}
            for ckpt, _ in cfg["checkpoints"]:
                for sampler in cfg["samplers"]:
                    if not sampler_available(context, ckpt, sampler):
                        continue
                    for corrector in cfg["correctors"]:
                        for seed in cfg["seeds"][suite]:
                            head = dict(base_head, checkpoint=ckpt, sampler=sampler,
                                        corrector=corrector, seed=int(seed), kind="flow")
                            folds = [load_post(root, cfg, context, ckpt, sampler, case, k, seed, corrector)
                                     for k in range(case["n_folds"])]
                            reasons = [r for _, r in folds if r is not None]
                            if reasons:
                                missing.append(dict(head, reason="stale" if "stale" in reasons else "absent"))
                                continue
                            folds = [f for f, _ in folds]
                            rec, pts = record_from_folds(case, [f[0] for f in folds], EVALUATORS,
                                                         evaluators, head)
                            rec["physics"]["generation_seconds"] = float(
                                sum(f[1].get("generation_seconds") or 0.0 for f in folds))
                            rec["physics"]["corrector_seconds"] = float(
                                sum(f[1]["corrector_seconds"] for f in folds))
                            for k, f in enumerate(folds):
                                label = provenance_label(f[1].get("generation_provenance"))
                                provenance.setdefault(ckpt, {}).setdefault(label, set()).add(
                                    (sampler, case["case_id"], k, int(seed)))
                            records.append(rec)
                            point_rows.extend(dict(p, **head) for p in pts)
            loaded, reason = load_baselines(root, cfg, context, case)
            kinds = BASELINES + ((FLOOR,) if has_floor(case) else ())
            for kind in kinds:
                head = dict(base_head, checkpoint="-", seed=-1,
                            sampler="baseline" if kind != FLOOR else "exact",
                            corrector=kind if kind != FLOOR else "surface",
                            kind="baseline" if kind != FLOOR else "floor")
                if loaded is None:
                    missing.append(dict(head, reason=reason))
                    continue
                # Cache keys are "<kind>__<fold key>__f<k>"; strip both ends.
                fold_arrays = []
                for k in range(case["n_folds"]):
                    suffix = "__f%d" % k
                    fold_arrays.append({key[len(kind) + 2:-len(suffix)]: value
                                        for key, value in loaded[0].items()
                                        if key.startswith(kind + "__") and key.endswith(suffix)})
                evs = EVALUATORS + (("analytic",) if kind in BASELINES else ())
                rec, pts = record_from_folds(case, fold_arrays, evs, evaluators, head)
                records.append(rec)
                point_rows.extend(dict(p, **head) for p in pts)
    extras = {"skipped_cells": skipped,
              "generation_provenance": {ckpt: {label: len(raws) for label, raws in by.items()}
                                        for ckpt, by in provenance.items()}}
    return records, point_rows, missing, extras


# ---------------------------------------------------------------------------
# Aggregation, bootstrap effects
# ---------------------------------------------------------------------------

def _cell_key(rec):
    return (rec["checkpoint"], rec["sampler"], rec["corrector"])


def _mean_or_none(values):
    values = [v for v in values]
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values))


def per_law_values(records, suite, evaluator, mode, metric):
    """{(cell): {case_id: seed-averaged metric}} (None when any seed is unavailable)."""
    out = {}
    for rec in records:
        if rec["suite"] != suite or evaluator not in rec["metrics"]:
            continue
        out.setdefault(_cell_key(rec), {}).setdefault(rec["case_id"], []).append(
            rec["metrics"][evaluator][mode][metric])
    return {cell: {cid: _mean_or_none(v) for cid, v in d.items()} for cell, d in out.items()}


def aggregate(records):
    """One row per (suite, evaluator, cell, mode): mean over cases (seed-averaged per case)."""
    rows = []
    groups = {}
    for rec in records:
        for ev, by_mode in rec["metrics"].items():
            for mode in MODES:
                key = (rec["suite"], ev) + _cell_key(rec) + (mode,)
                groups.setdefault(key, []).append(rec)
    for key, recs in sorted(groups.items()):
        suite, ev, ckpt, sampler, corrector, mode = key
        row = {"suite": suite, "evaluator": ev, "checkpoint": ckpt, "sampler": sampler,
               "corrector": corrector, "mode": mode, "kind": recs[0]["kind"],
               "n_cases": len({r["case_id"] for r in recs}), "n_records": len(recs)}
        by_case = {}
        for r in recs:
            by_case.setdefault(r["case_id"], []).append(r)
        for metric in METRIC_KEYS:
            per_case = [_mean_or_none([r["metrics"][ev][mode][metric] for r in rs]) for rs in by_case.values()]
            valid = [v for v in per_case if v is not None]
            row[metric] = float(np.mean(valid)) if valid and len(valid) == len(per_case) else None
            if metric == "nrmse":
                row["nrmse_median"] = float(np.median(valid)) if valid and len(valid) == len(per_case) else None
                row["n_cases_unavailable"] = int(len(per_case) - len(valid))
                seeds = [r["metrics"][ev][mode][metric] for r in recs]
                row["nrmse_sd_over_records"] = (float(np.std(seeds, ddof=1)) if len(seeds) > 1
                                                and all(v is not None for v in seeds) else None)
        for count in ("n_points", "n_excluded", "invalid_members"):
            row[count + "_total"] = int(sum(r["metrics"][ev][mode][count] for r in recs))
        for pkey in ("be_member_median_full", "be_member_max_full", "be_mean_surface_full",
                     "be_member_median_wedge", "be_mean_surface_wedge", "be_member_median_path",
                     "be_member_max_path", "be_mean_surface_path", "correction_rel_mean"):
            vals = [r["physics"].get(pkey) for r in recs]
            row[pkey] = float(np.mean(vals)) if vals and all(v is not None for v in vals) else None
        row["nonfinite_members_total"] = int(sum(r["physics"]["nonfinite_members"] for r in recs))
        row["corrector_seconds_total"] = float(sum(r["physics"].get("corrector_seconds", 0.0) for r in recs))
        rows.append(row)
    return rows


def _point_quantities(rows, metric):
    """(K,) per-point contributions of one cell's rows for ``metric``."""
    if metric in ("nrmse", "nrmse_interp", "nrmse_extrap"):
        return rows["sq_err"]
    if metric == "nrmse_bias":
        return rows["bias_sq"]
    if metric == "crps_pct":
        return rows["crps"]
    if metric == "cov90":
        return ((rows["truth"] >= rows["q05"]) & (rows["truth"] <= rows["q95"])).astype(float)
    if metric == "width90_pct":
        return rows["q95"] - rows["q05"]
    raise ValueError(metric)


def _point_stat(q_by_seed, counts, metric, value_range):
    """Seed-averaged statistic for every bootstrap weight vector in ``counts``."""
    vals = []
    for q in q_by_seed:
        m = counts @ q / counts.sum(axis=1)
        if metric.startswith("nrmse"):
            vals.append(100.0 * np.sqrt(np.maximum(m, 0.0)) / value_range)
        elif metric in ("crps_pct", "width90_pct"):
            vals.append(100.0 * m / value_range)
        else:
            vals.append(m)
    return np.mean(vals, axis=0)


def _point_table(point_rows, suite, evaluator, mode):
    """{cell: {seed: dict of per-point arrays sorted by table index}} for one T-like suite."""
    table = {}
    for p in point_rows:
        if p["suite"] != suite or p["evaluator"] != evaluator or p["mode"] != mode:
            continue
        table.setdefault(_cell_key(p), {})[(p["case_id"], p["seed"])] = p
    return table


def bootstrap_points(ref_rows, cand_rows, metric, n_boot, rng, min_units=MIN_BOOTSTRAP_UNITS):
    """Paired point bootstrap (T): ref/cand are lists (over seeds) of per-point row dicts.

    With fewer than ``min_units`` scored points (e.g. the one extrapolated
    Treloar point per mode) the delta is returned with ci_low = ci_high = None
    and no draws are made; ``min_units=1`` reproduces the first version (a
    single point gives the collapsed interval [delta, delta]).
    """
    subset = np.ones(len(ref_rows[0]["idx"]), dtype=bool)
    if metric == "nrmse_interp":
        subset = ~ref_rows[0]["extrap"]
    elif metric == "nrmse_extrap":
        subset = ref_rows[0]["extrap"].copy()
    valid = np.all([r["valid"] for r in ref_rows + cand_rows], axis=0)
    if metric in ("cov90", "width90_pct") and (ref_rows[0]["n_members"] < 2 or cand_rows[0]["n_members"] < 2):
        return None
    for rows in ref_rows + cand_rows:
        if not np.array_equal(rows["idx"], ref_rows[0]["idx"]):
            raise ValueError("paired point sets differ")
    sel = subset & valid
    if not sel.any() or np.any(subset & ~valid):
        return None
    value_range = float(ref_rows[0]["range"])
    qr = [_point_quantities(r, metric)[sel] for r in ref_rows]
    qc = [_point_quantities(r, metric)[sel] for r in cand_rows]
    K = int(sel.sum())
    ones = np.ones((1, K))
    point = float(_point_stat(qc, ones, metric, value_range)[0] - _point_stat(qr, ones, metric, value_range)[0])
    out = {"reference_value": float(_point_stat(qr, ones, metric, value_range)[0]),
           "candidate_value": float(_point_stat(qc, ones, metric, value_range)[0]),
           "delta": point, "ci_low": None, "ci_high": None, "n_units": K, "unit": "scored point"}
    if K < max(int(min_units), 1):
        out["ci_note"] = "fewer than %d scored points: no CI" % int(min_units)
        return out
    counts = rng.multinomial(K, np.full(K, 1.0 / K), size=n_boot).astype(float)
    deltas = _point_stat(qc, counts, metric, value_range) - _point_stat(qr, counts, metric, value_range)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    out.update(ci_low=float(lo), ci_high=float(hi))
    return out


def bootstrap_laws(ref_values, cand_values, families, n_boot, rng, min_units=MIN_BOOTSTRAP_UNITS):
    """Paired family-clustered bootstrap of the mean per-law delta (S0/S1/V).

    With fewer than ``min_units`` family clusters the delta is returned
    without a CI (ci_low = ci_high = None, no draws); ``min_units=1``
    reproduces the first version.
    """
    keys = sorted(k for k in ref_values if k in cand_values
                  and ref_values[k] is not None and cand_values[k] is not None)
    if not keys:
        return None
    d = np.array([cand_values[k] - ref_values[k] for k in keys])
    fam = np.array([families[k] for k in keys])
    ufam = np.unique(fam)
    out = {"reference_value": float(np.mean([ref_values[k] for k in keys])),
           "candidate_value": float(np.mean([cand_values[k] for k in keys])),
           "delta": float(d.mean()), "ci_low": None, "ci_high": None,
           "n_units": len(keys), "n_clusters": int(len(ufam)),
           "n_dropped": int(len(set(ref_values) | set(cand_values)) - len(keys)),
           "unit": "law (family-clustered)"}
    if len(ufam) < max(int(min_units), 1):
        out["ci_note"] = "fewer than %d family clusters: no CI" % int(min_units)
        return out
    S = np.array([d[fam == f].sum() for f in ufam])
    n = np.array([(fam == f).sum() for f in ufam], dtype=float)
    counts = rng.multinomial(len(ufam), np.full(len(ufam), 1.0 / len(ufam)), size=n_boot).astype(float)
    deltas = (counts @ S) / (counts @ n)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    out.update(ci_low=float(lo), ci_high=float(hi))
    return out


def comparisons(cfg):
    """(kind, candidate cell, reference cell) triples of the effects table."""
    ckpts = [c for c, _ in cfg["checkpoints"]]
    cells = [(s, c) for s in cfg["samplers"] for c in cfg["correctors"]]
    out = []
    for ckpt in ckpts:
        ref = (ckpt,) + REFERENCE_CELL
        if REFERENCE_CELL not in cells:
            continue
        for cell in cells:
            if cell != REFERENCE_CELL:
                out.append(("cell_vs_reference", (ckpt,) + cell, ref))
        for kind in BASELINES:
            out.append(("baseline_vs_reference", ("-", "baseline", kind), ref))
    for ckpt in ckpts[1:]:
        for cell in cells:
            out.append(("checkpoint_vs_reference", (ckpt,) + cell, (ckpts[0],) + cell))
    return out


def effects(cfg, records, point_rows):
    rows = []
    rng = np.random.default_rng(int(cfg["bootstrap_seed"]))
    n_boot = int(cfg["bootstrap"])
    min_units = int(cfg.get("min_bootstrap_units", MIN_BOOTSTRAP_UNITS))
    # custom suites last: the bootstrap draws of the standard suites do not change
    suites = [s for s in SUITES if any(r["suite"] == s for r in records)] + list(dict.fromkeys(
        r["suite"] for r in records if treloar_cv.is_custom_suite(r["suite"])))
    families = {r["case_id"]: r["family"] for r in records if not treloar_cv.is_custom_suite(r["suite"])}
    for suite in suites:
        points = point_bootstrap_suite(suite)
        for ev in EVALUATORS:
            for mode in MODES:
                table = _point_table(point_rows, suite, ev, mode) if points else None
                for metric in EFFECT_METRICS:
                    values = None if points else per_law_values(records, suite, ev, mode, metric)
                    for kind, cand, ref in comparisons(cfg):
                        if points:
                            if cand not in table or ref not in table:
                                continue
                            res = bootstrap_points([table[ref][k] for k in sorted(table[ref])],
                                                   [table[cand][k] for k in sorted(table[cand])],
                                                   metric, n_boot, rng, min_units)
                        else:
                            if cand not in values or ref not in values:
                                continue
                            res = bootstrap_laws(values[ref], values[cand], families, n_boot, rng, min_units)
                        row = {"suite": suite, "evaluator": ev, "mode": mode, "metric": metric,
                               "comparison": kind, "checkpoint": cand[0], "sampler": cand[1],
                               "corrector": cand[2], "ref_checkpoint": ref[0], "ref_sampler": ref[1],
                               "ref_corrector": ref[2]}
                        if res is None:
                            row.update(delta=None, ci_low=None, ci_high=None, excludes_zero=None)
                        else:
                            row.update(res)
                            row["excludes_zero"] = (None if res["ci_low"] is None
                                                    else bool(res["ci_low"] > 0 or res["ci_high"] < 0))
                        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

POINT_FIELDS_STR = ("suite", "evaluator", "checkpoint", "sampler", "corrector", "case_id", "mode", "kind")
POINT_FIELDS_NUM = ("stretch", "truth", "range", "mean", "sd", "q05", "q25", "q50", "q75", "q95",
                    "crps", "sq_err", "bias_sq")
POINT_FIELDS_INT = ("family", "seed", "fold", "idx", "n_members")


def write_points(path, point_rows):
    cols = {k: [] for k in POINT_FIELDS_STR + POINT_FIELDS_NUM + POINT_FIELDS_INT + ("extrap", "valid")}
    for p in point_rows:
        K = len(p["idx"])
        for k in POINT_FIELDS_STR:
            cols[k].append(np.full(K, str(p[k])))
        for k in POINT_FIELDS_NUM:
            cols[k].append(np.broadcast_to(np.asarray(p[k], dtype=np.float64), (K,)))
        for k in POINT_FIELDS_INT:
            cols[k].append(np.broadcast_to(np.asarray(p[k], dtype=np.int64), (K,)))
        cols["extrap"].append(np.asarray(p["extrap"], dtype=bool))
        cols["valid"].append(np.asarray(p["valid"], dtype=bool))
    arrays = {k: (np.concatenate(v) if v else np.array([])) for k, v in cols.items()}
    with _atomic_target(path) as temp:
        with open(temp, "wb") as handle:
            np.savez_compressed(handle, **arrays)


def write_table(path, rows):
    """experiment_compare.write_csv, written atomically; with no rows the file
    is removed, so a partial report never leaves an earlier report's table."""
    if not rows:
        if Path(path).exists():
            os.unlink(str(path))
        return
    with _atomic_target(path) as temp:
        write_csv(temp, rows)


def _fmt(v, spec="%.2f"):
    return "n/a" if v is None else spec % v


def _cell_label(ckpt, sampler, corrector):
    if sampler == "baseline":
        return "baseline %s" % corrector
    if sampler == "exact":
        return "exact surface (evaluator floor)"
    return "%s %s/%s" % (ckpt, sampler, corrector)


def _status_text(complete, missing):
    if complete:
        return "complete"
    stale = sum(1 for m in missing if m.get("reason") == "stale")
    return ("partial (%d records missing: %d absent, %d stale = computed with other options, code or "
            "raw ensembles; rerun --phase post with these options; resumable)"
            % (len(missing), len(missing) - stale, stale))


def write_summary(path, cfg, agg, eff, complete, missing, manifest, extras=None):
    extras = extras or {}
    lines = ["# Evaluation harness v2", "",
             "Status: %s%s." % (_status_text(complete, missing),
                                "; SMOKE RUN, software check only, no result may be quoted" if cfg["smoke"] else ""),
             "",
             "Protocol: T = Treloar (1944) primary in-grid tables (%s), interleaved %d-fold CV per mode "
             "(fold k conditions on index %% %d != k, scores index %% %d == k with lambda >= %.2f; the "
             "lambda = 1 anchor never conditions or scores), mu0 per fold from its conditioning points. "
             "S0 = Codex's fresh test laws in Codex's protocol (analytic mu0, noise-free). S1 = the same "
             "laws at the Treloar positions with the T folds, %.0f %% multiplicative noise on the "
             "conditioning stresses and estimated mu0. V = validation laws with the S1 design "
             "(selection only)." % ({"legacy": "legacy fixed-grid subsets"}.get(
                                        cfg.get("treloar_subset", "grid"), "points inside the database grid"),
                                    cfg["n_folds"], cfg["n_folds"], cfg["n_folds"],
                                    cfg["min_score_stretch"], 100 * cfg["noise_rel"]),
             "",
             "Every cell: %s S3, no smoothing, %d midpoint steps; samplers %s; correctors %s. NRMSE = "
             "100 RMSE / range with ONE range per case and mode (true stress over all scorable points), "
             "errors pooled over folds; synthetic suites average per-law values. Primary evaluator: "
             "log-mesh operator; secondary: bilinear central differences on the same points."
             % (cfg["s3_mode"], cfg["steps"], ", ".join(cfg["samplers"]), ", ".join(cfg["correctors"])),
             ""]
    if manifest.get("deconv_lambda_by_checkpoint"):
        lines += ["'deconv' sampler: readout_t %s; deconv_lambda %s." % (
            cfg["sampler_configs"]["deconv"]["readout_t"],
            ", ".join("%s %s (%s)" % (k, "skipped" if v["value"] is None else "%g" % v["value"], v["source"])
                      for k, v in manifest["deconv_lambda_by_checkpoint"].items())), ""]
    lines += ["Baselines: Ogden basis fit (%s space, %s weights, ridge %g); neo-Hookean at the %s modulus. "
              "Effects report a CI only with >= %d resampling units (scored points for T, family clusters "
              "otherwise); fewer units give the delta alone (`n/a` CI)." % (
                  cfg["ogden"]["fit_space"], cfg["ogden"]["weights"], cfg["ogden"]["ridge"],
                  {"estimate": "conditioning-estimated", "generation": "generation"}[cfg.get("nh_mu0", "estimate")],
                  cfg.get("min_bootstrap_units", MIN_BOOTSTRAP_UNITS)), ""]
    custom = {cc["suite"]: cc for cc in cfg.get("custom_cases", []) if cc["suite"] in cfg["suites"]}
    if custom:
        lines += ["Custom law cases (T design: in-grid points, interleaved %d-fold CV, mu0 per fold from "
                  "its conditioning points, point bootstrap; floor = the exact law's surface when a law is "
                  "given): %s." % (cfg["n_folds"], "; ".join(
                      "%s = %s (spec %s, sha256 %s, noise_rel %g)" % (
                          s, cc["spec"].get("label", cc["name"]), cc["spec_path"], cc["spec_sha256"][:12],
                          float(cc["spec"].get("noise_rel", 0.0))) for s, cc in custom.items())), ""]
    for suite in SUITES + tuple(custom):
        rows = [r for r in agg if r["suite"] == suite and r["evaluator"] == PRIMARY_EVALUATOR]
        if not rows:
            continue
        title = {"T": "T: Treloar 1944 (primary in-grid, 3-fold CV)",
                 "S0": "S0: synthetic test laws, Codex protocol",
                 "S1": "S1: synthetic test laws at Treloar positions, noisy, estimated mu0",
                 "V": "V: validation laws (hyper-parameter selection only; not a test result)"}.get(suite)
        if title is None:
            title = "%s: custom law %s (T design, %d-fold CV)" % (
                suite, custom[suite]["spec"].get("label", custom[suite]["name"]), cfg["n_folds"])
        lines += ["## " + title, "",
                  "| Cell | NRMSE uni | ps | eq | interp uni/ps/eq | extrap uni/ps/eq | cov90 uni/ps/eq | "
                  "CRPS % uni/ps/eq | BE member median full/path | BE mean surface full |",
                  "|---|---:|---:|---:|---|---|---|---|---|---:|"]
        cells = sorted({(r["checkpoint"], r["sampler"], r["corrector"]) for r in rows},
                       key=lambda c: (c[1] in ("baseline", "exact"), c))
        for cell in cells:
            by_mode = {r["mode"]: r for r in rows if (r["checkpoint"], r["sampler"], r["corrector"]) == cell}
            if len(by_mode) < 3:
                continue
            triple = lambda key, spec="%.2f": "/".join(_fmt(by_mode[m].get(key), spec) for m in MODES)
            u = by_mode["uniaxial"]
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s/%s | %s |" % (
                _cell_label(*cell), _fmt(by_mode["uniaxial"]["nrmse"]), _fmt(by_mode["pure_shear"]["nrmse"]),
                _fmt(by_mode["equibiaxial"]["nrmse"]), triple("nrmse_interp"), triple("nrmse_extrap"),
                triple("cov90"), triple("crps_pct"), _fmt(u.get("be_member_median_full"), "%.4f"),
                _fmt(u.get("be_member_median_path"), "%.4f"), _fmt(u.get("be_mean_surface_full"), "%.4f")))
        lines.append("")
        secondary = [r for r in agg if r["suite"] == suite and r["evaluator"] == "bilinear_cd"]
        if secondary:
            lines += ["Secondary evaluator (bilinear central differences), NRMSE uni/ps/eq: " + "; ".join(
                "%s %s" % (_cell_label(*c), "/".join(_fmt(next((r["nrmse"] for r in secondary if
                                                               (r["checkpoint"], r["sampler"], r["corrector"]) == c
                                                               and r["mode"] == m), None)) for m in MODES))
                for c in cells), ""]
        deltas = [e for e in eff if e["suite"] == suite and e["evaluator"] == PRIMARY_EVALUATOR
                  and e["metric"] == "nrmse" and e.get("delta") is not None]
        if deltas:
            lines += ["Paired NRMSE deltas (candidate - reference, percentage points, 95 %% bootstrap CI; "
                      "%s):" % ("scored points" if point_bootstrap_suite(suite) else "laws resampled by family"), "",
                      "| Candidate | Reference | uni | ps | eq |", "|---|---|---|---|---|"]
            pairs = sorted({((e["checkpoint"], e["sampler"], e["corrector"]),
                             (e["ref_checkpoint"], e["ref_sampler"], e["ref_corrector"])) for e in deltas})
            for cand, ref in pairs:
                cellv = []
                for m in MODES:
                    e = next((x for x in deltas if x["mode"] == m and (x["checkpoint"], x["sampler"], x["corrector"]) == cand
                              and (x["ref_checkpoint"], x["ref_sampler"], x["ref_corrector"]) == ref), None)
                    if e is None:
                        cellv.append("n/a")
                    elif e.get("ci_low") is None:
                        cellv.append("%+.2f [n/a]" % e["delta"])
                    else:
                        cellv.append("%+.2f [%+.2f, %+.2f]%s" % (
                            e["delta"], e["ci_low"], e["ci_high"], "*" if e["excludes_zero"] else ""))
                lines.append("| %s | %s | %s |" % (_cell_label(*cand), _cell_label(*ref), " | ".join(cellv)))
            lines += ["", "`*` = the 95 % interval excludes zero; `[n/a]` = too few resampling units for a CI.", ""]
    lines += ["## Provenance", "",
              "Checkpoints: " + ", ".join("%s (sha256 %s)" % (k, v["sha256"][:12]) for k, v in
                                          manifest.get("checkpoints", {}).items()),
              "Database sha256 %s; code hashes, pool hashes and all options are in manifest.json "
              "(every invocation: manifests/). Per-case metrics: per_case.csv / results.json; per-point "
              "summaries: points.npz; effects with CIs for every metric and evaluator: effects.csv."
              % manifest.get("db_sha256", "?")[:12], ""]
    if extras.get("generation_provenance"):
        lines += ["Raw ensembles behind the records, by checkpoint and generation environment: " + "; ".join(
            "%s: %s" % (ck, ", ".join("%s x%d" % (label, n) for label, n in sorted(by.items())))
            for ck, by in sorted(extras["generation_provenance"].items())), ""]
    if extras.get("skipped_cells"):
        lines += ["Skipped cells: " + "; ".join("%s %s (%s)" % (s["checkpoint"], s["sampler"], s["reason"])
                                                for s in extras["skipped_cells"]), ""]
    if missing:
        lines += ["Missing records (first 10): " + "; ".join(
            "%s %s %s/%s %s s%s [%s]" % (m["suite"], m["checkpoint"], m["sampler"], m["corrector"], m["case_id"],
                                         m["seed"], m.get("reason", "absent"))
            for m in missing[:10]), ""]
    with _atomic_target(path) as temp:
        Path(temp).write_text("\n".join(lines), encoding="utf-8")


def per_case_rows(records):
    rows = []
    for rec in records:
        for ev, by_mode in rec["metrics"].items():
            for mode, m in by_mode.items():
                row = {k: rec[k] for k in ("suite", "kind", "checkpoint", "sampler", "corrector",
                                           "case_id", "family", "family_name", "sample_id", "seed")}
                row.update(evaluator=ev, mode=mode, fold_mu0=rec["fold_mu0"],
                           fold_mu0_estimate=rec.get("fold_mu0_estimate"), true_mu0=rec["true_mu0"])
                row.update(m)
                row.update({k: v for k, v in rec["physics"].items()})
                rows.append(row)
    return rows


def run_report(cfg, context, cases, evaluators, manifest, log=print):
    out = run_dir(cfg)
    records, point_rows, missing, extras = assemble(cfg, cases, evaluators, context)
    complete = not missing
    agg = aggregate(records)
    eff = effects(cfg, records, point_rows)
    atomic_json_unique(out / "results.json", {
        "schema_version": SCHEMA_VERSION, "metric_version": METRIC_VERSION, "complete": complete,
        "smoke_only": cfg["smoke"], "config": cfg, "aggregate": agg, "effects": eff,
        "records": records, "missing": missing, "skipped_cells": extras["skipped_cells"],
        "generation_provenance": extras["generation_provenance"],
        "deconv_lambda_by_checkpoint": context["deconv_lambda"],
        "cases": [{"suite": c["suite"], "case_id": c["case_id"], "family": c["family"],
                   "sample_id": c["sample_id"], "fold_mu0": [f["mu0"] for f in c["folds"]],
                   "fold_mu0_estimate": [f.get("mu0_estimate") for f in c["folds"]],
                   "true_mu0": c["true_mu0"], "range": {m: c["modes"][m]["range"] for m in MODES}}
                  for s in case_suites(cases) for c in cases.get(s, [])]})
    write_table(out / "per_case.csv", per_case_rows(records))
    write_table(out / "aggregate.csv", agg)
    write_table(out / "effects.csv", eff)
    write_points(out / "points.npz", point_rows)
    write_summary(out / "summary.md", cfg, agg, eff, complete, missing, manifest, extras)
    log("[report] %d records, %d missing (%d stale) -> %s" % (
        len(records), len(missing), sum(1 for m in missing if m.get("reason") == "stale"), out))
    return {"records": records, "aggregate": agg, "effects": eff, "missing": missing,
            "complete": complete, **extras}


# ---------------------------------------------------------------------------
# Manifest and driver
# ---------------------------------------------------------------------------

def _git_state():
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(HERE),
                                      universal_newlines=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(HERE),
                                        universal_newlines=True, stderr=subprocess.DEVNULL)
        return {"commit": rev, "dirty_files": len([l for l in dirty.splitlines() if l.strip()])}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty_files": None}


def build_context(cfg, grid, pools, log=print):
    """Hashes shared by cache identities and the manifest (no device or
    environment: those are provenance, see raw_identity)."""
    ckpts, deconv = {}, {}
    for name, path in cfg["checkpoints"]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        ckpts[name] = {"path": str(Path(path).resolve()), "sha256": sha256_file(path),
                       "bytes": Path(path).stat().st_size}
        # Recorded in the manifest only; the cache identities use the sha256.
        ckpts[name]["grid"] = checkpoint_grid_check(path, cfg["db_path"], log=log)
        if "deconv" in cfg["samplers"]:
            value, source = resolve_deconv_lambda(path, cfg["sampler_configs"]["deconv"]["deconv_lambda"])
            deconv[name] = {"value": value, "source": source}
            if value is None:
                log("[warning] checkpoint %s: %s" % (name, source))
    return {
        "checkpoints": ckpts, "deconv_lambda": deconv, "db_sha256": sha256_file(cfg["db_path"]),
        "grid_signature": grid.signature,
        "evaluator": evaluator_identity(cfg.get("mesh_triangulation")),
        "pools": {name: {"sha256": p["sha256"], "metadata_sha256": p["metadata_sha256"],
                         "path": p["path"], "n_laws": int(len(p["sample_ids"]))}
                  for name, p in pools.items()},
        "generation_code": module_hashes(GENERATION_MODULES),
        "post_code": module_hashes(POST_MODULES),
    }


def invocation_label(cfg, phases):
    i, n = cfg["shard"]
    label = "+".join(phases)
    return label if n == 1 else "%s_shard%dof%d" % (label, i, n)


def _invocation_summary(path):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        return {"file": Path(path).name, "created_utc": m.get("created_utc"), "phases": m.get("phases"),
                "shard": (m.get("options") or {}).get("shard"), "device": (m.get("options") or {}).get("device"),
                "options_signature": m.get("options_signature"), "environment": m.get("environment"),
                "git": m.get("git"), "code": m.get("code")}
    except (OSError, ValueError):
        return {"file": Path(path).name, "unreadable": True}


def write_manifest(cfg, context, cases, phases=("generate", "post", "report")):
    """Record this invocation and refresh the run's shared files.

    Every invocation writes its own manifests/<utc>_<phases>[_shard]_pid<pid>.json,
    so the GPU generation environment survives later CPU phases. Only shard 0
    writes cases.json and only unsharded invocations write manifest.json (this
    invocation's manifest plus a summary of every recorded invocation). All
    three go through atomic_json_unique: concurrent shards never collide.
    """
    import scipy
    import torch
    manifest = {
        "schema_version": SCHEMA_VERSION, "metric_version": METRIC_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phases": list(phases), "options": cfg, "options_signature": signature(
            {k: v for k, v in cfg.items() if k not in ("device", "shard", "phase", "allow_partial")}),
        "checkpoints": context["checkpoints"], "db_path": cfg["db_path"],
        "deconv_lambda_by_checkpoint": context["deconv_lambda"],
        "db_sha256": context["db_sha256"], "pools": context["pools"],
        "grid_signature": context["grid_signature"],
        "evaluator": _context_evaluator(context),
        "code": module_hashes(MANIFEST_MODULES),
        "code_hyperelastic_database": module_hashes(MANIFEST_DB_MODULES, DB_CODE),
        "git": _git_state(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "torch": torch.__version__,
                        "cuda": getattr(torch.version, "cuda", None), "host": platform.node(),
                        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "cases_signature": signature({s: cases.get(s, []) for s in case_suites(cases)}),
        "cases": {s: [{"case_id": c["case_id"], "family": c["family"], "sample_id": c["sample_id"],
                       "fold_mu0": [f["mu0"] for f in c["folds"]]} for c in cases.get(s, [])]
                  for s in case_suites(cases)},
        "generation_seed_rule": "seed + 1009 * fold (common random numbers across checkpoints, samplers, cases)",
        "effects_reference": {"cell": list(REFERENCE_CELL),
                              "checkpoint": cfg["checkpoints"][0][0] if cfg["checkpoints"] else None},
    }
    out = run_dir(cfg)
    now = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now)) + "%06dZ" % int((now % 1.0) * 1e6)
    atomic_json_unique(out / "manifests" / ("%s_%s_pid%d.json" % (stamp, invocation_label(cfg, phases), os.getpid())),
                       manifest)
    if cfg["shard"][0] == 0:
        atomic_json_unique(out / "cases.json", {s: cases.get(s, []) for s in case_suites(cases)})
    if cfg["shard"] == [0, 1]:
        merged = dict(manifest, invocations=[_invocation_summary(p)
                                             for p in sorted((out / "manifests").glob("*.json"))])
        atomic_json_unique(out / "manifest.json", merged)
    return manifest


def exit_status(result, cfg):
    """0, or EXIT_PARTIAL when post found raw caches missing / stale or the
    report is partial (unless cfg['allow_partial'])."""
    if cfg.get("allow_partial"):
        return 0
    if (result.get("post") or {}).get("missing_raw"):
        return EXIT_PARTIAL
    if "report" in result and not result["report"]["complete"]:
        return EXIT_PARTIAL
    return 0


def run(cfg, phases=None, loader=None, log=print):
    """Run the requested phases; returns a dict of counts / report results."""
    phases = tuple(phases or (("generate", "post", "report") if cfg.get("phase", "all") == "all"
                              else (cfg["phase"],)))
    grid = Grid.from_db(cfg["db_path"], cfg["be_roi_lam_max"], cfg.get("be_roi_metric", "log"))
    cases, pools = build_cases(cfg, grid)
    check_pool_grid(pools, grid)
    context = build_context(cfg, grid, pools, log=log)
    manifest = write_manifest(cfg, context, cases, phases)
    result = {"manifest": manifest}
    if "generate" in phases:
        result["generate"] = run_generate(cfg, context, cases, loader=loader, log=log)
    evaluators = None
    # every mesh operator of the post / report phases (evaluator, mesh_ls
    # corrector, mesh-space Ogden fit) uses the rule of the cache identities
    with grid_triangulation.using_rule(context["evaluator"]["triangulation"]):
        if "post" in phases or "report" in phases:
            evaluators = Evaluators(grid, cfg["bilinear_delta"])
        if "post" in phases:
            result["post"] = run_post(cfg, context, cases, grid, evaluators, log=log)
            result["baselines"] = run_baselines(cfg, context, cases, pools, grid, evaluators, log=log)
        if "report" in phases:
            if cfg["shard"] != [0, 1]:
                raise ValueError("run --phase report without --shard")
            result["report"] = run_report(cfg, context, cases, evaluators, manifest, log=log)
    return result


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = config_from_args(args)
    cfg["phase"] = args.phase
    if not cfg["checkpoints"]:
        raise SystemExit("at least one --checkpoint NAME=PATH is required")
    result = run(cfg)
    summary = {k: v for k, v in result.items() if k in ("generate", "post", "baselines")}
    if "report" in result:
        summary["report"] = {"complete": result["report"]["complete"],
                             "records": len(result["report"]["records"]),
                             "missing": len(result["report"]["missing"]),
                             "stale": sum(1 for m in result["report"]["missing"] if m.get("reason") == "stale")}
    print(json.dumps(json_safe(summary), indent=2))
    status = exit_status(result, cfg)
    if status:
        print("experiment_v2: incomplete (raw caches missing in post, or a partial report); "
              "exit status %d (--allow-partial to exit 0)" % status, file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
