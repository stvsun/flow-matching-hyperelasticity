"""Cross-validation design of the v2 evaluation harness (experiment_v2.py).

Suites (every case is a dict of plain arrays; see ``make_case``):

  T   Treloar (1944) primary in-grid tables: the points whose loading path
      lies inside the database grid (``treloar_data.treloar_dict('primary',
      grid=...)``; ``grid=None`` = the legacy fixed MODEL_GRID subsets
      ``treloar_data.TRELOAR_*``, 13 / 14 / 12 points, which the shipped grid
      reproduces exactly). Interleaved 3-fold cross-validation per mode:
      fold k conditions on every table point whose index % 3 != k and scores
      the points with index % 3 == k and stretch >= 1.1. The lambda = 1 anchor
      never conditions or scores, so every scorable point is predicted exactly
      once. The shear modulus of a fold is estimated from that fold's
      conditioning points only, with the production estimator
      (``experiment_compare.estimate_conditioning_mu0``: NH-shape toe fit per
      mode, equal-weight mean).
  S0  Codex's fresh synthetic test laws exactly as in its protocol
      (comparison_data.py; 101-point paths, conditioning indices
      0, 11, ..., 100, the other 91 points scored, noise-free, analytic mu0).
      The paths are comparison_data.EVAL_PATH_CONFIGS, lambda 1.1 to 4.62 /
      4.0 / 2.66 (uniaxial / pure shear / equibiaxial): the ends of the
      retired LEGACY_SYNTHETIC_* arrays, stored in the frozen pool (both
      subsets); they are NOT grid-derived, do not follow a graded or
      extended database grid, and are kept unchanged.
  S1  The same laws at the Treloar primary in-grid stretch positions (of the
      same grid as T) with the T fold design, 2 % multiplicative Gaussian
      noise on the conditioning stresses (seeded per law and fold) and mu0
      estimated from the noisy conditioning points with the T estimator.
      The scored truth is noise-free
      and analytic (stress tables regenerated from the stored family /
      parameter records with hyperelastic_database/stress_paths.py).
  V   Codex's 65 validation laws with the S1 design; hyper-parameter
      selection only, never a test result.
  X_<name>
      Custom law cases (``custom_case``; experiment_v2 --custom-case
      NAME=SPEC.json): stress tables of a material outside the database,
      e.g. the synthetic Yeoh polyurea and polyurethane of the manuscript
      (Sections 6.3 / 6.4), given as a law of one of the 13 families plus
      stretches (stresses from ``analytic_stress``, as for S1 / V) or as
      explicit tables. Scored exactly like T: the points whose loading path
      lies in the grid, interleaved folds, mu0 per fold from its
      conditioning points (optional multiplicative noise, default none).
      One suite per custom case, so each is aggregated and bootstrapped on
      its own points like T.

The NRMSE denominator of a case and mode is FIXED: the range of the true
stress over all scorable points of that mode (not per fold), so per-fold
errors pool into one number with one denominator.
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

DB_CODE = Path(__file__).resolve().parents[1] / "hyperelastic_database"
if str(DB_CODE) not in sys.path:
    sys.path.insert(0, str(DB_CODE))

MODES = ("uniaxial", "pure_shear", "equibiaxial")
SUITES = ("T", "S0", "S1", "V")
SYNTHETIC_SUITES = ("S0", "S1", "V")
ANCHOR_TOL = 1e-9
DEFAULT_N_FOLDS = 3
DEFAULT_MIN_SCORE_STRETCH = 1.1
DEFAULT_NOISE_REL = 0.02
DEFAULT_NOISE_SEED = 20260925
POOL_SUBSETS = {"S0": "test", "S1": "test", "V": "validation"}

# Family ids 0-12 in the order of curate_treloar_principal_db.generate_treloar_models
# (the 13 default families of the shipped database and of Codex's fresh pool),
# with the constructor argument order of each class (curate_treloar_db.py).
FAMILY_NAMES = ("Neo-Hookean", "Yeoh", "Gent", "Arruda-Boyce", "Pucci-Saccomandi",
                "Mooney-Rivlin", "Gent-Thomas", "Carroll", "Isihara", "Haines-Wilson",
                "Hart-Smith", "Alexander", "Lopez-Pamies")
_FAMILY_ARGS = (("NeoHookean", ("mu",)), ("Yeoh", ("C1", "C2", "C3")), ("Gent", ("mu", "Jm")),
                ("ArrudaBoyce", ("mu", "n")), ("PucciSaccomandi", ("mu", "Jm")),
                ("MooneyRivlin", ("C1", "C2")), ("GentThomas", ("C1", "C2")),
                ("Carroll", ("a", "b", "c")), ("Isihara", ("C10", "C01", "C20")),
                ("HainesWilson", ("C10", "C01", "C11", "C20", "C02")),
                ("HartSmith", ("G", "k1", "k2")), ("Alexander", ("C1", "C2", "k")),
                ("LopezPamies", ("a1", "m1", "a2", "m2")))


# ---------------------------------------------------------------------------
# Fold construction
# ---------------------------------------------------------------------------

def scorable_indices(stretch, min_score_stretch=DEFAULT_MIN_SCORE_STRETCH, anchor_tol=ANCHOR_TOL):
    """Indices that may be scored: not the lambda = 1 anchor, stretch >= min."""
    lam = np.asarray(stretch, dtype=np.float64)
    ok = (np.abs(lam - 1.0) > anchor_tol) & (lam >= min_score_stretch)
    return np.flatnonzero(ok)


def interleaved_folds(stretch, n_folds=DEFAULT_N_FOLDS, min_score_stretch=DEFAULT_MIN_SCORE_STRETCH,
                      anchor_tol=ANCHOR_TOL):
    """[(conditioning indices, scored indices)] for fold k = 0..n_folds-1.

    Fold k conditions on every non-anchor point with index % n_folds != k and
    scores the non-anchor points with index % n_folds == k and stretch >=
    ``min_score_stretch``. Indices refer to the full table (anchor included).
    """
    lam = np.asarray(stretch, dtype=np.float64)
    idx = np.arange(len(lam))
    anchor = np.abs(lam - 1.0) <= anchor_tol
    folds = []
    for k in range(int(n_folds)):
        cond = np.flatnonzero((idx % n_folds != k) & ~anchor)
        score = np.flatnonzero((idx % n_folds == k) & ~anchor & (lam >= min_score_stretch))
        folds.append((cond, score))
    return folds


def fixed_folds(n_points, conditioning_indices):
    """Codex's frozen single split: the listed indices condition, all others score."""
    cond = np.unique(np.asarray(conditioning_indices, dtype=np.int64))
    score = np.setdiff1d(np.arange(int(n_points)), cond)
    return [(cond, score)]


def check_fold_design(folds, stretch, scorable, anchor_tol=ANCHOR_TOL):
    """Raise unless every scorable point is scored exactly once, no fold scores
    one of its conditioning points, and the anchor neither conditions nor scores."""
    lam = np.asarray(stretch, dtype=np.float64)
    counts = np.zeros(len(lam), dtype=int)
    for cond, score in folds:
        if np.intersect1d(cond, score).size:
            raise ValueError("a fold scores one of its own conditioning points")
        counts[np.asarray(score, dtype=int)] += 1
        used = np.concatenate([cond, score]).astype(int)
        if np.any(np.abs(lam[used] - 1.0) <= anchor_tol):
            raise ValueError("the lambda = 1 anchor must neither condition nor score")
    expected = np.zeros(len(lam), dtype=int)
    expected[np.asarray(scorable, dtype=int)] = 1
    if not np.array_equal(counts, expected):
        raise ValueError("every scorable point must be predicted exactly once "
                         "(counts %s)" % counts.tolist())


# ---------------------------------------------------------------------------
# Noise and shear modulus
# ---------------------------------------------------------------------------

def noise_entropy(noise_seed, law_key, fold):
    """SeedSequence entropy of one (law, fold): stable across runs and subsets."""
    return [int(noise_seed), int(zlib.crc32(str(law_key).encode("utf-8"))), int(fold)]


def multiplicative_noise(stress_by_mode, rel, entropy):
    """P (1 + rel * eps), eps ~ N(0, 1) drawn per mode in MODES order from one
    Generator seeded by ``entropy``. rel = 0 returns copies (no draws)."""
    out = {m: np.array(stress_by_mode[m], dtype=np.float64, copy=True) for m in stress_by_mode}
    if rel <= 0:
        return out
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    for mode in MODES:
        if mode in out:
            out[mode] = out[mode] * (1.0 + float(rel) * rng.standard_normal(out[mode].shape))
    return out


def estimate_fold_mu0(targets):
    """Production conditioning-only estimator (NH toe fit per mode, equal-weight mean)."""
    from experiment_compare import estimate_conditioning_mu0
    return float(estimate_conditioning_mu0(targets))


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def make_case(suite, case_id, tables, folds_by_mode, *, mu0_source="conditioning_estimate",
              true_mu0=None, noise_rel=0.0, noise_seed=DEFAULT_NOISE_SEED, law_key=None,
              family=-1, family_name="experimental", sample_id=None, pool_index=None,
              min_score_stretch=DEFAULT_MIN_SCORE_STRETCH, scorable_by_mode=None):
    """Build one case.

    ``tables``: {mode: {"stretch", "stress"}} with the TRUE stresses (MPa).
    ``folds_by_mode``: {mode: [(cond_idx, score_idx), ...]}, the same number
    of folds in every mode. ``mu0_source``: 'conditioning_estimate' (per fold,
    from the observed conditioning stresses) or 'analytic' (``true_mu0``);
    fold['mu0'] is the modulus the flow is generated with. fold['mu0_estimate']
    is the conditioning-only estimate for EVERY source (equal to fold['mu0']
    unless the source is analytic); the neo-Hookean baseline uses it.
    Conditioning stresses are the truth times (1 + noise_rel * eps), drawn per
    (law_key, fold); scored stresses are always the truth.
    """
    n_folds = {len(f) for f in folds_by_mode.values()}
    if len(n_folds) != 1:
        raise ValueError("every mode needs the same number of folds")
    n_folds = n_folds.pop()
    modes = {}
    for mode in MODES:
        lam = np.asarray(tables[mode]["stretch"], dtype=np.float64)
        P = np.asarray(tables[mode]["stress"], dtype=np.float64)
        if scorable_by_mode is not None:
            scorable = np.asarray(scorable_by_mode[mode], dtype=np.int64)
        else:
            scorable = scorable_indices(lam, min_score_stretch)
        check_fold_design(folds_by_mode[mode], lam, scorable)
        modes[mode] = {"stretch": lam, "stress": P, "scorable": scorable,
                       "range": float(np.ptp(P[scorable])) if len(scorable) else 0.0}
    folds = []
    for k in range(n_folds):
        observed = {m: modes[m]["stress"][folds_by_mode[m][k][0]] for m in MODES}
        entropy = noise_entropy(noise_seed, law_key if law_key is not None else case_id, k)
        observed = multiplicative_noise(observed, noise_rel, entropy)
        fold_modes = {}
        for mode in MODES:
            cond, score = folds_by_mode[mode][k]
            lam = modes[mode]["stretch"]
            fold_modes[mode] = {"cond_idx": np.asarray(cond, dtype=np.int64),
                                "score_idx": np.asarray(score, dtype=np.int64),
                                "cond_stretch": lam[cond], "cond_stress": observed[mode],
                                "cond_max_stretch": float(lam[cond].max()) if len(cond) else 0.0}
        targets = {m: {"stretch": fold_modes[m]["cond_stretch"],
                       "stress": fold_modes[m]["cond_stress"]} for m in MODES}
        mu0_estimate = estimate_fold_mu0(targets)
        if mu0_source == "analytic":
            if true_mu0 is None:
                raise ValueError("analytic mu0 requires true_mu0")
            mu0 = float(true_mu0)
        elif mu0_source == "conditioning_estimate":
            mu0 = mu0_estimate
        else:
            raise ValueError("unknown mu0_source %r" % (mu0_source,))
        folds.append({"fold": k, "mu0": mu0, "mu0_source": mu0_source, "mu0_estimate": mu0_estimate,
                      "noise_rel": float(noise_rel),
                      "noise_entropy": entropy if noise_rel > 0 else None,
                      "modes": fold_modes})
    return {"suite": suite, "case_id": case_id, "family": int(family),
            "family_name": family_name, "sample_id": sample_id, "pool_index": pool_index,
            "true_mu0": None if true_mu0 is None else float(true_mu0),
            "n_folds": n_folds, "modes": modes, "folds": folds}


def fold_targets(case, k):
    """Observed conditioning targets {mode: {"stretch", "stress"}} of fold k."""
    fm = case["folds"][k]["modes"]
    return {m: {"stretch": np.asarray(fm[m]["cond_stretch"], dtype=np.float64),
                "stress": np.asarray(fm[m]["cond_stress"], dtype=np.float64)} for m in MODES}


def fold_experiments(case, k):
    """generate_flow.generate_ensemble experiment list of fold k (nominal stress)."""
    tg = fold_targets(case, k)
    return [dict(mode=m, stress_type="nominal", **tg[m]) for m in MODES]


def treloar_tables(which="primary", grid=None):
    """``treloar_data.treloar_dict(which, grid)`` and whether it differs from
    the legacy subsets (``grid=None``). ``grid``: the database grid in any
    form treloar_data.grid_box accepts (e.g. experiment_v2.Grid, (axis1,
    axis3, mask), an opened hyperelastic_db.npz); only 'primary' uses it."""
    from treloar_data import treloar_dict, same_subsets
    tables = treloar_dict(which, grid=grid)
    differs = grid is not None and not same_subsets(tables, treloar_dict(which))
    return tables, differs


def treloar_case(which="primary", n_folds=DEFAULT_N_FOLDS,
                 min_score_stretch=DEFAULT_MIN_SCORE_STRETCH, tables=None, case_id=None,
                 grid=None):
    """Suite T: Treloar's tables (``treloar_data.treloar_dict(which, grid)``) or
    any mode-keyed ``tables`` with the same layout, interleaved folds, per-fold mu0.

    ``grid`` selects the in-grid subset of 'primary' (see treloar_tables);
    None keeps the legacy MODEL_GRID subsets. The default case id is
    'treloar_<which>', with the suffix '_grid' only when the grid's subset
    differs from the legacy one (the shipped grid reproduces it, so its case
    and caches are unchanged)."""
    differs = False
    if tables is None:
        tables, differs = treloar_tables(which, grid)
    tables = {m: {"stretch": np.asarray(tables[m]["stretch"], dtype=np.float64),
                  "stress": np.asarray(tables[m]["stress"], dtype=np.float64)} for m in MODES}
    folds = {m: interleaved_folds(tables[m]["stretch"], n_folds, min_score_stretch) for m in MODES}
    return make_case("T", case_id or ("treloar_" + which + ("_grid" if differs else "")), tables, folds,
                     mu0_source="conditioning_estimate", noise_rel=0.0,
                     min_score_stretch=min_score_stretch)


# ---------------------------------------------------------------------------
# Codex's fresh-law pool (comparison_data.py) and analytic stress
# ---------------------------------------------------------------------------

def reconstruct_model(family_id, params):
    """Model object of family ``family_id`` (0-12) from its parameter record."""
    import curate_treloar_db as ctd
    name, arg_names = _FAMILY_ARGS[int(family_id)]
    if set(params) != set(arg_names):
        raise ValueError("family %d (%s) expects parameters %s, got %s"
                         % (family_id, FAMILY_NAMES[int(family_id)], arg_names, sorted(params)))
    model = getattr(ctd, name)(*[float(params[a]) for a in arg_names])
    if {k: float(v) for k, v in model.params.items()} != {k: float(v) for k, v in params.items()}:
        raise ValueError("parameter record does not round-trip through %s" % name)
    return model


def analytic_stress(model, mode, lams):
    """Nominal stress (model units, MPa) along a path at arbitrary stretches,
    with exactly the formulas of stress_paths.compute_stress_paths."""
    import stress_paths
    from curate_treloar_db import Ogden
    lams = np.asarray(lams, dtype=np.float64)
    if isinstance(model, Ogden):
        return stress_paths._ogden_principal_stress(model, mode, lams)
    return stress_paths._analytic_invariant_stress(model, mode, lams)


def load_pool(subset_dir, verify=True, rtol=1e-9):
    """Read one subset of Codex's pool (``data/test`` or ``data/validation``).

    Returns a dict of arrays plus ``models`` (reconstructed from params_json)
    and ``sha256``. With ``verify`` the reconstructed stress at the stored
    101-point paths must reproduce the stored P_normalized * mu0 (relative to
    the path maximum) within ``rtol``, and the shear modulus within 1e-12.
    """
    from experiment_compare import sha256_file
    subset_dir = Path(subset_dir)
    path = subset_dir / "hyperelastic_db.npz"
    with np.load(str(path), allow_pickle=False) as z:
        pool = {k: z[k].copy() for k in z.files}
    pool["path"] = str(path)
    pool["sha256"] = sha256_file(path)
    meta = subset_dir / "metadata.json"
    pool["metadata_sha256"] = sha256_file(meta) if meta.is_file() else None
    pool["params"] = [json.loads(str(s)) for s in pool["params_json"]]
    pool["models"] = [reconstruct_model(f, p) for f, p in zip(pool["model_family"], pool["params"])]
    if verify:
        for i, model in enumerate(pool["models"]):
            mu = float(pool["mu0"][i])
            if abs(float(model.shear_modulus()) - mu) > 1e-12 * max(abs(mu), 1.0):
                raise ValueError("pool law %d: shear modulus does not reproduce" % i)
            for mode in MODES:
                stored = np.asarray(pool[mode + "_P_normalized"][i], dtype=np.float64) * mu
                again = analytic_stress(model, mode, pool[mode + "_path_lams"])
                scale = max(float(np.max(np.abs(stored))), 1e-300)
                if not np.all(np.isfinite(again)) or float(np.max(np.abs(again - stored))) > rtol * scale:
                    raise ValueError("pool law %d (%s): %s stress table does not reproduce"
                                     % (i, str(pool["sample_ids"][i]), mode))
    return pool


def exact_surface(pool, index, mask):
    """Physical energy grid W = W_normalized * mu0 of pool law ``index``."""
    mask = np.asarray(mask, dtype=bool)
    W = np.zeros(mask.shape, dtype=np.float64)
    W[mask] = np.asarray(pool["W_normalized"][index], dtype=np.float64) * float(pool["mu0"][index])
    return W


def synthetic_cases(pool, suite, *, positions=None, n_folds=DEFAULT_N_FOLDS,
                    min_score_stretch=DEFAULT_MIN_SCORE_STRETCH, noise_rel=DEFAULT_NOISE_REL,
                    noise_seed=DEFAULT_NOISE_SEED, max_cases=None, per_family=None, grid=None):
    """Cases of suite S0 (Codex protocol) or S1 / V (Treloar positions, noise,
    estimated mu0) for every law of ``pool`` (the first ``per_family`` laws of
    every family, then the first ``max_cases`` of those, when given). Case ids
    keep the pool index, so a subset scores exactly the cases of a full run.

    ``positions``: {mode: stretches} for S1 / V; defaults to the Treloar
    primary in-grid stretches of ``grid`` (None = the legacy MODEL_GRID
    subsets; see treloar_tables). S0 ignores both (Codex's frozen paths,
    comparison_data.EVAL_PATH_CONFIGS).
    """
    if suite not in SYNTHETIC_SUITES:
        raise ValueError("unknown synthetic suite %r" % (suite,))
    if positions is None and suite != "S0":
        positions = {m: np.asarray(t["stretch"], dtype=np.float64)
                     for m, t in treloar_tables("primary", grid)[0].items()}
    indices = np.arange(len(pool["sample_ids"]))
    if per_family is not None:
        fam_all = np.asarray(pool["model_family"])
        indices = np.array([i for i in indices
                            if np.sum(fam_all[:i] == fam_all[i]) < int(per_family)], dtype=int)
    if max_cases is not None:
        indices = indices[:int(max_cases)]
    cases = []
    for i in (int(i) for i in indices):
        fam = int(pool["model_family"][i])
        mu = float(pool["mu0"][i])
        sid = str(pool["sample_ids"][i])
        common = dict(family=fam, family_name=FAMILY_NAMES[fam], sample_id=sid, pool_index=i,
                      true_mu0=mu, law_key=sid, noise_seed=noise_seed)
        if suite == "S0":
            tables, folds, scorable = {}, {}, {}
            for mode in MODES:
                lam = np.asarray(pool[mode + "_path_lams"], dtype=np.float64)
                tables[mode] = {"stretch": lam,
                                "stress": np.asarray(pool[mode + "_P_normalized"][i], dtype=np.float64) * mu}
                folds[mode] = fixed_folds(len(lam), pool[mode + "_conditioning_indices"])
                scorable[mode] = folds[mode][0][1]
            cases.append(make_case("S0", "S0_%03d" % i, tables, folds, mu0_source="analytic",
                                   noise_rel=0.0, scorable_by_mode=scorable, **common))
        else:
            model = pool["models"][i]
            tables = {m: {"stretch": positions[m],
                          "stress": analytic_stress(model, m, positions[m])} for m in MODES}
            folds = {m: interleaved_folds(positions[m], n_folds, min_score_stretch) for m in MODES}
            cases.append(make_case(suite, "%s_%03d" % (suite, i), tables, folds,
                                   mu0_source="conditioning_estimate", noise_rel=noise_rel,
                                   min_score_stretch=min_score_stretch, **common))
    return cases


# ---------------------------------------------------------------------------
# Custom law cases (suites X_<name>): a material outside the database, scored
# with the T design (see the module docstring)
# ---------------------------------------------------------------------------

CUSTOM_SUITE_PREFIX = "X_"
CUSTOM_SPEC_SCHEMA = "custom_law_case/1"
_CUSTOM_SPEC_KEYS = {"schema", "label", "description", "source", "notes", "units", "stress_type",
                     "law", "modes", "noise_rel", "true_mu0", "stress_rtol"}
_CUSTOM_MODE_KEYS = {"stretch", "stress"}
DEFAULT_CUSTOM_STRESS_RTOL = 1e-6


def custom_suite(name):
    """Suite name of custom case ``name``."""
    return CUSTOM_SUITE_PREFIX + str(name)


def is_custom_suite(suite):
    return str(suite).startswith(CUSTOM_SUITE_PREFIX)


def check_custom_name(name):
    """Raise unless ``name`` can name a custom case (it becomes a suite and a directory)."""
    if (not isinstance(name, str) or not name or not name[0].isalnum()
            or not all(c.isalnum() or c in "_.-" for c in name)):
        raise ValueError("custom case name %r: a letter or digit, then letters, digits, '_', '.', '-'"
                         % (name,))
    return name


def family_id(family):
    """Family id 0-12 from an id, a FAMILY_NAMES entry or a curate_treloar_db class name."""
    if isinstance(family, (int, np.integer)) and not isinstance(family, bool):
        if 0 <= int(family) < len(FAMILY_NAMES):
            return int(family)
        raise ValueError("family id %r outside 0..%d" % (family, len(FAMILY_NAMES) - 1))
    for i, (cls, _) in enumerate(_FAMILY_ARGS):
        if str(family) in (FAMILY_NAMES[i], cls):
            return i
    raise ValueError("unknown family %r (one of %s)" % (family, ", ".join(FAMILY_NAMES)))


def _custom_stretches(value, mode):
    """Stretch array of one mode: a list, or {"start", "stop", "num"} (numpy.linspace)."""
    if isinstance(value, dict):
        if set(value) != {"start", "stop", "num"}:
            raise ValueError("%s: a stretch range needs exactly start, stop, num" % mode)
        lam = np.linspace(float(value["start"]), float(value["stop"]), int(value["num"]))
    else:
        lam = np.asarray(value, dtype=np.float64)
    if lam.ndim != 1 or lam.size < 2 or not np.all(np.isfinite(lam)):
        raise ValueError("%s: stretches must be a finite 1-d list of at least two values" % mode)
    if np.any(np.diff(lam) <= 0) or lam[0] < 1.0 - ANCHOR_TOL:
        raise ValueError("%s: stretches must increase strictly from >= 1 (tension paths)" % mode)
    return lam


def validate_custom_spec(spec):
    """Raise ValueError unless ``spec`` is a custom_law_case/1 mapping (nominal MPa)."""
    if not isinstance(spec, dict):
        raise ValueError("a custom spec is a JSON object")
    if spec.get("schema") != CUSTOM_SPEC_SCHEMA:
        raise ValueError("custom spec schema must be %r" % CUSTOM_SPEC_SCHEMA)
    extra = set(spec) - _CUSTOM_SPEC_KEYS
    if extra:
        raise ValueError("unknown custom spec keys %s" % sorted(extra))
    if spec.get("units", "MPa") != "MPa" or spec.get("stress_type", "nominal") != "nominal":
        raise ValueError("custom tables must be nominal stresses in MPa")
    modes = spec.get("modes")
    if not isinstance(modes, dict) or set(modes) != set(MODES):
        raise ValueError("custom spec 'modes' needs exactly %s" % (MODES,))
    for mode in MODES:
        if (not isinstance(modes[mode], dict) or "stretch" not in modes[mode]
                or set(modes[mode]) - _CUSTOM_MODE_KEYS):
            raise ValueError("%s: a mode entry has 'stretch' and optionally 'stress'" % mode)
    noise = float(spec.get("noise_rel", 0.0))
    if not 0.0 <= noise < 1.0:
        raise ValueError("noise_rel must be in [0, 1)")


def custom_law(spec):
    """(family id, family name, params, model) of a spec's law, or None without one."""
    law = spec.get("law")
    if law is None:
        return None
    if not isinstance(law, dict) or set(law) != {"family", "params"}:
        raise ValueError("law needs exactly 'family' and 'params'")
    fid = family_id(law["family"])
    params = {str(k): float(v) for k, v in law["params"].items()}
    return fid, FAMILY_NAMES[fid], params, reconstruct_model(fid, params)


def custom_tables(spec):
    """Full (not grid-filtered) nominal-stress tables {mode: {"stretch", "stress"}}
    (MPa) of a custom spec, and its law (``custom_law``).

    A mode without "stress" takes the law's stress (``analytic_stress``, the
    formulas behind the S1 / V truth); a mode with both is checked against
    the law (max deviation <= stress_rtol x the table maximum).
    """
    validate_custom_spec(spec)
    law = custom_law(spec)
    rtol = float(spec.get("stress_rtol", DEFAULT_CUSTOM_STRESS_RTOL))
    tables = {}
    for mode in MODES:
        entry = spec["modes"][mode]
        lam = _custom_stretches(entry["stretch"], mode)
        if "stress" in entry:
            P = np.asarray(entry["stress"], dtype=np.float64)
            if P.shape != lam.shape or not np.all(np.isfinite(P)):
                raise ValueError("%s: stress must be finite and match the stretches" % mode)
            if law is not None:
                again = analytic_stress(law[3], mode, lam)
                scale = max(float(np.max(np.abs(P))), 1e-300)
                if float(np.max(np.abs(again - P))) > rtol * scale:
                    raise ValueError("%s: the stress table does not follow the law (rtol %g)" % (mode, rtol))
        elif law is not None:
            P = np.asarray(analytic_stress(law[3], mode, lam), dtype=np.float64)
        else:
            raise ValueError("%s: give 'stress' or a 'law'" % mode)
        tables[mode] = {"stretch": lam, "stress": P}
    return tables, law


def custom_case(name, spec, n_folds=DEFAULT_N_FOLDS, min_score_stretch=DEFAULT_MIN_SCORE_STRETCH,
                noise_seed=DEFAULT_NOISE_SEED, grid=None):
    """Suite X_<name>: one custom material scored with the T design.

    ``spec`` (custom_law_case/1, see custom_tables): the tables are reduced
    to the points whose loading path lies inside ``grid``
    (treloar_data.in_model_grid; None = the legacy MODEL_GRID, as for T);
    interleaved ``n_folds``-fold CV per mode over the table index (the
    lambda = 1 anchor, when present, never conditions or scores; points
    below ``min_score_stretch`` condition but are never scored); mu0 per
    fold from its conditioning points (the T estimator); conditioning
    stresses times (1 + noise_rel eps) seeded per (name, fold) when the spec
    sets noise_rel (default 0: the truth, as for T). The case carries a
    ``custom`` record: label, law, and the points dropped outside the grid.
    """
    from treloar_data import in_model_grid
    check_custom_name(name)
    full, law = custom_tables(spec)
    tables, dropped = {}, {}
    for mode in MODES:
        lam, P = full[mode]["stretch"], full[mode]["stress"]
        keep = np.asarray(in_model_grid(mode, lam, grid), dtype=bool)
        if keep.sum() < 2:
            raise ValueError("custom case %s, %s: fewer than two points inside the grid" % (name, mode))
        tables[mode] = {"stretch": lam[keep], "stress": P[keep]}
        dropped[mode] = {"stretch": lam[~keep], "stress": P[~keep]}
    folds = {m: interleaved_folds(tables[m]["stretch"], n_folds, min_score_stretch) for m in MODES}
    # true mu0: the spec's value (checked against the law's shear modulus), else the law's
    true_mu0 = spec.get("true_mu0")
    if law is not None:
        law_mu0 = float(law[3].shear_modulus())
        if true_mu0 is None:
            true_mu0 = law_mu0
        elif abs(float(true_mu0) - law_mu0) > 1e-6 * max(abs(law_mu0), 1.0):
            raise ValueError("true_mu0 %g differs from the law's shear modulus %g" % (true_mu0, law_mu0))
    case = make_case(custom_suite(name), name, tables, folds, mu0_source="conditioning_estimate",
                     true_mu0=None if true_mu0 is None else float(true_mu0),
                     noise_rel=float(spec.get("noise_rel", 0.0)), noise_seed=noise_seed, law_key=name,
                     family=-1 if law is None else law[0],
                     family_name="custom" if law is None else law[1], sample_id=name,
                     min_score_stretch=min_score_stretch)
    case["custom"] = {"name": name, "label": str(spec.get("label", name)),
                      "law": None if law is None else {"family": law[0], "family_name": law[1],
                                                       "params": law[2]},
                      "dropped_out_of_grid": dropped}
    return case


def custom_exact_surface(case, X1, X3, mask):
    """Physical energy grid of a custom case's law (zero outside the mask): the
    evaluator floor of the case. None for a table-only case."""
    from curate_treloar_principal_db import evaluate_model_on_principal_grid
    law = (case.get("custom") or {}).get("law")
    if law is None:
        return None
    model = reconstruct_model(law["family"], law["params"])
    mask = np.asarray(mask, dtype=bool)
    W = np.zeros(mask.shape, dtype=np.float64)
    W[mask] = np.asarray(evaluate_model_on_principal_grid(model, np.asarray(X1, dtype=np.float64)[mask],
                                                          np.asarray(X3, dtype=np.float64)[mask]),
                         dtype=np.float64)
    return W
