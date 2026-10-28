"""
Before/after report with the plan's Phase 4 acceptance criteria.

    python -m diag.before_after_report --before before.metrics.json --after after.metrics.json \
        [--floor floor.json --floor_law "Ogden(Treloar)" --floor_evaluator mesh_log --floor_lamset treloar] \
        [--before_cache before.npz --after_cache after.npz --n_boot 2000 --seed 0] \
        --out report.md [--json report.json]

Inputs are ``gen_fig7_flow_samples.py --eval_only`` metrics files or
``summarize_fig7_caches.py --json`` summaries (a row is picked with
``--before_name`` / ``--after_name``; a single-row summary needs no name).

The markdown table lists, per mode, NRMSE (path), NRMSE (principal_diff),
the evaluator floor, the floor-corrected NRMSE sqrt(max(NRMSE^2 - floor^2, 0)),
E_P_max and 90 % coverage, plus the admissibility acceptance, each with
before / after / delta (after - before) columns. When both caches are given,
the NRMSE difference gets a bootstrap 95 % CI over ensemble members
(independent resampling of the two ensembles; 'path' curves ``{mode}_flow``).

Acceptance (plan section 4, PASS/FAIL lines):
  * uni/ps NRMSE: no material regression — CI of the delta not entirely
    above +0.25 pp (point delta <= +0.25 pp without a CI);
  * uni/ps E_P_max: delta <= +0.03;
  * eq NRMSE improves materially: raw or floor-corrected delta <= -0.25 pp;
  * coverage90 not down in any mode;
  * acceptance (post-processed surfaces, after) >= 0.9.

Truth source: the metrics are scored against each cache's {mode}_treloar
arrays. Their source (diag.cache_metrics_fast.cache_truth_source) is read
from --before_cache / --after_cache, else from the cache the metrics file
names ('cache' / 'cache_name': as given, then that file name in the metrics
file's directory and in --cache_dir), else from a recorded 'truth_source'
('unverified' when none is available). Legacy synthetic arrays
(treloar_data.LEGACY_SYNTHETIC_*) are refused unless --allow_legacy_synthetic.
Any comparison whose two sides are not both verified 'primary' (legacy
synthetic, unknown, mixed or unverified) gets a FAIL criterion, so the
overall verdict cannot pass. --allow_legacy_synthetic therefore reproduces
the table rows of a legacy comparison only: the overall verdict, and the
bootstrap CI of two caches whose Treloar arrays differ (NaN, 'Treloar arrays
differ'), are intentionally not restored.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

from diag.cache_metrics_fast import (  # noqa: E402
    TRUTH_PRIMARY, LegacySyntheticTruthError, cache_truth_source, check_truth_source)

MODES = ("uniaxial", "pure_shear", "equibiaxial")
SHORT = {"uniaxial": "uni", "pure_shear": "ps", "equibiaxial": "eq"}
NRMSE_TOL_PP = 0.25
EP_TOL = 0.03
ACCEPT_MIN = 0.9


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_metrics(path, name=None):
    """Metrics dict from an eval_only file or a summarize --json summary."""
    with open(path) as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "modes" in obj:
        return obj
    if isinstance(obj, list):
        rows = [r for r in obj if isinstance(r, dict) and "metrics" in r]
        if name:
            hits = [r for r in rows if name in str(r.get("name", ""))]
            if len(hits) != 1:
                raise SystemExit(f"{path}: {len(hits)} rows match {name!r}; rows: "
                                 f"{[r.get('name') for r in rows]}")
            return hits[0]["metrics"]
        if len(rows) == 1:
            return rows[0]["metrics"]
        raise SystemExit(f"{path}: summary with {len(rows)} rows — pick one with --before_name/--after_name: "
                         f"{[r.get('name') for r in rows]}")
    raise SystemExit(f"{path}: not a metrics file or summary")


def load_floor(path, law, evaluator, lamset):
    if not path:
        return None, "no floor file"
    with open(path) as f:
        fl = json.load(f)
    try:
        per_mode = fl["results"][law][evaluator][lamset]
    except KeyError:
        avail = {l: {e: list(s.keys()) for e, s in v.items()} for l, v in fl.get("results", {}).items()}
        raise SystemExit(f"{path}: no floor for law={law!r}, evaluator={evaluator!r}, "
                         f"lamset={lamset!r}; available: {avail}")
    return {m: float(per_mode[m]) for m in MODES}, f"{law} / {evaluator} / {lamset}"


def _cache_candidates(metrics, cache_path=None, metrics_path=None, cache_dir=None):
    """Paths to try for one side's cache: ``cache_path``, the metrics' 'cache'
    entry as given (absolute or relative to the CWD), then its file name in
    the metrics file's directory and in ``cache_dir``."""
    cands = [cache_path]
    ref = metrics.get("cache") or metrics.get("cache_name")
    if ref:
        cands.append(str(ref))
        dirs = [os.path.dirname(os.path.abspath(metrics_path)) if metrics_path else None, cache_dir]
        cands += [os.path.join(d, os.path.basename(str(ref))) for d in dirs if d]
    return [c for c in cands if c]


def truth_source_of(metrics, cache_path=None, metrics_path=None, cache_dir=None):
    """Truth source {'source', 'modes', 'from'} of one side: the first
    existing cache of _cache_candidates, else a 'truth_source' recorded in the
    metrics, else 'unverified'."""
    for path in _cache_candidates(metrics, cache_path, metrics_path, cache_dir):
        if os.path.isfile(str(path)):
            with np.load(str(path), allow_pickle=True) as d:
                ts = cache_truth_source(d)
            ts["from"] = str(path)
            return ts
    if metrics.get("truth_source"):
        return {"source": metrics["truth_source"], "modes": dict(metrics.get("truth_source_modes") or {}),
                "from": "metrics file"}
    return {"source": "unverified", "modes": {}, "from": None}


def nrmse_pct(P_mean, P_true):
    good = np.isfinite(P_true)
    rng = np.nanmax(P_true) - np.nanmin(P_true)
    return float(100.0 * np.sqrt(np.mean((P_mean[good] - P_true[good]) ** 2)) / rng)


def bootstrap_nrmse_delta(P_before, P_after, P_true, n_boot=2000, seed=0):
    """(point delta, [lo, hi]) of NRMSE(after) - NRMSE(before) in pp, resampling
    the members of each ensemble independently."""
    rng = np.random.default_rng(seed)
    Pb = np.asarray(P_before, dtype=np.float64); Pa = np.asarray(P_after, dtype=np.float64)
    Pt = np.asarray(P_true, dtype=np.float64)
    nb, na = Pb.shape[0], Pa.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        point = nrmse_pct(np.nanmean(Pa, axis=0), Pt) - nrmse_pct(np.nanmean(Pb, axis=0), Pt)
        deltas = np.empty(n_boot)
        for b in range(n_boot):
            ib = rng.integers(0, nb, nb); ia = rng.integers(0, na, na)
            deltas[b] = (nrmse_pct(np.nanmean(Pa[ia], axis=0), Pt)
                         - nrmse_pct(np.nanmean(Pb[ib], axis=0), Pt))
    if not np.all(np.isfinite(deltas)):
        return point, [float("nan"), float("nan")]
    return point, [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def bootstrap_from_caches(before_cache, after_cache, n_boot, seed):
    db = np.load(before_cache, allow_pickle=True); da = np.load(after_cache, allow_pickle=True)
    out = {}
    for m in MODES:
        lam_b, lam_a = np.asarray(db[f"{m}_lam"]), np.asarray(da[f"{m}_lam"])
        if lam_b.shape != lam_a.shape or not np.allclose(lam_b, lam_a):
            out[m] = {"point": float("nan"), "ci": [float("nan"), float("nan")],
                      "note": "lambda grids differ"}
            continue
        if not np.allclose(np.asarray(db[f"{m}_treloar"], dtype=float),
                           np.asarray(da[f"{m}_treloar"], dtype=float)):
            out[m] = {"point": float("nan"), "ci": [float("nan"), float("nan")],
                      "note": "Treloar arrays differ"}
            continue
        point, ci = bootstrap_nrmse_delta(db[f"{m}_flow"], da[f"{m}_flow"], db[f"{m}_treloar"],
                                          n_boot=n_boot, seed=seed)
        out[m] = {"point": point, "ci": ci, "n_before": int(db[f"{m}_flow"].shape[0]),
                  "n_after": int(da[f"{m}_flow"].shape[0])}
    return out


# ---------------------------------------------------------------------------
# Table + criteria
# ---------------------------------------------------------------------------
def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v


def floor_corrected(nrmse, floor):
    if not np.isfinite(nrmse) or floor is None or not np.isfinite(floor):
        return float("nan")
    return float(np.sqrt(max(nrmse ** 2 - floor ** 2, 0.0)))


def _fmt(v, p=2, pct=False):
    if v is None:
        return "—"
    v = _num(v)
    if not np.isfinite(v):
        return "nan"
    return f"{v * 100:.{p}f}" if pct else f"{v:.{p}f}"


def _delta(a, b, p=2, pct=False):
    a, b = _num(a), _num(b)
    if not (np.isfinite(a) and np.isfinite(b)):
        return "—"
    d = (a - b) * (100 if pct else 1)
    return f"{d:+.{p}f}"


def build_rows(before, after, floor, boot):
    """List of dict rows for the markdown table + values for the criteria."""
    rows, vals = [], {}
    for m in MODES:
        eb, ea = before["modes"][m], after["modes"][m]
        fl = floor[m] if floor else None
        nb, na = _num(eb.get("nrmse_path")), _num(ea.get("nrmse_path"))
        fcb, fca = floor_corrected(nb, fl), floor_corrected(na, fl)
        ci = (boot or {}).get(m, {}).get("ci")
        ci_s = (f" (95 % CI [{ci[0]:+.2f}, {ci[1]:+.2f}])" if ci and all(np.isfinite(ci)) else "")
        rows += [
            (f"{SHORT[m]} · NRMSE path (%)", _fmt(nb), _fmt(na), _delta(na, nb) + ci_s),
            (f"{SHORT[m]} · NRMSE principal_diff (%)", _fmt(eb.get("nrmse_principal_diff")),
             _fmt(ea.get("nrmse_principal_diff")),
             _delta(ea.get("nrmse_principal_diff"), eb.get("nrmse_principal_diff"))),
            (f"{SHORT[m]} · floor (%)", _fmt(fl), _fmt(fl), "—"),
            (f"{SHORT[m]} · floor-corrected NRMSE (%)", _fmt(fcb), _fmt(fca), _delta(fca, fcb)),
            (f"{SHORT[m]} · E_P_max", _fmt(eb.get("E_P_max"), 3), _fmt(ea.get("E_P_max"), 3),
             _delta(ea.get("E_P_max"), eb.get("E_P_max"), 3)),
            (f"{SHORT[m]} · coverage90 (%)", _fmt(eb.get("coverage90"), 1, True),
             _fmt(ea.get("coverage90"), 1, True),
             _delta(ea.get("coverage90"), eb.get("coverage90"), 1, True)),
        ]
        vals[m] = {"nrmse_b": nb, "nrmse_a": na, "fc_b": fcb, "fc_a": fca, "ci": ci,
                   "ep_b": _num(eb.get("E_P_max")), "ep_a": _num(ea.get("E_P_max")),
                   "cov_b": _num(eb.get("coverage90")), "cov_a": _num(ea.get("coverage90"))}
    acc_b = ((before.get("acceptance") or {}).get("post") or {}).get("acceptance_rate")
    acc_a = ((after.get("acceptance") or {}).get("post") or {}).get("acceptance_rate")
    rows.append(("acceptance, post-processed surfaces (%)", _fmt(acc_b, 1, True), _fmt(acc_a, 1, True),
                 _delta(acc_a, acc_b, 1, True)))
    vals["acceptance_b"], vals["acceptance_a"] = acc_b, acc_a
    return rows, vals


def evaluate_criteria(vals, have_ci, truth=None):
    """PASS/FAIL criteria. ``truth`` ({'before': ts, 'after': ts}): unless both
    sides are verified 'primary', a FAIL criterion is added (legacy synthetic /
    unknown / mixed / unverified truth, or different truths)."""
    crit = []

    def add(name, status, detail):
        crit.append({"criterion": name, "status": status, "detail": detail})

    if truth:
        srcs = {side: truth[side]["source"] for side in ("before", "after")}
        if set(srcs.values()) != {TRUTH_PRIMARY}:
            add("scored against Treloar's measured data", "FAIL",
                f"truth sources before={srcs['before']}, after={srcs['after']} "
                "(legacy_synthetic = treloar_data.LEGACY_SYNTHETIC_*, invented arrays; "
                "unverified = no cache found, pass --before_cache/--after_cache or --cache_dir)")

    for m in ("uniaxial", "pure_shear"):
        v = vals[m]
        d = v["nrmse_a"] - v["nrmse_b"]
        ci = v["ci"]
        if not np.isfinite(d):
            add(f"{SHORT[m]} NRMSE no material regression", "FAIL", "NRMSE not available (NaN)")
        elif have_ci and ci and all(np.isfinite(ci)):
            ok = ci[0] <= NRMSE_TOL_PP
            add(f"{SHORT[m]} NRMSE no material regression", "PASS" if ok else "FAIL",
                f"delta {d:+.2f} pp, 95 % CI [{ci[0]:+.2f}, {ci[1]:+.2f}] "
                f"({'not ' if ok else ''}entirely above +{NRMSE_TOL_PP} pp)")
        else:
            ok = d <= NRMSE_TOL_PP
            add(f"{SHORT[m]} NRMSE no material regression", "PASS" if ok else "FAIL",
                f"delta {d:+.2f} pp (no CI; threshold +{NRMSE_TOL_PP} pp)")
        de = v["ep_a"] - v["ep_b"]
        if not np.isfinite(de):
            add(f"{SHORT[m]} E_P_max no material regression", "FAIL", "E_P_max not available")
        else:
            add(f"{SHORT[m]} E_P_max no material regression", "PASS" if de <= EP_TOL else "FAIL",
                f"delta {de:+.3f} (threshold +{EP_TOL})")
    v = vals["equibiaxial"]
    d_raw = v["nrmse_a"] - v["nrmse_b"]; d_fc = v["fc_a"] - v["fc_b"]
    ok_raw = np.isfinite(d_raw) and d_raw <= -NRMSE_TOL_PP
    ok_fc = np.isfinite(d_fc) and d_fc <= -NRMSE_TOL_PP
    add("eq NRMSE improves materially (raw or floor-corrected)", "PASS" if (ok_raw or ok_fc) else "FAIL",
        f"raw delta {d_raw:+.2f} pp, floor-corrected delta "
        f"{d_fc:+.2f} pp (threshold -{NRMSE_TOL_PP} pp)" if np.isfinite(d_raw) else "eq NRMSE not available")
    downs = []
    for m in MODES:
        cb, ca = vals[m]["cov_b"], vals[m]["cov_a"]
        if np.isfinite(cb) and np.isfinite(ca) and ca < cb - 1e-9:
            downs.append(f"{SHORT[m]} {100*cb:.1f} -> {100*ca:.1f} %")
        elif not (np.isfinite(cb) and np.isfinite(ca)):
            downs.append(f"{SHORT[m]} unavailable")
    add("coverage90 not down in any mode", "PASS" if not downs else "FAIL",
        "; ".join(downs) if downs else "after >= before in every mode")
    acc = vals["acceptance_a"]
    if acc is None:
        add(f"acceptance >= {ACCEPT_MIN:.0%} (after)", "N/A", "after cache stores no surfaces")
    else:
        add(f"acceptance >= {ACCEPT_MIN:.0%} (after)", "PASS" if _num(acc) >= ACCEPT_MIN else "FAIL",
            f"{100*_num(acc):.1f} %")
    overall = all(c["status"] == "PASS" for c in crit)
    return crit, overall


def render_markdown(before, after, rows, crit, overall, floor_desc, boot, args, truth=None):
    L = ["# Before / after report", ""]
    if truth:
        srcs = {side: truth[side]["source"] for side in ("before", "after")}
        if set(srcs.values()) != {TRUTH_PRIMARY}:
            L += [f"**WARNING: truth source before = {srcs['before']}, after = {srcs['after']}; "
                  "only 'primary' is Treloar's measured data ('legacy_synthetic' = "
                  "treloar_data.LEGACY_SYNTHETIC_*, 'unverified' = no cache to check).**", ""]
    L.append(f"* before: `{before.get('cache_name', args.before)}` "
             f"(seed {before.get('seed')}, N={before.get('n_samples')}, "
             f"convention {before.get('curve_convention')}, ckpt "
             f"{(before.get('checkpoint_sha256') or '—')[:8]}, git {before.get('git_commit') or '—'})")
    L.append(f"* after: `{after.get('cache_name', args.after)}` "
             f"(seed {after.get('seed')}, N={after.get('n_samples')}, "
             f"convention {after.get('curve_convention')}, ckpt "
             f"{(after.get('checkpoint_sha256') or '—')[:8]}, git {after.get('git_commit') or '—'})")
    L.append(f"* floor: {floor_desc}")
    L.append(f"* bootstrap: {'%d resamples of the ensemble members, seed %d' % (args.n_boot, args.seed) if boot else 'not available (pass --before_cache/--after_cache)'}")
    L += ["", "| metric | before | after | delta (after − before) |", "|---|---:|---:|---:|"]
    for name, b, a, d in rows:
        L.append(f"| {name} | {b} | {a} | {d} |")
    L += ["", "## Acceptance (plan section 4)", ""]
    for c in crit:
        L.append(f"* **{c['status']}** — {c['criterion']}: {c['detail']}")
    L += ["", f"**Overall: {'PASS' if overall else 'FAIL'}**", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--before_name", default=None, help="row to pick when --before is a summary")
    ap.add_argument("--after_name", default=None)
    ap.add_argument("--floor", default=None, help="evaluator_floor.py JSON")
    ap.add_argument("--floor_law", default="Ogden(Treloar)")
    ap.add_argument("--floor_evaluator", default="mesh_log")
    ap.add_argument("--floor_lamset", default="treloar")
    ap.add_argument("--before_cache", default=None)
    ap.add_argument("--after_cache", default=None)
    ap.add_argument("--cache_dir", default=None,
                    help="directory searched for the caches the metrics files name "
                         "(after the metrics files' own directories)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="markdown report")
    ap.add_argument("--json", default=None, help="machine-readable copy")
    ap.add_argument("--allow_legacy_synthetic", action="store_true",
                    help="compare caches scored against treloar_data.LEGACY_SYNTHETIC_* "
                         "(refused by default). Reproduces the old table rows only: a FAIL "
                         "criterion is still added, and the bootstrap CI stays NaN when the two "
                         "caches' Treloar arrays differ")
    args = ap.parse_args(argv)

    before = load_metrics(args.before, args.before_name)
    after = load_metrics(args.after, args.after_name)
    truth = {"before": truth_source_of(before, args.before_cache, args.before, args.cache_dir),
             "after": truth_source_of(after, args.after_cache, args.after, args.cache_dir)}
    try:
        for side in ("before", "after"):
            check_truth_source(truth[side], f"{side} ({truth[side]['from'] or 'no cache'})",
                               args.allow_legacy_synthetic)
    except LegacySyntheticTruthError as e:
        raise SystemExit(f"before_after_report: {e}")
    for side in ("before", "after"):
        if truth[side]["source"] == "unverified":
            print(f"WARNING: {side}: truth source unverified (no cache found; pass --{side}_cache "
                  "or --cache_dir); the overall verdict cannot pass", file=sys.stderr)
    floor, floor_desc = load_floor(args.floor, args.floor_law, args.floor_evaluator, args.floor_lamset)
    boot = None
    if args.before_cache and args.after_cache:
        boot = bootstrap_from_caches(args.before_cache, args.after_cache, args.n_boot, args.seed)
    rows, vals = build_rows(before, after, floor, boot)
    crit, overall = evaluate_criteria(vals, have_ci=boot is not None, truth=truth)
    md = render_markdown(before, after, rows, crit, overall, floor_desc, boot, args, truth=truth)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(md)
    for c in crit:
        print(f"{c['status']:<4} {c['criterion']}: {c['detail']}")
    print(f"Overall: {'PASS' if overall else 'FAIL'}   (report → {args.out})")
    if args.json:
        from run_manifest import write_json
        write_json({"before": args.before, "after": args.after, "floor": floor_desc,
                    "rows": rows, "criteria": crit, "overall_pass": overall, "bootstrap": boot,
                    "truth_source": truth},
                   args.json)
    return overall


if __name__ == "__main__":
    main()
