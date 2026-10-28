"""
Metrics straight from the stored curves of a Fig-7 cache (no re-evaluation).

The caches written with --stress_convention both already hold {mode}_flow and
{mode}_flow_principal_diff, so NRMSE, E_P, band coverage and sharpness are pure
array arithmetic. Use gen_fig7_flow_samples.py --eval_only when the evaluator
itself changed and the curves must be rebuilt from W_all_post.

The truth the curves are scored against is the cache's own {mode}_treloar
array. Its source is identified against treloar_data (``cache_truth_source``)
and recorded as ``truth_source``: 'primary' (rows of Treloar's 1944 tables),
'legacy_synthetic' (treloar_data.LEGACY_SYNTHETIC_*, the invented arrays of
the caches written before 2026-09-25, about 4x the measured uniaxial stress at
large stretch) or 'unknown'. Legacy synthetic caches are refused unless
--allow_legacy_synthetic is given (then scored with a loud warning).

  python -m diag.cache_metrics_fast '<glob>' --out_dir <dir> [--json summary.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

MODES = ("uniaxial", "pure_shear", "equibiaxial")
TRUTH_PRIMARY, TRUTH_LEGACY, TRUTH_UNKNOWN = "primary", "legacy_synthetic", "unknown"


class LegacySyntheticTruthError(ValueError):
    """A cache scores against treloar_data.LEGACY_SYNTHETIC_* (not Treloar's data)."""


def _rows_in_table(lam, P, table, rtol=1e-5, atol=1e-9):
    """True when every (lam_i, P_i) pair (every P_i when ``lam`` is None) is a
    row of ``table`` (a treloar_data table: 'stretch', 'stress')."""
    t_lam = np.asarray(table["stretch"], dtype=float)
    t_P = np.asarray(table["stress"], dtype=float)
    P = np.asarray(P, dtype=float).ravel()
    if P.size == 0:
        return False
    hit = np.isclose(P[:, None], t_P[None, :], rtol=rtol, atol=atol)
    if lam is not None:
        lam = np.asarray(lam, dtype=float).ravel()
        if lam.shape != P.shape:
            return False
        hit &= np.isclose(lam[:, None], t_lam[None, :], rtol=rtol, atol=atol)
    return bool(np.all(hit.any(axis=1)))


def identify_truth_source(mode, P, lam=None):
    """Source of a cache's {mode}_treloar array ``P`` (stretches ``lam``):
    'primary' when every point is a row of Treloar's 1944 table
    (treloar_data.TRELOAR_1944_FULL; every in-grid subset is part of it),
    'legacy_synthetic' when every point is a row of
    treloar_data.LEGACY_SYNTHETIC_<MODE>, 'unknown' otherwise (or both)."""
    import treloar_data as td
    prim = _rows_in_table(lam, P, td.TRELOAR_1944_FULL[mode])
    leg = _rows_in_table(lam, P, td.treloar_dict("legacy_synthetic")[mode])
    if prim and not leg:
        return TRUTH_PRIMARY
    if leg and not prim:
        return TRUTH_LEGACY
    return TRUTH_UNKNOWN


def cache_truth_source(d):
    """{'source': overall, 'modes': {mode: source}} of an opened Fig-7 cache
    (mapping with {mode}_treloar and, when present, {mode}_lam). The overall
    source is the common one, 'mixed' or 'none' (no Treloar arrays)."""
    files = set(getattr(d, "files", None) or d.keys())
    modes = {}
    for mode in MODES:
        if f"{mode}_treloar" not in files:
            continue
        lam = np.asarray(d[f"{mode}_lam"], dtype=float) if f"{mode}_lam" in files else None
        modes[mode] = identify_truth_source(mode, np.asarray(d[f"{mode}_treloar"], dtype=float), lam)
    kinds = set(modes.values())
    overall = kinds.pop() if len(kinds) == 1 else ("mixed" if kinds else "none")
    return {"source": overall, "modes": modes}


def check_truth_source(ts, where, allow_legacy_synthetic=False):
    """Refuse (LegacySyntheticTruthError) a truth source that holds legacy
    synthetic arrays in any mode, unless ``allow_legacy_synthetic`` (then a
    loud warning on stderr); warn about 'unknown' arrays. Returns ``ts``."""
    legacy = sorted(m for m, s in ts["modes"].items() if s == TRUTH_LEGACY)
    if legacy:
        msg = (f"{where}: the Treloar arrays of {legacy} are treloar_data.LEGACY_SYNTHETIC_* "
               "(invented, NOT Treloar's measurements; ~4x the measured uniaxial stress at "
               "large stretch)")
        if not allow_legacy_synthetic:
            raise LegacySyntheticTruthError(msg + "; refusing to score against them "
                                            "(--allow_legacy_synthetic reproduces the old numbers)")
        print("WARNING: " + msg + "; scored anyway (--allow_legacy_synthetic): these are NOT "
              "errors against measured data", file=sys.stderr)
    unknown = sorted(m for m, s in ts["modes"].items() if s == TRUTH_UNKNOWN)
    if unknown:
        print(f"WARNING: {where}: the Treloar arrays of {unknown} match neither Treloar's 1944 "
              "tables nor the legacy synthetic arrays", file=sys.stderr)
    return ts


def _nrmse(mean_curve, P_true):
    good = np.isfinite(P_true) & np.isfinite(mean_curve)
    if not good.any():
        return None
    return float(100.0 * np.sqrt(np.mean((mean_curve[good] - P_true[good]) ** 2))
                 / (np.nanmax(P_true) - np.nanmin(P_true)))


def _band(P, level):
    lo = np.nanpercentile(P, 50 * (1 - level), axis=0)
    hi = np.nanpercentile(P, 50 * (1 + level), axis=0)
    return lo, hi


def metrics_for_cache(path, allow_legacy_synthetic=False):
    d = np.load(path, allow_pickle=True)
    ts = check_truth_source(cache_truth_source(d), os.path.basename(path), allow_legacy_synthetic)
    out = {"cache": os.path.basename(path), "truth_source": ts["source"],
           "truth_source_modes": ts["modes"], "modes": {}}
    for k in ("seed", "n_samples", "git_commit", "checkpoint_sha256", "stress_convention"):
        if k in d.files:
            v = d[k]
            out[k] = v.item() if getattr(v, "shape", ()) == () else v.tolist()
    for mode in MODES:
        if f"{mode}_flow" not in d.files:
            continue
        P = np.asarray(d[f"{mode}_flow"], dtype=float)
        Pt = np.asarray(d[f"{mode}_treloar"], dtype=float)
        m = np.nanmean(P, axis=0)
        scale = max(float(np.nanmax(np.abs(Pt))), 1e-8)
        good = np.isfinite(Pt) & np.isfinite(m)
        e = {"nrmse_path": _nrmse(m, Pt),
             "E_P_max": float(np.nanmax(np.abs(m[good] - Pt[good])) / scale) if good.any() else None,
             "E_P_mean": float(np.nanmean(np.abs(m[good] - Pt[good])) / scale) if good.any() else None,
             "n_members": int(P.shape[0]), "n_points": int(good.sum())}
        pd_key = f"{mode}_flow_principal_diff"
        if pd_key in d.files:
            e["nrmse_principal_diff"] = _nrmse(np.nanmean(np.asarray(d[pd_key], dtype=float), axis=0), Pt)
        for level, tag in ((0.5, "50"), (0.9, "90")):
            lo, hi = _band(P, level)
            inside = (Pt >= lo) & (Pt <= hi) & good
            e[f"coverage{tag}"] = float(np.sum(inside) / max(good.sum(), 1))
            e[f"sharpness{tag}"] = float(np.nanmean(hi[good] - lo[good]) / max(np.nanmean(np.abs(Pt[good])), 1e-8))
        nn_key = f"{mode}_nn"
        if nn_key in d.files:
            e["nn_nrmse_path"] = _nrmse(np.asarray(d[nn_key], dtype=float), Pt)
        out["modes"][mode] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--allow_legacy_synthetic", action="store_true",
                    help="score caches whose Treloar arrays are treloar_data.LEGACY_SYNTHETIC_* "
                         "(refused by default; flagged in the output)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for p in sorted(glob.glob(a.pattern)):
        try:
            m = metrics_for_cache(p, allow_legacy_synthetic=a.allow_legacy_synthetic)
        except Exception as e:
            print(f"  SKIP {os.path.basename(p)}: {type(e).__name__}: {e}"); continue
        stem = os.path.splitext(os.path.basename(p))[0]
        json.dump(m, open(os.path.join(a.out_dir, stem + ".metrics.json"), "w"), indent=1)
        rows.append(m)
    hdr = (f"{'cache':<58} {'seed':>5} " + " ".join(f"{m[:3]+' NRMSE':>11}" for m in MODES)
           + f" {'eq E_P':>7} {'cov90 eq':>9}  truth")
    print(hdr); print("-" * len(hdr))
    for m in rows:
        mm = m["modes"]
        vals = " ".join(f"{(mm.get(k) or {}).get('nrmse_path') or float('nan'):>11.2f}" for k in MODES)
        eq = mm.get("equibiaxial", {})
        truth = m["truth_source"] if m["truth_source"] == TRUTH_PRIMARY else m["truth_source"].upper() + " (!)"
        print(f"{m['cache'][:58]:<58} {m.get('seed','—'):>5} {vals} {eq.get('E_P_max', float('nan')):>7.3f} "
              f"{eq.get('coverage90', float('nan')):>9.2f}  {truth}")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    print(f"\n{len(rows)} caches -> {a.out_dir}")


if __name__ == "__main__":
    main()
