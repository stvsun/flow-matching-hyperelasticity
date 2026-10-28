"""
Assemble the before/after audit report from the seeded Fig-7 caches
(<cache>.metrics.json written by gen_fig7_flow_samples.py --eval_only /
summarize_fig7_caches.py --recompute) and the MPM ensemble summaries.

  python -m diag.audit_report --run 20260914_audit \
      --cache_dir ../../manuscript/figures/cache --metrics_dir <dir with *.metrics.json> \
      --floor floor.json --mpm_dir /raid/ws2414/mpm_20260914_audit --out report.md --json report.json

Cache naming: fig7_flow_samples_<RUN>_<CONFIG>_s<SEED>_<raw|optC>.npz

Every metric is scored against the cache's own {mode}_treloar arrays; their
source is identified (diag.cache_metrics_fast.cache_truth_source) and
recorded per row. Caches holding treloar_data.LEGACY_SYNTHETIC_* are refused
unless --allow_legacy_synthetic is given; their rows are then flagged in the
report.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

from diag.cache_metrics_fast import (  # noqa: E402
    TRUTH_PRIMARY, LegacySyntheticTruthError, cache_truth_source, check_truth_source)

MODES = ("uniaxial", "pure_shear", "equibiaxial")
CONFIG_ORDER = ["B0", "A_noise", "A_mu0", "A", "R0_control", "B_lossfix", "C_obsmap", "D_mu0aug"]
CONFIG_LABEL = {
    "B0": "shipped ckpt, legacy inference (before)",
    "A_noise": "shipped ckpt + masked initial noise",
    "A_mu0": "shipped ckpt + mode-aware mu0",
    "A": "shipped ckpt + full new inference stack",
    "R0_control": "fine-tune, old objective (control)",
    "B_lossfix": "fine-tune, physical-space penalties",
    "C_obsmap": "B + observation map + n_obs_max 30",
    "D_mu0aug": "C + mu0 augmentation",
}


def _nrmse_members(P, P_true):
    good = np.isfinite(P_true)
    ymax = np.nanmax(P_true) - np.nanmin(P_true)
    m = np.nanmean(P, axis=0)
    return 100.0 * np.sqrt(np.mean((m[good] - P_true[good]) ** 2)) / ymax


def _bootstrap_nrmse(cache_paths, mode, n_boot=1000, seed=0):
    """Bootstrap over pooled ensemble members of several caches (same config)."""
    rng = np.random.default_rng(seed)
    Ps, Pt = [], None
    for p in cache_paths:
        d = np.load(p, allow_pickle=True)
        key = f"{mode}_flow"
        if key not in d.files:
            continue
        Ps.append(np.asarray(d[key], dtype=float)); Pt = np.asarray(d[f"{mode}_treloar"], dtype=float)
    if not Ps:
        return None
    P = np.concatenate(Ps, axis=0)
    vals = [_nrmse_members(P[rng.integers(0, P.shape[0], P.shape[0])], Pt) for _ in range(n_boot)]
    return {"point": float(_nrmse_members(P, Pt)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], "n_members": int(P.shape[0])}


def collect(run, cache_dir, metrics_dir=None, allow_legacy_synthetic=False):
    """Rows {(config, pp): [{seed, cache, metrics, truth_source}]}; raises
    LegacySyntheticTruthError for a cache scored against the legacy synthetic
    arrays unless ``allow_legacy_synthetic``."""
    rows = {}
    name_re = re.compile(r"fig7_flow_samples_" + re.escape(run) + r"_(?P<cfg>.+)_s(?P<seed>\d+)_(?P<pp>raw|optC)$")
    for p in sorted(glob.glob(os.path.join(cache_dir, f"fig7_flow_samples_{run}_*.npz"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        m = name_re.match(stem)
        if not m:
            continue
        cfg, seed, pp = m.group("cfg"), int(m.group("seed")), m.group("pp")
        mpath = None
        for cand in ([os.path.join(metrics_dir, stem + ".metrics.json")] if metrics_dir else []) + [os.path.join(cache_dir, stem + ".metrics.json")]:
            if os.path.isfile(cand):
                mpath = cand; break
        if mpath is None:
            continue
        met = json.load(open(mpath))
        with np.load(p, allow_pickle=True) as d:
            ts = check_truth_source(cache_truth_source(d), stem, allow_legacy_synthetic)
        rows.setdefault((cfg, pp), []).append({"seed": seed, "cache": p, "metrics": met,
                                               "truth_source": ts["source"]})
    return rows


def summarise(rows, floor=None):
    out = {}
    for (cfg, pp), lst in rows.items():
        entry = {"config": cfg, "pp": pp, "label": CONFIG_LABEL.get(cfg, cfg), "n_seeds": len(lst),
                 "seeds": sorted(r["seed"] for r in lst), "modes": {},
                 "truth_source": sorted(set(r.get("truth_source", "unverified") for r in lst))}
        for mode in MODES:
            vals = {k: [] for k in ("nrmse_path", "nrmse_principal_diff", "E_P_max", "E_P_mean", "coverage90", "coverage50", "sharpness90")}
            for r in lst:
                md = r["metrics"].get("modes", {}).get(mode, {})
                for k in vals:
                    v = md.get(k)
                    if v is not None and np.isfinite(v):
                        vals[k].append(float(v))
            summ = {k: ({"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)} if v else None) for k, v in vals.items()}
            boot = _bootstrap_nrmse([r["cache"] for r in lst], mode)
            summ["nrmse_path_bootstrap"] = boot
            if floor is not None and summ["nrmse_path"] is not None:
                fl = floor.get(mode)
                if fl is not None:
                    summ["floor"] = fl
                    summ["nrmse_path_floor_corrected"] = float(np.sqrt(max(summ["nrmse_path"]["mean"] ** 2 - fl ** 2, 0.0)))
            entry["modes"][mode] = summ
        acc = [r["metrics"].get("acceptance") for r in lst]
        acc = [a.get("post", a) if isinstance(a, dict) else a for a in acc]
        accv = []
        for a in acc:
            if isinstance(a, dict):
                a = a.get("acceptance_rate")
            if a is not None:
                accv.append(float(a))
        entry["acceptance"] = float(np.mean(accv)) if accv else None
        out[f"{cfg}/{pp}"] = entry
    return out


def _fmt(s, k="mean", nd=2):
    return "—" if s is None else f"{s[k]:.{nd}f}"


def render(summary, run, mpm=None, floor=None):
    L = [f"# Audit before/after report — {run}", ""]
    flagged = sorted(k for k, e in summary.items() if e.get("truth_source", [TRUTH_PRIMARY]) != [TRUTH_PRIMARY])
    if flagged:
        L += [f"**WARNING: {', '.join(flagged)} are NOT scored against Treloar's measured data "
              f"(truth sources: {', '.join(sorted({s for k in flagged for s in summary[k]['truth_source']}))}; "
              "'legacy_synthetic' = treloar_data.LEGACY_SYNTHETIC_*, invented arrays about 4x the "
              "measured uniaxial stress at large stretch). Their rows are marked [!].**", ""]
    for pp in ("optC", "raw"):
        L += [f"## Treloar validation, post-processing = {pp}", "",
              "| config | n_seeds | uni NRMSE path | ps | eq | eq floor-corr | eq NRMSE principal_diff | uni E_P_max | ps | eq | cov90 uni/ps/eq | acceptance |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for cfg in CONFIG_ORDER:
            e = summary.get(f"{cfg}/{pp}")
            if not e:
                continue
            mm = e["modes"]
            def nr(mode):
                s = mm[mode]["nrmse_path"]; b = mm[mode].get("nrmse_path_bootstrap")
                if s is None:
                    return "—"
                ci = f" [{b['ci95'][0]:.2f}, {b['ci95'][1]:.2f}]" if b else ""
                rng = f" ({s['min']:.2f}–{s['max']:.2f})" if s["n"] > 1 else ""
                return f"{s['mean']:.2f}{rng}{ci}"
            cov = "/".join(_fmt(mm[m]["coverage90"], nd=2) for m in MODES)
            acc_txt = "—" if e["acceptance"] is None else "%.2f" % e["acceptance"]
            mark = "" if e.get("truth_source", [TRUTH_PRIMARY]) == [TRUTH_PRIMARY] else " [!]"
            L.append(f"| {cfg}{mark} — {e['label']} | {e['n_seeds']} | {nr('uniaxial')} | {nr('pure_shear')} | {nr('equibiaxial')} | "
                     f"{mm['equibiaxial'].get('nrmse_path_floor_corrected', float('nan')):.2f} | {_fmt(mm['equibiaxial']['nrmse_principal_diff'])} | "
                     f"{_fmt(mm['uniaxial']['E_P_max'], nd=3)} | {_fmt(mm['pure_shear']['E_P_max'], nd=3)} | {_fmt(mm['equibiaxial']['E_P_max'], nd=3)} | {cov} | "
                     f"{acc_txt} |")
        L.append("")
        L.append("NRMSE in % of the Treloar stress range (λ ≥ 1.1), mean over seeds (seed range) [95 % bootstrap CI over pooled members]. "
                 "Floor = evaluator floor on the Ogden fit (same grid/evaluator). Coverage = fraction of Treloar points inside the 90 % ensemble band.")
        L.append("")
    # deltas vs B0 (optC)
    b0 = summary.get("B0/optC")
    if b0:
        L += ["## Deltas vs B0 (optC), path convention, NRMSE percentage points", "",
              "| config | Δ uni | Δ ps | Δ eq | Δ cov90 eq |", "|---|---|---|---|---|"]
        for cfg in CONFIG_ORDER[1:]:
            e = summary.get(f"{cfg}/optC")
            if not e:
                continue
            d = []
            for m in MODES:
                a = e["modes"][m]["nrmse_path"]; b = b0["modes"][m]["nrmse_path"]
                d.append("—" if a is None or b is None else f"{a['mean'] - b['mean']:+.2f}")
            ce = e["modes"]["equibiaxial"]["coverage90"]; cb = b0["modes"]["equibiaxial"]["coverage90"]
            dc = "—" if ce is None or cb is None else f"{ce['mean'] - cb['mean']:+.2f}"
            L.append(f"| {cfg} | {d[0]} | {d[1]} | {d[2]} | {dc} |")
        L.append("")
    # acceptance criteria (plan §4) for the final rows vs B0
    if b0:
        L += ["## Acceptance checks (plan §4) vs B0, optC", ""]
        for cfg in ("A", "B_lossfix", "C_obsmap", "D_mu0aug"):
            e = summary.get(f"{cfg}/optC")
            if not e:
                continue
            checks = []
            for m, lab in (("uniaxial", "uni"), ("pure_shear", "ps")):
                a = e["modes"][m]["nrmse_path"]; b = b0["modes"][m]["nrmse_path"]
                ok = a is not None and b is not None and (a["mean"] - b["mean"]) <= 0.25
                checks.append(f"{lab} no material regression (Δ ≤ +0.25 pp): {'PASS' if ok else 'FAIL'}")
            a = e["modes"]["equibiaxial"]["nrmse_path"]; b = b0["modes"]["equibiaxial"]["nrmse_path"]
            ok = a is not None and b is not None and (b["mean"] - a["mean"]) >= 0.25
            checks.append(f"eq improves materially (Δ ≤ −0.25 pp): {'PASS' if ok else 'FAIL'}")
            ce = e["modes"]["equibiaxial"]["coverage90"]; cb = b0["modes"]["equibiaxial"]["coverage90"]
            ok = ce is not None and cb is not None and ce["mean"] >= cb["mean"] - 1e-9
            checks.append(f"eq coverage90 not down: {'PASS' if ok else 'FAIL'}")
            ok = e["acceptance"] is not None and e["acceptance"] >= 0.9
            checks.append(f"acceptance ≥ 0.9: {'PASS' if ok else ('n/a' if e['acceptance'] is None else 'FAIL')}")
            L.append(f"**{cfg}**: " + "; ".join(checks))
        L.append("")
    if mpm:
        L += ["## MPM Taylor-bar ensembles (refined, N=20)", "",
              "| config | adapter | peak σ_max [MPa] | d_max [mm] | e | dev-dilatation max/μ | in-plane aniso max/μ | hull outside | energy residual max |",
              "|---|---|---|---|---|---|---|---|---|"]
        for name, s in mpm.items():
            t = s.get("taylor", {})
            def g(k, scale=1.0, nd=4):
                v = t.get(k)
                return "—" if not v else f"{v['mean']*scale:.{nd}f} ± {v['std']*scale:.{nd}f} (n={v['n']})"
            L.append(f"| {name} | {s.get('adapter','?')} | {g('peak_sigma_max_Pa', 1e-6, 4)} | {g('d_max_m', 1e3, 4)} | {g('coeff_restitution', 1, 4)} | "
                     f"{g('dev_dilatation_max_over_mu')} | {g('inplane_anisotropy_max_over_mu')} | {g('hull_outside_fraction')} | {g('energy_residual_max')} |")
        L.append("")
    return "\n".join(L)


def load_mpm(mpm_dir):
    out = {}
    for d in sorted(glob.glob(os.path.join(mpm_dir, "*"))):
        sj = glob.glob(os.path.join(d, "figs_taylor", "summary.json")) or glob.glob(os.path.join(d, "**", "summary.json"), recursive=True)
        if not sj:
            continue
        s = json.load(open(sj[0]))
        metas = glob.glob(os.path.join(d, "taylor", "sample_*", "meta.json"))
        adapter = "?"
        if metas:
            a = json.load(open(metas[0])).get("diagnostics", {}).get("adapter", {})
            adapter = f"isochoric={a.get('isochoric')} tol={a.get('degenerate_tol')}"
        out[os.path.basename(d)] = {"taylor": s.get("taylor", {}), "adapter": adapter}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--metrics_dir", default=None)
    ap.add_argument("--floor", default=None, help="JSON {mode: floor NRMSE %%} (Ogden fit, same evaluator)")
    ap.add_argument("--mpm_dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("--allow_legacy_synthetic", action="store_true",
                    help="report caches scored against treloar_data.LEGACY_SYNTHETIC_* "
                         "(refused by default; flagged in the report)")
    a = ap.parse_args()
    floor = json.load(open(a.floor)) if a.floor else None
    try:
        rows = collect(a.run, a.cache_dir, a.metrics_dir, a.allow_legacy_synthetic)
    except LegacySyntheticTruthError as e:
        raise SystemExit(f"audit_report: {e}")
    summary = summarise(rows, floor)
    mpm = load_mpm(a.mpm_dir) if a.mpm_dir and os.path.isdir(a.mpm_dir) else None
    md = render(summary, a.run, mpm, floor)
    open(a.out, "w").write(md)
    if a.json:
        json.dump({"run": a.run, "summary": summary, "mpm": mpm, "floor": floor}, open(a.json, "w"), indent=1, default=float)
    print(md)


if __name__ == "__main__":
    main()
