"""Post-hoc analysis of an experiment_v2.py run: split-conformal calibration and plots.

Split conformal (prototype /raid/ws2414/scratch_claude_20260925/quantify_M10/
conformal_check.py). For every (checkpoint, sampler, corrector, evaluator,
mode) the nonconformity score of a scored point is

    r = |y - mean| / h,   h = half-width of the central member interval
                              (q05..q95 for 90 %, q25..q75 for 50 %),

q_hat is the ceil((n + 1) level)-th smallest r over the points of the FIT
suite (default V, the validation laws), and the calibrated interval
mean +/- q_hat h is applied unchanged to the APPLY suites (default S1 and T;
S0 for reference). The fit suite is never a test result; T and S1 are
out-of-sample for q_hat. Reported per suite, all widths in % of the fixed range:

  empirical_coverage / _width_pct    the central member interval [q05, q95]
                                     ([q25, q75] at 50 %), i.e. experiment_v2's
                                     cov90 / width90_pct pooled over points;
  raw_sym_coverage / _width_pct      the symmetric interval mean +/- h
                                     (q_hat = 1), the uncalibrated counterpart of
                                     the conformal interval (prototype
                                     conformal_check.py); differs from the
                                     empirical one for skewed ensembles;
  conformal_coverage / _width_pct    mean +/- q_hat h.

(The first version called the symmetric columns raw_coverage / raw_width_pct.)

Plots (matplotlib, Agg): primary-evaluator NRMSE per cell and suite, forest
plots of the paired NRMSE deltas with their bootstrap CIs, raw vs conformal
coverage, and Treloar predictions (pooled over folds) of the reference and
the best flow cell next to the baselines.

Usage (CPU only):
    python analyze_experiment_v2.py --run-dir ROOT [--fit-suite V] [--apply-suites S1,T,S0]
Writes conformal.json, conformal.csv, analysis.md and plots/*.png into ROOT.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiment_compare import atomic_json, write_csv

MODES = ("uniaxial", "pure_shear", "equibiaxial")
LEVELS = {0.9: ("q05", "q95"), 0.5: ("q25", "q75")}


def load_points(run_dir):
    with np.load(str(Path(run_dir) / "points.npz"), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def conformal_quantile(scores, level):
    """ceil((n + 1) level)-th smallest score (the finite-sample split-conformal
    quantile); +inf when n is too small for the requested level."""
    r = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(r)
    k = int(np.ceil((n + 1) * level))
    if n == 0 or k > n:
        return float("inf")
    return float(r[k - 1])


def _half_width(points, sel, level):
    lo, hi = LEVELS[level]
    return np.maximum((points[hi][sel] - points[lo][sel]) / 2.0, 1e-12)


def _coverage_width(points, sel, level, q):
    """Coverage and mean width (% of range) of the symmetric interval mean +/- q h."""
    half = _half_width(points, sel, level)
    mean, y, rng = points["mean"][sel], points["truth"][sel], points["range"][sel]
    inside = np.abs(y - mean) <= q * half
    return float(np.mean(inside)), float(np.mean(100.0 * 2.0 * q * half / rng))


def _empirical_coverage_width(points, sel, level):
    """Coverage and mean width (% of range) of the central member interval
    [q_lo, q_hi] (experiment_v2.ensemble_metrics cov / width definition)."""
    lo_key, hi_key = LEVELS[level]
    lo, hi, y, rng = points[lo_key][sel], points[hi_key][sel], points["truth"][sel], points["range"][sel]
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(100.0 * (hi - lo) / rng))


def conformal_table(points, fit_suite="V", apply_suites=("S1", "T", "S0"), levels=(0.9, 0.5)):
    """Rows of raw / calibrated coverage and width for every flow cell."""
    flow = (points["kind"] == "flow") & points["valid"]
    keys = sorted({(c, s, r, e, m) for c, s, r, e, m in zip(points["checkpoint"][flow], points["sampler"][flow],
                                                            points["corrector"][flow], points["evaluator"][flow],
                                                            points["mode"][flow])})
    rows = []
    for ckpt, sampler, corrector, ev, mode in keys:
        cell = (flow & (points["checkpoint"] == ckpt) & (points["sampler"] == sampler)
                & (points["corrector"] == corrector) & (points["evaluator"] == ev) & (points["mode"] == mode))
        fit = cell & (points["suite"] == fit_suite)
        for level in levels:
            if fit.any():
                r = np.abs(points["truth"][fit] - points["mean"][fit]) / _half_width(points, fit, level)
                q = conformal_quantile(r, level)
            else:
                q = None
            for suite in apply_suites:
                sel = cell & (points["suite"] == suite)
                if not sel.any():
                    continue
                raw_cov, raw_w = _coverage_width(points, sel, level, 1.0)
                emp_cov, emp_w = _empirical_coverage_width(points, sel, level)
                row = {"checkpoint": ckpt, "sampler": sampler, "corrector": corrector, "evaluator": ev,
                       "mode": mode, "level": level, "fit_suite": fit_suite, "n_fit": int(fit.sum()),
                       "q_hat": q, "suite": suite, "n_points": int(sel.sum()),
                       "empirical_coverage": emp_cov, "empirical_width_pct": emp_w,
                       "raw_sym_coverage": raw_cov, "raw_sym_width_pct": raw_w,
                       "conformal_coverage": None, "conformal_width_pct": None}
                if q is not None and np.isfinite(q):
                    row["conformal_coverage"], row["conformal_width_pct"] = _coverage_width(points, sel, level, q)
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _label(row):
    if row["sampler"] == "baseline":
        return "baseline\n" + row["corrector"]
    if row["sampler"] == "exact":
        return "exact\nsurface"
    return "%s\n%s/%s" % (row["checkpoint"], row["sampler"], row["corrector"])


def plot_nrmse(results, out_dir, evaluator="mesh_log"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    for suite in ("T", "S0", "S1", "V"):
        rows = [r for r in results["aggregate"] if r["suite"] == suite and r["evaluator"] == evaluator]
        if not rows:
            continue
        cells = sorted({(r["checkpoint"], r["sampler"], r["corrector"]) for r in rows},
                       key=lambda c: (c[1] in ("baseline", "exact"), c))
        fig, ax = plt.subplots(figsize=(max(6.0, 0.9 * len(cells) + 2), 3.8), constrained_layout=True)
        width = 0.8 / 3
        for j, mode in enumerate(MODES):
            vals = []
            for cell in cells:
                match = [r["nrmse"] for r in rows if (r["checkpoint"], r["sampler"], r["corrector"]) == cell
                         and r["mode"] == mode]
                vals.append(np.nan if not match or match[0] is None else match[0])
            ax.bar(np.arange(len(cells)) + (j - 1) * width, vals, width, label=mode.replace("_", " "))
        ax.set_xticks(np.arange(len(cells)))
        ax.set_xticklabels([_label({"checkpoint": c[0], "sampler": c[1], "corrector": c[2]}) for c in cells],
                           fontsize=7)
        ax.set_ylabel("NRMSE (% of range)")
        ax.set_title("%s: ensemble-mean NRMSE (%s evaluator)" % (suite, evaluator))
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        path = out_dir / ("nrmse_%s.png" % suite)
        fig.savefig(str(path), dpi=160)
        plt.close(fig)
        files.append(path)
    return files


def plot_effects(results, out_dir, evaluator="mesh_log", metric="nrmse"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    for suite in ("T", "S0", "S1", "V"):
        rows = [e for e in results["effects"] if e["suite"] == suite and e["evaluator"] == evaluator
                and e["metric"] == metric and e.get("delta") is not None]
        if not rows:
            continue
        pairs = sorted({((e["checkpoint"], e["sampler"], e["corrector"]),
                         (e["ref_checkpoint"], e["ref_sampler"], e["ref_corrector"])) for e in rows})
        fig, axes = plt.subplots(1, 3, figsize=(12, 0.35 * len(pairs) + 1.6), sharey=True,
                                 constrained_layout=True)
        for ax, mode in zip(axes, MODES):
            for i, (cand, ref) in enumerate(pairs):
                e = next((x for x in rows if x["mode"] == mode
                          and (x["checkpoint"], x["sampler"], x["corrector"]) == cand
                          and (x["ref_checkpoint"], x["ref_sampler"], x["ref_corrector"]) == ref), None)
                if e is None:
                    continue
                if e.get("ci_low") is None:     # too few resampling units: delta only, hollow marker
                    ax.plot(e["delta"], i, "o", ms=3, mfc="none", color="#7a7a7a")
                    continue
                ax.errorbar(e["delta"], i, xerr=[[e["delta"] - e["ci_low"]], [e["ci_high"] - e["delta"]]],
                            fmt="o", ms=3, color="#245d87" if e["excludes_zero"] else "#9bb9d5")
            ax.axvline(0.0, color="k", lw=0.6)
            ax.set_title(mode.replace("_", " "))
            ax.set_xlabel("delta %s (pp)" % metric)
        axes[0].set_yticks(np.arange(len(pairs)))
        axes[0].set_yticklabels(["%s vs %s" % (" ".join(c).replace("- ", ""), " ".join(r).replace("- ", ""))
                                 for c, r in pairs], fontsize=6)
        fig.suptitle("%s: paired deltas with 95 %% bootstrap CIs (%s)" % (suite, evaluator))
        path = out_dir / ("effects_%s.png" % suite)
        fig.savefig(str(path), dpi=160)
        plt.close(fig)
        files.append(path)
    return files


def plot_calibration(rows, out_dir, level=0.9):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = [r for r in rows if r["level"] == level and r["evaluator"] == "mesh_log"]
    if not sel:
        return []
    suites = sorted({r["suite"] for r in sel})
    fig, axes = plt.subplots(1, len(suites), figsize=(4.2 * len(suites), 3.6), squeeze=False,
                             constrained_layout=True)
    for ax, suite in zip(axes[0], suites):
        rs = [r for r in sel if r["suite"] == suite]
        labels = ["%s %s/%s %s" % (r["checkpoint"], r["sampler"], r["corrector"], r["mode"][:2]) for r in rs]
        x = np.arange(len(rs))
        ax.plot(x, [r["empirical_coverage"] for r in rs], "o", label="empirical interval")
        ax.plot(x, [r["raw_sym_coverage"] for r in rs], "^", ms=4, label="mean +/- h (raw symmetric)")
        ax.plot(x, [np.nan if r["conformal_coverage"] is None else r["conformal_coverage"] for r in rs],
                "s", label="mean +/- q_hat h (conformal, fit %s)" % rs[0]["fit_suite"])
        ax.axhline(level, color="k", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=90, fontsize=5)
        ax.set_ylim(0, 1.02)
        ax.set_title("%s: %d %% interval coverage" % (suite, int(100 * level)))
        ax.legend(fontsize=7)
    path = out_dir / "calibration.png"
    fig.savefig(str(path), dpi=160)
    plt.close(fig)
    return [path]


def plot_treloar(points, results, out_dir, evaluator="mesh_log"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = (points["suite"] == "T") & (points["evaluator"] == evaluator)
    if not T.any():
        return []
    agg = [r for r in results["aggregate"] if r["suite"] == "T" and r["evaluator"] == evaluator
           and r["kind"] == "flow" and r["nrmse"] is not None]
    if not agg:
        return []
    ref_ckpt = results["config"]["checkpoints"][0][0]
    by_cell = {}
    for r in agg:
        by_cell.setdefault((r["checkpoint"], r["sampler"], r["corrector"]), []).append(r["nrmse"])
    best = min(by_cell, key=lambda c: np.mean(by_cell[c]) if len(by_cell[c]) == 3 else np.inf)
    cells = [(ref_ckpt, "base", "none"), best] if best != (ref_ckpt, "base", "none") else [best]
    seed = int(results["config"]["seeds"]["T"][0])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, mode in zip(axes, MODES):
        m = T & (points["mode"] == mode)
        first = True
        for cell in cells:
            sel = (m & (points["checkpoint"] == cell[0]) & (points["sampler"] == cell[1])
                   & (points["corrector"] == cell[2]) & (points["seed"] == seed))
            if not sel.any():
                continue
            o = np.argsort(points["stretch"][sel])
            x = points["stretch"][sel][o]
            line, = ax.plot(x, points["mean"][sel][o], "-", lw=1, label="%s %s/%s" % cell)
            ax.fill_between(x, points["q05"][sel][o], points["q95"][sel][o], alpha=0.15, color=line.get_color())
            if first:
                ax.plot(x, points["truth"][sel][o], "kx", ms=5, label="Treloar (scored)")
                first = False
        for kind in ("ogden6", "nh"):
            sel = m & (points["sampler"] == "baseline") & (points["corrector"] == kind)
            if sel.any():
                o = np.argsort(points["stretch"][sel])
                ax.plot(points["stretch"][sel][o], points["mean"][sel][o], "--", lw=0.8, label="baseline " + kind)
        ax.set_title(mode.replace("_", " ") + " (pooled folds, seed %d)" % seed)
        ax.set_xlabel("stretch")
        ax.set_ylabel("nominal stress (MPa)")
        ax.legend(fontsize=6)
    path = out_dir / "treloar_predictions.png"
    fig.savefig(str(path), dpi=160)
    plt.close(fig)
    return [path]


def write_analysis(path, rows, fit_suite, results=None):
    results = results or {}
    status = "complete" if results.get("complete") else "PARTIAL report (see summary.md): calibration covers only the records present"
    if results.get("smoke_only"):
        status += "; SMOKE RUN, software check only"
    lines = ["# Split-conformal calibration", "", "Source report: %s." % status, "",
             "q_hat fitted on %s (hyper-parameter / calibration suite, never a test result) and applied "
             "unchanged to the other suites. r = |y - mean| / h with h = half-width of the central member "
             "interval (q05..q95 at 90 %%, q25..q75 at 50 %%). Three intervals per row: 'empirical' = the "
             "central member interval [q05, q95] itself (= cov90 / width90 of summary.md); 'raw sym.' = "
             "mean +/- h, the uncalibrated symmetric interval the conformal step rescales (differs from the "
             "empirical one when the ensemble is skewed); 'conformal' = mean +/- q_hat h. Widths are in %% of "
             "the fixed per-case range. Primary (mesh_log) evaluator." % fit_suite, "",
             "| Suite | Cell | Mode | Level | n fit | q_hat | empirical cov | raw sym. cov | conformal cov | "
             "empirical width % | raw sym. width % | conformal width % |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v, s="%.3f": "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else s % v
    for r in rows:
        if r["evaluator"] != "mesh_log":
            continue
        lines.append("| %s | %s %s/%s | %s | %.2f | %d | %s | %s | %s | %s | %s | %s | %s |" % (
            r["suite"], r["checkpoint"], r["sampler"], r["corrector"], r["mode"], r["level"], r["n_fit"],
            fmt(r["q_hat"], "%.2f"), fmt(r["empirical_coverage"]), fmt(r["raw_sym_coverage"]),
            fmt(r["conformal_coverage"]), fmt(r["empirical_width_pct"], "%.2f"),
            fmt(r["raw_sym_width_pct"], "%.2f"), fmt(r["conformal_width_pct"], "%.2f")))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(run_dir, fit_suite="V", apply_suites=("S1", "T", "S0"), plots=True):
    run_dir = Path(run_dir)
    points = load_points(run_dir)
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    rows = conformal_table(points, fit_suite, apply_suites)
    atomic_json(run_dir / "conformal.json", {"fit_suite": fit_suite, "apply_suites": list(apply_suites),
                                             "smoke_only": results.get("smoke_only"),
                                             "complete": results.get("complete"), "rows": rows})
    write_csv(run_dir / "conformal.csv", rows)
    write_analysis(run_dir / "analysis.md", rows, fit_suite, results)
    files = []
    if plots:
        out = run_dir / "plots"
        out.mkdir(exist_ok=True)
        files += plot_nrmse(results, out)
        files += plot_effects(results, out)
        files += plot_calibration(rows, out)
        files += plot_treloar(points, results, out)
    return rows, files


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="experiment_v2 output directory (or its smoke/)")
    p.add_argument("--fit-suite", default="V")
    p.add_argument("--apply-suites", default="S1,T,S0")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    rows, files = analyze(args.run_dir, args.fit_suite, tuple(s for s in args.apply_suites.split(",") if s),
                          plots=not args.no_plots)
    print("%d conformal rows; plots: %s" % (len(rows), ", ".join(str(f) for f in files)))


if __name__ == "__main__":
    main()
