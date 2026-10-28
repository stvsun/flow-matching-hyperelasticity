"""
Post-process the rubber Taylor-bar + sphere-drop BVP ensembles: load every
`qoi.npz` from the per-sample output directory, aggregate, and produce
Bayesian posterior plots.

Wall / contact force:
  * Taylor bar: the driver's contact_force_N is a stress proxy that is
    identically zero in this geometry, and its qoi.npz has no peak. The wall
    force is computed here from the momentum the runs record
    (analyze_taylor_ensemble.one: per-step momentum_Ns, else the logged
    velocities), as the mean over windows of --taylor_force_window_us, for the
    full bar (x --taylor_symmetry_factor), its peak after --taylor_onset_us
    (summary key peak_wall_force_N).
  * Sphere drop: runs made after 2026-10 record the momentum wall force
    (contact_force_N at contact_force_t_s) and the centre-of-mass approach
    (d_max_m); earlier runs hold the legacy proxies under those keys. The
    summary counts the members of each kind (qoi_definition_counts) and
    gives the statistics of peak_contact_force_N and d_max_m per kind
    ("by_definition", with "mixed_definitions": true) when an ensemble mixes
    them; otherwise one set, with its "definition".

Usage:
  python plot_rubber_bvp_ensemble.py \
      --results_dir ../flow_hyperelastic_v2/artifacts/rubber_bvp_results \
      --out_dir     ../flow_hyperelastic_v2/artifacts/rubber_bvp_figs
"""
from __future__ import annotations
import os, sys, argparse, glob, json
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _load_qoi_dir(dirpath, exclude_ids=None):
    """Load every qoi.npz in subfolders of dirpath; skip exclude_ids.
    exclude_ids is an iterable of sample-number strings, e.g. {'018', '020'}."""
    out = []
    exclude_ids = set(exclude_ids or [])
    for p in sorted(glob.glob(os.path.join(dirpath, "sample_*"))):
        sid = os.path.basename(p).split("_", 1)[1]
        if sid in exclude_ids:
            continue
        qpath = os.path.join(p, "qoi.npz")
        mpath = os.path.join(p, "meta.json")
        if not os.path.isfile(qpath):
            continue
        d = dict(np.load(qpath, allow_pickle=True))
        if os.path.isfile(mpath):
            with open(mpath) as f:
                d["_meta"] = json.load(f)
        d["_sample"] = os.path.basename(p)
        d["_dir"] = p
        out.append(d)
    return out


def _sphere_definition(r):
    """'momentum_cm' for sphere runs that record the momentum wall force and
    the centre-of-mass approach (after 2026-10), else 'legacy_proxy'."""
    return "momentum_cm" if "d_max_legacy_m" in r else "legacy_proxy"


def add_taylor_wall_force(results, force_window_us=2.0, onset_us=5.0, symmetry_factor=4.0,
                          contact_frac=0.01):
    """Attach the full-bar wall force from the momentum history to every Taylor
    result (keys peak_wall_force_N, wall_force_t_s, wall_force_N), computed by
    analyze_taylor_ensemble.one; members it cannot evaluate get none. Returns
    the number of members with a wall force."""
    import analyze_taylor_ensemble as A
    ns = SimpleNamespace(v0=None, force_window_us=float(force_window_us), onset_us=float(onset_us),
                         symmetry_factor=float(symmetry_factor), contact_frac=float(contact_frac),
                         front_frac=0.01)
    n = 0
    for r in results:
        try:
            row, hist = A.one(r["_dir"], ns)
        except Exception as e:
            print(f"  [taylor] {r.get('_sample')}: no wall force ({type(e).__name__}: {e})")
            continue
        if row is None or hist is None or row.get("peak_F_full_N") is None:
            print(f"  [taylor] {r.get('_sample')}: no momentum record, no wall force")
            continue
        r["peak_wall_force_N"] = float(row["peak_F_full_N"])
        r["wall_force_t_s"] = np.asarray(hist["t_mid_s"])
        r["wall_force_N"] = np.asarray(hist["F_full_N"])
        n += 1
    return n


def _plot_qoi_distribution(results, qoi_key, ax, label, unit="", color="C0",
                            bins=15):
    vals = np.array([float(r[qoi_key]) for r in results if qoi_key in r])
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        ax.text(0.5, 0.5, f"no data for {qoi_key}",
                ha="center", va="center", transform=ax.transAxes)
        return
    ax.hist(finite, bins=bins, alpha=0.6, color=color, edgecolor="white")
    ax.axvline(finite.mean(), color="k", ls="--", lw=1,
                label=f"mean={finite.mean():.3g}")
    ax.axvline(np.median(finite), color="r", ls=":", lw=1,
                label=f"median={np.median(finite):.3g}")
    ax.set_xlabel(f"{label} [{unit}]" if unit else label)
    ax.set_ylabel("count")
    ax.legend(fontsize=8)


def _plot_time_history_band(results, tkey, ykey, ax, title, ylabel, color="C0"):
    """tkey: the time key, or a tuple of keys of which each result uses the
    first it has (e.g. a history on its own time base, else times_s)."""
    tkeys = (tkey,) if isinstance(tkey, str) else tuple(tkey)
    ts = []; ys = []
    for r in results:
        tk = next((k for k in tkeys if k in r), None)
        if tk is None or ykey not in r:
            continue
        t, y = np.asarray(r[tk]), np.asarray(r[ykey])
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
            continue
        ts.append(t); ys.append(y)
    if not ts:
        ax.text(0.5, 0.5, f"no data for {ykey}",
                ha="center", va="center", transform=ax.transAxes)
        return
    T = ts[0]
    Ys = np.array([np.interp(T, t, y) for t, y in zip(ts, ys)])
    mean = Ys.mean(axis=0)
    lo, hi = np.percentile(Ys, [5, 95], axis=0)
    ax.fill_between(T*1e3, lo, hi, alpha=0.25, color=color,
                     label="5-95% band")
    ax.plot(T*1e3, mean, color=color, lw=1.5, label="mean")
    ax.set_xlabel("t (ms)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)


def plot_taylor_bar(results, out_path):
    """Wall force panels from add_taylor_wall_force (the driver's
    contact_force_N proxy is identically zero and is not plotted)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    _plot_qoi_distribution(results, "peak_wall_force_N", axes[0, 0],
                            "Peak wall force (momentum, full bar)", "N", color="C0")
    _plot_qoi_distribution(results, "d_max_m", axes[0, 1],
                            "Peak penetration depth", "m", color="C1")
    _plot_qoi_distribution(results, "coeff_restitution", axes[0, 2],
                            "Coefficient of restitution", "", color="C2")
    _plot_time_history_band(results, "wall_force_t_s", "wall_force_N", axes[1, 0],
                             "Wall force F(t) (momentum, full bar)", "F (N)", "C0")
    _plot_time_history_band(results, "times_s", "sig_max_Pa", axes[1, 1],
                             "Max principal stress |σ|(t)", "|σ_max| (Pa)", "C3")
    _plot_time_history_band(results, "times_s", "KE_J", axes[1, 2],
                             "Kinetic energy KE(t)", "KE (J)", "C4")

    fig.suptitle(f"Rubber Taylor bar — Bayesian posterior over W(λ1,λ3) ensemble "
                 f"(N={len(results)})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out_path}")


def plot_sphere_drop(results, out_path):
    kinds = sorted({_sphere_definition(r) for r in results})
    if "legacy_proxy" in kinds:
        print("  [sphere] " + ("all" if kinds == ["legacy_proxy"] else "some") + " members are runs made "
              "before 2026-10: their d_max_m / contact force are the legacy proxies (R - min y_p; "
              "|mean sigma_yy| x cap area), not the centre-of-mass approach / momentum wall force")
    tag = {"momentum_cm": "", "legacy_proxy": " (legacy proxy)"}.get(kinds[0], "") if len(kinds) == 1 \
        else " (mixed definitions)"
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    _plot_qoi_distribution(results, "peak_contact_force_N", axes[0, 0],
                            "Peak contact force" + tag, "N", color="C0")
    _plot_qoi_distribution(results, "d_max_m", axes[0, 1],
                            "Peak compression depth" + tag, "m", color="C1")
    _plot_qoi_distribution(results, "coeff_restitution", axes[0, 2],
                            "Coefficient of restitution", "", color="C2")
    _plot_qoi_distribution(results, "contact_duration_s", axes[1, 0],
                            "Contact duration" + tag, "s", color="C3")
    _plot_time_history_band(results, ("contact_force_t_s", "times_s"), "contact_force_N", axes[1, 1],
                             "Contact force F(t)" + tag, "F (N)", "C0")
    _plot_time_history_band(results, "times_s", "sig_max_Pa", axes[1, 2],
                             "Max principal stress |σ|(t)", "|σ_max| (Pa)", "C3")

    fig.suptitle(f"Rubber sphere drop — Bayesian posterior over W(λ1,λ3) ensemble "
                 f"(N={len(results)})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out_path}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--exclude_taylor", default="",
                    help="Comma-separated Taylor-bar sample IDs to skip (e.g. 018).")
    p.add_argument("--exclude_sphere", default="",
                    help="Comma-separated sphere-drop sample IDs to skip.")
    p.add_argument("--taylor_force_window_us", type=float, default=2.0,
                    help="Taylor wall force: averaging window of the momentum force (us; as "
                         "analyze_taylor_ensemble.py)")
    p.add_argument("--taylor_onset_us", type=float, default=5.0,
                    help="Taylor wall force: grid-contact onset excluded from the peak (us)")
    p.add_argument("--taylor_symmetry_factor", type=float, default=4.0,
                    help="Taylor wall force: full-bar / simulated-model factor (4: quarter model)")
    args = p.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    ex_t = [s.strip() for s in args.exclude_taylor.split(",") if s.strip()]
    ex_s = [s.strip() for s in args.exclude_sphere.split(",") if s.strip()]
    taylor_results = _load_qoi_dir(os.path.join(args.results_dir, "taylor"), exclude_ids=ex_t)
    sphere_results = _load_qoi_dir(os.path.join(args.results_dir, "sphere"), exclude_ids=ex_s)

    print(f"Loaded {len(taylor_results)} Taylor bar, "
          f"{len(sphere_results)} sphere drop samples")
    n_wf = add_taylor_wall_force(taylor_results, args.taylor_force_window_us, args.taylor_onset_us,
                                 args.taylor_symmetry_factor) if taylor_results else 0
    if taylor_results:
        print(f"Taylor wall force from the momentum history: {n_wf}/{len(taylor_results)} members")

    if taylor_results:
        plot_taylor_bar(taylor_results,
                         os.path.join(args.out_dir, "rubber_taylor_posterior.png"))
    if sphere_results:
        plot_sphere_drop(sphere_results,
                          os.path.join(args.out_dir, "rubber_sphere_posterior.png"))

    # Combined summary table
    summary = {"taylor": {}, "sphere": {}}
    rng = np.random.default_rng(0)

    def _meta_val(r, path):
        d = r.get("_meta", {})
        for key in path:
            if not isinstance(d, dict) or key not in d:
                return float("nan")
            d = d[key]
        return float(d) if np.isscalar(d) else float("nan")

    extra_keys = {
        "peak_sigma_max_Pa": lambda r: _meta_val(r, ("peak_sigma_max_Pa",)),
        "hull_outside_fraction": lambda r: _meta_val(r, ("diagnostics", "hull_stats", "outside_fraction")),
        "energy_residual_max": lambda r: _meta_val(r, ("diagnostics", "energy_residual_max")),
        "dev_dilatation_max_over_mu": lambda r: _meta_val(r, ("diagnostics", "deviatoric_check_at_peak", "dev_dilatation_max_over_mu")),
        "inplane_anisotropy_max_over_mu": lambda r: _meta_val(r, ("diagnostics", "deviatoric_check_at_peak", "inplane_anisotropy_max_over_mu")),
        "mu0_Pa": lambda r: _meta_val(r, ("material", "mu0_Pa")),
        "K_over_mu0": lambda r: _meta_val(r, ("material", "K_over_mu0")),
        "energy_outside_fraction_max": lambda r: _meta_val(r, ("diagnostics", "energy_outside_fraction_max")),
        "small_strain_min_over_mu0": lambda r: _meta_val(r, ("material", "small_strain", "min_over_mu0")),
    }

    def _stats(rs, k):
        if k in extra_keys:
            vals = np.array([extra_keys[k](r) for r in rs])
        else:
            vals = np.array([float(r[k]) for r in rs if k in r])
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            return None
        boots = np.array([rng.choice(vals, size=vals.size, replace=True).mean() for _ in range(2000)]) if vals.size > 1 else vals
        return {
            "mean": float(vals.mean()),
            "std":  float(vals.std()),
            "5th":  float(np.percentile(vals, 5)),
            "95th": float(np.percentile(vals, 95)),
            "ci95_mean": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n":    int(vals.size),
        }

    force_key = {"taylor": "peak_wall_force_N", "sphere": "peak_contact_force_N"}
    # sphere QoIs whose definition changed in 2026-10 (_sphere_definition): the
    # legacy proxies differ from the momentum / centre-of-mass values by up to
    # about 10x, so the members of the two kinds are never pooled
    sphere_kinds = [_sphere_definition(r) for r in sphere_results]
    by_definition = {"sphere": ("peak_contact_force_N", "d_max_m")}
    for name, rs in [("taylor", taylor_results), ("sphere", sphere_results)]:
        for k in (force_key[name], "d_max_m", "coeff_restitution", *extra_keys):
            kinds = sorted(set(sphere_kinds)) if k in by_definition.get(name, ()) else []
            if len(kinds) > 1:
                groups = {kd: _stats([r for r, rk in zip(rs, sphere_kinds) if rk == kd], k) for kd in kinds}
                summary[name][k] = {"mixed_definitions": True,
                                    "by_definition": {kd: st for kd, st in groups.items() if st}}
                continue
            st = _stats(rs, k)
            if st and kinds:
                st.update(definition=kinds[0], mixed_definitions=False)
            if st:
                summary[name][k] = st
    # Material settings actually used by the runs (meta.json "material"; absent
    # in runs made before 2026-09-25, which read the mesh mu0 numeral as Pa).
    # More than one value per key means the ensemble mixes settings.
    for name, rs in [("taylor", taylor_results), ("sphere", sphere_results)]:
        settings = {}
        for key in ("mu0_units_source", "coords", "blend", "out_of_hull"):
            vals = sorted({str(r.get("_meta", {}).get("material", {}).get(key, "unrecorded")) for r in rs})
            settings[key] = vals
        # members whose surface is not stable at rest (loader small-strain check)
        st = [str(((r.get("_meta", {}).get("material", {}) or {}).get("small_strain") or {}).get("status",
                                                                                              "unrecorded"))
              for r in rs]
        settings["small_strain_status_counts"] = {k: st.count(k) for k in sorted(set(st))}
        summary[name]["material_settings"] = settings
    summary["taylor"]["definitions"] = {
        "peak_wall_force_N": (f"full-bar wall force (x {args.taylor_symmetry_factor:g}) from the momentum "
                              f"history, mean over {args.taylor_force_window_us:g} us windows, peak after "
                              f"{args.taylor_onset_us:g} us (analyze_taylor_ensemble.one)")}
    summary["sphere"]["qoi_definition_counts"] = {k: sphere_kinds.count(k) for k in sorted(set(sphere_kinds))}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary: {os.path.join(args.out_dir, 'summary.json')}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
