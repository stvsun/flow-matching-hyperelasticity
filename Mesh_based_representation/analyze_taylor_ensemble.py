"""
analyze_taylor_ensemble.py
==========================
Summarise refined Taylor-bar runs (mpm_rubber_taylor_bar.py output
directories: qoi.npz + meta.json) per configuration: the quantities of
interest of each run, and mean / std / CV / min / max over the members of
each set. Supersedes experiments/20260925_fixes_and_retraining/scripts/
analyze_taylor.py (whose keys it keeps) and adds what that script could not:

* the wall (contact) force and the deceleration from the momentum history.
  The solver's contact_force_N is a stress proxy restricted to particles
  within 0.1 % of the bar length of the wall, which no particle reaches, so it
  is identically zero. The internal forces of the MPM solver cancel, so the
  change of the total particle momentum over an interval is the impulse of the
  boundary conditions; in y that is the wall reaction (the symmetry planes act
  in x and z). The force is the mean over windows of ``--force_window_us``
  (default 2 us), for the quarter model and, times ``--symmetry_factor``
  (default 4), for the full bar. Its peak is taken after ``--onset_us``
  (default 5 us): the wall nodes are clamped from the first step, and the
  momentum of the front layer is removed impulsively over the first window
  (57.6 N full bar over 0-2 us on G1 scratch member 000, against a later
  maximum of 18 N); that impulse and the peak including it are recorded
  separately. Momentum source: the per-step record of
  runs made after 2026-09-27 (qoi.npz momentum_Ns), else the logged particle
  velocities (vel_history, with the exact initial state P(0) = -M v0);
* the deceleration of the bar's centre of mass, a_cm = F / M;
* the centre-of-mass velocity ratio at the end of the window, and contact
  events when the window is long enough for the force to vanish (rebound);
* the arrival time of the elastic front at the rear face (the rear-face mean
  velocity departs from -v0 by more than ``--front_frac``), with the
  dilatational estimate L0 / c0;
* optional comparison of each set's means with reference runs (--ref
  name=dir, e.g. the analytic neo-Hookean control): relative difference per
  quantity and its maximum;
* placeholder values of the manuscript (tokens TB_*) for ``--primary``.

Definitions of the driver's scalars (mpm_rubber_taylor_bar.compute_qoi), kept
under their historical keys: ``d_max_um`` is minus the smallest height of a
particle centre above the wall over the window, -min_t min_p y_p (the centres
of the first layer start at y = h/4, 125 um for h = 0.5 mm), not a displacement
of the impact face; ``v_ratio`` (the driver's coeff_restitution) is the ratio of
the particle-mean axial velocity at the end of the window to its value at the
first logged state (t = dt * num_steps / n_log, 1 us for the batch-2 settings),
not a front velocity and not relative to v0. The centre-of-mass velocity
relative to v0 is ``v_cm_ratio``.

Particle mass: meta.json particle_mass_kg (runs after 2026-09-27), else
KE_J / (0.5 sum v^2) of the logged state (the driver's KE uses the scalar
particle mass). v0: meta.json v0_mps, else the rear-face speed of the first
logged state (the front has not reached the rear yet), unless --v0 is given.

Usage:
  python Mesh_based_representation/analyze_taylor_ensemble.py --root <R>/mpm \
      [--sets T_G1_scratch_s2026,T_NH] [--glob 'T*_*'] [--primary T_G1_scratch_s2026] \
      [--ref nh_analytic=<dir> --ref nh_mesh=<dir>] --out <R>/mpm/taylor_summary_v2.json \
      [--histories <R>/mpm/taylor_force_histories.npz]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mpm_run_instrumentation import interval_force, windowed_force, contact_events, write_json  # noqa: E402

# quantities summarised over members (key: (label, scale, unit))
QOI = {
    "peak_sig_Pa": ("peak |sigma|", 1e-6, "MPa"),
    "peak_sig_diff_Pa": ("peak sigma1-sigma3 (per particle)", 1e-6, "MPa"),
    "d_max_um": ("d_max = -min y_p (over t, p)", 1.0, "um"),
    "v_ratio": ("mean-velocity ratio end/first log", 1.0, ""),
    "v_cm_ratio": ("centre-of-mass velocity ratio", 1.0, ""),
    "J_min": ("J_min", 1.0, ""),
    "energy_residual_max": ("energy residual", 1.0, ""),
    "peak_F_full_N": ("peak wall force, full bar", 1.0, "N"),
    "peak_decel_cm_mps2": ("peak centre-of-mass deceleration", 1e-5, "1e5 m/s^2"),
    "impulse_full_Ns": ("wall impulse, full bar", 1e3, "mN s"),
    "t_front_rear_s": ("front arrival at the rear face", 1e3, "ms"),
    "G1e3": ("G/mu0 at 1e-3", 1.0, ""),
    "outside_frac": ("out-of-hull fraction", 1.0, ""),
}
# quantities of the published comparison table (spread and NH difference)
TABLE_QOI = ("peak_sig_Pa", "peak_sig_diff_Pa", "d_max_um", "v_ratio", "J_min", "energy_residual_max")
# quantities whose member CV range is reported as the ensemble spread (TB_SPREAD)
SPREAD_QOI = ("peak_sig_Pa", "peak_sig_diff_Pa", "d_max_um")


def _load_meta(run_dir):
    m = os.path.join(run_dir, "meta.json")
    return json.load(open(m)) if os.path.exists(m) else {}


def momentum_history(d, meta, v0=None):
    """(t, P_y quarter model, particle mass, v0, source)."""
    vel = d["vel_history"] if "vel_history" in d.files else None
    n = int(vel.shape[1]) if vel is not None else int(meta.get("n_particles", 0))
    m_p = meta.get("particle_mass_kg")
    if m_p is None and vel is not None and "KE_J" in d.files:
        ss = np.sum(vel.astype(np.float64) ** 2, axis=(1, 2))
        k = int(np.argmax(ss))
        m_p = float(d["KE_J"][k] / (0.5 * ss[k]))
    if v0 is None:
        v0 = meta.get("v0_mps")
    if v0 is None and vel is not None and "pos_history" in d.files:
        y0 = d["pos_history"][0, :, 1]
        rear = y0 > y0.max() - 0.005 * (np.ptp(y0) + 1e-12)
        v0 = float(-np.median(vel[0, rear, 1]))
    if "momentum_Ns" in d.files and "momentum_t_s" in d.files:
        return (np.asarray(d["momentum_t_s"], np.float64), np.asarray(d["momentum_Ns"], np.float64)[:, 1],
                m_p, v0, "per_step")
    if vel is None or m_p is None or v0 is None:
        return None, None, m_p, v0, None
    t = np.concatenate([[0.0], np.asarray(d["times_s"], np.float64)])
    P = np.concatenate([[-n * m_p * v0], m_p * vel[:, :, 1].astype(np.float64).sum(axis=1)])
    return t, P, m_p, v0, "vel_history"


def one(run_dir, args):
    q = os.path.join(run_dir, "qoi.npz")
    if not os.path.exists(q):
        return None, None
    d = np.load(q)
    meta = _load_meta(run_dir)
    r = {"peak_F_proxy_N": float(np.max(d["contact_force_N"])) if "contact_force_N" in d.files else None,
         "peak_sig_Pa": float(np.max(d["sig_max_Pa"])),
         "peak_sig_diff_Pa": float(np.max(d["sig_diff_max_Pa"])) if "sig_diff_max_Pa" in d.files else np.nan,
         "d_max_um": float(d["d_max_m"]) * 1e6 if "d_max_m" in d.files else np.nan,
         "v_ratio": float(d["coeff_restitution"]) if "coeff_restitution" in d.files else np.nan,
         "t_end_s": float(d["times_s"][-1]) if "times_s" in d.files else None}
    if "F_history" in d.files:
        F = d["F_history"].astype(np.float64)
        r["J_min"] = float(np.linalg.det(F.reshape(-1, 3, 3)).min())
    dg = meta.get("diagnostics", {})
    r["energy_residual_max"] = dg.get("energy_residual_max", np.nan)
    hs = dg.get("hull_stats") or {}
    r["outside_frac"] = float(hs.get("outside_fraction", np.nan)) if hs else np.nan
    mat = meta.get("material") or {}
    r["mu0_Pa"] = mat.get("mu0_Pa")
    r["K_over_mu0"] = mat.get("K_over_mu0")
    ss = mat.get("small_strain") or {}
    r["small_strain"] = ss.get("status") if isinstance(ss, dict) else None
    r["G1e3"] = (ss.get("shear_secant_over_mu0") or [np.nan])[0] if isinstance(ss, dict) else np.nan

    # --- wall force and deceleration from the momentum history ---
    t, P, m_p, v0, src = momentum_history(d, meta, args.v0)
    hist = None
    if t is not None:
        n = int(d["vel_history"].shape[1]) if "vel_history" in d.files else int(meta["n_particles"])
        M = n * m_p
        tw, Fw = windowed_force(t, P, args.force_window_us * 1e-6)
        if Fw.size == 0:
            # run shorter than one force window: no wall-force QoIs
            r["force_qoi_skipped"] = (f"momentum history spans {t[-1] - t[0]:.3g} s, shorter than the "
                                      f"{args.force_window_us} us force window")
            t = None
    if t is not None:
        # grid-contact onset: the front layer's wall nodes are clamped from the
        # first step, which removes momentum impulsively; the peak is taken after it
        onset = args.onset_us * 1e-6
        post = tw >= onset
        k = int(np.argmax(np.where(post, Fw, -np.inf))) if post.any() else int(np.argmax(Fw))
        k_on = int(np.searchsorted(t, onset))
        v_cm = P / M
        ev = contact_events(tw, np.where(post, Fw, 0.0), frac=args.contact_frac, v_cm=v_cm, t_v=t, v0=v0)
        sf = float(args.symmetry_factor)
        r.update({"momentum_source": src, "particle_mass_kg": m_p, "v0_mps": v0, "mass_quarter_kg": M,
                  "peak_F_quarter_N": float(Fw[k]), "peak_F_full_N": sf * float(Fw[k]),
                  "t_peak_F_s": float(tw[k]), "impulse_full_Ns": sf * float(P[-1] - P[0]),
                  "onset_s": onset, "peak_F_full_incl_onset_N": sf * float(Fw.max()),
                  "onset_impulse_over_Mv0": float(abs(P[min(k_on, P.size - 1)] - P[0]) / (M * abs(v0))) if v0 else None,
                  "peak_decel_cm_mps2": float(Fw[k] / M),
                  "v_cm_ratio": float(abs(v_cm[-1]) / abs(v0)) if v0 else np.nan,
                  "v_cm_end_mps": float(v_cm[-1]),
                  "contact": {k2: (sf * v if k2 == "peak_N" and v is not None else v) for k2, v in ev.items()},
                  "force_window_s": args.force_window_us * 1e-6, "symmetry_factor": sf})
        hist = {"t_mid_s": tw, "F_full_N": sf * Fw}
    # --- elastic front at the rear face ---
    if "vel_history" in d.files and "pos_history" in d.files and r.get("v0_mps"):
        y0 = d["pos_history"][0, :, 1]
        L = np.ptp(y0)
        rear = y0 > y0.max() - 0.005 * (L + 1e-12)
        vr = d["vel_history"][:, rear, 1].mean(axis=1)
        dev = np.abs(vr + r["v0_mps"]) / r["v0_mps"]
        k = np.flatnonzero(dev > args.front_frac)
        r["t_front_rear_s"] = float(d["times_s"][k[0]]) if k.size else np.nan
        r["front_reached_rear"] = bool(k.size)
        K = (meta.get("material") or {}).get("K_Pa")
        mu = (meta.get("material") or {}).get("mu0_Pa")
        rho = meta.get("density", 970.0)
        if K and mu:
            c0 = float(np.sqrt((K + 4.0 / 3.0 * mu) / rho))
            L0 = meta.get("bar_length", 0.015)
            r["c0_mps"] = c0
            r["L0_over_c0_s"] = float(L0 / c0)
            r["round_trip_2L0_over_c0_s"] = float(2 * L0 / c0)
    return r, hist


def summarise(rows):
    out = {"n": len(rows)}
    for k in QOI:
        v = np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in rows], dtype=float)
        v = v[np.isfinite(v)]
        if len(v):
            out[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                      "cv": float(v.std(ddof=1) / abs(v.mean())) if len(v) > 1 and v.mean() != 0 else 0.0,
                      "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}
    st = [r.get("small_strain") for r in rows]
    out["small_strain"] = {str(s): st.count(s) for s in set(st)}
    cvs = [out[k]["cv"] for k in SPREAD_QOI if k in out and out[k]["n"] > 1]
    out["spread_cv_range"] = [min(cvs), max(cvs)] if cvs else None
    out["spread_qoi"] = list(SPREAD_QOI)
    return out


def _fmt_pm(s, k, scale=1.0, f="{:.3f}"):
    if not s or k not in s:
        return None
    return (f + " \\pm " + f).format(s[k]["mean"] * scale, s[k]["std"] * scale)


def tokens(summary, ref_diff=None):
    s = summary
    tok = {
        "TB_SIG": _fmt_pm(s, "peak_sig_Pa", 1e-6), "TB_SIGDIFF": _fmt_pm(s, "peak_sig_diff_Pa", 1e-6),
        "TB_DMAX": _fmt_pm(s, "d_max_um", 1.0, "{:.2f}"), "TB_VRATIO": _fmt_pm(s, "v_ratio", 1.0, "{:.4f}"),
        "TB_JMIN": None if "J_min" not in s else "{:.4f}".format(s["J_min"]["mean"]),
        "TB_ERES": None if "energy_residual_max" not in s else "{:.5f}".format(s["energy_residual_max"]["mean"]),
        "TB_F": _fmt_pm(s, "peak_F_full_N", 1.0, "{:.2f}"),
        "TB_DECEL": _fmt_pm(s, "peak_decel_cm_mps2", 1e-5, "{:.3f}"),   # units of 1e5 m/s^2
        "TB_VCM": _fmt_pm(s, "v_cm_ratio", 1.0, "{:.4f}"),
        "TB_FRONT": None if "t_front_rear_s" not in s else "{:.4f}".format(1e3 * s["t_front_rear_s"]["mean"]),
    }
    if s.get("spread_cv_range"):
        lo, hi = s["spread_cv_range"]
        tok["TB_SPREAD"] = f"{100 * lo:.1f}--{100 * hi:.1f}\\,\\%"
    if ref_diff:
        tok["TB_NH_DIFF"] = f"{100 * ref_diff['max_abs_rel']:.1f}\\,\\%"
    return tok


def compare(summary, ref_row):
    """Relative difference of set means vs a reference single run, per table quantity."""
    out, worst = {}, 0.0
    for k in TABLE_QOI + ("peak_F_full_N", "peak_decel_cm_mps2"):
        if k in summary and ref_row.get(k) is not None and np.isfinite(ref_row.get(k)) and ref_row[k] != 0:
            rel = (summary[k]["mean"] - ref_row[k]) / abs(ref_row[k])
            out[k] = float(rel)
            if k in TABLE_QOI and k != "energy_residual_max":
                worst = max(worst, abs(rel))
    out["max_abs_rel"] = worst
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="directory holding the set directories")
    ap.add_argument("--glob", default="T*_*", help="set directories under --root (default T*_*)")
    ap.add_argument("--sets", default=None, help="comma list of set names (overrides --glob)")
    ap.add_argument("--primary", default=None, help="set whose tokens are written (default: first)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="summarise even if some run dirs have no qoi.npz (default: exit 2 after writing the summary)")
    ap.add_argument("--ref", action="append", default=[], metavar="NAME=DIR",
                    help="reference single run (e.g. nh_analytic=<dir>), repeatable")
    ap.add_argument("--published", default=None,
                    help="published units-bug ensemble (sample_* runs), summarised as T0_published_unitsbug")
    ap.add_argument("--force_window_us", type=float, default=2.0)
    ap.add_argument("--symmetry_factor", type=float, default=4.0,
                    help="full-bar / simulated-model factor (4 for the quarter model)")
    ap.add_argument("--contact_frac", type=float, default=0.01)
    ap.add_argument("--onset_us", type=float, default=5.0,
                    help="grid-contact onset excluded from the force peak (us); the peak including it "
                         "and the onset impulse are recorded")
    ap.add_argument("--front_frac", type=float, default=0.01)
    ap.add_argument("--v0", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--histories", default=None, help="npz of the force histories (full bar)")
    a = ap.parse_args(argv)

    if a.sets:
        set_dirs = [os.path.join(a.root, s) for s in a.sets.split(",") if s]
    else:
        set_dirs = [p for p in sorted(glob.glob(os.path.join(a.root, a.glob))) if os.path.isdir(p)]
    res, hists = {}, {}
    missing_all = []
    for cfg in set_dirs:
        name = os.path.basename(cfg.rstrip("/"))
        runs, missing = {}, []
        for p in sorted(glob.glob(os.path.join(cfg, "*"))):
            if os.path.isdir(p):
                r, h = one(p, a)
                if r:
                    runs[os.path.basename(p)] = r
                    if h:
                        hists[f"{name}/{os.path.basename(p)}"] = h
                else:
                    missing.append(os.path.basename(p))
        if missing:
            print(f"[warning] {name}: no qoi.npz in {len(missing)} run dir(s): {', '.join(missing)}")
            missing_all.extend(f"{name}/{m}" for m in missing)
        members = [v for k, v in runs.items() if k.isdigit()]
        singles = {k: v for k, v in runs.items() if not k.isdigit()}
        res[name] = {"dir": os.path.abspath(cfg), "members": summarise(members) if members else None,
                     "singles": singles, "runs": runs, "missing": missing}
    if a.published:
        rows = [one(p, a)[0] for p in sorted(glob.glob(os.path.join(a.published, "sample_*")))]
        res["T0_published_unitsbug"] = {"dir": os.path.abspath(a.published),
                                        "members": summarise([r for r in rows if r]), "singles": {}, "runs": {}}
    refs = {}
    for spec in a.ref:
        nm, _, dd = spec.partition("=")
        r, h = one(dd, a)
        if r:
            refs[nm] = r
            if h:
                hists[f"ref/{nm}"] = h
    for name, r in res.items():
        if r["members"]:
            r["vs_ref"] = {nm: compare(r["members"], rr) for nm, rr in refs.items()}
    primary = a.primary or next((n for n, r in res.items() if r["members"]), None)
    tok = None
    if primary and res.get(primary, {}).get("members"):
        rd = res[primary].get("vs_ref", {})
        nh = rd.get("nh_analytic") or (next(iter(rd.values())) if rd else None)
        tok = tokens(res[primary]["members"], nh)
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": os.path.abspath(a.root),
           "settings": {"force_window_us": a.force_window_us, "symmetry_factor": a.symmetry_factor,
                        "contact_frac": a.contact_frac, "front_frac": a.front_frac, "v0": a.v0},
           "sets": res, "refs": refs, "primary": primary, "tokens": tok}
    write_json(a.out, out)
    if a.histories and hists:
        np.savez_compressed(a.histories, **{k.replace("/", "__") + "__t_s": v["t_mid_s"] for k, v in hists.items()},
                            **{k.replace("/", "__") + "__F_N": v["F_full_N"] for k, v in hists.items()})

    def fmt(s, k):
        if not s or k not in s:
            return "n/a"
        lab, sc, unit = QOI[k]
        return f"{s[k]['mean']*sc:.4g} +/- {s[k]['std']*sc:.2g} {unit} (CV {100*s[k]['cv']:.2g} %)"

    for name, r in res.items():
        s = r["members"]
        print(f"== {name}: n={s['n'] if s else 0} small-strain {s['small_strain'] if s else ''}")
        if s:
            for k in QOI:
                if k in s:
                    print(f"   {QOI[k][0]:<36} {fmt(s, k)}")
            for nm, c in (r.get("vs_ref") or {}).items():
                print(f"   vs {nm}: " + ", ".join(f"{k} {100*v:+.2f} %" for k, v in c.items() if k != "max_abs_rel")
                      + f"; max |rel| {100*c['max_abs_rel']:.2f} %")
        for k, v in r["singles"].items():
            print(f"   [{k}] peak |sig| {v['peak_sig_Pa']*1e-6:.4g} MPa, sig1-sig3 {v['peak_sig_diff_Pa']*1e-6:.4g} MPa, "
                  f"d_max {v['d_max_um']:.4g} um, v-ratio {v['v_ratio']:.4g}, F_full {v.get('peak_F_full_N', float('nan')):.4g} N, "
                  f"a_cm {v.get('peak_decel_cm_mps2', float('nan')):.4g} m/s2")
    for nm, v in refs.items():
        print(f"   [ref {nm}] peak |sig| {v['peak_sig_Pa']*1e-6:.4g} MPa, F_full {v.get('peak_F_full_N', float('nan')):.4g} N")
    if tok:
        print("tokens:", json.dumps(tok))
    print(f"wrote {a.out}")
    if missing_all and not a.allow_missing:
        print(f"[error] {len(missing_all)} run dir(s) without qoi.npz: {', '.join(missing_all)} "
              "(the summary above leaves them out; rerun them or pass --allow-missing)")
        sys.exit(2)
    return out


if __name__ == "__main__":
    main()
