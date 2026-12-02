"""
sphere_refinement_table.py
==========================
Collect one or more sphere-drop refinement studies (output directories of
mpm_sphere_refinement_study.py) into one JSON: per level the particle counts,
the settings, the wall time and the quantities of interest; per run the
successive changes and the Aitken limits of the bulk quantities, the Hertz
reference of the simulated material, the Tatara window, the placeholder values
of the manuscript (``tokens``) and the series that
manuscript/figures_src/gen_fig13_sphere_convergence.py plots (``figure``).
Optionally the rows of the levels table (LaTeX).

It also reads studies written before 2026-09-27 (no momentum force, no
refined-zone count, no timing): missing values are null and the force falls
back to the legacy ``peak_F_wall_N`` (``F_source`` says which).

Usage:
  python Mesh_based_representation/sphere_refinement_table.py \
      --run canonical=<SPH> [--run nh_mesh=<SPH_NH> ...] [--primary canonical] \
      --out <SPH>/sphere_table.json [--tex <SPH>/table11_rows.tex]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mpm_run_instrumentation import aitken, write_json  # noqa: E402

TATARA_FACTORS = (1.5, 2.0)   # Tatara (1989): 1.5-2x stiffening of F_max at delta/R ~ 0.5-1


def _get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def _mpa(meta, *keys):
    """First of keys present in meta, Pa -> MPa."""
    for k in keys:
        if meta.get(k) is not None:
            return meta[k] / 1e6
    return None


def level_row(meta):
    """Flat record of one level's meta.json (new or legacy)."""
    lvl = int(meta["level"])
    s = int(meta.get("subdivision", lvl + 1))
    n_ref_par = meta.get("n_zone_parents", meta.get("n_refined"))
    n_zone = meta.get("n_zone")
    if n_zone is None and n_ref_par is not None:
        n_zone = int(n_ref_par) * s ** 3
    dt, n = meta.get("dt"), meta.get("num_steps_run", meta.get("num_steps"))
    F_mom = meta.get("peak_F_momentum_N")
    tim = meta.get("timing") or {}
    bench = tim.get("locate_benchmark") or {}
    cs = meta.get("cache_stats") or tim.get("cache_stats") or {}
    sym = meta.get("symmetry") or {}
    ct = meta.get("contact") or {}
    row = {
        "level": lvl, "subdivision": s, "n_particles": meta.get("n_particles"),
        "n_zone": n_zone, "n_zone_parents": n_ref_par, "n_child": meta.get("n_child"),
        "dt_s": dt, "num_steps": meta.get("num_steps"), "num_steps_run": n,
        "t_end_ms": (dt * n * 1e3) if (dt and n) else None, "truncated": bool(meta.get("truncated", False)),
        "wall_time_s": meta.get("wall_time_s"),
        "wall_time_min": (meta["wall_time_s"] / 60.0) if meta.get("wall_time_s") is not None else None,
        "step_time_ms": meta.get("step_time_ms"), "vtk_time_s": meta.get("vtk_time_s"),
        "device": meta.get("device"), "grid_mode": _get(meta, "grid", "mode", default="legacy (pre-2026-09-27)"),
        "F_N": F_mom if F_mom is not None else meta.get("peak_F_wall_N"),
        "F_source": "momentum" if F_mom is not None else "legacy_unweighted_mean_velocity",
        "F_momentum_N": F_mom, "F_momentum_step_N": meta.get("peak_F_momentum_step_N"),
        "F_legacy_N": meta.get("peak_F_wall_N"),
        # stress peaks over the contact phase when recorded (runs after 2026-09-27),
        # else over the whole window (earlier runs); "stress_basis" says which
        "stress_basis": "contact_phase" if "peak_sig_max_contact_Pa" in meta else "whole_window",
        "sig_yy_MPa": _mpa(meta, "peak_sig_yy_compressive_contact_Pa", "peak_sig_yy_compressive_Pa"),
        "sig_yy_axis_MPa": _mpa(meta, "peak_sig_yy_axis_contact_Pa", "peak_sig_yy_axis_Pa"),
        "r_perp_at_peak_sig_yy_mm": ((meta.get("r_perp_at_peak_sig_yy_contact_m", meta.get("r_perp_at_peak_sig_yy_m")) or 0) * 1e3
                                     if meta.get("r_perp_at_peak_sig_yy_contact_m", meta.get("r_perp_at_peak_sig_yy_m")) is not None else None),
        "sig_max_MPa": _mpa(meta, "peak_sig_max_contact_Pa", "peak_sig_max_Pa"),
        "sig_diff_range_MPa": _mpa(meta, "peak_sig_diff_contact_Pa", "peak_sig_diff_Pa"),
        "sig_diff_particle_MPa": _mpa(meta, "peak_sig_diff_particle_contact_Pa", "peak_sig_diff_particle_Pa"),
        "sig_yy_window_MPa": _mpa(meta, "peak_sig_yy_compressive_Pa"),
        "sig_max_window_MPa": _mpa(meta, "peak_sig_max_Pa"),
        "onset_impulse_over_Mv0": meta.get("onset_impulse_over_Mv0"),
        "F_incl_onset_N": meta.get("peak_F_momentum_incl_onset_N"),
        "t_peak_F_ms": (meta["t_peak_F_momentum_s"] * 1e3) if meta.get("t_peak_F_momentum_s") is not None else None,
        "sphere_mask": _get(meta, "sphere_mask", "mode", default="legacy (pre-2026-09-27)"),
        "delta_max_mm": (meta["delta_max_cm_m"] * 1e3) if meta.get("delta_max_cm_m") is not None else None,
        "contact_complete": ct.get("complete"), "contact_duration_ms": (ct["duration_s"] * 1e3) if ct.get("duration_s") else None,
        "t_contact_start_ms": (ct["t_start_s"] * 1e3) if ct.get("t_start_s") is not None else None,
        "restitution": ct.get("restitution"), "restitution_cm_end": meta.get("restitution_cm_end"),
        "v_cm_end_mps": meta.get("v_cm_end_mps"),
        "sym_sig_yy_max_rel": sym.get("sig_yy_max_rel"), "sym_sig_yy_lower_max_rel": sym.get("sig_yy_lower_max_rel"),
        "sym_disp_max_rel": sym.get("disp_max_rel"), "sym_Px_max_over_Mv0": sym.get("P_x_max_abs_over_Mv0"),
        "cache_hit_rate": cs.get("hit_rate"), "cache_total": cs.get("total"),
        "locate_speedup": bench.get("speedup"), "locate_cached_us_per_point": bench.get("cached_us_per_point"),
        "locate_uncached_us_per_point": bench.get("uncached_us_per_point"),
        "query_us_per_particle_step": tim.get("query_us_per_particle_step"),
        "material_eval_us_per_particle_step": tim.get("material_eval_us_per_particle_step"),
        "roundtrip_ms_per_step": tim.get("roundtrip_ms_per_step"),
        "constitutive_ms_per_step": tim.get("constitutive_ms_per_step"),
        "outside_fraction": _get(meta, "hull_stats", "outside_fraction"),
        "mu0_Pa": _get(meta, "material", "mu0_Pa"), "K_Pa": _get(meta, "material", "K_Pa"),
        "mesh_path": meta.get("mesh_path", meta.get("best_mesh_path")),
    }
    return row


def _rel_changes(vals):
    out = []
    for a, b in zip(vals[:-1], vals[1:]):
        out.append(None if (a is None or b is None or a == 0) else 100.0 * (b - a) / abs(a))
    return out


def _hertz(meta_rows, metas, fallback_mu0=None, radius=0.003, v0=20.0, density=970.0):
    """Hertz reference (bvp_diagnostics.hertz_reference: both branches) of the
    finest level: the one recorded in meta.json, else from the recorded
    material when its K/mu0 is physical (5..1e5; the units-bug runs recorded
    mu0 = 0.31 Pa), else from ``fallback_mu0`` (Pa)."""
    from bvp_diagnostics import hertz_reference
    for m in reversed(metas):
        if m.get("hertz_reference"):
            return m["hertz_reference"], "meta"
    for r in reversed(meta_rows):
        if r.get("mu0_Pa") and r.get("K_Pa") and 5.0 <= r["K_Pa"] / r["mu0_Pa"] <= 1e5:
            return hertz_reference(r["mu0_Pa"], r["K_Pa"], radius, v0, density), "material"
    if fallback_mu0 is not None:
        K = next((r["K_Pa"] for r in meta_rows if r.get("K_Pa")), 1.0e7)
        return hertz_reference(float(fallback_mu0), K, radius, v0, density), "fallback_mu0"
    return None, None


def _fmt(x, f="{:.2f}"):
    return None if x is None else f.format(x)


def _tex_sci(x):
    if x is None:
        return None
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    return (f"{m:g}\\times10^{{{e}}}" if abs(m - 1.0) > 1e-12 else f"10^{{{e}}}")


def _tex_int(n):
    return None if n is None else f"{int(n):,}".replace(",", "{,}")


def summarise_run(name, run_dir, hertz_mu0=None, tatara=TATARA_FACTORS, hertz_branch="incompressible"):
    """hertz_branch: 'incompressible' (E* = 4 mu0, the convention of the
    manuscript's reference constants) or 'compressible' (E* = E/(1 - nu^2) at
    the simulated K). run_dir may list several study directories separated by
    commas (levels run as separate jobs); their levels are merged (a level
    present twice is an error)."""
    summ, cfg = {}, None
    for d in run_dir.split(","):
        with open(os.path.join(d, "refinement_summary.json")) as f:
            part = {k: v for k, v in json.load(f).items() if k.startswith("level_")}
        dup = set(part) & set(summ)
        if dup:
            raise ValueError(f"{name}: {sorted(dup)} present in more than one directory")
        summ.update(part)
        cfg_path = os.path.join(d, "run_config.json")
        if cfg is None and os.path.exists(cfg_path):
            cfg = json.load(open(cfg_path))
    metas = [summ[k] for k in sorted(summ, key=lambda k: int(k.split("_")[1]))]
    rows = [level_row(m) for m in metas]
    # legacy records: level 0 reports n_refined = 0 although its refinement zone
    # holds the same parents (s = 1) as the other levels
    par = [r["n_zone_parents"] for r in rows if r.get("n_zone_parents")]
    for r, m in zip(rows, metas):
        if "n_zone" not in m and not r.get("n_zone_parents") and par:
            r["n_zone_parents"] = max(par)
            r["n_zone"] = max(par) * r["subdivision"] ** 3
    args = (cfg or {}).get("args", {})
    hz, hz_src = _hertz(rows, metas, hertz_mu0, radius=args.get("radius", 0.003),
                        v0=args.get("v0", 20.0), density=args.get("density", 970.0))
    Fh = _get(hz, hertz_branch, "F_max_N")
    series = {k: [r[k] for r in rows] for k in ("F_N", "sig_yy_MPa", "sig_yy_axis_MPa", "sig_max_MPa",
                                                 "sig_diff_range_MPa", "sig_diff_particle_MPa")}
    conv = {}
    for k, v in series.items():
        a = aitken(v)
        conv[k] = {"rel_change_pct": _rel_changes(v), "aitken": a}
    fine = rows[-1] if rows else {}
    F_inf = conv["F_N"]["aitken"]["limit"]
    F_ref = F_inf if F_inf is not None else fine.get("F_N")
    tat = [tatara[0] * Fh, tatara[1] * Fh] if Fh else None
    syy_key = "sig_yy_axis_MPa" if all(r.get("sig_yy_axis_MPa") is not None for r in rows) and rows else "sig_yy_MPa"
    figure = {
        "levels": [r["level"] for r in rows],
        "x_zone": [r["n_zone"] for r in rows], "x_total": [r["n_particles"] for r in rows],
        "F_N": series["F_N"], "F_source": sorted({r["F_source"] for r in rows}),
        "sig_yy_MPa": series[syy_key], "sig_yy_source": "contact_centre" if syy_key == "sig_yy_axis_MPa" else "global_min",
        "F_inf_N": F_inf, "sig_yy_inf_MPa": conv[syy_key]["aitken"]["limit"],
        "F_hertz_N": Fh, "tatara_N": tat, "tatara_factors": list(tatara),
        "F_ratio_to_hertz": (F_ref / Fh) if (F_ref and Fh) else None,
        "F_ratio_basis": "aitken_limit" if F_inf is not None else "finest_level",
    }
    # manuscript placeholder values (strings; None when not measured)
    finest = fine
    tok = {
        "SPH_DT": _tex_sci(finest.get("dt_s")), "SPH_TEND": _fmt(finest.get("t_end_ms"), "{:.3f}"),
        "SPH_NSTEPS": _tex_int(finest.get("num_steps_run")),
        "SPH_F_INF": _fmt(F_inf), "SPH_SYY_INF": _fmt(figure["sig_yy_inf_MPa"]),
        "SPH_F_RATIO": _fmt(figure["F_ratio_to_hertz"]), "SPH_DMAX": _fmt(finest.get("delta_max_mm")),
        "SPH_E_REB": _fmt(finest.get("restitution"), "{:.3f}") if finest.get("contact_complete") else None,
        "SPH_TCONTACT": _fmt(finest.get("contact_duration_ms"), "{:.3f}") if finest.get("contact_complete") else None,
        "SPH_SYM": _fmt(None if finest.get("sym_sig_yy_max_rel") is None else 100 * finest["sym_sig_yy_max_rel"], "{:.2g}\\,\\%"),
        "CACHE_HIT": _fmt(None if finest.get("cache_hit_rate") is None else 100 * finest["cache_hit_rate"], "{:.1f}\\,\\%"),
        "CACHE_SPEEDUP": _fmt(finest.get("locate_speedup"), "{:.1f}"),
        "QUERY_US": _fmt(finest.get("query_us_per_particle_step"), "{:.2f}\\,\\textmu s"),
        "ROUNDTRIP_MS": _fmt(finest.get("roundtrip_ms_per_step"), "{:.2f}\\,ms"),
        "ROUNDTRIP_NP": _tex_int(finest.get("n_particles")),
        "HZ_F": _fmt(Fh, "{:.1f}"), "HZ_DELTA": _fmt(None if not hz else 1e3 * hz[hertz_branch]["delta_max_m"]),
        "HZ_DR": _fmt(_get(hz, hertz_branch, "delta_over_R")),
        "T_CONTACT": _fmt(None if not hz else 1e3 * hz[hertz_branch]["T_contact_s"]),
        "E_STAR": _fmt(None if not hz else 1e-6 * hz[hertz_branch]["E_star_Pa"], "{:.3f}"),
        "TATARA_WIN": (f"{tat[0]:.0f}--{tat[1]:.0f}" if tat else None),
    }
    for r in rows:
        l = r["level"]
        tok[f"SPH_F_L{l}"] = _fmt(r["F_N"])
        tok[f"SPH_SYY_L{l}"] = _fmt(r[syy_key])
        tok[f"SPH_SIGMAX_L{l}"] = _fmt(r["sig_max_MPa"])
        tok[f"SPH_SIGDIFF_L{l}"] = _fmt(r["sig_diff_particle_MPa"] if r["sig_diff_particle_MPa"] is not None
                                        else r["sig_diff_range_MPa"])
        tok[f"SPH_WALL_L{l}"] = _fmt(r["wall_time_min"], "{:.1f}")
    return {"dir": ",".join(os.path.abspath(d) for d in run_dir.split(",")), "config": cfg, "levels": rows, "convergence": conv,
            "hertz": hz, "hertz_source": hz_src, "hertz_branch": hertz_branch, "tatara_window_N": tat, "figure": figure, "tokens": tok}


def tex_rows(run):
    """Rows of the levels table: level & s & N_p & N_p (refined zone) & wall (min)."""
    out = []
    for r in run["levels"]:
        lab = f"{r['level']} (baseline)" if r["level"] == 0 else f"{r['level']}"
        wall = "--" if r["wall_time_min"] is None else f"${r['wall_time_min']:.1f}$"
        out.append(f"{lab} & ${r['subdivision']}$ & ${_tex_int(r['n_particles'])}$ & "
                   f"${_tex_int(r['n_zone'])}$ & {wall} \\\\")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR",
                    help="a study directory, or several separated by commas whose levels are merged (repeatable)")
    ap.add_argument("--primary", default=None, help="run whose series the figure plots (default: first)")
    ap.add_argument("--hertz_branch", default="incompressible", choices=("incompressible", "compressible"),
                    help="Hertz reference used for the figure and tokens (both are recorded)")
    ap.add_argument("--hertz_mu0_Pa", type=float, default=None,
                    help="mu0 [Pa] for the Hertz reference of runs that record none (or an "
                         "unphysical one, e.g. the units-bug runs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tex", default=None, help="write the levels-table rows of the primary run here")
    a = ap.parse_args(argv)
    runs = {}
    for spec in a.run:
        name, _, d = spec.partition("=")
        if not d:
            raise SystemExit(f"--run expects NAME=DIR, got {spec!r}")
        runs[name] = summarise_run(name, d, a.hertz_mu0_Pa, hertz_branch=a.hertz_branch)
    primary = a.primary or next(iter(runs))
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "script": os.path.relpath(__file__, os.path.dirname(HERE)), "primary": primary, "runs": runs}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    write_json(a.out, out)
    for name, r in runs.items():
        print(f"== {name} ({r['dir']})")
        print("  lvl  s      N   N_zone     dt   steps  wall(min)  F(N) [src]            sig_yy  sig_yy_ax  |sig|max  s1-s3(p)  hit    speedup")
        for x in r["levels"]:
            def g(k, f="{:.2f}"):
                return f.format(x[k]) if x.get(k) is not None else "  -  "
            print(f"  {x['level']:>3} {x['subdivision']:>2} {x['n_particles']:>6} {str(x['n_zone']):>8} "
                  f"{x['dt_s']:.0e} {x['num_steps_run']:>6} {g('wall_time_min', '{:9.1f}')}  "
                  f"{g('F_N')} [{x['F_source'][:8]}]  {g('sig_yy_MPa')}  {g('sig_yy_axis_MPa')}  "
                  f"{g('sig_max_MPa')}  {g('sig_diff_particle_MPa')}  {g('cache_hit_rate', '{:.4f}')}  "
                  f"{g('locate_speedup', '{:.1f}')}")
        c = r["convergence"]
        print(f"  F changes (%) {c['F_N']['rel_change_pct']}, Aitken {c['F_N']['aitken']}")
        print(f"  Hertz F ({r['hertz_branch']}) {r['figure']['F_hertz_N']}, Tatara {r['tatara_window_N']}, "
              f"ratio {r['figure']['F_ratio_to_hertz']} ({r['figure']['F_ratio_basis']})")
    if a.tex:
        with open(a.tex, "w") as f:
            f.write(tex_rows(runs[primary]))
    print(f"wrote {a.out}" + (f" and {a.tex}" if a.tex else ""))
    return out


if __name__ == "__main__":
    main()
