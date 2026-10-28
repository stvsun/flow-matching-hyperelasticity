#!/usr/bin/env python3
"""
Deterministic benchmark runner for flow-hyperelastic phase gates.

Usage:
  python benchmark_flow.py \
    --checkpoint ../artifacts/flow_checkpoints/checkpoint_best.pt \
    --db_path ../hyperelastic_database/hyperelastic_db.npz \
    --benchmarks B1 B2 B3 B4 B5 \
    --n_samples 50 --n_steps 10 --device mps \
    --results-json ../artifacts/reports/phase2.json \
    --results-md ../artifacts/reports/phase2.md
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark_suite import (
    PHASE2_GATES,
    check_phase2_gates,
    evaluate_gradient_discontinuity,
    evaluate_stress_recovery,
    evaluate_W_recovery,
    generate_synthetic_experiment,
    get_benchmark,
)
from flow_utils import infer_representation
from generate_flow import generate_ensemble


def _as_float(val):
    if isinstance(val, (float, int)):
        return float(val)
    if hasattr(val, "item"):
        return float(val.item())
    return float(val)


def _json_safe(obj):
    """Copy of ``obj`` with non-finite floats as None, for strict JSON: NaN =
    metric not available (empty point set, invalid member), inf = no
    admissible sample. The in-memory report keeps them (NaN fails the gates)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json_report(report, json_path):
    """Strict JSON (non-finite values as null, see _json_safe)."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8")


def add_bool_arg(parser, name, default, help_text=None):
    """Python 3.8-compatible bool flag helper supporting --foo/--no-foo."""
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help_text)
    group.add_argument(
        f"--no-{name}",
        dest=dest,
        action="store_false",
        help=f"Disable {dest.replace('_', ' ')}",
    )
    parser.set_defaults(**{dest: default})


def run_benchmarks(args):
    np.random.seed(args.seed)

    try:
        import torch

        torch.manual_seed(args.seed)
    except Exception:
        pass

    db = np.load(args.db_path)
    representation = infer_representation(db, str(Path(args.db_path).resolve().parent))
    if representation != "invariant":
        raise SystemExit(f"[benchmark_flow] {args.db_path} is a {representation} database; the "
                         "benchmark energies W(I1, I2) and gates need an (I1, I2) database")
    legacy_out_of_hull = bool(getattr(args, "legacy_out_of_hull", False))
    mask = db["admissibility_mask"]
    I1_2d = db["I1_2d"]
    I2_2d = db["I2_2d"]

    benchmark_results = {}

    for bm_id in args.benchmarks:
        bm = get_benchmark(bm_id)
        exp = generate_synthetic_experiment(bm)

        print(f"[benchmark_flow] Running {bm_id} ({bm.name})")
        res = generate_ensemble(
            args.checkpoint,
            args.db_path,
            exp,
            n_samples=args.n_samples,
            sampling_method=args.sampling_method,
            guidance_scale=args.guidance_scale,
            n_steps=args.n_steps,
            projection_mode=args.projection_mode,
            projection_alpha_schedule=args.projection_alpha_schedule,
            projection_alpha_power=args.projection_alpha_power,
            projection_alpha_min=args.projection_alpha_min,
            projection_alpha_max=args.projection_alpha_max,
            final_hard_obs=args.final_hard_obs,
            smooth_sigma=args.smooth_sigma,
            device=args.device,
            verbose=args.verbose_generation,
        )

        acceptance_rate = _as_float(res["filter_stats"]["acceptance_rate"])
        filter_stats = res["filter_stats"]
        W_valid = res["W_valid"]

        print(
            f"[benchmark_flow]   acceptance={acceptance_rate:.2%}, "
            f"accepted={filter_stats['accepted']}/{filter_stats['total']}, "
            f"rejects={filter_stats['reject_reasons']}"
        )

        if len(W_valid) == 0:
            benchmark_results[bm_id] = {
                "name": bm.name,
                "E_W": float("inf"),
                "E_P_interp": float("inf"),
                "E_P_extrap": float("inf"),
                "CoV": float("inf"),
                "acceptance_rate": acceptance_rate,
                "gdi": {
                    "GDI_obs": 0.0,
                    "GDI_rand": 0.0,
                    "ratio": 1.0,
                    "status": "insufficient_data",
                },
                "filter_stats": filter_stats,
            }
            continue

        w_metrics = evaluate_W_recovery(W_valid, bm, mask, I1_2d, I2_2d)
        p_metrics = evaluate_stress_recovery(W_valid, bm, mask, I1_2d, I2_2d,
                                             legacy_out_of_hull=legacy_out_of_hull)
        gdi = evaluate_gradient_discontinuity(
            W_valid.mean(axis=0),
            mask,
            res["observations"]["obs_mask_2d"],
        )

        benchmark_results[bm_id] = {
            "name": bm.name,
            "E_W": _as_float(w_metrics["E_W"]),
            "E_P_interp": _as_float(p_metrics["E_P_interp"]),
            "E_P_extrap": _as_float(p_metrics["E_P_extrap"]),
            "stress_points": {k: p_metrics[k] for k in
                              ("n_out_of_hull", "invalid_members", "mesh_failures")},
            "CoV": _as_float(w_metrics["CoV"]),
            "acceptance_rate": acceptance_rate,
            "gdi": {
                "GDI_obs": _as_float(gdi["GDI_obs"]),
                "GDI_rand": _as_float(gdi["GDI_rand"]),
                "ratio": _as_float(gdi["ratio"]),
                "status": gdi.get("status", "ok"),
            },
            "filter_stats": filter_stats,
        }

    phase2_pass, phase2_lines = check_phase2_gates(benchmark_results)

    acceptance_checks = {
        k: v["acceptance_rate"] > 0.5 for k, v in benchmark_results.items()
    }
    gdi_checks = {}
    for k, v in benchmark_results.items():
        gdi = v["gdi"]
        finite = np.isfinite(gdi["GDI_obs"]) and np.isfinite(gdi["GDI_rand"]) and np.isfinite(gdi["ratio"])
        gdi_checks[k] = finite and gdi["status"] == "ok"

    overall_pass = phase2_pass and all(acceptance_checks.values()) and all(gdi_checks.values())

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "checkpoint": str(args.checkpoint),
            "db_path": str(args.db_path),
            "benchmarks": list(args.benchmarks),
            "n_samples": int(args.n_samples),
            "n_steps": int(args.n_steps),
            "sampling_method": args.sampling_method,
            "guidance_scale": float(args.guidance_scale),
            "projection_mode": args.projection_mode,
            "projection_alpha_schedule": args.projection_alpha_schedule,
            "projection_alpha_power": float(args.projection_alpha_power),
            "projection_alpha_min": float(args.projection_alpha_min),
            "projection_alpha_max": float(args.projection_alpha_max),
            "final_hard_obs": bool(args.final_hard_obs),
            "smooth_sigma": float(args.smooth_sigma),
            "device": args.device,
            "seed": int(args.seed),
            "legacy_out_of_hull": legacy_out_of_hull,
            "acceptance_threshold": 0.5,
            "phase2_gates": PHASE2_GATES,
        },
        "results": benchmark_results,
        "phase2": {
            "pass": bool(phase2_pass),
            "lines": phase2_lines,
        },
        "acceptance_checks": acceptance_checks,
        "gdi_checks": gdi_checks,
        "overall_pass": bool(overall_pass),
    }
    return report


def write_markdown(report, md_path):
    lines = []
    lines.append("# Flow Hyperelastic Benchmark Report")
    lines.append("")
    lines.append(f"Generated: {report['timestamp']}")
    lines.append("")
    cfg = report["config"]
    lines.append(f"- Checkpoint: `{cfg['checkpoint']}`")
    lines.append(f"- DB Path: `{cfg['db_path']}`")
    lines.append(f"- Benchmarks: `{', '.join(cfg['benchmarks'])}`")
    lines.append(f"- Samples: `{cfg['n_samples']}`, Steps: `{cfg['n_steps']}`, Device: `{cfg['device']}`")
    lines.append(
        f"- Sampling: `{cfg['sampling_method']}`, Guidance: `{cfg['guidance_scale']}`, "
        f"Projection: `{cfg['projection_mode']}`/{cfg['projection_alpha_schedule']} "
        f"(power={cfg['projection_alpha_power']}, alpha=[{cfg['projection_alpha_min']}, {cfg['projection_alpha_max']}], "
        f"final_hard_obs={cfg['final_hard_obs']})"
    )
    lines.append("")

    lines.append("## Results")
    lines.append("")
    lines.append("| Benchmark | E_W | E_P_interp | E_P_extrap | CoV | Acceptance | GDI ratio | GDI status |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for bm_id, r in report["results"].items():
        gdi = r["gdi"]
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.2%} | {:.4f} | {} |".format(
                bm_id,
                r["E_W"],
                r["E_P_interp"],
                r["E_P_extrap"],
                r["CoV"],
                r["acceptance_rate"],
                gdi["ratio"],
                gdi["status"],
            )
        )
        fs = r.get("filter_stats", {})
        if fs:
            lines.append(
                f"|  |  |  |  |  | accepted {fs.get('accepted', 0)}/{fs.get('total', 0)} |  | rejects={fs.get('reject_reasons', {})} |"
            )

    lines.append("")
    lines.append("## Phase 2 Gate Check")
    lines.append("")
    for line in report["phase2"]["lines"]:
        lines.append(f"- {line}")

    lines.append("")
    lines.append("## Additional Gates")
    lines.append("")
    for bm_id in report["results"]:
        lines.append(
            f"- {bm_id}: acceptance={report['acceptance_checks'][bm_id]}, gdi={report['gdi_checks'][bm_id]}"
        )

    lines.append("")
    lines.append(f"## Overall: {'PASS' if report['overall_pass'] else 'FAIL'}")
    lines.append("")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run deterministic flow-hyperelastic benchmark suite")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--db_path", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["B1", "B2", "B3", "B4", "B5"])
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument(
        "--sampling-method",
        type=str,
        default="conditioned",
        choices=["conditioned", "cfg", "cfg_conditioned", "euler"],
    )
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument(
        "--projection-mode",
        type=str,
        default="relaxed",
        choices=["relaxed", "hard"],
    )
    parser.add_argument(
        "--projection-alpha-schedule",
        type=str,
        default="quadratic",
        choices=["quadratic", "linear"],
    )
    parser.add_argument("--projection-alpha-power", type=float, default=2.0)
    parser.add_argument("--projection-alpha-min", type=float, default=0.3)
    parser.add_argument("--projection-alpha-max", type=float, default=1.0)
    add_bool_arg(
        parser,
        "final-hard-obs",
        default=True,
        help_text="Hard-enforce observed values at final timestep",
    )
    parser.add_argument("--smooth-sigma", type=float, default=0.0,
                        help="Gaussian smoothing sigma (0 to disable; default 0.0 since "
                             "2026-09-25, 0.8 = legacy default)")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--legacy-out-of-hull",
        action="store_true",
        help="Score stress points outside the mesh hull with the nearest vertex's gradient "
             "(the scoring before 2026-10-15; default: not scored, counted).",
    )
    parser.add_argument(
        "--verbose-generation",
        action="store_true",
        help="Enable detailed generation logs from generate_flow.py",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=root / "artifacts" / "reports" / "phase2.json",
    )
    parser.add_argument(
        "--results-md",
        type=Path,
        default=root / "artifacts" / "reports" / "phase2.md",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    report = run_benchmarks(args)

    write_json_report(report, args.results_json)
    write_markdown(report, args.results_md)

    print(f"[benchmark_flow] wrote JSON: {args.results_json}")
    print(f"[benchmark_flow] wrote Markdown: {args.results_md}")
    print(f"[benchmark_flow] overall: {'PASS' if report['overall_pass'] else 'FAIL'}")
