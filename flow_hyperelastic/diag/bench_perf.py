"""
CPU timings of the evaluator, MPM-adapter and sampling hot paths on the
canonical G3 grid (median of repeats, milliseconds).

Timed:
    build_structured_mesh             one member's log-stretch mesh
    ConstitutiveMeshModel (cold)      construction with an empty triangulation
                                      cache (grid_triangulation.triangulate_cached;
                                      a build without the cache has no such
                                      distinction)
    ConstitutiveMeshModel (warm)      construction, triangulation cached
    compute_stress_predictions        N members x 3 modes (50 / 30 / 20 stretches,
                                      log mesh), per call and in total
    cauchy_stress_batch               principal adapter (log-stretch mesh, K = 1e7 Pa,
                                      'extrapolate'), 2160 and 50000 states,
                                      near identity and large strain, F evolving
                                      slowly between repeats (simplex cache)
    stress-observation batch          stress_obs.build_stress_obs_batch_from_arrays, B = 64
    U-Net forward                     one SimpleUNet2D forward, B = --unet_batch
                                      (needs torch >= 1.9 and --checkpoint)
    sampler                           generate_flow.generate_ensemble, few steps
                                      (needs --checkpoint and --db)

Surfaces: the rows of --db (a principal-stretch hyperelastic_db.npz on the
grid of the checkpoint; its per-mode stress tables when present), else
synthetic noisy Ogden members on the G3 axes of
hyperelastic_database/grid_axes. Only APIs that predate the 2026-10-25
performance changes are used, so the script also times an older checkout.

CLI (on 4 Euler CPU threads about 5 s with the defaults, about 15 s with
--db and --checkpoint):
    python -m diag.bench_perf [--db $CANON/db/hyperelastic_db.npz]
        [--checkpoint $CANON/checkpoint_selected.pt] [--members 8] [--repeats 5]
        [--json timings.json]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

import grid_triangulation as gt  # noqa: E402
from mesh_output import build_structured_mesh, ConstitutiveMeshModel  # noqa: E402
from mpm_adapter_principal import FlowGeneratedMPMModelPrincipal  # noqa: E402
from stress_obs import build_stress_obs_batch_from_arrays  # noqa: E402

AXES_DIR = os.path.join(os.path.dirname(FH), "hyperelastic_database", "grid_axes")
G3_BOUNDS = (0.09, 5.25)
LAMS = {"uniaxial": (1.05, 4.6, 50), "pure_shear": (1.05, 4.8, 30), "equibiaxial": (1.05, 2.6, 20)}
OGDEN_MU = (0.63, 0.0012, -0.01)
OGDEN_ALPHA = (1.3, 5.0, -2.0)


def _median_ms(fn, repeats, setup=None):
    """Median wall time of fn() over ``repeats`` calls (setup() before each,
    untimed), in ms."""
    t = []
    for k in range(repeats):
        if setup is not None:
            setup(k)
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(t))


def _g3_grid():
    a1 = np.load(os.path.join(AXES_DIR, "G3_X14_lambda1.npy")).astype(np.float64)
    a3 = np.load(os.path.join(AXES_DIR, "G3_X14_lambda3.npy")).astype(np.float64)
    X1, X3 = np.meshgrid(a1, a3, indexing="ij")
    X2 = 1.0 / (X1 * X3)
    lo, hi = G3_BOUNDS
    mask = np.all([(X >= lo) & (X <= hi) for X in (X1, X2, X3)], axis=0)
    return a1, a3, mask


def _synthetic_tables(n, rng):
    """Neo-Hookean nominal-stress tables (48 stretches per mode, first at 1)."""
    tables = {}
    for mode, (expo, hi) in (("uniaxial", (-2.0, 4.6)), ("pure_shear", (-3.0, 4.8)),
                             ("equibiaxial", (-5.0, 2.6))):
        lams = np.linspace(1.0, hi, 48).astype(np.float32)
        mu = rng.uniform(0.5, 1.5, (n, 1))
        tables[mode] = (np.asarray(mu * (lams - lams ** expo), dtype=np.float32), lams)
    return tables


def load_surfaces(db_path, n_members, seed=0):
    """(axis1, axis3, mask, W (n, H, W) on the grid, stress tables, source)."""
    rng = np.random.RandomState(seed)
    if db_path:
        with np.load(db_path) as db:
            a1 = np.asarray(db["I1_grid"], dtype=np.float64)
            a3 = np.asarray(db["I2_grid"], dtype=np.float64)
            mask = np.asarray(db["admissibility_mask"], dtype=bool)
            rows = np.asarray(db["W_normalized"][:n_members], dtype=np.float64)
            keys = ("uniaxial_P_normalized", "pure_shear_P_normalized", "equibiaxial_P_normalized")
            if all(k in db.files for k in keys):
                tables = {m: (np.asarray(db[m + "_P_normalized"], dtype=np.float32),
                              np.asarray(db[m + "_path_lams"], dtype=np.float32))
                          for m in ("uniaxial", "pure_shear", "equibiaxial")}
            else:
                tables = _synthetic_tables(max(len(rows), 64), rng)
        W = np.zeros((len(rows),) + mask.shape)
        W[:, mask] = rows
        return a1, a3, mask, W, tables, "db:" + os.path.basename(os.path.dirname(os.path.abspath(db_path)))
    a1, a3, mask = _g3_grid()
    X1, X3 = np.meshgrid(a1, a3, indexing="ij")
    X2 = 1.0 / (X1 * X3)
    og = sum(m / a * (X1 ** a + X2 ** a + X3 ** a - 3.0) for m, a in zip(OGDEN_MU, OGDEN_ALPHA)) / OGDEN_MU[0]
    W = np.stack([og * rng.uniform(0.8, 1.2) * (1.0 + 0.02 * rng.standard_normal(og.shape)) * mask
                  for _ in range(n_members)])
    return a1, a3, mask, W, _synthetic_tables(64, rng), "synthetic G3 (noisy Ogden)"


def _clear_tri_cache():
    clear = getattr(gt, "clear_triangulation_cache", None)
    if clear is not None:
        clear()


def bench_mesh(a1, a3, mask, W, repeats, out):
    X1, X3 = np.meshgrid(a1, a3, indexing="ij")
    out["build_structured_mesh"] = _median_ms(
        lambda: build_structured_mesh(X1, X3, W[0], mask, log_transform=True), repeats)
    v, f = build_structured_mesh(X1, X3, W[0], mask, log_transform=True)
    out["cmm_construct_cold"] = _median_ms(lambda: ConstitutiveMeshModel(v, f), repeats,
                                           setup=lambda k: _clear_tri_cache())
    ConstitutiveMeshModel(v, f)
    out["cmm_construct_warm"] = _median_ms(lambda: ConstitutiveMeshModel(v, f), repeats)


def bench_csp(a1, a3, mask, W, repeats, out):
    from validate_treloar import compute_stress_predictions
    X1, X3 = np.meshgrid(a1, a3, indexing="ij")
    lams = {m: np.linspace(*LAMS[m]) for m in LAMS}

    def run():
        for w in W:
            for mode in LAMS:
                compute_stress_predictions(w, X1, X3, mask, lams[mode], mode=mode,
                                           representation="principal_stretch", mesh_log_coords=True)

    run()        # warm-up (imports, triangulation cache)
    total = _median_ms(run, max(1, repeats // 2))
    out["compute_stress_predictions_total"] = total
    out["compute_stress_predictions_per_call"] = total / (3 * len(W))
    out["compute_stress_predictions_calls"] = 3 * len(W)


def _F_batch(n, scale, rng):
    F = np.eye(3) + scale * rng.standard_normal((n, 3, 3))
    F[np.linalg.det(F) <= 0.0, 0, :] *= -1.0
    return F


def bench_cauchy(a1, a3, mask, W, repeats, out, sizes=(2160, 50000)):
    X1, X3 = np.meshgrid(a1, a3, indexing="ij")
    v, f = build_structured_mesh(X1, X3, W[0], mask, log_transform=True)
    cmm = ConstitutiveMeshModel(v, f, mu0=0.4e6, out_of_hull="extrapolate", coords="log_stretch")
    ad = FlowGeneratedMPMModelPrincipal(cmm, K=1.0e7, coords="log_stretch")
    rng = np.random.RandomState(1)
    for n in sizes:
        for label, scale in (("near_identity", 0.01), ("large_strain", 0.15)):
            F0 = _F_batch(n, scale, rng)
            dF = 1e-4 * rng.standard_normal((n, 3, 3))
            state = {}

            def setup(k, F0=F0, dF=dF, state=state):
                state["F"] = F0 + (k + 1) * dF

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ad.cauchy_stress_batch(F0)       # warm the simplex cache
                out["cauchy_stress_batch_%s_%d" % (label, n)] = _median_ms(
                    lambda state=state: ad.cauchy_stress_batch(state["F"]), repeats, setup=setup)


def bench_obs(a1, a3, mask, tables, repeats, out, B=64):
    n = len(tables["uniaxial"][0])
    idx = np.arange(B) % n

    def run(k=[0]):
        k[0] += 1
        build_stress_obs_batch_from_arrays(
            tables["uniaxial"][0], tables["pure_shear"][0], tables["equibiaxial"][0],
            tables["uniaxial"][1], tables["pure_shear"][1], tables["equibiaxial"][1],
            idx, a1, a3, mask, rng=np.random.default_rng(k[0]))

    run()
    out["stress_obs_batch_B%d" % B] = _median_ms(run, repeats)


def _torch_ok():
    try:
        import torch
    except ImportError:
        return None, "torch not installed"
    import inspect
    if "batch_first" not in inspect.signature(torch.nn.MultiheadAttention.__init__).parameters:
        return None, "torch %s < 1.9 (SimpleUNet2D needs batch_first attention)" % torch.__version__
    return torch, None


def bench_unet(checkpoint, db_path, mask_shape, repeats, out, notes, batch=8, n_samples=4, n_steps=4):
    torch, why = _torch_ok()
    if torch is None:
        notes.append("U-Net / sampler skipped: " + why)
        return
    from generate_flow import load_checkpoint, generate_ensemble
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        model, _, norm = load_checkpoint(checkpoint, device="cpu")
    C = int(norm.get("in_channels", 4))
    g = torch.Generator().manual_seed(0)
    x = torch.randn((batch, C) + tuple(mask_shape), generator=g)
    t = torch.rand(batch, generator=g)
    with torch.no_grad():
        model(x, t)
        out["unet_forward_B%d" % batch] = _median_ms(lambda: model(x, t), repeats)
    if not db_path:
        notes.append("sampler skipped: needs --db (the checkpoint's database)")
        return
    lam = np.array([1.5, 2.5, 3.5])
    exp = {"mode": "uniaxial", "stretch": lam, "stress": 0.4 * (lam - lam ** -2.0), "stress_type": "nominal"}

    def run():
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            generate_ensemble(checkpoint, db_path, exp, n_samples=n_samples, n_steps=n_steps,
                              device="cpu", verbose=False, seed=0)

    run()
    out["sampler_n%d_steps%d" % (n_samples, n_steps)] = _median_ms(run, max(1, repeats // 2))


def _provenance():
    info = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
            "omp_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_threads": os.environ.get("MKL_NUM_THREADS")}
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    root = os.path.dirname(os.path.dirname(FH))
    snap = os.path.join(root, "SNAPSHOT_COMMIT")
    if os.path.isfile(snap):
        info["commit"] = open(snap).read().strip()
    info["triangulation_cache"] = hasattr(gt, "triangulate_cached")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None, help="principal-stretch hyperelastic_db.npz (default: synthetic G3)")
    ap.add_argument("--checkpoint", default=None, help="flow checkpoint for the U-Net / sampler timings")
    ap.add_argument("--members", type=int, default=8, help="members for compute_stress_predictions")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--unet_batch", type=int, default=8)
    ap.add_argument("--sizes", default="2160,50000", help="cauchy_stress_batch particle counts")
    ap.add_argument("--json", default=None, help="write the timings here")
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    a1, a3, mask, W, tables, source = load_surfaces(args.db, args.members)
    out, notes = {}, []
    bench_mesh(a1, a3, mask, W, args.repeats, out)
    bench_csp(a1, a3, mask, W, args.repeats, out)
    bench_cauchy(a1, a3, mask, W, args.repeats, out, tuple(int(s) for s in args.sizes.split(",")))
    bench_obs(a1, a3, mask, tables, args.repeats, out)
    if args.checkpoint:
        bench_unet(args.checkpoint, args.db, mask.shape, args.repeats, out, notes, batch=args.unet_batch)
    else:
        notes.append("U-Net / sampler skipped: no --checkpoint")

    prov = _provenance()
    print("bench_perf: %s, grid %s (%d admissible), %d members, median of %d repeats"
          % (source, "x".join(map(str, mask.shape)), int(mask.sum()), len(W), args.repeats))
    print("  " + ", ".join("%s=%s" % kv for kv in prov.items()))
    for k, v in out.items():
        unit = "" if k.endswith("_calls") else " ms"
        print("  %-48s %10.3f%s" % (k, v, unit) if unit else "  %-48s %10d" % (k, v))
    for n in notes:
        print("  note: " + n)
    print("  wall %.1f s" % (time.perf_counter() - t_start))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"timings_ms": out, "notes": notes, "provenance": prov, "source": source,
                       "members": len(W), "repeats": args.repeats}, fh, indent=1)
    return out


if __name__ == "__main__":
    main()
