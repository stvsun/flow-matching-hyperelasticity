"""
Held-out database coverage of the conditional flow (Phase 2 harness).

For every held-out sample of a principal-stretch database with path tables:
  * condition on K stress observations drawn from the sample's OWN path tables
    (stress_obs.build_stress_obs_batch_from_arrays, n_obs_range=(K, K));
  * generate n_draws surfaces with the checkpoint (scheduler.conditioned_sample,
    midpoint, relaxed projection alpha in [0.3, 1], stress-observation
    conditioning, masked initial noise);
  * evaluate the path stress of EVERY draw with
    inference_corrector.evaluate_path_stress_torch (convention 'path') at the
    table stretches (lambda = 1 skipped) that did NOT condition the sample
    (``replay_table_draws`` recovers the K drawn table entries);
  * report, per mode, the fraction of true table stresses inside the central
    50 % and 90 % ensemble bands, Wilson 95 % intervals, sharpness (mean band
    width / mean |P_true|) and the E_P_max of the ensemble-mean curve.
Everything is in mu0 units: the tables hold P/mu0 and the surfaces are
denormalised with mu0 = 1.

Held-out samples: --split (split_indices.json of the training run, its
val_idx) is required. Before 2026-10-15 the default was a random subset of
the WHOLE database (training samples included) and the K conditioning
observations were scored too; --legacy_random_subset and
--score_conditioning_points reproduce that (labelled as not held out).

Scored domain: only table stretches whose +/-0.005 central-difference stencil
of evaluate_path_stress_torch lies inside the grid axes (``stencil_in_grid``).
The evaluator's lookups are border-clamped, so beyond the axes dW/dlambda1 is
0 for any surface (on G3 the uniaxial / pure-shear tables run to lambda = 6.5,
the lambda1 axis ends at 5.25: 11 + 11 + 2 table points). Before 2026-10-25
every table point was scored; --score_beyond_grid restores that. The plan
records the flag and the excluded points per mode, every per-sample record
its n_beyond_grid_excluded.

GPU in practice. The band / Wilson arithmetic is pure numpy
(``band_coverage``, ``wilson_interval``; exercised by ``--self_test``) and
``--dry_run`` validates the inputs and prints the plan without touching the
model.

    python -m diag.coverage_heldout --db .../hyperelastic_db.npz --checkpoint ckpt.pt \
        --split split_indices.json \
        [--n_draws 100 --K 10 --n_steps 50 --device cuda --out coverage.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

MODES = ("uniaxial", "pure_shear", "equibiaxial")
LEVELS = (50, 90)
PATH_TABLE_KEYS = ("uniaxial_P_normalized", "pure_shear_P_normalized", "equibiaxial_P_normalized",
                   "uniaxial_path_lams", "pure_shear_path_lams", "equibiaxial_path_lams")


# ---------------------------------------------------------------------------
# Pure-numpy pieces (CPU, testable without a checkpoint)
# ---------------------------------------------------------------------------
def wilson_interval(k, n, z=1.959964):
    """Wilson score 95 % interval for a binomial proportion k/n."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def band_coverage(P_draws, P_true, level):
    """
    Central ``level`` % empirical band of an ensemble of curves.
    P_draws : (D, K), P_true : (K,). Returns dict(inside (K,) bool, width (K,),
    ok (K,) bool — points with a finite band and truth).
    """
    P_draws = np.asarray(P_draws, dtype=np.float64); P_true = np.asarray(P_true, dtype=np.float64)
    lo_p, hi_p = 50.0 - level / 2.0, 50.0 + level / 2.0
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo = np.nanpercentile(P_draws, lo_p, axis=0)
            hi = np.nanpercentile(P_draws, hi_p, axis=0)
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(P_true)
    inside = ok & (P_true >= lo) & (P_true <= hi)
    return {"inside": inside, "width": hi - lo, "ok": ok, "lo": lo, "hi": hi}


class CoverageAccumulator:
    """Pools (covered, total, widths, |P_true|) per mode and level."""

    def __init__(self):
        self.k = {m: {lv: 0 for lv in LEVELS} for m in MODES}
        self.n = {m: {lv: 0 for lv in LEVELS} for m in MODES}
        self.width = {m: {lv: [] for lv in LEVELS} for m in MODES}
        self.abs_true = {m: [] for m in MODES}
        self.ep_max = {m: [] for m in MODES}
        self.per_sample = []

    def add(self, idx, mode, P_draws, P_true, extra=None):
        rec = {"idx": int(idx), "mode": mode}
        for lv in LEVELS:
            bc = band_coverage(P_draws, P_true, lv)
            self.k[mode][lv] += int(bc["inside"].sum())
            self.n[mode][lv] += int(bc["ok"].sum())
            self.width[mode][lv].extend(bc["width"][bc["ok"]].tolist())
            rec[f"coverage{lv}"] = (float(bc["inside"].sum() / bc["ok"].sum()) if bc["ok"].any()
                                    else float("nan"))
        self.abs_true[mode].extend(np.abs(P_true[np.isfinite(P_true)]).tolist())
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                P_mean = np.nanmean(np.asarray(P_draws, dtype=np.float64), axis=0)
        valid = np.isfinite(P_mean) & np.isfinite(P_true)
        ep = (float(np.max(np.abs(P_mean[valid] - P_true[valid])) / max(np.abs(P_true[valid]).max(), 1e-8))
              if valid.any() else float("nan"))
        self.ep_max[mode].append(ep)
        rec["E_P_max"] = ep
        if extra:
            rec.update(extra)
        self.per_sample.append(rec)

    def summary(self):
        out = {}
        for m in MODES:
            e = {}
            mean_abs = float(np.mean(self.abs_true[m])) if self.abs_true[m] else float("nan")
            for lv in LEVELS:
                k, n = self.k[m][lv], self.n[m][lv]
                e[f"coverage{lv}"] = float(k / n) if n else float("nan")
                e[f"coverage{lv}_wilson95"] = list(wilson_interval(k, n))
                e[f"n_points{lv}"] = int(n)
                w = float(np.mean(self.width[m][lv])) if self.width[m][lv] else float("nan")
                e[f"sharpness{lv}"] = float(w / mean_abs) if mean_abs > 0 else float("nan")
            eps = np.asarray(self.ep_max[m], dtype=np.float64)
            e["E_P_max_mean"] = float(np.nanmean(eps)) if eps.size else float("nan")
            e["E_P_max_median"] = float(np.nanmedian(eps)) if eps.size else float("nan")
            out[m] = e
        return out


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_db_tables(db_path):
    db = np.load(db_path, allow_pickle=True)
    missing = [k for k in PATH_TABLE_KEYS if k not in db.files]
    if missing:
        raise SystemExit(f"{db_path}: no path tables ({missing}); coverage_heldout needs a "
                         "principal DB curated with stress paths.")
    L1ax = np.asarray(db["I1_grid"], dtype=np.float32)
    L3ax = np.asarray(db["I2_grid"], dtype=np.float32)
    if float(L1ax[0]) > 2.5:
        raise SystemExit(f"{db_path}: invariant grid; a principal-stretch DB is required")
    from flow_utils import infer_representation
    rep = infer_representation(db, os.path.dirname(os.path.abspath(db_path)))
    return {
        "mask": np.asarray(db["admissibility_mask"], dtype=bool),
        "L1ax": L1ax, "L3ax": L3ax,
        "tables": {m: np.asarray(db[f"{m}_P_normalized"], dtype=np.float32) for m in MODES},
        "lams": {m: np.asarray(db[f"{m}_path_lams"], dtype=np.float32) for m in MODES},
        "family": (np.asarray(db["model_family"]).astype(int) if "model_family" in db.files else None),
        "mu0": (np.asarray(db["mu0"], dtype=np.float64) if "mu0" in db.files else None),
        "N": int(db["uniaxial_P_normalized"].shape[0]),
        "representation": rep,
    }


def select_heldout(N, split=None, n_heldout=39, seed=2026, legacy_random_subset=False):
    """Indices from split_indices.json ('val_idx'). Without a split file:
    SystemExit, unless ``legacy_random_subset`` (the default before
    2026-10-15: a seeded random subset of the whole database, training
    samples included, so NOT held out)."""
    if split:
        with open(split) as f:
            s = json.load(f)
        idx = np.asarray(s["val_idx"] if isinstance(s, dict) else s, dtype=int)
        if idx.size and (idx.min() < 0 or idx.max() >= N):
            raise SystemExit(f"{split}: indices outside [0, {N})")
        return np.sort(idx), f"split file {split} (val_idx, {idx.size} samples)"
    if not legacy_random_subset:
        raise SystemExit("coverage_heldout: --split split_indices.json (the training run's val_idx) "
                         "is required; a random subset of the database contains training samples "
                         "(--legacy_random_subset reproduces that, NOT held out)")
    rng = np.random.default_rng(seed)
    n = min(int(n_heldout), N)
    return (np.sort(rng.choice(N, size=n, replace=False)),
            f"random subset n={n}, seed={seed} of the whole database (NOT held out)")


def replay_table_draws(rng, K, lams, p_uncond=0.0, min_obs_conditional=1):
    """Table entries that stress_obs.build_stress_obs_batch_from_arrays draws
    for ONE sample (table mode, no noise, n_obs_range=(K, K)), replayed on a
    copy of ``rng`` in the builder's order: the p_uncond test, the count, then
    per observation a mode and a table index k in [1, len(lams[mode])).
    ``rng`` itself is not advanced. Returns ([(mode, k), ...], the copy after
    the replay); after the builder ran, its state must equal ``rng``'s
    (checked in run_coverage)."""
    from stress_obs import MODE_NAMES
    g = copy.deepcopy(rng)
    draws = []
    if not g.random() < p_uncond:
        n_obs = g.integers(max(K, min_obs_conditional), K + 1)
        for _ in range(int(n_obs)):
            mode = MODE_NAMES[int(g.integers(0, 3))]
            draws.append((mode, int(g.integers(1, len(lams[mode])))))
    return draws, g


def scored_table_indices(n_table, conditioning_k=(), score_conditioning=False):
    """Table indices scored for one mode: 1 .. n_table-1 (lambda = 1 skipped)
    minus the conditioning indices (kept with ``score_conditioning``, the
    behaviour before 2026-10-15)."""
    keep = np.ones(int(n_table), dtype=bool)
    keep[0] = False
    if not score_conditioning:
        keep[np.asarray(list(conditioning_k), dtype=int)] = False
    return np.flatnonzero(keep)


def stencil_in_grid(mode, lam, L1ax, L3ax, representation="principal_stretch", delta=0.005):
    """Path stretches whose +/-delta central-difference stencil of
    inference_corrector.evaluate_path_stress_torch stays inside the axes (its
    border-clamped lookups are meaningless beyond them). Grid-agnostic: a
    one-pixel margin is not enough where the first spacing is below delta
    (G3's lambda3 axis: 0.00448)."""
    from stress_formulas import mode_coords
    x1, x2 = mode_coords(mode, np.asarray(lam, dtype=np.float64), representation)
    a1 = np.asarray(L1ax, dtype=np.float64); a2 = np.asarray(L3ax, dtype=np.float64)
    return ((x1 - delta >= a1.min()) & (x1 + delta <= a1.max()) &
            (x2 - delta >= a2.min()) & (x2 + delta <= a2.max()))


def scored_points_range(n_table, K, score_conditioning=False):
    """{mode: [min, max]} points scored per sample, given ``n_table`` {mode:
    table points with lambda = 1 skipped}: the K conditioning draws (any mode,
    with replacement) remove between 0 and K distinct entries of a mode
    (none with ``score_conditioning``)."""
    if score_conditioning:
        return {m: [n, n] for m, n in n_table.items()}
    return {m: [max(n - int(K), 0), n] for m, n in n_table.items()}


# ---------------------------------------------------------------------------
# Generation + evaluation
# ---------------------------------------------------------------------------
def run_coverage(db_path, checkpoint, heldout_idx, n_draws=100, K=10, n_steps=50,
                 seed=2026, device="cuda", convention="path", smooth_sigma=0.0,
                 projection_alpha_min=0.3, projection_alpha_max=1.0, verbose=True,
                 score_conditioning=False, score_beyond_grid=False):
    import torch
    from generate_flow import load_checkpoint
    from stress_obs import build_stress_obs_batch_from_arrays
    from inference_corrector import evaluate_path_stress_torch
    from flow_utils import denormalize_W

    T = load_db_tables(db_path)
    mask, L1ax, L3ax, rep = T["mask"], T["L1ax"], T["L3ax"], T["representation"]
    H, W = mask.shape
    model, scheduler, norm_params = load_checkpoint(checkpoint, device)
    if not bool(norm_params.get("use_stress_obs", False)):
        raise SystemExit("coverage_heldout conditions on stress observations; the checkpoint "
                         "was trained with W-pixel conditioning (use_stress_obs=False).")
    if norm_params.get("representation") not in (None, rep):
        print(f"[coverage] WARNING: checkpoint representation {norm_params.get('representation')!r} "
              f"differs from the DB's {rep!r}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 7919]))
    dm = torch.tensor(mask.astype(np.float32), device=device)[None, None]
    acc = CoverageAccumulator()
    t0 = time.time()
    for j, sidx in enumerate(heldout_idx):
        draws, replayed = replay_table_draws(rng, K, T["lams"])
        obs = build_stress_obs_batch_from_arrays(
            T["tables"]["uniaxial"], T["tables"]["pure_shear"], T["tables"]["equibiaxial"],
            T["lams"]["uniaxial"], T["lams"]["pure_shear"], T["lams"]["equibiaxial"],
            np.array([int(sidx)]), L1ax, L3ax, mask,
            n_obs_range=(K, K), p_uncond=0.0, min_obs_conditional=1,
            representation=rep, rng=rng)
        if replayed.bit_generator.state != rng.bit_generator.state:
            raise RuntimeError("coverage_heldout: replay_table_draws no longer matches the draws of "
                               "stress_obs.build_stress_obs_batch_from_arrays")
        cond_k = {m: sorted({k for mm, k in draws if mm == m}) for m in MODES}
        obs_t = torch.from_numpy(obs).to(device)
        cond = torch.cat([dm, obs_t], dim=1).expand(n_draws, -1, -1, -1)
        ow = om = torch.zeros(n_draws, 1, H, W, device=device)
        with torch.no_grad():
            with torch.random.fork_rng(devices=[device] if str(device).startswith("cuda") else []):
                torch.manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
                x = scheduler.conditioned_sample(
                    model, (n_draws, 1, H, W), cond, ow, om, dm.expand(n_draws, -1, -1, -1),
                    n_steps=n_steps, method="midpoint", projection_mode="relaxed",
                    projection_alpha_min=projection_alpha_min,
                    projection_alpha_max=projection_alpha_max,
                    final_hard_obs=False, mask_initial_noise=True)
        W_norm = x[:, 0].float().cpu().numpy()
        W_phys = np.stack([denormalize_W(W_norm[i], norm_params, 1.0) for i in range(n_draws)])
        W_phys = W_phys * mask[None]
        if smooth_sigma > 0:
            from admissibility import smooth_within_domain
            W_phys = smooth_within_domain(W_phys, mask, sigma=smooth_sigma)
        W_t = torch.from_numpy(np.ascontiguousarray(W_phys, dtype=np.float32)).unsqueeze(1)
        fam = int(T["family"][sidx]) if T["family"] is not None else None
        for mode in MODES:
            # lambda = 1 skipped; the K conditioning entries are not scored
            idx = scored_table_indices(len(T["lams"][mode]), cond_k[mode], score_conditioning)
            n_beyond = 0
            if not score_beyond_grid:
                # the stencil must stay inside the axes (border-clamped lookups beyond)
                inside = stencil_in_grid(mode, T["lams"][mode][idx], L1ax, L3ax, rep)
                n_beyond = int((~inside).sum()); idx = idx[inside]
            if idx.size == 0:
                continue
            lam = np.asarray(T["lams"][mode][idx], dtype=np.float32)
            with torch.no_grad():
                P_draws = evaluate_path_stress_torch(
                    W_t, torch.tensor(lam), L1ax, L3ax, mode,
                    representation=rep, convention=convention).numpy()
            P_true = np.asarray(T["tables"][mode][sidx][idx], dtype=np.float64)
            acc.add(sidx, mode, P_draws, P_true,
                    extra={"family": fam, "conditioning_k": cond_k[mode], "n_scored": int(idx.size),
                           "n_beyond_grid_excluded": n_beyond})
        if verbose and (j % 5 == 0 or j == len(heldout_idx) - 1):
            print(f"[coverage] {j + 1}/{len(heldout_idx)} samples, {time.time() - t0:.0f} s")
    return acc


def _provenance(db_path, checkpoint):
    from run_manifest import sha256_file, collect_env_manifest
    env = collect_env_manifest(os.path.dirname(os.path.dirname(FH)))
    out = {"git": env.get("git"), "hostname": env.get("hostname"), "torch": env.get("torch")}
    for name, p in (("db_sha256", db_path), ("checkpoint_sha256", checkpoint)):
        try:
            out[name] = sha256_file(p)
        except Exception:
            out[name] = None
    return out


def self_test(verbose=True):
    """Band/Wilson arithmetic on synthetic Gaussian ensembles."""
    rng = np.random.default_rng(0)
    K, D = 47, 400
    P_true = np.linspace(0.1, 3.0, K)
    P_draws = P_true[None] + 0.3 * rng.standard_normal((D, K))       # truth at the centre
    acc = CoverageAccumulator()
    for i in range(200):                                                # 200 pseudo-samples
        acc.add(i, "uniaxial", P_true[None] + 0.3 * rng.standard_normal((D, K)),
                P_true + 0.3 * rng.standard_normal(K))
    s = acc.summary()["uniaxial"]
    ok = abs(s["coverage50"] - 0.5) < 0.03 and abs(s["coverage90"] - 0.9) < 0.02
    lo, hi = wilson_interval(45, 50)
    # by hand: centre 0.87146, half-width 0.08507 (z = 1.96)
    ok &= abs(lo - 0.7864) < 2e-3 and abs(hi - 0.9565) < 2e-3
    bc = band_coverage(P_draws, P_true, 90)
    ok &= bool(bc["inside"].all())
    if verbose:
        print(f"[coverage self-test] nominal-Gaussian coverage50 = {s['coverage50']:.3f} (expect ~0.50), "
              f"coverage90 = {s['coverage90']:.3f} (expect ~0.90); sharpness90 = {s['sharpness90']:.3f}")
        print(f"[coverage self-test] Wilson(45/50) = [{lo:.4f}, {hi:.4f}] (expect [0.7864, 0.9565])")
        print(f"[coverage self-test] {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=str, default=None)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--split", type=str, default=None,
                    help="split_indices.json (val_idx are held out); required unless "
                         "--legacy_random_subset")
    ap.add_argument("--legacy_random_subset", action="store_true",
                    help="without --split: a seeded random subset (--n_heldout, --seed) of the WHOLE "
                         "database, training samples included (the default before 2026-10-15)")
    ap.add_argument("--score_conditioning_points", action="store_true",
                    help="also score the K table entries that conditioned each sample (the "
                         "behaviour before 2026-10-15; optimistic)")
    ap.add_argument("--score_beyond_grid", action="store_true",
                    help="also score table entries whose central-difference stencil leaves the grid "
                         "axes (border-clamped lookups, dW/dlambda1 = 0 there for any surface; the "
                         "behaviour before 2026-10-25)")
    ap.add_argument("--n_heldout", type=int, default=39)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n_draws", type=int, default=100)
    ap.add_argument("--K", type=int, default=10, help="stress observations per held-out sample")
    ap.add_argument("--n_steps", type=int, default=50)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--convention", type=str, default="path", choices=("path", "principal_diff"))
    ap.add_argument("--smooth_sigma", type=float, default=0.0)
    ap.add_argument("--projection_alpha_min", type=float, default=0.3)
    ap.add_argument("--projection_alpha_max", type=float, default=1.0)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--dry_run", action="store_true", help="check inputs and print the plan only")
    ap.add_argument("--self_test", action="store_true", help="CPU test of the band/Wilson code")
    args = ap.parse_args(argv)

    if args.self_test:
        ok = self_test()
        if not (args.db and args.checkpoint):
            sys.exit(0 if ok else 1)
    if not (args.db and args.checkpoint):
        ap.error("--db and --checkpoint are required (or --self_test)")

    problems = []
    for p in (args.db, args.checkpoint, args.split):
        if p and not os.path.isfile(p):
            problems.append(f"missing file: {p}")
    if problems:
        sys.exit("[coverage] " + "; ".join(problems))
    T = load_db_tables(args.db)
    idx, how = select_heldout(T["N"], args.split, args.n_heldout, args.seed,
                              legacy_random_subset=args.legacy_random_subset)
    n_table = {m: int(len(T["lams"][m]) - 1) for m in MODES}   # lambda = 1 skipped
    beyond = {m: 0 for m in MODES}
    if not args.score_beyond_grid:
        inside = {m: stencil_in_grid(m, T["lams"][m][1:], T["L1ax"], T["L3ax"], T["representation"])
                  for m in MODES}
        beyond = {m: int((~inside[m]).sum()) for m in MODES}
        n_table = {m: int(inside[m].sum()) for m in MODES}
    plan = {
        "db": args.db, "checkpoint": args.checkpoint, "representation": T["representation"],
        "n_db_samples": T["N"], "heldout": how, "n_heldout": int(idx.size),
        "score_conditioning_points": bool(args.score_conditioning_points),
        "score_beyond_grid": bool(args.score_beyond_grid),
        "scored_domain": ("all table points (--score_beyond_grid, border-clamped lookups beyond the axes)"
                          if args.score_beyond_grid else
                          "table points whose +/-0.005 stencil lies inside the grid axes"),
        "beyond_grid_excluded_per_mode": beyond,
        "n_draws": args.n_draws, "K_obs": args.K, "n_steps": args.n_steps,
        "convention": args.convention, "smooth_sigma": args.smooth_sigma,
        "projection_alpha": [args.projection_alpha_min, args.projection_alpha_max],
        "table_points_per_mode": n_table,   # scored domain, before excluding the conditioning entries
        "scored_points_per_mode": scored_points_range(n_table, args.K, args.score_conditioning_points),
        "model_evaluations": int(idx.size * args.n_draws * args.n_steps * 2),
        "device": args.device,
    }
    print("[coverage] plan:")
    for k, v in plan.items():
        print(f"    {k:<24} {v}")
    if args.dry_run:
        print("[coverage] dry run — inputs OK, nothing generated.")
        return plan

    acc = run_coverage(args.db, args.checkpoint, idx, n_draws=args.n_draws, K=args.K,
                       n_steps=args.n_steps, seed=args.seed, device=args.device,
                       convention=args.convention, smooth_sigma=args.smooth_sigma,
                       projection_alpha_min=args.projection_alpha_min,
                       projection_alpha_max=args.projection_alpha_max,
                       score_conditioning=args.score_conditioning_points,
                       score_beyond_grid=args.score_beyond_grid)
    summ = acc.summary()
    print(f"  {'mode':<12}{'cov50':>7}{'cov90':>7}{'Wilson95(cov90)':>18}{'n':>6}{'sharp50':>9}{'sharp90':>9}{'E_P_max':>9}")
    for m in MODES:
        e = summ[m]
        lo, hi = e["coverage90_wilson95"]
        print(f"  {m:<12}{e['coverage50']:7.3f}{e['coverage90']:7.3f}  [{lo:.3f}, {hi:.3f}] "
              f"{e['n_points90']:>6d}{e['sharpness50']:9.3f}{e['sharpness90']:9.3f}{e['E_P_max_mean']:9.3f}")
    result = {"plan": plan, "provenance": _provenance(args.db, args.checkpoint),
              "heldout_idx": idx.tolist(), "modes": summ, "per_sample": acc.per_sample}
    if args.out:
        from run_manifest import write_json
        write_json(result, args.out)
        print(f"[coverage] wrote {args.out}")
    return result


if __name__ == "__main__":
    main()
