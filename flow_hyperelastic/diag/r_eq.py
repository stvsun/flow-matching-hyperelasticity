"""
R_eq — isotropy leakage of a reduced energy on the equibiaxial ray.

    R_eq(W~) = mean_k | dW~/dlambda_1 (lambda_k, lambda_k^-2) |,
               lambda_k in linspace(lam_min, lam_max, K)

For an isotropic incompressible material W~(l1, l3) = W(l1, 1/(l1 l3), l3)
satisfies dW~/dl1 == 0 exactly on the equibiaxial ray, so R_eq measures the
anisotropic leakage of a surface. The derivative uses the SAME operator as the
training loss ``train_flow.compute_isotropy_eq_loss``: bilinear ``grid_sample``
lookups at l1 +/- delta on the ray (grid from ``train_flow.build_eq_iso_grid``,
replicated here if that import is unavailable) and a central difference.
Evaluated on W~/mu0 the value is dimensionless.

CLI
    python -m diag.r_eq --cache fig7_flow_samples_<tag>.npz [--out r_eq.json]
        uses W_all_raw (post-ODE) and W_all_post (post-S3/corrector) when the
        cache stores them, divided by the cache's mu0.
    python -m diag.r_eq --db hyperelastic_db.npz --n 200 [--seed 0] [--all_families]
        database reference: samples of the locking families (Gent,
        Arruda-Boyce, Pucci-Saccomandi; ids from db["model_family"], names
        from metadata.json next to the DB, else the Treloar-principal family
        order), or every sample when none of them is present.
    python -m diag.r_eq --self_test
        exact Neo-Hookean surface (R_eq ~ interpolation floor) and the same
        surface plus a leak 0.138 (l1 - 1)^2 (R_eq ~ 2*0.138*mean(lambda_k - 1)).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

LOCKING_FAMILIES = ("Gent", "Arruda-Boyce", "Pucci-Saccomandi")
# hyperelastic_database/curate_treloar_principal_db.generate_treloar_models order
TRELOAR_PRINCIPAL_FAMILY_ORDER = [
    "Neo-Hookean", "Yeoh", "Gent", "Arruda-Boyce", "Pucci-Saccomandi",
    "Mooney-Rivlin", "Gent-Thomas", "Carroll", "Isihara", "Haines-Wilson",
    "Hart-Smith", "Alexander", "Lopez-Pamies",
]
DEFAULTS = dict(K=20, lam_min=1.05, lam_max=2.6, delta=0.005)


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------
def eq_ray_grid(L1ax, L3ax, K=20, delta=0.005, lam_min=1.05, lam_max=2.6, grid_map="auto"):
    """
    Lookup grid of train_flow.build_eq_iso_grid (same arithmetic, same
    clamping of l1 +/- delta to the axis range, same physical -> pixel map
    ``grid_map`` of grid_coords: 'auto' = fractional index of the actual axes,
    bitwise the legacy linear map on a uniform axis; 'linear' = legacy on any
    grid) plus the PHYSICAL step between the two lookups of every ray point.

    Returns (grid (K,2,2) float32 in grid_sample coords, step (K,) float64
    = l1_plus - l1_minus, delta_norm float = train_flow's normalised half-step).

    NOTE train_flow.compute_isotropy_eq_loss divides the lookup difference by
    2*delta_norm, i.e. it measures dW~/d(normalised l1) = dW~/dl1 * (l1_max -
    l1_min)/2 (x2.25 on the shipped 0.5..5 grid). That constant is irrelevant
    for a loss weight but not for R_eq, which is the physical derivative here.
    """
    from grid_coords import to_normalised
    L1 = np.asarray(L1ax, dtype=np.float64); L3 = np.asarray(L3ax, dtype=np.float64)
    l1_min, l1_max = float(L1.min()), float(L1.max())
    lams = np.linspace(lam_min, lam_max, K)
    lam3 = 1.0 / lams ** 2
    l1_minus = np.clip(lams - delta, l1_min, l1_max)
    l1_plus = np.clip(lams + delta, l1_min, l1_max)
    rows = []
    for l1 in (l1_minus, l1_plus):
        x = to_normalised(L3, lam3, align_corners=True, grid_map=grid_map)
        y = to_normalised(L1, l1, align_corners=True, grid_map=grid_map)
        rows.append(np.stack([x, y], axis=-1))
    grid = np.stack(rows, axis=1)                       # (K, 2, 2)
    delta_norm = 2.0 * delta / (l1_max - l1_min)
    return torch.tensor(grid, dtype=torch.float32), (l1_plus - l1_minus), float(delta_norm)


def training_loss_scale(L1ax):
    """Factor by which train_flow's isotropy loss operator exceeds the
    physical derivative: (l1_max - l1_min)/2."""
    L1 = np.asarray(L1ax, dtype=np.float64)
    return float((L1.max() - L1.min()) / 2.0)


def r_eq(W_all, L1ax, L3ax, mask, K=20, lam_min=1.05, lam_max=2.6, delta=0.005,
         grid_map="auto"):
    """
    Per-sample mean |dW~/dl1| on the equibiaxial ray (physical derivative).

    W_all : (N, H, W) or (H, W) array of reduced energies on the (l1, l3) grid
            (rows = l1 axis, cols = l3 axis). Pass W~/mu0 for a dimensionless value.
    L1ax, L3ax : 1-D grid axes; mask : (H, W) admissibility mask (applied).
    grid_map : physical -> pixel map of the lookups (see eq_ray_grid).
    Returns an (N,) float64 array.
    """
    W = np.asarray(W_all, dtype=np.float32)
    if W.ndim == 2:
        W = W[None]
    m = np.asarray(mask, dtype=np.float32)
    W_t = torch.from_numpy(np.ascontiguousarray(W * m[None])).unsqueeze(1)   # (N,1,H,W)
    grid, step, _ = eq_ray_grid(L1ax, L3ax, K=K, delta=delta,
                                lam_min=lam_min, lam_max=lam_max, grid_map=grid_map)
    g = grid.unsqueeze(0).expand(W_t.shape[0], -1, -1, -1).contiguous()
    step_t = torch.tensor(step, dtype=torch.float32)[None, :]
    with torch.no_grad():
        W_pm = torch.nn.functional.grid_sample(
            W_t, g, mode="bilinear", padding_mode="border", align_corners=True,
        ).squeeze(1)                                                        # (N,K,2)
        dW = (W_pm[:, :, 1] - W_pm[:, :, 0]) / step_t
        out = dW.abs().mean(dim=1)
    return out.numpy().astype(np.float64)


def summary(values):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "max": None}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "std": float(v.std()), "max": float(v.max())}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _scalar(data, key, default=None):
    if key not in data.files:
        return default
    v = data[key]
    return v.item() if getattr(v, "shape", ()) == () else v


def cache_stages(cache_path, **kw):
    """R_eq of W_all_raw / W_all_post of a Fig 7 cache, on W~/mu0."""
    data = np.load(cache_path, allow_pickle=True)
    if "W_all_post" not in data.files and "W_all_raw" not in data.files:
        raise SystemExit(f"{cache_path}: no stored surfaces (legacy curve-only cache); "
                         "R_eq needs W_all_raw / W_all_post (regenerate with the Phase 2 "
                         "gen_fig7_flow_samples.py).")
    mask = np.asarray(data["mask"], dtype=bool)
    L1ax = np.asarray(data["X1_2d"])[:, 0]
    L3ax = np.asarray(data["X2_2d"])[0, :]
    mu0 = float(_scalar(data, "mu0", 1.0))
    out = {"cache": str(cache_path), "mu0": mu0, "stages": {}, "per_sample": {},
           "training_loss_scale": training_loss_scale(L1ax)}
    for stage, key in (("raw", "W_all_raw"), ("post", "W_all_post")):
        if key in data.files:
            vals = r_eq(np.asarray(data[key]) / mu0, L1ax, L3ax, mask, **kw)
            out["stages"][stage] = summary(vals)
            out["per_sample"][stage] = vals.tolist()
    return out


def family_names_for_db(db_path):
    """Family names in id order: metadata.json next to the DB, else the
    Treloar-principal curation order."""
    meta = os.path.join(os.path.dirname(os.path.abspath(db_path)), "metadata.json")
    if os.path.isfile(meta):
        try:
            with open(meta) as f:
                m = json.load(f)
            names = m.get("model_family_names") or list((m.get("families") or {}).keys())
            if names:
                return [str(n) for n in names], "metadata.json"
        except Exception:
            pass
    return list(TRELOAR_PRINCIPAL_FAMILY_ORDER), "default (Treloar-principal order)"


def db_reference(db_path, n=200, seed=0, all_families=False, **kw):
    """R_eq of database samples (W_normalized = W/mu0 already)."""
    db = np.load(db_path, allow_pickle=True)
    mask = np.asarray(db["admissibility_mask"], dtype=bool)
    L1ax = np.asarray(db["I1_grid"], dtype=np.float64)
    L3ax = np.asarray(db["I2_grid"], dtype=np.float64)
    if float(L1ax[0]) > 2.5:
        raise SystemExit(f"{db_path}: first grid coordinate {L1ax[0]:.3g} > 2.5 — this is an "
                         "invariant (I1, I2) database; R_eq needs a principal-stretch grid.")
    W_flat = np.asarray(db["W_normalized"])
    N = W_flat.shape[0]
    fam = np.asarray(db["model_family"]).astype(int) if "model_family" in db.files else None
    names, src = family_names_for_db(db_path)
    sel = np.arange(N)
    selection = "all samples"
    if fam is not None and not all_families:
        ids = [names.index(f) for f in LOCKING_FAMILIES if f in names]
        cand = np.where(np.isin(fam, ids))[0]
        if cand.size > 0:
            sel = cand
            selection = (f"locking families {[names[i] for i in ids]} (ids {ids}, "
                         f"names from {src}): {cand.size} samples")
        else:
            selection = f"all samples (no locking-family ids found; names from {src})"
    rng = np.random.default_rng(seed)
    if n is not None and n < sel.size:
        sel = np.sort(rng.choice(sel, size=n, replace=False))
    W2 = np.zeros((sel.size,) + mask.shape, dtype=np.float32)
    W2[:, mask] = W_flat[sel].astype(np.float32)
    vals = r_eq(W2, L1ax, L3ax, mask, **kw)
    out = {"db": str(db_path), "selection": selection, "n_used": int(sel.size),
           "indices": sel.tolist(), "r_eq": summary(vals), "per_sample": vals.tolist(),
           "training_loss_scale": training_loss_scale(L1ax)}
    if fam is not None:
        out["per_family"] = {}
        for fid in np.unique(fam[sel]):
            nm = names[fid] if fid < len(names) else str(fid)
            out["per_family"][nm] = summary(vals[fam[sel] == fid])
    return out


# ---------------------------------------------------------------------------
# Self-test on an exact Neo-Hookean surface
# ---------------------------------------------------------------------------
def self_test(verbose=True, **kw):
    kw = {**DEFAULTS, **kw}
    L1ax = np.linspace(0.5, 5.0, 64); L3ax = np.linspace(0.1, 2.0, 64)
    L1, L3 = np.meshgrid(L1ax, L3ax, indexing="ij"); L2 = 1.0 / (L1 * L3)
    mask = ((L1 >= 0.10) & (L1 <= 5.0) & (L3 >= 0.10) & (L3 <= 5.0)
            & (L2 >= 0.10) & (L2 <= 5.0))
    W_nh = 0.5 * (L1 ** 2 + L2 ** 2 + L3 ** 2 - 3.0) * mask
    leak_amp = 0.138
    W_leak = (W_nh + leak_amp * (L1 - 1.0) ** 2) * mask
    slope = 0.3
    W_lin = slope * L1 * mask                        # bilinear interpolation is exact here
    lams = np.linspace(kw["lam_min"], kw["lam_max"], kw["K"])
    expected_leak = 2.0 * leak_amp * float(np.mean(lams - 1.0))
    r_nh = float(r_eq(W_nh, L1ax, L3ax, mask, **kw)[0])
    r_lk = float(r_eq(W_leak, L1ax, L3ax, mask, **kw)[0])
    r_lin = float(r_eq(W_lin, L1ax, L3ax, mask, **kw)[0])
    # the lookup grid must be the one the training loss uses
    g_loc, _step, d_loc = eq_ray_grid(L1ax, L3ax, kw["K"], kw["delta"], kw["lam_min"], kw["lam_max"])
    try:
        from train_flow import build_eq_iso_grid
        g_ref, d_ref = build_eq_iso_grid(L1ax, L3ax, K=kw["K"], delta_l1=kw["delta"],
                                         lam_min=kw["lam_min"], lam_max=kw["lam_max"])
        grid_agree = bool(np.allclose(g_loc.numpy(), g_ref.numpy(), atol=1e-6)
                          and abs(d_loc - d_ref) < 1e-9)
    except Exception as e:  # train_flow not importable: local replica only
        grid_agree = f"train_flow.build_eq_iso_grid unavailable ({type(e).__name__})"
    ok_lin = abs(r_lin - slope) < 1e-4 * slope
    ok_nh = r_nh < 0.10                                # bilinear floor on a curvature-4 surface
    ok_lk = abs(r_lk - expected_leak) <= r_nh + 0.05 * expected_leak
    res = {"r_eq_linear_surface": r_lin, "expected_linear": slope,
           "r_eq_exact_NH": r_nh, "r_eq_NH_plus_leak": r_lk,
           "expected_leak": expected_leak, "leak_amplitude": leak_amp,
           "training_loss_scale": training_loss_scale(L1ax),
           "grid_matches_train_flow": grid_agree,
           "pass": bool(ok_lin and ok_nh and ok_lk and grid_agree is True)}
    if verbose:
        print(f"[r_eq self-test] linear surface {slope} l1        : R_eq = {r_lin:.6f}  (exact: {slope})")
        print(f"[r_eq self-test] exact NH on principal grid : R_eq = {r_nh:.4f}  "
              f"(bilinear-FD floor of the operator on a curvature-4 surface; expect < 0.10)")
        print(f"[r_eq self-test] NH + {leak_amp}(l1-1)^2         : R_eq = {r_lk:.4f}  "
              f"(expect ~ 2*{leak_amp}*mean(lambda-1) = {expected_leak:.4f} within the NH floor)")
        print(f"[r_eq self-test] lookup grid == train_flow    : {grid_agree}; "
              f"training-loss operator = physical x {training_loss_scale(L1ax):.3g}")
        print(f"[r_eq self-test] {'PASS' if res['pass'] else 'FAIL'}")
    return res


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=str, default=None, help="Fig 7 cache npz with W_all_raw/W_all_post")
    ap.add_argument("--db", type=str, default=None, help="principal-stretch hyperelastic_db.npz")
    ap.add_argument("--n", type=int, default=200, help="number of DB samples (random subset, --seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all_families", action="store_true", help="DB: use every family, not only locking ones")
    ap.add_argument("--K", type=int, default=DEFAULTS["K"])
    ap.add_argument("--lam_min", type=float, default=DEFAULTS["lam_min"])
    ap.add_argument("--lam_max", type=float, default=DEFAULTS["lam_max"])
    ap.add_argument("--delta", type=float, default=DEFAULTS["delta"])
    ap.add_argument("--out", type=str, default=None, help="write JSON here")
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args(argv)
    kw = dict(K=args.K, lam_min=args.lam_min, lam_max=args.lam_max, delta=args.delta)

    result = {"operator": "bilinear grid_sample + central FD on the eq ray (train_flow.compute_isotropy_eq_loss)",
              "params": kw}
    if args.self_test:
        result["self_test"] = self_test(**kw)
    if args.cache:
        c = cache_stages(args.cache, **kw)
        result["cache"] = c
        print(f"[r_eq] cache {os.path.basename(args.cache)}  (W~/mu0, mu0 = {c['mu0']:.4g} MPa)")
        for stage, s in c["stages"].items():
            print(f"  {stage:<5} n={s['n']:<4d} mean {s['mean']:.4f}  median {s['median']:.4f}  "
                  f"std {s['std']:.4f}  max {s['max']:.4f}")
    if args.db:
        d = db_reference(args.db, n=args.n, seed=args.seed, all_families=args.all_families, **kw)
        result["db"] = d
        s = d["r_eq"]
        print(f"[r_eq] DB reference {os.path.basename(args.db)}: {d['selection']}")
        print(f"  n={s['n']:<4d} mean {s['mean']:.4f}  median {s['median']:.4f}  "
              f"std {s['std']:.4f}  max {s['max']:.4f}")
        for nm, fs in (d.get("per_family") or {}).items():
            print(f"    {nm:<18} n={fs['n']:<4d} mean {fs['mean']:.4f}  median {fs['median']:.4f}")
    if not (args.self_test or args.cache or args.db):
        ap.error("pass --cache, --db and/or --self_test")
    if args.out:
        from run_manifest import write_json
        slim = json.loads(json.dumps(result, default=str))
        write_json(slim, args.out)
        print(f"[r_eq] wrote {args.out}")
    return result


if __name__ == "__main__":
    main()
