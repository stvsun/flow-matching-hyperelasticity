"""
Loss-magnitude calibration for the physics penalties.

Reports every loss component on real batches for
  (1) the exact endpoint  (v_pred := v_target, so the reconstructed W is the
      database sample) and
  (2) a checkpoint's own prediction,
in both loss spaces ("normalized": the log1p field the network sees;
"physical": the de-normalised, per-sample-scaled W/mu0), binned by t.

Gate (plan 3.2): a physics term is acceptable only if its value on the exact
endpoint is small next to its value on the checkpoint's prediction
(m_truth / m_ckpt < 0.05); otherwise the term still encodes a constraint the
training data violate. Weights are then suggested as
    lambda_k = rho_k * MSE_ckpt / m_k(ckpt)     (mid-t bin)
with rho = 0.3 (stress_mono_l1), 0.1 (path_convex), 0.1 (convex).

Usage (Euler; the canonical model, flow_hyperelastic_v2/CANONICAL_MODEL.json):
  python measure_loss_magnitudes.py --data_dir "$(python canonical_model.py get db_dir)" \
      --checkpoint "$(python canonical_model.py get checkpoint)" \
      --device cuda --n_batches 40 --seed 2026 --mode both --use-stress-obs --report <report.json>
The 2026-09-14 report artifacts/calibration/stage3_wideadmit.json was measured on the shipped
model (--data_dir ../hyperelastic_database/treloar_principal_database_wideadmit, --checkpoint
/raid/ws2414/flow_checkpoints/flow_checkpoints_treloar_wideadmit_stage3/checkpoint_best.pt)
with --data_dir's own normalization; that is --norm-source data now. The default
(--norm-source checkpoint, 2026-10) standardises the samples with the checkpoint's
normalization and checks the checkpoint's grid against --data_dir's (a warm-started
checkpoint keeps the normalization of the database it was first trained on).
"""
import argparse, json, os, sys
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_flow import (
    HyperelasticDataset, sample_sparse_observations, pair_noise_minibatch_ot,
    compute_smoothness_loss, compute_stress_loss, compute_ref_loss,
    compute_convexity_loss, compute_path_monotonicity_loss,
    compute_path_stress_mono_L1_loss, build_loading_paths, warn_grid_axis_convexity,
)
from flow_matching import FlowMatchingScheduler
from flow_utils import unpack_batch, add_bool_arg
from stress_formulas import reference_pixel
from run_manifest import collect_env_manifest, write_json

T_BINS = ((0.0, 0.3), (0.3, 0.7), (0.7, 1.0))
RHO = {"stress_mono_l1": 0.3, "path_convex": 0.1, "convex": 0.1}
PHYSICS_TERMS = ("convex", "path_convex", "stress_mono_l1")


MONO_TOLS = (0.0, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3)


def _terms(v, v_target, x_t, t, mask, path_grids, ref_ij, norm):
    mse = ((v - v_target) ** 2 * mask).sum() / mask.sum()
    return {
        "mse": mse, "smooth": compute_smoothness_loss(v, mask),
        "stress": compute_stress_loss(v, v_target, mask),
        "ref": compute_ref_loss(v, v_target, mask, *ref_ij),
        "convex": compute_convexity_loss(v, x_t, t, mask, norm_params=norm),
        "path_convex": compute_path_monotonicity_loss(v, x_t, t, mask, path_grids, norm_params=norm),
        "stress_mono_l1": compute_path_stress_mono_L1_loss(v, x_t, t, mask, path_grids, norm_params=norm),
        **{f"stress_mono_l1_tol{tol:g}": compute_path_stress_mono_L1_loss(v, x_t, t, mask, path_grids, norm_params=norm, tol=tol)
           for tol in MONO_TOLS[1:]},
    }


def main(args):
    device = torch.device(args.device)
    model = None
    scheduler = FlowMatchingScheduler(device=device)
    fixed_norm = None
    use_ckpt = args.mode in ("checkpoint", "both")
    if use_ckpt:
        from generate_flow import load_checkpoint
        # --norm-source checkpoint (default): the checkpoint's grid is checked
        # against --data_dir's (GridMismatchError on another grid) and the
        # samples are standardised with the checkpoint's normalization, the one
        # it was trained with; 'data' = legacy (--data_dir's own statistics,
        # no grid check)
        db_path = (os.path.join(args.data_dir, "hyperelastic_db.npz")
                   if args.norm_source == "checkpoint" else None)
        model, scheduler, np_ = load_checkpoint(args.checkpoint, device, db_path=db_path)
        if args.norm_source == "checkpoint":
            fixed_norm = {k: np_[k] for k in ("w_mean", "w_std", "transform_log")}
    dataset = HyperelasticDataset(args.data_dir, transform_log=True, fixed_norm_params=fixed_norm)
    norm = dataset.get_normalization_params()
    rep = dataset.representation
    I1g, I2g = dataset.I1_grid, dataset.I2_grid
    path_grids = build_loading_paths(I1g, I2g, rep, K=48).to(device)
    ref_ij = reference_pixel(dataset.mask_2d, I1g, I2g, rep)
    stress_mode = bool(args.use_stress_obs and dataset.has_stress_paths)
    if warn_grid_axis_convexity(I1g, I2g, what="calibration term 'convex'"):
        print("[warn] non-uniform grid: the 'convex' term (and its suggested weight) is the "
              "grid-axis convexity in the pixel index, not in lambda")
    if use_ckpt:
        stress_mode = bool(np_["use_stress_obs"])
        print(f"[ckpt] in_channels={np_['in_channels']} stress_obs={stress_mode} "
              f"normalization from {'the checkpoint' if fixed_norm else '--data_dir (legacy)'}")

    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=g)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    kinds = ["truth"] + (["checkpoint"] if model is not None else [])
    acc = {s: {k: {f"{lo:.1f}-{hi:.1f}": {} for lo, hi in T_BINS} for k in kinds} for s in ("normalized", "physical")}
    n_used = 0
    for step, batch in enumerate(loader):
        if step >= args.n_batches:
            break
        W, mask, idx = unpack_batch(batch)
        W = W.to(device); mask = mask.to(device); B = W.shape[0]
        if stress_mode:
            from stress_obs import build_stress_obs_batch_torch
            obs = build_stress_obs_batch_torch(W, mask, dataset, idx.numpy(),
                                               n_obs_range=(args.n_obs_min, args.n_obs_max),
                                               p_uncond=args.p_uncond, min_obs_conditional=3, rng=rng)
        else:
            ow, om = sample_sparse_observations(W, mask, n_obs_range=(args.n_obs_min, args.n_obs_max),
                                                p_uncond=args.p_uncond, min_obs_conditional=3,
                                                X1_grid=I1g, X2_grid=I2g, representation=rep)
            obs = torch.cat([ow, om], dim=1)
        t = scheduler.sample_t(B, distribution="logit_normal")
        x0 = pair_noise_minibatch_ot(W, domain_mask=mask, enabled=True, mask_aware=True)
        te = t[:, None, None, None]
        x_t = ((1 - te) * x0 + te * W) * mask
        v_target = W - x0
        preds = {"truth": v_target}
        if model is not None:
            with torch.no_grad():
                preds["checkpoint"] = model(torch.cat([x_t, mask, obs], dim=1), t) * mask
        for lo, hi in T_BINS:
            sel = (t >= lo) & (t < hi) if hi < 1.0 else (t >= lo)
            if int(sel.sum()) == 0:
                continue
            key = f"{lo:.1f}-{hi:.1f}"
            for kind, v in preds.items():
                for space, narg in (("normalized", None), ("physical", norm)):
                    with torch.no_grad():
                        terms = _terms(v[sel], v_target[sel], x_t[sel], t[sel], mask[sel], path_grids, ref_ij, narg)
                    d = acc[space][kind][key]
                    for name, val in terms.items():
                        d.setdefault(name, []).append(float(val))
        n_used += 1

    def mean_dict(d):
        return {k: float(np.mean(v)) for k, v in d.items()}
    report = {"env": collect_env_manifest(), "args": vars(args), "n_batches_used": n_used,
              "stress_mode": stress_mode, "representation": rep, "norm_params": norm,
              "norm_source": "checkpoint" if fixed_norm else "data_dir",
              "grid_check": (getattr(model, "grid_check", None) if model is not None else None),
              "means": {s: {k: {b: mean_dict(d) for b, d in kb.items()} for k, kb in ks.items()} for s, ks in acc.items()}}

    mid = "0.3-0.7"
    print(f"\n=== mean loss components over {n_used} batches of {args.batch_size} (t in {mid}) ===")
    hdr = f"{'term':<16}" + "".join(f"{s+'/'+k:>24}" for s in ("normalized", "physical") for k in kinds)
    print(hdr)
    for name in ("mse", "smooth", "stress", "ref", "convex", "path_convex", "stress_mono_l1"):
        row = f"{name:<16}"
        for s in ("normalized", "physical"):
            for k in kinds:
                row += f"{report['means'][s][k][mid].get(name, float('nan')):>24.6f}"
        print(row)

    if model is not None:
        print("\n=== dead-zone sweep for the L1 stress-monotonicity term (physical space) ===")
        m_t = report["means"]["physical"]["truth"][mid]; m_c = report["means"]["physical"]["checkpoint"][mid]
        sweep = {}
        for tol in MONO_TOLS:
            key = "stress_mono_l1" if tol == 0 else f"stress_mono_l1_tol{tol:g}"
            r = m_t[key] / m_c[key] if m_c[key] > 0 else float("nan")
            lam = RHO["stress_mono_l1"] * m_c["mse"] / m_c[key] if m_c[key] > 0 else float("nan")
            sweep[f"{tol:g}"] = {"truth": m_t[key], "checkpoint": m_c[key], "ratio": r, "pass": bool(m_c[key] > 0 and r < 0.05), "suggested_lambda": lam}
            print(f"  tol={tol:<7g} truth={m_t[key]:.3e} ckpt={m_c[key]:.3e} ratio={r:.4f} pass={r < 0.05}  suggested lambda={lam:.3g}")
        report["mono_tol_sweep"] = sweep
        gate, weights = {}, {}
        for space in ("normalized", "physical"):
            m_t = report["means"][space]["truth"][mid]; m_c = report["means"][space]["checkpoint"][mid]
            gate[space] = {k: {"ratio_truth_over_ckpt": (m_t[k] / m_c[k] if m_c[k] > 0 else float("nan")),
                               "pass": bool(m_c[k] > 0 and m_t[k] / m_c[k] < 0.05)} for k in PHYSICS_TERMS}
            weights[space] = {k: (RHO[k] * m_c["mse"] / m_c[k] if m_c[k] > 0 else float("nan")) for k in PHYSICS_TERMS}
        report["gate"] = gate; report["suggested_weights"] = weights
        print("\n=== gate: m(truth)/m(checkpoint) must be < 0.05 for a term to be trainable ===")
        for space in ("normalized", "physical"):
            for k in PHYSICS_TERMS:
                gk = gate[space][k]
                print(f"  {space:<11} {k:<16} ratio={gk['ratio_truth_over_ckpt']:.4f}  pass={gk['pass']}  "
                      f"suggested lambda (rho={RHO[k]}) = {weights[space][k]:.3g}")
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        write_json(report, args.report)
        print(f"\nreport -> {args.report}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--mode", choices=["truth", "checkpoint", "both"], default="both")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--n_batches", type=int, default=40)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n_obs_min", type=int, default=3)
    p.add_argument("--n_obs_max", type=int, default=15)
    p.add_argument("--p_uncond", type=float, default=0.1)
    add_bool_arg(p, "use-stress-obs", default=True)
    p.add_argument("--norm-source", "--norm_source", dest="norm_source", choices=("checkpoint", "data"),
                   default="checkpoint",
                   help=("With a checkpoint: 'checkpoint' (default) standardises the samples with the "
                         "checkpoint's normalization and checks its grid against --data_dir's; 'data' "
                         "(legacy, the 2026-09-14 report) uses --data_dir's own statistics, no grid check."))
    p.add_argument("--report", default=None)
    a = p.parse_args()
    if a.mode in ("checkpoint", "both") and not a.checkpoint:
        p.error("--checkpoint is required for --mode checkpoint/both")
    main(a)
