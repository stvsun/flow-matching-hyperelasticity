"""
Baseline comparison: deterministic NN vs generative flow matching.

Both use the same U-Net backbone (flow_unet.SimpleUNet2D). The NN baseline
(train_nn_baseline.py) predicts W from the conditioning channels in one
forward pass; the flow model integrates an ODE per ensemble member.

Two protocols.

1. ``cv`` -- the manuscript protocol (R-14, 2026-09-27):

    python compare_nn_vs_flow.py cv --nn-checkpoint NN.pt --harness-dir ROOT \
        --output-dir OUT [--flow-checkpoint NAME] [--suites T,S1,S0] \
        [--db-path DB] [--data-dir POOLS] [--device cpu] [--max-cases N]

   Scores the NN on exactly the cases of a finished evaluation-harness run
   (experiment_v2.py, ROOT = its --output-root) and pairs it with that run's
   flow cell and baselines:
     - options (folds, minimum scored stretch, S1 noise, Treloar subset, S3
       mode, triangulation, bilinear delta, bootstrap) come from
       ROOT/manifest.json; the database and pools must have the sha256 the
       harness recorded (paths may be moved: --db-path / --data-dir); the
       cases are rebuilt with experiment_v2.build_cases on the database's own
       grid (axes read from the database, never assumed) and must reproduce
       the harness's cases_signature (--allow-case-mismatch overrides, recorded);
     - the NN checkpoint must be on the database's grid (grid_identity; a
       mismatch raises GridMismatchError) and, unless --allow-db-mismatch, was
       trained on the harness's database (its recorded db sha256);
     - each fold is conditioned like generate_flow.generate_ensemble conditions
       the flow model: the fold's conditioning points (treloar_cv.fold_experiments)
       and the fold's mu0 (the harness's mu0_override): 8-channel checkpoints get
       stress_obs.build_stress_obs_from_treloar(..., cond_stride=1), 4-channel
       ones experimental_data.ExperimentalDataConverter energy observations;
       the prediction is denormalised with flow_utils.denormalize_W at that mu0
       and set to zero outside the mask (one "member");
     - the harness's post-processing and scoring follow unchanged: S3 average
       (generate_rubber_ensemble.symmetrize_s3, the harness's s3_mode, strict),
       experiment_v2.score_fold with both evaluators under the harness's
       triangulation rule, experiment_v2.record_from_folds / aggregate (one
       NRMSE denominator per case and mode, errors pooled over folds);
     - paired effects (NN - reference): experiment_v2.bootstrap_points on T
       (the flow's three seeds against the one deterministic prediction) and
       experiment_v2.bootstrap_laws on S0 / S1 / V (family clusters), for the
       flow cell and the Ogden-6 and neo-Hookean baselines of the same run.
   Outputs in OUT: per_case.csv, aggregate.csv (NN rows; same columns as the
   harness's), effects.csv, points.npz, comparison.csv (NN, flow, baselines,
   floor side by side), results.json, summary.md, placeholders.json and
   nn_table_rows.tex (see run_cv). --max-cases scores only the first N cases
   per synthetic suite (after the case check); such a run, and any run of a
   checkpoint trained on a row subset (train_nn_baseline --max_train_samples /
   --max_val_samples), is flagged smoke in results.json, placeholders.json and
   summary.md.

2. legacy (no subcommand): the pre-2026-09-27 comparison on Treloar's tables
   with in-sample conditioning (every third point) and the bilinear
   evaluator of validate_treloar; kept for reproducibility, not the
   manuscript protocol. Defaults (2026-09-25) and legacy values:
   --n_steps 50 (legacy 20), --smooth_sigma 0.0 (legacy 0.8), --treloar_data
   primary (legacy legacy_synthetic), --deconv_lambda 0.0 / --readout_t None.
   Since 2026-09-27 the primary tables are the in-grid points of --db_path's
   grid (--treloar_subset grid; 'legacy' = the fixed MODEL_GRID subsets) and
   8-channel NN checkpoints are conditioned on stress channels.

Usage (legacy, on Euler):
  python compare_nn_vs_flow.py --output_dir ../artifacts/nn_vs_flow_comparison
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from flow_unet import SimpleUNet2D
from treloar_data import treloar_dict

MODES = ("uniaxial", "pure_shear", "equibiaxial")
NN_SAMPLER = "deterministic"
NN_CORRECTOR = "none"
NN_SEED = 0
CV_EFFECT_METRICS = ("nrmse", "nrmse_interp", "nrmse_extrap", "crps_pct")
CV_DEFAULT_SUITES = ("T", "S1", "S0")


# ---------------------------------------------------------------------------
# Checkpoint loading and the forward pass
# ---------------------------------------------------------------------------

def _torch_load(path, map_location="cpu"):
    try:
        return torch.load(str(path), map_location=map_location, weights_only=False)
    except TypeError:            # torch < 1.13 has no weights_only argument
        return torch.load(str(path), map_location=map_location)


def nn_state_dict(ckpt):
    """The inference weights: the EMA weights when the checkpoint has them
    (train_nn_baseline --ema_decay > 0), else model_state (legacy)."""
    state = ckpt.get("ema_model_state")
    if state is None:
        state = ckpt.get("model_state")
    if state is None:
        raise KeyError("checkpoint has neither ema_model_state nor model_state")
    return state


def nn_checkpoint_config(ckpt):
    """Input layout of an NN-baseline checkpoint (generate_flow.infer_checkpoint_config
    on the inference weights). Refuses flow checkpoints."""
    from generate_flow import infer_checkpoint_config
    fc = ckpt.get("flow_config") or {}
    kind = fc.get("type") or ckpt.get("model_type")
    if kind not in (None, "nn_baseline"):
        raise ValueError("not an NN-baseline checkpoint (flow_config.type = %r)" % (kind,))
    view = dict(ckpt)
    view["ema_model_state"] = nn_state_dict(ckpt)
    cfg = infer_checkpoint_config(view)
    cfg["type"] = "nn_baseline"
    cfg["inference_state"] = "ema_model_state" if ckpt.get("ema_model_state") is not None else "model_state"
    return cfg


def nn_norm_params(ckpt, cfg=None):
    cfg = cfg or nn_checkpoint_config(ckpt)
    norm = dict(ckpt["norm_params"])
    norm["in_channels"] = int(cfg["in_channels"])
    norm["use_stress_obs"] = bool(cfg["use_stress_obs"])
    if cfg.get("representation") is not None:
        norm["representation"] = cfg["representation"]
    return norm


def nn_grid_check(ckpt, db_path):
    """Grid of an NN checkpoint (dict) vs the grid of ``db_path`` (grid_identity):
    raises grid_identity.GridMismatchError on another grid; returns the record."""
    from grid_identity import (check_checkpoint_grid, checkpoint_grid_record, db_grid_record,
                               db_normalization_fn)
    rec = checkpoint_grid_record(ckpt)
    db_rec = db_grid_record(str(db_path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = check_checkpoint_grid(rec, db_rec, label="NN checkpoint", flag="(no override)",
                                    db_normalization=db_normalization_fn(str(db_path)))
    return {"status": res["status"], "source": res["source"], "checkpoint_signature": rec.get("signature"),
            "db_signature": db_rec["signature"], "warnings": [str(w.message) for w in caught]}


def load_nn_baseline(checkpoint_path, device='cuda', db_path=None):
    """Load the deterministic NN baseline (input channels inferred from the
    checkpoint; EMA weights when present). With ``db_path`` the checkpoint's
    grid is checked against that database first (GridMismatchError)."""
    ckpt = _torch_load(checkpoint_path, map_location=device)
    cfg = nn_checkpoint_config(ckpt)
    if db_path is not None:
        nn_grid_check(ckpt, db_path)
    model = SimpleUNet2D(in_channels=cfg["in_channels"], out_channels=1, time_dim=256, dropout=0.0).to(device)
    model.load_state_dict(nn_state_dict(ckpt))
    model.eval()
    return model, nn_norm_params(ckpt, cfg)


def nn_forward_normalized(model, cond, device="cpu"):
    """W_normalized predictions (B, H, W) for conditioning ``cond`` (B, C-1, H, W)
    = [domain_mask, observation channels]: input [zeros, cond], t = 0."""
    cond = torch.as_tensor(np.asarray(cond, dtype=np.float32), device=device)
    mask = cond[:, :1]
    with torch.no_grad():
        inp = torch.cat([torch.zeros_like(mask), cond], dim=1)
        out = model(inp, torch.zeros(cond.shape[0], device=device)) * mask
    return out[:, 0].float().cpu().numpy()


def nn_predict(model, norm_params, obs_W_2d, obs_mask_2d, domain_mask_2d, mu0, device='cuda', obs_6ch=None):
    """Single-pass deterministic prediction of the physical W from observations:
    8-channel checkpoints take ``obs_6ch`` (six stress channels), 4-channel
    ones (obs_W_2d, obs_mask_2d)."""
    from flow_utils import denormalize_W
    mask = np.asarray(domain_mask_2d, dtype=np.float32)[None]
    if int(norm_params.get("in_channels", 4)) == 8:
        if obs_6ch is None:
            raise ValueError("an 8-channel NN checkpoint needs the six stress-observation channels (obs_6ch)")
        cond = np.concatenate([mask, np.asarray(obs_6ch, dtype=np.float32)], axis=0)
    else:
        cond = np.stack([mask[0], np.asarray(obs_W_2d, dtype=np.float32), np.asarray(obs_mask_2d, dtype=np.float32)])
    W_norm = nn_forward_normalized(model, cond[None], device=device)[0]
    return denormalize_W(W_norm, norm_params, mu0)


def build_obs_grid(experiment_data, db_path, norm_params, mu0_method="nh_fit", mu0_override=None,
                   representation=None):
    """Convert experiment data to 2D observation grid using the DB's grid
    (``representation`` None = inferred from the database, as before)."""
    from experimental_data import ExperimentalDataConverter
    converter = ExperimentalDataConverter(db_path, norm_params, representation=representation,
                                          mu0_method=mu0_method, mu0_override=mu0_override)
    if isinstance(experiment_data, list):
        obs = converter.from_multiple_tests(experiment_data)
    else:
        mode = experiment_data["mode"]
        if mode == "uniaxial":
            obs = converter.from_uniaxial(experiment_data["stretch"], experiment_data["stress"],
                                          experiment_data.get("stress_type", "nominal"))
        elif mode == "equibiaxial":
            obs = converter.from_equibiaxial(experiment_data["stretch"], experiment_data["stress"],
                                             experiment_data.get("stress_type", "nominal"))
        elif mode == "pure_shear":
            obs = converter.from_pure_shear(experiment_data["stretch"], experiment_data["stress"],
                                            experiment_data.get("stress_type", "nominal"))
    return obs


def stress_obs_channels(experiment_data, mu0, axis1, axis3, mask, representation="principal_stretch"):
    """Six stress channels of generate_flow.generate_ensemble (cond_stride 1):
    its _nominal_targets (Cauchy data converted to nominal stress, the tests
    of a mode concatenated; before 2026-10-25 this copy fed Cauchy stress as
    is and kept only the last test of a mode)."""
    from stress_obs import build_stress_obs_from_treloar
    from generate_flow import _nominal_targets
    tables = _nominal_targets(experiment_data)
    return build_stress_obs_from_treloar(treloar_data=tables, mu0=float(mu0), X1_grid=axis1, X2_grid=axis3,
                                         mask_2d=mask, representation=representation, cond_stride=1)


def fold_conditioning(norm_params, experiments, mu0, axis1, axis3, mask, db_path):
    """(C-1, H, W) conditioning [domain_mask, observations] of one fold, built
    as generate_flow.generate_ensemble builds the flow model's (mu0 = the fold's
    mu0, i.e. the harness's mu0_override); returns (cond, info)."""
    mask = np.asarray(mask, dtype=bool)
    rep = norm_params.get("representation")
    if rep is None:          # generate_flow: the checkpoint's, else the database's
        from flow_utils import infer_representation
        with np.load(str(db_path)) as db:
            rep = infer_representation(db, os.path.dirname(str(db_path)))
    if int(norm_params.get("in_channels", 4)) == 8:
        obs = stress_obs_channels(experiments, mu0, axis1, axis3, mask, rep)
        info = {"layout": "stress6", "n_observed_pixels": int(np.asarray(obs)[1::2].sum())}
    else:
        o = build_obs_grid(experiments, db_path, norm_params, mu0_override=float(mu0), representation=rep)
        obs = np.stack([o["obs_W_2d"], o["obs_mask_2d"]])
        info = {"layout": "energy2", "n_observed_pixels": int(np.asarray(o["obs_mask_2d"]).sum())}
    cond = np.concatenate([mask.astype(np.float32)[None], np.asarray(obs, dtype=np.float32)], axis=0)
    return cond, info


# ---------------------------------------------------------------------------
# CV protocol: harness run, cases, prediction, scoring
# ---------------------------------------------------------------------------

def load_harness_manifest(harness_dir):
    path = Path(harness_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("%s: no manifest.json (run the harness report first)" % harness_dir)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key in ("options", "cases_signature", "grid_signature", "db_sha256", "evaluator"):
        if key not in manifest:
            raise ValueError("harness manifest %s lacks %r" % (path, key))
    return manifest


def harness_config(manifest, db_path=None, data_dir=None):
    """The harness's options with the database / pool paths resolved (moved
    copies allowed; verify_harness_inputs checks their hashes)."""
    cfg = dict(manifest["options"])
    cfg["db_path"] = str(Path(db_path or cfg["db_path"]).expanduser())
    dd = data_dir if data_dir is not None else cfg.get("data_dir")
    cfg["data_dir"] = None if dd is None else str(Path(dd).expanduser())
    return cfg


def verify_harness_inputs(manifest, cfg):
    """sha256 of the database and of every pool the harness used."""
    import treloar_cv
    from experiment_compare import sha256_file
    out = {"db_sha256": sha256_file(cfg["db_path"])}
    if out["db_sha256"] != manifest["db_sha256"]:
        raise ValueError("database %s has sha256 %s, the harness used %s"
                         % (cfg["db_path"], out["db_sha256"], manifest["db_sha256"]))
    for name, rec in (manifest.get("pools") or {}).items():
        if cfg.get("data_dir") is None:
            continue
        path = Path(cfg["data_dir"]) / name / "hyperelastic_db.npz"
        if not path.is_file():
            continue
        sha = sha256_file(path)
        if sha != rec["sha256"]:
            raise ValueError("pool %s has sha256 %s, the harness used %s" % (path, sha, rec["sha256"]))
        out["pool_%s_sha256" % name] = sha
    needed = {treloar_cv.POOL_SUBSETS[s] for s in cfg["suites"] if s in treloar_cv.POOL_SUBSETS}
    missing = sorted(n for n in needed if "pool_%s_sha256" % n not in out)
    if missing:
        raise FileNotFoundError("harness pools %s not found under --data-dir %s" % (missing, cfg.get("data_dir")))
    return out


def harness_cases(cfg, manifest, allow_mismatch=False, log=print):
    """(grid, cases, pools, check) rebuilt from the harness options on the
    database's own grid; the cases must reproduce the harness's signature."""
    import experiment_v2 as ev2
    grid = ev2.Grid.from_db(cfg["db_path"], cfg["be_roi_lam_max"], cfg.get("be_roi_metric", "log"))
    if grid.signature != manifest["grid_signature"]:
        raise ValueError("grid signature %s differs from the harness's %s" % (grid.signature, manifest["grid_signature"]))
    cases, pools = ev2.build_cases(cfg, grid)
    ev2.check_pool_grid(pools, grid)
    # the harness signs its standard suites and then any custom law suites
    # (experiment_v2.case_suites; identical to SUITES for a standard run)
    sig = ev2.signature({s: cases.get(s, []) for s in ev2.case_suites(cases)})
    check = {"cases_signature": sig, "harness_cases_signature": manifest["cases_signature"],
             "match": sig == manifest["cases_signature"], "allowed_mismatch": False}
    if not check["match"]:
        if not allow_mismatch:
            raise ValueError("the rebuilt cases differ from the harness's (signature %s vs %s): other code "
                             "(treloar_cv, treloar_data) or inputs; --allow-case-mismatch overrides"
                             % (sig, manifest["cases_signature"]))
        check["allowed_mismatch"] = True
        log("[warning] cases differ from the harness's; paired effects are not like-for-like")
    return grid, cases, pools, check


def select_cases(cases, suites, max_cases=None):
    out = {}
    for suite in suites:
        if suite not in cases:
            raise ValueError("suite %s is not in the harness run (it has %s)" % (suite, sorted(cases)))
        out[suite] = list(cases[suite]) if (max_cases is None or suite == "T") else list(cases[suite][:int(max_cases)])
    return out


def predict_surfaces(model, norm_params, cases, grid, db_path, device="cpu", batch_size=16, log=print):
    """{(suite, case_id, k): (1, H, W) float64 physical W} and per-fold info."""
    import treloar_cv
    from flow_utils import denormalize_W
    jobs = [(s, c, k) for s in cases for c in cases[s] for k in range(c["n_folds"])]
    surfaces, info = {}, {}
    t0 = time.perf_counter()
    for start in range(0, len(jobs), int(batch_size)):
        chunk = jobs[start:start + int(batch_size)]
        conds = []
        for suite, case, k in chunk:
            mu0 = float(case["folds"][k]["mu0"])
            cond, ci = fold_conditioning(norm_params, treloar_cv.fold_experiments(case, k), mu0,
                                         grid.axis1, grid.axis3, grid.mask, db_path)
            conds.append(cond)
            info[(suite, case["case_id"], k)] = dict(ci, mu0=mu0)
        W_norm = nn_forward_normalized(model, np.stack(conds), device=device)
        for (suite, case, k), Wn in zip(chunk, W_norm):
            W = denormalize_W(Wn, norm_params, float(case["folds"][k]["mu0"]))
            W[~grid.mask] = 0.0
            surfaces[(suite, case["case_id"], k)] = np.asarray(W[None], dtype=np.float64)
    log("[predict] %d folds in %.1f s" % (len(jobs), time.perf_counter() - t0))
    return surfaces, info


def score_surfaces(cases, surfaces, grid, evaluators, s3_mode, name):
    """Harness post-processing and scoring of the NN surfaces: records and point rows."""
    import experiment_v2 as ev2
    from generate_rubber_ensemble import symmetrize_s3
    records, points = [], []
    for suite in cases:
        for case in cases[suite]:
            head = {"suite": suite, "case_id": case["case_id"], "family": case["family"],
                    "family_name": case["family_name"], "sample_id": case["sample_id"],
                    "fold_mu0": [f["mu0"] for f in case["folds"]],
                    "fold_mu0_estimate": [f.get("mu0_estimate") for f in case["folds"]],
                    "true_mu0": case["true_mu0"], "checkpoint": name, "sampler": NN_SAMPLER,
                    "corrector": NN_CORRECTOR, "seed": NN_SEED, "kind": "nn"}
            folds = []
            for k in range(case["n_folds"]):
                W_raw = surfaces[(suite, case["case_id"], k)]
                W = np.asarray(symmetrize_s3(W_raw, grid.X1, grid.X3, grid.mask, mode=s3_mode), dtype=np.float64)
                folds.append(ev2.score_fold(W, case, k, evaluators, grid))
            rec, pts = ev2.record_from_folds(case, folds, ev2.EVALUATORS, evaluators, head)
            records.append(rec)
            points.extend(dict(p, **head) for p in pts)
    return records, points


# ---------------------------------------------------------------------------
# CV protocol: the harness's own results (flow cell, baselines) and effects
# ---------------------------------------------------------------------------

def _num(text):
    if text is None or text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return text


def read_csv_rows(path):
    with open(str(path), newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def reference_cells(manifest, flow_checkpoint=None, flow_sampler="base", flow_corrector="none"):
    """[(label, (checkpoint, sampler, corrector))] of the flow cell and the baselines.
    A harness run without checkpoints (baselines and floors only) has no flow cell."""
    names = [c[0] for c in manifest["options"]["checkpoints"]]
    baselines = [("ogden6", ("-", "baseline", "ogden6")), ("nh", ("-", "baseline", "nh"))]
    if flow_checkpoint is None:
        if not names:
            return baselines
        if len(names) != 1:
            raise ValueError("the harness run has checkpoints %s; name the flow cell with --flow-checkpoint" % names)
        flow_checkpoint = names[0]
    if flow_checkpoint not in names:
        raise ValueError("flow checkpoint %r is not in the harness run (%s)" % (flow_checkpoint, names))
    return [("flow", (flow_checkpoint, flow_sampler, flow_corrector))] + baselines


def reference_records(per_case_rows, cells, suites, metrics=CV_EFFECT_METRICS):
    """Pseudo-records (experiment_v2 record layout: metrics[evaluator][mode][metric])
    of the reference cells in the harness's per_case.csv."""
    import experiment_v2 as ev2
    wanted = set(cells)
    recs = {}
    for row in per_case_rows:
        cell = (row["checkpoint"], row["sampler"], row["corrector"])
        if row["suite"] not in suites or cell not in wanted:
            continue
        key = (row["suite"], row["case_id"], cell, int(row["seed"]))
        rec = recs.setdefault(key, {"suite": row["suite"], "case_id": row["case_id"],
                                    "family": int(row["family"]), "checkpoint": cell[0], "sampler": cell[1],
                                    "corrector": cell[2], "seed": int(row["seed"]), "kind": row["kind"],
                                    "metrics": {}})
        rec["metrics"].setdefault(row["evaluator"], {})[row["mode"]] = {m: _num(row.get(m)) for m in
                                                                         ev2.METRIC_KEYS if m in row}
    return list(recs.values())


def reference_points(points_path, cells, suite="T"):
    """Point rows (experiment_v2.record_from_folds layout) of the reference cells
    on one point-paired suite, from the harness's points.npz."""
    with np.load(str(points_path), allow_pickle=False) as z:
        sel = z["suite"] == suite
        P = {k: z[k][sel] for k in z.files}
    rows = []
    for cell in cells:
        c = (P["checkpoint"] == cell[0]) & (P["sampler"] == cell[1]) & (P["corrector"] == cell[2])
        keys = sorted(set(zip(P["evaluator"][c], P["mode"][c], P["case_id"][c], P["seed"][c].tolist())))
        for ev, mode, cid, seed in keys:
            s = c & (P["evaluator"] == ev) & (P["mode"] == mode) & (P["case_id"] == cid) & (P["seed"] == seed)
            order = np.argsort(P["idx"][s], kind="stable")
            row = {k: P[k][s][order] for k in P}
            row.update({"suite": suite, "evaluator": str(ev), "mode": str(mode), "case_id": str(cid),
                        "seed": int(seed), "checkpoint": cell[0], "sampler": cell[1], "corrector": cell[2],
                        "range": float(row["range"][0]), "n_members": int(row["n_members"][0])})
            rows.append(row)
    return rows


def paired_effects(nn_records, nn_points, ref_records, ref_points, cells, cfg, n_boot=None, seed=None,
                   metrics=CV_EFFECT_METRICS):
    """Effects rows (effects.csv layout, comparison 'nn_vs_reference'): NN - reference."""
    import experiment_v2 as ev2
    rng = np.random.default_rng(int(cfg["bootstrap_seed"] if seed is None else seed))
    n_boot = int(cfg["bootstrap"] if n_boot is None else n_boot)
    min_units = int(cfg.get("min_bootstrap_units", ev2.MIN_BOOTSTRAP_UNITS))
    all_records = list(nn_records) + list(ref_records)
    families = {r["case_id"]: r["family"] for r in all_records}
    nn_cell = (nn_records[0]["checkpoint"], NN_SAMPLER, NN_CORRECTOR) if nn_records else None
    rows = []
    suites = [s for s in ev2.SUITES if any(r["suite"] == s for r in nn_records)]
    for suite in suites:
        for ev in ev2.EVALUATORS:
            for mode in MODES:
                table = ev2._point_table(list(nn_points) + list(ref_points), suite, ev, mode) if suite == "T" else None
                for metric in metrics:
                    values = None if suite == "T" else ev2.per_law_values(all_records, suite, ev, mode, metric)
                    for label, ref in cells:
                        if suite == "T":
                            if nn_cell not in table or ref not in table:
                                continue
                            res = ev2.bootstrap_points([table[ref][k] for k in sorted(table[ref])],
                                                       [table[nn_cell][k] for k in sorted(table[nn_cell])],
                                                       metric, n_boot, rng, min_units)
                        else:
                            if nn_cell not in values or ref not in values:
                                continue
                            res = ev2.bootstrap_laws(values[ref], values[nn_cell], families, n_boot, rng, min_units)
                        row = {"suite": suite, "evaluator": ev, "mode": mode, "metric": metric,
                               "comparison": "nn_vs_" + label, "checkpoint": nn_cell[0], "sampler": nn_cell[1],
                               "corrector": nn_cell[2], "ref_checkpoint": ref[0], "ref_sampler": ref[1],
                               "ref_corrector": ref[2]}
                        if res is None:
                            row.update(delta=None, ci_low=None, ci_high=None, excludes_zero=None)
                        else:
                            row.update(res)
                            row["excludes_zero"] = (None if res["ci_low"] is None
                                                    else bool(res["ci_low"] > 0 or res["ci_high"] < 0))
                        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# CV protocol: outputs
# ---------------------------------------------------------------------------

def _val(row, key):
    """A metric of an aggregate row: floats pass, csv strings are parsed."""
    v = row.get(key)
    return _num(v) if isinstance(v, str) else v


def comparison_rows(nn_agg, harness_agg, cells, nn_cell, suites):
    """NN (this run) and the harness's flow cell, baselines and floor side by side."""
    import experiment_v2 as ev2
    labelled = [("nn", nn_cell, nn_agg)] + [(label, cell, harness_agg) for label, cell in cells] + \
               [("floor", ("-", "exact", "surface"), harness_agg)]
    rows = []
    for suite in suites:
        for ev in ev2.EVALUATORS + ("analytic",):
            for label, cell, src in labelled:
                for mode in MODES:
                    r = next((r for r in src if r["suite"] == suite and r["evaluator"] == ev and r["mode"] == mode
                              and (r["checkpoint"], r["sampler"], r["corrector"]) == cell), None)
                    if r is None:
                        continue
                    rows.append(dict({"suite": suite, "evaluator": ev, "model": label, "checkpoint": cell[0],
                                      "sampler": cell[1], "corrector": cell[2], "mode": mode,
                                      "n_cases": int(float(r["n_cases"])),
                                      "source": "this run" if label == "nn" else "harness"},
                                     **{k: _val(r, k) for k in ("nrmse", "nrmse_interp", "nrmse_extrap",
                                                                "crps_pct", "max_err_pct")}))
    return rows


def placeholder_tokens(comp, effects, suites):
    """Manuscript tokens: NRMSE_NN_<suite> ('u/ps/eq', mesh_log) and the paired
    NN - flow / NN - Ogden-6 deltas with 95 % CIs."""
    tokens = {}
    for suite in suites:
        rows = [r for r in comp if r["suite"] == suite and r["evaluator"] == "mesh_log"]
        for label, prefix in (("nn", "NRMSE_NN_"), ("flow", "NRMSE_FLOW_REF_"), ("ogden6", "NRMSE_OG6_REF_"),
                              ("nh", "NRMSE_NH_REF_")):
            vals = [next((r["nrmse"] for r in rows if r["model"] == label and r["mode"] == m), None) for m in MODES]
            if all(v is not None for v in vals):
                tokens[prefix + suite] = "/".join("%.2f" % v for v in vals)
        for label, prefix in (("flow", "D_NN_FLOW_"), ("ogden6", "D_NN_OG6_")):
            cells = []
            for mode in MODES:
                e = next((e for e in effects if e["suite"] == suite and e["evaluator"] == "mesh_log"
                          and e["metric"] == "nrmse" and e["mode"] == mode and e["comparison"] == "nn_vs_" + label),
                         None)
                if e is None or e.get("delta") is None:
                    cells.append(None)
                elif e.get("ci_low") is None:
                    cells.append("%+.2f" % e["delta"])
                else:
                    cells.append("%+.2f [%+.2f, %+.2f]%s" % (e["delta"], e["ci_low"], e["ci_high"],
                                                             "*" if e["excludes_zero"] else ""))
            if all(c is not None for c in cells):
                tokens[prefix + suite] = " / ".join(cells)
    return tokens


def latex_rows(comp, suites, labels=(("nn", "Deterministic U-Net"), ("flow", "Flow (reference cell)"),
                                     ("ogden6", "Ogden 6-term"), ("nh", "Neo-Hookean"))):
    """Rows 'model & T & S1 & S0 & -- & --' of tab:nn-vs-flow (mesh_log NRMSE, u/ps/eq)."""
    lines = ["% generated by compare_nn_vs_flow.py cv; columns: " + " | ".join(("model",) + tuple(suites))
             + " | cal. cov90 T | cal. cov90 S1 (not produced here)"]
    for label, text in labels:
        cells = []
        for suite in suites:
            rows = [r for r in comp if r["suite"] == suite and r["evaluator"] == "mesh_log" and r["model"] == label]
            vals = [next((r["nrmse"] for r in rows if r["mode"] == m), None) for m in MODES]
            cells.append("/".join("%.2f" % v for v in vals) if all(v is not None for v in vals) else "--")
        lines.append("%s & %s & -- & -- \\\\" % (text, " & ".join(cells)))
    return "\n".join(lines) + "\n"


def write_summary(path, info, comp, effects, suites):
    lines = ["# Deterministic NN baseline under the harness CV protocol", ""]
    if info.get("smoke"):
        lines += ["SMOKE RUN (%s): software check only, no number may be quoted." % "; ".join(info["smoke_reasons"]), ""]
    lines += ["NN checkpoint %s (sha256 %s, %s input channels, %s weights); harness %s, flow cell %s; "
              "cases signature %s (%s the harness's); S3 %s; triangulation %s." % (
                  info["nn_checkpoint"], info["nn_sha256"][:12], info["in_channels"], info["inference_state"],
                  info["harness_dir"], "/".join(info["flow_cell"]) if info["flow_cell"] else "none (baselines-only run)",
                  info["cases_check"]["cases_signature"][:12],
                  "equal to" if info["cases_check"]["match"] else "DIFFERENT FROM", info["s3_mode"],
                  info["triangulation"]), ""]
    for suite in suites:
        lines += ["## %s (mesh_log NRMSE %%, uniaxial / pure shear / equibiaxial)" % suite, "",
                  "| model | NRMSE | interp | extrap | CRPS % | n cases |", "|---|---|---|---|---|---|"]
        for label in ("nn", "flow", "ogden6", "nh", "floor"):
            rows = [r for r in comp if r["suite"] == suite and r["evaluator"] == "mesh_log" and r["model"] == label]
            if not rows:
                continue
            f = lambda key: "/".join("n/a" if next((r[key] for r in rows if r["mode"] == m), None) is None
                                     else "%.2f" % next(r[key] for r in rows if r["mode"] == m) for m in MODES)
            lines.append("| %s | %s | %s | %s | %s | %d |" % (label, f("nrmse"), f("nrmse_interp"), f("nrmse_extrap"),
                                                          f("crps_pct"), rows[0]["n_cases"]))
        lines.append("")
        eff = [e for e in effects if e["suite"] == suite and e["evaluator"] == "mesh_log" and e["metric"] == "nrmse"]
        if eff:
            unit = "scored points" if suite == "T" else "laws resampled by family clusters"
            lines += ["Paired NRMSE deltas, NN - reference (%s, 95 %% bootstrap CI; `*` excludes 0, "
                      "`[n/a]` = too few resampling units for a CI):" % unit, "",
                      "| reference | uni | ps | eq |", "|---|---|---|---|"]
            for comparison in sorted({e["comparison"] for e in eff}):
                cells = []
                for mode in MODES:
                    e = next((x for x in eff if x["comparison"] == comparison and x["mode"] == mode), None)
                    if e is None or e.get("delta") is None:
                        cells.append("n/a")
                    elif e.get("ci_low") is None:
                        cells.append("%+.2f [n/a]" % e["delta"])
                    else:
                        cells.append("%+.2f [%+.2f, %+.2f]%s" % (e["delta"], e["ci_low"], e["ci_high"],
                                                                 "*" if e["excludes_zero"] else ""))
                lines.append("| %s | %s |" % (comparison.replace("nn_vs_", ""), " | ".join(cells)))
            lines.append("")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def checkpoint_smoke_reasons(flow_config):
    """Why an NN checkpoint cannot support a result: trained on a row subset
    (train_nn_baseline --max_train_samples / --max_val_samples)."""
    reasons = []
    split = flow_config.get("split") or {}
    val = flow_config.get("validation") or {}
    if split.get("max_train_samples") is not None:
        reasons.append("checkpoint trained on %s rows (--max_train_samples)" % split.get("n_train_used"))
    if val.get("max_val_samples") is not None:
        reasons.append("checkpoint validated on %s laws (--max_val_samples)" % val.get("n_samples_used"))
    return reasons


def run_cv(args, model=None, norm_params=None, log=print):
    """The ``cv`` protocol. ``model`` / ``norm_params`` replace the checkpoint's
    network (tests); the checkpoint file is still read for its grid and data records."""
    import experiment_v2 as ev2
    import grid_triangulation
    from experiment_compare import json_safe, sha256_file
    t_start = time.perf_counter()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError("%s exists and is not empty (--overwrite to replace its files)" % out)
    manifest = load_harness_manifest(args.harness_dir)
    cfg = harness_config(manifest, args.db_path, args.data_dir)
    hashes = verify_harness_inputs(manifest, cfg)
    grid, all_cases, pools, case_check = harness_cases(cfg, manifest, args.allow_case_mismatch, log=log)
    suites = [s for s in args.suites]
    cases = select_cases(all_cases, suites, args.max_cases)

    # checkpoint: grid, training database, input layout
    ckpt = _torch_load(args.nn_checkpoint, map_location="cpu")
    ccfg = nn_checkpoint_config(ckpt)
    grid_check = nn_grid_check(ckpt, cfg["db_path"])
    fc = ckpt.get("flow_config") or {}
    trained_db = (fc.get("data") or {}).get("db_npz_sha256")
    smoke_reasons = checkpoint_smoke_reasons(fc)
    if args.max_cases is not None:
        smoke_reasons.append("--max-cases %d" % args.max_cases)
    db_match = trained_db == hashes["db_sha256"]
    if not db_match and not args.allow_db_mismatch:
        raise ValueError("the NN was trained on database sha256 %s, the harness used %s "
                         "(--allow-db-mismatch overrides, recorded)" % (trained_db, hashes["db_sha256"]))
    if model is None:
        model = SimpleUNet2D(in_channels=ccfg["in_channels"], out_channels=1, time_dim=256, dropout=0.0)
        model.load_state_dict(nn_state_dict(ckpt))
        model = model.to(args.device).eval()
    if norm_params is None:
        norm_params = nn_norm_params(ckpt, ccfg)
    del ckpt

    surfaces, fold_info = predict_surfaces(model, norm_params, cases, grid, cfg["db_path"], device=args.device,
                                           batch_size=args.batch_size, log=log)
    s3_mode = args.s3_mode or cfg["s3_mode"]
    rule = manifest["evaluator"]["triangulation"]
    t0 = time.perf_counter()
    with grid_triangulation.using_rule(rule):
        evaluators = ev2.Evaluators(grid, cfg["bilinear_delta"])
        records, points = score_surfaces(cases, surfaces, grid, evaluators, s3_mode, args.name)
    log("[score] %d records in %.1f s" % (len(records), time.perf_counter() - t0))
    nn_agg = ev2.aggregate(records)

    cells = reference_cells(manifest, args.flow_checkpoint, args.flow_sampler, args.flow_corrector)
    root = Path(args.harness_dir)
    ref_recs = reference_records(read_csv_rows(root / "per_case.csv"), [c for _, c in cells], set(suites))
    case_ids = {c["case_id"] for s in cases for c in cases[s]}
    ref_recs = [r for r in ref_recs if r["case_id"] in case_ids]
    ref_pts = reference_points(root / "points.npz", [c for _, c in cells], "T") if "T" in suites else []
    effects = paired_effects(records, points, ref_recs, ref_pts, cells, cfg,
                             n_boot=args.bootstrap, seed=args.bootstrap_seed)
    harness_agg = read_csv_rows(root / "aggregate.csv")
    nn_cell = (args.name, NN_SAMPLER, NN_CORRECTOR)
    comp = comparison_rows(nn_agg, harness_agg, cells, nn_cell, suites)
    smoke = bool(smoke_reasons)
    info = {"schema_version": 1, "protocol": "harness_cv", "smoke": smoke, "smoke_reasons": smoke_reasons,
            "max_cases": args.max_cases,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "nn_checkpoint": str(Path(args.nn_checkpoint).resolve()), "nn_sha256": sha256_file(args.nn_checkpoint),
            "name": args.name, "in_channels": int(ccfg["in_channels"]), "use_stress_obs": bool(ccfg["use_stress_obs"]),
            "inference_state": ccfg["inference_state"], "nn_grid_check": grid_check,
            "nn_training_db_sha256": trained_db, "nn_trained_on_harness_db": db_match,
            "harness_dir": str(root.resolve()), "harness_manifest_sha256": sha256_file(root / "manifest.json"),
            "flow_cell": next((list(c) for label, c in cells if label == "flow"), None),
            "reference_cells": {label: list(c) for label, c in cells},
            "db_path": cfg["db_path"], "data_dir": cfg["data_dir"], "input_hashes": hashes,
            # grid_identity signature (the checkpoints' / GRID_SIG) and the harness's Grid.signature
            # (axes, mask and BE-region settings; the harness manifest's grid_signature)
            "grid_identity_signature": grid_check["db_signature"], "harness_grid_signature": grid.signature,
            "cases_check": case_check,
            "suites": suites, "n_cases": {s: len(cases[s]) for s in suites}, "s3_mode": s3_mode,
            "triangulation": rule, "bilinear_delta": cfg["bilinear_delta"], "device": args.device,
            "bootstrap": int(cfg["bootstrap"] if args.bootstrap is None else args.bootstrap),
            "bootstrap_seed": int(cfg["bootstrap_seed"] if args.bootstrap_seed is None else args.bootstrap_seed),
            "harness_options": cfg, "fold_conditioning": {"%s/%s/f%d" % k: v for k, v in fold_info.items()},
            "code": ev2.module_hashes(ev2.POST_MODULES + ("compare_nn_vs_flow.py", "train_nn_baseline.py",
                                                         "stress_obs.py", "flow_utils.py", "experimental_data.py")),
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__},
            "seconds": None}
    tokens = placeholder_tokens(comp, effects, suites)
    out.mkdir(parents=True, exist_ok=True)
    ev2.write_table(out / "per_case.csv", ev2.per_case_rows(records))
    ev2.write_table(out / "aggregate.csv", nn_agg)
    ev2.write_table(out / "effects.csv", effects)
    ev2.write_table(out / "comparison.csv", comp)
    ev2.write_points(out / "points.npz", points)
    (out / "placeholders.json").write_text(json.dumps({"smoke": smoke, "smoke_reasons": smoke_reasons,
                                                      "tokens": tokens}, indent=2) + "\n")
    (out / "nn_table_rows.tex").write_text(latex_rows(comp, suites))
    write_summary(out / "summary.md", info, comp, effects, suites)
    info["seconds"] = time.perf_counter() - t_start
    ev2.atomic_json_unique(out / "results.json", json_safe(dict(info, aggregate=nn_agg, effects=effects,
                                                                comparison=comp, tokens=tokens,
                                                                records=records)))
    log("[cv] %s -> %s (%.1f s)" % (", ".join("%s=%s" % kv for kv in sorted(tokens.items())
                                               if kv[0].startswith("NRMSE_NN_")), out, info["seconds"]))
    return {"records": records, "aggregate": nn_agg, "effects": effects, "comparison": comp,
            "tokens": tokens, "info": info, "points": points}


def build_cv_parser():
    p = argparse.ArgumentParser(prog="compare_nn_vs_flow.py cv",
                                description="Score the NN baseline on a harness run's cases (R-14).")
    p.add_argument("--nn-checkpoint", required=True)
    p.add_argument("--harness-dir", required=True, help="experiment_v2 --output-root with manifest.json, "
                                                       "per_case.csv, aggregate.csv and points.npz")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--name", default="nn", help="checkpoint label of the NN rows")
    p.add_argument("--flow-checkpoint", default=None, help="flow cell of the harness (checkpoint name); "
                                                          "required when the run has several; a run "
                                                          "without checkpoints has only the baselines")
    p.add_argument("--flow-sampler", default="base")
    p.add_argument("--flow-corrector", default="none")
    p.add_argument("--suites", type=lambda s: [v.strip() for v in s.split(",") if v.strip()],
                   default=list(CV_DEFAULT_SUITES))
    p.add_argument("--db-path", default=None, help="default: the harness's (sha256 verified)")
    p.add_argument("--data-dir", default=None, help="default: the harness's (sha256 verified)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--s3-mode", choices=("strict", "renorm", "legacy"), default=None,
                   help="default: the harness's s3_mode")
    p.add_argument("--bootstrap", type=int, default=None, help="default: the harness's")
    p.add_argument("--bootstrap-seed", type=int, default=None, help="default: the harness's")
    p.add_argument("--max-cases", type=int, default=None,
                   help="first N cases per synthetic suite (after the case check); smoke runs only")
    p.add_argument("--allow-case-mismatch", action="store_true")
    p.add_argument("--allow-db-mismatch", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def cv_main(argv=None):
    args = build_cv_parser().parse_args(argv)
    run_cv(args)
    return 0


# ---------------------------------------------------------------------------
# Legacy protocol (in-sample conditioning, bilinear evaluator)
# ---------------------------------------------------------------------------

def eval_model_on_treloar(model_cfg, cond_modes, n_samples=50, device='cuda', *,
                          n_steps=50, smooth_sigma=0.0, deconv_lambda=0.0,
                          readout_t=None, treloar=None):
    """Evaluate a model (NN or flow) on Treloar data with given conditioning.

    Flow sampler options: ``n_steps`` (default 50; legacy 20), ``smooth_sigma``
    (default 0.0; legacy 0.8), ``deconv_lambda``/``readout_t`` (0.0/None = off,
    bitwise legacy). ``treloar``: mode-keyed tables (default: the legacy
    module constants of validate_treloar).
    """
    from validate_treloar import (TRELOAR_UNIAXIAL, TRELOAR_EQUIBIAXIAL, TRELOAR_PURE_SHEAR,
                                  compute_stress_predictions)
    if treloar is None:
        uni, ps, equi = TRELOAR_UNIAXIAL, TRELOAR_PURE_SHEAR, TRELOAR_EQUIBIAXIAL
    else:
        uni, ps, equi = treloar["uniaxial"], treloar["pure_shear"], treloar["equibiaxial"]
    experiment_data = []
    if 'uniaxial' in cond_modes:
        i = np.arange(0, len(uni["stretch"]), 3)
        experiment_data.append({"mode": "uniaxial", "stretch": uni["stretch"][i],
                                "stress": uni["stress"][i], "stress_type": "nominal"})
    if 'pure_shear' in cond_modes:
        i = np.arange(0, len(ps["stretch"]), 3)
        experiment_data.append({"mode": "pure_shear", "stretch": ps["stretch"][i],
                                "stress": ps["stress"][i], "stress_type": "nominal"})
    if 'equibiaxial' in cond_modes:
        i = np.arange(0, len(equi["stretch"]), 3)
        experiment_data.append({"mode": "equibiaxial", "stretch": equi["stretch"][i],
                                "stress": equi["stress"][i], "stress_type": "nominal"})
    if len(experiment_data) == 1:
        experiment_data = experiment_data[0]

    if model_cfg["type"] == "flow":
        from generate_flow import generate_ensemble
        results = generate_ensemble(
            checkpoint_path=model_cfg["checkpoint"], db_path=model_cfg["db_path"],
            experiment_data=experiment_data, n_samples=n_samples,
            sampling_method='conditioned', n_steps=n_steps,
            projection_mode='relaxed', projection_alpha_min=0.3, projection_alpha_max=1.0,
            final_hard_obs=True, smooth_sigma=smooth_sigma, device=device, verbose=False,
            deconv_lambda=deconv_lambda, readout_t=readout_t,
        )
        W_all = results["W_all"]
        mask = results["mask"]
        X1_2d, X2_2d = results["I1_2d"], results["I2_2d"]
        mu0 = results["observations"]["mu0"]
    elif model_cfg["type"] == "nn":
        model, norm_params = load_nn_baseline(model_cfg["checkpoint"], device=device, db_path=model_cfg["db_path"])
        obs = build_obs_grid(experiment_data, model_cfg["db_path"], norm_params)
        db = np.load(model_cfg["db_path"])
        mask = db["admissibility_mask"]
        X1_2d, X2_2d = db["I1_2d"], db["I2_2d"]
        mu0 = obs["mu0"]
        obs_6ch = None
        if int(norm_params.get("in_channels", 4)) == 8:
            obs_6ch = stress_obs_channels(experiment_data, mu0, db["I1_grid"], db["I2_grid"], mask,
                                          norm_params.get("representation") or "principal_stretch")
        W_pred = nn_predict(model, norm_params, obs["obs_W_2d"], obs["obs_mask_2d"],
                            mask.astype(np.float32), mu0, device=device, obs_6ch=obs_6ch)
        W_all = np.array([W_pred])  # deterministic → "ensemble" of size 1
    else:
        raise ValueError(f"Unknown model type: {model_cfg['type']}")

    rep = model_cfg.get("representation", "principal_stretch")
    eval_data = {}
    for name, data, key in [("Uniaxial", uni, "uniaxial"),
                            ("Pure Shear", ps, "pure_shear"),
                            ("Equibiaxial", equi, "equibiaxial")]:
        lam_eval = data["stretch"][data["stretch"] >= 1.1]
        P_true = data["stress"][data["stretch"] >= 1.1]
        P_ens = []
        mesh_failures = 0
        for W_2d in W_all:
            P, info = compute_stress_predictions(W_2d / mu0, X1_2d, X2_2d, mask, lam_eval,
                                                 mode=key, representation=rep, return_info=True)
            mesh_failures += int(info["mesh_failed"])
            P_ens.append(P * mu0)
        P_ens = np.array(P_ens)
        P_mean = np.nanmean(P_ens, axis=0)
        P_std = np.nanstd(P_ens, axis=0) if len(P_ens) > 1 else np.zeros_like(P_mean)
        valid = np.isfinite(P_mean)
        # A member that is non-finite where another one is finite (a failed
        # mesh, a NaN surface) is not silently dropped from the mean: the
        # metrics are unavailable (NaN), as in experiment_v2.ensemble_metrics.
        invalid_members = int(np.sum(~np.all(np.isfinite(P_ens[:, valid]), axis=1)))
        if invalid_members:
            print(f"  WARNING: {name}: {invalid_members} of {len(P_ens)} member(s) non-finite "
                  f"at scored points ({mesh_failures} mesh failure(s)); E_P not computed")
            valid = np.zeros_like(valid)
        P_scale = max(np.abs(P_true[valid]).max(), 1e-8) if valid.any() else 1.0
        E_P_max = float(np.max(np.abs(P_mean[valid] - P_true[valid])) / P_scale) if valid.any() else float('nan')
        E_P_mean = float(np.mean(np.abs(P_mean[valid] - P_true[valid])) / P_scale) if valid.any() else float('nan')
        eval_data[name] = {"lam": lam_eval, "P_true": P_true,
                           "P_mean": P_mean, "P_std": P_std,
                           "E_P_max": E_P_max, "E_P_mean": E_P_mean,
                           "invalid_members": invalid_members, "mesh_failures": mesh_failures}
    return eval_data


def legacy_treloar_tables(which, subset, db_path):
    """Treloar tables of the legacy protocol: the in-grid primary points of the
    database's grid ('grid') or the fixed MODEL_GRID subsets ('legacy')."""
    if which != "primary" or subset == "legacy":
        return treloar_dict(which)
    with np.load(str(db_path), allow_pickle=False) as db:
        return treloar_dict(which, grid={k: db[k] for k in ("I1_grid", "I2_grid", "admissibility_mask")})


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "cv":
        return cv_main(argv[1:])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description="Legacy in-sample comparison; see the module docstring "
                                            "('cv' subcommand for the manuscript protocol).")
    p.add_argument("--flow_checkpoint", default="../artifacts/flow_checkpoints_treloar_principal/checkpoint_best.pt")
    p.add_argument("--nn_checkpoint", default="../artifacts/nn_baseline_treloar_principal/checkpoint_best.pt")
    p.add_argument("--db_path", default="../hyperelastic_database/treloar_principal_database/hyperelastic_db.npz")
    p.add_argument("--output_dir", default="../artifacts/nn_vs_flow_comparison")
    p.add_argument("--n_samples", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n_steps", type=int, default=50,
                   help="Flow ODE steps per sample (default 50; legacy 20).")
    p.add_argument("--smooth_sigma", type=float, default=0.0,
                   help="Gaussian post-smoothing of each flow sample (default 0.0; legacy 0.8).")
    p.add_argument("--deconv_lambda", type=lambda v: v if v == "auto" else float(v), default=0.0,
                   help="Sampler deconvolution of the H1 velocity penalty (0 = off, default).")
    p.add_argument("--readout_t", type=float, default=None,
                   help="Endpoint readout time, e.g. 0.96 (None = off, default).")
    p.add_argument("--treloar_data", choices=("primary", "legacy_synthetic"), default="primary",
                   help="Treloar tables: primary 1944 in-grid points (default) or the "
                        "pre-2026-09-25 invented arrays (legacy).")
    p.add_argument("--treloar_subset", choices=("grid", "legacy"), default="grid",
                   help="primary points inside --db_path's grid (default) or the fixed MODEL_GRID "
                        "subsets (13 / 14 / 12 points; the pre-2026-09-27 behaviour)")
    args = p.parse_args(argv)
    os.makedirs(args.output_dir, exist_ok=True)
    tre = legacy_treloar_tables(args.treloar_data, args.treloar_subset, args.db_path)
    flow_opts = dict(n_steps=args.n_steps, smooth_sigma=args.smooth_sigma,
                     deconv_lambda=args.deconv_lambda, readout_t=args.readout_t,
                     treloar=tre)

    models = [
        {"name": "NN baseline (deterministic)", "short": "nn", "type": "nn",
         "checkpoint": args.nn_checkpoint, "db_path": args.db_path,
         "representation": "principal_stretch"},
        {"name": "Flow matching (generative, λ1λ3)", "short": "flow", "type": "flow",
         "checkpoint": args.flow_checkpoint, "db_path": args.db_path,
         "representation": "principal_stretch"},
    ]
    scenarios = [
        ("uni_only", ["uniaxial"], "Uniaxial only"),
        ("uni_ps", ["uniaxial", "pure_shear"], "Uniaxial + Pure Shear"),
        ("all3", ["uniaxial", "pure_shear", "equibiaxial"], "All 3 modes"),
    ]

    all_results = {}
    for scen_key, cond_modes, scen_title in scenarios:
        print(f"\n{'='*70}\nScenario: {scen_title}\n{'='*70}")
        scen_res = {}
        for m in models:
            print(f"  {m['name']}...")
            try:
                eval_data = eval_model_on_treloar(m, cond_modes, args.n_samples, args.device,
                                                  **flow_opts)
                scen_res[m["short"]] = {"name": m["name"], "eval_data": eval_data}
                for mode, d in eval_data.items():
                    print(f"    {mode}: E_P_max={d['E_P_max']:.4f}, E_P_mean={d['E_P_mean']:.4f}")
            except Exception as e:
                print(f"    FAILED: {e}")
                import traceback; traceback.print_exc()
                scen_res[m["short"]] = {"name": m["name"], "error": str(e)}
        all_results[scen_key] = scen_res

    # Save JSON (the run configuration under "config"; one key per scenario)
    summary = {"config": {
        "protocol": "legacy_in_sample", "n_samples": int(args.n_samples), "n_steps": int(args.n_steps),
        "smooth_sigma": float(args.smooth_sigma), "deconv_lambda": args.deconv_lambda,
        "readout_t": args.readout_t, "s3_mode": None, "s3_symmetrize": False,
        "corrector_backend": "none", "treloar_data": args.treloar_data,
        "treloar_subset": args.treloar_subset,
        "flow_checkpoint": args.flow_checkpoint, "nn_checkpoint": args.nn_checkpoint,
        "db_path": args.db_path,
    }}
    for scen_key, _, scen_title in scenarios:
        summary[scen_key] = {"title": scen_title, "models": {}}
        for m_short, m_res in all_results[scen_key].items():
            if "error" in m_res:
                summary[scen_key]["models"][m_short] = {"error": m_res["error"]}
            else:
                summary[scen_key]["models"][m_short] = {
                    "name": m_res["name"],
                    "metrics": {mode: {"E_P_max": d["E_P_max"], "E_P_mean": d["E_P_mean"],
                                       "invalid_members": d["invalid_members"],
                                       "mesh_failures": d["mesh_failures"]}
                                for mode, d in m_res["eval_data"].items()},
                }
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Plot: 3 rows (scenarios) × 4 cols (3 modes + summary bar)
    fig, axes = plt.subplots(3, 4, figsize=(24, 14))
    colors = {"nn": "#E67E22", "flow": "#E53935"}
    styles = {"nn": "--", "flow": "-"}
    mode_order = [("Uniaxial", "uniaxial"), ("Pure Shear", "pure_shear"), ("Equibiaxial", "equibiaxial")]
    mode_data_map = {"Uniaxial": tre["uniaxial"], "Pure Shear": tre["pure_shear"],
                     "Equibiaxial": tre["equibiaxial"]}

    for row_i, (scen_key, _, scen_title) in enumerate(scenarios):
        scen_res = all_results[scen_key]
        for col_i, (mode_name, mode_key) in enumerate(mode_order):
            ax = axes[row_i, col_i]
            md = mode_data_map[mode_name]
            ax.scatter(md["stretch"], md["stress"], c='black', s=25, zorder=5, label='Treloar data')

            for m_short in ["nn", "flow"]:
                if m_short not in scen_res or "error" in scen_res[m_short]:
                    continue
                d = scen_res[m_short]["eval_data"].get(mode_name)
                if d is None:
                    continue
                vp = np.isfinite(d["P_mean"])
                # 95% CI (only meaningful for flow matching's ensemble)
                if d["P_std"].max() > 1e-10:
                    ax.fill_between(
                        d["lam"][vp],
                        (d["P_mean"] - 1.96 * d["P_std"])[vp],
                        (d["P_mean"] + 1.96 * d["P_std"])[vp],
                        alpha=0.18, color=colors[m_short], linewidth=0,
                    )
                ax.plot(d["lam"][vp], d["P_mean"][vp], color=colors[m_short],
                        linestyle=styles[m_short], linewidth=2,
                        label=f"{scen_res[m_short]['name']} (E_P={d['E_P_max']:.2f})")
            ax.set_xlabel('Stretch'); ax.set_ylabel('Nominal stress (MPa)')
            ax.set_title(f"{mode_name}\n{scen_title}", fontsize=11, fontweight='bold' if row_i == 0 else 'normal')
            ax.legend(fontsize=7, loc='upper left')
            ax.grid(alpha=0.3)

        # Summary bar chart
        ax = axes[row_i, 3]
        modes_short = ["Uniaxial", "Pure Shear", "Equibiaxial"]
        x = np.arange(3)
        bw = 0.35
        for mi, m_short in enumerate(["nn", "flow"]):
            if m_short in scen_res and "error" not in scen_res[m_short]:
                vals = [scen_res[m_short]["eval_data"].get(m, {}).get("E_P_max", np.nan) for m in modes_short]
                vals = [v if not np.isnan(v) else 0 for v in vals]
                ax.bar(x + (mi - 0.5) * bw, vals, bw, label=scen_res[m_short]["name"],
                       color=colors[m_short])
        ax.set_xticks(x); ax.set_xticklabels(modes_short, rotation=20)
        ax.set_ylabel('E_P (max rel. error)'); ax.set_title(f'Summary: {scen_title}',
                                                              fontsize=10, fontweight='bold')
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis='y')

    fig.suptitle('NN baseline vs Flow matching (both trained on Treloar λ1-λ3 database)',
                 fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'nn_vs_flow.png'),
                dpi=130, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {args.output_dir}/nn_vs_flow.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
