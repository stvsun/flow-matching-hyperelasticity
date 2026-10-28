"""
Conditional generation of hyperelastic models via flow matching.

Pipeline:
  1. Load trained flow matching checkpoint
  2. Convert experimental data to grid observations
  3. Generate ensemble of W(I1, I2) landscapes via conditioned ODE sampling
  4. Filter for admissibility (incl. gradient monotonicity)
  5. Export as constitutive meshes

Usage:
    python generate_flow.py \
        --checkpoint flow_checkpoints/checkpoint_best.pt \
        --db_path hyperelastic_database/hyperelastic_db.npz \
        --experiment data/uniaxial_test.csv \
        --mode uniaxial \
        --n_samples 200 \
        --output_dir generated_models/

Grid identity (2026-09-25): load_checkpoint attaches the checkpoint's grid
record to the returned model (``model.checkpoint_grid``,
grid_identity.checkpoint_grid_record) and generate_ensemble compares it with
the grid of ``db_path`` before sampling: a checkpoint trained on another grid
raises grid_identity.GridMismatchError unless ``allow_grid_change=True``
(CLI --allow_grid_change); legacy checkpoints without a grid signature are
compared through their inferred linear axes (or their grid size only) and
warn. The outcome is recorded in sampling_config["grid_check"].
"""

import argparse
import os
import json
import warnings
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from experimental_data import ExperimentalDataConverter, load_experiment_csv
from mesh_output import (
    build_constitutive_mesh,
    build_structured_mesh,
    save_mesh_ply,
    save_mesh_vtk,
    save_mesh_npz,
    compute_stress_from_W_grid,
)
from flow_utils import denormalize_W, infer_representation  # noqa: F811 — replaces local definition
from admissibility import (
    smooth_within_domain,
    path_neighbourhood_mask,
    check_baker_ericksen as _check_baker_ericksen_vectorized,
    check_gradient_monotonicity as _check_gradient_monotonicity_vectorized,
    filter_admissibility,
    resolve_path_roi_metric,
)


# ============================================================
# Model loading
# ============================================================

def infer_checkpoint_config(ckpt):
    """
    Self-describing view of a checkpoint: input channels, stress-conditioning
    flag, representation and class-conditioning settings. Values recorded in
    ``flow_config`` (schema >= 2) win; otherwise they are inferred from the
    state dict (conv-1 weight shape, class embedding presence) and left as
    None where nothing can be inferred.
    """
    state = ckpt.get("ema_model_state") or ckpt.get("model_state") or {}
    flow_cfg = ckpt.get("flow_config", {}) or {}
    conv1_weight = None
    for k, v in state.items():
        if k.endswith("conv_in.weight") or k.endswith("input_conv.weight") \
                or k == "conv1.weight" or k.endswith("encoder.0.weight"):
            conv1_weight = v; break
    if conv1_weight is None:
        for k, v in state.items():
            if getattr(v, "ndim", 0) == 4 and v.shape[-1] == 3 and v.shape[-2] == 3 \
                    and v.shape[0] == 64:
                conv1_weight = v; break
    inferred_in = int(conv1_weight.shape[1]) if conv1_weight is not None else 4
    use_coord_conv = flow_cfg.get("use_coord_conv")
    if use_coord_conv is None:
        use_coord_conv = (inferred_in in (6, 10))
    use_coord_conv = bool(use_coord_conv)
    in_channels = int(flow_cfg.get("in_channels") or (inferred_in - 2 if use_coord_conv else inferred_in))
    use_stress_obs = flow_cfg.get("use_stress_obs")
    if use_stress_obs is None:
        use_stress_obs = (in_channels == 8)
    cond_cfg = flow_cfg.get("conditioning") or {}
    stress_transform = (
        flow_cfg.get("stress_transform")
        or cond_cfg.get("stress_transform")
        or "none"
    )
    has_class_embed_weight = any(k.endswith("class_embed.weight") for k in state.keys())
    use_class_cond = bool(flow_cfg.get("use_class_cond", has_class_embed_weight))
    cfg = {
        "in_channels": in_channels,
        "use_stress_obs": bool(use_stress_obs),
        "use_coord_conv": use_coord_conv,
        "stress_transform": str(stress_transform),
        "representation": flow_cfg.get("representation"),
        "use_class_cond": use_class_cond,
        "num_classes": int(flow_cfg.get("num_classes") or 14) if use_class_cond else None,
        "null_class_id": (int(flow_cfg.get("null_class_id") or (int(flow_cfg.get("num_classes") or 14) - 1))
                          if use_class_cond else None),
        "checkpoint_schema_version": int(flow_cfg.get("checkpoint_schema_version", 1) or 1),
        "physics_loss_space": flow_cfg.get("physics_loss_space"),
        "loss_weights": flow_cfg.get("loss_weights"),
    }
    return cfg


def load_checkpoint(checkpoint_path, device='cpu', db_path=None, allow_grid_change=False):
    """Load trained flow matching model from checkpoint.

    Reads the configuration through ``infer_checkpoint_config`` so both
    4-channel (legacy W-conditioning) and 8-channel (stress-conditioning)
    checkpoints, with or without recorded metadata, load transparently.
    The EMA weights (``ema_model_state``) are loaded; a checkpoint without
    them falls back to ``model_state`` with a warning.

    The checkpoint's grid record is attached as ``model.checkpoint_grid``
    (grid_identity.checkpoint_grid_record). With ``db_path`` the grid is
    also checked against that database right away (check_model_grid; raises
    grid_identity.GridMismatchError unless ``allow_grid_change``; the result
    is ``model.grid_check``). Default None: no check here (generate_ensemble
    checks before sampling).
    """
    from flow_unet import SimpleUNet2D
    from flow_matching import FlowMatchingScheduler

    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        ckpt = torch.load(checkpoint_path, map_location=device)
    ccfg = infer_checkpoint_config(ckpt)
    in_channels = ccfg["in_channels"]
    use_class_cond = ccfg["use_class_cond"]
    cls_kwargs = ({"num_classes": ccfg["num_classes"], "null_class_idx": ccfg["null_class_id"]}
                  if use_class_cond else {})

    model = SimpleUNet2D(
        in_channels=in_channels, out_channels=1, time_dim=256, dropout=0.0,
        use_coord_conv=ccfg.get("use_coord_conv", False),
        **cls_kwargs,
    ).to(device)
    state = ckpt.get("ema_model_state")
    if not state:
        state = ckpt.get("model_state")
        if not state:
            raise KeyError(f"{checkpoint_path}: no ema_model_state or model_state in the checkpoint")
        warnings.warn(f"{checkpoint_path}: no ema_model_state; loading the non-EMA weights "
                      "(model_state)", stacklevel=2)
    model.load_state_dict(state)
    model.eval()
    # Grid identity of the checkpoint (compared with the database grid by
    # generate_ensemble / check_model_grid); a plain attribute, no effect on
    # the network.
    from grid_identity import checkpoint_grid_record
    model.checkpoint_grid = checkpoint_grid_record(ckpt)
    if db_path is not None:
        with np.load(str(db_path)) as db:
            model.grid_check = check_model_grid(model, checkpoint_path, db, db_path,
                                                allow_grid_change=allow_grid_change)

    scheduler = FlowMatchingScheduler(device=device)
    norm_params = dict(ckpt["norm_params"])
    norm_params["in_channels"] = in_channels
    norm_params["use_stress_obs"] = ccfg["use_stress_obs"]
    norm_params["use_coord_conv"] = ccfg.get("use_coord_conv", False)
    norm_params["stress_transform"] = ccfg.get("stress_transform", "none")
    norm_params["use_class_cond"] = use_class_cond
    if ccfg["representation"] is not None:
        norm_params["representation"] = ccfg["representation"]
    if use_class_cond:
        norm_params["num_classes"] = ccfg["num_classes"]
        norm_params["null_class_id"] = ccfg["null_class_id"]
    if ccfg["checkpoint_schema_version"] >= 2:
        print(f"[checkpoint] schema v{ccfg['checkpoint_schema_version']}: "
              f"in_channels={in_channels}, stress_obs={ccfg['use_stress_obs']}, "
              f"coord_conv={ccfg.get('use_coord_conv', False)}, "
              f"stress_transform={ccfg.get('stress_transform', 'none')}, "
              f"representation={ccfg['representation']}, loss_space={ccfg['physics_loss_space']}")
    return model, scheduler, norm_params


# Velocity penalties recorded beside lambda_smooth in flow_config.loss_weights
# (train_flow_remote.py:774-776). The quadratic ones (compute_stress_loss,
# compute_ref_loss, compute_isotropy_eq_loss in train_flow.py) move the
# loss-optimal velocity away from (I + lambda G)^-1 u, so the smoothness
# deconvolution alone no longer inverts it; the hinge ones are inactive
# wherever the reconstructed endpoint already satisfies their constraint.
DECONV_QUADRATIC_PENALTIES = ("lambda_stress", "lambda_ref", "lambda_isotropy_eq")
DECONV_HINGE_PENALTIES = ("lambda_convex", "lambda_path_convex", "lambda_stress_mono_l1")


def deconv_lambda_from_loss_weights(weights, source="checkpoint"):
    """``deconv_lambda='auto'``: the ``lambda_smooth`` recorded in a
    checkpoint's ``flow_config.loss_weights``, refused where it is not the
    exact inverse.

    Raises ValueError when ``lambda_smooth`` is not recorded, or when a
    quadratic velocity penalty (``DECONV_QUADRATIC_PENALTIES``) is nonzero:
    e.g. with ``lambda_stress`` = mu (train_flow.py compute_stress_loss, same
    masked differences and normalisation as the smoothness term) the training
    optimum is v = (I + (lambda + mu) G)^-1 (I + mu G) u, and applying
    (I + lambda G) over-corrects (VandV/test_sampler_deconv.py, 20 x 20 mask,
    lambda = 0.1: relative error 0.158 -> 0.087 at mu = 0.1, but
    0.054 -> 0.253 at mu = 1, worse than no deconvolution).
    Pass deconv_lambda as a number to override. Nonzero hinge penalties
    (``DECONV_HINGE_PENALTIES``) only raise a warning.
    """
    weights = dict(weights or {})
    if "lambda_smooth" not in weights:
        raise ValueError(
            f"{source} does not record loss_weights.lambda_smooth; "
            "pass deconv_lambda explicitly (the training default is 0.1).")
    lam = float(weights["lambda_smooth"])
    quad = {k: float(weights[k]) for k in DECONV_QUADRATIC_PENALTIES
            if float(weights.get(k) or 0.0) != 0.0}
    if quad:
        raise ValueError(
            f"{source} was trained with {quad} beside lambda_smooth={lam:g}; these quadratic "
            "velocity penalties shift the loss-optimal velocity and (I + lambda G) is not its "
            "inverse (with lambda_stress = mu: u = (I + mu G)^-1 (I + (lambda + mu) G) v). "
            "deconv_lambda='auto' refuses such checkpoints; pass a number (0 = off) to override.")
    hinge = {k: float(weights[k]) for k in DECONV_HINGE_PENALTIES
             if float(weights.get(k) or 0.0) != 0.0}
    if hinge and lam > 0:
        warnings.warn(
            f"{source}: deconv_lambda='auto' inverts only lambda_smooth={lam:g}; the hinge "
            f"penalties {hinge} also acted on the velocity in training and are not undone.",
            stacklevel=2)
    return lam


def checkpoint_lambda_smooth(checkpoint_path):
    """The ``--lambda_smooth`` a checkpoint was trained with (flow_config
    schema >= 2 records it under ``loss_weights``), checked by
    :func:`deconv_lambda_from_loss_weights`. Raises ValueError for
    checkpoints that do not record it (e.g. the shipped stage-3 checkpoint,
    trained with the default 0.1; pass the number explicitly then) and for
    checkpoints trained with a quadratic velocity penalty the deconvolution
    does not invert."""
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 1.13 has no weights_only argument
        ckpt = torch.load(checkpoint_path, map_location="cpu")
    weights = (ckpt.get("flow_config") or {}).get("loss_weights") or {}
    return deconv_lambda_from_loss_weights(weights, source=str(checkpoint_path))


def warn_explicit_deconv_mismatch(checkpoint_path, deconv_lambda):
    """A numeric ``deconv_lambda`` > 0 is taken as given, but if the
    checkpoint records a different ``loss_weights.lambda_smooth`` (e.g. a
    fine-tune with --lambda_smooth 0, which has no H1 shrinkage to undo) a
    warning names both values. Checkpoints that cannot be read or record
    nothing are skipped silently. Returns the recorded value or None."""
    if not deconv_lambda:
        return None
    try:
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:  # torch < 1.13
            ckpt = torch.load(checkpoint_path, map_location="cpu")
        weights = (ckpt.get("flow_config") or {}).get("loss_weights") or {}
    except Exception:
        return None
    if "lambda_smooth" not in weights:
        return None
    recorded = float(weights["lambda_smooth"])
    if recorded != float(deconv_lambda):
        warnings.warn(
            f"{checkpoint_path}: deconv_lambda={float(deconv_lambda):g} but the checkpoint was "
            f"trained with lambda_smooth={recorded:g}"
            + (" (no smoothness shrinkage to undo; deconvolution would sharpen the learned "
               "velocity)" if recorded == 0.0 else "")
            + "; deconv_lambda='auto' uses the recorded value.", stacklevel=3)
    return recorded


def check_model_grid(model, checkpoint_path, db, db_path=None, allow_grid_change=False):
    """Compare the grid a checkpoint was trained on with the database grid.

    ``model``: as returned by load_checkpoint (its ``checkpoint_grid``
    record); a model without one (e.g. a stub loader) falls back to reading
    ``checkpoint_path``; if that is not a readable checkpoint the grid is
    not checked (warning). ``db``: open npz of the database. Raises
    grid_identity.GridMismatchError on a mismatch unless
    ``allow_grid_change``. Returns the JSON-safe record stored in
    sampling_config["grid_check"].
    """
    from grid_identity import (check_checkpoint_grid, db_grid_record, db_normalization_fn,
                               load_checkpoint_grid_record)
    rec = getattr(model, "checkpoint_grid", None)
    if rec is None and checkpoint_path is not None and os.path.isfile(str(checkpoint_path)):
        try:
            rec = load_checkpoint_grid_record(checkpoint_path)
        except Exception as exc:        # not a torch checkpoint (stubs)
            warnings.warn(f"{checkpoint_path}: grid record unreadable ({type(exc).__name__}); "
                          "the database grid was not checked", stacklevel=2)
    db_rec = db_grid_record(db, None if db_path is None else os.path.dirname(str(db_path)))
    if rec is None:
        warnings.warn(f"{checkpoint_path}: no grid record available; the database grid was not "
                      "checked", stacklevel=2)
        return {"status": "unchecked", "source": "unavailable", "allowed": False,
                "checkpoint_signature": None, "db_signature": db_rec["signature"]}
    # the database's W normalization identifies a legacy checkpoint's training
    # data (grid_identity: status 'normalization'); read only when needed
    res = check_checkpoint_grid(rec, db_rec, allow_grid_change=allow_grid_change,
                                label=f"checkpoint {checkpoint_path}",
                                flag="allow_grid_change=True (CLI --allow_grid_change)",
                                db_normalization=db_normalization_fn(db))
    return {"status": res["status"], "source": res["source"], "allowed": bool(res["allowed"]),
            "reasons": list(res["reasons"]), "checkpoint_signature": rec.get("signature"),
            "db_signature": db_rec["signature"]}


ROI_LAM_MAX = 3.5
ROI_BE_MAX_FRAC = 0.01


def admissibility_views(W_physical, mask, I1_flat, I2_flat, I1_2d, I2_2d, representation,
                        legacy_filter=False, roi_metric=None):
    """The two admissibility views of generate_ensemble: the strict filter
    (every admissible pixel) and the loading-path view (Baker-Ericksen only
    on admissibility.path_neighbourhood_mask(lam_max=ROI_LAM_MAX), a fraction
    ROI_BE_MAX_FRAC of violating pixels tolerated). ``roi_metric`` sets the
    width of that region: None (default) = the representation's default,
    'log' for principal stretches (log-stretch radius, the same physical
    region on every grid: 990 of 4022 px on the shipped grid), 'px' = the
    pre-2026-09-25 region (6 median grid steps: 1086 px there), bit for bit.
    Returns (valid_idx, filter_stats, roi_idx, roi_stats); roi_stats["roi"]
    records n_pixels, lam_max and the metric used."""
    valid_idx, filter_stats = filter_admissibility(
        W_physical, mask, I1_flat, I2_flat,
        check_gradient_monotonicity=(True if legacy_filter else None),
        representation=representation, legacy=legacy_filter,
        X1_2d=I1_2d, X2_2d=I2_2d,
    )
    roi_idx, roi_stats = filter_admissibility(
        W_physical, mask, I1_flat, I2_flat,
        check_gradient_monotonicity=(True if legacy_filter else None),
        representation=representation, legacy=legacy_filter,
        X1_2d=I1_2d, X2_2d=I2_2d, roi_lam_max=ROI_LAM_MAX,
        roi_metric=resolve_path_roi_metric(roi_metric, representation),
        be_max_frac=ROI_BE_MAX_FRAC)
    return valid_idx, filter_stats, roi_idx, roi_stats


def _experiment_list(experiment_data):
    """``experiment_data`` (one test dict or a list of them) as a list; raises
    ValueError for anything else or a mode outside stress_formulas.MODES."""
    from stress_formulas import MODES
    if isinstance(experiment_data, dict):
        exp_list = [experiment_data]
    elif isinstance(experiment_data, list) and experiment_data:
        exp_list = experiment_data
    else:
        raise ValueError("experiment_data must be a test dict or a non-empty list of test dicts "
                         f"(mode, stretch, stress[, stress_type]), got {type(experiment_data).__name__}")
    for k, d in enumerate(exp_list):
        if not isinstance(d, dict):
            raise ValueError(f"experiment_data[{k}] must be a dict, got {type(d).__name__}")
        if d.get("mode") not in MODES:
            raise ValueError(f"experiment_data[{k}]: unknown mode {d.get('mode')!r}; "
                             f"expected one of {MODES}")
    return exp_list


def _nominal_targets(experiment_data):
    """Conditioning points of ``experiment_data`` as nominal-stress targets
    ``{mode: {"stretch", "stress"}}`` (Cauchy data converted, tests of the
    same mode concatenated): the corrector targets and the stress
    observations of 8-channel checkpoints."""
    from experimental_data import cauchy_stress_to_nominal
    exp_list = experiment_data if isinstance(experiment_data, list) else [experiment_data]
    targets = {}
    for d in exp_list:
        lam = np.asarray(d["stretch"], dtype=np.float64)
        P = np.asarray(d["stress"], dtype=np.float64)
        if d.get("stress_type", "nominal") == "cauchy":
            P = cauchy_stress_to_nominal(lam, P, mode=d["mode"])
        if d["mode"] in targets:
            lam = np.concatenate([targets[d["mode"]]["stretch"], lam])
            P = np.concatenate([targets[d["mode"]]["stress"], P])
        targets[d["mode"]] = {"stretch": lam, "stress": P}
    return targets


# ============================================================
# Main generation
# ============================================================

def generate_ensemble(
    checkpoint_path,
    db_path,
    experiment_data,
    n_samples=200,
    sampling_method='conditioned',
    guidance_scale=2.0,
    n_steps=20,
    projection_mode='relaxed',
    projection_alpha_schedule='quadratic',
    projection_alpha_power=2.0,
    projection_alpha_min=0.3,
    projection_alpha_max=1.0,
    final_hard_obs=True,
    smooth_sigma=0.0,
    device='cuda',
    verbose=True,
    # Convexity projection (applied after each ODE step)
    use_convexity_projection=False,
    convexity_alpha_max=0.5,
    # Stage 4: class-conditional inference
    class_id=None,
    cfg_w_class=None,
    # Audit fixes
    legacy_filter=False,
    mu0_method="nh_fit",
    mu0_override=None,
    mask_initial_noise=True,
    # Sampler deconvolution / endpoint readout, post-sample corrector
    deconv_lambda=0.0,
    readout_t=None,
    corrector_backend='none',
    corrector_options=None,
    # Grid identity (2026-09-25)
    allow_grid_change=False,
    # Loading-path admissibility view (2026-09-25 review)
    roi_metric=None,
    # Reproducibility (2026-10-15)
    seed=None,
):
    """
    Generate an ensemble of hyperelastic models from sparse experiments.

    Args:
        checkpoint_path: path to flow matching checkpoint
        db_path: path to hyperelastic_db.npz
        experiment_data: dict or list of dicts with test data
        n_samples: number of ensemble members
        sampling_method: 'conditioned', 'cfg', 'cfg_conditioned', or 'euler'
        guidance_scale: CFG guidance strength
        n_steps: ODE integration steps (default 10)
        projection_mode: observation projection mode for conditioned samplers
        projection_alpha_schedule: alpha schedule for relaxed projection
        projection_alpha_power: exponent for quadratic alpha schedule
        projection_alpha_min: minimum alpha value
        projection_alpha_max: maximum alpha value
        final_hard_obs: hard-enforce observations at final step
        smooth_sigma: in-domain Gaussian smoothing of the physical W after
            sampling. Default 0.0 (off: the published runs used 0 and the
            smoothing raises held-out synthetic error 3.09 -> 4.64 %);
            legacy value 0.8.
        device: 'cuda' or 'cpu'
        deconv_lambda: sampler smoothness deconvolution (see
            ``flow_matching.smoothness_deconvolution``): the checkpoint's
            ``lambda_smooth`` (training default 0.1, must be >= 0), or 'auto'
            to read it from the checkpoint's flow_config (schema >= 2; refused
            when a quadratic velocity penalty such as lambda_stress was also
            active, see :func:`deconv_lambda_from_loss_weights`). Default and
            legacy 0.0 (off, bitwise the old sampler).
        readout_t: endpoint readout time t_r (e.g. 0.96): integrate to t_r and
            finish with x1 = x(t_r) + (1 - t_r) v. Default and legacy None.
        corrector_backend: 'none' (default and legacy: no corrector here),
            'mesh_ls', 'mesh' or 'bilinear'. Anything but 'none' runs
            ``inference_corrector.apply_inference_corrector`` on the physical
            ensemble (after smoothing, before the admissibility filter) with
            the conditioning points of ``experiment_data`` as nominal-stress
            targets; pipelines that S3-symmetrise first (generate_rubber_ensemble)
            should keep 'none' here and call the corrector after S3.
        corrector_options: extra keyword arguments for the corrector
            (e.g. {"ls_rho": 1e4}); JSON-serialisable values only.
        allow_grid_change: default False: a checkpoint trained on another
            grid than ``db_path``'s (grid_identity) raises
            GridMismatchError before sampling; True samples anyway (warns;
            recorded in sampling_config["grid_check"]).
        roi_metric: width of the loading-path region of the second
            admissibility view (roi_indices / filter_stats_roi, see
            admissibility_views): None (default) = 'log' for principal
            stretches ('px' for invariants), 'log' or 'px' (legacy: the
            region before 2026-09-25, bit for bit). Recorded as
            sampling_config["roi_metric"].
        seed: None (default: the global torch / numpy random state as the
            caller left it, as before) or an int: torch.manual_seed(seed)
            (every device) and np.random.seed(seed) before the checkpoint is
            loaded, i.e. the same as seeding both right before the call (the
            convention of generate_rubber_ensemble --seed and
            gen_fig7_flow_samples). Recorded as sampling_config["seed"].

    ``experiment_data`` is checked before anything is loaded: a dict or a
    non-empty list of dicts whose modes are in stress_formulas.MODES, else
    ValueError. 8-channel (stress-conditioned) checkpoints receive the same
    nominal stresses as the mu0 estimate and the corrector (Cauchy data
    divided by the stretch, tests of one mode concatenated).

    Returns:
        results: dict with generated models and statistics
    """
    assert HAS_TORCH, "PyTorch required for generation"

    deconv_lambda_requested = deconv_lambda if isinstance(deconv_lambda, str) else float(deconv_lambda)
    if isinstance(deconv_lambda, str):
        if deconv_lambda != "auto":
            raise ValueError("deconv_lambda must be a number or 'auto'")
        deconv_lambda = checkpoint_lambda_smooth(checkpoint_path)
    deconv_lambda = float(deconv_lambda)
    if not (np.isfinite(deconv_lambda) and deconv_lambda >= 0.0):
        raise ValueError(f"deconv_lambda must be finite and >= 0, got {deconv_lambda_requested!r}")
    if not isinstance(deconv_lambda_requested, str):
        warn_explicit_deconv_mismatch(checkpoint_path, deconv_lambda)
    if readout_t is not None and not 0.0 <= float(readout_t) < 1.0:
        raise ValueError(f"readout_t must lie in [0, 1), got {readout_t!r}")
    if corrector_backend not in ("none", "mesh_ls", "mesh", "bilinear"):
        raise ValueError(f"Unknown corrector_backend: {corrector_backend!r}")
    corrector_options = dict(corrector_options or {})
    _experiment_list(experiment_data)
    if seed is not None:
        seed = int(seed)
        torch.manual_seed(seed)   # seeds the CPU and every CUDA device
        np.random.seed(seed)

    if verbose:
        print("Loading checkpoint...")
    model, scheduler, norm_params = load_checkpoint(checkpoint_path, device)

    db = np.load(db_path)
    mask = db["admissibility_mask"]
    I1_flat = db["I1_flat"]
    I2_flat = db["I2_flat"]
    I1_2d = db["I1_2d"]
    I2_2d = db["I2_2d"]
    I1_grid = db["I1_grid"]  # 1-D axes, used by stress-obs path
    I2_grid = db["I2_grid"]
    # Auto-detect grid size (64 default, 80 for log-Hencky, etc.)
    assert mask.shape[0] == mask.shape[1], f"Expected square mask, got {mask.shape}"
    GRID_SIZE = int(mask.shape[0])
    grid_check = check_model_grid(model, checkpoint_path, db, db_path,
                                  allow_grid_change=allow_grid_change)

    if verbose:
        print("Converting experimental data...")
    representation = norm_params.get("representation") or infer_representation(
        db, os.path.dirname(db_path))
    converter = ExperimentalDataConverter(db_path, norm_params, representation=representation,
                                          mu0_method=mu0_method, mu0_override=mu0_override)

    if isinstance(experiment_data, list):
        obs = converter.from_multiple_tests(experiment_data)
    elif isinstance(experiment_data, dict):
        mode = experiment_data["mode"]
        if mode == "uniaxial":
            obs = converter.from_uniaxial(
                experiment_data["stretch"],
                experiment_data["stress"],
                experiment_data.get("stress_type", "nominal"),
            )
        elif mode == "pure_shear":
            obs = converter.from_pure_shear(
                experiment_data["stretch"],
                experiment_data["stress"],
                experiment_data.get("stress_type", "nominal"),
            )
        elif mode == "equibiaxial":
            obs = converter.from_equibiaxial(
                experiment_data["stretch"],
                experiment_data["stress"],
                experiment_data.get("stress_type", "nominal"),
            )

    if verbose:
        print(f"  Observations: {obs['n_observations']} points")
        print(f"  Estimated mu0: {obs['mu0']:.4f} MPa")

    # Prepare conditioning tensors
    domain_mask_t = torch.tensor(
        mask.astype(np.float32), device=device
    ).unsqueeze(0).unsqueeze(0)

    use_stress_obs = bool(norm_params.get("use_stress_obs", False))
    if use_stress_obs:
        # Build 6-channel stress observations from the (λ, P) points of
        # experiment_data: nominal stress (Cauchy converted) and every test of
        # a mode, the same targets as the mu0 estimate and the corrector. For
        # nominal data with one test per mode this is bitwise the former
        # {mode: raw arrays} dict (before 2026-10-15 Cauchy data entered as
        # sigma/mu0 and only the last test of a mode was kept).
        from stress_obs import build_stress_obs_from_treloar
        treloar_data = _nominal_targets(experiment_data)
        obs_6ch_np = build_stress_obs_from_treloar(
            treloar_data=treloar_data,
            mu0=float(obs.get("mu0", 1.0)),
            X1_grid=I1_grid, X2_grid=I2_grid,
            mask_2d=mask,
            representation=representation,
            cond_stride=1,  # keep every point — we're already using every
                             # 3rd Treloar (if any) at the call-site
            stress_transform=norm_params.get("stress_transform", "none"),
        )
        obs_6ch_t = torch.tensor(obs_6ch_np, device=device).unsqueeze(0)
        obs_W_t = None
        obs_mask_t = None
    else:
        obs_W_t = torch.tensor(
            obs["obs_W_2d"], device=device
        ).unsqueeze(0).unsqueeze(0)

        obs_mask_t = torch.tensor(
            obs["obs_mask_2d"], device=device
        ).unsqueeze(0).unsqueeze(0)
        obs_6ch_t = None

    # Generate with mini-batching
    if verbose:
        print(f"Generating {n_samples} samples via {sampling_method} "
              f"({n_steps} ODE steps)...")
        if sampling_method in {"conditioned", "cfg_conditioned"}:
            print(
                f"  Projection: mode={projection_mode}, "
                f"schedule={projection_alpha_schedule}, "
                f"power={projection_alpha_power}, "
                f"alpha=[{projection_alpha_min}, {projection_alpha_max}], "
                f"final_hard_obs={final_hard_obs}"
            )
        if deconv_lambda or readout_t is not None:
            print(f"  Deconvolution lambda={deconv_lambda}, readout_t={readout_t}")

    gen_batch = min(32, n_samples)
    chunks = []

    # Stage 4: validate class-cond kwargs against checkpoint capability.
    use_class_cond_ckpt = bool(norm_params.get("use_class_cond", False))
    null_class_id_ckpt = norm_params.get("null_class_id")
    if class_id is not None and not use_class_cond_ckpt:
        raise ValueError(
            "class_id was passed but the checkpoint was not trained with "
            "class conditioning (flow_config.use_class_cond is False).")
    if cfg_w_class is not None and class_id is None:
        raise ValueError("cfg_w_class requires class_id to be set.")
    if cfg_w_class is not None and null_class_id_ckpt is None:
        raise ValueError(
            "cfg_w_class requires null_class_id to be saved in the "
            "checkpoint's flow_config.")

    with torch.no_grad():
        for start in range(0, n_samples, gen_batch):
            end = min(start + gen_batch, n_samples)
            B = end - start

            # Stage 4: per-batch class tensor (broadcast the scalar class_id).
            class_id_t = None
            null_class_id_t = None
            if class_id is not None:
                class_id_t = torch.full(
                    (B,), int(class_id), dtype=torch.long, device=device)
                if cfg_w_class is not None:
                    null_class_id_t = int(null_class_id_ckpt)

            shape = (B, 1, GRID_SIZE, GRID_SIZE)
            dm = domain_mask_t.expand(B, -1, -1, -1)
            if use_stress_obs:
                obs_6ch_b = obs_6ch_t.expand(B, -1, -1, -1)
                cond = torch.cat([dm, obs_6ch_b], dim=1)   # (B, 7, 64, 64)
                # Observation projection (_apply_observation_projection)
                # expects (ow, om) for a W-level hard-set of observed
                # pixels. That is meaningless in stress-obs mode because
                # we hold stress measurements, not W. Pass zeros so the
                # projection step becomes a no-op and conditioning goes
                # entirely through the model's 6-channel input.
                ow = torch.zeros(B, 1, GRID_SIZE, GRID_SIZE, device=device, dtype=dm.dtype)
                om = torch.zeros(B, 1, GRID_SIZE, GRID_SIZE, device=device, dtype=dm.dtype)
            else:
                ow = obs_W_t.expand(B, -1, -1, -1)
                om = obs_mask_t.expand(B, -1, -1, -1)
                cond = torch.cat([dm, ow, om], dim=1)

            is_first = verbose and start == 0

            if sampling_method == "conditioned":
                chunk = scheduler.conditioned_sample(
                    model, shape, cond, ow, om, dm,
                    n_steps=n_steps, method='midpoint',
                    verbose=is_first,
                    projection_mode=projection_mode,
                    projection_alpha_schedule=projection_alpha_schedule,
                    projection_alpha_power=projection_alpha_power,
                    projection_alpha_min=projection_alpha_min,
                    projection_alpha_max=projection_alpha_max,
                    final_hard_obs=final_hard_obs,
                    use_convexity_projection=use_convexity_projection,
                    convexity_alpha_max=convexity_alpha_max,
                    # Stage 4
                    class_id=class_id_t,
                    null_class_id=null_class_id_t,
                    cfg_w_class=cfg_w_class,
                    mask_initial_noise=mask_initial_noise,
                    norm_params=norm_params if use_convexity_projection else None,
                    deconv_lambda=deconv_lambda, readout_t=readout_t,
                )
            elif sampling_method == "cfg":
                if use_stress_obs:
                    null_cond = torch.cat([dm, torch.zeros_like(obs_6ch_b)], dim=1)
                else:
                    null_cond = torch.cat([dm, torch.zeros_like(ow), torch.zeros_like(om)], dim=1)
                chunk = scheduler.cfg_sample(
                    model, shape, cond, null_cond, dm,
                    guidance_scale=guidance_scale,
                    n_steps=n_steps, verbose=is_first,
                    mask_initial_noise=mask_initial_noise,
                    deconv_lambda=deconv_lambda, readout_t=readout_t,
                )
            elif sampling_method == "cfg_conditioned":
                if use_stress_obs:
                    null_cond = torch.cat([dm, torch.zeros_like(obs_6ch_b)], dim=1)
                else:
                    null_cond = torch.cat([dm, torch.zeros_like(ow), torch.zeros_like(om)], dim=1)
                chunk = scheduler.cfg_conditioned_sample(
                    model, shape, cond, null_cond, ow, om, dm,
                    guidance_scale=guidance_scale,
                    n_steps=n_steps, verbose=is_first,
                    projection_mode=projection_mode,
                    projection_alpha_schedule=projection_alpha_schedule,
                    projection_alpha_power=projection_alpha_power,
                    projection_alpha_min=projection_alpha_min,
                    projection_alpha_max=projection_alpha_max,
                    final_hard_obs=final_hard_obs,
                    mask_initial_noise=mask_initial_noise,
                    deconv_lambda=deconv_lambda, readout_t=readout_t,
                )
            elif sampling_method == "euler":
                chunk = scheduler.euler_sample(
                    model, shape, cond, dm,
                    n_steps=n_steps, verbose=is_first,
                    mask_initial_noise=mask_initial_noise,
                    deconv_lambda=deconv_lambda, readout_t=readout_t,
                )
            else:
                raise ValueError(f"Unknown sampling method: {sampling_method}")

            chunks.append(chunk.cpu())
            if verbose and start > 0:
                print(f"  Generated {end}/{n_samples}")

    W_generated = torch.cat(chunks, dim=0).numpy()[:, 0, :, :]

    if verbose:
        print("Denormalizing...")
    W_physical = np.array([
        denormalize_W(W_generated[i], norm_params, obs["mu0"])
        for i in range(n_samples)
    ])
    for i in range(n_samples):
        W_physical[i][~mask] = 0.0

    if smooth_sigma > 0:
        if verbose:
            print(f"Smoothing within domain (sigma={smooth_sigma})...")
        W_physical = smooth_within_domain(W_physical, mask, sigma=smooth_sigma)

    corrector_info = None
    W_prior = None
    if corrector_backend != "none":
        from inference_corrector import apply_inference_corrector
        if verbose:
            print(f"Correcting towards the conditioning stresses ({corrector_backend})...")
        corr_kwargs = dict(representation=representation, device=device, verbose=verbose)
        corr_kwargs.update(corrector_options)
        W_prior = W_physical
        W_physical, corrector_info = apply_inference_corrector(
            W_physical, I1_grid, I2_grid, mask, _nominal_targets(experiment_data),
            backend=corrector_backend, **corr_kwargs)
        W_physical = np.asarray(W_physical, dtype=np.float64)
        W_physical[:, ~mask] = 0.0

    if verbose:
        print("Filtering for admissibility...")
    # Second view: admissibility restricted to the loading-path neighbourhood
    # (the region Treloar conditioning and the MPM BVPs actually probe), with a
    # 1 % tolerance on violating pixels. Reported alongside the strict result —
    # generated surfaces can be far-corner-inadmissible yet usable in the tested
    # regime, and conflating the two hides which it is.
    roi_metric = resolve_path_roi_metric(roi_metric, representation)
    valid_idx, filter_stats, roi_idx, roi_stats = admissibility_views(
        W_physical, mask, I1_flat, I2_flat, I1_2d, I2_2d, representation,
        legacy_filter=legacy_filter, roi_metric=roi_metric)
    if verbose:
        print(f"  Accepted (loading-path region, ≤1% violating px): "
              f"{roi_stats['accepted']}/{roi_stats['total']} "
              f"({roi_stats['acceptance_rate']*100:.1f}%)")
    if len(valid_idx) == 0:
        print("WARNING: the admissibility filter accepted 0 of "
              f"{filter_stats['total']} samples ({filter_stats['reject_reasons']}); "
              "consumers using W_valid will be empty — W_all is still available.")
    if verbose:
        print(f"  Accepted: {filter_stats['accepted']}/{filter_stats['total']} "
              f"({filter_stats['acceptance_rate']*100:.1f}%)")
        for reason, count in filter_stats["reject_reasons"].items():
            if count > 0:
                print(f"    {reason}: {count}")

    results = {
        "W_all": W_physical,
        "W_valid": W_physical[valid_idx],
        "valid_indices": valid_idx,
        "filter_stats": filter_stats,
        "roi_indices": roi_idx,
        "filter_stats_roi": roi_stats,
        "observations": obs,
        "norm_params": norm_params,
        "mask": mask,
        "I1_2d": I1_2d,
        "I2_2d": I2_2d,
        "I1_flat": I1_flat,
        "I2_flat": I2_flat,
        "sampling_config": {
            "sampling_method": sampling_method,
            "guidance_scale": float(guidance_scale),
            "n_steps": int(n_steps),
            "projection_mode": projection_mode,
            "projection_alpha_schedule": projection_alpha_schedule,
            "projection_alpha_power": float(projection_alpha_power),
            "projection_alpha_min": float(projection_alpha_min),
            "projection_alpha_max": float(projection_alpha_max),
            "final_hard_obs": bool(final_hard_obs),
            "smooth_sigma": float(smooth_sigma),
            "legacy_filter": bool(legacy_filter),
            "mu0_method": mu0_method,
            "mu0_override": mu0_override,
            "mask_initial_noise": bool(mask_initial_noise),
            "representation": representation,
            "deconv_lambda": deconv_lambda,
            "deconv_lambda_requested": deconv_lambda_requested,
            "readout_t": None if readout_t is None else float(readout_t),
            "corrector_backend": corrector_backend,
            "corrector_options": corrector_options,
            "grid_check": grid_check,
            "roi_metric": roi_metric,
            "seed": seed,
        },
    }
    if corrector_backend != "none":
        results["W_prior"] = W_prior
        results["corrector_info"] = corrector_info
    return results


# ============================================================
# Save ensemble
# ============================================================

MESH_SCHEMAS = ("v2", "legacy")


def _jsonable(obj):
    """JSON-safe copy of nested dicts / lists of numpy and Python scalars."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def _results_representation(results):
    """Grid representation of a generate_ensemble results dict."""
    rep = (results.get("sampling_config") or {}).get("representation")
    return rep or infer_representation(X1_axis=np.asarray(results["I1_2d"])[:, 0])


def save_ensemble(results, output_dir, format='ply', mesh_schema='v2'):
    """Save generated ensemble as mesh files + statistics.

    Writes, per admissible member i, ``model_i.{ply,vtk}`` (vertices
    (X1, X2, W) with W in MPa, for viewing) and ``model_i.npz`` for the MPM
    adapters (mesh_output.save_mesh_npz), plus ``ensemble_stats.json`` and the
    mean / std PLY meshes.

    mesh_schema:
      'v2' (default): mesh-file schema v2 (contract C1), readable by
          mesh_output.load_mesh_npz without an override:
          mu0 is stored with mu0_units='MPa' (the units of the sampled W);
          coords is 'stretch' for the principal-stretch representation
          (vertices (lambda1, lambda3)) and 'invariant' for (I1, I2);
          principal-stretch meshes store W / mu0 (vertex column, "W" and the
          grid derivatives), the dimensionless energy that
          FlowGeneratedMPMModelPrincipal multiplies by mu0
          (mpm_adapter_principal.py ``_query``); invariant meshes keep the
          dimensional W in MPa, which the MPM loader scales by the unit
          factor (mpm_models_3d_hyperelastic.load_flow_mesh_model). meta_json
          records W_normalized_by_mu0, the representation, the member's index
          in results['W_all'] and results['sampling_config'] (sampler,
          deconvolution, readout, corrector, smoothing); ensemble_stats.json
          gains the same provenance. Faces (npz, PLY / VTK, mean / std PLY):
          mesh_output.build_structured_mesh(..., face_rule='grid_bs'), the
          triangulation ConstitutiveMeshModel builds on the stored vertices
          (in the MPM loader's default log coordinates they are a subset of
          the queried triangles), so every admissible vertex lies on a face
          (meta "triangulation").
          Before 2026-10-15 they were build_constitutive_mesh's
          edge-ratio-filtered Delaunay faces, which on graded grids drop
          about half of the triangles (G3: 3322 of 7038, 1869 of 3631
          vertices on no face); 'legacy' keeps those.
      'legacy': the pre-2026-09-25 files bit for bit: schema v1 (bare MPa
          numeral, no units / coords keys) with the dimensional W in every
          representation, the edge-ratio-filtered faces of
          build_constitutive_mesh, and the old ensemble_stats.json. The C1 loader
          refuses such files without an override, and a principal-stretch
          one read with the 'MPa' override gives stresses scaled by mu0 a
          second time (the adapter expects W / mu0).
    """
    if mesh_schema not in MESH_SCHEMAS:
        raise ValueError(f"mesh_schema must be one of {MESH_SCHEMAS}, got {mesh_schema!r}")
    os.makedirs(output_dir, exist_ok=True)

    mask = results["mask"]
    I1_2d = results["I1_2d"]
    I2_2d = results["I2_2d"]
    W_valid = results["W_valid"]
    if len(W_valid) == 0:
        print("WARNING: no admissible samples to save (acceptance 0); "
              "nothing written except statistics. Inspect filter_stats['reject_reasons'].")

    mu0 = float(results["observations"]["mu0"])
    representation = _results_representation(results)
    normalise = mesh_schema == "v2" and representation == "principal_stretch"
    sampling_config = _jsonable(results.get("sampling_config") or {})
    valid_indices = results.get("valid_indices")
    meta_common = {
        "source": "generate_flow.save_ensemble",
        "representation": representation,
        "W_normalized_by_mu0": bool(normalise),
        "W_units": "W/mu0" if normalise else "MPa",
        "mu0_MPa": mu0,
        "sampling_config": sampling_config,
        "triangulation": "grid_bs",
    }

    grid_faces = None
    if mesh_schema != "legacy":
        # The faces depend on the grid only: one triangulation for every mesh.
        _, grid_faces = build_structured_mesh(I1_2d, I2_2d, np.zeros(np.shape(I1_2d)), mask,
                                              face_rule="grid_bs")

    def _mesh(W_2d):
        if grid_faces is None:
            return build_constitutive_mesh(I1_2d, I2_2d, W_2d, mask)
        vi, vj = np.where(mask)   # vertex order of both mesh builders
        return np.column_stack([I1_2d[vi, vj], I2_2d[vi, vj], W_2d[vi, vj]]), grid_faces

    for i in range(len(W_valid)):
        vertices, faces = _mesh(W_valid[i])
        fname = os.path.join(output_dir, f"model_{i:04d}.{format}")
        if format == 'ply':
            save_mesh_ply(fname, vertices, faces)
        else:
            save_mesh_vtk(fname, vertices, faces)

        # Also save as NPZ for direct loading by MPM adapter
        valid_i, valid_j = np.where(mask)
        npz_path = os.path.join(output_dir, f"model_{i:04d}.npz")
        if mesh_schema == "legacy":
            dW1, dW2 = compute_stress_from_W_grid(W_valid[i], I1_2d, I2_2d, mask)
            save_mesh_npz(
                npz_path,
                vertices, faces,
                I1_2d[valid_i, valid_j], I2_2d[valid_i, valid_j],
                W_valid[i][valid_i, valid_j],
                dW_dI1_flat=dW1[valid_i, valid_j],
                dW_dI2_flat=dW2[valid_i, valid_j],
                mu0=mu0,
            )
            continue
        W_store = W_valid[i] / mu0 if normalise else W_valid[i]
        v_store = vertices
        if normalise:
            # _mesh lists the vertices in np.where(mask) order.
            v_store = vertices.copy()
            v_store[:, 2] = W_store[valid_i, valid_j]
        dW1, dW2 = compute_stress_from_W_grid(W_store, I1_2d, I2_2d, mask)
        meta = dict(meta_common)
        meta["member_index"] = (int(valid_indices[i]) if valid_indices is not None
                                and len(valid_indices) == len(W_valid) else i)
        save_mesh_npz(
            npz_path,
            v_store, faces,
            I1_2d[valid_i, valid_j], I2_2d[valid_i, valid_j],
            W_store[valid_i, valid_j],
            dW_dI1_flat=dW1[valid_i, valid_j],
            dW_dI2_flat=dW2[valid_i, valid_j],
            mu0=mu0, mu0_units="MPa",
            coords="stretch" if representation == "principal_stretch" else "invariant",
            extra_meta=meta,
        )

    # Ensemble statistics
    W_flat_valid = np.array([W_valid[i][mask] for i in range(len(W_valid))])

    stats = {
        "n_samples": len(W_valid),
        "n_grid_points": int(mask.sum()),
        "mu0": mu0,
        "n_observations": results["observations"]["n_observations"],
        "acceptance_rate": results["filter_stats"]["acceptance_rate"],
        "reject_reasons": results["filter_stats"]["reject_reasons"],
    }
    if mesh_schema == "v2":
        stats.update({
            "mesh_schema": mesh_schema,
            "mu0_units": "MPa",
            "representation": representation,
            "W_normalized_by_mu0": bool(normalise),
            "sampling_config": sampling_config,
            "triangulation": "grid_bs",
        })
        stats = _jsonable(stats)
    with open(os.path.join(output_dir, "ensemble_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # Mean and std meshes
    W_mean_2d = np.zeros_like(I1_2d)
    W_std_2d = np.zeros_like(I1_2d)
    if len(W_flat_valid) > 0:
        W_mean_2d[mask] = W_flat_valid.mean(axis=0)
        W_std_2d[mask] = W_flat_valid.std(axis=0)

    v_mean, f_mean = _mesh(W_mean_2d)
    save_mesh_ply(os.path.join(output_dir, "model_mean.ply"), v_mean, f_mean)

    v_std, f_std = _mesh(W_std_2d)
    save_mesh_ply(os.path.join(output_dir, "model_std.ply"), v_std, f_std)

    print(f"Saved {len(W_valid)} meshes + mean/std to {output_dir}/")


# ============================================================
# CLI
# ============================================================

def _deconv_lambda_arg(value):
    return value if value == "auto" else float(value)


def build_parser():
    """Command-line interface of :func:`generate_ensemble`."""
    parser = argparse.ArgumentParser(
        description="Generate hyperelastic models via flow matching"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--db_path", type=str, required=True)
    parser.add_argument("--experiment", type=str, required=True,
                        help="CSV with (stretch, stress) columns")
    parser.add_argument("--first_column", type=str, default="auto",
                        choices=["auto", "stretch", "strain"],
                        help="First CSV column: stretch lambda, engineering strain lambda - 1, or "
                             "auto (from the header, see experimental_data.load_experiment_csv)")
    parser.add_argument("--legacy_csv", action="store_true", default=False,
                        help="Read --experiment with the reader before 2026-10-15 (first line always "
                             "skipped, strain only when 0 <= x < 0.5; ignores --first_column)")
    parser.add_argument("--mode", type=str, default="uniaxial",
                        choices=["uniaxial", "pure_shear", "equibiaxial"])
    parser.add_argument("--stress_type", type=str, default="nominal",
                        choices=["nominal", "cauchy", "engineering"])
    parser.add_argument("--n_samples", type=int, default=200)
    parser.add_argument("--sampling", type=str, default="conditioned",
                        choices=["conditioned", "cfg", "cfg_conditioned", "euler"])
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--n_steps", type=int, default=20,
                        help="ODE integration steps (default 20)")
    parser.add_argument("--projection_mode", type=str, default="relaxed",
                        choices=["relaxed", "hard"])
    parser.add_argument("--projection_alpha_schedule", type=str, default="quadratic",
                        choices=["quadratic", "linear"])
    parser.add_argument("--projection_alpha_power", type=float, default=2.0)
    parser.add_argument("--projection_alpha_min", type=float, default=0.3)
    parser.add_argument("--projection_alpha_max", type=float, default=1.0)
    parser.add_argument("--final_hard_obs", action="store_true", default=True,
                        help="Hard-enforce observed values at final timestep")
    parser.add_argument("--no_final_hard_obs", action="store_false", dest="final_hard_obs",
                        help="Disable hard observation enforcement at final step")
    parser.add_argument("--smooth_sigma", type=float, default=0.0,
                        help="Gaussian smoothing sigma after sampling (default 0 = off; "
                             "legacy 0.8)")
    parser.add_argument("--deconv_lambda", type=_deconv_lambda_arg, default=0.0,
                        help="Sampler smoothness deconvolution: the checkpoint's "
                             "lambda_smooth (0.1), or 'auto' to read it from the "
                             "checkpoint (default 0 = off, legacy)")
    parser.add_argument("--readout_t", type=float, default=None,
                        help="Endpoint readout time, e.g. 0.96 (default: integrate to t = 1, legacy)")
    parser.add_argument("--corrector_backend", type=str, default="none",
                        choices=["none", "mesh_ls", "mesh", "bilinear"],
                        help="Post-sample corrector towards the conditioning stresses "
                             "(default none = legacy)")
    parser.add_argument("--ls_rho", type=float, default=1e4,
                        help="mesh_ls: Laplacian weight on the correction")
    parser.add_argument("--ls_gamma", type=float, default=1.0,
                        help="mesh_ls: Tikhonov anchor weight")
    parser.add_argument("--ls_laplacian", type=str, default="index", choices=["index", "log"],
                        help="mesh_ls: graph-Laplacian edge weights")
    parser.add_argument("--legacy-filter", dest="legacy_filter", action="store_true", default=False,
                        help="Use the pre-audit (invariant-only) admissibility filter")
    parser.add_argument("--mu0_method", type=str, default="nh_fit", choices=["nh_fit", "legacy_slope"],
                        help="Shear-modulus estimator for normalising the experimental data")
    parser.add_argument("--mu0", type=float, default=None,
                        help="Override the estimated shear modulus (MPa)")
    parser.add_argument("--no-mask-initial-noise", dest="mask_initial_noise", action="store_false",
                        default=True, help="Feed unmasked initial noise to the first ODE step (legacy)")
    parser.add_argument("--output_dir", type=str, default="./generated_models")
    parser.add_argument("--format", type=str, default="ply",
                        choices=["ply", "vtk"])
    parser.add_argument("--mesh_schema", type=str, default="v2", choices=list(MESH_SCHEMAS),
                        help="Mesh .npz schema: v2 (default: mu0_units / coords / provenance "
                             "keys, principal meshes store W/mu0) or legacy (pre-2026-09-25 "
                             "schema-v1 files, bit for bit)")
    parser.add_argument("--allow_grid_change", "--allow-grid-change", dest="allow_grid_change",
                        action="store_true", default=False,
                        help="Sample even if the checkpoint was trained on another grid than "
                             "--db_path's (default: raise; recorded in sampling_config)")
    parser.add_argument("--roi_metric", choices=("log", "px"), default=None,
                        help="Width of the loading-path region of the second admissibility view "
                             "(filter_stats_roi): log-stretch radius (default for principal "
                             "stretches, the same physical region on every grid) or px (legacy: "
                             "6 median grid steps, the region before 2026-09-25).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed torch and numpy before sampling (recorded in sampling_config); "
                             "default None = unseeded, as before")
    parser.add_argument("--device", type=str, default="cuda")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    exp = load_experiment_csv(
        args.experiment, mode=args.mode, stress_type=args.stress_type,
        strain={"auto": None, "stretch": False, "strain": True}[args.first_column],
        legacy=args.legacy_csv,
    )

    results = generate_ensemble(
        args.checkpoint, args.db_path, exp,
        n_samples=args.n_samples,
        sampling_method=args.sampling,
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
        legacy_filter=args.legacy_filter,
        mu0_method=args.mu0_method,
        mu0_override=args.mu0,
        mask_initial_noise=args.mask_initial_noise,
        deconv_lambda=args.deconv_lambda,
        readout_t=args.readout_t,
        corrector_backend=args.corrector_backend,
        corrector_options=({"ls_rho": args.ls_rho, "ls_gamma": args.ls_gamma,
                            "ls_laplacian": args.ls_laplacian}
                           if args.corrector_backend == "mesh_ls" else None),
        allow_grid_change=args.allow_grid_change,
        roi_metric=args.roi_metric,
        seed=args.seed,
    )

    save_ensemble(results, args.output_dir, format=args.format, mesh_schema=args.mesh_schema)
