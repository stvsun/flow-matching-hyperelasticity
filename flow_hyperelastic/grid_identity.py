"""
Grid identity of databases and checkpoints (2026-09-25, step 2, fix 3).

A checkpoint predicts W~/mu0 on the tensor grid of the database it was
trained on. Nothing used to compare that grid with the database handed to
training (resume / warm start), to generate_flow or to the harness: C3 on a
graded-grid database ran without a warning at 403x worse validation MSE.

The identity of a grid is ``flow_utils.grid_signature(axis1, axis3, mask,
representation)``: it keys on the axes, the admissibility mask and the
representation only, never on the database file, so a database with other
samples on the same grid (run C5's ogden3 / dedup database) matches the
shipped one.

Records
  grid_record(axis1, axis3, mask, representation)
      signature, axes (``x1_axis`` / ``x2_axis``), per-axis spacing,
      shape, n_admissible and the sha256 of the mask bytes. Stored by
      train_flow_remote.py / train_nn_baseline.py in the checkpoint's
      ``grid_config`` (axes + signature) and ``flow_config["grid"]``.
  checkpoint_grid_record(ckpt)
      what a checkpoint says about its grid, with ``source``:
        'recorded'        signature (and axes) written by the new trainers;
        'inferred_linear' legacy schema-2 checkpoints (C0-C5): axes inferred
                          as np.linspace over grid_config x1_range / x2_range
                          with grid_size points; n_admissible from
                          flow_config.data when present;
        'size_only'       grid_config holds grid_size only: every checkpoint
                          of the trainers before commit dab2c00, which wrote
                          the literal {"grid_size": 64, "I_max": 12.0}
                          (train_nn_baseline: {"grid_size": 64}) whatever the
                          grid: the shipped stage-3 checkpoint (default
                          principal grid) as well as the log80 (80 x 80, log),
                          v5_log and v7_log_c02 ([0.1, 7]^2) runs. So the
                          size is no evidence and is not compared. Against a
                          principal-stretch database on the default principal
                          grid (build_principal_grid's linear axes over
                          [0.5, 5] x [0.1, 2]) a 64-point record is ASSUMED to
                          be on it: status 'assumed_default' with a warning;
                          other sizes / representations: 'size_only' (only
                          what is recorded is compared), warned;
        'unrecorded'      nothing at all.
      Every record carries the checkpoint's ``norm_params`` (w_mean, w_std,
      transform_log) when it has them. The trainers' normalization is the
      mean / std of the training database's W (train_flow.HyperelasticDataset),
      so equal values identify the training data, and with it the grid.

Check
  compare_grids(ckpt_record, db_record, db_normalization=None) -> {"match", "status", ...}
  check_checkpoint_grid(ckpt_record, db_record, allow_grid_change=False, db_normalization=None)
      raises GridMismatchError on a mismatch unless ``allow_grid_change``
      (then warns and returns ``grid_change = {"from", "to"}``); a match
      established from inferred / partial information warns
      (GridInferredWarning) and says what was compared.
      ``db_normalization`` (db_normalization_fn(db)): the database's W
      normalization for a transform_log flag. A legacy record whose inferred
      or assumed axes disagree with the database, but whose norm_params equal
      the database's normalization (NORM_RTOL), was trained on this data:
      status 'normalization' (match, warned). A size-only record that neither
      the default-grid assumption nor the normalization confirms is
      'unverified' (not a match: raises unless allowed; before 2026-09-25's
      review fix it was reported as a 'mismatch', which rejected e.g. the
      log80 checkpoints on their own database).
"""
import os
import warnings

import numpy as np

from flow_utils import GRID_SIGNATURE_SCHEME, grid_signature

# Relative tolerance of an axis comparison when signatures cannot decide
# (legacy inference, or recorded axes that differ from the database's only in
# the last bits, e.g. a log axis re-curated with another libm). Any real grid
# change (end points, spacing, size) is many orders of magnitude larger.
AXIS_RTOL = 1e-12
SPACING_RTOL = 1e-6          # curate_treloar_principal_db's detection tolerance
# The default principal grid (curate_treloar_principal_db.build_principal_grid
# defaults, linear axes) that 64-point size-only legacy checkpoints are ASSUMED
# to have been trained on when the database is on it. Only an assumption: the
# trainers before dab2c00 wrote grid_size=64 for every run (the shipped
# stage-3 checkpoint is on this grid; the log80 / v5_log / v7_log_c02 runs are
# not); the norm_params identity decides where the assumption fails.
ASSUMED_LEGACY_PRINCIPAL = {"grid_size": 64, "x1_range": (0.5, 5.0), "x2_range": (0.1, 2.0)}
# Relative tolerance of the norm_params identity (float32 mean / std of the
# training database's W; the same data gives the same numbers to ~1e-7, a
# different database differs in the 3rd-4th digit).
NORM_RTOL = 1e-6


class GridMismatchError(ValueError):
    """The checkpoint was trained on another grid than the database's."""


class GridInferredWarning(UserWarning):
    """The checkpoint grid matched, but only through inferred / partial data."""


class GridChangeWarning(UserWarning):
    """A grid mismatch was allowed (--allow_grid_change)."""


def normalization_params(W_normalized, transform_log=True):
    """(w_mean, w_std) of a database's ``W_normalized`` (N, n_admissible) as
    train_flow.HyperelasticDataset computes them: float32, log1p when
    ``transform_log``, mean and std over every admissible value. The values
    are laid out in memory as the dataset's ``W_2d_all[:, mask]`` (boolean
    indexing after a slice; Fortran order on numpy 1.21), so the float32
    sums run in the same order and the result is the dataset's bit for bit
    (C order differs in the last bit, 2e-7 relative)."""
    W = np.asarray(W_normalized).astype(np.float32)
    if transform_log:
        W = np.log1p(W)
    probe = np.zeros((2, 2, 2), dtype=np.float32)[:, np.array([[True, False], [True, True]])]
    W = np.asfortranarray(W) if not probe.flags.c_contiguous else np.ascontiguousarray(W)
    return float(W.mean()), float(W.std())


def db_normalization_fn(db):
    """Lazy, cached f(transform_log) -> (w_mean, w_std) or None of a database:
    an open npz / dict holding ``W_normalized``, or a path to
    hyperelastic_db.npz (read on first use only)."""
    cache = {}

    def f(transform_log=True):
        key = bool(transform_log)
        if key not in cache:
            if isinstance(db, (str, bytes, os.PathLike)):
                with np.load(str(db), allow_pickle=False) as z:
                    W = np.asarray(z["W_normalized"]) if "W_normalized" in z.files else None
            else:
                keys = db.files if hasattr(db, "files") else db
                W = np.asarray(db["W_normalized"]) if "W_normalized" in keys else None
            cache[key] = None if W is None else normalization_params(W, key)
        return cache[key]
    return f


def _norm_record(ckpt):
    """The checkpoint's norm_params as plain floats (None when absent)."""
    npar = ckpt.get("norm_params") if isinstance(ckpt, dict) else None
    if not isinstance(npar, dict) or "w_mean" not in npar or "w_std" not in npar:
        return None
    try:
        return {"w_mean": float(npar["w_mean"]), "w_std": float(npar["w_std"]),
                "transform_log": bool(npar.get("transform_log", True))}
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def axis_spacing(axis, rtol=SPACING_RTOL):
    """'linear' (uniform steps), 'log' (uniform steps in log) or 'other'."""
    a = np.asarray(axis, dtype=np.float64).ravel()
    if a.size < 3:
        return "linear"
    d = np.diff(a)
    if np.allclose(d, d.mean(), rtol=rtol):
        return "linear"
    if np.all(a > 0):
        dl = np.diff(np.log(a))
        if np.allclose(dl, dl.mean(), rtol=rtol):
            return "log"
    return "other"


def legacy_spacing_label(spacing1, spacing3):
    """The single metadata 'spacing' field: the common value, else 'mixed'."""
    return spacing1 if spacing1 == spacing3 else "mixed"


def mask_sha256(mask):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(np.asarray(mask).astype(bool),
                                               dtype=np.uint8).tobytes()).hexdigest()


def grid_record(axis1, axis3, mask, representation):
    """Full, JSON-serialisable description of a grid (see module docstring)."""
    a1 = np.asarray(axis1, dtype=np.float64).ravel()
    a3 = np.asarray(axis3, dtype=np.float64).ravel()
    m = np.asarray(mask).astype(bool)
    return {"signature": grid_signature(a1, a3, m, representation),
            "signature_scheme": GRID_SIGNATURE_SCHEME,
            "representation": str(representation),
            "shape": [int(a1.size), int(a3.size)],
            "x1_axis": [float(v) for v in a1], "x2_axis": [float(v) for v in a3],
            "x1_range": [float(a1[0]), float(a1[-1])], "x2_range": [float(a3[0]), float(a3[-1])],
            "spacing": {"x1": axis_spacing(a1), "x2": axis_spacing(a3)},
            "n_admissible": int(m.sum()), "mask_sha256": mask_sha256(m)}


def grid_summary(record):
    """The record without the full axes (for logs and messages)."""
    if record is None:
        return None
    return {k: v for k, v in record.items() if k not in ("x1_axis", "x2_axis", "signature_scheme")}


def db_grid_record(db, data_dir=None):
    """grid_record of a database: an open npz (NpzFile / dict of arrays) or a
    path to ``hyperelastic_db.npz``. The representation comes from
    flow_utils.infer_representation (npz key, metadata.json, grid range)."""
    import os
    from flow_utils import infer_representation
    if isinstance(db, (str, bytes, os.PathLike)):
        path = str(db)
        with np.load(path, allow_pickle=False) as z:
            return db_grid_record(z, data_dir if data_dir is not None else os.path.dirname(path))
    rep = infer_representation(db, data_dir) if hasattr(db, "files") else str(
        np.asarray(db.get("representation", "principal_stretch")))
    return grid_record(db["I1_grid"], db["I2_grid"], db["admissibility_mask"], rep)


def checkpoint_grid_fields(record):
    """(grid_config additions, flow_config['grid']) written by the trainers."""
    gc = {"x1_axis": record["x1_axis"], "x2_axis": record["x2_axis"],
          "grid_signature": record["signature"], "grid_signature_scheme": record["signature_scheme"],
          "n_admissible": record["n_admissible"], "mask_sha256": record["mask_sha256"]}
    fc = grid_summary(record)
    return gc, fc


def checkpoint_grid_record(ckpt):
    """What a checkpoint dict says about its grid (``source`` as in the
    module docstring). Never raises on missing keys."""
    ckpt = ckpt if isinstance(ckpt, dict) else {}
    gc = ckpt.get("grid_config") or {}
    fc = ckpt.get("flow_config") or {}
    fgrid = fc.get("grid") or {}
    data = fc.get("data") or {}
    rep = gc.get("representation") or fgrid.get("representation") or fc.get("representation")
    size = gc.get("grid_size")
    n_adm = gc.get("n_admissible", fgrid.get("n_admissible", data.get("n_admissible")))
    sig = gc.get("grid_signature") or fgrid.get("signature")
    norm = _norm_record(ckpt)
    if sig:
        out = {"source": "recorded", "signature": str(sig), "representation": rep,
               "grid_size": size, "n_admissible": n_adm,
               "mask_sha256": gc.get("mask_sha256", fgrid.get("mask_sha256")),
               "x1_axis": gc.get("x1_axis"), "x2_axis": gc.get("x2_axis"),
               "x1_range": gc.get("x1_range", fgrid.get("x1_range")),
               "x2_range": gc.get("x2_range", fgrid.get("x2_range")),
               "spacing": fgrid.get("spacing")}
        if out["x1_axis"] is not None:
            out["shape"] = [len(out["x1_axis"]), len(out["x2_axis"])]
        elif fgrid.get("shape") is not None:
            out["shape"] = list(fgrid["shape"])
        out["norm_params"] = norm
        return out
    r1, r2 = gc.get("x1_range"), gc.get("x2_range")
    if size and r1 is not None and r2 is not None:
        a1 = np.linspace(float(r1[0]), float(r1[1]), int(size))
        a3 = np.linspace(float(r2[0]), float(r2[1]), int(size))
        return {"source": "inferred_linear", "signature": None, "representation": rep,
                "grid_size": int(size), "shape": [int(size), int(size)], "n_admissible": n_adm,
                "x1_axis": [float(v) for v in a1], "x2_axis": [float(v) for v in a3],
                "x1_range": [float(r1[0]), float(r1[1])], "x2_range": [float(r2[0]), float(r2[1])],
                "spacing": {"x1": "linear", "x2": "linear"}, "norm_params": norm}
    if size:
        # no "shape": older trainers wrote grid_size=64 whatever the grid
        return {"source": "size_only", "signature": None, "representation": rep,
                "grid_size": int(size), "n_admissible": n_adm, "norm_params": norm}
    return {"source": "unrecorded", "signature": None, "representation": rep, "norm_params": norm}


def load_checkpoint_grid_record(path):
    """checkpoint_grid_record of a checkpoint file (torch.load on the CPU)."""
    import torch
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:            # torch < 1.13 has no weights_only argument
        ckpt = torch.load(str(path), map_location="cpu")
    return checkpoint_grid_record(ckpt)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _axes_close(rec, db):
    """(close?, max relative deviation) of the record's axes vs the database's."""
    a1, a3 = rec.get("x1_axis"), rec.get("x2_axis")
    if a1 is None or a3 is None:
        return None, None
    a1, a3 = np.asarray(a1, dtype=np.float64), np.asarray(a3, dtype=np.float64)
    b1, b3 = np.asarray(db["x1_axis"], dtype=np.float64), np.asarray(db["x2_axis"], dtype=np.float64)
    if a1.shape != b1.shape or a3.shape != b3.shape:
        return False, float("inf")
    dev = max(float(np.max(np.abs(a1 - b1) / np.maximum(np.abs(b1), 1e-300))),
              float(np.max(np.abs(a3 - b3) / np.maximum(np.abs(b3), 1e-300))))
    return dev <= AXIS_RTOL, dev


def _normalization_identity(ckpt_rec, db_normalization):
    """(True / False / None, text): do the checkpoint's norm_params equal the
    database's W normalization (NORM_RTOL)? None when either is unavailable."""
    npar = ckpt_rec.get("norm_params")
    if not npar:
        return None, "the checkpoint records no norm_params"
    if db_normalization is None:
        return None, "the database's normalization was not available to the check"
    try:
        got = db_normalization(bool(npar.get("transform_log", True)))
    except Exception as exc:                      # unreadable W: cannot decide
        return None, "the database's normalization could not be computed (%s)" % type(exc).__name__
    if got is None:
        return None, "the database holds no W_normalized"
    m, sd = float(got[0]), float(got[1])
    cm, cs = float(npar["w_mean"]), float(npar["w_std"])
    same = (abs(cm - m) <= NORM_RTOL * max(abs(m), 1e-12)) and (abs(cs - sd) <= NORM_RTOL * max(abs(sd), 1e-12))
    text = ("the checkpoint's norm_params (w_mean %.10g, w_std %.10g) %s the database's W normalization "
            "(%.10g, %.10g; transform_log %s)" % (cm, cs, "equal" if same else "differ from", m, sd,
                                                   bool(npar.get("transform_log", True))))
    return same, text


def compare_grids(ckpt_rec, db_rec, db_normalization=None):
    """Compare a checkpoint_grid_record with a grid_record of the database.

    Returns {"match": bool, "status": str, "compared": [...], "reasons": [...],
    "warning": str or None, "checkpoint": summary, "database": summary}.
    status: 'signature' (identical signature), 'round_off' (recorded axes
    within AXIS_RTOL, same mask and representation, signature differs only
    through last-bit axis values), 'inferred' (legacy: inferred linear axes,
    n_admissible / representation where recorded), 'assumed_default'
    (64-point size-only record vs a principal database on the default
    principal grid: that grid assumed), 'normalization' (legacy record whose
    inferred / assumed axes disagree with the database's, but whose
    norm_params equal the database's normalization: trained on this data),
    'size_only' (size-only record vs a database the default assumption does
    not apply to: only what is recorded is compared), 'unchecked' (nothing
    recorded), 'unverified' (size-only record that neither the default-grid
    assumption nor the normalization confirms; not a match) or 'mismatch'.
    ``db_normalization``: f(transform_log) -> (w_mean, w_std) of the
    database (db_normalization_fn); None disables the normalization identity.
    """
    src = ckpt_rec.get("source", "unrecorded")
    reasons, compared = [], []
    rep = ckpt_rec.get("representation")
    if rep is not None:
        compared.append("representation")
        if str(rep) != db_rec["representation"]:
            reasons.append("representation %s vs database %s" % (rep, db_rec["representation"]))
    shape = ckpt_rec.get("shape")
    if shape is not None:
        compared.append("shape")
        if list(shape) != list(db_rec["shape"]):
            reasons.append("grid shape %s vs database %s" % (list(shape), db_rec["shape"]))
    n_adm = ckpt_rec.get("n_admissible")
    if n_adm is not None:
        compared.append("n_admissible")
        if int(n_adm) != int(db_rec["n_admissible"]):
            reasons.append("n_admissible %d vs database %d" % (int(n_adm), db_rec["n_admissible"]))
    warning = None
    status = None
    # legacy records: disagreement found only through INFERRED / ASSUMED axes
    # (not through recorded facts), which the normalization identity can overrule
    soft = []
    if src == "recorded":
        compared.insert(0, "signature")
        if ckpt_rec["signature"] == db_rec["signature"]:
            status = "signature"
            reasons = []
        else:
            close, dev = _axes_close(ckpt_rec, db_rec)
            same_mask = ckpt_rec.get("mask_sha256") == db_rec["mask_sha256"]
            if close and same_mask and not reasons:
                status = "round_off"
                warning = ("checkpoint grid signature differs from the database's, but the axes agree "
                           "to %.1e (relative) and the mask is identical: treated as the same grid" % dev)
            else:
                if close is False:
                    reasons.append("axes differ (max relative deviation %.3e): checkpoint x1 %s, x2 %s; "
                                   "database x1 %s, x2 %s" % (dev, _range_text(ckpt_rec, "x1"),
                                                              _range_text(ckpt_rec, "x2"),
                                                              _range_text(db_rec, "x1"), _range_text(db_rec, "x2")))
                if ckpt_rec.get("mask_sha256") is not None and not same_mask:
                    reasons.append("admissibility mask differs")
                if not reasons:
                    reasons.append("grid signature %s... vs database %s..."
                                   % (ckpt_rec["signature"][:12], db_rec["signature"][:12]))
    elif src == "inferred_linear":
        close, dev = _axes_close(ckpt_rec, db_rec)
        compared.insert(0, "axes inferred as linspace(x1_range / x2_range, grid_size)")
        if not close:
            soft.append("inferred linear axes differ from the database's (max relative deviation "
                        "%.3e): checkpoint x1 %s, x2 %s; database x1 %s, x2 %s (%s / %s spacing)"
                        % (dev, _range_text(ckpt_rec, "x1"), _range_text(ckpt_rec, "x2"),
                           _range_text(db_rec, "x1"), _range_text(db_rec, "x2"),
                           db_rec["spacing"]["x1"], db_rec["spacing"]["x2"]))
        if not reasons and not soft:
            status = "inferred"
            warning = ("legacy checkpoint without a grid signature: its grid was INFERRED as linear axes "
                       "over grid_config x1_range / x2_range with grid_size points and matches the "
                       "database (compared: %s; the mask itself is not recorded)" % ", ".join(compared))
    elif src == "size_only":
        assumed = (ckpt_rec.get("grid_size") == ASSUMED_LEGACY_PRINCIPAL["grid_size"]
                   and db_rec["representation"] == "principal_stretch"
                   and ckpt_rec.get("representation") in (None, "principal_stretch"))
        if assumed and not reasons:
            n = ASSUMED_LEGACY_PRINCIPAL["grid_size"]
            r1, r2 = ASSUMED_LEGACY_PRINCIPAL["x1_range"], ASSUMED_LEGACY_PRINCIPAL["x2_range"]
            guess = {"x1_axis": [float(v) for v in np.linspace(r1[0], r1[1], n)],
                     "x2_axis": [float(v) for v in np.linspace(r2[0], r2[1], n)],
                     "x1_range": list(r1), "x2_range": list(r2), "spacing": {"x1": "linear", "x2": "linear"}}
            close, dev = _axes_close(guess, db_rec)
            compared.insert(0, "axes ASSUMED to be the default principal grid (linear [0.5, 5] x [0.1, 2])")
            if not close:
                soft.append("legacy checkpoint records only grid_size=%d, which the trainers before "
                            "dab2c00 wrote for every run whatever the grid; the default principal grid "
                            "assumed for it (x1 %s, x2 %s) differs from the database's (x1 %s, x2 %s; max "
                            "relative deviation %.3e)" % (n, _range_text(guess, "x1"), _range_text(guess, "x2"),
                                                          _range_text(db_rec, "x1"), _range_text(db_rec, "x2"),
                                                          dev))
            else:
                status = "assumed_default"
                warning = ("legacy checkpoint records only grid_size=%d (written for every run by the "
                           "trainers before dab2c00): its axes were ASSUMED to be the default principal grid "
                           "(linear [0.5, 5] x [0.1, 2]) and match the database; its mask and "
                           "n_admissible are unknown" % n)
        elif not reasons:
            status = "size_only"
            warning = ("legacy checkpoint records only grid_size=%s (no evidence of the grid: the trainers "
                       "before dab2c00 wrote 64 for every run): its axes and mask are unknown; only %s "
                       "could be compared with the database" % (ckpt_rec.get("grid_size"),
                                                               ", ".join(compared) or "nothing"))
    else:
        if not reasons:
            status = "unchecked"
            warning = "checkpoint records no grid at all; the database grid could not be checked"
    if soft:
        if reasons:
            reasons.extend(soft)
        else:
            same, text = _normalization_identity(ckpt_rec, db_normalization)
            compared.append("normalization (norm_params vs the database's W)")
            if same:
                status = "normalization"
                warning = ("legacy checkpoint: %s, but %s, i.e. it was trained on this database's data "
                           "and so on its grid; treated as the same grid" % (soft[0], text))
            elif src == "size_only":
                status = "unverified"
                reasons = soft + ["%s, so the grid cannot be verified" % text]
            else:
                reasons = soft + ([text] if same is False else [])
    if reasons and status != "unverified":
        status = "mismatch"
    return {"match": status not in ("mismatch", "unverified"), "status": status, "source": src,
            "compared": compared, "reasons": reasons, "warning": warning,
            "checkpoint": {k: v for k, v in ckpt_rec.items() if k not in ("x1_axis", "x2_axis")},
            "database": grid_summary(db_rec)}


def _range_text(rec, axis):
    r = rec.get(axis + "_range")
    if r is None and rec.get(axis + "_axis") is not None:
        a = rec[axis + "_axis"]
        r = [a[0], a[-1]]
    if r is None:
        return "?"
    sp = (rec.get("spacing") or {}).get(axis)
    return "[%g, %g]%s" % (float(r[0]), float(r[1]), "" if sp is None else " " + sp)


def check_checkpoint_grid(ckpt_rec, db_rec, allow_grid_change=False, label="checkpoint",
                          flag="--allow_grid_change", db_normalization=None):
    """compare_grids, then act: a mismatch (or an unverifiable size-only
    record) raises GridMismatchError unless ``allow_grid_change`` (then a
    GridChangeWarning, and the result carries
    ``grid_change = {"from": checkpoint record, "to": database record}``);
    a match through inferred / partial data warns (GridInferredWarning).
    ``db_normalization``: see compare_grids (db_normalization_fn(db)).
    Returns the compare_grids result (plus ``allowed`` / ``grid_change``)."""
    res = compare_grids(ckpt_rec, db_rec, db_normalization=db_normalization)
    res["allowed"] = False
    res["grid_change"] = None
    if not res["match"]:
        if res["status"] == "unverified":
            msg = ("%s: its training grid cannot be verified against the database: %s. A model predicts "
                   "W on the pixels of its training grid; reading it on another grid is wrong without "
                   "retraining." % (label, "; ".join(res["reasons"])))
        else:
            msg = ("%s was trained on a different grid than the database: %s. A model predicts W on the "
                   "pixels of its training grid; reading it on another grid is wrong without retraining."
                   % (label, "; ".join(res["reasons"])))
        if not allow_grid_change:
            raise GridMismatchError(msg + " Pass %s to proceed anyway (recorded)." % flag)
        res["allowed"] = True
        res["grid_change"] = {"from": {k: v for k, v in ckpt_rec.items()},
                              "to": {k: v for k, v in db_rec.items()}}
        warnings.warn(msg + " Proceeding because %s was given." % flag, GridChangeWarning, stacklevel=2)
    elif res["warning"]:
        warnings.warn("%s: %s" % (label, res["warning"]), GridInferredWarning, stacklevel=2)
    return res
