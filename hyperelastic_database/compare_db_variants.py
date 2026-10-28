#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_db_variants.py — key-by-key comparison of two hyperelastic_db.npz files
================================================================================

    python compare_db_variants.py --ref A.npz --new B.npz
        [--report out.json] [--allow-keys k1,k2,...] [--allow-pickle]

For every key present in either file the shape, dtype and values are
compared (``np.array_equal``; NaNs at identical positions count as equal;
0-d keys such as ``representation`` -- stored as a 0-d unicode array -- are
compared by value).

Keys listed in ``--allow-keys`` (comma separated) may differ: they are not
counted as failures and get a delta report instead (shape / min / max of
both sides, max |delta| and the number of differing elements when the
shapes match). A key present in only one file is a difference (fatal
unless allowed).

Exit code 0 iff every key that is NOT in ``--allow-keys`` is identical.
Exit code 1 if any non-allowed key differs (or cannot be read), 2 on usage
errors.

``--rtol`` / ``--atol`` (default 0 = exact): numeric keys whose values agree
within ``np.allclose`` tolerance are reported as CLOSE and count as
identical for the exit code. Meant for last-ulp noise only: with numpy's
AVX512 ``np.log`` the 48-point stress tables of the log-based families
(Gent, Pucci-Saccomandi, Gent-Thomas) can differ run-to-run at ~1e-7
absolute / ~3e-8 relative because the h = 1e-7 central difference in
``dW_dI1`` amplifies a 1-ulp flip; W tables, mu0, grids and masks are
bit-stable. Always inspect the delta column before trusting CLOSE.

The default allow list is the six stress-path tables plus
``path_configs_json``, i.e. exactly the keys that change when a database
is re-curated with different --uni_lam_max / --ps_lam_max / --eq_lam_max
caps while the grid, mask, W tables, mu0 and family labels must stay
identical. Pass ``--allow-keys ''`` to allow nothing.

Grid identity (2026-09-25): the table is followed by one line comparing the
grid signatures of the two files (flow_hyperelastic/flow_utils.grid_signature
of I1_grid, I2_grid, admissibility_mask and representation; the report JSON
carries it under "grid"). It is informational: the exit code is decided by
the keys alone, exactly as before.

Python 3.7+, numpy only.
"""
from __future__ import print_function
import argparse
import json
import os
import sys

import numpy as np

DEFAULT_ALLOW_KEYS = (
    "equibiaxial_P_normalized", "equibiaxial_path_lams",
    "uniaxial_P_normalized", "uniaxial_path_lams",
    "pure_shear_P_normalized", "pure_shear_path_lams",
    "path_configs_json",
)

ST_IDENTICAL = "IDENTICAL"
ST_ALLOWED = "ALLOWED-DIFF"
ST_DIFFERS = "DIFFERS"
ST_CLOSE = "CLOSE"
ST_ONLY_REF = "ONLY-IN-REF"
ST_ONLY_NEW = "ONLY-IN-NEW"
ST_UNREADABLE = "UNREADABLE"


class Unreadable(object):
    """Placeholder for a key np.load refused (pickled object array)."""

    def __init__(self, msg):
        self.msg = msg


def read_key(npz, key):
    try:
        return np.asarray(npz[key])
    except ValueError as exc:      # object array with allow_pickle=False
        return Unreadable(str(exc))


def scalar_value(a):
    """Python value of a 0-d array (bytes decoded to str)."""
    v = a.item()
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return v


def json_safe(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if np.isfinite(f) else repr(f)
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def describe(a):
    """Shape / dtype plus value (0-d) or min / max (numeric arrays)."""
    d = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.ndim == 0:
        d["value"] = json_safe(scalar_value(a))
        return d
    if a.size == 0:
        return d
    kind = a.dtype.kind
    if kind == "f":
        finite = a[np.isfinite(a)]
        d["n_nonfinite"] = int(a.size - finite.size)
        if finite.size:
            d["min"] = float(finite.min())
            d["max"] = float(finite.max())
    elif kind in "biu":
        d["min"] = json_safe(a.min())
        d["max"] = json_safe(a.max())
    return d


def values_equal(a, b):
    """np.array_equal, with NaN == NaN for float dtypes and by-value
    comparison for 0-d arrays."""
    if a.shape != b.shape:
        return False
    if a.ndim == 0:
        va, vb = scalar_value(a), scalar_value(b)
        if (isinstance(va, float) and isinstance(vb, float)
                and np.isnan(va) and np.isnan(vb)):
            return True
        try:
            return bool(va == vb)
        except Exception:
            return False
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        try:
            return bool(np.array_equal(a, b, equal_nan=True))
        except TypeError:          # numpy < 1.19
            both_nan = np.isnan(a) & np.isnan(b)
            return bool(np.all((a == b) | both_nan))
    try:
        return bool(np.array_equal(a, b))
    except Exception:
        return False


def bytes_equal(a, b):
    """Strict byte-level equality; None when not applicable (object dtype)."""
    if a.dtype.kind == "O" or b.dtype.kind == "O":
        return None
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(a.tobytes() == b.tobytes())


def numeric_delta(a, b):
    """Delta statistics for two same-shape numeric arrays (float64)."""
    if (a.shape != b.shape or a.size == 0
            or a.dtype.kind not in "biuf" or b.dtype.kind not in "biuf"):
        return None
    x = a.astype(np.float64, copy=False)
    y = b.astype(np.float64, copy=False)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        diff = x - y
        both_nan = np.isnan(x) & np.isnan(y)
        differing = ~((x == y) | both_nan)
        absd = np.abs(diff)
        finite = np.isfinite(absd)
        denom = np.maximum(np.abs(x), np.abs(y))
        rel = np.where(denom > 0, absd / np.where(denom > 0, denom, 1.0), 0.0)
    out = {"n_differing": int(differing.sum()), "n_total": int(x.size)}
    if finite.any():
        out["max_abs_delta"] = float(absd[finite].max())
        out["max_rel_delta"] = float(rel[finite].max())
        out["delta_min"] = float(diff[finite].min())
        out["delta_max"] = float(diff[finite].max())
    else:
        out["max_abs_delta"] = out["max_rel_delta"] = None
        out["delta_min"] = out["delta_max"] = None
    return out


def compare_key(key, a, b, allowed, rtol=0.0, atol=0.0):
    rec = {"key": key, "allowed": bool(allowed), "status": None,
           "ref": None, "new": None, "shape_equal": None,
           "dtype_equal": None, "values_equal": None, "bytes_equal": None,
           "within_tol": None, "delta": None, "note": ""}
    if isinstance(a, Unreadable) or isinstance(b, Unreadable):
        rec["status"] = ST_UNREADABLE
        rec["note"] = "pickled object array; rerun with --allow-pickle"
        return rec
    if a is None or b is None:
        rec["status"] = ST_ONLY_NEW if a is None else ST_ONLY_REF
        if a is not None:
            rec["ref"] = describe(a)
        if b is not None:
            rec["new"] = describe(b)
        return rec

    rec["ref"], rec["new"] = describe(a), describe(b)
    rec["shape_equal"] = bool(a.shape == b.shape)
    rec["dtype_equal"] = bool(a.dtype == b.dtype)
    rec["values_equal"] = values_equal(a, b)
    rec["bytes_equal"] = bytes_equal(a, b)
    if a.ndim == 0 and b.ndim == 0:
        identical = rec["values_equal"]          # scalar keys: by value
        if identical and not rec["dtype_equal"]:
            rec["note"] = "equal by value, dtype differs"
    else:
        identical = (rec["shape_equal"] and rec["dtype_equal"]
                     and rec["values_equal"])
        if identical and rec["bytes_equal"] is False:
            rec["note"] = "equal values, bytes differ (NaN payload / signed zero)"
    if identical:
        rec["status"] = ST_IDENTICAL
        return rec
    rec["delta"] = numeric_delta(a, b)
    close = False
    if ((rtol > 0 or atol > 0) and rec["shape_equal"] and a.ndim > 0
            and a.dtype.kind in "biuf" and b.dtype.kind in "biuf"):
        try:
            close = bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
        except TypeError:
            close = False
    rec["within_tol"] = close
    if close:
        rec["status"] = ST_CLOSE
    else:
        rec["status"] = ST_ALLOWED if allowed else ST_DIFFERS
    return rec


def _fmt_side(d):
    if d is None:
        return "-"
    if "value" in d:
        v = d["value"]
        s = v if isinstance(v, str) else repr(v)
        if len(s) > 36:
            s = s[:33] + "..."
        return "%s %r" % (d["dtype"], s)
    return "%s %s" % (tuple(d["shape"]), d["dtype"])


def _fmt_note(rec):
    parts = []
    if rec["note"]:
        parts.append(rec["note"])
    if rec["status"] in (ST_DIFFERS, ST_ALLOWED, ST_CLOSE):
        d = rec["delta"]
        if d is not None and d.get("max_abs_delta") is not None:
            parts.append("max|d|=%.3e rel=%.3e n_diff=%d/%d" % (
                d["max_abs_delta"], d["max_rel_delta"],
                d["n_differing"], d["n_total"]))
        elif (rec["ref"] is not None and "value" in rec["ref"]
                and rec["new"] is not None and "value" in rec["new"]):
            parts.append("value differs")
        elif rec["shape_equal"] is False:
            parts.append("shape mismatch")
        elif rec["dtype_equal"] is False:
            parts.append("dtype mismatch")
        for side in ("ref", "new"):
            dd = rec[side]
            if dd is not None and "min" in dd:
                parts.append("%s in [%.6g, %.6g]" % (side, dd["min"], dd["max"]))
    return "; ".join(parts)


def _status_label(r):
    if r["status"] == ST_CLOSE:
        return "CLOSE (within tol)"
    if r["allowed"] and r["status"] != ST_IDENTICAL:
        return r["status"] + " (allowed)"
    return r["status"]


def _grid_signature_fn():
    """flow_hyperelastic/flow_utils.grid_signature, loaded by path (None if
    that file is not next to this directory)."""
    try:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "flow_hyperelastic", "flow_utils.py")
        spec = importlib.util.spec_from_file_location("_compare_flow_utils", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.grid_signature
    except Exception:
        return None


def grid_identity(npz, signature_fn):
    """{"signature", "shape", "n_admissible"} of one file, or None when it has
    no I1_grid / I2_grid / admissibility_mask (or the signature function is
    unavailable)."""
    if signature_fn is None or not all(k in npz.files for k in
                                       ("I1_grid", "I2_grid", "admissibility_mask")):
        return None
    rep = "principal_stretch"
    if "representation" in npz.files:
        rep = str(scalar_value(np.asarray(npz["representation"])))
    mask = np.asarray(npz["admissibility_mask"])
    try:
        sig = signature_fn(npz["I1_grid"], npz["I2_grid"], mask, rep)
    except Exception as exc:
        return {"signature": None, "error": str(exc)}
    return {"signature": sig, "representation": rep, "shape": list(mask.shape),
            "n_admissible": int(np.asarray(mask, dtype=bool).sum())}


def print_table(records, ref_path, new_path):
    rows = [(r["key"], _status_label(r),
             _fmt_side(r["ref"]), _fmt_side(r["new"]), _fmt_note(r))
            for r in records]
    header = ("KEY", "STATUS", "REF shape/dtype", "NEW shape/dtype", "NOTE")
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)] if rows \
        else [len(h) for h in header]
    widths[-1] = 0   # last column unpadded
    line = "  ".join(str(x).ljust(w) for x, w in zip(header, widths))
    print("ref: %s" % ref_path)
    print("new: %s" % new_path)
    print(line.rstrip())
    print("-" * max(len(line.rstrip()), 20))
    for row in rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(row, widths)).rstrip())


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference hyperelastic_db.npz")
    ap.add_argument("--new", required=True, help="new / variant hyperelastic_db.npz")
    ap.add_argument("--report", default=None, metavar="OUT.json",
                    help="write the full per-key comparison as JSON")
    ap.add_argument("--allow-keys", default=",".join(DEFAULT_ALLOW_KEYS),
                    help="comma-separated keys that may differ (default: the six "
                         "stress-path tables and path_configs_json; '' = none)")
    ap.add_argument("--allow-pickle", action="store_true",
                    help="pass allow_pickle=True to np.load (only for trusted files)")
    ap.add_argument("--rtol", type=float, default=0.0,
                    help="relative tolerance for CLOSE (default 0 = exact)")
    ap.add_argument("--atol", type=float, default=0.0,
                    help="absolute tolerance for CLOSE (default 0 = exact)")
    args = ap.parse_args(argv)
    if args.rtol < 0 or args.atol < 0:
        print("error: --rtol/--atol must be >= 0", file=sys.stderr)
        return 2

    for path in (args.ref, args.new):
        if not os.path.isfile(path):
            print("error: no such file: %s" % path, file=sys.stderr)
            return 2
    allow = set(k.strip() for k in args.allow_keys.split(",") if k.strip())

    ref = np.load(args.ref, allow_pickle=args.allow_pickle)
    new = np.load(args.new, allow_pickle=args.allow_pickle)
    keys = list(ref.files) + [k for k in new.files if k not in ref.files]

    records = []
    for k in keys:
        a = read_key(ref, k) if k in ref.files else None
        b = read_key(new, k) if k in new.files else None
        records.append(compare_key(k, a, b, k in allow,
                                   rtol=args.rtol, atol=args.atol))

    print_table(records, args.ref, args.new)

    signature_fn = _grid_signature_fn()
    grid = {"ref": grid_identity(ref, signature_fn), "new": grid_identity(new, signature_fn)}
    if grid["ref"] and grid["new"] and grid["ref"].get("signature") and grid["new"].get("signature"):
        grid["identical"] = grid["ref"]["signature"] == grid["new"]["signature"]
        print("grid: %s (signature %s... vs %s...)" % (
            "IDENTICAL" if grid["identical"] else "DIFFERS",
            grid["ref"]["signature"][:16], grid["new"]["signature"][:16]))
    else:
        grid["identical"] = None
        print("grid: not compared (grid keys or flow_utils.grid_signature unavailable)")

    passing = (ST_IDENTICAL, ST_CLOSE)
    failures = [r["key"] for r in records
                if r["status"] not in passing and not r["allowed"]]
    n_ident = sum(1 for r in records if r["status"] == ST_IDENTICAL)
    n_close = sum(1 for r in records if r["status"] == ST_CLOSE)
    n_allowed = sum(1 for r in records
                    if r["status"] not in passing and r["allowed"])
    ok = not failures
    print()
    print("Summary: %d keys -- %d identical, %d within tolerance "
          "(rtol=%g, atol=%g), %d allowed difference(s), "
          "%d non-allowed difference(s)%s" % (
              len(records), n_ident, n_close, args.rtol, args.atol, n_allowed,
              len(failures), (": " + ", ".join(failures)) if failures else ""))
    print("RESULT: %s" % ("OK -- all non-allowed keys identical (exit 0)" if ok
                          else "FAIL -- non-allowed keys differ (exit 1)"))

    if args.report:
        report = {
            "ref": os.path.abspath(args.ref),
            "new": os.path.abspath(args.new),
            "allow_keys": sorted(allow),
            "rtol": args.rtol,
            "atol": args.atol,
            "ok": ok,
            "exit_code": 0 if ok else 1,
            "n_keys": len(records),
            "n_identical": n_ident,
            "n_within_tolerance": n_close,
            "n_allowed_differences": n_allowed,
            "non_allowed_differences": failures,
            "grid": grid,
            "keys": {r["key"]: {kk: vv for kk, vv in r.items() if kk != "key"}
                     for r in records},
        }
        report_dir = os.path.dirname(os.path.abspath(args.report))
        if report_dir and not os.path.isdir(report_dir):
            os.makedirs(report_dir)
        with open(args.report, "w") as f:
            json.dump(report, f, indent=2)
        print("report written to %s" % args.report)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
