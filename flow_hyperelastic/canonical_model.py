"""The canonical flow model: reader of flow_hyperelastic_v2/CANONICAL_MODEL.json.

The record is written by scripts/promote_canonical.py when a model is promoted.
It names the promoted directory (``root``), the files in it (``paths``: keys ->
paths relative to ``root``), the sha256 of every file (``files``), the grid
signature, the training record, the selection evidence and the headline
harness numbers. Scripts and tools take their default checkpoint, database and
pools from here instead of hard-coding a model; an explicit argument or
environment variable still wins.

Standard library only, so any interpreter can run it (shell defaults call it
before a venv is active).

Environment:
  FLOW_CANONICAL_RECORD   another record file (default: the repository's
                          flow_hyperelastic_v2/CANONICAL_MODEL.json)
  FLOW_CANONICAL_ROOT     the promoted directory somewhere else (e.g. a
                          Hugging Face download); relative paths resolve
                          against it instead of the record's ``root``

CLI:
  python canonical_model.py get checkpoint      # absolute path of a 'paths' key
  python canonical_model.py get grid_signature  # or a top-level scalar field
  python canonical_model.py keys                # the 'paths' keys
  python canonical_model.py verify [--quick]    # sha256 of every file (exit 1 on a mismatch)
  python canonical_model.py show                # summary
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RECORD = os.path.join(os.path.dirname(HERE), "CANONICAL_MODEL.json")
SCHEMA = "flow_canonical_model/1"

# Scalar fields `get` returns besides the 'paths' keys (dotted = nested).
SCALAR_FIELDS = {
    "root": ("root",),
    "name": ("name",),
    "label": ("model", "label"),
    "run": ("model", "run"),
    "epoch": ("model", "selected_epoch"),
    "grid_name": ("grid", "name"),
    "grid_signature": ("grid", "signature"),
    "checkpoint_sha256": ("model", "checkpoint_sha256"),
    "db_sha256": ("database", "sha256"),
    "hf_repo": ("public_location", "huggingface_repo"),
}


class CanonicalRecordError(RuntimeError):
    pass


def record_path(path=None):
    return path or os.environ.get("FLOW_CANONICAL_RECORD") or DEFAULT_RECORD


def load(path=None):
    """The record as a dict (checked for the schema and the required blocks)."""
    p = record_path(path)
    if not os.path.isfile(p):
        raise CanonicalRecordError(f"canonical model record not found: {p}")
    with open(p) as f:
        rec = json.load(f)
    if rec.get("schema") != SCHEMA:
        raise CanonicalRecordError(f"{p}: schema {rec.get('schema')!r}, expected {SCHEMA!r}")
    for key in ("root", "paths", "files"):
        if key not in rec:
            raise CanonicalRecordError(f"{p}: missing '{key}'")
    return rec


def root(rec=None, override=None):
    rec = rec if rec is not None else load()
    return override or os.environ.get("FLOW_CANONICAL_ROOT") or rec["root"]


def path(key, rec=None, root_dir=None):
    """Absolute path of ``key`` in the record's 'paths' block."""
    rec = rec if rec is not None else load()
    if key not in rec["paths"]:
        raise CanonicalRecordError(f"unknown key {key!r}; keys: {', '.join(sorted(rec['paths']))}")
    rel = rec["paths"][key]
    if os.path.isabs(rel):
        raise CanonicalRecordError(f"paths.{key} must be relative to root, got {rel!r}")
    return os.path.join(root(rec, root_dir), rel)


def field(name, rec=None):
    rec = rec if rec is not None else load()
    if name not in SCALAR_FIELDS:
        raise CanonicalRecordError(f"unknown field {name!r}")
    v = rec
    for k in SCALAR_FIELDS[name]:
        if not isinstance(v, dict) or k not in v:
            raise CanonicalRecordError(f"record has no {'.'.join(SCALAR_FIELDS[name])}")
        v = v[k]
    return v


def get(name, rec=None, root_dir=None):
    """A 'paths' key (absolute path) or a scalar field."""
    rec = rec if rec is not None else load()
    if name in rec["paths"]:
        return path(name, rec, root_dir)
    if name == "root":
        return root(rec, root_dir)
    return field(name, rec)


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verify(rec=None, root_dir=None, quick=False):
    """[(relpath, problem)] for every file of the record that is missing, has
    another size or (unless ``quick``) another sha256. Empty = verified."""
    rec = rec if rec is not None else load()
    base = root(rec, root_dir)
    bad = []
    for rel, info in sorted(rec["files"].items()):
        p = os.path.join(base, rel)
        if not os.path.isfile(p):
            bad.append((rel, "missing"))
            continue
        size = os.path.getsize(p)
        if "bytes" in info and size != info["bytes"]:
            bad.append((rel, f"size {size} != {info['bytes']}"))
            continue
        if not quick:
            h = sha256_file(p)
            if h != info["sha256"]:
                bad.append((rel, f"sha256 {h} != {info['sha256']}"))
    for key, rel in rec["paths"].items():
        if rel not in rec["files"] and not any(f.startswith(rel.rstrip("/") + "/") for f in rec["files"]):
            bad.append((rel, f"paths.{key} names no recorded file"))
    return bad


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", default=None, help="record file (default: $FLOW_CANONICAL_RECORD or the repository's)")
    ap.add_argument("--root", default=None, help="promoted directory (default: $FLOW_CANONICAL_ROOT or the record's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get")
    g.add_argument("name")
    sub.add_parser("keys")
    v = sub.add_parser("verify")
    v.add_argument("--quick", action="store_true", help="existence and size only")
    sub.add_parser("show")
    a = ap.parse_args(argv)
    try:
        rec = load(a.record)
        if a.cmd == "get":
            print(get(a.name, rec, a.root))
        elif a.cmd == "keys":
            print("\n".join(sorted(rec["paths"])))
        elif a.cmd == "verify":
            bad = verify(rec, a.root, quick=a.quick)
            for rel, why in bad:
                print(f"FAIL {rel}: {why}")
            n = len(rec["files"])
            print(f"{'OK' if not bad else 'FAILED'}: {n - len(bad)}/{n} files "
                  f"{'present' if a.quick else 'verified by sha256'} under {root(rec, a.root)}")
            return 0 if not bad else 1
        elif a.cmd == "show":
            m, gr = rec.get("model", {}), rec.get("grid", {})
            print(f"{rec.get('name')}: run {m.get('run')} epoch {m.get('selected_epoch')} "
                  f"grid {gr.get('name')} {str(gr.get('signature'))[:16]}...")
            print(f"root {root(rec, a.root)}")
            for k in sorted(rec["paths"]):
                print(f"  {k:<18} {path(k, rec, a.root)}")
    except CanonicalRecordError as e:
        print(f"canonical_model: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_main())
