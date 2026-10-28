"""
Run manifest — SHA-256 of local files, git commit/dirty flag and environment,
optionally merged with a pre-computed checksum listing from Euler.

    python -m diag.manifest --out manifest.json --files a b c --euler-list list.txt

``--euler-list`` takes the output of ``sha256sum`` (``<hex>  <path>`` or
``<hex> *<path>`` per line; blank lines and ``#`` comments ignored) and stores
it under ``"euler"``. Local files whose basename also appears in the Euler
listing are compared (``"local_vs_euler"``: match / mismatch).
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
if FH not in sys.path:
    sys.path.insert(0, FH)

from run_manifest import sha256_file, collect_env_manifest, write_json  # noqa: E402


def parse_sha256sum_listing(path):
    """{path: sha256} from a sha256sum-format listing."""
    out = {}
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                continue
            digest, name = parts[0].lower(), parts[1].strip()
            if name.startswith("*"):          # binary-mode marker
                name = name[1:]
            out[name] = digest
    return out


def build_manifest(files, euler_list=None, repo_root=None, note=None):
    repo_root = repo_root or os.path.dirname(os.path.dirname(FH))
    m = {"env": collect_env_manifest(repo_root), "files": {}, "euler": None, "note": note}
    for p in files or []:
        entry = {"exists": os.path.isfile(p)}
        if entry["exists"]:
            entry["sha256"] = sha256_file(p)
            entry["size_bytes"] = int(os.path.getsize(p))
            entry["abspath"] = os.path.abspath(p)
        m["files"][p] = entry
    if euler_list:
        listing = parse_sha256sum_listing(euler_list)
        m["euler"] = {"listing_path": euler_list, "n_entries": len(listing), "sha256": listing}
        by_base = {}
        for name, digest in listing.items():
            by_base.setdefault(os.path.basename(name), []).append(digest)
        cmp = {}
        for p, entry in m["files"].items():
            if not entry.get("exists"):
                continue
            digests = by_base.get(os.path.basename(p))
            if digests:
                cmp[p] = "match" if entry["sha256"] in digests else "mismatch"
        m["local_vs_euler"] = cmp
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="manifest JSON to write")
    ap.add_argument("--files", nargs="*", default=[], help="local files to hash")
    ap.add_argument("--euler-list", "--euler_list", dest="euler_list", default=None,
                    help="sha256sum output computed on Euler")
    ap.add_argument("--repo-root", "--repo_root", dest="repo_root", default=None)
    ap.add_argument("--note", default=None, help="free-text note stored in the manifest")
    args = ap.parse_args(argv)

    m = build_manifest(args.files, args.euler_list, args.repo_root, args.note)
    write_json(m, args.out)
    g = m["env"].get("git", {})
    print(f"[manifest] git {g.get('commit')} ({g.get('branch')}{', dirty' if g.get('dirty') else ''}); "
          f"{len(m['files'])} local file(s)"
          + (f"; euler listing: {m['euler']['n_entries']} entries" if m["euler"] else ""))
    for p, e in m["files"].items():
        print(f"    {(e.get('sha256') or 'MISSING')[:16]:<16} {p}"
              + (f"  [{m['local_vs_euler'][p]}]" if p in (m.get("local_vs_euler") or {}) else ""))
    print(f"[manifest] wrote {args.out}")
    return m


if __name__ == "__main__":
    main()
