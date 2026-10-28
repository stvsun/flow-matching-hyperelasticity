"""Provenance helpers shared by the trainers and the benchmark harness."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _git(repo_root, *args):
    try:
        out = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


# Where the commit comes from when git cannot tell (a git-archive snapshot has
# no .git): the launcher's environment, the Euler snapshot convention (a file
# SNAPSHOT_COMMIT next to the extracted archive), then the repository's
# SOURCE_COMMIT, whose $Format:%H$ placeholder git archive expands
# (.gitattributes: "SOURCE_COMMIT export-subst"). The unexpanded placeholder
# (a work tree, or a plain copy of one) names no commit and is ignored.
SOURCE_COMMIT_ENV = "FLOW_SOURCE_COMMIT"
SOURCE_COMMIT_FILES = ("SNAPSHOT_COMMIT", "SOURCE_COMMIT")
_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")

# Modules whose bytes decide what a training run computes and how it selects
# its checkpoint; recorded as env["code_sha256"] (missing files are skipped).
CODE_FILES = ("train_flow_remote.py", "train_flow.py", "train_utils.py", "train_nn_baseline.py",
              "run_manifest.py", "grid_identity.py", "grid_coords.py", "grid_triangulation.py",
              "stress_obs.py", "stress_formulas.py", "flow_utils.py", "flow_unet.py", "flow_matching.py",
              "mesh_stress_operator.py", "generate_rubber_ensemble.py")


def _commit_token(text):
    """The commit named by ``text`` (its first token, 7-64 hex digits), else None."""
    tokens = (text or "").split()
    return tokens[0] if tokens and _COMMIT_RE.match(tokens[0]) else None


def source_commit(repo_root):
    """(commit, source): ``git rev-parse HEAD`` in ``repo_root``; outside a
    work tree $FLOW_SOURCE_COMMIT, then <repo_root>/SNAPSHOT_COMMIT, then
    <repo_root>/SOURCE_COMMIT. (None, None) when none of them names a commit."""
    commit = _git(repo_root, "rev-parse", "HEAD")
    if commit:
        return commit, "git"
    commit = _commit_token(os.environ.get(SOURCE_COMMIT_ENV))
    if commit:
        return commit, "env:" + SOURCE_COMMIT_ENV
    for name in SOURCE_COMMIT_FILES:
        try:
            with open(os.path.join(str(repo_root), name)) as f:
                commit = _commit_token(f.read())
        except OSError:
            continue
        if commit:
            return commit, "file:" + name
    return None, None


def code_sha256(code_dir=None, files=CODE_FILES):
    """{file: sha256} of the training modules in ``code_dir`` (default: the
    directory of this module)."""
    code_dir = code_dir or os.path.dirname(os.path.abspath(__file__))
    return {f: sha256_file(os.path.join(code_dir, f)) for f in files
            if os.path.isfile(os.path.join(code_dir, f))}


def collect_env_manifest(repo_root=None):
    """Commit, host, interpreter/library versions, GPUs, argv, timestamp.

    git.commit falls back to $FLOW_SOURCE_COMMIT / SNAPSHOT_COMMIT /
    SOURCE_COMMIT outside a work tree (source_commit; git.commit_source says
    which); code_sha256 identifies the training modules (CODE_FILES)."""
    repo_root = repo_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    commit, commit_source = source_commit(repo_root)
    m = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "argv": list(sys.argv),
        "cwd": os.getcwd(),
        "git": {"commit": commit, "commit_source": commit_source,
                "branch": _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(_git(repo_root, "status", "--porcelain")) if _git(repo_root, "status", "--porcelain") is not None else None},
        "code_sha256": code_sha256(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    for name in ("numpy", "scipy", "torch"):
        try:
            mod = __import__(name)
            m[name] = getattr(mod, "__version__", None)
        except Exception:
            m[name] = None
    try:
        import torch
        if torch.cuda.is_available():
            m["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            m["torch_cuda"] = torch.version.cuda
    except Exception:
        pass
    return m


def atomic_torch_save(obj, path):
    """Write to <path>.tmp then rename, so a full disk never truncates a checkpoint."""
    import torch
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# Run records a new run would overwrite (run_manifest.json) or append to
# (metrics.jsonl); a run that stopped before its first checkpoint leaves them.
RUN_RECORD_FILES = ("metrics.jsonl", "run_manifest.json")


def assert_fresh_save_dir(save_dir, allow_existing=False):
    """Refuse to start a run in a save_dir that already holds checkpoints or
    the run records (RUN_RECORD_FILES) of an earlier run."""
    os.makedirs(save_dir, exist_ok=True)
    names = sorted(os.listdir(save_dir))
    existing = [f for f in names if f.startswith("checkpoint_") and f.endswith(".pt")]
    records = [f for f in RUN_RECORD_FILES if f in names]
    if (existing or records) and not allow_existing:
        raise FileExistsError(
            f"{save_dir} already holds {len(existing)} checkpoint(s) ({existing[:3]}...)"
            + (f" and the run record(s) {records}" if records else "") + ". "
            "Choose a new --save_dir or pass --allow-existing-save-dir.")


def write_json(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)
