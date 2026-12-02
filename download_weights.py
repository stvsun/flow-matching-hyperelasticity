#!/usr/bin/env python3
"""Download and verify pre-trained flow-matching weights, database, and ensembles from Hugging Face.

Repository: https://huggingface.co/stvsun/flow-matching-hyperelastic

Usage:
    python download_weights.py                      # canonical checkpoint, G3 DB, pools & 20-member ensemble
    python download_weights.py --subset all         # also download nn_baseline/ and ablation/ checkpoints
    python download_weights.py --verify-only        # verify an existing ./weights directory against SHA-256
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
HF_REPO_ID = "stvsun/flow-matching-hyperelastic"

CANONICAL_PATTERNS = [
    "canonical/*",
    "argon_v2_G3_s2027_ft3600/ens_argon_v2_G3_s2027_ft3600/*",
]


def verify_canonical(canonical_dir: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "flow_hyperelastic"))
    import canonical_model as cm  # noqa: E402

    os.environ["FLOW_CANONICAL_ROOT"] = str(canonical_dir.resolve())
    os.environ["FLOW_CANONICAL_RECORD"] = str((REPO_ROOT / "CANONICAL_MODEL.json").resolve())
    rc = cm.main(["verify"])
    if rc != 0:
        raise SystemExit(f"SHA-256 verification failed with exit code {rc}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "weights",
                    help="Local target directory (default: ./weights)")
    ap.add_argument("--subset", choices=("canonical", "all"), default="canonical",
                    help="Download canonical model + ensemble only, or all ablation/baseline checkpoints")
    ap.add_argument("--verify-only", action="store_true",
                    help="Only run SHA-256 verification on an already downloaded directory")
    args = ap.parse_args()

    if not args.verify_only:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

        patterns = None if args.subset == "all" else CANONICAL_PATTERNS
        print(f"Downloading {HF_REPO_ID} ({args.subset}) -> {args.out_dir} ...")
        snapshot_download(
            repo_id=HF_REPO_ID,
            local_dir=str(args.out_dir),
            allow_patterns=patterns,
        )

    canonical_dir = args.out_dir / "canonical"
    if not canonical_dir.is_dir():
        raise SystemExit(f"Missing canonical directory: {canonical_dir}")

    print(f"\nVerifying SHA-256 checksums in {canonical_dir} against CANONICAL_MODEL.json ...")
    verify_canonical(canonical_dir)
    print("\nAll canonical files verified successfully.")
    print(f"  Checkpoint : {canonical_dir / 'checkpoint_selected.pt'}")
    print(f"  Database   : {canonical_dir / 'db' / 'hyperelastic_db.npz'}")
    ens_dir = args.out_dir / "argon_v2_G3_s2027_ft3600" / "ens_argon_v2_G3_s2027_ft3600"
    if ens_dir.is_dir():
        print(f"  Ensemble   : {ens_dir}")


if __name__ == "__main__":
    main()
