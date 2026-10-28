"""Print a checkpoint's provenance and metrics without its tensors.

Usage: python inspect_checkpoint.py <checkpoint.pt> [--json]
"""
import argparse, json, sys, os
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def summarize(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from generate_flow import infer_checkpoint_config
    state = ck.get("ema_model_state") or ck.get("model_state") or {}
    n_params = int(sum(v.numel() for v in state.values() if hasattr(v, "numel")))
    out = {
        "path": path,
        "epoch": ck.get("epoch"), "loss": ck.get("loss"), "val_mse": ck.get("val_mse"),
        "heldout_ep": ck.get("heldout_ep"),
        "n_params": n_params,
        "has_optimizer_state": "optimizer_state" in ck,
        "norm_params": ck.get("norm_params"),
        "inferred": infer_checkpoint_config(ck),
        "flow_config": ck.get("flow_config"),
        "grid_config": ck.get("grid_config"),
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    s = summarize(a.checkpoint)
    print(json.dumps(s, indent=1, default=str))
