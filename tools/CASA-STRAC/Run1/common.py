"""Shared plumbing for the Run1 diagnostics on a trained checkpoint.

Every probe loads one trained arm, keeps the model in eval mode and patches only
the branch under test, so the frozen weights are never touched.  Outputs are
JSON plus a per-image ``.npz`` in the same 256² frame the trainer reports.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
MODELS = Path(os.environ.get("STRAC_MODELS", REPO / "models"))
ROOT = Path(os.environ.get("STRAC_ROOT", "/home/yqwang/outputs/CASA-CD/CASA-STRAC/Run1"))
sys.path.insert(0, str(MODELS))

from model.casa_net import CASANet  # noqa: E402

ARM_OPTIONS = {
    "LEGACY": dict(module="legacy"),
    "REFINE": dict(module="refine"),
    "STRAC_FIXED": dict(module="strac", kv_mode="fixed", source_rep="rep"),
    "STRAC_PLAIN": dict(module="strac", kv_mode="change", source_rep="plain"),
    "STRAC_FULL": dict(module="strac", kv_mode="change", source_rep="rep"),
}


def training_module():
    import train_CASA  # noqa: E402
    return train_CASA


def checkpoint_state(path, prefer_best=True):
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict) or "state_dict" not in value:
        return value
    if prefer_best and value.get("best_state_dict") is not None:
        return value["best_state_dict"]
    return value["state_dict"]


def load(arm, checkpoint=None, seed=None, trained=True, device="cpu"):
    """Build an arm and load either a trained checkpoint or fresh weights."""
    options = dict(ARM_OPTIONS[arm])
    model = CASANet(None, context_seed=2333 if seed is None else seed, **options)
    if trained:
        if checkpoint is None:
            raise SystemExit(f"{arm}: --checkpoint is required unless --dry-run")
        model.load_state_dict(checkpoint_state(Path(checkpoint)), strict=True)
    model.to(device).eval()
    return model


def val_loader(dataset, batch_size=8, workers=2):
    module = training_module()
    return module.make_loader(data_root() / dataset, "val",
                              batch_size=batch_size, workers=workers)


def data_root():
    return Path(os.environ.get("STRAC_DATA", "/share_datasets/CD"))


def evaluate(model, loader, device, per_image=None, diagnostics=False):
    module = training_module()
    return module.evaluate(model, loader, device, return_diagnostics=diagnostics,
                           per_image=per_image)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(f"[WRITE] {path}")


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--arm", choices=tuple(ARM_OPTIONS), default="STRAC_FULL")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--dataset", default="SYSU-CD-256")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=0, help="stop after N images (0 = all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="fresh weights, no checkpoint; plumbing check only")
    parser.add_argument("--synthetic", type=int, default=0,
                        help="use N random 256² pairs instead of the validation split")
    return parser


def output_path(args, name):
    if args.output:
        return Path(args.output)
    return ROOT / "analysis" / "diagnostics" / f"{name}-{args.arm}-{args.dataset}.json"


def synthetic_loader(batch_size=2, count=4):
    batches = []
    for _ in range(max(1, count // max(1, batch_size))):
        image = torch.randn(batch_size, 6, 256, 256)
        target = (torch.rand(batch_size, 1, 256, 256) > 0.9).float()
        batches.append((image, target))
    return batches


def limited(loader, limit):
    if not limit:
        return loader
    from itertools import islice
    return islice(loader, limit)
