"""Shared plumbing for the Run1 diagnostics on a trained checkpoint.

Every probe loads one trained arm, keeps it in eval mode and patches only the
branch under test, so the frozen weights are never touched.  Outputs are JSON
plus a per-image ``.npz`` in the same 256² frame the trainer reports.

``--checkpoint-kind best|last`` selects the tensor source explicitly (the
default ``best`` is the checkpoint the protocol selected); the file actually
read is recorded in every artifact so a report can never confuse the two.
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
PROTOCOL = "casa_strac_run1_v1"


def training_module():
    import train_CASA  # noqa: E402
    return train_CASA


def checkpoint_state(path, kind="best"):
    """Return ``(state_dict, source_name, checkpoint_path)`` for one checkpoint file."""
    path = Path(path)
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict) or "state_dict" not in value:
        return value, "state_dict", str(path)
    if kind == "best":
        if value.get("best_state_dict") is None:
            raise SystemExit(f"{path} carries no best_state_dict; use --checkpoint-kind last")
        return value["best_state_dict"], "best_state_dict", str(path)
    return value["state_dict"], "state_dict", str(path)


def checkpoint_for(arm, seed, dataset, root=None, kind="best"):
    """Default checkpoint location of one Run1 cell."""
    root = Path(root or os.environ.get("STRAC_CHECKPOINTS",
                                      "/share_datasets/yqwang/checkpoints/CASA-CD/CASA-STRAC/Run1"))
    return root / f"{arm}-{seed}" / dataset / ("best_model.pth" if kind == "best" else "last.pth")


def load(arm, checkpoint=None, seed=None, trained=True, device="cpu", kind="best"):
    options = dict(ARM_OPTIONS[arm])
    model = CASANet(None, context_seed=2333 if seed is None else seed, **options)
    if trained:
        if checkpoint is None:
            raise SystemExit(f"{arm}: --checkpoint is required unless --dry-run")
        state, source, _ = checkpoint_state(Path(checkpoint), kind)
        model.load_state_dict(state, strict=True)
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
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    print(f"[WRITE] {path}")


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--arm", choices=tuple(ARM_OPTIONS), default="STRAC_FULL")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoint-kind", choices=("best", "last"), default="best")
    parser.add_argument("--checkpoint-root", default=None,
                        help="checkpoint root used when --checkpoint is omitted")
    parser.add_argument("--dataset", default="SYSU-CD-256")
    parser.add_argument("--seed", type=int, default=2334)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after N images (0 = the whole split)")
    parser.add_argument("--dry-run", action="store_true",
                        help="fresh weights, no checkpoint; plumbing check only")
    parser.add_argument("--synthetic", type=int, default=0,
                        help="use N random 256² pairs instead of the validation split")
    return parser


def resolve_checkpoint(args):
    if args.dry_run:
        return None
    if args.checkpoint:
        return Path(args.checkpoint)
    return checkpoint_for(args.arm, args.seed, args.dataset,
                          root=args.checkpoint_root, kind=args.checkpoint_kind)


def output_path(args, name):
    if args.output:
        return Path(args.output)
    kind = "dryrun" if args.dry_run else args.checkpoint_kind
    return ROOT / "analysis" / "diagnostics" / (
        f"{name}-{PROTOCOL}-{args.arm}-{args.seed}-{args.dataset}-{kind}.json")


def batches(loader, limit):
    """Iterate batches while truncating the last one to at most *limit* images."""
    seen = 0
    for image, target in loader:
        if limit:
            room = limit - seen
            if room <= 0:
                return
            if image.shape[0] > room:
                image, target = image[:room], target[:room]
        seen += image.shape[0]
        yield image, target


def synthetic_loader(batch_size=2, count=4):
    batches_ = []
    for start in range(0, max(1, count), max(1, batch_size)):
        size = min(max(1, batch_size), max(1, count) - start)
        image = torch.randn(size, 6, 256, 256)
        target = (torch.rand(size, 1, 256, 256) > 0.9).float()
        batches_.append((image, target))
    return batches_


def provenance(args, model):
    """Common header for every diagnostics artifact."""
    context = getattr(model, "context", None)
    config = context.axis_report() if hasattr(context, "axis_report") else {}
    return dict(protocol=PROTOCOL, arm=args.arm, seed=args.seed, dataset=args.dataset,
                checkpoint_kind=("dry-run" if args.dry_run else args.checkpoint_kind),
                checkpoint=None if args.dry_run else str(resolve_checkpoint(args)),
                limit=args.limit, device=args.device, system=config)
