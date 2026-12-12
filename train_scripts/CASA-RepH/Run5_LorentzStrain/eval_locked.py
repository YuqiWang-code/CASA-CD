"""Evaluate a locked V4-F checkpoint on the official test split once.

Fixed protocol: load best val checkpoint, switch_to_deploy, forward test split
at threshold 0.5, write TP/FP/FN/TN and metrics.  No tuning of any kind.

Usage (server, from runtime/Code):
  python3 eval_locked.py --checkpoint PATH/best_model.pth --dataset-root /share_datasets/CD/SYSU-CD-256 \
      --out outputs/.../test_locked.json --la-arm h-la-c-rep --manifest runtime/v5-strain/runtime_manifest.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from casa_net import CASANet
from dataset.dataset import CDDataset
from dataset.augmentation import CDTransform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--la-arm", default=argparse.SUPPRESS)
    ap.add_argument("--strain-arm", default=argparse.SUPPRESS)
    ap.add_argument("--module", default="none")
    ap.add_argument("--tar-variant", default="reparam")
    ap.add_argument("--decoder-variant", default="reparam")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--manifest", default=None)
    args = ap.parse_args()

    root = Path(args.dataset_root)
    ds = CDDataset(
        str(root / "test" / "A"), str(root / "test" / "B"), str(root / "test" / "label"),
        CDTransform((256, 256), mode="val"))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    kwargs = dict(
        pretrained_path=None,  # state_dict is loaded below
        module=args.module, tar_variant=args.tar_variant,
        decoder_variant=args.decoder_variant)
    la = getattr(args, "la_arm", None)
    strain = getattr(args, "strain_arm", None)
    if la is not None:
        kwargs["la_arm"] = la
    if strain is not None:
        kwargs["strain_arm"] = strain
    model = CASANet(**kwargs)
    ck = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.switch_to_deploy().cuda().eval()

    tp = fp = fn = tn = 0
    with torch.no_grad():
        for image, target in loader:
            image, target = image.cuda(), target.cuda()
            prob = model.predict(image)[0]
            pred = prob > 0.5
            tgt = target > 0.5
            tp += int((pred & tgt).sum())
            fp += int((pred & ~tgt).sum())
            fn += int((~pred & tgt).sum())
            tn += int((~pred & ~tgt).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    oa = (tp + tn) / max(tp + fp + fn + tn, 1)
    out = dict(
        checkpoint=str(args.checkpoint), la_arm=la, strain_arm=strain,
        threshold=0.5, tp=tp, fp=fp, fn=fn, tn=tn,
        precision=prec, recall=rec, f1=f1, iou=iou, oa=oa,
        source="eval_locked.py (deploy model, test split accessed once)")
    if args.manifest:
        try:
            src = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            out["runtime_source_manifest_sha256"] = src.get("sha256")
        except Exception:
            pass
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("[TEST-LOCKED] " + json.dumps(out))


if __name__ == "__main__":
    main()
