# -*- coding: utf-8 -*-
"""Calibrate the RepH v8 midpoint scale lambda on the train split only.

For the second TAR scale's encoder features (32 channels at 32x32) we first
apply the same local spatial normalisation as the midpoint TAR stage

    x <- x / clamp_min(avg_pool2d(|x|, 7, 1, 3), 1e-3)

then collect the per-position d=8 group norms |x_{g,p}|_2 of both dates, take
the 95th percentile per group (dim=0), turn each group's percentile into a
scale s_g = clip(r* / (Q95_g + eps), s_min, s_max) and average over groups to
obtain one shared scalar

    lambda = mean_g s_g,   r* = 1, eps = 1e-8, s_min = 1e-3, s_max = 10.

The same scalar is shared by A and B, every family and every Rep/Plain arm.
No label or test image is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.dataset import Dataset  # noqa: E402
from dataset import casa_transforms as transforms  # noqa: E402
from model.mobilenet_v2 import mobilenet_v2  # noqa: E402

MEAN = (0.485, 0.456, 0.406) * 2
STD = (0.229, 0.224, 0.225) * 2
D = 8
FEATURE_INDEX = 2  # second TAR stage input: 32 channels at 32x32


def make_loader(root: Path, batch_size: int, workers: int):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / "train.txt"),
                   transform=transforms.Compose(operations))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


def local_norm(feature: torch.Tensor) -> torch.Tensor:
    """Energy-floored local normalisation matching MidpointTARStage."""
    return feature / F.avg_pool2d(feature.abs(), 7, 1, 3).clamp_min(1e-3)


@torch.no_grad()
def collect(encoder, loader, device, limit: int):
    chunks = []
    seen = 0
    for images, _ in loader:
        if limit and seen >= limit:
            break
        images = images.to(device, dtype=torch.float32)
        fa = encoder(images[:, :3])
        fb = encoder(images[:, 3:])
        for feature in (fa[FEATURE_INDEX], fb[FEATURE_INDEX]):
            f = local_norm(feature.detach().float())
            b, c, h, w = f.shape
            assert c % D == 0, f"second-scale channels {c} not divisible by {D}"
            g = c // D
            z = f.view(b, g, D, h, w).permute(0, 1, 3, 4, 2).reshape(-1, g, D)
            chunks.append(z.norm(dim=2).cpu())
        seen += int(images.shape[0])
    if not chunks:
        raise RuntimeError("no training batches were visited")
    return torch.cat(chunks, dim=0), seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1024,
                        help="pairs used for the percentile estimate (0 = whole train list)")
    parser.add_argument("--target-radius", type=float, default=1.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    encoder = mobilenet_v2(args.pretrained).to(device).eval()
    loader = make_loader(args.dataset_root, args.batch_size, args.num_workers)
    norms, seen = collect(encoder, loader, device, args.limit)

    q = torch.quantile(norms, torch.tensor([0.5, 0.9, 0.95, 0.99]), dim=0)
    p95 = q[2]
    raw = args.target_radius / (p95 + 1e-8)
    s = raw.clamp(1e-3, 10.0)
    value = float(s.mean())
    payload = dict(
        dataset=args.dataset_root.name, split="train", images=int(seen),
        encoder_weights=args.pretrained, target_radius=args.target_radius,
        eps=1e-8, s_min=1e-3, s_max=10, layer=2, feature_index=FEATURE_INDEX,
        norm="local spatial normalisation x / clamp_min(avg_pool2d(|x|, 7, 1, 3), 1e-3)",
        method="Q95 of per-position d=8 group norm over both dates, fixed first-N "
               "train pairs, local-normalised second-scale features; "
               "p95 -> group scale -> mean over groups",
        scales={"2": value}, lam=value,
        stats=dict(
            groups=int(norms.shape[1]), positions=int(norms.shape[0]),
            p50=q[0].tolist(), p90=q[1].tolist(), p95=q[2].tolist(),
            p99=q[3].tolist(), max=norms.max(dim=0).values.tolist(),
            per_group_scale=s.tolist(), scale=value,
            clamped=bool((s != raw).any()),
        ),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
