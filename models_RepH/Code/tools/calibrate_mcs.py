# -*- coding: utf-8 -*-
"""Calibrate the MCS per-level, per-group lift scales on the train split only.

For every encoder level l in {1, 2} and group g we collect the spatial
coordinate norms |F_{l,g,p}|_2 (d = 8) of both dates, take the 95th percentile
and set

    s_l = clip(r* / (Q95 + eps), s_min, s_max),   r* = 1, eps = 1e-8,
    s_min = 1e-3, s_max = 10

The same scalar s_l is shared by A and B (the relative displacement is
antisymmetric) and by every MCS arm.  No label or test image is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.dataset import Dataset  # noqa: E402
from dataset import casa_transforms as transforms  # noqa: E402
from model.mobilenet_v2 import mobilenet_v2  # noqa: E402

MEAN = (0.485, 0.456, 0.406) * 2
STD = (0.229, 0.224, 0.225) * 2
D = 8


def make_loader(root: Path, batch_size: int, workers: int):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / "train.txt"),
                   transform=transforms.Compose(operations))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


@torch.no_grad()
def collect(encoder, loader, device, limit: int, batch_size: int):
    """Return per-level, per-group norm tensors [N, G] over all sampled dates."""
    chunks = {1: [], 2: []}
    seen = 0
    for images, _ in loader:
        if limit and seen >= limit:
            break
        images = images.to(device, dtype=torch.float32)
        fa = encoder(images[:, :3])
        fb = encoder(images[:, 3:])
        for level, index in ((1, 2), (2, 3)):
            for feature in (fa[index], fb[index]):
                f = feature.detach().float()
                b, c, h, w = f.shape
                g = c // D
                z = f.view(b, g, D, h, w).permute(0, 1, 3, 4, 2).reshape(-1, g, D)
                chunks[level].append(z.norm(dim=2).cpu())
        seen += int(images.shape[0])
    return {level: torch.cat(parts, dim=0) for level, parts in chunks.items()}, seen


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
    norms, seen = collect(encoder, loader, device, args.limit, args.batch_size)
    if seen == 0:
        raise RuntimeError("no training batches were visited")

    scales, stats = {}, {}
    clamped = []
    for level in (1, 2):
        n = norms[level]
        q = torch.quantile(n, torch.tensor([0.5, 0.9, 0.95, 0.99]), dim=0)
        p95 = q[2]
        raw = args.target_radius / (p95 + 1e-8)
        s = raw.clamp(1e-3, 10.0)
        if bool((s != raw).any()):
            clamped.append(level)
        # one scalar per level, shared by A/B and all groups: mean of the
        # per-group scales keeps every group on the same radius scale.
        value = float(s.mean())
        scales[str(level)] = value
        stats[str(level)] = dict(
            groups=int(n.shape[1]), positions=int(n.shape[0]),
            p50=q[0].tolist(), p90=q[1].tolist(), p95=q[2].tolist(),
            p99=q[3].tolist(), max=n.max(dim=0).values.tolist(),
            per_group_scale=s.tolist(), scale=value,
            clamped=bool(level in clamped),
        )
        if value in (1e-3, 10.0):
            clamped.append(level)

    payload = dict(dataset=args.dataset_root.name, split="train", images=int(seen),
                   encoder_weights=args.pretrained, target_radius=args.target_radius,
                   eps=1e-8, s_min=1e-3, s_max=10,
                   method="Q95 of per-position d=8 group norm over the fixed "
                          "first-N train pairs; p95 -> group scale -> level mean",
                   scales=scales, stats=stats, clamped_levels=sorted(set(clamped)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
