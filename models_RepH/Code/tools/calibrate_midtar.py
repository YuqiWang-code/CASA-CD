# -*- coding: utf-8 -*-
"""Calibrate the RepH v8 midpoint scale lambda on the train split only.

For the second TAR scale's encoder features (32 channels at 32x32) we first
apply the same local spatial normalisation as the midpoint TAR stage

    x <- x / clamp_min(avg_pool2d(|x|, 7, 1, 3), 1e-3)

then collect the per-position d=8 group norms |x_{g,p}|_2 of both dates for a
fixed first-N (default 1024) list of train pairs, pool ALL of them (both dates,
all four groups, all positions) and take one global 95th percentile Q95

    lambda = 1 / (Q95 + eps),   eps = 1e-8.

The same scalar is shared by A and B, every family and every Rep/Plain arm.
No clipping, no target radius, no label or test image is touched.  Per-group
quantiles are kept in ``stats`` for traceability.
"""
from __future__ import annotations

import argparse
import json
import subprocess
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
EPS = 1e-8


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


def _code_version() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                             capture_output=True, text=True, check=False, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@torch.no_grad()
def collect(encoder, loader, device, limit: int):
    """Return (norms[positions*groups], pairs_used); exactly ``limit`` pairs."""
    chunks = []
    seen = 0
    for images, _ in loader:
        remaining = limit - seen if limit else images.shape[0]
        if remaining <= 0:
            break
        if images.shape[0] > remaining:
            images = images[:remaining]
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
    if limit and seen != limit:
        raise RuntimeError(f"requested {limit} pairs but train list only has {seen}")
    return torch.cat(chunks, dim=0), seen


def build_payload(args, norms, pairs: int, value: float) -> dict:
    q = torch.quantile(norms, torch.tensor([0.5, 0.9, 0.95, 0.99]), dim=0)
    flat = norms.flatten()
    global_q = torch.quantile(flat, torch.tensor([0.5, 0.9, 0.95, 0.99]))
    dataset = args.dataset or args.dataset_root.name
    return dict(
        dataset=dataset, split="train", pairs=int(pairs), images=int(pairs),
        encoder_weights=args.pretrained, layer=2, feature_index=FEATURE_INDEX,
        group_dim=D, groups=int(norms.shape[1]), limit=int(args.limit),
        eps=EPS,
        norm="local spatial normalisation x / clamp_min(avg_pool2d(|x|, 7, 1, 3), 1e-3)",
        calibration="merged_q95",
        method="merged Q95: pool both dates, all groups and all positions of "
               "local-normalised second-scale features for the fixed first-N "
               "train pairs; lambda = 1/(Q95 + eps)",
        scale=float(value), scales={"2": float(value)},
        stats=dict(
            positions=int(norms.shape[0]),
            global_p50=float(global_q[0]), global_p90=float(global_q[1]),
            global_p95=float(global_q[2]), global_p99=float(global_q[3]),
            global_max=float(flat.max()),
            per_group_p50=q[0].tolist(), per_group_p90=q[1].tolist(),
            per_group_p95=q[2].tolist(), per_group_p99=q[3].tolist(),
            per_group_max=norms.max(dim=0).values.tolist(),
        ),
        protocol="rep_h_v8_midtar_v1", git_commit=_code_version(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset", default="",
                        help="dataset name recorded in the scale file "
                             "(default: dataset-root basename)")
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1024,
                        help="exact number of train pairs used (0 = whole train list)")
    args = parser.parse_args()

    device = torch.device(args.device)
    encoder = mobilenet_v2(args.pretrained).to(device).eval()
    loader = make_loader(args.dataset_root, args.batch_size, args.num_workers)
    norms, pairs = collect(encoder, loader, device, args.limit)
    q95 = torch.quantile(norms.flatten(), 0.95)
    value = float(1.0 / (q95 + EPS))
    if not (value > 0.0 and value == value and value != float("inf")):
        raise RuntimeError(f"invalid midpoint scale {value}")
    payload = build_payload(args, norms, pairs, value)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
