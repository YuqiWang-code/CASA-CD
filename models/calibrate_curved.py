# -*- coding: utf-8 -*-
"""Calibrate per-stage, per-group initial curvatures for RepH-v9 curved TAR.

For each of the four TAR input scales the encoder features are first passed
through the same local spatial normalisation as ``CurvedTARStage`` (7x7
replicate-padded mean magnitude, floor 1e-3).  We then collect the norm of
every 8-channel group at every position for both dates over a fixed first-N
(default 1024) list of training pairs, take the per-group 95th percentile Q95
over both dates and all positions, and set

    s_g = clamp(1 / (Q95_g + eps), 1e-3, 4.0),   eps = 1e-8.

Only training images are read; no label, validation or test image is touched.
The resulting JSON is consumed by ``train_CASA.py --curv-calibration`` and
starts the learned per-group curvature at the radius the encoder actually
produces at each scale.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

MODELS = Path(__file__).resolve().parent
REPO = MODELS.parent
sys.path.insert(0, str(MODELS))

from dataset.dataset import Dataset  # noqa: E402
from dataset import casa_transforms as transforms  # noqa: E402
from model.layers.curved_tar import MAX_SCALE, MIN_SCALE, local_norm  # noqa: E402
from model.mobilenet_v2 import mobilenet_v2  # noqa: E402

MEAN = (0.485, 0.456, 0.406) * 2
STD = (0.229, 0.224, 0.225) * 2
D = 8
EPS = 1e-8
STAGE_GROUPS = {1: 3, 2: 4, 3: 12, 4: 40}
PROTOCOL = "rep_h_v9_curved_tri_v1"


def make_loader(root: Path, batch_size: int, workers: int):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / "train.txt"),
                   transform=transforms.Compose(operations))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


def _code_version() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO),
                             capture_output=True, text=True, check=False, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@torch.no_grad()
def collect(encoder, loader, device, limit: int):
    """Return ({stage: group norms [positions, groups]}, pairs_used)."""
    chunks = {stage: [] for stage in STAGE_GROUPS}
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
        for stage in STAGE_GROUPS:
            for feature in (fa[stage], fb[stage]):
                f = local_norm(feature.detach().float())
                b, c, h, w = f.shape
                if c % D != 0:
                    raise RuntimeError(f"stage{stage} channels {c} not divisible by {D}")
                groups = c // D
                z = f.view(b, groups, D, h, w).permute(0, 1, 3, 4, 2).reshape(-1, groups, D)
                chunks[stage].append(z.norm(dim=2).cpu())
        seen += int(images.shape[0])
    if not chunks[1]:
        raise RuntimeError("no training batches were visited")
    if limit and seen != limit:
        raise RuntimeError(f"requested {limit} pairs but train list only has {seen}")
    return {stage: torch.cat(parts, dim=0) for stage, parts in chunks.items()}, seen


def build_payload(args, norms: dict, pairs: int) -> dict:
    scales, stats = {}, {}
    dataset = args.dataset or args.dataset_root.name
    for stage, groups in STAGE_GROUPS.items():
        values = norms[stage]
        if values.shape[1] != groups:
            raise RuntimeError(f"stage{stage}: expected {groups} groups, got {values.shape[1]}")
        q95 = torch.quantile(values, 0.95, dim=0)
        s = (1.0 / (q95 + EPS)).clamp(MIN_SCALE, MAX_SCALE)
        flat = values.flatten()
        qs = torch.quantile(flat, torch.tensor([0.5, 0.9, 0.95, 0.99]))
        scales[f"stage{stage}"] = [float(x) for x in s]
        stats[f"stage{stage}"] = dict(
            groups=groups, positions=int(values.shape[0]),
            per_group_p95=q95.tolist(),
            per_group_max=values.max(dim=0).values.tolist(),
            global_p50=float(qs[0]), global_p90=float(qs[1]),
            global_p95=float(qs[2]), global_p99=float(qs[3]),
            global_max=float(flat.max()),
        )
    return dict(
        protocol=PROTOCOL, dataset=dataset, split="train", pairs=int(pairs), images=int(pairs),
        encoder_weights=str(args.pretrained), encoder="mobilenet_v2",
        layer="TAR input scales 1..4 (64/32/16/8)",
        feature_index=[1, 2, 3, 4], group_dim=D,
        groups={f"stage{k}": v for k, v in STAGE_GROUPS.items()},
        limit=int(args.limit), eps=EPS,
        norm="replicate-padded local spatial normalisation x / clamp_min(avg_pool2d(|x|, 7, 1, 3), 1e-3)",
        calibration="per_stage_per_group_q95",
        method="per-scale, per-group Q95 over both dates and all positions of "
               "local-normalised encoder features for the fixed first-N train pairs; "
               "s_g = clamp(1/(Q95_g + eps), 1e-3, 4)",
        scales=scales, stats=stats, git_commit=_code_version(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--dataset", default="",
                        help="dataset name recorded in the calibration file "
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
    payload = build_payload(args, norms, pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
