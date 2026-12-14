"""Calibrate the CTH lift scales from the official train split only.

The scale s_l enters the Lorentz lift as x = s_l * mean_spatial(feature).
It is a fixed, non-learned constant measured on real training features so
that the spatial (causal) radius stays close to the metric ground state.
"""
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
from model.str_tar import MultiScaleTAR  # noqa: E402

MEAN = (0.485, 0.456, 0.406) * 2
STD = (0.229, 0.224, 0.225) * 2


def make_loader(root, batch_size, workers):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / "train.txt"),
                   transform=transforms.Compose(operations))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="0 = whole train list")
    args = parser.parse_args()

    device = torch.device(args.device)
    encoder = mobilenet_v2(args.pretrained).to(device).eval()
    tar = MultiScaleTAR((24, 32, 96, 320), dim=64, use_temporal_aux=True,
                        use_dcr_aux=True, use_residual=True, variant="reparam",
                        return_difference=False, edge_supervision=False,
                        reparam_mode="reparam").to(device).eval()
    loader = make_loader(args.dataset_root, args.batch_size, args.num_workers)

    sums = {1: 0.0, 2: 0.0}
    sumsq = {1: 0.0, 2: 0.0}
    elements = {1: 0, 2: 0}
    count = 0
    with torch.no_grad():
        for images, _ in loader:
            if args.limit and count >= args.limit:
                break
            images = images.to(device, dtype=torch.float32)
            fa = encoder(images[:, :3])
            fb = encoder(images[:, 3:])
            # CTH lifts the encoder features consumed by TAR stages 2 and 3.
            for level, index in ((1, 2), (2, 3)):
                for feature in (fa[index], fb[index]):
                    feature = feature.float()
                    sumsq[level] += float((feature ** 2).sum())
                    elements[level] += int(feature.numel())
            count += images.shape[0]
    if count == 0:
        raise RuntimeError("no training batches were visited")

    scales, stats = {}, {}
    for level in (1, 2):
        rms = (sumsq[level] / elements[level]) ** 0.5
        scales[str(level)] = float(rms)
        stats[str(level)] = dict(entry_rms=float(rms), elements=elements[level])
    payload = dict(dataset=args.dataset_root.name, split="train", images=int(count),
                   scales=scales, stats=stats,
                   note="s_l = entry-wise RMS of the level-l feature map "
                        "(train split only, deterministic transform)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
