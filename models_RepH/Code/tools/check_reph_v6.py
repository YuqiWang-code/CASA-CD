"""Post-hoc P1 gate checks: geometry gradients and deployment equivalence.

For every finished P1 run this script rebuilds the model from run_manifest.json,
loads last.pth, and reports backward gradient norms on a few validation batches,
separating the CTH geometry parameters from the evidence head and from the
backbone. The deployment fold is taken from deploy_check.json.

Run from models_RepH/Code on the training server:
    python tools/check_reph_v6.py --root /path/Run6/outputs/P1 --out results/p1_grads.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.dataset import Dataset  # noqa: E402
from dataset import casa_transforms as transforms  # noqa: E402
from model.casa_net import CASANet  # noqa: E402

MEAN = (0.485, 0.456, 0.406) * 2
STD = (0.229, 0.224, 0.225) * 2


def make_loader(root, batch_size):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / "val.txt"),
                   transform=transforms.Compose(operations))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=0, pin_memory=False)


def build_from_manifest(manifest):
    cfg = manifest["cth_arm"]
    scales = manifest.get("cth_scales") or {}
    return CASANet(None, module=manifest["module"], tar_variant=manifest["tar_variant"],
                   decoder_variant=manifest["decoder_variant"],
                   reparam_mode=manifest["reparam_mode"], reph_arm=manifest["reph_arm"],
                   cth_arm=cfg, cth_scales=scales).eval()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", default="results/p1_grads.csv")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pattern", default=None)
    args = parser.parse_args()

    rows = []
    pattern = args.pattern or "checkpoints/P1/*/*/seed*/steps*/attempt01"
    for run_dir in sorted(args.root.glob(pattern)):
        manifest_path = run_dir / "run_manifest.json"
        checkpoint = run_dir / "last.pth"
        if not manifest_path.exists() or not checkpoint.exists():
            continue
        probe_dir = Path(str(run_dir).replace("checkpoints/P1/", "outputs/P1/"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset_root = args.dataset_root or Path(manifest["dataset"])
        model = build_from_manifest(manifest).to(args.device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        model.train()

        dataset = make_loader(dataset_root, 8)
        geometry, evidence = [], []
        for name, param in model.named_parameters():
            if not name.startswith("cth."):
                continue
            (evidence if "evidence" in name else geometry).append(param)

        norms = {"encoder": 0.0, "tar": 0.0, "decoder": 0.0,
                 "cth_geometry": 0.0, "cth_evidence": 0.0}
        if True:
            model.zero_grad(set_to_none=True)
            seen = 0
            for image, target in dataset:
                if seen >= args.batches:
                    break
                logits = model(image[:, :3].to(args.device),
                               image[:, 3:].to(args.device))
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                loss = F.binary_cross_entropy_with_logits(logits, target.to(args.device).float())
                loss.backward()
                for name, param in model.named_parameters():
                    if param.grad is None:
                        continue
                    if name.startswith("cth."):
                        key = "cth_evidence" if "evidence" in name else "cth_geometry"
                    elif name.startswith("encoder."):
                        key = "encoder"
                    elif name.startswith("tar."):
                        key = "tar"
                    elif name.startswith("decoder."):
                        key = "decoder"
                    else:
                        continue
                    norms[key] += float(param.grad.pow(2).sum())
                seen += 1
            norms = {k: float(v ** 0.5) for k, v in norms.items()}

        if (probe_dir / "result.json").exists():
            result = json.loads((probe_dir / "result.json").read_text(encoding="utf-8"))
            metrics = result.get("metrics", {})
            deploy = result
        elif (probe_dir / "val_probe_result.json").exists():
            probe = json.loads((probe_dir / "val_probe_result.json").read_text(encoding="utf-8"))
            result = probe
            metrics = probe.get("val_probe", {})
            deploy = probe.get("deploy_check", {})
        else:
            metrics, deploy = {}, {}
        rows.append(dict(run=str(probe_dir.relative_to(args.root)),
                         dataset=manifest["dataset"].rstrip("/").split("/")[-1],
                         arm=manifest["cth_arm"],
                         f1=metrics.get("F1"), iou=metrics.get("IoU"),
                         recall=metrics.get("recall"), precision=metrics.get("precision"),
                         deploy_max_diff=deploy.get("max_diff"),
                         binary_disagreement=deploy.get("binary_disagreement"),
                         **{f"grad_{k}": v for k, v in norms.items()}))
        print(rows[-1])

    with Path(args.out).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["run"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
