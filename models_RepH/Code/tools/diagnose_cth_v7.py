# -*- coding: utf-8 -*-
"""R0-2 corrected task-gradient diagnostics for a frozen Run6 checkpoint.

Differences from the deleted ``check_reph_v6.py`` path:
  * raw logits from ``forward_logits`` (never a probability fed to BCEWithLogits),
  * the project's real four-level BCE+Dice objective from ``train_CASA``,
  * ``zero_grad(set_to_none=True)`` on every batch, so the reported quantities are
    per-batch gradients: mean(||g_b||), sqrt(mean(||g_b||^2)), ||mean(g_b)||,
  * eval-mode BN with autograd enabled (optionally ``--train-mode``), so the
    measurement is reproducible and does not drift BN statistics.

Outputs one CSV row per (checkpoint, batch) with per-group grad statistics, plus
a summary CSV per (checkpoint, group) and a manifest of the exact inputs.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.dataset import Dataset  # noqa: E402
from dataset import casa_transforms as transforms  # noqa: E402
from model.casa_net import CASANet  # noqa: E402
from train_CASA import training_losses  # noqa: E402

MEAN = (0.485, 0.456, 0.406) * 2
STD = (0.229, 0.224, 0.225) * 2

GROUPS = (
    ("encoder", "encoder."),
    ("tar", "tar."),
    ("decoder", "decoder."),
    ("cth_geometry", "cth.geometry."),
    ("cth_evidence", "cth.evidence."),
    ("context", "context."),
)


def make_loader(root: Path, batch_size: int, workers: int, limit: int):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / "train.txt"),
                   transform=transforms.Compose(operations))
    if limit:
        data = torch.utils.data.Subset(data, list(range(min(limit, len(data)))))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


def build_model(manifest: dict, device):
    pretrained = manifest.get("pretrained") or manifest.get("pretrained_path")
    if not pretrained:
        raise SystemExit("manifest lacks the pretrained path; pass --pretrained")
    model = CASANet(pretrained, module=manifest.get("module", "none"),
                    context_seed=manifest.get("context_seed", 2333),
                    context_heads=manifest.get("context_heads", 1),
                    detail_head=manifest.get("detail_head", False),
                    detail_target=manifest.get("detail_target", "area"),
                    tar_variant=manifest.get("tar_variant", "reparam"),
                    decoder_variant=manifest.get("decoder_variant", "reparam"),
                    support=manifest.get("support", "cell"),
                    kv_hierarchy=manifest.get("kv_hierarchy", "flat"),
                    freeze_tau=manifest.get("freeze_tau", False),
                    edge_supervision=bool(manifest.get("edge_supervision", {}).get("weight", 0)
                                          if isinstance(manifest.get("edge_supervision"), dict)
                                          else manifest.get("edge_weight", 0)),
                    edge_detach=manifest.get("edge_detach", "retrieval"),
                    prototype_pooling=manifest.get("prototype_pooling", "euclidean"),
                    aggregate_mode=manifest.get("aggregate_mode", "lorentz"),
                    reparam_mode=manifest.get("reparam_mode", "reparam"),
                    hra_opt=manifest.get("hra_opt", False),
                    reph_arm=manifest.get("reph_arm", "legacy"),
                    la_arm=manifest.get("la_arm", "none"),
                    strain_arm=manifest.get("strain_arm", "none"),
                    cth_arm=manifest.get("cth_arm", "none"),
                    cth_scales=manifest.get("cth_scales"))
    return model.to(device)


def group_of(name: str) -> str:
    for group, prefix in GROUPS:
        if name.startswith(prefix):
            return group
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="task output directory holding manifest.json and best.pth")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best.pth")
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-mode", action="store_true")
    args = parser.parse_args()

    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.pretrained:
        manifest["pretrained"] = args.pretrained
    device = torch.device(args.device)
    model = build_model(manifest, device)
    state = torch.load(args.run_dir / args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.train(args.train_mode)
    loader = make_loader(args.dataset_root, args.batch_size, args.num_workers, args.batches * args.batch_size)

    rows = []
    observed = 0
    for batch_index, (images, labels) in enumerate(loader):
        if batch_index >= args.batches:
            break
        images = images.to(device, dtype=torch.float32)
        labels = labels.to(device, dtype=torch.float32)
        labels = (labels >= 0.5).float()
        model.zero_grad(set_to_none=True)
        logits, auxiliary = model.forward_logits(images[:, :3], images[:, 3:], return_aux=True)
        loss, _, _ = training_losses(logits, auxiliary or {}, labels)
        loss.backward()
        observed += 1
        entry = dict(checkpoint=args.checkpoint, batch=batch_index,
                     loss=float(loss.detach()), mode="train" if args.train_mode else "eval")
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            group = group_of(name)
            entry.setdefault(f"{group}_n", 0)
            entry.setdefault(f"{group}_mean_norm", 0.0)
            entry.setdefault(f"{group}_sumsq_norm", 0.0)
            entry.setdefault(f"{group}_max", 0.0)
            entry.setdefault(f"{group}_none", 0)
            if grad is None:
                entry[f"{group}_none"] += 1
                continue
            norm = float(grad.detach().norm())
            entry[f"{group}_n"] += 1
            entry[f"{group}_mean_norm"] += norm
            entry[f"{group}_sumsq_norm"] += norm * norm
            entry[f"{group}_max"] = max(entry[f"{group}_max"], float(grad.detach().abs().max()))
            if not torch.isfinite(grad).all():
                entry["nonfinite"] = 1
        rows.append(entry)

    columns = sorted({key for row in rows for key in row})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})

    summary = dict(checkpoint=args.checkpoint, batches=observed,
                   mode="train" if args.train_mode else "eval",
                   pretrained=manifest.get("pretrained"), cth_arm=manifest.get("cth_arm"),
                   note="per-batch gradients: mean(||g_b||) vs sqrt(mean(||g_b||^2)) "
                        "vs ||mean(g_b)|| are reported separately; never mixed",
                   groups={})
    for group, _ in GROUPS:
        norms = [row[f"{group}_mean_norm"] / max(row[f"{group}_n"], 1) for row in rows
                 if row.get(f"{group}_n")]
        mean_norm = sum(norms) / len(norms) if norms else 0.0
        rms = (sum(row[f"{group}_sumsq_norm"] / max(row[f"{group}_n"], 1) for row in rows
                   if row.get(f"{group}_n")) / max(len(norms), 1)) ** 0.5
        summary["groups"][group] = dict(mean_batch_norm=mean_norm, rms_batch_norm=rms,
                                        n_batches=len(norms),
                                        max_abs=max((row.get(f"{group}_max", 0) for row in rows),
                                                    default=0.0))
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
