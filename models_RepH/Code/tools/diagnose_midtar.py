# -*- coding: utf-8 -*-
"""RepH v8 diagnostics: task-gradient statistics and error-bucket localization.

Mirrors ``tools/diagnose_cth_v7.py`` (raw logits, four-level BCE+Dice objective,
per-batch ``zero_grad`` with eval-mode BN, per-batch gradient statistics never
mixed into one number) and adds the midpoint-TAR parameter groups plus the
per-image error buckets of the v8 plan:

  * boundary band (2 px around the GT changed regions),
  * changed interior,
  * small changed objects (area below ``--small-area``, default = 64 px),
  * images without any change.

With ``--baseline`` (another checkpoint of the same run directory or another
run directory), the four per-pixel transitions FP->TN, TN->FP, FN->TP, TP->FN
are counted inside each bucket.

The ``--synthetic`` switch replaces the dataset loader with deterministic
random 256x256 batches (no dataset required) so the tool can be smoke-tested
locally; it is not meant for reporting.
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
    ("mid_kernel", "tar.stage2.pt."),
    ("mid_content", "tar.stage2.content."),
    ("mid_difference", "tar.stage2.difference."),
    ("mid_gate", "tar.stage2.gate."),
    ("mid_block", "tar.stage2.block."),
    ("mid_tar_other", "tar.stage2."),
    ("tar", "tar."),
    ("decoder", "decoder."),
    ("cth_geometry", "cth.geometry."),
    ("cth_evidence", "cth.evidence."),
    ("context", "context."),
)


def make_loader(root: Path, batch_size: int, workers: int, limit: int, split: str = "train"):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / f"{split}.txt"),
                   transform=transforms.Compose(operations))
    if limit:
        data = torch.utils.data.Subset(data, list(range(min(limit, len(data)))))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


def make_synthetic(batch_size: int, batches: int, seed: int = 20261216):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(batches):
        images = torch.randn(batch_size, 6, 256, 256, generator=generator)
        labels = (torch.rand(batch_size, 1, 256, 256, generator=generator) > 0.9).float()
        yield images, labels


def build_model(manifest: dict, device, pretrained: str = ""):
    pretrained = pretrained or manifest.get("pretrained") or manifest.get("pretrained_path")
    if pretrained == "none":
        pretrained = None
    elif not pretrained:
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
                    cth_scales=manifest.get("cth_scales"),
                    mcs_arm=manifest.get("mcs_arm", "none"),
                    mcs_scales=manifest.get("mcs_scales"),
                    mid_scale=manifest.get("mid_scale"))
    return model.to(device)


def load_state(model, run_dir: Path, checkpoint: str):
    state = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
             for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model


def group_of(name: str) -> str:
    for group, prefix in GROUPS:
        if name.startswith(prefix):
            return group
    return "other"


def boundary_band(mask: torch.Tensor, width: int = 2) -> torch.Tensor:
    """Changed pixels within `width` of the boundary of a boolean [H, W] mask."""
    k = 2 * width + 1
    erosion = torch.nn.functional.max_pool2d((~mask).float()[None, None], k, 1, width)[0, 0] < 0.5
    return mask & ~erosion


def bucket_masks(label: torch.Tensor, small_area: int):
    """Bucket masks for a boolean [H, W] GT mask."""
    total = int(label.sum())
    if total == 0:
        return {"no_change": torch.ones_like(label, dtype=torch.bool)}
    band = boundary_band(label, 2)
    interior = label & ~band
    small = small_components(label, small_area)
    return {"boundary": band, "interior": interior, "small": small}


def small_components(mask: torch.Tensor, threshold: int) -> torch.Tensor:
    h, w = mask.shape
    seen = torch.zeros_like(mask, dtype=torch.bool)
    out = torch.zeros_like(mask, dtype=torch.bool)
    for y, x in torch.nonzero(mask, as_tuple=False).tolist():
        if seen[y, x]:
            continue
        stack, comp = [(y, x)], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(comp) < threshold:
            for cy, cx in comp:
                out[cy, cx] = True
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="task output directory holding manifest.json and best.pth")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--checkpoint", default="best.pth")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="optional second checkpoint (path to .pth) for error transitions")
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--split", default="train")
    parser.add_argument("--small-area", type=int, default=64)
    parser.add_argument("--train-mode", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--no-buckets", action="store_true")
    args = parser.parse_args()

    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    device = torch.device(args.device)
    model = build_model(manifest, device, args.pretrained)
    load_state(model, args.run_dir, args.checkpoint)
    model.train(args.train_mode)
    baseline = None
    if args.baseline is not None:
        baseline = build_model(manifest, device, args.pretrained)
        load_state(baseline, args.baseline.parent, args.baseline.name)
        baseline.train(args.train_mode)

    if args.synthetic:
        loader = make_synthetic(args.batch_size, args.batches)
    else:
        if args.dataset_root is None:
            raise SystemExit("--dataset-root is required unless --synthetic is passed")
        loader = make_loader(args.dataset_root, args.batch_size, args.num_workers,
                             args.batches * args.batch_size, args.split)

    rows, bucket_rows = [], []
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
            if grad is None:
                continue
            norm = float(grad.detach().norm())
            entry[f"{group}_n"] += 1
            entry[f"{group}_mean_norm"] += norm
            entry[f"{group}_sumsq_norm"] += norm * norm
            entry[f"{group}_max"] = max(entry[f"{group}_max"], float(grad.detach().abs().max()))
            if not torch.isfinite(grad).all():
                entry["nonfinite"] = 1
        rows.append(entry)

        if not args.no_buckets:
            with torch.no_grad():
                primary = logits[0]
                base_primary = None
                if baseline is not None:
                    base_primary = baseline.forward_logits(images[:, :3], images[:, 3:])[0]
                for i in range(images.shape[0]):
                    lab = labels[i, 0] > 0.5
                    pred = primary[i, 0] > 0
                    base = base_primary[i, 0] > 0 if base_primary is not None else None
                    for bucket, mask in bucket_masks(lab, args.small_area).items():
                        m = mask
                        tp = int((pred & lab & m).sum())
                        fp = int((pred & ~lab & m).sum())
                        fn = int((~pred & lab & m).sum())
                        tn = int((~pred & ~lab & m).sum())
                        row = dict(bucket=bucket, image=batch_index * args.batch_size + i,
                                   pixels=int(m.sum()), tp=tp, fp=fp, fn=fn, tn=tn)
                        if base is not None:
                            row.update(
                                fp_to_tn=int((base & ~pred & ~lab & m).sum()),
                                tn_to_fp=int((~base & pred & ~lab & m).sum()),
                                fn_to_tp=int((~base & pred & lab & m).sum()),
                                tp_to_fn=int((base & ~pred & lab & m).sum()),
                            )
                        bucket_rows.append(row)

    columns = sorted({key for row in rows for key in row})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})
    if bucket_rows:
        bucket_path = args.out.with_name(args.out.stem + "_buckets.csv")
        bcols = list(bucket_rows[0].keys())
        for row in bucket_rows:
            for key in row:
                if key not in bcols:
                    bcols.append(key)
        with open(bucket_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=bcols)
            writer.writeheader()
            writer.writerows(bucket_rows)
    else:
        bucket_path = None

    summary = dict(checkpoint=args.checkpoint, batches=observed,
                   mode="train" if args.train_mode else "eval",
                   synthetic=args.synthetic,
                   pretrained=manifest.get("pretrained"), tar_variant=manifest.get("tar_variant"),
                   decoder_variant=manifest.get("decoder_variant"),
                   mid_arm=manifest.get("mid_arm"), mid_scale=manifest.get("mid_scale"),
                   protocol=manifest.get("protocol"),
                   bucket_file=str(bucket_path) if bucket_path else None,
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
