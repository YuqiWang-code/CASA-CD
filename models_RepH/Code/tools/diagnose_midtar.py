# -*- coding: utf-8 -*-
"""RepH v8 diagnostics: task-gradient statistics and error-bucket localization.

Mirrors ``tools/diagnose_cth_v7.py`` (raw logits, four-level BCE+Dice objective,
per-sample gradients with eval-mode BN, per-sample gradient statistics never
mixed into one number) and adds the midpoint-TAR parameter groups plus the
per-image error buckets of the v8 plan:

  * full-image bucket (all pixels),
  * background and changed pixels,
  * bilateral boundary bands: changed pixels within 2 px of the boundary of the
    GT changed regions (inner band) and unchanged background pixels within 2 px
    outside the GT changed regions (outer band),
  * changed interior (changed pixels outside the inner band),
  * small changed objects (4-connected components whose train area is at or
    below the Q25 of the training-set component areas),
  * images without any change (all pixels).

Buckets may overlap (small objects can touch the boundary band); totals are
reported on the full image.  With ``--baseline-run-dir`` (another run directory
holding its own ``run_manifest.json`` and ``best_model.pth``), the four
per-pixel transitions FP->TN, TN->FP, FN->TP, TP->FN are counted inside each
bucket.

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

import numpy as np
import torch

try:
    import cv2
except Exception:  # pragma: no cover - cv2 is available in the project env
    cv2 = None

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

# The midpoint kernel is split into its geometric table, the transport scales
# and the projector parameters so the three gradient pathways are not merged.
KERNEL_PREFIX = "tar.stage2.pt."
KERNEL_SUBGROUPS = (
    ("mid_kernel_k", lambda n: n == KERNEL_PREFIX + "k"),
    ("mid_kernel_eta", lambda n: n == KERNEL_PREFIX + "eta"),
    ("mid_kernel_alpha", lambda n: n == KERNEL_PREFIX + "alpha"),
    ("mid_kernel_projector",
     lambda n: n.startswith(KERNEL_PREFIX)
     and n not in (KERNEL_PREFIX + "k", KERNEL_PREFIX + "eta", KERNEL_PREFIX + "alpha")),
)


def make_loader(root: Path, batch_size: int, workers: int, limit, split: str = "val"):
    operations = [transforms.Scale(256, 256), transforms.Normalize(MEAN, STD),
                  transforms.ToTensor()]
    data = Dataset(file_root=str(root), list_path=str(root / "list" / f"{split}.txt"),
                   transform=transforms.Compose(operations))
    if limit:
        data = torch.utils.data.Subset(data, list(range(min(limit, len(data)))))
    return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=False)


def split_names(root: Path, split: str):
    path = root / "list" / f"{split}.txt"
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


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


def load_state(model, checkpoint_path: Path):
    if not checkpoint_path.exists():
        raise SystemExit(f"checkpoint does not exist: {checkpoint_path}")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"strict load failed for {checkpoint_path}: "
                         f"missing={list(missing)} unexpected={list(unexpected)}")
    return model


def group_of(name: str) -> str:
    for group, prefix in GROUPS:
        if name.startswith(prefix):
            return group
    return "other"


def subgroup_of(name: str) -> str:
    for subgroup, predicate in KERNEL_SUBGROUPS:
        if predicate(name):
            return subgroup
    return ""


def boundary_band(label: torch.Tensor, width: int = 2):
    """Bilateral boundary bands around a boolean [H, W] GT mask.

    Returns ``(inner, outer)``: changed pixels within ``width`` of the mask
    boundary, and unchanged pixels within ``width`` outside the mask.
    """
    x = label.float()[None, None]
    k = 2 * width + 1
    dilated = torch.nn.functional.max_pool2d(x, k, 1, width)[0, 0] > 0.5
    eroded = torch.nn.functional.max_pool2d((1 - x), k, 1, width)[0, 0] < 0.5
    inner = label & ~eroded
    outer = ~label & dilated
    return inner, outer


def small_components(mask: torch.Tensor, threshold: int) -> torch.Tensor:
    """Changed pixels belonging to 4-connected components with area <= threshold."""
    if cv2 is None:
        raise RuntimeError("cv2 is required for connected-component small-object buckets")
    array = mask.detach().cpu().numpy().astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(array, connectivity=4)
    out = np.zeros_like(array, dtype=np.uint8)
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) <= threshold:
            out[labels == index] = 1
    return torch.from_numpy(out.astype(bool)).to(mask.device)


def bucket_masks(label: torch.Tensor, small_area: int):
    """Bucket masks for a boolean [H, W] GT mask (buckets may overlap)."""
    ones = torch.ones_like(label, dtype=torch.bool)
    zeros = torch.zeros_like(label, dtype=torch.bool)
    total = int(label.sum())
    inner, outer = boundary_band(label, 2)
    interior = label & ~inner
    small = small_components(label, small_area)
    return {
        "full": ones,
        "no_change": ones if total == 0 else zeros,
        "gt": label,
        "background": ~label,
        "boundary_inner": inner,
        "boundary_outer": outer,
        "interior": interior,
        "small": small,
    }


def train_small_area_threshold(dataset_root: Path, split: str, quantile: float):
    """Q-quantile of 4-connected changed-component areas over the split masks."""
    if cv2 is None:
        raise RuntimeError("cv2 is required to derive the small-object threshold")
    names = split_names(dataset_root, split)
    if not names:
        raise SystemExit(f"no mask list found for split {split} under {dataset_root}")
    areas = []
    for name in names:
        path = dataset_root / "OUT" / name
        if not path.exists():
            path = dataset_root / "label" / name
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise SystemExit(f"cannot read mask: {path}")
        binary = (mask >= 128).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
        areas.extend(int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count))
    if not areas:
        return dict(threshold=1, quantile=quantile, n_objects=0, n_images=len(names))
    value = float(np.quantile(np.asarray(areas, dtype=np.float64), quantile,
                              method="linear"))
    threshold = max(1, int(round(value)))
    return dict(threshold=threshold, quantile=quantile, n_objects=len(areas),
                n_images=len(names), raw_quantile=value)


def metric_block(tp, fp, fn, tn):
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    fpr = fp / (fp + tn) if (fp + tn) else None
    return dict(precision=precision, recall=recall, f1=f1, fpr=fpr)


class GradientAccumulator:
    """Per-sample gradient statistics per group and per name subgroup."""

    def __init__(self):
        self.n = 0
        self.stats = {}

    def _bucket(self, scope, group):
        key = (scope, group)
        return self.stats.setdefault(key, dict(
            n_samples=0, sum_norm=0.0, sumsq_norm=0.0, max_abs=0.0,
            param_count=0, accum=[], nonfinite=False))

    def update(self, parameters, grads, groups_for_param):
        self.n += 1
        buckets = {}
        names = [name for name, _ in parameters]
        for name, _ in parameters:
            group = group_of(name)
            if group != "other":
                buckets.setdefault(group, []).append(name)
            subgroup = subgroup_of(name)
            if subgroup:
                buckets.setdefault(subgroup, []).append(name)
        # norm per bucket: sqrt(sum_p ||g_p||^2)
        for label, members in buckets.items():
            entry = self._bucket("kernel" if label.startswith("mid_kernel_") else "group",
                                 label)
            entry["n_samples"] += 1
            entry["param_count"] = len(members)
        index_of = {name: idx for idx, (name, _) in enumerate(parameters)}
        for label, members in buckets.items():
            entry = self._bucket("kernel" if label.startswith("mid_kernel_") else "group",
                                 label)
            squared = 0.0
            max_abs = entry["max_abs"]
            for name in members:
                grad = grads[index_of[name]]
                if grad is None:
                    continue
                flat = grad.detach().reshape(-1)
                if not torch.isfinite(flat).all():
                    entry["nonfinite"] = True
                squared += float(flat.double().pow(2).sum())
                max_abs = max(max_abs, float(flat.abs().max()))
            entry["sum_norm"] += squared ** 0.5
            entry["sumsq_norm"] += squared
            entry["max_abs"] = max_abs
            # accumulate parameter gradients for ||mean(g)||
            for name in members:
                grad = grads[index_of[name]]
                if grad is None:
                    continue
                accum = entry["accum"]
                if not accum:
                    accum.extend([None] * len(parameters))
                current = accum[index_of[name]]
                accum[index_of[name]] = (grad.detach().clone() if current is None
                                         else current + grad.detach())

    def summary(self):
        result = {}
        for (scope, label), entry in self.stats.items():
            n = entry["n_samples"]
            mean_norm = entry["sum_norm"] / n if n else 0.0
            rms = (entry["sumsq_norm"] / n) ** 0.5 if n else 0.0
            accum = entry["accum"]
            if accum and n:
                squared = 0.0
                for tensor in accum:
                    if tensor is not None:
                        squared += float(tensor.double().pow(2).sum())
                mean_grad_norm = (squared ** 0.5) / n
            else:
                mean_grad_norm = 0.0
            result[label] = dict(scope=scope, n_samples=n, param_count=entry["param_count"],
                                 mean_norm=mean_norm, rms=rms,
                                 mean_grad_norm=mean_grad_norm,
                                 max_abs=entry["max_abs"], nonfinite=entry["nonfinite"])
        return result


def resolve_run_dir(run_dir: Path, manifest_arg: str, checkpoint_arg: str,
                    label: str = "run"):
    manifest_path = Path(manifest_arg) if manifest_arg else run_dir / "run_manifest.json"
    checkpoint_path = Path(checkpoint_arg) if checkpoint_arg else run_dir / "best_model.pth"
    if not manifest_path.exists():
        raise SystemExit(f"{label}: manifest does not exist: {manifest_path}")
    if not checkpoint_path.exists():
        raise SystemExit(f"{label}: checkpoint does not exist: {checkpoint_path}")
    return manifest_path, checkpoint_path


def format_counts(tp, fp, fn, tn):
    return f"tp={tp} fp={fp} fn={fn} tn={tn}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="task output directory holding run_manifest.json and best_model.pth")
    parser.add_argument("--manifest", default="",
                        help="override manifest path (default: <run-dir>/run_manifest.json)")
    parser.add_argument("--checkpoint", default="",
                        help="override checkpoint path (default: <run-dir>/best_model.pth)")
    parser.add_argument("--baseline-run-dir", type=Path, default=None,
                        help="optional baseline run directory with its own run_manifest.json "
                             "and best_model.pth")
    parser.add_argument("--baseline-manifest", default="")
    parser.add_argument("--baseline-checkpoint", default="")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--pretrained", default="")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=0,
                        help="number of batches; 0 iterates the whole split")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--split", default="val")
    parser.add_argument("--small-area-quantile", type=float, default=0.25,
                        help="train component-area quantile for small objects (Q25)")
    parser.add_argument("--small-area-split", default="train")
    parser.add_argument("--small-area", type=int, default=0,
                        help="override the derived small-object cutoff (pixel area)")
    parser.add_argument("--gradients", action="store_true",
                        help="compute per-sample gradient statistics")
    parser.add_argument("--train-mode", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--no-buckets", action="store_true")
    args = parser.parse_args()

    manifest_path, checkpoint_path = resolve_run_dir(args.run_dir, args.manifest,
                                                     args.checkpoint)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = build_model(manifest, device, args.pretrained)
    load_state(model, checkpoint_path)
    model.train(args.train_mode)
    baseline = None
    baseline_info = None
    if args.baseline_run_dir is not None:
        base_manifest_path, base_checkpoint_path = resolve_run_dir(
            args.baseline_run_dir, args.baseline_manifest, args.baseline_checkpoint,
            label="baseline")
        base_manifest = json.loads(base_manifest_path.read_text(encoding="utf-8"))
        baseline = build_model(base_manifest, device, args.pretrained)
        load_state(baseline, base_checkpoint_path)
        baseline.train(args.train_mode)
        baseline_info = dict(manifest=str(base_manifest_path),
                             checkpoint=str(base_checkpoint_path),
                             protocol=base_manifest.get("protocol"),
                             arm=base_manifest.get("arm"),
                             mid_arm=base_manifest.get("mid_arm"),
                             tar_variant=base_manifest.get("tar_variant"))

    if args.synthetic:
        if args.batches <= 0:
            raise SystemExit("--synthetic requires --batches > 0")
        loader = make_synthetic(args.batch_size, args.batches)
        names = []
        n_total = args.batches * args.batch_size
    else:
        if args.dataset_root is None:
            raise SystemExit("--dataset-root is required unless --synthetic is passed")
        limit = None if args.batches == 0 else args.batches * args.batch_size
        loader = make_loader(args.dataset_root, args.batch_size, args.num_workers,
                             limit, args.split)
        names = split_names(args.dataset_root, args.split)
        n_total = len(names)
        if limit is not None:
            n_total = min(n_total, limit)

    if args.small_area:
        small_info = dict(threshold=args.small_area, override=True)
    elif args.synthetic:
        small_info = dict(threshold=64, default=True)
    else:
        if args.dataset_root is None:
            raise SystemExit("--dataset-root is required to derive the small-object cutoff")
        small_info = train_small_area_threshold(args.dataset_root, args.small_area_split,
                                                args.small_area_quantile)
    small_area = int(small_info["threshold"])

    grad_rows = []
    grad_total = GradientAccumulator()
    parameters = [(name, parameter) for name, parameter in model.named_parameters()]
    rows, bucket_rows, per_image_rows = [], [], []
    observed = 0
    nonfinite_loss = 0
    index_base = 0
    for batch_index, (images, labels) in enumerate(loader):
        images = images.to(device, dtype=torch.float32)
        labels = labels.to(device, dtype=torch.float32)
        labels = (labels >= 0.5).float()
        model.zero_grad(set_to_none=True)
        logits, auxiliary = model.forward_logits(images[:, :3], images[:, 3:],
                                                 return_aux=True)
        loss, _, _ = training_losses(logits, auxiliary or {}, labels)
        loss_value = float(loss.detach())
        if not np.isfinite(loss_value):
            nonfinite_loss += 1
        observed += 1
        entry = dict(checkpoint=str(checkpoint_path), batch=batch_index,
                     loss=loss_value, mode="train" if args.train_mode else "eval")
        if args.gradients:
            # per-sample gradients: statistics distinguish mean(||g_s||),
            # sqrt(mean(||g_s||^2)) and ||mean(g_s)||
            for i in range(images.shape[0]):
                logits_i, aux_i = model.forward_logits(images[i:i + 1, :3],
                                                       images[i:i + 1, 3:],
                                                       return_aux=True)
                loss_i, _, _ = training_losses(logits_i, aux_i or {}, labels[i:i + 1])
                grads = torch.autograd.grad(loss_i, [p for _, p in parameters],
                                            allow_unused=True)
                grad_total.update(parameters, grads, groups_for_param=None)
                index_base += 1
            model.zero_grad(set_to_none=True)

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
                    global_index = batch_index * args.batch_size + i
                    name = (names[global_index] if global_index < len(names)
                            else f"synthetic_{global_index}")
                    image_row = dict(name=name, image=global_index,
                                     gt_pixels=int(lab.sum()),
                                     pred_pixels=int(pred.sum()),
                                     tp=int((pred & lab).sum()),
                                     fp=int((pred & ~lab).sum()),
                                     fn=int((~pred & lab).sum()),
                                     tn=int((~pred & ~lab).sum()))
                    if base is not None:
                        image_row.update(
                            fp_to_tn=int((base & ~pred & ~lab).sum()),
                            tn_to_fp=int((~base & pred & ~lab).sum()),
                            fn_to_tp=int((~base & pred & lab).sum()),
                            tp_to_fn=int((base & ~pred & lab).sum()),
                        )
                    per_image_rows.append(image_row)
                    for bucket, mask in bucket_masks(lab, small_area).items():
                        m = mask
                        tp = int((pred & lab & m).sum())
                        fp = int((pred & ~lab & m).sum())
                        fn = int((~pred & lab & m).sum())
                        tn = int((~pred & ~lab & m).sum())
                        row = dict(bucket=bucket, image=global_index, name=name,
                                   pixels=int(m.sum()), tp=tp, fp=fp, fn=fn, tn=tn)
                        if base is not None:
                            row.update(
                                fp_to_tn=int((base & ~pred & ~lab & m).sum()),
                                tn_to_fp=int((~base & pred & ~lab & m).sum()),
                                fn_to_tp=int((~base & pred & lab & m).sum()),
                                tp_to_fn=int((base & ~pred & lab & m).sum()),
                            )
                        row.update(metric_block(tp, fp, fn, tn))
                        bucket_rows.append(row)
        rows.append(entry)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if grad_total.stats:
        summary_grad = grad_total.summary()
        for label, data in summary_grad.items():
            grad_rows.append(dict(scope=data["scope"], group=label, **{
                k: v for k, v in data.items() if k not in ("scope", "nonfinite", "param_count")},
                param_count=data["param_count"], nonfinite=int(data["nonfinite"])))
        gcols = ["scope", "group", "n_samples", "param_count", "mean_norm", "rms",
                 "mean_grad_norm", "max_abs", "nonfinite"]
        with open(args.out, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=gcols)
            writer.writeheader()
            writer.writerows(grad_rows)
    else:
        with open(args.out, "w", newline="", encoding="utf-8") as handle:
            handle.write("scope,group,n_samples\n")

    bucket_path = None
    bucket_summary = {}
    if bucket_rows:
        bucket_path = args.out.with_name(args.out.stem + "_buckets.csv")
        bcols = []
        for row in bucket_rows:
            for key in row:
                if key not in bcols:
                    bcols.append(key)
        with open(bucket_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=bcols)
            writer.writeheader()
            writer.writerows(bucket_rows)
        aggregate = {}
        for row in bucket_rows:
            agg = aggregate.setdefault(row["bucket"], dict(
                pixels=0, tp=0, fp=0, fn=0, tn=0, images=0,
                fp_to_tn=0, tn_to_fp=0, fn_to_tp=0, tp_to_fn=0))
            agg["images"] += 1
            for key in ("pixels", "tp", "fp", "fn", "tn", "fp_to_tn", "tn_to_fp",
                        "fn_to_tp", "tp_to_fn"):
                agg[key] += int(row.get(key, 0))
        for bucket, agg in aggregate.items():
            agg.update(metric_block(agg["tp"], agg["fp"], agg["fn"], agg["tn"]))
            if baseline is None:
                for key in ("fp_to_tn", "tn_to_fp", "fn_to_tp", "tp_to_fn"):
                    agg.pop(key, None)
        bucket_summary = aggregate

    per_image_path = None
    per_image_summary = {}
    if per_image_rows:
        per_image_path = args.out.with_name(args.out.stem + "_per_image.csv")
        cols = []
        for row in per_image_rows:
            for key in row:
                if key not in cols:
                    cols.append(key)
        with open(per_image_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            writer.writerows(per_image_rows)
        keys = ("tp", "fp", "fn", "tn")
        if baseline is not None:
            keys += ("fp_to_tn", "tn_to_fp", "fn_to_tp", "tp_to_fn")
        totals = {key: sum(int(r.get(key, 0)) for r in per_image_rows) for key in keys}
        per_image_summary = dict(images=len(per_image_rows), totals=totals,
                                 **metric_block(totals["tp"], totals["fp"],
                                                totals["fn"], totals["tn"]))

    summary = dict(run_dir=str(args.run_dir), manifest=str(manifest_path),
                   checkpoint=str(checkpoint_path),
                   baseline=baseline_info,
                   batches=observed, mode="train" if args.train_mode else "eval",
                   synthetic=args.synthetic, split=args.split,
                   pretrained=manifest.get("pretrained"),
                   protocol=manifest.get("protocol"), arm=manifest.get("arm"),
                   tar_variant=manifest.get("tar_variant"),
                   decoder_variant=manifest.get("decoder_variant"),
                   mid_arm=manifest.get("mid_arm"), mid_scale=manifest.get("mid_scale"),
                   small_area=small_info,
                   bucket_file=str(bucket_path) if bucket_path else None,
                   per_image_file=str(per_image_path) if per_image_path else None,
                   per_image=per_image_summary,
                   buckets=bucket_summary,
                   gradients=grad_total.summary() if grad_total.stats else {},
                   nonfinite_loss=nonfinite_loss,
                   note="per-sample gradients: mean(||g_s||), sqrt(mean(||g_s||^2)) and "
                        "||mean(g_s)|| are reported separately; mid_kernel is split into "
                        "k, eta, alpha and projector parameters")
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2),
                                                     encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if nonfinite_loss:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
