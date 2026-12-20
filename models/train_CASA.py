"""Training script for CASA-DualStream Run3.

Four clean arms are selected with ``--arm``:
  ALL     : MCCD decomposition + hyperbolic paired attention + fusion + DCR
  WO_ATTN : MCCD decomposition + fusion + DCR (attention disabled)
  WO_MCCD : plain decomposition + hyperbolic paired attention + fusion + DCR
  BASE    : encoder concat fusion + DCR (no DualStream)

Only DCR is retained.  The training-only guide area head (weight 0.10) is
removed during deployment together with DCR branch folding.
"""
import argparse
import copy
import hashlib
import json
import math
import random
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dataset.dataset import Dataset
from dataset import casa_transforms as transforms
from model.casa_net import ARMS, CASANet
from model.metric_tool import ConfuseMatrixMeter
from operating_point import ThresholdCounts

PROTOCOL = "casa_dualstream_run3_v1"
GUIDE_OBJECTIVE = "raw_area_bce"
EVIDENCE_OBJECTIVE = "four_scale_area_bce_dice"
DEPLOY_POLICY = "strict_fp32_fold_v1"
BASE_LR = 5e-4
MEAN = [0.485, 0.456, 0.406] * 2
STD = [0.229, 0.224, 0.225] * 2
DATA_PROTOCOL = dict(
    color_order="RGB", input_size=[256, 256], image_interpolation="bilinear",
    mask_interpolation="nearest", normalization_mean=MEAN[:3],
    normalization_std=STD[:3], label_threshold=128,
)
DATA_PROTOCOL.update(copy.deepcopy(transforms.AUGMENTATION_DEFAULTS))

CROP_BRANCH_KEYS = transforms.CROP_BRANCH_KEYS
PHOTO_BRANCH_KEYS = ("shared", "independent", "none")


def loss_function(outputs, target):
    """Deep supervision over four scales: BCE + (1 - Dice) per scale."""
    loss = target.new_zeros(())
    for logits in outputs:
        output = logits.sigmoid()
        intersection = (output * target).sum()
        dice = (2 * intersection + 1e-5) / (output.sum() + target.sum() + 1e-5)
        loss = loss + F.binary_cross_entropy_with_logits(logits, target) + 1 - dice
    return loss


def guide_loss(logits, target):
    return sum(F.binary_cross_entropy_with_logits(
        z, F.adaptive_avg_pool2d(target, z.shape[-2:])) for z in logits)


def evidence_loss(logits, target):
    """Four-scale evidence BCE + soft Dice on area-downsampled labels."""
    if not logits:
        return target.new_zeros(())
    total = target.new_zeros(())
    for z in logits:
        y = F.adaptive_avg_pool2d(target, z.shape[-2:])
        probability = z.sigmoid()
        intersection = (probability * y).sum()
        dice = (2 * intersection + 1e-5) / (
            probability.sum() + y.sum() + 1e-5)
        total = total + F.binary_cross_entropy_with_logits(z, y) + 1 - dice
    return total / len(logits)


def training_losses(outputs, auxiliary, target, weights):
    primary = loss_function(outputs, target)
    auxiliary_loss = outputs[0].new_zeros(())
    if "guide_logits" in auxiliary:
        auxiliary_loss = auxiliary_loss + weights.get(
            "guide", 0.0) * guide_loss(auxiliary["guide_logits"], target)
    if "evidence_logits" in auxiliary:
        auxiliary_loss = auxiliary_loss + weights.get(
            "evidence", 0.0) * evidence_loss(
                auxiliary["evidence_logits"], target)
    return primary + auxiliary_loss, primary, auxiliary_loss


def learning_rate(base, step, total):
    rate = base * (1 - step / total) ** 0.9
    if step < 200:
        rate = base * 0.9 * (step + 1) / 200 + 0.1 * base
    return rate


def attention_decay_names(model):
    """Conv/Linear weights under ``attention.*`` that receive weight decay."""
    return {f"{name}.weight" for name, layer in model.named_modules()
            if name.startswith("attention.")
            and isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear))}


def make_optimizer(model, encoder_lr_mult=1.0):
    encoder, body, attention_decay, attention_no_decay = [], [], [], []
    decay_names = attention_decay_names(model)
    for name, parameter in model.named_parameters():
        if name.startswith("encoder."):
            encoder.append(parameter)
        elif name in decay_names:
            attention_decay.append(parameter)
        elif name.startswith("attention."):
            attention_no_decay.append(parameter)
        else:
            body.append(parameter)
    groups = [
        dict(params=encoder, weight_decay=0.01, lr_scale=encoder_lr_mult,
             group_name="encoder"),
        dict(params=body, weight_decay=0.01, lr_scale=1.0, group_name="body"),
        dict(params=attention_decay, weight_decay=0.01, lr_scale=1.0,
             group_name="attention_decay"),
        dict(params=attention_no_decay, weight_decay=0.0, lr_scale=1.0,
             group_name="attention_no_decay"),
    ]
    return torch.optim.AdamW(groups, lr=BASE_LR, betas=(0.9, 0.99), eps=1e-8)


def update_learning_rate(optimizer, scheduled_base_lr):
    for group in optimizer.param_groups:
        group["lr"] = scheduled_base_lr * group["lr_scale"]


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng_state(state):
    if not state:
        return False
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    return True


def save_checkpoint(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


@contextmanager
def strict_fold_precision():
    benchmark = torch.backends.cudnn.benchmark
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cudnn.benchmark = benchmark


@torch.no_grad()
def verify_deployment(model, image):
    model.eval()
    deploy = copy.deepcopy(model).switch_to_deploy().eval()
    with strict_fold_precision():
        original = model(image[:, :3], image[:, 3:])
        folded = deploy(image[:, :3], image[:, 3:])
        if not all(torch.isfinite(x).all() for x in (*original, *folded)):
            raise FloatingPointError("non-finite deployment verification output")
        differences = [float((a - b).abs().max()) for a, b in zip(original, folded)]
        disagreement = int(((original[0] > 0.5) != (folded[0] > 0.5)).sum())
    report = dict(policy=DEPLOY_POLICY, tolerance=2e-4, max_diff=differences[0],
                  per_scale_max_diff=differences, binary_disagreement=disagreement)
    print(f"[DEPLOY-VERIFICATION] {json.dumps(report)}", flush=True)
    if max(differences) > 2e-4:
        raise RuntimeError(f"deploy folding mismatch: {max(differences)}")
    return deploy, report


def source_files():
    root = Path(__file__).resolve().parent.parent
    return sorted(p.relative_to(root).as_posix() for p in (root / "models").rglob("*.py"))


class BranchTrackedDataset(Dataset):
    """Expose the mutually-exclusive branch tags chosen for each sample."""

    def __init__(self, file_root, list_path, transform, crop_branch, photo_branch):
        super().__init__(file_root, list_path, transform)
        self.crop_branch = crop_branch
        self.photo_branch = photo_branch

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return image, label, self.crop_branch.last_branch, self.photo_branch.last_branch


def branch_collate(batch):
    images = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    return (images, labels,
            [item[2] for item in batch], [item[3] for item in batch])


def write_augmentation_report(path, counts, samples):
    samples = int(samples)
    if samples < 0:
        raise ValueError("augmentation sample count must be non-negative")

    def normalize(source, keys, name):
        unknown = sorted(set(source) - set(keys))
        if unknown:
            raise ValueError(f"unknown {name} branch keys: {unknown}")
        normalized = {key: int(source.get(key, 0)) for key in keys}
        if any(value < 0 for value in normalized.values()):
            raise ValueError(f"negative {name} branch count")
        if sum(normalized.values()) != samples:
            raise ValueError(
                f"{name} branch counts sum to {sum(normalized.values())}, "
                f"expected counted_samples={samples}")
        return normalized

    crop_counts = normalize(counts.get("crop", {}), CROP_BRANCH_KEYS, "crop")
    photo_counts = normalize(
        counts.get("photo", {}), PHOTO_BRANCH_KEYS, "photo")
    crop_ratios = {key: (value / samples if samples else 0.0)
                   for key, value in crop_counts.items()}
    photo_ratios = {key: (value / samples if samples else 0.0)
                    for key, value in photo_counts.items()}
    report = dict(
        protocol=PROTOCOL, scope="cumulative",
        augmentation_version=DATA_PROTOCOL["augmentation_version"],
        configured=copy.deepcopy(transforms.AUGMENTATION_DEFAULTS),
        counted_samples=int(samples),
        crop_counts=crop_counts,
        crop_ratios=crop_ratios,
        photo_counts=photo_counts,
        photo_ratios=photo_ratios,
        totals=dict(crop=sum(crop_counts.values()),
                    photo=sum(photo_counts.values())),
    )
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def make_loader(root, split, batch_size=32, workers=1, seed=2333,
                track_branches=False):
    operations = [transforms.Scale(256, 256)]
    crop_branch = photo_branch = None
    if split == "train":
        crop_branch = transforms.CropBranch()
        photo_branch = transforms.PhotoBranch()
        operations += [
            crop_branch,
            transforms.RandomFlipH(), transforms.RandomFlipV(),
            transforms.RandomRotate90(), transforms.RandomExchange(),
            photo_branch,
        ]
    operations += [transforms.Normalize(MEAN, STD), transforms.ToTensor()]
    transform = transforms.Compose(operations)
    if track_branches:
        if crop_branch is None or photo_branch is None:
            raise ValueError("branch tracking is only available for the train split")
        data = BranchTrackedDataset(
            str(root), str(root / "list" / f"{split}.txt"), transform,
            crop_branch, photo_branch)
    else:
        data = Dataset(file_root=str(root), list_path=str(root / "list" / f"{split}.txt"),
                       transform=transform)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        data, batch_size=batch_size, shuffle=split == "train",
        num_workers=workers, pin_memory=False, drop_last=split == "train",
        generator=generator,
        collate_fn=branch_collate if track_branches else None)


@torch.no_grad()
def evaluate(model, loader, device, operating_point=None, per_image=False):
    model.eval()
    meter = ConfuseMatrixMeter(n_class=2)
    losses, rows = [], []
    for image, target in loader:
        image, target = image.to(device).float(), target.to(device).float()
        logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite evaluation prediction")
        losses.append(float(loss_function(logits, target)))
        prediction = logits[0] > 0
        meter.update_cm(pr=prediction.long().cpu().numpy(), gt=target.cpu().numpy())
        if operating_point is not None:
            operating_point.update(logits[0].sigmoid().cpu().numpy(), target.cpu().numpy())
        if per_image:
            predicted = prediction.cpu().numpy().astype(bool)
            truth = target.cpu().numpy().astype(bool)
            for offset in range(predicted.shape[0]):
                hit, real = predicted[offset, 0], truth[offset, 0]
                rows.append((len(rows), int((hit & real).sum()),
                             int((hit & ~real).sum()), int((~hit & real).sum())))
    loss = sum(losses) / max(len(losses), 1)
    return loss, meter.get_scores(), rows


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--encoder-lr-mult", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2333)
    parser.add_argument("--attention-seed", type=int, default=2333)
    parser.add_argument("--guide-weight", type=float, default=0.1)
    parser.add_argument("--evidence-weight", type=float, default=0.1)
    parser.add_argument("--selection-split", choices=("test", "val"), default="val")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    if args.guide_weight <= 0:
        raise SystemExit("guide weight must be positive")
    if args.evidence_weight < 0:
        raise SystemExit("evidence weight must be non-negative")
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint_dir / "last.pth"
    if args.resume and not checkpoint_path.is_file():
        raise RuntimeError(
            f"--resume requested but checkpoint is missing: {checkpoint_path}")
    if checkpoint_path.exists() and not args.resume:
        raise RuntimeError("training directory already contains a checkpoint")

    train_loader = make_loader(args.dataset_root, "train", args.batch_size,
                               args.num_workers, args.seed, track_branches=True)
    val_loader = make_loader(args.dataset_root, "val", args.batch_size,
                             args.num_workers, args.seed + 1)
    test_loader = make_loader(args.dataset_root, "test", args.batch_size,
                              args.num_workers, args.seed + 2)
    select_loader = test_loader if args.selection_split == "test" else val_loader
    epochs = math.ceil(args.max_steps / len(train_loader))
    actual_steps = epochs * len(train_loader)
    augmentation_counts = {
        "crop": Counter(), "photo": Counter(), "samples": 0,
    }
    augmentation_path = args.output_dir / "augmentation_report.json"
    augmentation_report = None
    if args.resume:
        if not augmentation_path.is_file():
            raise RuntimeError(
                "--resume requested but augmentation report is missing: "
                f"{augmentation_path}")
        previous_augmentation = json.loads(
            augmentation_path.read_text(encoding="utf-8"))
        previous_samples = int(previous_augmentation.get("counted_samples", 0))
        previous_crop = {
            key: int(previous_augmentation.get("crop_counts", {}).get(key, 0))
            for key in CROP_BRANCH_KEYS}
        previous_photo = {
            key: int(previous_augmentation.get("photo_counts", {}).get(key, 0))
            for key in PHOTO_BRANCH_KEYS}
        if (previous_samples < 0
                or sum(previous_crop.values()) != previous_samples
                or sum(previous_photo.values()) != previous_samples):
            raise RuntimeError(
                f"inconsistent augmentation report before resume: {augmentation_path}")
        augmentation_counts["samples"] = previous_samples
        augmentation_counts["crop"].update(previous_crop)
        augmentation_counts["photo"].update(previous_photo)

    arm = args.arm
    uses_mccd = arm in ("ALL", "WO_ATTN")
    uses_attention = arm in ("ALL", "WO_MCCD")
    uses_dualstream = arm != "BASE"

    model = CASANet(
        args.pretrained, arm=arm, attention_seed=args.attention_seed,
    ).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    optimizer = make_optimizer(model, encoder_lr_mult=args.encoder_lr_mult)
    active_weights = dict(
        guide=args.guide_weight if uses_attention else 0.0,
        evidence=args.evidence_weight if uses_attention else 0.0)
    config = dict(
        protocol=PROTOCOL, arm=arm, seed=args.seed,
        attention_seed=args.attention_seed,
        max_steps_requested=args.max_steps, batch_size=args.batch_size,
        encoder_lr_mult=args.encoder_lr_mult, selection_split=args.selection_split,
        guide_weight=args.guide_weight, evidence_weight=args.evidence_weight,
        dataset=str(args.dataset_root),
        pretrained=args.pretrained,
    )
    module_config = dict(
        arm=arm,
        encoder="MobileNetV2; four scales 24/32/96/320 at 64/32/16/8",
        dualstream=dict(
            enabled=uses_dualstream,
            mccd_enabled=uses_mccd,
            decomposition_s1_s4=(
                "M=mean(proj_m(pre),proj_m(post)); "
                "D=proj_d(pre)-proj_d(post); RMSNorm"),
            decomposition_s2_s3=(
                "MCCD grouped 2x32: M=N_m([W_C C; W_R R]), "
                "D_local=N_d([W_d d; W_p p]); RMSNorm"
                if uses_mccd else
                "plain mean/difference; RMSNorm (MCCD disabled)"),
            coefficients=(
                "m=(a+b)/2, d=a-b, p=|a|-|b|, "
                "C=sgn(m)relu(|m|-|d|/2), R=m-C"),
            difference_propagation=(
                "D_s=RMSNorm_s(D_s_local + sigmoid(theta_s) * "
                "DWConv3x3_s(Up_bilinear(D_{s+1}))); "
                "M local only; gates init 0.25/0.45/0.80"),
            decomposition_params=62851 if uses_dualstream else 0,
            propagation_params=(dict(gates=3, norms=192, alignment=1728)
                                if uses_dualstream else None),
            fusion="per-scale Conv2d(128,64,1,bias=False); params=32768",
            attention=dict(
                channels=64, dim=16, groups=8, scales=4, temperature=0.16,
                share_projections_across_scales=True, projection_bias=False,
                norms="8x RMSNorm(64) (M and D per scale)",
                anchor_shape=[4, 8, 3, 16],
                anchor_init="N(0, 1/16) (variance 1/16; std 0.25)",
                anchor_radius="rho_s=exp(anchor_log_radius_s), init rho=1.0; "
                              "directions normalized before lift",
                anchor_log_radius="per-scale learnable log-radius init 0.0 (A2)",
                query_scale="per-scale exp(log_scale) init 0.25 (A2)",
                projection_log_scale=dict(shape=[4, 2], init=0.25),
                distance="H(x,y)=x0*y0-dot(x_vec,y_vec), curvature -1",
                logits="-(H(Q,K)-1)/0.16",
                pair_contrast="(H^- - H^+)/(H^- + H^+)",
                evidence_average="equal mean of four bilinear-upsampled scales",
                evidence_calibration="exp(g_s)*e + b_s; g_s init ln2, b_s init 0",
                fusion="z=z0+mean_s(Up(e_s)); no centering, no detach",
                evidence_objective=EVIDENCE_OBJECTIVE,
                guide_objective=GUIDE_OBJECTIVE,
                guide_input="abs(norm_d(D))",
                guide_removed_in_deploy=True,
                trainable_params=4181,
                deploy_params_without_guide=4116,
            ) if uses_attention else None,
        ),
        base_fusion=(
            dict(type="per-scale Conv2d(2c,64,1,bias=False)", params=60416)
            if arm == "BASE" else None),
        decoder=dict(name="DCR", only_decoder=True, deploy_foldable=True),
    )
    manifest = dict(
        config=config, actual_steps=actual_steps, epochs=epochs,
        train_batches=len(train_loader), batch_size=args.batch_size,
        lr=BASE_LR, encoder_lr=BASE_LR * args.encoder_lr_mult,
        encoder_lr_mult=args.encoder_lr_mult,
        optimizer="AdamW(beta1=0.9,beta2=0.99,eps=1e-8)",
        weight_decay=dict(encoder=0.01, body=0.01,
                          attention_projection=0.01,
                          attention_non_projection=0.0),
        optimizer_groups=[dict(name=g["group_name"], lr_scale=g["lr_scale"],
                               weight_decay=g["weight_decay"],
                               params=len(g["params"]))
                          for g in optimizer.param_groups],
        selection=f"best {args.selection_split} F1 at threshold 0.5 each epoch, ties update",
        selection_split=args.selection_split,
        independent_test=args.selection_split == "val",
        evaluation_starts_at_epoch=0, evaluation_split=args.selection_split,
        calibration_split="val", test_primary_threshold=0.5,
        preprocessing=DATA_PROTOCOL, label_threshold=128, deep_supervision=4,
        guide_objective=GUIDE_OBJECTIVE if uses_attention else None,
        evidence_objective=EVIDENCE_OBJECTIVE if uses_attention else None,
        auxiliary_weights=active_weights,
        module_config=module_config,
        deploy_policy=DEPLOY_POLICY, deploy_tolerance=2e-4,
        source_files=source_files(), dataset=str(args.dataset_root),
        pretrained=args.pretrained,
    )

    start_epoch, step, best_f1, best_epoch, best_weights = 0, 0, -1.0, -1, None
    if args.resume:
        if not checkpoint_path.exists():
            raise RuntimeError(
                f"--resume requested but checkpoint is missing: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["manifest"].get("config") != config:
            raise RuntimeError("checkpoint training configuration differs")
        manifest = checkpoint["manifest"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng_state(checkpoint.get("rng_state"))
        if checkpoint.get("loader_rng_state") is not None:
            train_loader.generator.set_state(checkpoint["loader_rng_state"])
        start_epoch = checkpoint["epoch"]
        step = checkpoint["step"]
        best_f1 = checkpoint["best_f1"]
        best_epoch = checkpoint["best_epoch"]
        best_weights = checkpoint["best_weights"]
        print(f"[RESUME] epoch={start_epoch} step={step} best_f1={best_f1:.6f}", flush=True)
    else:
        for parent in (args.output_dir, args.checkpoint_dir):
            (parent / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8")
            (parent / "arch.json").write_text(json.dumps(dict(
                arch="CASA-DualStream", protocol=PROTOCOL, arm=arm,
                use_mccd=uses_mccd, use_attention=uses_attention,
                use_dualstream=uses_dualstream, decoder="dcr", dim=64,
                propagation="MCCD-GP", attention="GHPA-R3",
                attention_seed=args.attention_seed,
                selection_split=args.selection_split), indent=2),
                encoding="utf-8")

    evaluation_manifest = dict(
        protocol=PROTOCOL, deploy_verification=DEPLOY_POLICY, tolerance=2e-4,
        source_files=manifest["source_files"],
        selection_split=args.selection_split,
        independent_test=args.selection_split == "val", calibration_split="val",
        test_backend="training settings restored after fold verification")
    (args.output_dir / "evaluation_manifest.json").write_text(
        json.dumps(evaluation_manifest, indent=2), encoding="utf-8")
    print(f"[PROTOCOL-VERSION] {PROTOCOL}", flush=True)
    print(f"[GUIDE-OBJECTIVE] {GUIDE_OBJECTIVE if uses_attention else 'none'}", flush=True)
    print(f"[EVIDENCE-OBJECTIVE] {EVIDENCE_OBJECTIVE if uses_attention else 'none'}", flush=True)
    print(f"[CONFIG] {json.dumps(manifest)}", flush=True)
    print(f"[TOTAL-PARAMS] {params:.6f} M", flush=True)
    print(f"[MAX-STEPS] requested={args.max_steps} actual={actual_steps} "
          f"epochs={epochs} train_batches={len(train_loader)}", flush=True)
    started = time.time()
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss, main_sum, auxiliary_sum, tick = 0.0, 0.0, 0.0, time.time()
        guide_sum, evidence_sum = 0.0, 0.0
        for image, target, crop_tags, photo_tags in train_loader:
            augmentation_counts["samples"] += len(crop_tags)
            augmentation_counts["crop"].update(crop_tags)
            augmentation_counts["photo"].update(photo_tags)
            image, target = image.to(device).float(), target.to(device).float()
            lr = learning_rate(BASE_LR, step, actual_steps)
            update_learning_rate(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            outputs, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
            if not all(torch.isfinite(x).all() for x in outputs):
                raise FloatingPointError(f"non-finite prediction at step {step}")
            loss, main_loss, auxiliary_loss = training_losses(
                outputs, auxiliary, target, active_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"),
                                            error_if_nonfinite=True, foreach=True)
            optimizer.step()
            epoch_loss += float(loss.detach())
            main_sum += float(main_loss.detach())
            auxiliary_sum += float(auxiliary_loss.detach())
            if "guide_logits" in auxiliary:
                guide_sum += float(guide_loss(auxiliary["guide_logits"], target).detach())
            if "evidence_logits" in auxiliary:
                evidence_sum += float(evidence_loss(
                    auxiliary["evidence_logits"], target).detach())
            step += 1
            if step % 100 == 0:
                print(f"[TRAIN] step={step}/{actual_steps} loss={float(loss.detach()):.5f} "
                      f"lr={lr:.8f} encoder_lr={lr * args.encoder_lr_mult:.8f}", flush=True)
        batches = len(train_loader)
        print(f"[TRAIN-EPOCH] epoch={epoch} loss={epoch_loss / batches:.6f} "
               f"main={main_sum / batches:.6f} auxiliary={auxiliary_sum / batches:.6f} "
               f"guide={guide_sum / batches:.6f} "
               f"evidence={evidence_sum / batches:.6f} lr={lr:.8f} "
              f"encoder_lr={lr * args.encoder_lr_mult:.8f}", flush=True)
        augmentation_report = write_augmentation_report(
            augmentation_path, augmentation_counts, augmentation_counts["samples"])
        print("[AUG-BRANCH] epoch={} scope={} samples={} crop={} crop_ratios={} "
              "photo={} photo_ratios={}".format(
                  epoch, augmentation_report["scope"],
                  augmentation_report["counted_samples"],
                  augmentation_report["crop_counts"],
                  augmentation_report["crop_ratios"],
                  augmentation_report["photo_counts"],
                  augmentation_report["photo_ratios"]),
            flush=True)
        eval_loss, score, _ = evaluate(model, select_loader, device)
        print(f"Epoch {epoch}/{epochs} | Loss={eval_loss:.6f} | "
              f"Recall={score['recall']:.6f} | Precision={score['precision']:.6f} | "
              f"OA={score['OA']:.6f} | F1={score['F1']:.6f} | IoU={score['IoU']:.6f} | "
              f"Kappa={score['Kappa']:.6f} | t={time.time() - tick:.1f}s", flush=True)
        improved = score["F1"] >= best_f1
        if improved:
            best_f1, best_epoch = float(score["F1"]), epoch
            best_weights = {name: tensor.detach().to("cpu", copy=True)
                            for name, tensor in model.state_dict().items()}
        save_checkpoint(dict(
            epoch=epoch + 1, step=step, model=model.state_dict(),
            optimizer=optimizer.state_dict(), best_f1=best_f1,
            best_epoch=best_epoch, best_weights=best_weights, manifest=manifest,
            rng_state=rng_state(),
            loader_rng_state=train_loader.generator.get_state(),
        ), checkpoint_path)
        if improved:
            save_checkpoint(best_weights, args.checkpoint_dir / "best_model.pth")

    if best_weights is None:
        best_weights = {name: tensor.detach().to("cpu", copy=True)
                        for name, tensor in model.state_dict().items()}
        best_epoch = epochs - 1
    if augmentation_report is None:
        augmentation_report = write_augmentation_report(
            augmentation_path, augmentation_counts, augmentation_counts["samples"])
    model.load_state_dict(best_weights)
    _, last_val_score, _ = evaluate(model, val_loader, device)
    image, _ = next(iter(val_loader))
    image = image[:1].to(device).float()
    deploy, deployment = verify_deployment(model, image)
    difference, disagreement = deployment["max_diff"], deployment["binary_disagreement"]
    (args.output_dir / "deploy_check.json").write_text(
        json.dumps(deployment, indent=2), encoding="utf-8")
    operating_point = ThresholdCounts()
    evaluate(deploy, val_loader, device, operating_point=operating_point)
    calibration = operating_point.summary()
    threshold = calibration["best"]["threshold"]
    secondary = ThresholdCounts([threshold])
    test_loss, score, per_image_rows = evaluate(
        deploy, test_loader, device, operating_point=secondary, per_image=True)
    table = np.asarray(per_image_rows, dtype=np.int64)
    list_path = Path(args.dataset_root) / "list" / "test.txt"
    list_lines = list_path.read_text(encoding="utf-8").splitlines() if list_path.is_file() else []
    np.savez(
        args.output_dir / "per_image_cm.npz", index=table[:, 0], tp=table[:, 1],
        fp=table[:, 2], fn=table[:, 3], dataset=str(Path(args.dataset_root).name),
        split="test", batch_size=args.batch_size, threshold=0.5,
        images=len(table), list_entries=len(list_lines), list_path=str(list_path),
        list_sha256=hashlib.sha256("\n".join(list_lines).encode("utf-8")).hexdigest(),
        protocol=PROTOCOL, seed=args.seed, arm=arm,
        selection_split=args.selection_split)
    print(f"[PER-IMAGE-CM] {len(table)} images -> per_image_cm.npz "
          f"(list {len(list_lines)} entries)", flush=True)
    (args.output_dir / "operating_point.json").write_text(json.dumps(dict(
        selection_split=args.selection_split, calibration_split="val",
        best_epoch=best_epoch, validation=calibration,
        test_calibrated=secondary.curve()[0]), indent=2), encoding="utf-8")
    deploy_params = sum(p.numel() for p in deploy.parameters()) / 1e6
    result = dict(
        protocol=PROTOCOL, arm=arm, mccd=uses_mccd, attention=uses_attention,
        dualstream=uses_dualstream, decoder="dcr",
        module="dualstream" if uses_dualstream else "encoder",
        evidence_weight=args.evidence_weight,
        metrics=score, best_epoch=best_epoch, selection_split=args.selection_split,
        independent_test=args.selection_split == "val", best_selection_f1=best_f1,
        last_val_f1=last_val_score["F1"], calibration_split="val",
        test_threshold=0.5, test_calibrated=secondary.curve()[0],
        optimizer_steps=step, test_loss=test_loss, total_params_m=params,
        deploy_params_m=deploy_params, elapsed_seconds=time.time() - started,
        deploy_verification=DEPLOY_POLICY, deploy_max_diff=difference,
        deploy_binary_disagreement=disagreement,
        augmentation=augmentation_report,
    )
    (args.output_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0
    print("=== TEST RESULTS ===", flush=True)
    print(f"[MODE] casa_dualstream_run3_{arm}", flush=True)
    print(f"[TOTAL-PARAMS] {deploy_params:.6f} M", flush=True)
    print(f"[TRAINABLE-PARAMS] {params:.6f} M", flush=True)
    print(f"Recall={score['recall']:.6f} | Precision={score['precision']:.6f} | "
          f"OA={score['OA']:.6f} | F1={score['F1']:.6f} | IoU={score['IoU']:.6f} | "
          f"Kappa={score['Kappa']:.6f}", flush=True)
    print(f"[BEST-EPOCH] {best_epoch}", flush=True)
    print(f"[DEPLOY-CHECK] maxdiff={difference:.3e} "
          f"binary_disagreement={disagreement}", flush=True)
    print(f"[TIME-SCOPE] complete_run", flush=True)
    print(f"[TIME] {time.time() - started:.1f}s [PEAK-MEMORY] {peak_memory:.0f} MiB", flush=True)
    print("=== END TEST RESULTS ===", flush=True)


if __name__ == "__main__":
    main()
