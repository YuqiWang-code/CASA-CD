"""Training script for CASA-DualStream Run6.

Five arms are selected with ``--arm``:
  WO_ATTN   : MCCD-GP decomposition + fusion + DCR (no attention or guide)
  R6_QNORM  : GHPA-R6 unit queries with bounded learned radii
  R6_MATCH  : R6_QNORM + learned per-scale inverse temperature and bias
  R6_SCALE  : R6_MATCH + learned per-scale evidence weights
  ALL       : R6_SCALE parameters + training-only evidence BCE (weight 0.1)

Run6 keeps the shared MobileNetV2 encoder, MCCD-GP decomposition and
difference propagation, DualStreamFusion and DCR decoder.  The training recipe
uses AdamW, EMA on both datasets, dataset-specific encoder learning-rate
multipliers and deep-supervision weights, and the Run6 augmentation table.
There is no independent evidence classifier, calibration chain, or threshold
search; the fused primary output and raw z0 head are both supervised directly.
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
from model.layers.hyperbolic_attention import lorentz_lift
from model.metric_tool import ConfuseMatrixMeter
from operating_point import ThresholdCounts

PROTOCOL = "casa_dualstream_run6_v1"
GUIDE_OBJECTIVE = "raw_area_bce"
PLAIN_SEGMENTATION_OBJECTIVE = "four_scale_bce_dice_primary_z0"
SEGMENTATION_OBJECTIVE = "primary_fused_08_z0_02_bce_dice_plus_deep_scales"
EVIDENCE_OBJECTIVE = "evidence_bce_mean_four_upsampled_scales"
EVIDENCE_WEIGHT = 0.1
DEFAULT_EVIDENCE_WEIGHT = EVIDENCE_WEIGHT
GUIDE_WEIGHT = 0.1
GRADIENT_SAMPLE_INTERVAL = 100
DEPLOY_POLICY = "strict_fp32_fold_v1"
BASE_LR = 5e-4
EMA_DECAY = 0.997
EMA_START_STEP = 200
SELECTION_TRACKS = ("online", "ema")
FUSED_PRIMARY_FRACTION = 0.8
RAW_PRIMARY_FRACTION = 0.2
THRESHOLD_GRID = dict(start=0.10, stop=0.70, step=0.005, points=121)
MEAN = [0.485, 0.456, 0.406] * 2
STD = [0.229, 0.224, 0.225] * 2

IMAGE_PROTOCOL = dict(
    color_order="RGB", input_size=[256, 256], image_interpolation="bilinear",
    mask_interpolation="nearest", normalization_mean=MEAN[:3],
    normalization_std=STD[:3], label_threshold=128,
)
# Dataset-specific preprocessing realized from the single configuration table.
DATA_PROTOCOL = {
    name: dict(copy.deepcopy(IMAGE_PROTOCOL),
               **transforms.get_augmentation_config(name))
    for name in transforms.DATASET_NAMES
}
DEEP_SUPERVISION_WEIGHTS = {
    "SYSU-CD-256": [1.0, 1.0, 1.0, 1.0],
    "LEVIR-CD-256": [1.5, 1.0, 1.0, 0.5],
}
ENCODER_LR_MULT = {
    "SYSU-CD-256": 0.25,
    "LEVIR-CD-256": 1.0,
}
MAIN_DS_WEIGHT_KEYS_FUSED = ("z1_fused", "z0_raw", "z2", "z3", "z4")
MAIN_DS_WEIGHT_KEYS_PLAIN = ("z0", "z2", "z3", "z4")
CROP_BRANCH_KEYS = transforms.CROP_BRANCH_KEYS
PHOTO_BRANCH_KEYS = transforms.PHOTO_BRANCH_KEYS


def resolve_dataset_name(root):
    """Resolve the single dataset configuration from the dataset-root name."""
    name = Path(root).name
    if name not in DATA_PROTOCOL:
        raise ValueError(
            f"unsupported dataset for Run6: {name!r}; "
            f"expected one of {tuple(DATA_PROTOCOL)}")
    return name


def binary_segmentation_loss(logits, target):
    """BCEWithLogits + (1 - soft Dice), computed at label resolution."""
    probability = logits.sigmoid()
    intersection = (probability * target).sum()
    dice = (2 * intersection + 1e-5) / (
        probability.sum() + target.sum() + 1e-5)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice


def loss_function(outputs, target, weights=None, z0=None):
    """Run6 deep-supervision segmentation loss.

    For attention arms, the highest-resolution weight ``w1`` is split
    0.8/0.2 between the fused output ``z1`` and the raw primary head ``z0``:
        w1 * (0.8 B(z1, Y) + 0.2 B(z0, Y)) + sum_{s=2..4} w_s B(z_s, Y).
    For WO_ATTN, ``z0`` is not passed and the loss is the original single
    ``w1 B(z0, Y)`` term so it reduces exactly to four-scale supervision.
    """
    if weights is None:
        weights = (1.0, 1.0, 1.0, 1.0)
    weights = tuple(float(value) for value in weights)
    if len(weights) != len(outputs) or len(weights) != 4:
        raise ValueError("deep-supervision weights must match four outputs")
    if z0 is None:
        total = weights[0] * binary_segmentation_loss(outputs[0], target)
    else:
        total = weights[0] * (
            FUSED_PRIMARY_FRACTION * binary_segmentation_loss(outputs[0], target)
            + RAW_PRIMARY_FRACTION * binary_segmentation_loss(z0, target))
    for logits, weight in zip(outputs[1:], weights[1:]):
        total = total + weight * binary_segmentation_loss(logits, target)
    return total


def guide_loss(logits, target):
    """Sum of area-downsampled BCE over the four training guide scales."""
    if not logits:
        return target.new_zeros(())
    return sum(F.binary_cross_entropy_with_logits(
        z, F.adaptive_avg_pool2d(target, z.shape[-2:])) for z in logits)


def evidence_loss(logits, target):
    """Mean BCE of the four upsampled raw evidence maps against the label."""
    if not logits:
        return target.new_zeros(())
    target = target.float()
    return sum(
        F.binary_cross_entropy_with_logits(
            F.interpolate(z.float(), size=target.shape[-2:],
                          mode="bilinear", align_corners=False),
            target)
        for z in logits) / len(logits)


def training_losses(outputs, auxiliary, target, weights, guide_weight=0.1,
                    evidence_weight=0.0):
    """Return (total, segmentation, raw_guide, raw_evidence).

    ``total = segmentation + guide_weight * guide + evidence_weight *
    evidence``.  Attention arms add 0.8/0.2 supervision on z1/z0 and the guide
    term; WO_ATTN has neither ``z0`` nor ``guide_logits`` in its auxiliary
    mapping.  Only the ALL arm is expected to use a non-zero evidence weight;
    its auxiliary term is ``L_ev = mean_s BCE(evidence_s, Y)`` on the four
    upsampled evidence maps.  Other arms have weight zero and skip the
    evidence-loss computation.
    """
    z0 = auxiliary.get("z0") if auxiliary else None
    segmentation = loss_function(outputs, target, weights, z0=z0)
    guide = (guide_loss(auxiliary["guide_logits"], target)
             if auxiliary and "guide_logits" in auxiliary
             else target.new_zeros(()))
    total = segmentation + float(guide_weight) * guide
    evidence = target.new_zeros(())
    if float(evidence_weight) > 0:
        if auxiliary and "evidence_logits" in auxiliary:
            evidence = evidence_loss(auxiliary["evidence_logits"], target)
        total = total + float(evidence_weight) * evidence
    return total, segmentation, guide, evidence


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


EVALUATION_MANIFEST_REQUIRED = (
    "protocol", "dataset_name", "deploy_verification", "tolerance",
    "source_files", "selection_split", "independent_test",
    "test_primary_threshold", "evidence_weight", "deep_supervision_weights",
    "deep_supervision_keys", "ema",
)


def write_evaluation_manifest(path, manifest):
    path = Path(path)
    missing = [key for key in EVALUATION_MANIFEST_REQUIRED if key not in manifest]
    if missing:
        raise ValueError(f"evaluation manifest missing required keys: {missing}")
    payload = json.dumps(manifest, indent=2, sort_keys=True)
    path.write_text(payload, encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if loaded != manifest:
        raise RuntimeError("evaluation manifest readback differs from written payload")
    return loaded


def per_image_cm_array(rows):
    table = np.asarray(rows, dtype=np.int64)
    if table.ndim != 2 or table.shape[1] != 4 or len(table) == 0:
        raise ValueError("per-image CM rows must have shape (N, 4) with N > 0")
    if not np.array_equal(table[:, 0], np.arange(len(table), dtype=np.int64)):
        raise ValueError("per-image CM indices must be contiguous from zero")
    if np.any(table[:, 1:] < 0):
        raise ValueError("per-image CM counts must be non-negative")
    return table


def per_image_cm_summary(table):
    table = per_image_cm_array(table)
    tp = int(table[:, 1].sum())
    fp = int(table[:, 2].sum())
    fn = int(table[:, 3].sum())
    eps = float(np.finfo(np.float32).eps)
    recall = tp / (tp + fn + eps)
    precision = tp / (tp + fp + eps)
    f1 = 2.0 * recall * precision / (recall + precision + eps)
    return dict(images=int(len(table)), tp=tp, fp=fp, fn=fn,
                precision=float(precision), recall=float(recall),
                f1=float(f1))


def save_per_image_cm(output_dir, rows, dataset_root, *, split, batch_size,
                      threshold, seed, arm, selection_split,
                      evidence_weight, protocol=PROTOCOL):
    table = per_image_cm_array(rows)
    list_path = Path(dataset_root) / "list" / f"{split}.txt"
    if not list_path.is_file():
        raise FileNotFoundError(f"missing dataset list file: {list_path}")
    list_lines = list_path.read_text(encoding="utf-8").splitlines()
    payload = dict(
        index=table[:, 0], tp=table[:, 1], fp=table[:, 2], fn=table[:, 3],
        dataset=Path(dataset_root).name, split=split, batch_size=int(batch_size),
        threshold=float(threshold), images=int(len(table)),
        list_entries=int(len(list_lines)), list_path=str(list_path),
        list_sha256=hashlib.sha256(
            "\n".join(list_lines).encode("utf-8")).hexdigest(),
        protocol=protocol, seed=int(seed), arm=arm,
        selection_split=selection_split, evidence_weight=float(evidence_weight),
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "per_image_cm.npz", **payload)
    return payload


def load_per_image_cm(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing per-image CM file: {path}")
    with np.load(path, allow_pickle=False) as data:
        required = ("index", "tp", "fp", "fn")
        missing = [key for key in required if key not in data.files]
        if missing:
            raise ValueError(f"per-image CM missing arrays: {missing}")
        table = np.stack([data[key] for key in required], axis=1).astype(np.int64)
        metadata = {}
        for key in data.files:
            if key in required:
                continue
            value = data[key]
            metadata[key] = value.item() if value.ndim == 0 else value.tolist()
    return per_image_cm_array(table), metadata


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


def _state_copy(model):
    return {name: tensor.detach().to("cpu", copy=True)
            for name, tensor in model.state_dict().items()}


class ModelEMA:
    """EMA over parameters and floating buffers; integer buffers are copied."""

    def __init__(self, model, decay=EMA_DECAY):
        decay = float(decay)
        if not (0.0 < decay < 1.0):
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        self._buffers = list(self.module.named_buffers())

    def refresh_buffers(self):
        self._buffers = list(self.module.named_buffers())

    @torch.no_grad()
    def update(self, model):
        decay = self.decay
        for ema_parameter, parameter in zip(
                self.module.parameters(), model.parameters()):
            ema_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
        source_buffers = dict(model.named_buffers())
        for name, ema_buffer in self._buffers:
            source = source_buffers[name]
            if ema_buffer.is_floating_point():
                ema_buffer.mul_(decay).add_(source.detach(), alpha=1.0 - decay)
            else:
                ema_buffer.copy_(source.detach())

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, state):
        self.module.load_state_dict(state, strict=True)
        self.refresh_buffers()


def is_better_candidate(candidate_f1, candidate_kind, best_f1, best_kind):
    """Selection ordering: higher F1; tie prefers online then later epoch."""
    candidate_f1 = float(candidate_f1)
    if candidate_f1 > best_f1:
        return True
    if candidate_f1 < best_f1:
        return False
    if best_kind is None:
        return True
    if candidate_kind == best_kind:
        return True
    return candidate_kind == "online" and best_kind == "ema"


def update_track_best(track_bests, kind, epoch, val_f1):
    """Record one track's best val F1; equal scores keep the later epoch."""
    if kind not in SELECTION_TRACKS:
        raise ValueError(f"unknown selection track: {kind!r}")
    if isinstance(epoch, bool):
        raise ValueError("selection epoch must be an integer")
    epoch = int(epoch)
    if epoch < 0:
        raise ValueError("selection epoch must be non-negative")
    value = float(val_f1)
    if not math.isfinite(value):
        raise ValueError("selection val F1 must be finite")
    current = track_bests.get(kind)
    should_update = (
        current is None
        or value > float(current["val_f1"])
        or (value == float(current["val_f1"])
            and epoch > int(current["epoch"])))
    if should_update:
        track_bests[kind] = {"epoch": epoch, "val_f1": value}
    return should_update


def restore_track_bests(raw, best_kind, best_epoch, best_f1):
    """Validate per-track best records from a resumed checkpoint."""
    if raw is None:
        if best_kind not in SELECTION_TRACKS or isinstance(best_epoch, bool):
            raise RuntimeError("checkpoint has invalid best selection")
        try:
            epoch = int(best_epoch)
            value = float(best_f1)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"checkpoint has invalid best selection: {error}") from error
        if epoch < 0 or not math.isfinite(value):
            raise RuntimeError("checkpoint has invalid best selection")
        return {best_kind: {"epoch": epoch, "val_f1": value}}
    if not isinstance(raw, dict) or not raw:
        raise RuntimeError("checkpoint track_bests must be a non-empty mapping")
    restored = {}
    for kind, record in raw.items():
        if kind not in SELECTION_TRACKS:
            raise RuntimeError(f"unknown track in checkpoint: {kind!r}")
        if (not isinstance(record, dict)
                or "epoch" not in record or "val_f1" not in record):
            raise RuntimeError(f"invalid track_bests record: {kind!r}")
        epoch, value = record["epoch"], record["val_f1"]
        if isinstance(epoch, bool):
            raise RuntimeError(f"invalid track_bests values: {kind!r}")
        try:
            epoch_int, value_float = int(epoch), float(value)
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"invalid track_bests values: {kind!r}: {error}") from error
        if epoch_int < 0 or not math.isfinite(value_float):
            raise RuntimeError(f"invalid track_bests values: {kind!r}")
        restored[kind] = {"epoch": epoch_int, "val_f1": value_float}
    if best_kind not in SELECTION_TRACKS:
        raise RuntimeError("checkpoint has invalid best selection kind")
    if isinstance(best_epoch, bool):
        raise RuntimeError("checkpoint has invalid best selection epoch")
    try:
        winner_epoch, winner_f1 = int(best_epoch), float(best_f1)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"checkpoint has invalid best selection: {error}") from error
    winner = restored.get(best_kind)
    if (winner_epoch < 0 or not math.isfinite(winner_f1)
            or winner is None
            or winner["epoch"] != winner_epoch
            or not math.isclose(winner["val_f1"], winner_f1,
                                rel_tol=0.0, abs_tol=1e-12)):
        raise RuntimeError(
            "checkpoint best selection does not match track_bests")
    return restored


def restore_last_epoch_val_f1(raw):
    """Validate last-epoch online/EMA val F1 bookkeeping from a checkpoint."""
    restored = {"online": None, "ema": None}
    if raw is None:
        return restored
    if not isinstance(raw, dict):
        raise RuntimeError("checkpoint last_epoch_val_f1 is malformed")
    if not set(raw) <= {"online", "ema"}:
        raise RuntimeError("checkpoint last_epoch_val_f1 has unknown keys")
    for kind in ("online", "ema"):
        value = raw.get(kind)
        if value is not None:
            if isinstance(value, bool):
                raise RuntimeError(
                    f"checkpoint last_epoch_val_f1[{kind}] is invalid")
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"checkpoint last_epoch_val_f1[{kind}] is invalid") from error
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise RuntimeError(
                    f"checkpoint last_epoch_val_f1[{kind}] is invalid")
        restored[kind] = value
    return restored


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
    report = dict(policy=DEPLOY_POLICY, tolerance=2e-4, max_diff=max(differences),
                  per_scale_max_diff=differences, binary_disagreement=disagreement)
    print(f"[DEPLOY-VERIFICATION] {json.dumps(report)}", flush=True)
    if max(differences) > 2e-4:
        raise RuntimeError(f"deploy folding mismatch: {max(differences)}")
    return deploy, report


def source_files():
    root = Path(__file__).resolve().parent.parent
    return sorted(p.relative_to(root).as_posix() for p in (root / "models").rglob("*.py"))


def empty_augmentation_counts():
    return dict(
        samples=0,
        crop=Counter(),
        photo=Counter(),
        crop_before_sum=0.0,
        crop_after_sum=0.0,
        crop_before_by_branch={key: 0.0 for key in CROP_BRANCH_KEYS},
        crop_after_by_branch={key: 0.0 for key in CROP_BRANCH_KEYS},
    )


def _validated_counts(source, keys, name, samples):
    unknown = sorted(set(source) - set(keys))
    if unknown:
        raise ValueError(f"unknown {name} branch keys: {unknown}")
    normalized = {key: int(source.get(key, 0)) for key in keys}
    if any(value < 0 for value in normalized.values()):
        raise ValueError(f"negative {name} branch count")
    total = sum(normalized.values())
    if total != samples:
        raise ValueError(
            f"{name} branch counts sum to {total}, expected counted_samples={samples}")
    return normalized


def write_augmentation_report(path, counts, samples, dataset_name):
    if dataset_name not in DATA_PROTOCOL:
        raise ValueError(f"unsupported dataset for Run6 report: {dataset_name!r}")
    samples = int(samples)
    if samples < 0:
        raise ValueError("augmentation sample count must be non-negative")
    crop_counts = _validated_counts(
        counts.get("crop", {}), CROP_BRANCH_KEYS, "crop", samples)
    photo_counts = _validated_counts(
        counts.get("photo", {}), PHOTO_BRANCH_KEYS, "photo", samples)
    before_sum = float(counts.get("crop_before_sum", 0.0))
    after_sum = float(counts.get("crop_after_sum", 0.0))
    before_by_branch = {
        key: float(counts.get("crop_before_by_branch", {}).get(key, 0.0))
        for key in CROP_BRANCH_KEYS}
    after_by_branch = {
        key: float(counts.get("crop_after_by_branch", {}).get(key, 0.0))
        for key in CROP_BRANCH_KEYS}
    for label, values in (("before", before_by_branch), ("after", after_by_branch)):
        if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
            raise ValueError(f"invalid {label} foreground totals")
    if not (math.isfinite(before_sum) and math.isfinite(after_sum)
            and before_sum >= 0.0 and after_sum >= 0.0):
        raise ValueError("invalid foreground totals")
    if not math.isclose(before_sum, sum(before_by_branch.values()),
                        rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("before foreground sum does not match branch sums")
    if not math.isclose(after_sum, sum(after_by_branch.values()),
                        rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("after foreground sum does not match branch sums")
    configured = transforms.get_augmentation_config(dataset_name)
    crop_ratios = {key: (value / samples if samples else 0.0)
                   for key, value in crop_counts.items()}
    photo_ratios = {key: (value / samples if samples else 0.0)
                    for key, value in photo_counts.items()}
    report = dict(
        protocol=PROTOCOL, dataset=dataset_name, scope="cumulative",
        augmentation_version=configured["augmentation_version"],
        configured=copy.deepcopy(configured),
        counted_samples=int(samples),
        crop_counts=crop_counts,
        crop_ratios=crop_ratios,
        photo_counts=photo_counts,
        photo_ratios=photo_ratios,
        crop_foreground=dict(
            before_sum=before_sum,
            after_sum=after_sum,
            before_ratio=(before_sum / samples if samples else 0.0),
            after_ratio=(after_sum / samples if samples else 0.0),
            before_by_branch_sum=before_by_branch,
            after_by_branch_sum=after_by_branch,
            before_by_branch={
                key: (before_by_branch[key] / crop_counts[key]
                      if crop_counts[key] else 0.0)
                for key in CROP_BRANCH_KEYS},
            after_by_branch={
                key: (after_by_branch[key] / crop_counts[key]
                      if crop_counts[key] else 0.0)
                for key in CROP_BRANCH_KEYS},
        ),
        totals=dict(crop=sum(crop_counts.values()),
                    photo=sum(photo_counts.values())),
    )
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def read_augmentation_report(path, dataset_name):
    if dataset_name not in DATA_PROTOCOL:
        raise ValueError(f"unsupported dataset for Run6 report: {dataset_name!r}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("protocol") != PROTOCOL:
        raise RuntimeError("augmentation report protocol differs from current run")
    if payload.get("dataset") != dataset_name:
        raise RuntimeError("augmentation report dataset differs from current run")
    samples = int(payload.get("counted_samples", 0))
    if samples < 0:
        raise RuntimeError("negative augmentation sample count in report")
    crop = _validated_counts(
        payload.get("crop_counts", {}), CROP_BRANCH_KEYS, "crop", samples)
    photo = _validated_counts(
        payload.get("photo_counts", {}), PHOTO_BRANCH_KEYS, "photo", samples)
    foreground = payload.get("crop_foreground", {})
    before_sum = float(foreground.get("before_sum", 0.0))
    after_sum = float(foreground.get("after_sum", 0.0))
    before_by_branch = {
        key: float(foreground.get("before_by_branch_sum", {}).get(key, 0.0))
        for key in CROP_BRANCH_KEYS}
    after_by_branch = {
        key: float(foreground.get("after_by_branch_sum", {}).get(key, 0.0))
        for key in CROP_BRANCH_KEYS}
    if (not math.isfinite(before_sum) or not math.isfinite(after_sum)
            or before_sum < 0.0 or after_sum < 0.0):
        raise RuntimeError("invalid foreground totals in augmentation report")
    if not math.isclose(before_sum, sum(before_by_branch.values()),
                        rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError("inconsistent before foreground totals in report")
    if not math.isclose(after_sum, sum(after_by_branch.values()),
                        rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError("inconsistent after foreground totals in report")
    counts = empty_augmentation_counts()
    counts["samples"] = samples
    counts["crop"].update(crop)
    counts["photo"].update(photo)
    counts["crop_before_sum"] = before_sum
    counts["crop_after_sum"] = after_sum
    counts["crop_before_by_branch"].update(before_by_branch)
    counts["crop_after_by_branch"].update(after_by_branch)
    return counts


def serialize_augmentation_counts(counts):
    """Convert cumulative counters to a plain checkpoint/JSON-safe mapping."""
    return dict(
        samples=int(counts["samples"]),
        crop={key: int(counts["crop"].get(key, 0)) for key in CROP_BRANCH_KEYS},
        photo={key: int(counts["photo"].get(key, 0)) for key in PHOTO_BRANCH_KEYS},
        crop_before_sum=float(counts["crop_before_sum"]),
        crop_after_sum=float(counts["crop_after_sum"]),
        crop_before_by_branch={
            key: float(counts["crop_before_by_branch"].get(key, 0.0))
            for key in CROP_BRANCH_KEYS},
        crop_after_by_branch={
            key: float(counts["crop_after_by_branch"].get(key, 0.0))
            for key in CROP_BRANCH_KEYS},
    )


def restore_augmentation_counts(state):
    """Validate augmentation counts stored in ``last.pth`` for resume."""
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint augmentation_counts must be a mapping")
    try:
        samples = int(state["samples"])
        if samples < 0:
            raise ValueError("negative sample count")
        crop_source = state.get("crop", {})
        photo_source = state.get("photo", {})
        if not isinstance(crop_source, dict) or not isinstance(photo_source, dict):
            raise TypeError("branch counts must be mappings")
        crop = _validated_counts(
            crop_source, CROP_BRANCH_KEYS, "crop", samples)
        photo = _validated_counts(
            photo_source, PHOTO_BRANCH_KEYS, "photo", samples)
        before_sum = float(state["crop_before_sum"])
        after_sum = float(state["crop_after_sum"])
        before_source = state.get("crop_before_by_branch", {})
        after_source = state.get("crop_after_by_branch", {})
        if not isinstance(before_source, dict) or not isinstance(after_source, dict):
            raise TypeError("foreground totals must be mappings")
        before_by_branch = {
            key: float(before_source.get(key, 0.0)) for key in CROP_BRANCH_KEYS}
        after_by_branch = {
            key: float(after_source.get(key, 0.0)) for key in CROP_BRANCH_KEYS}
        if (not math.isfinite(before_sum) or not math.isfinite(after_sum)
                or before_sum < 0.0 or after_sum < 0.0):
            raise ValueError("invalid foreground totals")
        for label, values in (("before", before_by_branch), ("after", after_by_branch)):
            if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
                raise ValueError(f"invalid {label} branch foreground totals")
        if not math.isclose(before_sum, sum(before_by_branch.values()),
                            rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("before foreground sum does not match branch sums")
        if not math.isclose(after_sum, sum(after_by_branch.values()),
                            rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("after foreground sum does not match branch sums")
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"invalid augmentation_counts in checkpoint: {error}") from error
    counts = empty_augmentation_counts()
    counts["samples"] = samples
    counts["crop"].update(crop)
    counts["photo"].update(photo)
    counts["crop_before_sum"] = before_sum
    counts["crop_after_sum"] = after_sum
    counts["crop_before_by_branch"].update(before_by_branch)
    counts["crop_after_by_branch"].update(after_by_branch)
    return counts


def restore_resume_augmentation_counts(checkpoint, report_path, dataset_name):
    """Restore counts and rewrite the derived report from the checkpoint.

    The cumulative augmentation report is derived output, while the counts
    saved in ``last.pth`` are authoritative.  If a run is interrupted during
    validation (or between checkpoint and report writes), the report can be
    absent or one epoch away from the checkpoint.  On resume we validate the
    checkpoint counts themselves and rewrite the report so the restarted
    epoch does not double-count samples.
    """
    counts = restore_augmentation_counts(checkpoint.get("augmentation_counts"))
    report_path = Path(report_path)
    try:
        write_augmentation_report(
            report_path, counts, counts["samples"], dataset_name)
    except OSError as error:
        raise RuntimeError(
            f"could not rewrite augmentation report from checkpoint: {error}"
        ) from error
    return counts


def reconcile_module_diagnostics(path, completed_epochs):
    """Keep complete diagnostics rows before the resumed checkpoint epoch.

    Interrupted appends may leave a truncated/partial JSON row, and a resume
    may leave duplicate rows from an abandoned validation.  Checkpoints record
    the committed completed-epoch boundary, so only successfully parsed rows
    with ``epoch < completed_epochs`` are retained.  Deduplication uses
    ``(epoch, step, model)`` (the model tag distinguishes online and EMA);
    the last complete row wins.  The file is replaced atomically.
    """
    path = Path(path)
    if not path.is_file():
        return 0
    completed_epochs = int(completed_epochs)
    if completed_epochs < 0:
        raise ValueError("completed_epochs must be non-negative")
    by_key = {}
    order = []
    for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            epoch = int(record["epoch"])
            step = int(record["step"])
            model_kind = str(record.get("model", "online"))
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            # An interrupted append can leave a partial trailing row.  The
            # checkpoint is authoritative for committed history; monitoring
            # rows that cannot be parsed are discarded on resume.
            continue
        if epoch < 0 or step < 0 or epoch >= completed_epochs:
            continue
        key = (epoch, step, model_kind)
        if key not in by_key:
            order.append(key)
        by_key[key] = record
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for key in order:
            handle.write(json.dumps(by_key[key]) + "\n")
    temporary.replace(path)
    return len(by_key)


def read_checkpoint_elapsed(checkpoint):
    """Return accumulated wall time saved with a checkpoint."""
    value = checkpoint.get("elapsed_seconds", 0.0)
    if isinstance(value, bool):
        raise RuntimeError("invalid elapsed_seconds in checkpoint: boolean")
    try:
        elapsed = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"invalid elapsed_seconds in checkpoint: {error}") from error
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise RuntimeError("invalid elapsed_seconds in checkpoint: negative or non-finite")
    return elapsed


def build_module_config(arm, evidence_weight=None, guide_weight=GUIDE_WEIGHT):
    """Describe the implemented Run6 module wiring for manifests and docs.

    When ``evidence_weight`` is omitted it resolves to ``EVIDENCE_WEIGHT``
    for ``ALL`` and 0.0 for every other arm.  An explicit value is the actual
    active weight for attention arms and is recorded as such (review item 11).
    ``WO_ATTN`` has no evidence path and accepts only zero.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    if not math.isfinite(float(guide_weight)) or float(guide_weight) < 0.0:
        raise ValueError("guide weight must be a finite non-negative number")
    active_guide_weight = (
        0.0 if arm == "WO_ATTN" else float(guide_weight))
    evidence_weight_source = (
        "arm_default" if evidence_weight is None else "explicit")
    if evidence_weight is None:
        requested_evidence_weight = (
            EVIDENCE_WEIGHT if arm == "ALL" else 0.0)
    else:
        requested_evidence_weight = float(evidence_weight)
    if (not math.isfinite(requested_evidence_weight)
            or requested_evidence_weight < 0.0):
        raise ValueError(
            "evidence weight must be a finite non-negative number")
    if arm == "WO_ATTN" and requested_evidence_weight != 0.0:
        raise ValueError("WO_ATTN has no evidence path; evidence_weight must be 0")
    active_evidence_weight = requested_evidence_weight
    segmentation_objective = (
        PLAIN_SEGMENTATION_OBJECTIVE if arm == "WO_ATTN"
        else SEGMENTATION_OBJECTIVE)
    common = dict(
        enabled=True,
        mccd_enabled=True,
        decomposition_s1_s4=(
            "S1/S4 plain projections; S1 M/D local RMSNorm (no radius); "
            "S4 M local and D4 = r * RMSNorm(proj_d(d)) using the combined "
            "energy radius r; S2/S3 grouped MCCD"),
        decomposition_s2_s3=(
            "MCCD grouped 2x32: M=N_m([W_C C; W_R R]); "
            "D_local=[r_d*N_sign(W_d d), r_p*N_mag(W_p p)] with two independent "
            "32-ch RMSNorm groups; each group reuses one 32-ch half of the "
            "64-ch difference RMSNorm gain and multiplies its own radius; "
            "content norm is a single 64-ch RMSNorm"),
        coefficients=(
            "m=(a+b)/2, d=a-b, p=|a|-|b|, "
            "C=sgn(m)relu(|m|-|d|/2), R=m-C"),
        energy=(
            "S=mean_c(a^2+b^2); group radii "
            "r_d=sqrt(2/C)*||d||/sqrt(S+1e-6), "
            "r_p=sqrt(2/C)*||p||/sqrt(S+1e-6) for S2/S3 local difference groups; "
            "shared attention radius "
            "r=sqrt((||d||^2+||p||^2)/(C*(S+1e-6))) for S2/S3/S4; "
            "S4 local D4 uses the same r; S1 attention radius 1.0"),
        difference_propagation=(
            "for S3/S2/S1: T_s = D_s_local + sigmoid(theta_s)*DWConv3x3_s("
            "Up_bilinear(D_{s+1})); D_s = r_s*RMSNorm_s(T_s) for S2/S3 and "
            "D_1 = RMSNorm_1(T_1) (RMSNorm applied before multiplying by r_s); "
            "S4 local only; M local only; gates init 0.25/0.45/0.80; "
            "MCCD-GP always enabled for Run6"),
        decomposition_params=62851,
        propagation_params=dict(gates=3, norms=192, alignment=1728),
        fusion="per-scale Conv2d(128,64,1,bias=False); params=32768",
        decoder=dict(name="DCR", only_decoder=True, deploy_foldable=True),
        segmentation_objective=segmentation_objective,
        evidence_weight=active_evidence_weight,
        requested_evidence_weight=requested_evidence_weight,
        evidence_weight_source=evidence_weight_source,
        guide_weight=active_guide_weight,
    )
    if arm == "WO_ATTN":
        guide_text = (
            "none: no area guide head on WO_ATTN")
        common.update(
            attention=None,
            evidence_objective=None,
            guide_objective=None,
            objective=dict(
                segmentation=(
                    "w1*(0.8*B(z1,Y)+0.2*B(z0,Y))+sum_{s=2..4} w_s*B(z_s,Y), "
                    "where B=BCEWithLogits+1-Dice; no auxiliary fusion path"),
                evidence="none: no attention evidence path",
                guide=guide_text,
            ),
        )
        return common

    specs = {
        "R6_QNORM": (4169, 4104, "GHPA-R6 unit queries with bounded radii",
                     False, False),
        "R6_MATCH": (4177, 4112, "GHPA-R6 + per-scale temperature/bias",
                     True, False),
        "R6_SCALE": (4181, 4116, "GHPA-R6 + per-scale temperature/bias + scale weights",
                     True, True),
        "ALL": (4181, 4116, "GHPA-R6 + scale weights + evidence BCE",
                True, True),
    }
    trainable, deploy, name, match_calibration, scale_weights = specs[arm]
    if active_evidence_weight > 0:
        name = f"{name} (weight {active_evidence_weight:g})"
    if match_calibration:
        matching = (
            "m_g=max(H(Q,K_g),1); h_g^pm=max(H(X,P_g^pm),1); "
            "c_g^pm=log(m_g)+log(h_g^pm); "
            "beta_s=exp(clamp(match_log_scale_s,-ln4,ln4)); "
            "bias_s=2*tanh(match_bias_s/2); init beta=1, bias=0"
        )
    else:
        matching = (
            "m_g=max(H(Q,K_g),1); h_g^pm=max(H(X,P_g^pm),1); "
            "c_g^pm=log(m_g)+log(h_g^pm); fixed beta_s=1, bias_s=0"
        )
    attention_term = (
        "exp(bias_s-beta_s*c_g^pm)" if match_calibration
        else "exp(-c_g^pm)")
    if scale_weights:
        readout = (
            f"a_g^pm={attention_term}; a0=1; "
            "Z=1+sum_g(a_g^+ + a_g^-); e_s=4*sum_g(a_g^+ - a_g^-)/Z; "
            "w_s=softmax(scale_logits_s), init logits=0"
        )
    else:
        readout = (
            f"a_g^pm={attention_term}; a0=1; "
            "Z=1+sum_g(a_g^+ + a_g^-); e_s=4*sum_g(a_g^+ - a_g^-)/Z; "
            "fixed scale weights 1/4"
        )
    attention = dict(
        type="HyperbolicJointAttention",
        name=name,
        channels=64, dim=16, groups=8, scales=4,
        share_projections_across_scales=True, projection_bias=False,
        norms="8x RMSNorm(64) (M and D per scale)",
        prototype_shape=[4, 8, 3, 16],
        prototypes="free 16-dimensional spatial coordinates; directions and radii optimized jointly",
        prototype_init=(
            "Run5-style one-time unit-length initialization after N(0, 1/16); "
            "free coordinates thereafter; no prototype normalization in forward"),
        query=("u_s=rho_M,s*unit(W_M(M_hat)); v_s=rho_D,s*r_s*unit(abs(W_D(D_hat))); "
               "unit(x)=x/sqrt(||x||^2+1e-6); r_s from MCCD radii"),
        query_radius=dict(shape=[4, 2], log_init=0.0, clamp=[-1.5, 1.5],
                          definition="rho=exp(clamp(query_log_radius,-1.5,1.5))"),
        matching=matching,
        match_calibration=match_calibration,
        scale_weights=scale_weights,
        readout=readout,
        evidence_values=dict(positive=4.0, negative=-4.0, neutral=0.0),
        evidence_average=("E=sum_s w_s*Up_bilinear(e_s); "
                          "equal 1/4 weights on R6_QNORM/R6_MATCH"),
        fusion="z=z0+E; no centering, no detach",
        guide_input="abs(norm_d(D))", guide_removed_in_deploy=True,
        parameter_breakdown=dict(norms=512, projections=2048, prototypes=1536,
                                 query_radius=8,
                                 match_calibration=8 if match_calibration else 0,
                                 scale_weights=4 if scale_weights else 0,
                                 guide=65),
        trainable_params=trainable, deploy_params_without_guide=deploy,
        evidence_weight=active_evidence_weight,
        guide_weight=active_guide_weight,
        evidence_objective=(
            EVIDENCE_OBJECTIVE if active_evidence_weight > 0 else None),
    )
    evidence_text = (
        f"{active_evidence_weight:g} * mean_s "
        "BCE(Up_bilinear(evidence_s), Y)"
        if active_evidence_weight > 0
        else "disabled: evidence_weight is 0 (no evidence BCE active)")
    guide_text = (
        f"{active_guide_weight:g} * sum_s BCE(guide_s, avgpool(Y))"
        if active_guide_weight > 0
        else "disabled: guide_weight is 0 (no guide BCE active)")
    common.update(
        attention=attention,
        evidence_objective=(
            EVIDENCE_OBJECTIVE if active_evidence_weight > 0 else None),
        guide_objective=(
            GUIDE_OBJECTIVE if active_guide_weight > 0 else None),
        objective=dict(
            segmentation="w1*(0.8*B(z1,Y)+0.2*B(z0,Y))+sum_{s=2..4} w_s*B(z_s,Y), "
                         "where B=BCEWithLogits+1-Dice",
            guide=guide_text,
            evidence=evidence_text,
        ),
    )
    return common

class BranchTrackedDataset(Dataset):
    """Expose the mutually-exclusive branch tags and crop foreground stats."""

    def __init__(self, file_root, list_path, transform, crop_branch, photo_branch):
        super().__init__(file_root, list_path, transform)
        self.crop_branch = crop_branch
        self.photo_branch = photo_branch

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        return (image, label, self.crop_branch.last_branch,
                self.photo_branch.last_branch,
                float(self.crop_branch.last_before_fg),
                float(self.crop_branch.last_after_fg))


def branch_collate(batch):
    images = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    return (images, labels,
            [item[2] for item in batch], [item[3] for item in batch],
            torch.tensor([item[4] for item in batch], dtype=torch.float32),
            torch.tensor([item[5] for item in batch], dtype=torch.float32))


def make_loader(root, split, batch_size=32, workers=1, seed=2333,
                dataset_name=None, track_branches=False):
    if dataset_name is None:
        dataset_name = resolve_dataset_name(root)
    if dataset_name not in DATA_PROTOCOL:
        raise ValueError(f"unsupported dataset for Run6 loader: {dataset_name!r}")
    operations = [transforms.Scale(256, 256)]
    crop_branch = photo_branch = None
    if split == "train":
        crop_branch = transforms.CropBranch(dataset_name)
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
            str(root), str(Path(root) / "list" / f"{split}.txt"), transform,
            crop_branch, photo_branch)
    else:
        data = Dataset(file_root=str(root),
                       list_path=str(Path(root) / "list" / f"{split}.txt"),
                       transform=transform)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        data, batch_size=batch_size, shuffle=split == "train",
        num_workers=workers, pin_memory=False, drop_last=split == "train",
        generator=generator,
        collate_fn=branch_collate if track_branches else None)


@torch.no_grad()
def evaluate(model, loader, device, operating_point=None, per_image=False,
             loss_weights=None):
    model.eval()
    meter = ConfuseMatrixMeter(n_class=2)
    losses, rows = [], []
    for image, target in loader:
        image, target = image.to(device).float(), target.to(device).float()
        logits, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite evaluation prediction")
        losses.append(float(loss_function(
            logits, target, loss_weights, z0=auxiliary.get("z0"))))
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


@torch.no_grad()
def evaluate_test_once(model, loader, device, loss_weights=None,
                       operating_point=None):
    """Single test pass at the fixed threshold 0.5; no calibration path."""
    model.eval()
    meter = ConfuseMatrixMeter(n_class=2)
    losses, rows = [], []
    for image, target in loader:
        image, target = image.to(device).float(), target.to(device).float()
        logits, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite test prediction")
        losses.append(float(loss_function(
            logits, target, loss_weights, z0=auxiliary.get("z0"))))
        prediction = logits[0] > 0
        meter.update_cm(pr=prediction.long().cpu().numpy(), gt=target.cpu().numpy())
        if operating_point is not None:
            operating_point.update(logits[0].sigmoid().cpu().numpy(), target.cpu().numpy())
        predicted = prediction.cpu().numpy().astype(bool)
        truth = target.cpu().numpy().astype(bool)
        for offset in range(predicted.shape[0]):
            hit, real = predicted[offset, 0], truth[offset, 0]
            rows.append((len(rows), int((hit & real).sum()),
                         int((hit & ~real).sum()), int((~hit & real).sum())))
    loss = sum(losses) / max(len(losses), 1)
    return loss, meter.get_scores(), rows


def parameter_grad_norm(model, prefix):
    """L2 norm of gradients for parameters under ``prefix``."""
    total = 0.0
    for name, parameter in model.named_parameters():
        if name.startswith(prefix) and parameter.grad is not None:
            total += float(parameter.grad.detach().pow(2).sum())
    return math.sqrt(total)


def prototype_geometry(prototypes):
    """Return hyperbolic prototype distances and radial direction cosines."""
    raw = prototypes.detach().float().cpu()
    keys, positive, negative = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]

    def distance(first, second):
        left = lorentz_lift(first)
        right = lorentz_lift(second)
        inner = (left[..., 0] * right[..., 0]
                 - (left[..., 1:] * right[..., 1:]).sum(dim=-1))
        # acosh(1) has infinite derivative; the no-grad diagnostic only needs
        # finite values and the epsilon is negligible for non-degenerate points.
        return torch.acosh(inner.clamp_min(1.0 + 1e-7))

    eps = 1e-12
    positive_norm = positive.norm(dim=-1)
    negative_norm = negative.norm(dim=-1)
    cosine = (positive * negative).sum(dim=-1) / (
        positive_norm * negative_norm + eps)
    return dict(
        metric="geodesic distance on curvature -1 hyperboloid; radial cosine",
        key_positive_distance=distance(keys, positive).tolist(),
        key_negative_distance=distance(keys, negative).tolist(),
        positive_negative_distance=distance(positive, negative).tolist(),
        positive_negative_direction_cosine=cosine.tolist(),
        key_radius=keys.norm(dim=-1).tolist(),
        positive_radius=positive_norm.tolist(),
        negative_radius=negative_norm.tolist(),
    )


def _zero64(device):
    return torch.zeros((), dtype=torch.float64, device=device)


def _new_paired_evidence_accumulator(device):
    names = (
        "images", "pixels", "positive_pixels", "negative_pixels",
        "z0_tp", "z0_fp", "z0_fn", "z0_tn",
        "fused_tp", "fused_fp", "fused_fn", "fused_tn",
        "tp_to_fn", "fn_to_tp", "fp_to_tn", "tn_to_fp",
        "image_sum_z0_tp", "image_sum_z0_fp", "image_sum_z0_fn",
        "image_sum_z0_tn",
        "image_sum_fused_tp", "image_sum_fused_fp", "image_sum_fused_fn",
        "image_sum_fused_tn",
        "image_sum_tp_to_fn", "image_sum_fn_to_tp",
        "image_sum_fp_to_tn", "image_sum_tn_to_fp",
        "sum_z0", "sum_evidence", "sum_abs_evidence",
        "sum_z0_sq", "sum_evidence_sq", "sum_z0_evidence",
        "sum_evidence_positive", "sum_evidence_negative",
    )
    return {name: _zero64(device) for name in names}


def _add_paired_mask(accumulator, name, mask):
    mask_double = mask.double()
    accumulator[name].add_(mask_double.sum())
    image_name = "image_sum_" + name
    if image_name in accumulator:
        accumulator[image_name].add_(
            mask.flatten(1).sum(dim=1).double().sum())


def _accumulate_paired_evidence(accumulator, z0, evidence, target):
    z0 = z0.detach().float()
    evidence = evidence.detach().float()
    target = target.detach().float()
    if z0.shape != evidence.shape or z0.shape != target.shape:
        raise ValueError(
            f"paired evidence shapes differ: z0={tuple(z0.shape)} "
            f"evidence={tuple(evidence.shape)} target={tuple(target.shape)}")
    positive = target > 0.5
    negative = ~positive
    z0_positive = z0 > 0.0
    fused_positive = (z0 + evidence) > 0.0
    checks = {
        "z0_tp": z0_positive & positive,
        "z0_fp": z0_positive & negative,
        "z0_fn": ~z0_positive & positive,
        "z0_tn": ~z0_positive & negative,
        "fused_tp": fused_positive & positive,
        "fused_fp": fused_positive & negative,
        "fused_fn": ~fused_positive & positive,
        "fused_tn": ~fused_positive & negative,
        "tp_to_fn": z0_positive & ~fused_positive & positive,
        "fn_to_tp": ~z0_positive & fused_positive & positive,
        "fp_to_tn": z0_positive & ~fused_positive & negative,
        "tn_to_fp": ~z0_positive & fused_positive & negative,
    }
    for name, mask in checks.items():
        _add_paired_mask(accumulator, name, mask)
    accumulator["images"].add_(z0.shape[0])
    accumulator["pixels"].add_(z0.numel())
    accumulator["positive_pixels"].add_(positive.double().sum())
    accumulator["negative_pixels"].add_(negative.double().sum())
    z0d = z0.double()
    ed = evidence.double()
    positive_d = positive.double()
    negative_d = negative.double()
    accumulator["sum_z0"].add_(z0d.sum())
    accumulator["sum_evidence"].add_(ed.sum())
    accumulator["sum_abs_evidence"].add_(ed.abs().sum())
    accumulator["sum_z0_sq"].add_((z0d * z0d).sum())
    accumulator["sum_evidence_sq"].add_((ed * ed).sum())
    accumulator["sum_z0_evidence"].add_((z0d * ed).sum())
    accumulator["sum_evidence_positive"].add_((ed * positive_d).sum())
    accumulator["sum_evidence_negative"].add_((ed * negative_d).sum())


def _finalize_paired_evidence(accumulator, model_kind):
    values = {name: float(value.item()) for name, value in accumulator.items()}
    images = int(round(values["images"]))
    pixels = int(round(values["pixels"]))
    positive_pixels = int(round(values["positive_pixels"]))
    negative_pixels = int(round(values["negative_pixels"]))

    def pixel_count(name):
        return int(round(values[name]))

    def image_mean(name):
        value = values.get("image_sum_" + name)
        if images == 0 or value is None:
            return None
        return value / images

    def ratio(numerator, denominator):
        if denominator == 0.0:
            return None
        return numerator / denominator

    if pixels:
        mean_z0 = values["sum_z0"] / pixels
        mean_evidence = values["sum_evidence"] / pixels
        var_z0 = max(0.0, values["sum_z0_sq"] / pixels - mean_z0 * mean_z0)
        var_evidence = max(
            0.0, values["sum_evidence_sq"] / pixels
            - mean_evidence * mean_evidence)
        covariance = (
            values["sum_z0_evidence"] / pixels - mean_z0 * mean_evidence)
        std_z0 = math.sqrt(var_z0)
        std_evidence = math.sqrt(var_evidence)
        correlation = (
            ratio(covariance, std_z0 * std_evidence)
            if std_z0 > 0.0 and std_evidence > 0.0 else None)
        std_ratio = ratio(std_evidence, std_z0)
        evidence_positive = (
            ratio(values["sum_evidence_positive"], positive_pixels)
            if positive_pixels else None)
        evidence_negative = (
            ratio(values["sum_evidence_negative"], negative_pixels)
            if negative_pixels else None)
        means = dict(
            z0=mean_z0,
            evidence=mean_evidence,
            evidence_abs=values["sum_abs_evidence"] / pixels,
            z0_std=std_z0,
            evidence_std=std_evidence,
            evidence_to_z0_std_ratio=std_ratio,
            z0_evidence_correlation=correlation,
            evidence_positive=evidence_positive,
            evidence_negative=evidence_negative,
        )
    else:
        means = dict(
            z0=None, evidence=None, evidence_abs=None, z0_std=None,
            evidence_std=None, evidence_to_z0_std_ratio=None,
            z0_evidence_correlation=None, evidence_positive=None,
            evidence_negative=None)

    count_names = ("z0_tp", "z0_fp", "z0_fn", "z0_tn",
                   "fused_tp", "fused_fp", "fused_fn", "fused_tn")
    flip_names = ("tp_to_fn", "fn_to_tp", "fp_to_tn", "tn_to_fp")
    return dict(
        schema="run6_paired_evidence_v1",
        model=model_kind,
        images=images,
        pixels=pixels,
        positive_pixels=positive_pixels,
        negative_pixels=negative_pixels,
        z0_counts={name[3:]: pixel_count(name) for name in count_names[:4]},
        fused_counts={
            name.removeprefix("fused_"): pixel_count(name)
            for name in count_names[4:]},
        flips={name: pixel_count(name) for name in flip_names},
        image_mean_counts={
            **{name[3:] if name.startswith("z0_") else name[6:]:
               image_mean(name) for name in count_names[:4]},
            **{"fused_" + name[6:]: image_mean(name)
               for name in count_names[4:]},
            **{name: image_mean(name) for name in flip_names},
        },
        means=means,
    )


def paired_evidence_statistics(model, loader, device, model_kind,
                               limit_batches=None, collect_attention=False):
    """Paired z0/fused decisions and evidence statistics on the same batches.

    ``limit_batches=1`` evaluates the fixed validation first batch (used for
    online/EMA diagnostics); ``limit_batches=None`` covers the whole loader
    (used once after loading the selected best weights).  Attention diagnostics
    are collected in that same diagnostic forward only when requested.
    """
    attention = getattr(model, "attention", None)
    if attention is None:
        raise ValueError("paired evidence statistics require attention")
    was_training = model.training
    was_collect = bool(attention.collect_diag)
    if collect_attention:
        attention.collect_diag = True
    accumulator = _new_paired_evidence_accumulator(device)
    batches = 0
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                image = batch[0].to(device).float()
                target = batch[1].to(device).float()
                _, auxiliary = model(
                    image[:, :3], image[:, 3:], return_aux=True)
                if "z0" not in auxiliary or "evidence_mean" not in auxiliary:
                    raise RuntimeError(
                        "attention arm did not return z0/evidence_mean")
                _accumulate_paired_evidence(
                    accumulator, auxiliary["z0"],
                    auxiliary["evidence_mean"], target)
                batches += 1
                if limit_batches is not None and batches >= limit_batches:
                    break
        if batches == 0:
            raise ValueError("paired evidence loader returned no batches")
        stats = _finalize_paired_evidence(accumulator, model_kind)
        stats["batches"] = batches
        if collect_attention:
            stats["attention_diagnostics"] = attention.diagnostics()
    finally:
        attention.collect_diag = was_collect
        model.train(was_training)
    return stats


def _square_grad_norm(parameters):
    total = None
    for parameter in parameters:
        if parameter.grad is not None:
            term = parameter.grad.detach().double().pow(2).sum()
            total = term if total is None else total + term
    if total is None:
        if not parameters:
            return None
        return _zero64(parameters[0].device)
    return total.sqrt()


def _gradient_relation(aux_loss, segmentation_loss, parameters):
    grads_aux = torch.autograd.grad(
        aux_loss, parameters, retain_graph=True, allow_unused=True)
    grads_seg = torch.autograd.grad(
        segmentation_loss, parameters, retain_graph=True, allow_unused=True)
    device = parameters[0].device
    sq_aux = _zero64(device)
    sq_seg = _zero64(device)
    dot = _zero64(device)
    for grad_aux, grad_seg in zip(grads_aux, grads_seg):
        if grad_aux is not None:
            aux_d = grad_aux.detach().double()
            sq_aux = sq_aux + (aux_d * aux_d).sum()
            if grad_seg is not None:
                dot = dot + (aux_d * grad_seg.detach().double()).sum()
        if grad_seg is not None:
            seg_d = grad_seg.detach().double()
            sq_seg = sq_seg + (seg_d * seg_d).sum()
    norm_aux = sq_aux.sqrt()
    norm_seg = sq_seg.sqrt()
    ratio = norm_aux / (norm_seg + 1e-12)
    cosine = dot / (norm_aux * norm_seg + 1e-12)
    return ratio.detach(), cosine.detach()


def _new_gradient_accumulator(device):
    return dict(
        sampled_steps=0, first_step=None, last_step=None,
        encoder_norm_sum=_zero64(device),
        attention_norm_sum=_zero64(device),
        attention_to_encoder_sum=_zero64(device),
        probe_steps=0,
        prototype_ratio_sum=_zero64(device),
        prototype_cosine_sum=_zero64(device),
        projection_ratio_sum=_zero64(device),
        projection_cosine_sum=_zero64(device),
    )


def finalize_gradient_state(accumulator, evidence_weight):
    if accumulator is None:
        return {}
    sampled = int(accumulator["sampled_steps"])
    probe = int(accumulator["probe_steps"])

    def mean(sum_key, count):
        if count == 0:
            return None
        return float((accumulator[sum_key] / count).item())

    probe_record = dict(
        enabled=bool(probe > 0),
        source="online_training_loss",
        steps=probe,
        prototypes_aux_to_seg_norm_ratio_mean=mean(
            "prototype_ratio_sum", probe),
        prototypes_grad_cosine_mean=mean(
            "prototype_cosine_sum", probe),
        projections_aux_to_seg_norm_ratio_mean=mean(
            "projection_ratio_sum", probe),
        projections_grad_cosine_mean=mean(
            "projection_cosine_sum", probe),
        evidence_weight=float(evidence_weight),
        note="monitoring only; larger auxiliary gradient magnitude is not "
             "interpreted as a benefit objective",
    )
    return dict(
        source="online_training_loss",
        model="online",
        sampling_interval=int(GRADIENT_SAMPLE_INTERVAL),
        include_final_step=True,
        sampled_steps=sampled,
        first_step=accumulator["first_step"],
        last_step=accumulator["last_step"],
        encoder_grad_norm_mean=mean("encoder_norm_sum", sampled),
        attention_grad_norm_mean=mean("attention_norm_sum", sampled),
        attention_to_encoder_grad_norm_ratio_mean=mean(
            "attention_to_encoder_sum", sampled),
        evidence_aux_probe=probe_record,
    )


def module_diagnostics_record(model, arm, uses_attention, epoch, step,
                              loss_values, gradient_state, fixed_batch,
                              device, model_kind):
    """Run6 monitoring record; fixed first val batch and one model only."""
    image = fixed_batch[0]
    record = dict(
        schema="run6_module_diagnostics_v2",
        epoch=int(epoch), step=int(step), arm=arm, model=model_kind,
        fixed_batch=dict(
            source="val_loader_first_batch", images=int(image.shape[0]),
            recorded_model=model_kind),
        loss=dict(source="online_training_epoch_mean",
                  total=float(loss_values["total"]),
                  segmentation=float(loss_values["segmentation"]),
                  guide=float(loss_values["guide"]),
                  evidence=float(loss_values["evidence"])),
        gradient=dict(gradient_state),
    )
    if not uses_attention:
        return record
    attention = model.attention
    with torch.no_grad():
        log_radius = attention.query_log_radius.detach().float().cpu()
        radius = torch.exp(torch.clamp(log_radius, -1.5, 1.5))
        record.update(
            query_log_radius=log_radius.tolist(),
            query_radius=radius.tolist(),
            beta=attention._betas().detach().float().cpu().tolist(),
            bias=attention._biases().detach().float().cpu().tolist(),
            evidence_weights=(
                attention.evidence_weights().detach().float().cpu().tolist()),
        )
    paired = paired_evidence_statistics(
        model, [fixed_batch], device, model_kind,
        limit_batches=1, collect_attention=True)
    record["attention"] = paired.pop("attention_diagnostics")
    paired["scope"] = "fixed_val_batch"
    record["paired_evidence"] = paired
    record["prototype_geometry"] = prototype_geometry(attention.prototypes)
    return record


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
    parser.add_argument("--encoder-lr-mult", type=float, default=None,
                        help="defaults to dataset recipe: SYSU 0.25, LEVIR 1.0")
    parser.add_argument("--seed", type=int, default=2333)
    parser.add_argument("--attention-seed", type=int, default=2333)
    parser.add_argument("--guide-weight", type=float, default=GUIDE_WEIGHT)
    parser.add_argument("--evidence-weight", type=float, default=None,
                        help="training-only BCE weight on raw evidence maps "
                             "(default 0.1 for ALL, 0 otherwise; explicit "
                             "override for attention arms; WO_ATTN requires 0)")
    parser.add_argument("--deep-supervision-weights", type=float, nargs=4,
                        default=None,
                        help="z1/z2/z3/z4 weights; default per dataset recipe")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--use-ema", dest="use_ema", action="store_true",
                       default=None, help="enable EMA (default: enabled)")
    group.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    parser.set_defaults(use_ema=None)
    parser.add_argument("--ema-decay", type=float, default=EMA_DECAY)
    parser.add_argument("--selection-split", choices=("test", "val"), default="val")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    dataset_name = resolve_dataset_name(args.dataset_root)
    dataset_config = DATA_PROTOCOL[dataset_name]
    if not math.isfinite(args.guide_weight) or args.guide_weight < 0:
        raise SystemExit("guide weight must be a finite non-negative number")
    if args.evidence_weight is not None:
        requested_evidence_weight = float(args.evidence_weight)
        if (not math.isfinite(requested_evidence_weight)
                or requested_evidence_weight < 0.0):
            raise SystemExit(
                "evidence weight must be a finite non-negative number")
    else:
        requested_evidence_weight = None
    encoder_lr_mult = (ENCODER_LR_MULT[dataset_name]
                       if args.encoder_lr_mult is None
                       else float(args.encoder_lr_mult))
    if encoder_lr_mult <= 0:
        raise SystemExit("encoder learning-rate multiplier must be positive")
    ds_weights = (list(DEEP_SUPERVISION_WEIGHTS[dataset_name])
                  if args.deep_supervision_weights is None
                  else [float(value) for value in args.deep_supervision_weights])
    if len(ds_weights) != 4 or any(value < 0 for value in ds_weights):
        raise SystemExit("deep-supervision weights must be four non-negative numbers")
    if abs(sum(ds_weights) - 4.0) > 1e-9:
        raise SystemExit("deep-supervision weights must sum to 4.0")
    use_ema = True if args.use_ema is None else bool(args.use_ema)
    ema_decay = float(args.ema_decay)
    if not (0.0 < ema_decay < 1.0):
        raise SystemExit("EMA decay must be in (0, 1)")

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

    train_loader = make_loader(
        args.dataset_root, "train", args.batch_size, args.num_workers,
        args.seed, dataset_name=dataset_name, track_branches=True)
    val_loader = make_loader(
        args.dataset_root, "val", args.batch_size, args.num_workers,
        args.seed + 1, dataset_name=dataset_name)
    test_loader = make_loader(
        args.dataset_root, "test", args.batch_size, args.num_workers,
        args.seed + 2, dataset_name=dataset_name)
    select_loader = test_loader if args.selection_split == "test" else val_loader
    epochs = math.ceil(args.max_steps / len(train_loader))
    actual_steps = epochs * len(train_loader)
    augmentation_path = args.output_dir / "augmentation_report.json"
    module_diagnostics_path = args.output_dir / "module_diagnostics.jsonl"
    augmentation_counts = empty_augmentation_counts()
    augmentation_report = None

    arm = args.arm
    uses_attention = arm != "WO_ATTN"
    uses_joint = uses_attention
    active_guide_weight = args.guide_weight if uses_attention else 0.0
    selection_note = (
        "val-selected; test set is independent"
        if args.selection_split == "val" else
        "test participates in model selection; test metrics are NOT an "
        "independent test")
    try:
        module_config = build_module_config(
            arm, requested_evidence_weight, guide_weight=args.guide_weight)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    active_evidence_weight = float(module_config["evidence_weight"])
    evidence_weight_source = module_config["evidence_weight_source"]
    segmentation_objective = (
        PLAIN_SEGMENTATION_OBJECTIVE if arm == "WO_ATTN"
        else SEGMENTATION_OBJECTIVE)
    ds_keys = (MAIN_DS_WEIGHT_KEYS_FUSED if uses_attention
               else MAIN_DS_WEIGHT_KEYS_PLAIN)
    supervision_split = (
        dict(fused_primary=float(FUSED_PRIMARY_FRACTION * ds_weights[0]),
             raw_z0=float(RAW_PRIMARY_FRACTION * ds_weights[0]),
             z2=float(ds_weights[1]), z3=float(ds_weights[2]),
             z4=float(ds_weights[3]))
        if uses_attention else
        dict(primary=float(ds_weights[0]), z2=float(ds_weights[1]),
             z3=float(ds_weights[2]), z4=float(ds_weights[3])))

    model = CASANet(
        args.pretrained, arm=arm, attention_seed=args.attention_seed,
    ).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    optimizer = make_optimizer(model, encoder_lr_mult=encoder_lr_mult)
    config = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        seed=args.seed, attention_seed=args.attention_seed,
        max_steps_requested=args.max_steps, batch_size=args.batch_size,
        num_workers=args.num_workers,
        encoder_lr_mult=encoder_lr_mult,
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        guide_weight=active_guide_weight,
        requested_guide_weight=args.guide_weight,
        active_guide_weight=active_guide_weight,
        evidence_weight=active_evidence_weight,
        requested_evidence_weight=requested_evidence_weight,
        evidence_weight_source=evidence_weight_source,
        active_evidence_weight=active_evidence_weight,
        segmentation_objective=segmentation_objective,
        deep_supervision_weights=list(ds_weights),
        supervision_split=supervision_split,
        use_ema=use_ema, ema_decay=ema_decay,
        dataset=str(args.dataset_root), pretrained=args.pretrained,
    )
    ema_manifest = (
        dict(enabled=True, decay=ema_decay, start_step=EMA_START_STEP,
             applied_to="all floating parameters and buffers; integer buffers copy",
             selection=(
                 f"compare online and EMA each epoch on "
                 f"{args.selection_split} F1@0.5; retain each track's best "
                 f"epoch and {args.selection_split} F1; "
                 "ties prefer online, then later same-kind epoch"),
             selection_note=selection_note,
             selection_split=args.selection_split)
        if use_ema else dict(enabled=False, selection="online only"))
    manifest = dict(
        config=config, actual_steps=actual_steps, epochs=epochs,
        train_batches=len(train_loader), batch_size=args.batch_size,
        dataset_name=dataset_name,
        lr=BASE_LR, encoder_lr=BASE_LR * encoder_lr_mult,
        encoder_lr_mult=encoder_lr_mult,
        optimizer="AdamW(beta1=0.9,beta2=0.99,eps=1e-8)",
        weight_decay=dict(encoder=0.01, body=0.01,
                          attention_projection=0.01,
                          attention_non_projection=0.0),
        optimizer_groups=[dict(name=g["group_name"], lr_scale=g["lr_scale"],
                               weight_decay=g["weight_decay"],
                               params=len(g["params"]))
                          for g in optimizer.param_groups],
        selection=(
            f"best {args.selection_split} F1 at threshold 0.5 each epoch; "
            f"retain per-track best online/EMA epoch and {args.selection_split} F1; "
            "ties prefer online over EMA, then later same-kind epoch"),
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        independent_test=args.selection_split == "val",
        evaluation_starts_at_epoch=0, evaluation_split=args.selection_split,
        test_primary_threshold=0.5,
        validation_threshold_grid=dict(THRESHOLD_GRID),
        preprocessing=dataset_config, label_threshold=128, deep_supervision=4,
        deep_supervision_weights=list(ds_weights),
        deep_supervision_keys=list(ds_keys),
        supervision_split=supervision_split,
        deep_supervision_objective=segmentation_objective,
        guide_objective=module_config["guide_objective"],
        guide_weight=active_guide_weight,
        evidence_objective=(EVIDENCE_OBJECTIVE
                            if active_evidence_weight > 0 else None),
        evidence_weight=active_evidence_weight,
        loss=dict(segmentation=segmentation_objective,
                  guide_weight=active_guide_weight,
                  evidence_weight=active_evidence_weight,
                  evidence_objective=(EVIDENCE_OBJECTIVE
                                      if active_evidence_weight > 0 else None)),
        ema=ema_manifest,
        calibration="removed in Run6: no external evidence coefficient or "
                    "evidence-dependent test path",
        module_config=module_config,
        deploy_policy=DEPLOY_POLICY, deploy_tolerance=2e-4,
        source_files=source_files(), dataset=str(args.dataset_root),
        pretrained=args.pretrained,
    )

    ema = None
    start_epoch, step, best_f1, best_epoch, best_weights = 0, 0, -1.0, -1, None
    best_kind = None
    track_bests = {}
    previous_elapsed = 0.0
    last_epoch_val_f1 = {"online": None, "ema": None}
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["manifest"].get("config") != config:
            raise RuntimeError("checkpoint training configuration differs")
        manifest = checkpoint["manifest"]
        augmentation_counts = restore_resume_augmentation_counts(
            checkpoint, augmentation_path, dataset_name)
        previous_elapsed = read_checkpoint_elapsed(checkpoint)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if use_ema:
            ema_state = checkpoint.get("ema")
            if ema_state is None and int(checkpoint.get("step", 0)) >= EMA_START_STEP:
                raise RuntimeError("EMA state is missing from the checkpoint")
            if ema_state is not None:
                ema = ModelEMA(model, ema_decay)
                ema.load_state_dict(ema_state)
        restore_rng_state(checkpoint.get("rng_state"))
        if checkpoint.get("loader_rng_state") is not None:
            train_loader.generator.set_state(checkpoint["loader_rng_state"])
        start_epoch = checkpoint["epoch"]
        step = checkpoint["step"]
        best_f1 = checkpoint["best_f1"]
        best_epoch = checkpoint["best_epoch"]
        best_kind = checkpoint.get("best_kind")
        best_weights = checkpoint["best_weights"]
        track_bests = restore_track_bests(
            checkpoint.get("track_bests"), best_kind, best_epoch, best_f1)
        last_epoch_val_f1 = restore_last_epoch_val_f1(
            checkpoint.get("last_epoch_val_f1"))
        kept_diagnostics = reconcile_module_diagnostics(
            module_diagnostics_path, start_epoch)
        print(f"[RESUME] epoch={start_epoch} step={step} best_f1={best_f1:.6f} "
              f"track_bests={json.dumps(track_bests)} "
              f"diagnostics_rows={kept_diagnostics}", flush=True)
    else:
        if module_diagnostics_path.exists():
            module_diagnostics_path.unlink()
        arch = dict(
            arch="CASA-DualStream", protocol=PROTOCOL,
            dataset_name=dataset_name, arm=arm,
            use_mccd=True, use_attention=uses_attention,
            use_joint_attention=uses_joint,
            decoder="dcr", dim=64, propagation="MCCD-GP-R4",
            attention=("GHPA-R6" if uses_attention else None),
            attention_arm=arm if uses_attention else None,
            attention_seed=args.attention_seed,
            selection_split=args.selection_split,
            deep_supervision_weights=list(ds_weights),
            supervision_split=supervision_split,
            guide_weight=active_guide_weight,
            evidence_weight=active_evidence_weight,
            requested_evidence_weight=requested_evidence_weight,
            evidence_weight_source=evidence_weight_source,
            segmentation_objective=segmentation_objective,
            evidence_objective=(EVIDENCE_OBJECTIVE
                                if active_evidence_weight > 0 else None),
            use_ema=use_ema, ema_decay=ema_decay if use_ema else None,
        )
        for parent in (args.output_dir, args.checkpoint_dir):
            (parent / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8")
            (parent / "arch.json").write_text(
                json.dumps(arch, indent=2), encoding="utf-8")

    evaluation_manifest = dict(
        protocol=PROTOCOL, dataset_name=dataset_name,
        deploy_verification=DEPLOY_POLICY, tolerance=2e-4,
        source_files=manifest["source_files"],
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        independent_test=args.selection_split == "val",
        test_primary_threshold=0.5,
        evidence_weight=active_evidence_weight,
        requested_evidence_weight=requested_evidence_weight,
        evidence_weight_source=evidence_weight_source,
        segmentation_objective=segmentation_objective,
        evidence_objective=(EVIDENCE_OBJECTIVE
                            if active_evidence_weight > 0 else None),
        deep_supervision_weights=list(ds_weights),
        deep_supervision_keys=list(ds_keys),
        supervision_split=supervision_split,
        guide_weight=active_guide_weight,
        validation_threshold_grid=dict(THRESHOLD_GRID),
        ema=manifest["ema"],
        test_backend="training settings restored after fold verification; "
                     "no calibration or evidence-dependent path")
    write_evaluation_manifest(
        args.output_dir / "evaluation_manifest.json", evaluation_manifest)
    print(f"[PROTOCOL-VERSION] {PROTOCOL}", flush=True)
    print(f"[DATASET] {dataset_name}", flush=True)
    print(f"[AUGMENTATION-CONFIG] {json.dumps(dataset_config)}", flush=True)
    print(f"[GUIDE-OBJECTIVE] {module_config['guide_objective'] or 'none'}", flush=True)
    print(f"[SEGMENTATION-OBJECTIVE] {segmentation_objective}", flush=True)
    print(f"[SUPERVISION-SPLIT] {json.dumps(supervision_split)}", flush=True)
    print(f"[DEEP-SUPERVISION-WEIGHTS] {list(ds_weights)}", flush=True)
    print(f"[GUIDE-WEIGHT] {active_guide_weight}", flush=True)
    print(f"[EVIDENCE-OBJECTIVE] "
          f"{EVIDENCE_OBJECTIVE if active_evidence_weight > 0 else 'none'}",
          flush=True)
    print(f"[EVIDENCE-WEIGHT] {active_evidence_weight}", flush=True)
    print(f"[EMA] enabled={use_ema} decay={ema_decay} start_step={EMA_START_STEP}", flush=True)
    print(f"[CONFIG] {json.dumps(manifest)}", flush=True)
    print(f"[TOTAL-PARAMS] {params:.6f} M", flush=True)
    print(f"[MAX-STEPS] requested={args.max_steps} actual={actual_steps} "
          f"epochs={epochs} train_batches={len(train_loader)}", flush=True)
    started = time.time()
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    encoder_parameters = [
        parameter for name, parameter in model.named_parameters()
        if name.startswith("encoder.")]
    attention_parameters = [
        parameter for name, parameter in model.named_parameters()
        if name.startswith("attention.")]
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = _zero64(device)
        segmentation_sum = _zero64(device)
        guide_sum = _zero64(device)
        evidence_sum = _zero64(device)
        tick = time.time()
        gradient_accumulator = (
            _new_gradient_accumulator(device) if uses_attention else None)
        for (image, target, crop_tags, photo_tags,
             crop_before, crop_after) in train_loader:
            augmentation_counts["samples"] += len(crop_tags)
            augmentation_counts["crop"].update(crop_tags)
            augmentation_counts["photo"].update(photo_tags)
            for tag, before, after in zip(
                    crop_tags, crop_before.tolist(), crop_after.tolist()):
                augmentation_counts["crop_before_sum"] += float(before)
                augmentation_counts["crop_after_sum"] += float(after)
                augmentation_counts["crop_before_by_branch"][tag] += float(before)
                augmentation_counts["crop_after_by_branch"][tag] += float(after)
            image, target = image.to(device).float(), target.to(device).float()
            lr = learning_rate(BASE_LR, step, actual_steps)
            update_learning_rate(optimizer, lr)
            optimizer.zero_grad(set_to_none=True)
            outputs, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
            loss, segmentation_loss, guide_loss_value, evidence_loss_value = training_losses(
                outputs, auxiliary, target, ds_weights,
                guide_weight=active_guide_weight,
                evidence_weight=active_evidence_weight)
            next_step = step + 1
            sample_now = (
                next_step % GRADIENT_SAMPLE_INTERVAL == 0
                or next_step == actual_steps)
            probe_relations = None
            if sample_now:
                finite = all(
                    bool(torch.isfinite(x.detach()).all()) for x in outputs)
                finite = finite and all(
                    bool(torch.isfinite(x.detach()).all())
                    for x in (loss, segmentation_loss,
                              guide_loss_value, evidence_loss_value))
                if not finite:
                    raise FloatingPointError(
                        f"non-finite prediction or loss at step {next_step}")
                if uses_attention and active_evidence_weight > 0:
                    weighted_evidence = (
                        float(active_evidence_weight) * evidence_loss_value)
                    proto_ratio, proto_cosine = _gradient_relation(
                        weighted_evidence, segmentation_loss,
                        [model.attention.prototypes])
                    proj_ratio, proj_cosine = _gradient_relation(
                        weighted_evidence, segmentation_loss,
                        [model.attention.proj_m.weight,
                         model.attention.proj_d.weight])
                    probe_relations = dict(
                        proto_ratio=proto_ratio, proto_cosine=proto_cosine,
                        proj_ratio=proj_ratio, proj_cosine=proj_cosine)
            loss.backward()
            if uses_attention and sample_now and gradient_accumulator is not None:
                encoder_norm = _square_grad_norm(encoder_parameters)
                attention_norm = _square_grad_norm(attention_parameters)
                if encoder_norm is not None and attention_norm is not None:
                    gradient_accumulator["sampled_steps"] += 1
                    if gradient_accumulator["first_step"] is None:
                        gradient_accumulator["first_step"] = next_step
                    gradient_accumulator["last_step"] = next_step
                    gradient_accumulator["encoder_norm_sum"].add_(encoder_norm)
                    gradient_accumulator["attention_norm_sum"].add_(
                        attention_norm)
                    gradient_accumulator["attention_to_encoder_sum"].add_(
                        attention_norm / (encoder_norm + 1e-12))
                    if probe_relations is not None:
                        gradient_accumulator["probe_steps"] += 1
                        gradient_accumulator["prototype_ratio_sum"].add_(
                            probe_relations["proto_ratio"])
                        gradient_accumulator["prototype_cosine_sum"].add_(
                            probe_relations["proto_cosine"])
                        gradient_accumulator["projection_ratio_sum"].add_(
                            probe_relations["proj_ratio"])
                        gradient_accumulator["projection_cosine_sum"].add_(
                            probe_relations["proj_cosine"])
            optimizer.step()
            step = next_step
            if use_ema:
                if step == EMA_START_STEP:
                    ema = ModelEMA(model, ema_decay)
                elif step > EMA_START_STEP:
                    ema.update(model)
            epoch_loss.add_(loss.detach().double())
            segmentation_sum.add_(segmentation_loss.detach().double())
            guide_sum.add_(guide_loss_value.detach().double())
            evidence_sum.add_(evidence_loss_value.detach().double())
            if step % 100 == 0:
                print(f"[TRAIN] step={step}/{actual_steps} loss={float(loss.detach()):.5f} "
                      f"seg={float(segmentation_loss.detach()):.5f} "
                      f"guide={float(guide_loss_value.detach()):.5f} "
                      f"ev={float(evidence_loss_value.detach()):.5f} "
                      f"lr={lr:.8f} encoder_lr={lr * encoder_lr_mult:.8f}", flush=True)
        batches = len(train_loader)
        epoch_loss_value = float((epoch_loss / batches).item())
        segmentation_epoch = float((segmentation_sum / batches).item())
        guide_epoch = float((guide_sum / batches).item())
        evidence_epoch = float((evidence_sum / batches).item())
        if not all(math.isfinite(value) for value in (
                epoch_loss_value, segmentation_epoch, guide_epoch,
                evidence_epoch)):
            raise FloatingPointError(f"non-finite epoch loss at epoch {epoch}")
        loss_values = dict(
            total=epoch_loss_value, segmentation=segmentation_epoch,
            guide=guide_epoch, evidence=evidence_epoch)
        print(f"[TRAIN-EPOCH] epoch={epoch} loss={epoch_loss_value:.6f} "
              f"segmentation={segmentation_epoch:.6f} "
              f"guide={guide_epoch:.6f} "
              f"evidence={evidence_epoch:.6f} "
              f"lr={lr:.8f} encoder_lr={lr * encoder_lr_mult:.8f}", flush=True)
        gradient_state = (
            finalize_gradient_state(
                gradient_accumulator, active_evidence_weight)
            if uses_attention else {})
        eval_loss, score, _ = evaluate(
            model, select_loader, device, loss_weights=ds_weights)
        last_epoch_val_f1 = {"online": float(score["F1"]), "ema": None}
        print(f"Epoch {epoch}/{epochs} | Loss={eval_loss:.6f} | "
              f"Recall={score['recall']:.6f} | Precision={score['precision']:.6f} | "
              f"OA={score['OA']:.6f} | F1={score['F1']:.6f} | IoU={score['IoU']:.6f} | "
              f"Kappa={score['Kappa']:.6f} | t={time.time() - tick:.1f}s", flush=True)
        candidates = [("online", score)]
        if ema is not None:
            ema_loss, ema_score, _ = evaluate(
                ema.module, select_loader, device, loss_weights=ds_weights)
            print(f"[EMA-EVAL] Epoch {epoch}/{epochs} | Loss={ema_loss:.6f} | "
                  f"Recall={ema_score['recall']:.6f} | "
                  f"Precision={ema_score['precision']:.6f} | "
                  f"OA={ema_score['OA']:.6f} | F1={ema_score['F1']:.6f} | "
                  f"IoU={ema_score['IoU']:.6f} | "
                  f"Kappa={ema_score['Kappa']:.6f}", flush=True)
            candidates.append(("ema", ema_score))
            last_epoch_val_f1["ema"] = float(ema_score["F1"])
        best_updated = False
        for kind, candidate_score in candidates:
            candidate_f1 = float(candidate_score["F1"])
            update_track_best(track_bests, kind, epoch, candidate_f1)
            if is_better_candidate(candidate_f1, kind, best_f1, best_kind):
                best_f1 = candidate_f1
                best_epoch = epoch
                best_kind = kind
                source_model = ema.module if kind == "ema" else model
                best_weights = _state_copy(source_model)
                best_updated = True
        print(f"[SELECTION] epoch={epoch} online_f1={score['F1']:.6f} "
              f"ema_f1={(candidates[1][1]['F1'] if len(candidates) > 1 else None)} "
              f"best_kind={best_kind} best_f1={best_f1:.6f} "
              f"updated={best_updated} "
              f"track_bests={json.dumps(track_bests)}", flush=True)
        fixed_batch = next(iter(val_loader))
        diagnostic_records = [module_diagnostics_record(
            model, arm, uses_attention, epoch, step, loss_values,
            gradient_state, fixed_batch, device, "online")]
        if ema is not None:
            diagnostic_records.append(module_diagnostics_record(
                ema.module, arm, uses_attention, epoch, step, loss_values,
                gradient_state, fixed_batch, device, "ema"))
        with module_diagnostics_path.open("a", encoding="utf-8") as handle:
            for record in diagnostic_records:
                handle.write(json.dumps(record) + "\n")
        save_checkpoint(dict(
            epoch=epoch + 1, step=step, model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            ema=ema.state_dict() if ema is not None else None,
            best_f1=best_f1, best_epoch=best_epoch, best_kind=best_kind,
            best_weights=best_weights, track_bests=copy.deepcopy(track_bests),
            last_epoch_val_f1=dict(last_epoch_val_f1),
            manifest=manifest,
            rng_state=rng_state(),
            loader_rng_state=train_loader.generator.get_state(),
            augmentation_counts=serialize_augmentation_counts(augmentation_counts),
            elapsed_seconds=previous_elapsed + time.time() - started,
        ), checkpoint_path)
        if best_updated:
            save_checkpoint(best_weights, args.checkpoint_dir / "best_model.pth")
        augmentation_report = write_augmentation_report(
            augmentation_path, augmentation_counts,
            augmentation_counts["samples"], dataset_name)
        print("[AUG-BRANCH] epoch={} scope={} samples={} crop={} crop_ratios={} "
              "photo={} photo_ratios={} fg={}".format(
                  epoch, augmentation_report["scope"],
                  augmentation_report["counted_samples"],
                  augmentation_report["crop_counts"],
                  augmentation_report["crop_ratios"],
                  augmentation_report["photo_counts"],
                  augmentation_report["photo_ratios"],
                  augmentation_report["crop_foreground"]),
            flush=True)

    if best_weights is None:
        best_weights = _state_copy(model)
        best_epoch = epochs - 1
        best_kind = "online"
    if augmentation_report is None:
        augmentation_report = write_augmentation_report(
            augmentation_path, augmentation_counts,
            augmentation_counts["samples"], dataset_name)
    model.load_state_dict(best_weights)
    _, selected_val_score, _ = evaluate(
        model, val_loader, device, loss_weights=ds_weights)
    image, _ = next(iter(val_loader))
    image = image[:1].to(device).float()
    deploy, deployment = verify_deployment(model, image)
    difference, disagreement = deployment["max_diff"], deployment["binary_disagreement"]
    (args.output_dir / "deploy_check.json").write_text(
        json.dumps(deployment, indent=2), encoding="utf-8")
    selected_val_f1 = float(selected_val_score["F1"])
    selected_evidence = None
    if uses_attention:
        selected_evidence = paired_evidence_statistics(
            model, val_loader, device, best_kind)
        selected_evidence["scope"] = (
            f"full_{args.selection_split}_loaded_best_weights")
    operating_point = ThresholdCounts()
    deploy_val_loss, deploy_val_score, _ = evaluate(
        deploy, val_loader, device, operating_point=operating_point,
        loss_weights=ds_weights)
    validation_curve = operating_point.summary()
    test_loss, score, per_image_rows = evaluate_test_once(
        deploy, test_loader, device, loss_weights=ds_weights)
    table = per_image_cm_array(per_image_rows)
    list_path = Path(args.dataset_root) / "list" / "test.txt"
    list_lines = (list_path.read_text(encoding="utf-8").splitlines()
                  if list_path.is_file() else [])
    if len(list_lines) != len(table):
        raise RuntimeError(
            f"per-image row count {len(table)} != test list entries {len(list_lines)}")
    save_payload = save_per_image_cm(
        args.output_dir, table, args.dataset_root, split="test",
        batch_size=args.batch_size, threshold=0.5, seed=args.seed,
        arm=arm, selection_split=args.selection_split,
        evidence_weight=active_evidence_weight)
    per_image_summary = per_image_cm_summary(table)
    for metric, key in (("precision", "precision"), ("recall", "recall"),
                        ("F1", "f1")):
        if abs(float(score[metric]) - per_image_summary[key]) > 2e-6:
            raise RuntimeError(
                f"per-image summary {key}={per_image_summary[key]} "
                f"does not match metric {metric}={score[metric]}")
    print(f"[PER-IMAGE-CM] {len(table)} images -> per_image_cm.npz "
          f"(list {len(list_lines)} entries, summary={json.dumps(per_image_summary)})",
          flush=True)
    (args.output_dir / "operating_point.json").write_text(json.dumps(dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        test_primary_threshold=0.5,
        evidence_weight=active_evidence_weight,
        best_epoch=best_epoch, best_selection_source=best_kind,
        best_selection_f1=best_f1, track_bests=copy.deepcopy(track_bests),
        selected_selection_f1=selected_val_f1,
        selected_val_f1=selected_val_f1,
        last_epoch_val_f1=dict(last_epoch_val_f1),
        selected_evidence=selected_evidence,
        validation=validation_curve,
        validation_loss=deploy_val_loss, validation_metrics=deploy_val_score,
        test=dict(threshold=0.5, loss=test_loss, metrics=score),
    ), indent=2), encoding="utf-8")
    evaluation_manifest.update(dict(
        best_selection_source=best_kind, best_epoch=best_epoch,
        best_selection_f1=best_f1, track_bests=copy.deepcopy(track_bests),
        model_selection_note=selection_note,
        selected_selection_f1=selected_val_f1,
        selected_val_f1=selected_val_f1,
        last_epoch_val_f1=dict(last_epoch_val_f1),
        selected_evidence=selected_evidence,
        evidence_weight=active_evidence_weight,
        validation_workpoint=dict(best=validation_curve["best"],
                                  default=validation_curve["default"],
                                  points=len(validation_curve["curve"])),
    ))
    write_evaluation_manifest(
        args.output_dir / "evaluation_manifest.json", evaluation_manifest)
    deploy_params = sum(p.numel() for p in deploy.parameters()) / 1e6
    elapsed_seconds = previous_elapsed + time.time() - started
    result = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        mccd=True, attention=uses_attention, joint_attention=uses_joint,
        dualstream=True, decoder="dcr",
        module="dualstream", guide_weight=active_guide_weight,
        evidence_weight=active_evidence_weight,
        evidence_objective=(EVIDENCE_OBJECTIVE
                            if active_evidence_weight > 0 else None),
        deep_supervision_weights=list(ds_weights),
        deep_supervision_keys=list(ds_keys),
        supervision_split=supervision_split,
        best_selection_source=best_kind, best_epoch=best_epoch,
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        independent_test=args.selection_split == "val",
        best_selection_f1=best_f1, track_bests=copy.deepcopy(track_bests),
        selected_selection_f1=selected_val_f1,
        selected_val_f1=selected_val_f1,
        last_epoch_val_f1=dict(last_epoch_val_f1),
        selected_evidence=selected_evidence,
        test_primary_threshold=0.5,
        metrics=score, optimizer_steps=step, test_loss=test_loss,
        total_params_m=params, deploy_params_m=deploy_params,
        elapsed_seconds=elapsed_seconds,
        deploy_verification=DEPLOY_POLICY, deploy_max_diff=difference,
        deploy_binary_disagreement=disagreement,
        validation_workpoint=dict(
            best=validation_curve["best"],
            default=validation_curve["default"],
            points=len(validation_curve["curve"]),
            grid=dict(THRESHOLD_GRID)),
        ema=manifest["ema"], augmentation=augmentation_report,
    )
    (args.output_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0
    print(f"[VAL-WORKPOINT] default={json.dumps(validation_curve['default'])} "
          f"best={json.dumps(validation_curve['best'])}", flush=True)
    print("=== TEST RESULTS ===", flush=True)
    print(f"[MODE] casa_dualstream_run6_{arm}", flush=True)
    print(f"[DATASET] {dataset_name}", flush=True)
    print(f"[TOTAL-PARAMS] {deploy_params:.6f} M", flush=True)
    print(f"[TRAINABLE-PARAMS] {params:.6f} M", flush=True)
    print(f"Recall={score['recall']:.6f} | Precision={score['precision']:.6f} | "
          f"OA={score['OA']:.6f} | F1={score['F1']:.6f} | IoU={score['IoU']:.6f} | "
          f"Kappa={score['Kappa']:.6f}", flush=True)
    print(f"[SELECTION-SOURCE] {best_kind}", flush=True)
    print(f"[BEST-EPOCH] {best_epoch}", flush=True)
    print(f"[EVIDENCE-WEIGHT] {active_evidence_weight}", flush=True)
    print(f"[EVIDENCE-OBJECTIVE] "
          f"{EVIDENCE_OBJECTIVE if active_evidence_weight > 0 else 'none'}",
          flush=True)
    print(f"[DEPLOY-CHECK] maxdiff={difference:.3e} "
          f"binary_disagreement={disagreement}", flush=True)
    print(f"[TIME-SCOPE] complete_run", flush=True)
    print(f"[TIME] {elapsed_seconds:.1f}s [PEAK-MEMORY] {peak_memory:.0f} MiB", flush=True)
    print("=== END TEST RESULTS ===", flush=True)


if __name__ == "__main__":
    main()
