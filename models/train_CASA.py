"""Training script for CASA-DualStream Run7.

Model arms (``--arm``):
  B : Run3 WO_ATTN-style backbone (four-scale MCCD-GP, fusion, DCR).
  L : adds two symmetric local temporal interaction blocks (S2 and S3).
  E : adds compressed-KV Euclidean retrieval inside those blocks.
  H : same E parameters, with Lorentz parallel transport (curvature -1).

``--rank-weight`` enables the same-image hard-grid ranking objective R.  It is
an independent loss switch, not a separate model arm.  Selection is on the full
validation split at the fixed threshold 0.5 (online and EMA tracked per epoch).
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

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from dataset.dataset import Dataset
from dataset import casa_transforms as transforms
from model.casa_net import ARM_INTERACTION_MODE, ARMS, CASANet
from model.metric_tool import ConfuseMatrixMeter

PROTOCOL = "casa_dualstream_run7_v1"
SEGMENTATION_OBJECTIVE = "four_scale_bce_dice_weighted"
RANK_OBJECTIVE = "same_image_hard_grid_softplus"
LOSS_OBJECTIVE = "four_scale_bce_dice_optional_rank"
RANK_WEIGHT = 0.05
GRADIENT_SAMPLE_INTERVAL = 100
DEPLOY_POLICY = "strict_fp32_fold_v1"
BASE_LR = 5e-4
EMA_DECAY = 0.997
EMA_START_STEP = 200
SELECTION_TRACKS = ("online", "ema")
MEAN = [0.485, 0.456, 0.406] * 2
STD = [0.229, 0.224, 0.225] * 2

IMAGE_PROTOCOL = dict(
    color_order="RGB", input_size=[256, 256], image_interpolation="bilinear",
    mask_interpolation="nearest", normalization_mean=MEAN[:3],
    normalization_std=STD[:3], label_threshold=128,
)
DATA_PROTOCOL = {
    name: dict(copy.deepcopy(IMAGE_PROTOCOL),
               **transforms.get_augmentation_config(name))
    for name in transforms.DATASET_NAMES
}
DEEP_SUPERVISION_WEIGHTS = {
    "SYSU-CD-256": [1.0, 1.0, 1.0, 1.0],
    "LEVIR-CD-256": [1.5, 1.0, 1.0, 0.5],
    "WHU-CD-256": [1.5, 1.0, 1.0, 0.5],
    "CDD-CD-256": [1.0, 1.0, 1.0, 1.0],
}
ENCODER_LR_MULT = {
    "SYSU-CD-256": 0.25,
    "LEVIR-CD-256": 1.0,
    "WHU-CD-256": 1.0,
    "CDD-CD-256": 0.25,
}
DATASET_MAX_STEPS = {
    "LEVIR-CD-256": 40182,
    "SYSU-CD-256": 40125,
    "WHU-CD-256": 40145,
    "CDD-CD-256": 40248,
}
DEEP_SUPERVISION_KEYS = ("z1", "z2", "z3", "z4")
CROP_BRANCH_KEYS = transforms.CROP_BRANCH_KEYS
PHOTO_BRANCH_KEYS = transforms.PHOTO_BRANCH_KEYS


def resolve_dataset_name(root):
    """Resolve the single dataset configuration from the dataset-root name."""
    name = Path(root).name
    if name not in DATA_PROTOCOL:
        raise ValueError(
            f"unsupported dataset for Run7: {name!r}; "
            f"expected one of {tuple(DATA_PROTOCOL)}")
    return name


def build_module_config(arm, rank_weight=0.0):
    """Describe the implemented Run7 wiring for manifests and reports."""
    if arm not in ARMS:
        raise ValueError(f"unsupported Run7 arm: {arm!r}; expected one of {ARMS}")
    try:
        rank_weight = float(rank_weight)
    except (TypeError, ValueError) as error:
        raise ValueError("rank weight must be a finite non-negative number") from error
    if not math.isfinite(rank_weight) or rank_weight < 0.0:
        raise ValueError("rank weight must be a finite non-negative number")
    mode = ARM_INTERACTION_MODE[arm]
    use_retrieval = arm in ("E", "H")
    return dict(
        protocol=PROTOCOL,
        arm=arm,
        use_mccd=True,
        interaction_mode=mode,
        interaction_stages=[] if arm == "B" else ["s2", "s3"],
        interaction_points=[] if arm == "B" else [
            "encoder.features[6] (S2, 32x32x32)",
            "encoder.features[13] (S3, 16x16x96)"],
        retrieval=use_retrieval,
        retrieval_pooling="adaptive_avg_pool_8x8",
        geometry=("euclidean" if arm == "E" else
                  "lorentz_parallel_transport_curvature_-1" if arm == "H" else None),
        curvature=(-1 if arm == "H" else 0 if arm == "E" else None),
        segmentation_objective=SEGMENTATION_OBJECTIVE,
        rank_objective=RANK_OBJECTIVE if rank_weight > 0.0 else None,
        loss_objective=(LOSS_OBJECTIVE if rank_weight > 0.0
                        else SEGMENTATION_OBJECTIVE),
        rank_weight=rank_weight,
        deploy_folded_ops=["DCR reparameterized conv branches",
                           "interaction ConvBNSiLU blocks"],
    )


def binary_segmentation_loss(logits, target):
    """BCEWithLogits + (1 - soft Dice), with Dice summed over the batch."""
    probability = logits.sigmoid()
    intersection = (probability * target).sum()
    dice = (2 * intersection + 1e-5) / (
        probability.sum() + target.sum() + 1e-5)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice


def loss_function(outputs, target, weights=None):
    """Four-scale weighted BCE+Dice segmentation loss (no evidence/guide)."""
    if len(outputs) != 4:
        raise ValueError("Run7 expects four decoder logits")
    if weights is None:
        weights = [1.0, 1.0, 1.0, 1.0]
    weights = [float(value) for value in weights]
    if len(weights) != 4 or any(
            not math.isfinite(value) or value < 0.0 for value in weights):
        raise ValueError("deep-supervision weights must be four finite non-negative numbers")
    total = outputs[0].new_zeros(())
    for weight, logit in zip(weights, outputs):
        if weight > 0.0:
            total = total + weight * binary_segmentation_loss(logit, target)
    return total


def ranking_loss(logits, target, positives=16, negatives=16,
                 positive_cutoff=0.9, negative_cutoff=0.1):
    """Same-image hard 8x8-pixel-grid ranking loss from Run7 plan section 5.1.

    The 256x256 map is split into non-overlapping 8x8-pixel blocks (32x32
    grids), averaging raw logits and target coverage per block. For each image
    with at least one grid with ratio >= 0.9 and one grid with ratio <= 0.1,
    select up to 16 lowest-scoring positive grids and up to 16 highest-scoring
    negative grids and average softplus(r_neg - r_pos).
    Images without a valid pair contribute nothing; if no image is valid the
    loss is a differentiable zero.
    """
    if logits.shape != target.shape:
        raise ValueError("rank logits and target must have matching shapes")
    if positives <= 0 or negatives <= 0:
        raise ValueError("rank positives/negatives must be positive")
    if not (0.0 <= negative_cutoff < positive_cutoff <= 1.0):
        raise ValueError("invalid rank target cutoffs")
    height, width = logits.shape[-2:]
    if height % 8 != 0 or width % 8 != 0:
        raise ValueError("rank loss expects spatial dimensions divisible by 8")
    pooled_logits = F.avg_pool2d(logits, kernel_size=8, stride=8).flatten(2)
    pooled_target = F.avg_pool2d(target, kernel_size=8, stride=8).flatten(2)
    per_image = []
    for index in range(logits.shape[0]):
        r = pooled_logits[index, 0]
        y = pooled_target[index, 0]
        positive_scores = r[y >= positive_cutoff]
        negative_scores = r[y <= negative_cutoff]
        if positive_scores.numel() == 0 or negative_scores.numel() == 0:
            continue
        pos_order = torch.argsort(
            positive_scores, descending=False, stable=True)[:positives]
        neg_order = torch.argsort(
            negative_scores, descending=True, stable=True)[:negatives]
        picked_pos = positive_scores[pos_order]
        picked_neg = negative_scores[neg_order]
        pair_terms = F.softplus(picked_neg[:, None] - picked_pos[None, :])
        per_image.append(pair_terms.mean())
    if not per_image:
        return logits.sum() * 0.0
    return torch.stack(per_image).mean()


def training_losses(outputs, target, weights=None, rank_weight=0.0):
    """Return (total_loss, segmentation_loss, rank_loss)."""
    segmentation = loss_function(outputs, target, weights)
    rank_weight = float(rank_weight)
    if rank_weight > 0.0:
        rank = ranking_loss(outputs[0], target)
    else:
        rank = outputs[0].new_zeros(())
    return segmentation + rank_weight * rank, segmentation, rank


def learning_rate(base, step, total):
    rate = base * (1 - step / total) ** 0.9
    if step < 200:
        rate = base * 0.9 * (step + 1) / 200 + 0.1 * base
    return rate


def make_optimizer(model, encoder_lr_mult=1.0):
    """AdamW groups: only the shared MobileNetV2 prefix uses encoder_lr_mult.

    Interaction convolutions/BNs are located inside the encoder forward path but
    are registered under ``interactions.`` and optimized with the body LR.
    """
    encoder, body = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("encoder."):
            encoder.append(parameter)
        else:
            body.append(parameter)
    groups = [
        dict(params=encoder, weight_decay=0.01, lr_scale=float(encoder_lr_mult),
             group_name="encoder"),
        dict(params=body, weight_decay=0.01, lr_scale=1.0,
             group_name="body"),
    ]
    return torch.optim.AdamW(groups, lr=BASE_LR, betas=(0.9, 0.99), eps=1e-8)


def update_learning_rate(optimizer, scheduled_base_lr):
    for group in optimizer.param_groups:
        group["lr"] = scheduled_base_lr * group["lr_scale"]


EVALUATION_MANIFEST_REQUIRED = (
    "protocol", "dataset_name", "arm", "rank_weight", "deploy_verification",
    "tolerance", "source_files", "selection_split", "independent_test",
    "test_primary_threshold", "deep_supervision_weights",
    "deep_supervision_keys", "ema", "model_selection_note",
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
                      threshold, seed, arm, rank_weight, selection_split,
                      protocol=PROTOCOL):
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
        rank_weight=float(rank_weight),
        selection_split=selection_split,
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
    path = Path(path)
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
    """Selection ordering: higher F1; tie prefers online; track ties keep later."""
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
def verify_deployment(model, image, report_path=None):
    model.eval()
    deploy = copy.deepcopy(model).switch_to_deploy().eval()
    with strict_fold_precision():
        original = model(image[:, :3], image[:, 3:])
        folded = deploy(image[:, :3], image[:, 3:])
        if not all(torch.isfinite(x).all() for x in (*original, *folded)):
            raise FloatingPointError("non-finite deployment verification output")
        differences = [float((a - b).abs().max()) for a, b in zip(original, folded)]
        disagreement = int(((original[0] > 0.5) != (folded[0] > 0.5)).sum())
    max_difference = max(differences)
    passed = max_difference <= 2e-4 and disagreement == 0
    report = dict(policy=DEPLOY_POLICY, tolerance=2e-4,
                  max_diff=max_difference, per_scale_max_diff=differences,
                  binary_disagreement=disagreement, binary_tolerance=0,
                  passed=passed)
    if report_path is not None:
        Path(report_path).write_text(
            json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DEPLOY-VERIFICATION] {json.dumps(report)}", flush=True)
    if max_difference > 2e-4 or disagreement:
        raise RuntimeError(
            f"deploy folding mismatch: max_diff={max_difference}, "
            f"binary_disagreement={disagreement}")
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
        raise ValueError(f"unsupported dataset for Run7 report: {dataset_name!r}")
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
    path = Path(path)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def read_augmentation_report(path, dataset_name):
    if dataset_name not in DATA_PROTOCOL:
        raise ValueError(f"unsupported dataset for Run7 report: {dataset_name!r}")
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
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
    """Restore counts and rewrite the derived report from the checkpoint."""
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
        raise ValueError(f"unsupported dataset for Run7 loader: {dataset_name!r}")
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
def evaluate(model, loader, device, per_image=False, loss_weights=None):
    model.eval()
    meter = ConfuseMatrixMeter(n_class=2)
    losses, rows = [], []
    for image, target in loader:
        image, target = image.to(device).float(), target.to(device).float()
        logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite evaluation prediction")
        losses.append(float(loss_function(logits, target, loss_weights)))
        prediction = logits[0] > 0
        meter.update_cm(pr=prediction.long().cpu().numpy(), gt=target.cpu().numpy())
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
def evaluate_test_once(model, loader, device, loss_weights=None):
    """Single test pass at the fixed threshold 0.5; no calibration path."""
    model.eval()
    meter = ConfuseMatrixMeter(n_class=2)
    losses, rows = [], []
    for image, target in loader:
        image, target = image.to(device).float(), target.to(device).float()
        logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite test prediction")
        losses.append(float(loss_function(logits, target, loss_weights)))
        prediction = logits[0] > 0
        meter.update_cm(pr=prediction.long().cpu().numpy(), gt=target.cpu().numpy())
        predicted = prediction.cpu().numpy().astype(bool)
        truth = target.cpu().numpy().astype(bool)
        for offset in range(predicted.shape[0]):
            hit, real = predicted[offset, 0], truth[offset, 0]
            rows.append((len(rows), int((hit & real).sum()),
                         int((hit & ~real).sum()), int((~hit & real).sum())))
    loss = sum(losses) / max(len(losses), 1)
    return loss, meter.get_scores(), rows


DIAGNOSTIC_SCORE_LOW = -8.0
DIAGNOSTIC_SCORE_HIGH = 8.0
DIAGNOSTIC_BINS = 8000
DIAGNOSTIC_SPATIAL_KERNEL = np.ones((5, 5), dtype=np.uint8)
DIAGNOSTIC_COMPONENT_CONNECTIVITY = 8
DIAGNOSTIC_SMALL_AREA = 1024
DIAGNOSTIC_LARGE_AREA = 4096
DIAGNOSTIC_DEEP_DISTANCE = 8.0
DIAGNOSTIC_RATIO_BUCKETS = (
    ("le_5pct", 0.0, 0.05),
    ("5_25pct", 0.05, 0.25),
    ("25_50pct", 0.25, 0.50),
    ("gt_50pct", 0.50, 1.01),
)


def _empty_cm_counts():
    return dict(tp=0, fp=0, fn=0)


def _hist_precision_recall(pos_hist, neg_hist, edges):
    total_pos = int(pos_hist.sum())
    total_neg = int(neg_hist.sum())
    tp = np.cumsum(pos_hist[::-1])[::-1]
    fp = np.cumsum(neg_hist[::-1])[::-1]
    predicted = tp + fp
    precision = np.divide(
        tp.astype(np.float64), predicted.astype(np.float64),
        out=np.zeros(edges.size - 1, dtype=np.float64),
        where=predicted > 0)
    recall = (np.divide(
        tp.astype(np.float64), float(total_pos),
        out=np.zeros(edges.size - 1, dtype=np.float64),
        where=total_pos > 0))
    denom = precision + recall
    f1 = np.divide(
        2.0 * precision * recall, denom,
        out=np.zeros_like(precision), where=denom > 0)
    # Average precision over the binned score grid: thresholds descend from
    # the highest score bin to the lowest; sum (delta recall * precision).
    recall_desc = recall[::-1]
    precision_desc = precision[::-1]
    deltas = np.diff(np.concatenate(([0.0], recall_desc)))
    ap = float(np.sum(deltas * precision_desc)) if total_pos else None

    def at_recall(target):
        if total_pos == 0:
            return None
        order = recall_desc
        idx = int(np.searchsorted(order, target, side="left"))
        if idx <= 0:
            return float(precision_desc[0])
        if idx >= len(order):
            return float(precision_desc[-1])
        r0, r1 = float(order[idx - 1]), float(order[idx])
        p0, p1 = float(precision_desc[idx - 1]), float(precision_desc[idx])
        if r1 <= r0:
            return p1
        weight = (target - r0) / (r1 - r0)
        return float(p0 + weight * (p1 - p0))

    peak_index = int(np.argmax(f1)) if f1.size else 0
    peak_f1 = float(f1[peak_index]) if total_pos and total_neg else None
    return dict(
        ap=ap,
        p_at_r80=at_recall(0.80),
        p_at_r90=at_recall(0.90),
        peak_f1=peak_f1,
        peak_f1_threshold=float(edges[peak_index]),
        total_positive=total_pos,
        total_negative=total_neg,
    )


@torch.no_grad()
def validation_diagnostics(model, loader, device, dataset_name,
                           threshold=0.5):
    """Full-val, fixed-threshold discrimination and spatial diagnostics.

    This is diagnostic only: it never changes the primary threshold or model
    selection.  The PR/AP quantities use a fixed raw-logit histogram grid
    (range -8..8, 8000 bins, step 0.002); P@R uses linear interpolation of
    that curve.  Spatial metrics use 8-connected truth components and a 5x5
    dilation/erosion band; the deep-interior mask uses chessboard distance
    > 8 from the truth boundary.
    """
    model.eval()
    edges = np.linspace(DIAGNOSTIC_SCORE_LOW, DIAGNOSTIC_SCORE_HIGH,
                        DIAGNOSTIC_BINS + 1)
    pos_hist = np.zeros(DIAGNOSTIC_BINS, dtype=np.int64)
    neg_hist = np.zeros(DIAGNOSTIC_BINS, dtype=np.int64)
    deep_pos_hist = np.zeros(DIAGNOSTIC_BINS, dtype=np.int64)
    fixed = _empty_cm_counts()
    boundary = _empty_cm_counts()
    interior = _empty_cm_counts()
    strata = {
        name: dict(images=0, tp=0, fp=0, fn=0)
        for name, _, _ in DIAGNOSTIC_RATIO_BUCKETS
    }
    empty_images = 0
    empty_image_fp_pixels = 0
    small_components = 0
    small_components_missed = 0
    large_components = 0
    deep_interior_pixels = 0
    deep_interior_tp = 0
    deep_interior_fn = 0
    outside_band_change_fn = 0
    outside_band_background_fp = 0
    images_seen = 0

    for batch in loader:
        if len(batch) == 2:
            image, target = batch
        else:
            image, target = batch[0], batch[1]
        image = image.to(device).float()
        target = target.to(device).float()
        logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite validation diagnostic prediction")
        values = logits[0][:, 0].detach().float().cpu().numpy()
        truth = (target[:, 0].detach().float().cpu().numpy() > 0.5)
        values = np.clip(values, DIAGNOSTIC_SCORE_LOW, DIAGNOSTIC_SCORE_HIGH)
        pos_values = values[truth]
        neg_values = values[~truth]
        if pos_values.size:
            pos_hist += np.histogram(pos_values, bins=edges)[0]
        if neg_values.size:
            neg_hist += np.histogram(neg_values, bins=edges)[0]
        prediction = values > math.log(threshold / (1.0 - threshold))

        fixed["tp"] += int(np.logical_and(prediction, truth).sum())
        fixed["fp"] += int(np.logical_and(prediction, ~truth).sum())
        fixed["fn"] += int(np.logical_and(~prediction, truth).sum())

        for index in range(truth.shape[0]):
            gt = truth[index]
            pred = prediction[index]
            score = values[index]
            images_seen += 1
            if not gt.any():
                empty_images += 1
                empty_image_fp_pixels += int(pred.sum())

            ratio = float(gt.mean())
            bucket_name = None
            for name, low, high in DIAGNOSTIC_RATIO_BUCKETS:
                if low < ratio <= high or (low == 0.0 and ratio == 0.0):
                    bucket_name = name
                    break
            if bucket_name is None:
                bucket_name = DIAGNOSTIC_RATIO_BUCKETS[-1][0]
            bucket = strata[bucket_name]
            bucket["images"] += 1
            bucket["tp"] += int(np.logical_and(pred, gt).sum())
            bucket["fp"] += int(np.logical_and(pred, ~gt).sum())
            bucket["fn"] += int(np.logical_and(~pred, gt).sum())

            if gt.any():
                gt_u8 = gt.astype(np.uint8)
                grown = cv2.dilate(
                    gt_u8, DIAGNOSTIC_SPATIAL_KERNEL,
                    borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                shrunk = cv2.erode(
                    gt_u8, DIAGNOSTIC_SPATIAL_KERNEL,
                    borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                band = np.logical_xor(grown, shrunk)
                interior_mask = shrunk
                band_tp = int(np.logical_and(pred, np.logical_and(gt, band)).sum())
                band_fp = int(np.logical_and(pred, np.logical_and(~gt, band)).sum())
                band_fn = int(np.logical_and(~pred, np.logical_and(gt, band)).sum())
                int_tp = int(np.logical_and(pred, interior_mask).sum())
                int_fn = int(np.logical_and(~pred, interior_mask).sum())
                boundary["tp"] += band_tp
                boundary["fp"] += band_fp
                boundary["fn"] += band_fn
                interior["tp"] += int_tp
                interior["fn"] += int_fn
                outside_band_change_fn += int(
                    np.logical_and(~pred, np.logical_and(gt, ~band)).sum())
                outside_band_background_fp += int(
                    np.logical_and(pred, np.logical_and(~gt, ~band)).sum())

                count, labels, stats, _ = cv2.connectedComponentsWithStats(
                    gt_u8, connectivity=DIAGNOSTIC_COMPONENT_CONNECTIVITY,
                    ltype=cv2.CV_32S)
                distance = cv2.distanceTransform(
                    gt_u8, cv2.DIST_C, 3)
                for component in range(1, count):
                    area = int(stats[component, cv2.CC_STAT_AREA])
                    component_mask = labels == component
                    if area < DIAGNOSTIC_SMALL_AREA:
                        small_components += 1
                        if not np.any(np.logical_and(pred, component_mask)):
                            small_components_missed += 1
                    if area >= DIAGNOSTIC_LARGE_AREA:
                        large_components += 1
                        deep = np.logical_and(
                            component_mask, distance > DIAGNOSTIC_DEEP_DISTANCE)
                        deep_pixels = int(deep.sum())
                        if deep_pixels:
                            deep_values = np.clip(
                                score[deep], DIAGNOSTIC_SCORE_LOW,
                                DIAGNOSTIC_SCORE_HIGH)
                            deep_pos_hist += np.histogram(
                                deep_values, bins=edges)[0]
                            deep_interior_pixels += deep_pixels
                            deep_tp = int(np.logical_and(pred, deep).sum())
                            deep_interior_tp += deep_tp
                            deep_interior_fn += deep_pixels - deep_tp

    curves = _hist_precision_recall(pos_hist, neg_hist, edges)
    fixed_precision = fixed["tp"] / max(fixed["tp"] + fixed["fp"], 1)
    fixed_recall = fixed["tp"] / max(fixed["tp"] + fixed["fn"], 1)
    fixed_f1 = (
        2.0 * fixed_precision * fixed_recall /
        max(fixed_precision + fixed_recall, 1e-12))
    summary = dict(
        protocol=PROTOCOL,
        dataset_name=dataset_name,
        evaluated_split="val",
        selection_split=None,  # populated by the caller from args
        best_epoch=None,
        best_selection_source=None,
        threshold=float(threshold),
        evaluated_images=images_seen,
        fixed_threshold_metrics=dict(
            tp=fixed["tp"], fp=fixed["fp"], fn=fixed["fn"],
            precision=float(fixed_precision), recall=float(fixed_recall),
            f1=float(fixed_f1)),
        discrimination=curves,
        spatial=dict(
            boundary_band=dict(
                tp=boundary["tp"], fp=boundary["fp"], fn=boundary["fn"],
                net_tp=boundary["tp"] - boundary["fp"]),
            interior=dict(
                tp=interior["tp"], fn=interior["fn"],
                net_tp=interior["tp"]),
            outside_band_change_fn=outside_band_change_fn,
            outside_band_background_fp=outside_band_background_fp,
            empty_images=empty_images,
            empty_image_fp_pixels=empty_image_fp_pixels,
            small_components=small_components,
            small_components_missed=small_components_missed,
            small_component_miss_rate=(
                None if small_components == 0 else
                float(small_components_missed / small_components)),
            large_components=large_components,
            deep_interior_pixels=deep_interior_pixels,
            deep_interior_tp=deep_interior_tp,
            deep_interior_fn=deep_interior_fn,
            deep_interior_fn_rate=(
                None if deep_interior_pixels == 0 else
                float(deep_interior_fn / deep_interior_pixels)),
        ),
        change_ratio_strata=strata,
        histogram=dict(
            score_low=DIAGNOSTIC_SCORE_LOW,
            score_high=DIAGNOSTIC_SCORE_HIGH,
            bins=DIAGNOSTIC_BINS,
            step=(DIAGNOSTIC_SCORE_HIGH - DIAGNOSTIC_SCORE_LOW)
            / DIAGNOSTIC_BINS,
            global_negative_hist=neg_hist.tolist(),
            deep_interior_positive_hist=deep_pos_hist.tolist(),
            deep_interior_pixels=deep_interior_pixels),
        deploy_cost=dict(
            measurement="local preflight; no measured deployment GFLOPs"),
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="training upper bound; defaults to the Run7 table")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--encoder-lr-mult", type=float, default=None,
                        help="default per dataset: SYSU/CDD 0.25, LEVIR/WHU 1.0")
    parser.add_argument("--seed", type=int, default=2333)
    parser.add_argument("--interaction-seed", type=int, default=2333)
    parser.add_argument("--rank-weight", type=float, default=0.0,
                        help="weight for the same-image hard-grid rank loss "
                             "(0 disables R; planned starting weight 0.05)")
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
    if args.arm not in ARMS:
        raise SystemExit(f"unsupported arm: {args.arm}")
    if args.max_steps is None:
        args.max_steps = DATASET_MAX_STEPS[dataset_name]
    if isinstance(args.max_steps, bool) or args.max_steps <= 0:
        raise SystemExit("max steps must be a positive integer")
    if args.batch_size <= 0 or args.num_workers < 0:
        raise SystemExit("invalid batch size or worker count")
    if not math.isfinite(args.rank_weight) or args.rank_weight < 0.0:
        raise SystemExit("rank weight must be a finite non-negative number")
    encoder_lr_mult = (ENCODER_LR_MULT[dataset_name]
                       if args.encoder_lr_mult is None
                       else float(args.encoder_lr_mult))
    if not math.isfinite(encoder_lr_mult) or encoder_lr_mult <= 0:
        raise SystemExit("encoder learning-rate multiplier must be positive")
    ds_weights = (list(DEEP_SUPERVISION_WEIGHTS[dataset_name])
                  if args.deep_supervision_weights is None
                  else [float(value) for value in args.deep_supervision_weights])
    if len(ds_weights) != 4 or any(
            not math.isfinite(value) or value < 0 for value in ds_weights):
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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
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
    augmentation_counts = empty_augmentation_counts()
    augmentation_report = None

    arm = args.arm
    selection_note = (
        "val-selected; test set is independent"
        if args.selection_split == "val" else
        "test participates in model selection; test metrics are NOT an "
        "independent test")
    try:
        module_config = build_module_config(arm, args.rank_weight)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    active_rank_weight = float(module_config["rank_weight"])

    model = CASANet(
        args.pretrained, arm=arm, interaction_seed=args.interaction_seed,
    ).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    optimizer = make_optimizer(model, encoder_lr_mult=encoder_lr_mult)
    config = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        seed=args.seed, interaction_seed=args.interaction_seed,
        max_steps_requested=int(args.max_steps), batch_size=args.batch_size,
        num_workers=args.num_workers,
        encoder_lr_mult=encoder_lr_mult,
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        rank_weight=active_rank_weight,
        rank_objective=(RANK_OBJECTIVE if active_rank_weight > 0.0 else None),
        segmentation_objective=SEGMENTATION_OBJECTIVE,
        loss_objective=module_config["loss_objective"],
        deep_supervision_weights=list(ds_weights),
        use_ema=use_ema, ema_decay=ema_decay,
        dataset=str(args.dataset_root), pretrained=args.pretrained,
    )
    ema_manifest = (
        dict(enabled=True, decay=ema_decay, start_step=EMA_START_STEP,
             applied_to="all floating parameters and buffers; integer buffers copy",
             selection=(
                 f"compare online and EMA each epoch on full "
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
        weight_decay=dict(encoder=0.01, body=0.01),
        optimizer_groups=[dict(name=g["group_name"], lr_scale=g["lr_scale"],
                               weight_decay=g["weight_decay"],
                               params=len(g["params"]))
                          for g in optimizer.param_groups],
        selection=(
            f"best full {args.selection_split} F1 at threshold 0.5 each epoch; "
            f"retain per-track best online/EMA epoch and {args.selection_split} F1; "
            "ties prefer online over EMA, then later same-kind epoch"),
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        independent_test=args.selection_split == "val",
        evaluation_starts_at_epoch=0, evaluation_split=args.selection_split,
        test_primary_threshold=0.5,
        preprocessing=dataset_config, label_threshold=128, deep_supervision=4,
        deep_supervision_weights=list(ds_weights),
        deep_supervision_keys=list(DEEP_SUPERVISION_KEYS),
        deep_supervision_objective=SEGMENTATION_OBJECTIVE,
        rank_weight=active_rank_weight,
        rank_objective=(RANK_OBJECTIVE if active_rank_weight > 0.0 else None),
        loss=dict(segmentation=SEGMENTATION_OBJECTIVE,
                  rank_objective=(RANK_OBJECTIVE if active_rank_weight > 0.0 else None),
                  rank_weight=active_rank_weight),
        ema=ema_manifest,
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
        print(f"[RESUME] epoch={start_epoch} step={step} best_f1={best_f1:.6f} "
              f"track_bests={json.dumps(track_bests)}", flush=True)
    else:
        arch = dict(
            arch="CASA-DualStream", protocol=PROTOCOL,
            dataset_name=dataset_name, arm=arm,
            interaction_mode=ARM_INTERACTION_MODE[arm],
            interaction_stages=module_config["interaction_stages"],
            use_mccd=True, decoder="dcr", dim=64,
            propagation="MCCD-GP-Run3",
            selection_split=args.selection_split,
            deep_supervision_weights=list(ds_weights),
            deep_supervision_keys=list(DEEP_SUPERVISION_KEYS),
            rank_weight=active_rank_weight,
            rank_objective=(RANK_OBJECTIVE if active_rank_weight > 0.0 else None),
            use_ema=use_ema, ema_decay=ema_decay if use_ema else None,
            deploy_policy=DEPLOY_POLICY,
        )
        for parent in (args.output_dir, args.checkpoint_dir):
            (parent / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8")
            (parent / "arch.json").write_text(
                json.dumps(arch, indent=2), encoding="utf-8")

    evaluation_manifest = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        rank_weight=active_rank_weight,
        rank_objective=(RANK_OBJECTIVE if active_rank_weight > 0.0 else None),
        deploy_verification=DEPLOY_POLICY, tolerance=2e-4,
        source_files=manifest["source_files"],
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        independent_test=args.selection_split == "val",
        test_primary_threshold=0.5,
        deep_supervision_weights=list(ds_weights),
        deep_supervision_keys=list(DEEP_SUPERVISION_KEYS),
        ema=manifest["ema"],
        test_backend="fixed threshold 0.5; no calibration, evidence or test tuning",
    )
    write_evaluation_manifest(
        args.output_dir / "evaluation_manifest.json", evaluation_manifest)
    print(f"[PROTOCOL-VERSION] {PROTOCOL}", flush=True)
    print(f"[DATASET] {dataset_name}", flush=True)
    print(f"[AUGMENTATION-CONFIG] {json.dumps(dataset_config)}", flush=True)
    print(f"[LOSS-OBJECTIVE] {module_config['loss_objective']}", flush=True)
    print(f"[RANK-WEIGHT] {active_rank_weight}", flush=True)
    print(f"[DEEP-SUPERVISION-WEIGHTS] {list(ds_weights)}", flush=True)
    print(f"[EMA] enabled={use_ema} decay={ema_decay} start_step={EMA_START_STEP}",
          flush=True)
    print(f"[CONFIG] {json.dumps(manifest)}", flush=True)
    print(f"[TOTAL-PARAMS] {params:.6f} M", flush=True)
    print(f"[MAX-STEPS] requested={args.max_steps} actual={actual_steps} "
          f"epochs={epochs} train_batches={len(train_loader)}", flush=True)
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        segmentation_sum = 0.0
        rank_sum = 0.0
        tick = time.time()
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
            outputs, _ = model(image[:, :3], image[:, 3:], return_aux=True)
            loss, segmentation_loss, rank_loss_value = training_losses(
                outputs, target, ds_weights, active_rank_weight)
            next_step = step + 1
            if (next_step % GRADIENT_SAMPLE_INTERVAL == 0
                    or next_step == actual_steps):
                finite = all(
                    bool(torch.isfinite(x.detach()).all()) for x in outputs)
                finite = finite and all(
                    bool(torch.isfinite(x.detach()).all())
                    for x in (loss, segmentation_loss, rank_loss_value))
                if not finite:
                    raise FloatingPointError(
                        f"non-finite prediction or loss at step {next_step}")
            loss.backward()
            optimizer.step()
            step = next_step
            if use_ema:
                if step == EMA_START_STEP:
                    ema = ModelEMA(model, ema_decay)
                elif step > EMA_START_STEP:
                    ema.update(model)
            epoch_loss += float(loss.detach())
            segmentation_sum += float(segmentation_loss.detach())
            rank_sum += float(rank_loss_value.detach())
            if step % 100 == 0:
                print(f"[TRAIN] step={step}/{actual_steps} "
                      f"loss={float(loss.detach()):.5f} "
                      f"seg={float(segmentation_loss.detach()):.5f} "
                      f"rank={float(rank_loss_value.detach()):.5f} "
                      f"lr={lr:.8f} encoder_lr={lr * encoder_lr_mult:.8f}",
                      flush=True)
        batches = len(train_loader)
        epoch_loss_value = epoch_loss / batches
        segmentation_epoch = segmentation_sum / batches
        rank_epoch = rank_sum / batches
        if not all(math.isfinite(value) for value in (
                epoch_loss_value, segmentation_epoch, rank_epoch)):
            raise FloatingPointError(f"non-finite epoch loss at epoch {epoch}")
        print(f"[TRAIN-EPOCH] epoch={epoch} loss={epoch_loss_value:.6f} "
              f"segmentation={segmentation_epoch:.6f} rank={rank_epoch:.6f} "
              f"lr={lr:.8f} encoder_lr={lr * encoder_lr_mult:.8f}", flush=True)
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
    save_checkpoint(best_weights, args.checkpoint_dir / "best_model.pth")
    _, selected_val_score, _ = evaluate(
        model, val_loader, device, loss_weights=ds_weights)
    image, _ = next(iter(val_loader))
    image = image[:1].to(device).float()
    deploy, deployment = verify_deployment(
        model, image, report_path=args.output_dir / "deploy_check.json")
    difference, disagreement = deployment["max_diff"], deployment["binary_disagreement"]
    selected_val_f1 = float(selected_val_score["F1"])
    diagnostic_started = time.time()
    validation_diagnostics_payload = validation_diagnostics(
        model, val_loader, device, dataset_name, threshold=0.5)
    validation_diagnostics_payload.update(dict(
        arm=arm, rank_weight=active_rank_weight,
        rank_objective=(RANK_OBJECTIVE if active_rank_weight > 0.0 else None),
        selection_split=args.selection_split,
        best_epoch=best_epoch, best_selection_source=best_kind,
        best_selection_f1=best_f1, selected_val_f1=selected_val_f1,
        test_primary_threshold=0.5,
        diagnostic_role=(
            "full val post-selection diagnostics; not used for model selection"),
        deploy_cost=dict(
            trainable_params=int(sum(p.numel() for p in model.parameters())),
            deploy_params=int(sum(p.numel() for p in deploy.parameters())),
            deploy_delta_params=int(
                sum(p.numel() for p in model.parameters())
                - sum(p.numel() for p in deploy.parameters())),
            validation_diagnostics_seconds=float(time.time() - diagnostic_started),
            deployment_gflops=None,
            deployment_gflops_note=(
                "not measured in local preflight; report only measured values"),
        ),
    ))
    (args.output_dir / "validation_diagnostics.json").write_text(
        json.dumps(validation_diagnostics_payload, indent=2), encoding="utf-8")
    deploy_val_loss, deploy_val_score, _ = evaluate(
        deploy, val_loader, device, loss_weights=ds_weights)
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
        arm=arm, rank_weight=active_rank_weight,
        selection_split=args.selection_split)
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
    rank_objective = RANK_OBJECTIVE if active_rank_weight > 0.0 else None
    (args.output_dir / "operating_point.json").write_text(json.dumps(dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        rank_weight=active_rank_weight, rank_objective=rank_objective,
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        test_primary_threshold=0.5,
        best_epoch=best_epoch, best_selection_source=best_kind,
        best_selection_f1=best_f1, track_bests=copy.deepcopy(track_bests),
        selected_val_f1=selected_val_f1,
        last_epoch_val_f1=dict(last_epoch_val_f1),
        validation=dict(loss=deploy_val_loss, metrics=deploy_val_score),
        test=dict(threshold=0.5, loss=test_loss, metrics=score),
    ), indent=2), encoding="utf-8")
    evaluation_manifest.update(dict(
        best_selection_source=best_kind, best_epoch=best_epoch,
        best_selection_f1=best_f1, track_bests=copy.deepcopy(track_bests),
        selected_val_f1=selected_val_f1,
        last_epoch_val_f1=dict(last_epoch_val_f1),
        rank_weight=active_rank_weight,
        rank_objective=rank_objective,
    ))
    write_evaluation_manifest(
        args.output_dir / "evaluation_manifest.json", evaluation_manifest)
    deploy_params = sum(p.numel() for p in deploy.parameters()) / 1e6
    elapsed_seconds = previous_elapsed + time.time() - started
    result = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        rank_weight=active_rank_weight, rank_objective=rank_objective,
        mccd=True, interaction_mode=ARM_INTERACTION_MODE[arm],
        interaction_stages=module_config["interaction_stages"],
        dualstream=True, decoder="dcr", module="dualstream",
        segmentation_objective=SEGMENTATION_OBJECTIVE,
        deep_supervision_weights=list(ds_weights),
        deep_supervision_keys=list(DEEP_SUPERVISION_KEYS),
        best_selection_source=best_kind, best_epoch=best_epoch,
        selection_split=args.selection_split,
        model_selection_note=selection_note,
        independent_test=args.selection_split == "val",
        best_selection_f1=best_f1, track_bests=copy.deepcopy(track_bests),
        selected_val_f1=selected_val_f1,
        last_epoch_val_f1=dict(last_epoch_val_f1),
        test_primary_threshold=0.5,
        metrics=score, optimizer_steps=step, test_loss=test_loss,
        max_steps_requested=int(args.max_steps),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        encoder_lr_mult=float(encoder_lr_mult),
        use_ema=bool(use_ema), ema_decay=float(ema_decay),
        total_params_m=params, deploy_params_m=deploy_params,
        elapsed_seconds=elapsed_seconds,
        deploy_verification=DEPLOY_POLICY, deploy_max_diff=difference,
        deploy_binary_disagreement=disagreement,
        validation_diagnostics="validation_diagnostics.json",
        ema=manifest["ema"], augmentation=augmentation_report,
        module_config=module_config,
    )
    (args.output_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    peak_memory = (torch.cuda.max_memory_allocated() / 1024 ** 2
                   if device.type == "cuda" else 0.0)
    print("=== TEST RESULTS ===", flush=True)
    print(f"[MODE] casa_dualstream_run7_{arm}", flush=True)
    print(f"[DATASET] {dataset_name}", flush=True)
    print(f"[TOTAL-PARAMS] {deploy_params:.6f} M", flush=True)
    print(f"[TRAINABLE-PARAMS] {params:.6f} M", flush=True)
    print(f"Recall={score['recall']:.6f} | Precision={score['precision']:.6f} | "
          f"OA={score['OA']:.6f} | F1={score['F1']:.6f} | IoU={score['IoU']:.6f} | "
          f"Kappa={score['Kappa']:.6f}", flush=True)
    print(f"[SELECTION-SOURCE] {best_kind}", flush=True)
    print(f"[BEST-EPOCH] {best_epoch}", flush=True)
    print(f"[RANK-WEIGHT] {active_rank_weight}", flush=True)
    print(f"[RANK-OBJECTIVE] {rank_objective or 'none'}", flush=True)
    print(f"[DEPLOY-CHECK] maxdiff={difference:.3e} "
          f"binary_disagreement={disagreement}", flush=True)
    print(f"[TIME-SCOPE] complete_run", flush=True)
    print(f"[TIME] {elapsed_seconds:.1f}s [PEAK-MEMORY] {peak_memory:.0f} MiB",
          flush=True)
    print("=== END TEST RESULTS ===", flush=True)


if __name__ == "__main__":
    main()
