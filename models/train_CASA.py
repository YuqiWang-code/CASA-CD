"""Training script for CASA-DualStream Run4.

Four clean arms are selected with ``--arm``:
  ALL     : MCCD-GP energy decomposition + GHPA-R4 + fusion + DCR
  WO_ATTN : MCCD-GP energy decomposition + fusion + DCR (attention disabled)
  WO_MCCD : plain decomposition + GHPA-R4 + fusion + DCR (MCCD disabled)
  BASE    : encoder concat fusion + DCR (no DualStream)

Run4 keeps the Run3 DCR decoder and multi-scale main head.  The training
recipe is dataset-specific: the data augmentation, encoder learning-rate
multiplier, deep-supervision weights and SYSU-only EMA are all resolved from
the dataset directory name and recorded in the manifest.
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

PROTOCOL = "casa_dualstream_run4_v1"
GUIDE_OBJECTIVE = "raw_area_bce"
EVIDENCE_OBJECTIVE = "four_scale_energy_evidence_bce_dice"
DEPLOY_POLICY = "strict_fp32_fold_v1"
BASE_LR = 5e-4
EMA_DECAY = 0.997
EMA_START_STEP = 200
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
MAIN_DS_WEIGHT_KEYS = ("z1_primary", "z2", "z3", "z4")
CROP_BRANCH_KEYS = transforms.CROP_BRANCH_KEYS
PHOTO_BRANCH_KEYS = transforms.PHOTO_BRANCH_KEYS


def resolve_dataset_name(root):
    """Resolve the single dataset configuration from the dataset-root name."""
    name = Path(root).name
    if name not in DATA_PROTOCOL:
        raise ValueError(
            f"unsupported dataset for Run4: {name!r}; "
            f"expected one of {tuple(DATA_PROTOCOL)}")
    return name


def loss_function(outputs, target, weights=None):
    """Deep supervision over four scales: weighted BCE + (1 - Dice) per scale."""
    if weights is None:
        weights = (1.0, 1.0, 1.0, 1.0)
    weights = tuple(float(value) for value in weights)
    if len(weights) != len(outputs):
        raise ValueError("deep-supervision weights must match four outputs")
    loss = target.new_zeros(())
    for logits, weight in zip(outputs, weights):
        output = logits.sigmoid()
        intersection = (output * target).sum()
        dice = (2 * intersection + 1e-5) / (output.sum() + target.sum() + 1e-5)
        loss = loss + weight * (
            F.binary_cross_entropy_with_logits(logits, target) + 1 - dice)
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


def training_losses(outputs, auxiliary, target, weights, ds_weights=None):
    primary = loss_function(outputs, target, ds_weights)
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
        raise ValueError(f"unsupported dataset for Run4 report: {dataset_name!r}")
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
        raise ValueError(f"unsupported dataset for Run4 report: {dataset_name!r}")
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


def calibration_decision_path(output_dir, dataset_name):
    """Canonical ALL validation-selection record for one dataset."""
    return Path(output_dir).resolve().parents[1] / "ALL" / dataset_name / (
        "calibration_decision.json")


def write_calibration_decision(path, decision):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_all_calibration_decision(path, dataset_name, seed):
    """Load ALL's completed val calibration decision for WO_MCCD inheritance."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"WO_MCCD requires completed ALL calibration decision: {path}")
    try:
        decision = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"invalid ALL calibration decision {path}: {error}") from error
    if not isinstance(decision, dict):
        raise RuntimeError(f"invalid ALL calibration decision {path}: not a mapping")
    try:
        if decision.get("protocol") != PROTOCOL:
            raise ValueError("protocol mismatch")
        if decision.get("dataset_name") != dataset_name:
            raise ValueError("dataset mismatch")
        if decision.get("arm") != "ALL":
            raise ValueError("source arm must be ALL")
        source_seed = int(decision["seed"])
        if source_seed != int(seed):
            raise ValueError("seed mismatch")
        if decision.get("split") != "val":
            raise ValueError("calibration split must be val")
        scale = float(decision["external_scale"])
        if min(abs(scale - 0.75), abs(scale - 1.0)) > 1e-9:
            raise ValueError("external_scale must be 0.75 or 1.0")
        scale = 0.75 if abs(scale - 0.75) <= 1e-9 else 1.0
        primary_f1 = float(decision["primary_val_f1"])
        candidate_f1 = float(decision["candidate_val_f1"])
        if not math.isfinite(primary_f1) or not math.isfinite(candidate_f1):
            raise ValueError("non-finite validation F1")
        strictly_better = decision["strictly_better"]
        if not isinstance(strictly_better, bool):
            raise TypeError("strictly_better must be boolean")
        if strictly_better != (candidate_f1 > primary_f1):
            raise ValueError("strictly_better is inconsistent with validation F1")
        if (scale == 0.75) != strictly_better:
            raise ValueError("external_scale is inconsistent with strictly_better")
        if abs(float(decision["coefficient_primary"]) - 1.0) > 1e-9:
            raise ValueError("primary coefficient must be 1.0")
        if abs(float(decision["coefficient_candidate"]) - 0.75) > 1e-9:
            raise ValueError("candidate coefficient must be 0.75")
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"invalid ALL calibration decision {path}: {error}") from error
    normalized = dict(decision)
    normalized["external_scale"] = scale
    normalized["primary_val_f1"] = primary_f1
    normalized["candidate_val_f1"] = candidate_f1
    return normalized


def build_module_config(arm):
    """Describe the implemented Run4 module wiring for manifests and docs."""
    uses_mccd = arm in ("ALL", "WO_ATTN")
    uses_attention = arm in ("ALL", "WO_MCCD")
    uses_dualstream = arm != "BASE"
    if not uses_dualstream:
        return dict(
            enabled=False,
            mccd_enabled=False,
            decomposition_s1_s4="not applicable: BASE uses encoder fusion",
            decomposition_s2_s3="not applicable: BASE uses encoder fusion",
            coefficients="not applicable: BASE uses encoder fusion",
            energy="not applicable: BASE uses encoder fusion",
            difference_propagation="not applicable: BASE uses encoder fusion",
            decomposition_params=0,
            propagation_params=None,
            fusion="not applicable: BASE uses EncoderFusion(60416 params)",
            attention=None,
        )
    if uses_mccd:
        decomposition_s1_s4 = (
            "S1/S4 plain projections; S1 M/D local RMSNorm (no radius); "
            "S4 M local and D4 = r * RMSNorm(proj_d(d)) using the combined "
            "energy radius r; S2/S3 grouped MCCD")
        decomposition_s2_s3 = (
            "MCCD grouped 2x32: M=N_m([W_C C; W_R R]); "
            "D_local=[r_d*N_sign(W_d d), r_p*N_mag(W_p p)] with two independent "
            "32-ch RMSNorm groups; each group reuses one 32-ch half of the "
            "64-ch difference RMSNorm gain and multiplies its own radius; "
            "content norm is a single 64-ch RMSNorm")
        coefficients = (
            "m=(a+b)/2, d=a-b, p=|a|-|b|, "
            "C=sgn(m)relu(|m|-|d|/2), R=m-C")
        energy = (
            "S=mean_c(a^2+b^2); group radii "
            "r_d=sqrt(2/C)*||d||/sqrt(S+1e-6), "
            "r_p=sqrt(2/C)*||p||/sqrt(S+1e-6) for S2/S3 local difference groups; "
            "shared attention radius "
            "r=sqrt((||d||^2+||p||^2)/(C*(S+1e-6))) for S2/S3/S4; "
            "S4 local D4 uses the same r; S1 attention radius 1.0")
        difference_propagation = (
            "for S3/S2/S1: T_s = D_s_local + sigmoid(theta_s)*DWConv3x3_s("
            "Up_bilinear(D_{s+1})); D_s = r_s*RMSNorm_s(T_s) for S2/S3 and "
            "D_1 = RMSNorm_1(T_1) (RMSNorm applied before multiplying by r_s); "
            "S4 local only; M local only; gates init 0.25/0.45/0.80")
    else:
        decomposition_s1_s4 = (
            "S1-S4 plain mean/difference projections with RMSNorm; no energy "
            "radii; M/D local outputs (MCCD disabled)")
        decomposition_s2_s3 = (
            "plain mean/difference projection + RMSNorm; no grouped MCCD "
            "(MCCD disabled)")
        coefficients = "MCCD disabled; plain m=(a+b)/2, d=a-b"
        energy = "MCCD disabled: no energy radii; attention radius 1.0 at every scale"
        difference_propagation = (
            "for S3/S2/S1: T_s = D_s_local + sigmoid(theta_s)*DWConv3x3_s("
            "Up_bilinear(D_{s+1})); D_s = RMSNorm_s(T_s); S4 local only; "
            "M local only; gates init 0.25/0.45/0.80; attention radius 1.0")
    return dict(
        enabled=True,
        mccd_enabled=uses_mccd,
        decomposition_s1_s4=decomposition_s1_s4,
        decomposition_s2_s3=decomposition_s2_s3,
        coefficients=coefficients,
        energy=energy,
        difference_propagation=difference_propagation,
        decomposition_params=62851,
        propagation_params=dict(gates=3, norms=192, alignment=1728),
        fusion="per-scale Conv2d(128,64,1,bias=False); params=32768",
        attention=dict(
            channels=64, dim=16, groups=8, scales=4, temperature=0.16,
            share_projections_across_scales=True, projection_bias=False,
            norms="8x RMSNorm(64) (M and D per scale)",
            anchor_shape=[4, 8, 3, 16],
            anchor_init="N(0, 1/16) (variance 1/16; std 0.25)",
            anchor_radius="rho_s=exp(anchor_log_radius_s), init rho=1.0; "
                          "directions normalized before lift",
            query_scale="v=|W_D(D)|*exp(proj_log_scale[1])*r_att; "
                        "u=W_M(M)*exp(proj_log_scale[0])",
            projection_log_scale=dict(shape=[4, 2], init=0.25),
            content="A_k=0.5*acosh(1+max(H(Q,K)-1,0))^2; "
                    "x<1e-4 uses x-x^2/6; logits=-A_k/0.16",
            contrast="(H^- - H^+)/(H^- + H^+)",
            affine="v_g=exp(gamma_s)*contrast_g+bias_s (per group)",
            evidence="V+=sum_g pi_g [v_g]+, V-=sum_g pi_g [-v_g]+, "
                     "e0=V+-V-, T=V++V-, delta=r_att^2/2, "
                     "e=0.75*e0+0.25*(2*delta-1)*T",
            evidence_average="equal mean of four bilinear-upsampled scales",
            fusion="z=z0+mean_s(Up(e_s)); no centering, no detach",
            evidence_objective=EVIDENCE_OBJECTIVE,
            guide_objective=GUIDE_OBJECTIVE,
            guide_input="abs(norm_d(D))",
            guide_removed_in_deploy=True,
            trainable_params=4181,
            deploy_params_without_guide=4116,
        ) if uses_attention else None,
    )


def build_all_calibration(dataset_name, seed, variant_scores):
    """ALL's one-time val calibration record and portable decision file."""
    variant_names = ("primary", "primary_075", "control",
                     "control_075", "net")
    primary_val_f1 = float(variant_scores["primary"]["F1"])
    calibrated_val_f1 = float(variant_scores["primary_075"]["F1"])
    strictly_better = bool(calibrated_val_f1 > primary_val_f1)
    external_scale = 0.75 if strictly_better else 1.0
    rule = ("choose external 0.75 only if val F1 strictly greater than "
            "coefficient 1.0; training always uses coefficient 1.0")
    record = dict(
        split="val", coefficient_primary=1.0,
        coefficient_candidate=0.75, external_scale=external_scale,
        strictly_better=strictly_better,
        primary_val_f1=primary_val_f1,
        candidate_val_f1=calibrated_val_f1,
        variant_f1={name: float(variant_scores[name]["F1"])
                    for name in variant_names},
        variant_metrics=variant_scores,
        strategy="ALL selected internally on val",
        rule=rule,
    )
    decision = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, seed=int(seed),
        arm="ALL", split="val",
        coefficient_primary=1.0, coefficient_candidate=0.75,
        external_scale=external_scale, strictly_better=strictly_better,
        primary_val_f1=primary_val_f1,
        candidate_val_f1=calibrated_val_f1,
        variant_f1=record["variant_f1"],
        strategy=record["strategy"],
        rule=rule,
    )
    return record, decision


def inherited_calibration_record(decision, path):
    """WO_MCCD record: copy ALL's external scale without local reselection."""
    return dict(
        split="val",
        coefficient_primary=float(decision["coefficient_primary"]),
        coefficient_candidate=float(decision["coefficient_candidate"]),
        external_scale=float(decision["external_scale"]),
        strictly_better=bool(decision["strictly_better"]),
        primary_val_f1=float(decision["primary_val_f1"]),
        candidate_val_f1=float(decision["candidate_val_f1"]),
        variant_f1=None, variant_metrics=None,
        source_arm="ALL", source_decision=str(path),
        strategy="inherited from same-dataset ALL validation decision",
        rule="WO_MCCD inherits ALL's external_scale for the same dataset "
             "and seed; no local primary_075/primary comparison",
    )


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
        raise ValueError(f"unsupported dataset for Run4 loader: {dataset_name!r}")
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


def evidence_variant_logits(logits, auxiliary, name):
    if name == "primary":
        return logits[0]
    if "z0" not in auxiliary or "evidence_mean" not in auxiliary:
        raise KeyError(f"evidence variant {name!r} requires an attention arm")
    z0 = auxiliary["z0"]
    if name == "primary_075":
        return z0 + 0.75 * auxiliary["evidence_mean"]
    if name == "control":
        return z0 + auxiliary["evidence_control_mean"]
    if name == "control_075":
        return z0 + 0.75 * auxiliary["evidence_control_mean"]
    if name == "net":
        return z0 + auxiliary["evidence_net_mean"]
    raise ValueError(f"unknown evidence variant: {name!r}")


@torch.no_grad()
def evaluate(model, loader, device, operating_point=None, per_image=False,
             loss_weights=None):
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
def evaluate_variants(model, loader, device, variants):
    """Evaluate multiple evidence combinations from a single forward pass."""
    model.eval()
    meters = {name: ConfuseMatrixMeter(n_class=2) for name in variants}
    for image, target in loader:
        image, target = image.to(device).float(), target.to(device).float()
        logits, auxiliary = model(
            image[:, :3], image[:, 3:], return_aux=True, return_controls=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite variant prediction")
        target_np = target.cpu().numpy()
        for name in variants:
            z = evidence_variant_logits(logits, auxiliary, name)
            if not torch.isfinite(z).all():
                raise FloatingPointError(f"non-finite evidence variant: {name}")
            prediction = (z > 0).long().cpu().numpy()
            meters[name].update_cm(pr=prediction, gt=target_np)
    return {name: meter.get_scores() for name, meter in meters.items()}


@torch.no_grad()
def evaluate_test_once(model, loader, device, external_scale=None,
                       loss_weights=None, operating_point=None):
    """One test pass for primary and calibrated evidence (same forward)."""
    model.eval()
    primary_meter = ConfuseMatrixMeter(n_class=2)
    calibrated_meter = (ConfuseMatrixMeter(n_class=2)
                        if external_scale is not None else None)
    losses, rows, calibrated_rows = [], [], []
    for image, target in loader:
        image, target = image.to(device).float(), target.to(device).float()
        logits, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
        if not all(torch.isfinite(x).all() for x in logits):
            raise FloatingPointError("non-finite test prediction")
        losses.append(float(loss_function(logits, target, loss_weights)))
        primary = logits[0]
        primary_prediction = primary > 0
        primary_meter.update_cm(
            pr=primary_prediction.long().cpu().numpy(), gt=target.cpu().numpy())
        if operating_point is not None:
            operating_point.update(
                primary.sigmoid().cpu().numpy(), target.cpu().numpy())
        if calibrated_meter is not None:
            calibrated = (auxiliary["z0"]
                          + float(external_scale) * auxiliary["evidence_mean"])
            if not torch.isfinite(calibrated).all():
                raise FloatingPointError("non-finite calibrated test prediction")
            calibrated_prediction = calibrated > 0
            calibrated_meter.update_cm(
                pr=calibrated_prediction.long().cpu().numpy(),
                gt=target.cpu().numpy())
        predicted = primary_prediction.cpu().numpy().astype(bool)
        truth = target.cpu().numpy().astype(bool)
        for offset in range(predicted.shape[0]):
            hit, real = predicted[offset, 0], truth[offset, 0]
            row = (len(rows), int((hit & real).sum()),
                   int((hit & ~real).sum()), int((~hit & real).sum()))
            rows.append(row)
            if calibrated_meter is not None:
                cal_hit = calibrated_prediction[offset, 0].cpu().numpy().astype(bool)
                real_row = truth[offset, 0]
                calibrated_rows.append(
                    (row[0], int((cal_hit & real_row).sum()),
                     int((cal_hit & ~real_row).sum()),
                     int((~cal_hit & real_row).sum())))
    loss = sum(losses) / max(len(losses), 1)
    primary_score = primary_meter.get_scores()
    calibrated_score = (calibrated_meter.get_scores()
                        if calibrated_meter is not None else None)
    return loss, primary_score, calibrated_score, rows, calibrated_rows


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
    parser.add_argument("--guide-weight", type=float, default=0.1)
    parser.add_argument("--evidence-weight", type=float, default=0.1)
    parser.add_argument("--deep-supervision-weights", type=float, nargs=4,
                        default=None,
                        help="z1/z2/z3/z4 weights; default per dataset recipe")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--use-ema", dest="use_ema", action="store_true",
                       default=None, help="enable EMA (default: SYSU only)")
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
    if args.guide_weight <= 0:
        raise SystemExit("guide weight must be positive")
    if args.evidence_weight < 0:
        raise SystemExit("evidence weight must be non-negative")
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
    use_ema = (dataset_name == "SYSU-CD-256") if args.use_ema is None else bool(args.use_ema)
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
    augmentation_counts = empty_augmentation_counts()
    augmentation_report = None

    arm = args.arm
    uses_mccd = arm in ("ALL", "WO_ATTN")
    uses_attention = arm in ("ALL", "WO_MCCD")
    uses_dualstream = arm != "BASE"

    model = CASANet(
        args.pretrained, arm=arm, attention_seed=args.attention_seed,
    ).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    optimizer = make_optimizer(model, encoder_lr_mult=encoder_lr_mult)
    active_weights = dict(
        guide=args.guide_weight if uses_attention else 0.0,
        evidence=args.evidence_weight if uses_attention else 0.0)
    config = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        seed=args.seed, attention_seed=args.attention_seed,
        max_steps_requested=args.max_steps, batch_size=args.batch_size,
        num_workers=args.num_workers,
        encoder_lr_mult=encoder_lr_mult,
        selection_split=args.selection_split,
        guide_weight=args.guide_weight, evidence_weight=args.evidence_weight,
        deep_supervision_weights=list(ds_weights),
        use_ema=use_ema, ema_decay=ema_decay,
        dataset=str(args.dataset_root), pretrained=args.pretrained,
    )
    module_config = dict(
        arm=arm,
        encoder="MobileNetV2; four scales 24/32/96/320 at 64/32/16/8",
        dualstream=build_module_config(arm),
        base_fusion=(
            dict(type="per-scale Conv2d(2c,64,1,bias=False)", params=60416)
            if arm == "BASE" else None),
        decoder=dict(name="DCR", only_decoder=True, deploy_foldable=True),
    )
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
            "ties prefer online over EMA, then later same-kind epoch"),
        selection_split=args.selection_split,
        independent_test=args.selection_split == "val",
        evaluation_starts_at_epoch=0, evaluation_split=args.selection_split,
        calibration_split="val", test_primary_threshold=0.5,
        preprocessing=dataset_config, label_threshold=128, deep_supervision=4,
        deep_supervision_weights=list(ds_weights),
        deep_supervision_keys=list(MAIN_DS_WEIGHT_KEYS),
        deep_supervision_objective="BCE + (1 - soft Dice) per scale, target hard label",
        guide_objective=GUIDE_OBJECTIVE if uses_attention else None,
        evidence_objective=EVIDENCE_OBJECTIVE if uses_attention else None,
        auxiliary_weights=active_weights,
        ema=dict(enabled=use_ema, decay=ema_decay, start_step=EMA_START_STEP,
                 applied_to="all floating parameters and buffers; integer buffers copy") if use_ema else dict(enabled=False),
        calibration=dict(
            candidate_external_scale=0.75, primary_coefficient=1.0,
            selection="ALL selects on val once; WO_MCCD inherits the same-dataset "
                      "ALL decision; test primary coefficient always 1.0, calibrated "
                      "result from the same forward"),
        module_config=module_config,
        deploy_policy=DEPLOY_POLICY, deploy_tolerance=2e-4,
        source_files=source_files(), dataset=str(args.dataset_root),
        pretrained=args.pretrained,
    )

    ema = None
    start_epoch, step, best_f1, best_epoch, best_weights = 0, 0, -1.0, -1, None
    best_kind = None
    previous_elapsed = 0.0
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["manifest"].get("config") != config:
            raise RuntimeError("checkpoint training configuration differs")
        manifest = checkpoint["manifest"]
        augmentation_counts = restore_augmentation_counts(
            checkpoint.get("augmentation_counts"))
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
        print(f"[RESUME] epoch={start_epoch} step={step} best_f1={best_f1:.6f}", flush=True)
    else:
        for parent in (args.output_dir, args.checkpoint_dir):
            (parent / "run_manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8")
            (parent / "arch.json").write_text(json.dumps(dict(
                arch="CASA-DualStream", protocol=PROTOCOL,
                dataset_name=dataset_name, arm=arm,
                use_mccd=uses_mccd, use_attention=uses_attention,
                use_dualstream=uses_dualstream, decoder="dcr", dim=64,
                propagation="MCCD-GP-R4" if uses_mccd else (
                    "plain-run3" if uses_dualstream else None),
                attention="GHPA-R4" if uses_attention else None,
                attention_seed=args.attention_seed,
                selection_split=args.selection_split,
                deep_supervision_weights=list(ds_weights),
                use_ema=use_ema, ema_decay=ema_decay if use_ema else None,
            ), indent=2), encoding="utf-8")

    evaluation_manifest = dict(
        protocol=PROTOCOL, dataset_name=dataset_name,
        deploy_verification=DEPLOY_POLICY, tolerance=2e-4,
        source_files=manifest["source_files"],
        selection_split=args.selection_split,
        independent_test=args.selection_split == "val", calibration_split="val",
        deep_supervision_weights=list(ds_weights),
        ema=manifest["ema"],
        test_backend="training settings restored after fold verification")
    (args.output_dir / "evaluation_manifest.json").write_text(
        json.dumps(evaluation_manifest, indent=2), encoding="utf-8")
    print(f"[PROTOCOL-VERSION] {PROTOCOL}", flush=True)
    print(f"[DATASET] {dataset_name}", flush=True)
    print(f"[AUGMENTATION-CONFIG] {json.dumps(dataset_config)}", flush=True)
    print(f"[GUIDE-OBJECTIVE] {GUIDE_OBJECTIVE if uses_attention else 'none'}", flush=True)
    print(f"[EVIDENCE-OBJECTIVE] {EVIDENCE_OBJECTIVE if uses_attention else 'none'}", flush=True)
    print(f"[DEEP-SUPERVISION-WEIGHTS] {list(ds_weights)}", flush=True)
    print(f"[EMA] enabled={use_ema} decay={ema_decay} start_step={EMA_START_STEP}", flush=True)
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
            if not all(torch.isfinite(x).all() for x in outputs):
                raise FloatingPointError(f"non-finite prediction at step {step}")
            loss, main_loss, auxiliary_loss = training_losses(
                outputs, auxiliary, target, active_weights, ds_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"),
                                            error_if_nonfinite=True, foreach=True)
            optimizer.step()
            step += 1
            if use_ema:
                if step == EMA_START_STEP:
                    ema = ModelEMA(model, ema_decay)
                elif step > EMA_START_STEP:
                    ema.update(model)
            epoch_loss += float(loss.detach())
            main_sum += float(main_loss.detach())
            auxiliary_sum += float(auxiliary_loss.detach())
            if "guide_logits" in auxiliary:
                guide_sum += float(guide_loss(auxiliary["guide_logits"], target).detach())
            if "evidence_logits" in auxiliary:
                evidence_sum += float(evidence_loss(
                    auxiliary["evidence_logits"], target).detach())
            if step % 100 == 0:
                print(f"[TRAIN] step={step}/{actual_steps} loss={float(loss.detach()):.5f} "
                      f"lr={lr:.8f} encoder_lr={lr * encoder_lr_mult:.8f}", flush=True)
        batches = len(train_loader)
        print(f"[TRAIN-EPOCH] epoch={epoch} loss={epoch_loss / batches:.6f} "
              f"main={main_sum / batches:.6f} auxiliary={auxiliary_sum / batches:.6f} "
              f"guide={guide_sum / batches:.6f} "
              f"evidence={evidence_sum / batches:.6f} lr={lr:.8f} "
              f"encoder_lr={lr * encoder_lr_mult:.8f}", flush=True)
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
        eval_loss, score, _ = evaluate(
            model, select_loader, device, loss_weights=ds_weights)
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
        best_updated = False
        for kind, candidate_score in candidates:
            if is_better_candidate(
                    candidate_score["F1"], kind, best_f1, best_kind):
                best_f1 = float(candidate_score["F1"])
                best_epoch = epoch
                best_kind = kind
                source_model = ema.module if kind == "ema" else model
                best_weights = _state_copy(source_model)
                best_updated = True
        print(f"[SELECTION] epoch={epoch} online_f1={score['F1']:.6f} "
              f"ema_f1={(candidates[1][1]['F1'] if len(candidates) > 1 else None)} "
              f"best_kind={best_kind} best_f1={best_f1:.6f} "
              f"updated={best_updated}", flush=True)
        save_checkpoint(dict(
            epoch=epoch + 1, step=step, model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            ema=ema.state_dict() if ema is not None else None,
            best_f1=best_f1, best_epoch=best_epoch, best_kind=best_kind,
            best_weights=best_weights, manifest=manifest,
            rng_state=rng_state(),
            loader_rng_state=train_loader.generator.get_state(),
            augmentation_counts=serialize_augmentation_counts(augmentation_counts),
            elapsed_seconds=previous_elapsed + time.time() - started,
        ), checkpoint_path)
        if best_updated:
            save_checkpoint(best_weights, args.checkpoint_dir / "best_model.pth")

    if best_weights is None:
        best_weights = _state_copy(model)
        best_epoch = epochs - 1
        best_kind = "online"
    if augmentation_report is None:
        augmentation_report = write_augmentation_report(
            augmentation_path, augmentation_counts,
            augmentation_counts["samples"], dataset_name)
    model.load_state_dict(best_weights)
    _, last_val_score, _ = evaluate(
        model, val_loader, device, loss_weights=ds_weights)
    if arm == "ALL":
        variant_names = ("primary", "primary_075", "control",
                         "control_075", "net")
        variant_scores = evaluate_variants(
            model, val_loader, device, variant_names)
        calibration_record, decision = build_all_calibration(
            dataset_name, args.seed, variant_scores)
        external_scale = calibration_record["external_scale"]
        decision_path = calibration_decision_path(args.output_dir, dataset_name)
        write_calibration_decision(decision_path, decision)
        calibration_record["source_decision"] = str(decision_path)
        print(f"[EVIDENCE-CALIBRATION] {json.dumps(calibration_record)}", flush=True)
    elif arm == "WO_MCCD":
        decision_path = calibration_decision_path(args.output_dir, dataset_name)
        decision = load_all_calibration_decision(
            decision_path, dataset_name, args.seed)
        external_scale = float(decision["external_scale"])
        calibration_record = inherited_calibration_record(
            decision, decision_path)
        print(f"[EVIDENCE-CALIBRATION-INHERIT] {json.dumps(calibration_record)}",
              flush=True)
    else:
        external_scale = None
        calibration_record = dict(
            split="val", external_scale=None, coefficient_primary=1.0,
            note="no attention evidence; only primary output is calibrated")
    image, _ = next(iter(val_loader))
    image = image[:1].to(device).float()
    deploy, deployment = verify_deployment(model, image)
    difference, disagreement = deployment["max_diff"], deployment["binary_disagreement"]
    (args.output_dir / "deploy_check.json").write_text(
        json.dumps(deployment, indent=2), encoding="utf-8")
    operating_point = ThresholdCounts()
    evaluate(deploy, val_loader, device, operating_point=operating_point,
             loss_weights=ds_weights)
    calibration = operating_point.summary()
    threshold = calibration["best"]["threshold"]
    secondary = ThresholdCounts([threshold])
    (test_loss, score, calibrated_score, per_image_rows,
     per_image_rows_calibrated) = evaluate_test_once(
        deploy, test_loader, device, external_scale=external_scale,
        loss_weights=ds_weights, operating_point=secondary)
    table = np.asarray(per_image_rows, dtype=np.int64)
    list_path = Path(args.dataset_root) / "list" / "test.txt"
    list_lines = list_path.read_text(encoding="utf-8").splitlines() if list_path.is_file() else []
    save_payload = dict(
        index=table[:, 0], tp=table[:, 1], fp=table[:, 2], fn=table[:, 3],
        dataset=str(Path(args.dataset_root).name), split="test",
        batch_size=args.batch_size, threshold=0.5,
        images=len(table), list_entries=len(list_lines), list_path=str(list_path),
        list_sha256=hashlib.sha256("\n".join(list_lines).encode("utf-8")).hexdigest(),
        protocol=PROTOCOL, seed=args.seed, arm=arm,
        selection_split=args.selection_split,
        external_scale=(float(external_scale) if external_scale is not None else -1.0),
        calibrated_present=bool(per_image_rows_calibrated))
    if per_image_rows_calibrated:
        calibrated_table = np.asarray(per_image_rows_calibrated, dtype=np.int64)
        save_payload.update(
            index_calibrated=calibrated_table[:, 0],
            tp_calibrated=calibrated_table[:, 1],
            fp_calibrated=calibrated_table[:, 2],
            fn_calibrated=calibrated_table[:, 3])
    np.savez(args.output_dir / "per_image_cm.npz", **save_payload)
    print(f"[PER-IMAGE-CM] {len(table)} images -> per_image_cm.npz "
          f"(list {len(list_lines)} entries)", flush=True)
    (args.output_dir / "operating_point.json").write_text(json.dumps(dict(
        selection_split=args.selection_split, calibration_split="val",
        best_epoch=best_epoch, best_selection_source=best_kind,
        external_scale=external_scale, evidence_calibration=calibration_record,
        validation=calibration,
        test_calibrated=secondary.curve()[0]), indent=2), encoding="utf-8")
    evaluation_manifest.update(dict(
        best_selection_source=best_kind, external_scale=external_scale,
        evidence_calibration=calibration_record))
    (args.output_dir / "evaluation_manifest.json").write_text(
        json.dumps(evaluation_manifest, indent=2), encoding="utf-8")
    deploy_params = sum(p.numel() for p in deploy.parameters()) / 1e6
    elapsed_seconds = previous_elapsed + time.time() - started
    result = dict(
        protocol=PROTOCOL, dataset_name=dataset_name, arm=arm,
        mccd=uses_mccd, attention=uses_attention,
        dualstream=uses_dualstream, decoder="dcr",
        module="dualstream" if uses_dualstream else "encoder",
        evidence_weight=args.evidence_weight,
        deep_supervision_weights=list(ds_weights),
        best_selection_source=best_kind,
        metrics=score, calibrated_metrics=calibrated_score,
        best_epoch=best_epoch, selection_split=args.selection_split,
        independent_test=args.selection_split == "val", best_selection_f1=best_f1,
        last_val_f1=last_val_score["F1"], calibration_split="val",
        test_threshold=0.5, test_calibrated=secondary.curve()[0],
        external_scale=external_scale,
        evidence_calibration=calibration_record,
        optimizer_steps=step, test_loss=test_loss, total_params_m=params,
        deploy_params_m=deploy_params, elapsed_seconds=elapsed_seconds,
        deploy_verification=DEPLOY_POLICY, deploy_max_diff=difference,
        deploy_binary_disagreement=disagreement,
        ema=manifest["ema"],
        augmentation=augmentation_report,
    )
    (args.output_dir / "result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    peak_memory = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else 0.0
    print("=== TEST RESULTS ===", flush=True)
    print(f"[MODE] casa_dualstream_run4_{arm}", flush=True)
    print(f"[DATASET] {dataset_name}", flush=True)
    print(f"[TOTAL-PARAMS] {deploy_params:.6f} M", flush=True)
    print(f"[TRAINABLE-PARAMS] {params:.6f} M", flush=True)
    print(f"Recall={score['recall']:.6f} | Precision={score['precision']:.6f} | "
          f"OA={score['OA']:.6f} | F1={score['F1']:.6f} | IoU={score['IoU']:.6f} | "
          f"Kappa={score['Kappa']:.6f}", flush=True)
    if calibrated_score is not None:
        print(f"[CALIBRATED-TEST] {json.dumps(calibrated_score)}", flush=True)
    print(f"[SELECTION-SOURCE] {best_kind}", flush=True)
    print(f"[EVIDENCE-CALIBRATION] scale={external_scale} "
          f"val_primary_f1={calibration_record.get('primary_val_f1')} "
          f"val_candidate_f1={calibration_record.get('candidate_val_f1')}", flush=True)
    print(f"[BEST-EPOCH] {best_epoch}", flush=True)
    print(f"[DEPLOY-CHECK] maxdiff={difference:.3e} "
          f"binary_disagreement={disagreement}", flush=True)
    print(f"[TIME-SCOPE] complete_run", flush=True)
    print(f"[TIME] {elapsed_seconds:.1f}s [PEAK-MEMORY] {peak_memory:.0f} MiB", flush=True)
    print("=== END TEST RESULTS ===", flush=True)


if __name__ == "__main__":
    main()
