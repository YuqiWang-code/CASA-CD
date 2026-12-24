"""Run7 preflight: runtime snapshot, audit/tests, data smoke, fold checks.

Run7 has seven job labels (B/B_R/L/E/E_R/H/H_R) and eight planned jobs over
LEVIR/SYSU.  This script validates the staged runtime, runs the local tests and
validate.py, then performs bounded CPU or CUDA smoke checks:
  * one optimizer step for each planned job with its exact rank weight;
  * one real/fixture val batch through evaluate_test_once + per-image manifest;
  * deployment folding checks for all seven labels on both datasets.

A readiness record made with synthetic fixtures or CPU devices is LOCAL-ONLY;
pipeline.py refuses it.  Only real data + CUDA smoke/fold can set server_ready.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import config as C

# Pin CUDA-visible devices before importing torch: this script works only on
# the authorized Run7 GPU(s), even when the caller forgot to export the mask.
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in C.GPUS)

import torch  # noqa: E402

_DEFAULT_SOURCE_MODELS = Path("/home/yqwang/projects/CASA-CD/models")
if "DUAL_SOURCE_MODELS" not in os.environ and not _DEFAULT_SOURCE_MODELS.is_dir():
    _DEFAULT_SOURCE_MODELS = Path(__file__).resolve().parents[3] / "models"
SOURCE_MODELS = Path(os.environ.get(
    "DUAL_SOURCE_MODELS", str(_DEFAULT_SOURCE_MODELS)))
RUNTIME_MODELS = Path(C.RUNTIME / "models")
MODELS = RUNTIME_MODELS if RUNTIME_MODELS.is_dir() else SOURCE_MODELS
sys.path.insert(0, str(MODELS))

from model.casa_net import CASANet  # noqa: E402
from train_CASA import (  # noqa: E402
    BASE_LR, CROP_BRANCH_KEYS, DEEP_SUPERVISION_KEYS,
    DEEP_SUPERVISION_WEIGHTS, DEPLOY_POLICY, ENCODER_LR_MULT, ModelEMA,
    RANK_OBJECTIVE, build_module_config, evaluate_test_once, learning_rate,
    load_per_image_cm, make_loader, make_optimizer, per_image_cm_array,
    per_image_cm_summary, save_per_image_cm, training_losses,
    update_learning_rate, verify_deployment, write_evaluation_manifest,
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def count(model):
    return sum(p.numel() for p in model.parameters())


def pretrained_for(source):
    """Formal data preflight must load the ImageNet weights."""
    if source == "synthetic_fixture":
        return None
    if not C.PRETRAINED.is_file():
        raise SystemExit(
            f"formal preflight requires pretrained weights: {C.PRETRAINED}")
    return str(C.PRETRAINED)


MODEL_SUFFIXES = {".py", ".md", ".txt"}
SCRIPT_SUFFIXES = {".py", ".md", ".txt", ".sh"}
RUN7_SCRIPT_REL = Path("train_scripts") / "CASA-DualStream" / "Run7"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[3]),
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _fingerprint_runtime():
    """Full SHA-256 map matching bootstrap.py's runtime_manifest schema."""
    files = {}
    for path in sorted(RUNTIME_MODELS.rglob("*")):
        if (path.is_file() and "__pycache__" not in path.parts
                and path.suffix in MODEL_SUFFIXES):
            files[f"models/{path.relative_to(RUNTIME_MODELS).as_posix()}"] = (
                _digest(path))
    runtime_scripts = C.RUNTIME / RUN7_SCRIPT_REL
    if runtime_scripts.is_dir():
        for path in sorted(runtime_scripts.iterdir()):
            if path.is_file() and path.suffix in SCRIPT_SUFFIXES:
                files[f"{RUN7_SCRIPT_REL.as_posix()}/{path.name}"] = _digest(path)
    return files


def build_runtime():
    """Verify a staged runtime or copy and fingerprint an unstaged tree."""
    manifest_path = C.ROOT / "runtime_manifest.json"
    if RUNTIME_MODELS.is_dir() and not manifest_path.is_file():
        raise SystemExit(
            f"staged runtime is missing {manifest_path}; refusing to trust it")
    if RUNTIME_MODELS.is_dir():
        source, mode = RUNTIME_MODELS, "staged"
    else:
        source, mode = SOURCE_MODELS, "copied"
        if not source.is_dir():
            raise SystemExit(f"no staged runtime and no source tree at {source}")
        if manifest_path.is_file():
            raise SystemExit(
                f"{manifest_path} exists without a staged runtime; refusing to "
                "overwrite an existing runtime manifest")
        shutil.copytree(source, RUNTIME_MODELS,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        runtime_scripts = C.RUNTIME / RUN7_SCRIPT_REL
        runtime_scripts.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(C.SCRIPTS, runtime_scripts,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if mode == "staged":
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = existing["files"]
            recorded_count = existing.get("count")
        except (ValueError, KeyError, TypeError) as error:
            raise SystemExit(
                f"existing runtime manifest is invalid: {manifest_path}: {error}")
        if existing.get("protocol") != C.PROTOCOL:
            raise SystemExit(
                f"existing runtime manifest protocol differs: "
                f"{existing.get('protocol')!r} != {C.PROTOCOL!r}")
        if not isinstance(files, dict) or recorded_count != len(files):
            raise SystemExit(
                f"existing runtime manifest has invalid files: {manifest_path}")
        current = _fingerprint_runtime()
        if current != files:
            missing = sorted(set(files) - set(current))
            extra = sorted(set(current) - set(files))
            changed = sorted(
                path for path in set(files) & set(current)
                if files[path] != current[path])
            raise SystemExit(
                "staged runtime does not match runtime_manifest.json: "
                f"missing={missing[:5]} extra={extra[:5]} "
                f"changed={changed[:5]} "
                f"(total missing={len(missing)}, extra={len(extra)}, "
                f"changed={len(changed)})")
        print(f"[PREPARE] runtime staged: verified runtime_manifest.json "
              f"({len(current)} files) -> {manifest_path}")
        return current
    files = _fingerprint_runtime()
    write(manifest_path, dict(
        protocol=C.PROTOCOL, base_commit=_base_commit(),
        files=files, count=len(files)))
    print(f"[PREPARE] runtime {mode}: {len(files)} files -> {C.RUNTIME}")
    return files


def run_local_tests():
    for name in ("test_CASA.py", "test_data_pipeline.py"):
        path = MODELS / name
        if not path.is_file():
            raise SystemExit(f"missing required unit test: {path}")
        subprocess.run([sys.executable, str(path)], check=True, cwd=str(MODELS))
        print(f"[PREPARE] test {name} passed")


SPLITS = ("train", "val", "test")


def _layout_ok(root):
    if not all((root / folder).is_dir() for folder in ("A", "B", "label")):
        return False
    for split in SPLITS:
        path = root / "list" / f"{split}.txt"
        if not path.is_file() or not path.read_text(encoding="utf-8").strip():
            return False
    return True


def _write_fixture(root, dataset_name):
    """Write a tiny A/B/label/list fixture in the official on-disk layout."""
    if root.exists():
        shutil.rmtree(root)
    for folder in ("A", "B", "label", "list"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(C.SEED)
    for _split_index, split in enumerate(SPLITS):
        names = []
        for index in range(2):
            name = f"{split}_{index}.png"
            first = rng.randint(0, 256, (256, 256, 3), dtype=np.uint8)
            second = rng.randint(0, 256, (256, 256, 3), dtype=np.uint8)
            target = np.zeros((256, 256), dtype=np.uint8)
            target[48 + 16 * index:112 + 16 * index, 32:96 + 32 * index] = 255
            if index == 1:
                second[:] = first
                second[112:176, 96:160] = 220
                target[:, :] = 0
                target[112:176, 96:160] = 255
            cv2.imwrite(str(root / "A" / name),
                        cv2.cvtColor(first, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(root / "B" / name),
                        cv2.cvtColor(second, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(root / "label" / name), target)
            names.append(name)
        (root / "list" / f"{split}.txt").write_text(
            "\n".join(names) + "\n", encoding="utf-8")
    print(f"[PREPARE] synthetic fixture written for local wiring check: "
          f"{dataset_name} -> {root}")


def _layout_summary(root, dataset_name, source):
    counts = {}
    files_checked = 0
    for split in SPLITS:
        names = [
            line.strip() for line in
            (root / "list" / f"{split}.txt").read_text(
                encoding="utf-8").splitlines()
            if line.strip()]
        if not names:
            raise SystemExit(
                f"empty split list: {root / 'list' / (split + '.txt')}")
        checked = sorted({names[0], names[-1], names[len(names) // 2]})
        for name in checked:
            for folder in ("A", "B", "label"):
                path = root / folder / name
                if not path.is_file():
                    raise SystemExit(f"missing dataset file: {path}")
                files_checked += 1
        counts[split] = len(names)
    return dict(root=str(root), dataset=dataset_name, source=source,
                samples=counts, files_checked=files_checked)


def _dataset_root(dataset_name, allow_synthetic):
    root = C.DATA / dataset_name
    if _layout_ok(root):
        return root, "real", _layout_summary(root, dataset_name, "real")
    if not allow_synthetic:
        raise SystemExit(
            f"real dataset is missing or incomplete: {root} "
            "(expected A/, B/, label/ and non-empty list/{train,val,test}.txt); "
            "for local CPU wiring validation only, pass --allow-synthetic-data")
    fixture = C.ROOT / "preflight_fixture" / dataset_name
    _write_fixture(fixture, dataset_name)
    if not _layout_ok(fixture):
        raise SystemExit(f"failed to build fixture dataset: {fixture}")
    return fixture, "synthetic_fixture", _layout_summary(
        fixture, dataset_name, "synthetic_fixture")


def load_data_batches(dataset_name, root, source, device_name):
    """Load the first real/fixture batch of each split without full epochs."""
    batch_size = 2
    random.seed(C.SEED)
    np.random.seed(C.SEED)
    torch.manual_seed(C.SEED)
    train_loader = make_loader(
        root, "train", batch_size=batch_size, workers=0, seed=C.SEED,
        dataset_name=dataset_name, track_branches=True)
    val_loader = make_loader(
        root, "val", batch_size=batch_size, workers=0, seed=C.SEED + 1,
        dataset_name=dataset_name, track_branches=False)
    test_loader = make_loader(
        root, "test", batch_size=batch_size, workers=0, seed=C.SEED + 2,
        dataset_name=dataset_name, track_branches=False)
    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    test_batch = next(iter(test_loader))
    images, target, crop_tags, photo_tags, before_fg, after_fg = train_batch
    if images.shape[1:] != (6, 256, 256) or target.shape[1:] != (1, 256, 256):
        raise SystemExit(
            f"unexpected data shapes for {dataset_name}: "
            f"image={tuple(images.shape)} target={tuple(target.shape)}")
    test_images, test_target = test_batch
    if (test_images.shape[1:] != (6, 256, 256)
            or test_target.shape[1:] != (1, 256, 256)):
        raise SystemExit(
            f"unexpected test entry shapes for {dataset_name}: "
            f"image={tuple(test_images.shape)} target={tuple(test_target.shape)}")
    if not bool(torch.isfinite(test_images.float()).all()):
        raise SystemExit(f"non-finite test entry batch for {dataset_name}")
    if not set(crop_tags) <= set(CROP_BRANCH_KEYS):
        raise SystemExit(f"unknown crop branch tags: {crop_tags}")
    from train_CASA import PHOTO_BRANCH_KEYS  # noqa: E402
    if not set(photo_tags) <= set(PHOTO_BRANCH_KEYS):
        raise SystemExit(f"unknown photo branch tags: {photo_tags}")
    dataset = train_loader.dataset
    if sum(dataset.crop_branch.counts.values()) != len(crop_tags):
        raise SystemExit(f"crop branch count mismatch for {dataset_name}")
    if sum(dataset.photo_branch.counts.values()) != len(photo_tags):
        raise SystemExit(f"photo branch count mismatch for {dataset_name}")
    report = dict(
        dataset=dataset_name, source=source, batch_size=batch_size,
        device=device_name,
        first_batch=dict(
            images=list(images.shape), target=list(target.shape),
            crop_tags=list(crop_tags), photo_tags=list(photo_tags),
            crop_branch_counts=dict(dataset.crop_branch.counts),
            photo_branch_counts=dict(dataset.photo_branch.counts),
            crop_before_fg=[float(x) for x in before_fg.tolist()],
            crop_after_fg=[float(x) for x in after_fg.tolist()]),
        test_entry=dict(
            images=list(test_images.shape), target=list(test_target.shape),
            finite=bool(torch.isfinite(test_images.float()).all())))
    return dict(train=train_batch, val=val_batch, test=test_batch,
                loaders=dict(train=train_loader, val=val_loader,
                             test=test_loader),
                report=report, root=str(root))


def _one_batch(loader):
    for batch in loader:
        return batch
    raise RuntimeError("loader produced no batches")


def _grad_nonzero(parameter):
    return (parameter.grad is not None
            and bool(torch.isfinite(parameter.grad).all())
            and torch.count_nonzero(parameter.grad).item() > 0)


def _interaction_bypass(model, images, arm):
    """Compare the updated model with its learned interaction residual gated off."""
    if arm == "B":
        return True, 0.0
    with torch.no_grad():
        full = model(images[:, :3], images[:, 3:], return_aux=True)[0]
    saved = []
    try:
        with torch.no_grad():
            for interaction in model.interactions.values():
                w_ctx = getattr(interaction, "w_ctx", None)
                parameters = [interaction.w_loc.weight]
                if w_ctx is not None:
                    parameters.append(w_ctx.weight)
                for parameter in parameters:
                    if parameter is None:
                        continue
                    saved.append((parameter, parameter.detach().clone()))
                    parameter.zero_()
            bypassed = model(images[:, :3], images[:, 3:], return_aux=True)[0]
    finally:
        with torch.no_grad():
            for parameter, value in saved:
                parameter.copy_(value)
    diff = max(float((a - b).abs().max()) for a, b in zip(full, bypassed))
    if not torch.isfinite(torch.tensor(diff)) or diff <= 0.0:
        raise RuntimeError(f"updated interaction bypass is a no-op: diff={diff}")
    return True, diff


def smoke(job, dataset_name, batch, source="synthetic_fixture",
          device_name="cpu"):
    """One real/fixture-data training step for one planned Run7 job."""
    device = torch.device(device_name)
    model_arm = C.model_arm(job)
    rank_weight = C.rank_weight(job)
    torch.manual_seed(C.seed_for(job))
    pretrained = pretrained_for(source)
    model = CASANet(
        pretrained, arm=model_arm,
        interaction_seed=C.seed_for(job)).to(device).train()
    module_config = build_module_config(model_arm, rank_weight)
    encoder_lr_mult = float(ENCODER_LR_MULT[dataset_name])
    optimizer = make_optimizer(model, encoder_lr_mult=encoder_lr_mult)
    scheduled_base_lr = learning_rate(BASE_LR, 0, C.max_steps(dataset_name))
    update_learning_rate(optimizer, scheduled_base_lr)
    group_lrs = {group["group_name"]: float(group["lr"])
                 for group in optimizer.param_groups}
    if abs(group_lrs["encoder"] - scheduled_base_lr * encoder_lr_mult) > 1e-12:
        raise RuntimeError("preflight encoder learning-rate schedule mismatch")
    if abs(group_lrs["body"] - scheduled_base_lr) > 1e-12:
        raise RuntimeError("preflight body learning-rate schedule mismatch")
    _image, _target, _crop_tags, _photo_tags, _before, _after = batch
    images = _image.to(device).float()
    target = _target.to(device).float()
    logits, _aux = model(images[:, :3], images[:, 3:], return_aux=True)
    deep_weights = list(DEEP_SUPERVISION_WEIGHTS[dataset_name])
    loss, segmentation_loss, rank_loss = training_losses(
        logits, target, deep_weights, rank_weight)
    if not all(torch.isfinite(value).all()
               for value in (loss, segmentation_loss, rank_loss)):
        raise RuntimeError(f"non-finite smoke loss for {job}/{dataset_name}")
    if rank_weight == 0.0 and float(rank_loss.detach()) != 0.0:
        raise RuntimeError(f"disabled ranking loss is nonzero for {job}")
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(
                f"missing/non-finite smoke gradient for {job}/{dataset_name}: {name}")
        if parameter.requires_grad and parameter.grad.abs().sum().item() == 0.0:
            # Some zero-initialized interaction gates intentionally receive zero
            # gradient on the first synthetic batch; the validation audit checks
            # the required replaced-layer gradients explicitly.
            continue
    optimizer.step()
    ema = ModelEMA(model)
    ema.update(model)
    for value in ema.state_dict().values():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise RuntimeError(f"non-finite EMA state for {job}/{dataset_name}")

    # P0-3: check gradients on a second backward pass through the updated
    # interactions, then evaluate bypass and deployment folding on this same
    # updated model (not a fresh zero-gate initialization).
    optimizer.zero_grad()
    model.train()
    logits2, _aux2 = model(images[:, :3], images[:, 3:], return_aux=True)
    loss2, segmentation2, rank2 = training_losses(
        logits2, target, deep_weights, rank_weight)
    if not all(torch.isfinite(value).all()
               for value in (loss2, segmentation2, rank2)):
        raise RuntimeError(
            f"non-finite second smoke loss for {job}/{dataset_name}")
    loss2.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise RuntimeError(
                f"non-finite second smoke gradient for {job}/{dataset_name}: {name}")
    if model_arm != "B":
        for stage, interaction in model.interactions.items():
            required = [
                ("phi1.conv.weight", interaction.phi1.conv.weight),
                ("phi3.conv.weight", interaction.phi3.conv.weight),
                ("w_loc.weight", interaction.w_loc.weight),
            ]
            if model_arm in ("E", "H"):
                required.extend([
                    ("w_m.weight", interaction.w_m.weight),
                    ("w_ctx.weight", interaction.w_ctx.weight),
                ])
            for name, parameter in required:
                if not _grad_nonzero(parameter):
                    raise RuntimeError(
                        f"missing/nonzero gradient after update for "
                        f"{job}/{dataset_name} {stage}.{name}")
    gradient_checks = True
    model.eval()
    updated_deploy, updated_report = verify_deployment(
        model, images.to(device).float())
    updated_deployable = count(updated_deploy)
    if updated_deployable != C.DEPLOY_PARAMS[job]:
        raise RuntimeError(
            f"updated deploy parameter mismatch for {job}: "
            f"{updated_deployable} != {C.DEPLOY_PARAMS[job]}")
    if (float(updated_report["max_diff"]) > 2e-4
            or int(updated_report["binary_disagreement"]) != 0):
        raise RuntimeError(f"updated deployment fold failed for {job}")
    bypass_passed, bypass_diff = _interaction_bypass(
        model, images.to(device).float(), model_arm)
    model.train()

    deploy = CASANet(
        None, arm=model_arm,
        interaction_seed=C.seed_for(job)).eval().switch_to_deploy()
    trainable = count(model)
    deployable = count(deploy)
    payload = dict(
        arm=job, job=job, model_arm=model_arm, dataset=dataset_name,
        rank_weight=rank_weight,
        rank_objective=(RANK_OBJECTIVE if rank_weight > 0.0 else None),
        loss_objective=module_config["loss_objective"],
        module_config=module_config, seed=C.seed_for(job),
        encoder_lr_mult=encoder_lr_mult,
        deep_supervision_weights=deep_weights,
        device=device_name, optimizer_steps=1,
        loss=float(loss.detach()),
        segmentation_loss=float(segmentation_loss.detach()),
        rank_loss=float(rank_loss.detach()),
        scheduled_base_lr=float(scheduled_base_lr),
        optimizer_group_lrs=group_lrs, pretrained=pretrained,
        ema_step=True, trainable_params=trainable,
        deploy_params=deployable, optimizer_steps_completed=1,
        second_loss=float(loss2.detach()),
        gradient_checks=gradient_checks,
        updated_deploy_max_diff=float(updated_report["max_diff"]),
        updated_deploy_per_scale_max_diff=list(
            updated_report["per_scale_max_diff"]),
        updated_deploy_binary_disagreement=int(
            updated_report["binary_disagreement"]),
        updated_deploy_params=updated_deployable,
        interaction_bypass_passed=bool(bypass_passed),
        interaction_bypass_max_diff=float(bypass_diff))
    if trainable != C.TRAINABLE_PARAMS[job]:
        raise RuntimeError(f"trainable parameter mismatch for {job}: "
                           f"{trainable} != {C.TRAINABLE_PARAMS[job]}")
    if deployable != C.DEPLOY_PARAMS[job]:
        raise RuntimeError(f"deploy parameter mismatch for {job}: "
                           f"{deployable} != {C.DEPLOY_PARAMS[job]}")
    print(f"[PREPARE] smoke {job}/{dataset_name} (arm {model_arm}, r={rank_weight}) "
           f"on {device_name}: loss={loss.item():.4f} "
           f"seg={segmentation_loss.item():.4f} rank={rank_loss.item():.4f} "
           f"params={trainable}/{deployable} "
           f"updated_fold={updated_report['max_diff']:.3e} "
           f"bypass_diff={bypass_diff:.3e}")
    del model, deploy, ema, images, target, logits, _aux, updated_deploy
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _one_batch_wrapper(loader):
    """Feed only one batch to evaluate_test_once for bounded preflight time."""
    class _FirstBatch:
        def __iter__(self):
            for batch in loader:
                yield batch
                break
    return _FirstBatch()


def _evaluation_job(dataset_name):
    """Preflight evaluation uses the highest-priority job for this dataset."""
    for job, dataset in C.experiments():
        if dataset == dataset_name:
            return job
    raise RuntimeError(f"no experimental job for {dataset_name}")


def evaluate_smoke(dataset_name, root, val_loader, source, device_name,
                   output_dir):
    """Check val-first-batch metrics/per-image artifacts and test entry only."""
    device = torch.device(device_name)
    job = _evaluation_job(dataset_name)
    model_arm = C.model_arm(job)
    rank_weight = C.rank_weight(job)
    torch.manual_seed(C.seed_for(job))
    pretrained = pretrained_for(source)
    model = CASANet(
        pretrained, arm=model_arm,
        interaction_seed=C.seed_for(job)).to(device).eval()
    loss, score, rows = evaluate_test_once(
        model, _one_batch_wrapper(val_loader), device,
        loss_weights=list(DEEP_SUPERVISION_WEIGHTS[dataset_name]))
    if not rows or not torch.isfinite(torch.tensor(loss)):
        raise SystemExit(f"evaluation smoke failed for {dataset_name}")
    table = per_image_cm_array(rows)
    summary = per_image_cm_summary(table)
    for key in ("precision", "recall", "F1"):
        summary_key = "f1" if key == "F1" else key
        if abs(float(score[key]) - summary[summary_key]) > 2e-6:
            raise RuntimeError(
                f"preflight per-image {summary_key} {summary[summary_key]} "
                f"!= metric {key} {score[key]} for {dataset_name}")
    output_dir = Path(output_dir)
    save_per_image_cm(
        output_dir, rows, root, split="val", batch_size=len(table),
        threshold=0.5, seed=C.seed_for(job), arm=model_arm,
        rank_weight=rank_weight, selection_split=C.SELECTION)
    loaded_table, metadata = load_per_image_cm(output_dir / "per_image_cm.npz")
    if not np.array_equal(loaded_table, table):
        raise RuntimeError(f"per-image CM readback mismatch for {dataset_name}")
    loaded_summary = per_image_cm_summary(loaded_table)
    if loaded_summary != summary:
        raise RuntimeError(f"per-image summary readback mismatch for {dataset_name}")
    manifest = dict(
        protocol=C.PROTOCOL, dataset_name=dataset_name, arm=model_arm,
        rank_weight=rank_weight,
        rank_objective=(RANK_OBJECTIVE if rank_weight > 0.0 else None),
        deploy_verification=DEPLOY_POLICY, tolerance=2e-4,
        source_files=["preflight:val_first_batch"],
        selection_split=C.SELECTION,
        independent_test=C.SELECTION == "val",
        test_primary_threshold=0.5,
        deep_supervision_weights=list(DEEP_SUPERVISION_WEIGHTS[dataset_name]),
        deep_supervision_keys=list(DEEP_SUPERVISION_KEYS),
        ema=dict(enabled=False, artifact="preflight-first-val-batch-only"),
        model_selection_note=("preflight only; no checkpoint selection"),
        artifact_split="val", preflight_only=True, dataset_root=str(root),
        data_source=source, per_image_summary=summary,
        test_entry_checked_only=True)
    write_evaluation_manifest(output_dir / "evaluation_manifest.json", manifest)
    loaded_manifest = json.loads(
        (output_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
    if loaded_manifest != manifest:
        raise RuntimeError(f"evaluation manifest readback mismatch for {dataset_name}")
    if (metadata.get("split") != "val"
            or metadata.get("dataset") != dataset_name
            or metadata.get("protocol") != C.PROTOCOL
            or metadata.get("arm") != model_arm
            or abs(float(metadata.get("rank_weight")) - rank_weight) > 1e-12):
        raise RuntimeError(f"per-image metadata mismatch for {dataset_name}")
    row = dict(
        dataset=dataset_name, job=job, model_arm=model_arm,
        rank_weight=rank_weight, loss=float(loss), rows=len(table),
        per_image_tp_fp_fn=[[int(item[1]), int(item[2]), int(item[3])]
                            for item in rows],
        per_image_summary=summary,
        per_image_npz=str(output_dir / "per_image_cm.npz"),
        evaluation_manifest=str(output_dir / "evaluation_manifest.json"),
        f1=float(score["F1"]), precision=float(score["precision"]),
        recall=float(score["recall"]))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def fold_on_device(device_name, image_batch, source="synthetic_fixture"):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA folding but no device is visible")
    pretrained = pretrained_for(source)
    image = image_batch.to(device).float()
    report = {}
    cache = {}
    for job in C.ARM_ORDER:
        model_arm = C.model_arm(job)
        if model_arm not in cache:
            torch.manual_seed(C.seed_for(job))
            model = CASANet(
                pretrained, arm=model_arm,
                interaction_seed=C.seed_for(job)).to(device).eval()
            if count(model) != C.TRAINABLE_PARAMS[job]:
                raise RuntimeError(f"fold model parameter mismatch for {job}")
            folded, verification = verify_deployment(model, image)
            if count(folded) != C.DEPLOY_PARAMS[job]:
                raise RuntimeError(f"folded parameter mismatch for {job}: "
                                   f"{count(folded)} != {C.DEPLOY_PARAMS[job]}")
            cache[model_arm] = dict(
                model_arm=model_arm,
                max_diff=verification["max_diff"],
                per_scale_max_diff=verification["per_scale_max_diff"],
                deploy_params=count(folded),
                binary_diff=verification["binary_disagreement"])
            del model, folded, verification
        report[job] = dict(cache[model_arm])
        assert report[job]["max_diff"] == max(report[job]["per_scale_max_diff"])
        assert report[job]["max_diff"] <= 2e-4, (job, report[job]["max_diff"])
        assert report[job]["binary_diff"] == 0, (job, report[job]["binary_diff"])
        print(f"[PREPARE] fold {job}/{model_arm} on {device_name}: "
              f"maxdiff={report[job]['max_diff']:.3e} "
              f"binary={report[job]['binary_diff']}")
    del image
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def gpu_total_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={C.GPUS[0]}", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"], text=True).strip()
        return int(out.splitlines()[0])
    except Exception:
        return 32607


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-device",
                        default=os.environ.get("DUAL_FOLD_DEVICE", "cpu"))
    parser.add_argument("--smoke-device", default=None)
    parser.add_argument("--allow-synthetic-data", action="store_true",
                        help="local CPU wiring check only; never enables server-ready readiness")
    parser.add_argument("--skip-runtime", action="store_true")
    args = parser.parse_args()
    smoke_device = args.smoke_device or args.fold_device
    torch.set_num_threads(4)
    C.ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_runtime:
        build_runtime()
    runtime_prepared = not args.skip_runtime
    subprocess.run([sys.executable, str(C.SCRIPTS / "validate.py")], check=True)
    run_local_tests()
    datasets = []
    loaded = {}
    for dataset_name in C.DATASETS:
        root, source, layout = _dataset_root(
            dataset_name, args.allow_synthetic_data)
        batch_pack = load_data_batches(
            dataset_name, root, source, smoke_device)
        batch_pack["source"] = source
        datasets.append(dict(layout=layout, smoke=batch_pack["report"],
                             source=source))
        loaded[dataset_name] = batch_pack
    # pipeline.validate_readiness expects exactly the eight planned (job,
    # dataset) pairs, not the full 7 labels x 2 datasets cross product.
    results = [
        smoke(job, dataset_name, loaded[dataset_name]["train"],
              loaded[dataset_name]["source"], smoke_device)
        for job, dataset_name in C.experiments()]
    preflight_root = C.ROOT / "preflight_artifacts"
    evaluations = [
        evaluate_smoke(
            dataset_name, loaded[dataset_name]["root"],
            loaded[dataset_name]["loaders"]["val"],
            loaded[dataset_name]["source"], smoke_device,
            preflight_root / dataset_name)
        for dataset_name in C.DATASETS]
    folds = {
        dataset_name: fold_on_device(
            args.fold_device, loaded[dataset_name]["val"][0],
            loaded[dataset_name]["source"])
        for dataset_name in C.DATASETS}
    real_data_checked = all(
        item["layout"]["source"] == "real" for item in datasets)
    per_image_checked = all(
        item["rows"] > 0
        and len(item["per_image_tp_fp_fn"]) == item["rows"]
        and all(len(row) == 3 and all(value >= 0 for value in row)
                for row in item["per_image_tp_fp_fn"])
        and all(item[key]
                for key in ("per_image_summary", "evaluation_manifest",
                            "per_image_npz"))
        for item in evaluations)
    gradient_checks = all(bool(item.get("gradient_checks")) for item in results)
    noop_guards = all(
        bool(item.get("interaction_bypass_passed"))
        if C.model_arm(item.get("arm")) != "B" else True
        for item in results)
    updated_folding_ok = all(
        item.get("updated_deploy_max_diff") is not None
        and float(item["updated_deploy_max_diff"]) <= 2e-4
        and item.get("updated_deploy_binary_disagreement") == 0
        for item in results)
    server_ready = (
        real_data_checked
        and smoke_device.startswith("cuda")
        and args.fold_device.startswith("cuda")
        and runtime_prepared
        and updated_folding_ok
        and gradient_checks
        and noop_guards)
    total = gpu_total_mib()
    schedule = dict(
        protocol=C.PROTOCOL, slots_per_gpu=C.SLOTS,
        free_headroom_mib=C.HEADROOM,
        gpu_budget_mib={str(gpu): total - C.HEADROOM for gpu in C.GPUS},
        variant_reserved_mib={job: C.reservation_mib(job)
                              for job in C.ARM_ORDER})
    write(C.ROOT / "scheduling.json", schedule)
    readiness = dict(
        protocol=C.PROTOCOL, passed=True,
        selection_split=C.SELECTION,
        independent_test=C.SELECTION == "val",
        arms=list(C.ARM_ORDER), gpus=list(C.GPUS), slots=C.SLOTS,
        datasets=list(C.DATASETS),
        jobs=[f"{job}/{dataset}" for job, dataset in C.experiments()],
        rank_weight={job: C.rank_weight(job) for job in C.ARM_ORDER},
        smoke=results, smoke_device=smoke_device,
        data_smoke=datasets, evaluation_smoke=evaluations,
        real_data_checked=real_data_checked,
        allow_synthetic_data=bool(args.allow_synthetic_data),
        jobs_checked=[f"{job}/{dataset}"
                      for job, dataset in C.experiments()],
        accelerated_folding=folds, fold_device=args.fold_device,
        pretrained_source={
            dataset: (pretrained_for(loaded[dataset]["source"])
                      or "synthetic_fixture:random_init (local CPU only)")
            for dataset in C.DATASETS},
        preflight_artifacts=str(preflight_root),
        server_ready=server_ready,
        runtime_prepared=runtime_prepared,
        per_image_metrics=per_image_checked,
        noop_guards=noop_guards, gradient_checks=gradient_checks,
        updated_folding_ok=updated_folding_ok,
        trainable_params={job: C.TRAINABLE_PARAMS[job]
                          for job in C.ARM_ORDER},
        deploy_params={job: C.DEPLOY_PARAMS[job] for job in C.ARM_ORDER},
        model_configs={job: build_module_config(
            C.model_arm(job), C.rank_weight(job)) for job in C.ARM_ORDER})
    write(C.ROOT / "readiness.json", readiness)
    level = ("SERVER-READY" if server_ready
             else "LOCAL-ONLY(requires real data + CUDA smoke/fold)")
    print(f"[READY-{level}] CASA-DualStream Run7 preflight passed: "
          f"{len(results)} planned jobs ({len(C.ARM_ORDER)} job labels x "
          f"{len(C.DATASETS)} datasets), "
          f"real_data_checked={real_data_checked}, GPUs {C.GPUS}")


if __name__ == "__main__":
    main()
