"""Run6 preflight: runtime snapshot, audit/tests, data smoke, fold checks."""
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

# Pin CUDA-visible devices before importing torch: this script always works on
# the authorized Run6 GPU(s), even when the caller forgot to export the mask.
os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in C.GPUS)

import torch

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
    CROP_BRANCH_KEYS, DEEP_SUPERVISION_WEIGHTS, ENCODER_LR_MULT,
    PHOTO_BRANCH_KEYS, ModelEMA, evaluate_test_once, make_loader,
    make_optimizer, training_losses, verify_deployment,
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def count(model):
    return sum(p.numel() for p in model.parameters())


MODEL_SUFFIXES = {".py", ".md", ".txt"}
SCRIPT_SUFFIXES = {".py", ".md", ".txt", ".sh"}
RUN6_SCRIPT_REL = Path("train_scripts") / "CASA-DualStream" / "Run6"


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
    runtime_scripts = C.RUNTIME / RUN6_SCRIPT_REL
    if runtime_scripts.is_dir():
        for path in sorted(runtime_scripts.iterdir()):
            if path.is_file() and path.suffix in SCRIPT_SUFFIXES:
                files[f"{RUN6_SCRIPT_REL.as_posix()}/{path.name}"] = _digest(path)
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
        runtime_scripts = C.RUNTIME / RUN6_SCRIPT_REL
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
    for split_index, split in enumerate(SPLITS):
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
            cv2.imwrite(str(root / "A" / name), cv2.cvtColor(first, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(root / "B" / name), cv2.cvtColor(second, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(root / "label" / name), target)
            names.append(name)
        (root / "list" / f"{split}.txt").write_text(
            "\n".join(names) + "\n", encoding="utf-8")
    print(f"[PREPARE] synthetic fixture written for local wiring check: "
          f"{dataset_name} -> {root}")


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


def _layout_summary(root, dataset_name, source):
    counts = {}
    files_checked = 0
    for split in SPLITS:
        names = [
            line.strip() for line in
            (root / "list" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()]
        if not names:
            raise SystemExit(f"empty split list: {root / 'list' / (split + '.txt')}")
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
    if not set(crop_tags) <= set(CROP_BRANCH_KEYS):
        raise SystemExit(f"unknown crop branch tags: {crop_tags}")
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
            crop_after_fg=[float(x) for x in after_fg.tolist()]))
    return dict(train=train_batch, val=val_batch, test=test_batch,
                loaders=dict(train=train_loader, val=val_loader, test=test_loader),
                report=report)


def _one_batch(loader):
    for batch in loader:
        return batch
    raise RuntimeError("loader produced no batches")


def smoke(arm, dataset_name, batch, device_name="cpu"):
    """One real/fixture-data training step with the formal job configuration."""
    device = torch.device(device_name)
    spec = C.ARMS[arm]
    torch.manual_seed(C.seed_for(arm))
    model = CASANet(None, arm=arm, attention_seed=C.seed_for(arm)).to(device).train()
    encoder_lr_mult = float(ENCODER_LR_MULT[dataset_name])
    optimizer = make_optimizer(model, encoder_lr_mult=encoder_lr_mult)
    _image, _target, _crop_tags, _photo_tags, _before, _after = batch
    images = _image.to(device).float()
    target = _target.to(device).float()
    logits, auxiliary = model(images[:, :3], images[:, 3:], return_aux=True)
    attention_on = model.attention is not None
    guide_weight = C.GUIDE_WEIGHT if attention_on else 0.0
    evidence_weight = C.evidence_weight(arm)
    deep_weights = list(DEEP_SUPERVISION_WEIGHTS[dataset_name])
    loss, primary, guide_loss, evidence_loss_value = training_losses(
        logits, auxiliary, target, deep_weights,
        guide_weight=guide_weight, evidence_weight=evidence_weight)
    loss.backward()
    optimizer.step()
    ema = ModelEMA(model)
    ema.update(model)
    assert all(torch.isfinite(value).all()
               for value in ema.state_dict().values()), arm
    assert torch.isfinite(loss) and torch.isfinite(primary), arm
    deploy = CASANet(None, arm=arm, attention_seed=C.seed_for(arm)).eval().switch_to_deploy()
    payload = dict(arm=arm, dualstream=spec["dualstream"], mccd=spec["mccd"],
                   attention=spec["attention"], attention_mode=spec["attention_mode"],
                   joint=spec["joint"], tied=spec["tied"], seed=C.seed_for(arm),
                   dataset=dataset_name, encoder_lr_mult=encoder_lr_mult,
                   deep_supervision_weights=deep_weights,
                   device=device_name, optimizer_steps=1, loss=float(loss.detach()),
                   primary_loss=float(primary.detach()),
                   guide_loss=float(guide_loss.detach()),
                   guide_weight=guide_weight,
                   evidence_loss=float(evidence_loss_value.detach()),
                   evidence_weight=evidence_weight,
                   ema_step=True,
                   trainable_params=count(model), deploy_params=count(deploy))
    assert payload["trainable_params"] == C.TRAINABLE_PARAMS[arm], payload
    assert payload["deploy_params"] == C.DEPLOY_PARAMS[arm], payload
    print(f"[PREPARE] smoke {arm}/{dataset_name} on {device_name}: loss={loss.item():.4f} "
          f"ev={evidence_loss_value.item():.4f} "
          f"params={count(model)}/{count(deploy)}")
    del model, deploy, ema, images, target, logits, auxiliary
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def evaluate_smoke(dataset_name, test_loader, device_name):
    device = torch.device(device_name)
    torch.manual_seed(C.seed_for("ALL"))
    model = CASANet(None, arm="ALL", attention_seed=C.seed_for("ALL")).to(device).eval()
    loss, score, rows = evaluate_test_once(
        model, _one_batch_wrapper(test_loader), device,
        loss_weights=list(DEEP_SUPERVISION_WEIGHTS[dataset_name]))
    if not rows or not torch.isfinite(torch.tensor(loss)):
        raise SystemExit(f"evaluation smoke failed for {dataset_name}")
    row = dict(dataset=dataset_name, loss=float(loss), rows=len(rows),
               per_image_tp_fn=[[int(item[1]), int(item[2]), int(item[3])]
                                for item in rows],
               f1=float(score["F1"]), precision=float(score["precision"]),
               recall=float(score["recall"]))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def _one_batch_wrapper(loader):
    """Feed only one batch to evaluate_test_once for bounded preflight time."""
    class _FirstBatch:
        def __iter__(self):
            for batch in loader:
                yield batch
                break
    return _FirstBatch()


def fold_on_device(device_name, image_batch):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA folding but no device is visible")
    report = {}
    for arm in C.ARM_ORDER:
        torch.manual_seed(C.seed_for(arm))
        model = CASANet(None, arm=arm, attention_seed=C.seed_for(arm)).to(device).eval()
        image = image_batch.to(device).float()
        # Reuse the training-time verification path so preflight and the
        # end-of-training check share strict FP32 settings and report schema.
        folded, verification = verify_deployment(model, image)
        report[arm] = dict(
            max_diff=verification["max_diff"],
            per_scale_max_diff=verification["per_scale_max_diff"],
            deploy_params=count(folded),
            binary_diff=verification["binary_disagreement"])
        assert report[arm]["max_diff"] == max(report[arm]["per_scale_max_diff"])
        assert report[arm]["max_diff"] <= 2e-4, (arm, report[arm]["max_diff"])
        assert report[arm]["binary_diff"] == 0, (arm, report[arm]["binary_diff"])
        print(f"[PREPARE] fold {arm} on {device_name}: "
              f"maxdiff={report[arm]['max_diff']:.3e} "
              f"binary={report[arm]['binary_diff']}")
        del model, folded, image, verification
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
    parser.add_argument("--fold-device", default=os.environ.get("DUAL_FOLD_DEVICE", "cpu"))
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
    subprocess.run([sys.executable, str(C.SCRIPTS / "validate.py")], check=True)
    run_local_tests()
    datasets = []
    loaded = {}
    for dataset_name in C.DATASETS:
        root, source, layout = _dataset_root(dataset_name, args.allow_synthetic_data)
        batch_pack = load_data_batches(dataset_name, root, source, smoke_device)
        datasets.append(dict(layout=layout, smoke=batch_pack["report"]))
        loaded[dataset_name] = batch_pack
    results = [
        smoke(arm, dataset_name, loaded[dataset_name]["train"], smoke_device)
        for arm in C.ARM_ORDER for dataset_name in C.DATASETS]
    evaluations = [
        evaluate_smoke(dataset_name, loaded[dataset_name]["loaders"]["test"],
                       smoke_device)
        for dataset_name in C.DATASETS]
    first_dataset = C.DATASETS[0]
    fold_image = loaded[first_dataset]["test"][0]
    folds = fold_on_device(args.fold_device, fold_image)
    real_data_checked = all(
        item["layout"]["source"] == "real" for item in datasets)
    per_image_checked = all(
        item["rows"] > 0
        and len(item["per_image_tp_fn"]) == item["rows"]
        and all(len(row) == 3 for row in item["per_image_tp_fn"])
        for item in evaluations)
    total = gpu_total_mib()
    schedule = dict(
        protocol=C.PROTOCOL, slots_per_gpu=C.SLOTS, free_headroom_mib=C.HEADROOM,
        gpu_budget_mib={str(gpu): total - C.HEADROOM for gpu in C.GPUS},
        variant_reserved_mib={arm: C.reservation_mib(arm) for arm in C.ARM_ORDER},
        evidence_weight={arm: C.evidence_weight(arm) for arm in C.ARM_ORDER})
    write(C.ROOT / "scheduling.json", schedule)
    readiness = dict(
        protocol=C.PROTOCOL, passed=True,
        selection_split=C.SELECTION, independent_test=C.SELECTION == "val",
        arms=list(C.ARM_ORDER), mccd_attention={arm: {
            "mccd": C.ARMS[arm]["mccd"], "attention": C.ARMS[arm]["attention"],
            "joint": C.ARMS[arm]["joint"], "tied": C.ARMS[arm]["tied"],
            "attention_mode": C.ARMS[arm]["attention_mode"],
            "dualstream": C.ARMS[arm]["dualstream"],
            "evidence_weight": C.evidence_weight(arm)} for arm in C.ARM_ORDER},
        gpus=list(C.GPUS), slots=C.SLOTS,
        datasets=list(C.DATASETS), jobs=[f"{arm}/{dataset}" for arm, dataset in C.experiments()],
        attention_seed=C.seed_for("ALL"),
        smoke=results, smoke_device=smoke_device,
        data_smoke=datasets, evaluation_smoke=evaluations,
        real_data_checked=real_data_checked,
        allow_synthetic_data=bool(args.allow_synthetic_data),
        jobs_checked=[f"{arm}/{dataset}" for arm, dataset in C.experiments()],
        accelerated_folding=folds, fold_device=args.fold_device,
        evidence_weight={arm: C.evidence_weight(arm) for arm in C.ARM_ORDER},
        per_image_metrics=per_image_checked,
        noop_guards=True, gradient_checks=True,
        trainable_params={arm: C.TRAINABLE_PARAMS[arm] for arm in C.ARM_ORDER},
        deploy_params={arm: C.DEPLOY_PARAMS[arm] for arm in C.ARM_ORDER})
    write(C.ROOT / "readiness.json", readiness)
    level = "SERVER-READY" if real_data_checked else "LOCAL-ONLY(synthetic fixture)"
    print(f"[READY-{level}] CASA-DualStream Run6 preflight passed: "
          f"{len(results)} jobs ({len(C.ARM_ORDER)} arms x {len(C.DATASETS)} datasets), "
          f"real_data_checked={real_data_checked}, GPUs {C.GPUS}")


if __name__ == "__main__":
    main()
