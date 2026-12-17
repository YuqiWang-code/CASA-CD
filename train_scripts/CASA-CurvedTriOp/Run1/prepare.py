"""CASA-CurvedTriOp Run1 preflight: runtime snapshot, unit audit, calibration, smoke, readiness."""
import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

import config as C

SOURCE_MODELS = Path(os.environ.get(
    "MINOR_SOURCE_MODELS", "/home/yqwang/projects/CASA-CD/models"))
RUNTIME_MODELS = Path(C.RUNTIME / "models")
sys.path.insert(0, str(RUNTIME_MODELS if RUNTIME_MODELS.is_dir() else SOURCE_MODELS))

from model.casa_net import CASANet  # noqa: E402

STAGE_GROUPS = {1: 3, 2: 4, 3: 12, 4: 40}
CAL_LIMIT = 1024


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def count(model):
    return sum(p.numel() for p in model.parameters())


def build_runtime():
    """Fingerprint the staged runtime; copy source models only if bootstrap did not stage."""
    if RUNTIME_MODELS.is_dir():
        source = RUNTIME_MODELS
        mode = "staged"
    else:
        source = SOURCE_MODELS
        mode = "copied"
        if not source.is_dir():
            raise SystemExit(f"no staged runtime and no source tree at {source}")
        shutil.copytree(source, RUNTIME_MODELS,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    files = {}
    for path in sorted(RUNTIME_MODELS.rglob("*.py")):
        files[str(path.relative_to(RUNTIME_MODELS))] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    write(C.ROOT / "runtime_manifest.json", dict(source=str(source), files=files))
    print(f"[PREPARE] runtime {mode}: {len(files)} python files -> {RUNTIME_MODELS}")
    return files


def run_unit_tests():
    script = RUNTIME_MODELS / "test_curved_tar.py"
    if not script.is_file():
        raise SystemExit(f"missing unit test {script}")
    subprocess.run([sys.executable, str(script)], check=True)
    print("[PREPARE] unit tests passed")


def _valid_scales(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("scales"), dict):
        return False
    for stage, groups in STAGE_GROUPS.items():
        values = payload["scales"].get(f"stage{stage}")
        if not isinstance(values, list) or len(values) != groups:
            return False
        for value in values:
            if not isinstance(value, (int, float)) or not (1e-3 <= float(value) <= 4.0):
                return False
    return payload.get("pairs") == CAL_LIMIT


def ensure_scales(device_name):
    """Create and validate per-dataset train-split curvature calibrations."""
    C.ROOT.mkdir(parents=True, exist_ok=True)
    scales_dir = C.ROOT / "scales"
    scales_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for dataset in C.DATASETS:
        out = C.scale_file(dataset)
        payload = None
        if out.is_file():
            try:
                payload = json.loads(out.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
        if payload is not None and not _valid_scales(payload):
            payload = None
        if payload is None:
            command = [
                sys.executable, str(RUNTIME_MODELS / "calibrate_curved.py"),
                "--dataset-root", str(C.DATA / dataset),
                "--dataset", dataset,
                "--pretrained", str(C.PRETRAINED),
                "--out", str(out),
                "--device", device_name,
                "--batch-size", "64",
                "--num-workers", "0",
                "--limit", str(CAL_LIMIT),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0:
                raise SystemExit(f"calibration failed for {dataset}:\n{result.stdout}\n{result.stderr}")
            payload = json.loads(out.read_text(encoding="utf-8"))
            if not _valid_scales(payload):
                raise SystemExit(f"invalid calibration written for {dataset}: {out}")
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        info[dataset] = dict(path=str(out), sha256=digest, pairs=payload.get("pairs"),
                             protocol=payload.get("protocol"), scales=payload["scales"],
                             stats={k: v for k, v in payload.get("stats", {}).items()})
        print(f"[PREPARE] curvature calibration {dataset}: pairs={payload.get('pairs')} "
              f"sha256={digest[:12]} stages={list(payload['scales'])}")
    return info


def smoke(arm):
    spec = C.ARMS[arm]
    torch.manual_seed(C.seed_for(arm))
    model = CASANet(None, module=spec["module"], tar_variant=spec["tar"],
                    decoder_variant=spec["decoder"], support=spec["support"],
                    detail_head=spec["detail"],
                    edge_supervision=spec["edge_weight"] > 0,
                    edge_detach=spec.get("edge_detach", "retrieval"),
                    prototype_pooling=spec.get("prototype_pooling", "euclidean"),
                    aggregate_mode=spec.get("aggregate", "lorentz")).train()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    a, b = torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256)
    target = (torch.rand(2, 1, 256, 256) > 0.9).float()
    outputs = model(a, b)
    logits = [torch.logit(value.clamp(1e-6, 1 - 1e-6)) for value in outputs]
    loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(value, target)
               for value in logits) / 4
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss), arm
    deploy = CASANet(None, module=spec["module"], tar_variant=spec["tar"],
                     decoder_variant=spec["decoder"], support=spec["support"],
                     detail_head=spec["detail"],
                     edge_supervision=spec["edge_weight"] > 0,
                     edge_detach=spec.get("edge_detach", "retrieval"),
                     prototype_pooling=spec.get("prototype_pooling", "euclidean"),
                     aggregate_mode=spec.get("aggregate", "lorentz")).eval().switch_to_deploy()
    payload = dict(arm=arm, module=spec["module"], tar_variant=spec["tar"],
                   decoder_variant=spec["decoder"], support=spec["support"],
                   detail_head=spec["detail"], prototype_pooling=spec.get("prototype_pooling"),
                   aggregate_mode=spec.get("aggregate"), seed=C.seed_for(arm),
                   optimizer_steps=1, loss=loss.detach().item(),
                   trainable_params=count(model), deploy_params=count(deploy))
    assert payload["trainable_params"] == C.TRAINABLE_PARAMS[arm], payload
    assert payload["deploy_params"] == C.DEPLOY_PARAMS[arm], payload
    print(f"[PREPARE] smoke {arm}: loss={loss.item():.4f} "
          f"params={count(model)}/{count(deploy)}")
    del model, deploy
    return payload


def fold_on_device(device_name):
    """Fold every arm and check all four output scales on the requested device."""
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA folding but no device is visible")
    report = {}
    for arm in C.ARM_ORDER:
        spec = C.ARMS[arm]
        torch.manual_seed(C.seed_for(arm))
        model = CASANet(None, module=spec["module"], tar_variant=spec["tar"],
                        decoder_variant=spec["decoder"], support=spec["support"],
                        detail_head=spec["detail"],
                        edge_supervision=spec["edge_weight"] > 0,
                        edge_detach=spec.get("edge_detach", "retrieval"),
                        prototype_pooling=spec.get("prototype_pooling", "euclidean"),
                        aggregate_mode=spec.get("aggregate", "lorentz")).to(device).eval()
        image = torch.randn(2, 6, 256, 256, device=device)
        with torch.no_grad():
            reference = model(image[:, :3], image[:, 3:])
        folded = copy.deepcopy(model).switch_to_deploy().eval()
        with torch.no_grad():
            result = folded(image[:, :3], image[:, 3:])
        per_scale = [float((x - y).abs().max()) for x, y in zip(reference, result)]
        difference = max(per_scale)
        assert difference <= 2e-4, (arm, difference)
        flip = sum(int(((x > 0.5) != (y > 0.5)).sum()) for x, y in zip(reference, result))
        assert flip == 0, (arm, flip)
        report[arm] = dict(max_diff=difference, per_scale_max_diff=per_scale,
                           binary_diff=flip, trainable_params=count(model),
                           deploy_params=count(folded))
        print(f"[PREPARE] fold {arm} on {device_name}: maxdiff={difference:.3e} "
              f"per_scale={[f'{x:.2e}' for x in per_scale]} binary={flip}")
        del model, folded
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-device", default=os.environ.get("MINOR_FOLD_DEVICE", "cpu"))
    parser.add_argument("--calibrate-device", default=None,
                        help="device for calibrate_curved.py (default: --fold-device)")
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--skip-unit-tests", action="store_true")
    parser.add_argument("--skip-calibration", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    C.ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_runtime:
        build_runtime()
    if not args.skip_unit_tests:
        run_unit_tests()
    subprocess.run([sys.executable, str(C.SCRIPTS / "validate.py")], check=True)
    scale_info = {}
    if not args.skip_calibration:
        cal_device = args.calibrate_device or args.fold_device
        if cal_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("calibration requested on CUDA but no device is visible")
        scale_info = ensure_scales(cal_device)
    results = [smoke(arm) for arm in C.ARM_ORDER]
    folds = fold_on_device(args.fold_device)
    schedule = dict(
        protocol=C.PROTOCOL, slots_per_gpu=C.SLOTS, free_headroom_mib=C.HEADROOM,
        gpu_budget_mib={str(gpu): 32607 - C.HEADROOM for gpu in C.GPUS},
        variant_reserved_mib={arm: C.reservation_mib(arm) for arm in C.ARM_ORDER})
    write(C.ROOT / "scheduling.json", schedule)
    readiness = dict(
        protocol=C.PROTOCOL, passed=True, calibration_split="train",
        selection_split=C.SELECTION, independent_test=True,
        arms=list(C.ARM_ORDER), gpus=list(C.GPUS), slots=C.SLOTS,
        jobs=[f"{arm}/{dataset}" for arm, dataset in C.experiments()],
        smoke=results, accelerated_folding=folds, fold_device=args.fold_device,
        per_image_metrics=True, scales=scale_info,
        trainable_params={arm: C.TRAINABLE_PARAMS[arm] for arm in C.ARM_ORDER},
        deploy_params={arm: C.DEPLOY_PARAMS[arm] for arm in C.ARM_ORDER})
    write(C.ROOT / "readiness.json", readiness)
    print(f"[READY] CASA-CurvedTriOp Run1 audit and smoke tests passed: "
          f"{len(results)} arms, {len(C.experiments())} jobs on GPUs {C.GPUS}")


if __name__ == "__main__":
    main()
