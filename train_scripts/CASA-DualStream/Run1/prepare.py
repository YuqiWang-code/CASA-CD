"""Run1 preflight: runtime snapshot, CPU audit/tests, one-step smoke, fold checks."""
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
from torch.nn import functional as F

import config as C

SOURCE_MODELS = Path(os.environ.get(
    "DUAL_SOURCE_MODELS", "/home/yqwang/projects/CASA-CD/models"))
RUNTIME_MODELS = Path(C.RUNTIME / "models")
MODELS = RUNTIME_MODELS if RUNTIME_MODELS.is_dir() else SOURCE_MODELS
sys.path.insert(0, str(MODELS))

from model.casa_net import CASANet  # noqa: E402


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def count(model):
    return sum(p.numel() for p in model.parameters())


def build_runtime():
    """Fingerprint the staged runtime; copy the local tree only if unstaged."""
    if RUNTIME_MODELS.is_dir():
        source, mode = RUNTIME_MODELS, "staged"
    else:
        source, mode = SOURCE_MODELS, "copied"
        if not source.is_dir():
            raise SystemExit(f"no staged runtime and no source tree at {source}")
        shutil.copytree(source, RUNTIME_MODELS,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    files = {}
    for path in sorted(RUNTIME_MODELS.rglob("*.py")):
        files[str(path.relative_to(RUNTIME_MODELS))] = hashlib.sha256(
            path.read_bytes()).hexdigest()[:16]
    write(C.ROOT / "runtime_manifest.json", dict(source=str(source), files=files))
    print(f"[PREPARE] runtime {mode}: {len(files)} python files -> {RUNTIME_MODELS}")
    return files


def run_local_tests():
    for name in ("test_CASA.py", "test_data_pipeline.py"):
        path = MODELS / name
        if path.is_file():
            subprocess.run([sys.executable, str(path)], check=True, cwd=str(MODELS))
            print(f"[PREPARE] test {name} passed")


def smoke(arm):
    spec = C.ARMS[arm]
    torch.manual_seed(C.seed_for(arm))
    model = CASANet(None, module=spec["module"], decoder=spec["decoder"]).train()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    a = torch.randn(2, 3, 256, 256)
    b = torch.randn(2, 3, 256, 256)
    target = (torch.rand(2, 1, 256, 256) > 0.9).float()
    logits, auxiliary = model(a, b, return_aux=True)
    loss = sum(F.binary_cross_entropy_with_logits(z, target) for z in logits) / 4
    if model.module == "dualstream":
        guide = sum(F.binary_cross_entropy_with_logits(
            z, F.adaptive_avg_pool2d(target, z.shape[-2:]))
            for z in auxiliary["guide_logits"])
        loss = loss + 0.1 * guide + auxiliary["dual_geom"]["orth"] + auxiliary["dual_geom"]["sep"]
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss), arm
    deploy = CASANet(None, module=spec["module"], decoder=spec["decoder"]).eval().switch_to_deploy()
    payload = dict(arm=arm, module=spec["module"], decoder=spec["decoder"],
                   seed=C.seed_for(arm), optimizer_steps=1, loss=float(loss.detach()),
                   trainable_params=count(model), deploy_params=count(deploy))
    assert payload["trainable_params"] == C.TRAINABLE_PARAMS[arm], payload
    assert payload["deploy_params"] == C.DEPLOY_PARAMS[arm], payload
    print(f"[PREPARE] smoke {arm}: loss={loss.item():.4f} "
          f"params={count(model)}/{count(deploy)}")
    del model, deploy
    return payload


def fold_on_device(device_name):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA folding but no device is visible")
    report = {}
    for arm in C.ARM_ORDER:
        spec = C.ARMS[arm]
        torch.manual_seed(C.seed_for(arm))
        model = CASANet(None, module=spec["module"], decoder=spec["decoder"]).to(device).eval()
        image = torch.randn(2, 6, 256, 256, device=device)
        with torch.no_grad():
            reference = model(image[:, :3], image[:, 3:])
        folded = copy.deepcopy(model).switch_to_deploy().eval()
        with torch.no_grad():
            result = folded(image[:, :3], image[:, 3:])
        difference = float((reference[0] - result[0]).abs().max())
        assert difference <= 2e-4, (arm, difference)
        report[arm] = dict(max_diff=difference, deploy_params=count(folded),
                           binary_diff=int(((reference[0] > 0.5) != (result[0] > 0.5)).sum()))
        print(f"[PREPARE] fold {arm} on {device_name}: maxdiff={difference:.3e} "
              f"binary={report[arm]['binary_diff']}")
        del model, folded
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
    parser.add_argument("--skip-runtime", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    C.ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_runtime:
        build_runtime()
    subprocess.run([sys.executable, str(C.SCRIPTS / "validate.py")], check=True)
    run_local_tests()
    results = [smoke(arm) for arm in C.ARM_ORDER]
    folds = fold_on_device(args.fold_device)
    total = gpu_total_mib()
    schedule = dict(
        protocol=C.PROTOCOL, slots_per_gpu=C.SLOTS, free_headroom_mib=C.HEADROOM,
        gpu_budget_mib={str(gpu): total - C.HEADROOM for gpu in C.GPUS},
        variant_reserved_mib={arm: C.reservation_mib(arm) for arm in C.ARM_ORDER})
    write(C.ROOT / "scheduling.json", schedule)
    readiness = dict(
        protocol=C.PROTOCOL, passed=True, calibration_split="val",
        selection_split=C.SELECTION, independent_test=True,
        arms=list(C.ARM_ORDER), gpus=list(C.GPUS), slots=C.SLOTS,
        datasets=list(C.DATASETS), jobs=[f"{arm}/{dataset}" for arm, dataset in C.experiments()],
        smoke=results, accelerated_folding=folds, fold_device=args.fold_device,
        per_image_metrics=True,
        trainable_params={arm: C.TRAINABLE_PARAMS[arm] for arm in C.ARM_ORDER},
        deploy_params={arm: C.DEPLOY_PARAMS[arm] for arm in C.ARM_ORDER})
    write(C.ROOT / "readiness.json", readiness)
    print(f"[READY] CASA-DualStream Run1 audit and smoke tests passed: "
          f"{len(results)} arms, {len(C.experiments())} jobs on GPUs {C.GPUS}")


if __name__ == "__main__":
    main()
