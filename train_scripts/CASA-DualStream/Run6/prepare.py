"""Run6 preflight: runtime snapshot, CPU audit/tests, one-step smoke, fold checks."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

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
    ModelEMA, make_optimizer, training_losses, verify_deployment,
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


def smoke(arm, device_name="cpu"):
    device = torch.device(device_name)
    spec = C.ARMS[arm]
    torch.manual_seed(C.seed_for(arm))
    model = CASANet(None, arm=arm, attention_seed=C.seed_for(arm)).to(device).train()
    optimizer = make_optimizer(model)
    a = torch.randn(2, 3, 256, 256, device=device)
    b = torch.randn(2, 3, 256, 256, device=device)
    target = (torch.rand(2, 1, 256, 256, device=device) > 0.9).float()
    logits, auxiliary = model(a, b, return_aux=True)
    attention_on = model.attention is not None
    guide_weight = C.GUIDE_WEIGHT if attention_on else 0.0
    evidence_weight = C.evidence_weight(arm)
    loss, primary, guide_loss, evidence_loss_value = training_losses(
        logits, auxiliary, target, [1.5, 1.0, 1.0, 0.5],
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
    print(f"[PREPARE] smoke {arm} on {device_name}: loss={loss.item():.4f} "
          f"ev={evidence_loss_value.item():.4f} "
          f"params={count(model)}/{count(deploy)}")
    del model, deploy, ema, a, b, target, logits, auxiliary
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def fold_on_device(device_name):
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA folding but no device is visible")
    report = {}
    for arm in C.ARM_ORDER:
        torch.manual_seed(C.seed_for(arm))
        model = CASANet(None, arm=arm, attention_seed=C.seed_for(arm)).to(device).eval()
        image = torch.randn(2, 6, 256, 256, device=device)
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
    parser.add_argument("--skip-runtime", action="store_true")
    args = parser.parse_args()
    smoke_device = args.smoke_device or args.fold_device
    torch.set_num_threads(4)
    C.ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_runtime:
        build_runtime()
    subprocess.run([sys.executable, str(C.SCRIPTS / "validate.py")], check=True)
    run_local_tests()
    results = [smoke(arm, smoke_device) for arm in C.ARM_ORDER]
    folds = fold_on_device(args.fold_device)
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
        accelerated_folding=folds, fold_device=args.fold_device,
        evidence_weight={arm: C.evidence_weight(arm) for arm in C.ARM_ORDER},
        per_image_metrics=True, noop_guards=True, gradient_checks=True,
        trainable_params={arm: C.TRAINABLE_PARAMS[arm] for arm in C.ARM_ORDER},
        deploy_params={arm: C.DEPLOY_PARAMS[arm] for arm in C.ARM_ORDER})
    write(C.ROOT / "readiness.json", readiness)
    print(f"[READY] CASA-DualStream Run6 audit and smoke tests passed: "
          f"{len(results)} arms, {len(C.experiments())} jobs on GPUs {C.GPUS}")


if __name__ == "__main__":
    main()
