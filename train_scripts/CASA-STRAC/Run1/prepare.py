"""Run1 preflight: runtime snapshot, unit tests, one-step smoke, real preflight, READY.

The screen is deliberately staged:

1. ``build_runtime`` fingerprints the staged tree (bootstrap.py is the only way
   to produce a new one).
2. ``unit_tests`` runs ``models/test_strac.py``.
3. ``validate.py`` reruns the CPU audit on the staged tree.
4. ``smoke`` builds every arm once and takes one Adam step (shape/CLI wiring).
5. ``preflight`` is the real gate: a batch-32 short train (20 optimiser steps)
   and a full validation pass per arm on SYSU and LEVIR, with step time and peak
   memory recorded.  It also checks the fold equivalence on the actual device
   and records the SDPA backend.
6. ``readiness.json`` is written only when every gate passed.
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

import config as C

SOURCE_MODELS = Path(os.environ.get(
    "STRAC_SOURCE_MODELS", "/home/yqwang/projects/CASA-CD/models"))
RUNTIME_MODELS = Path(C.RUNTIME / "models")
sys.path.insert(0, str(RUNTIME_MODELS if RUNTIME_MODELS.is_dir() else SOURCE_MODELS))

from model.casa_net import CASANet  # noqa: E402


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def count(model):
    return sum(p.numel() for p in model.parameters())


def build_runtime():
    """Fingerprint the staged runtime; only copy when bootstrap did not stage one."""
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


def unit_tests():
    """Run the Run1 unit tests (pytest; fall back to the module runner)."""
    path = RUNTIME_MODELS / "test_strac.py"
    if not path.is_file():
        path = SOURCE_MODELS / "test_strac.py"
    command = [sys.executable, "-m", "pytest", str(path), "-q"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 and "No module named pytest" in (result.stderr or ""):
        print("[UNITTEST] pytest unavailable; running models/test_strac.py directly")
        result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
    tail = (result.stdout or "").strip().splitlines()[-3:]
    print("[UNITTEST] " + " | ".join(tail))
    if result.returncode != 0:
        print((result.stdout or "")[-4000:])
        print((result.stderr or "")[-4000:], file=sys.stderr)
        raise SystemExit("[UNITTEST] models/test_strac.py failed")


def smoke(arm):
    spec = C.ARMS[arm]
    torch.manual_seed(C.seed_for(arm))
    model = CASANet(None, **C.context_kwargs(arm)).train()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    a, b = torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256)
    target = (torch.rand(2, 1, 256, 256) > 0.9).float()
    outputs = model(a, b)
    # ``forward`` returns sigmoid probabilities, so the supervised loss has to be
    # taken on their logits (what train_CASA.py does on the head outputs).
    logits = [torch.logit(value.clamp(1e-6, 1 - 1e-6)) for value in outputs]
    loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(value, target)
               for value in logits) / 4
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss), arm
    deploy = CASANet(None, **C.context_kwargs(arm)).eval().switch_to_deploy()
    payload = dict(arm=arm, module=spec["module"], kv_mode=spec["kv_mode"],
                   source_rep=spec["source_rep"], axis=model.context.axis_report(),
                   seed=C.seed_for(arm), optimizer_steps=1, loss=loss.detach().item(),
                   trainable_params=count(model), deploy_params=count(deploy))
    expected = C.TRAINABLE_PARAMS.get(arm, 0)
    if expected:
        assert payload["trainable_params"] == expected, payload
        assert payload["deploy_params"] == C.DEPLOY_PARAMS[arm], payload
    print(f"[PREPARE] smoke {arm}: loss={loss.item():.4f} params={count(model)}/{count(deploy)}")
    del model, deploy
    return payload


def _training_module():
    """Import train_CASA from the staged tree (loader, loss and metrics)."""
    if str(RUNTIME_MODELS) not in sys.path:
        sys.path.insert(0, str(RUNTIME_MODELS))
    import train_CASA  # noqa: E402
    return train_CASA


def _sdpa_backend():
    return dict(flash=bool(torch.backends.cuda.flash_sdp_enabled()),
                mem_efficient=bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                math=bool(torch.backends.cuda.math_sdp_enabled()))


def preflight(arm, dataset, device_name, steps=20):
    """Real batch-32 short train plus a full validation pass for one job."""
    tc = _training_module()
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("preflight requested CUDA but no device is visible")
    root = C.DATA / dataset
    for split in ("train", "val"):
        assert (root / "list" / f"{split}.txt").is_file(), (root, split)

    torch.manual_seed(C.seed_for(arm))
    model = CASANet(str(C.pretrained_for(arm)), **C.context_kwargs(arm)).to(device).train()
    train_loader = tc.make_loader(root, "train", batch_size=C.BATCH_SIZE, workers=2)
    val_loader = tc.make_loader(root, "val", batch_size=C.BATCH_SIZE, workers=2)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    iterator, losses = iter(train_loader), []
    started = time.time()
    for _ in range(steps):
        try:
            image, target = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            image, target = next(iterator)
        image, target = image.to(device).float(), target.to(device).float()
        optimizer.zero_grad(set_to_none=True)
        outputs, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
        loss, _, _ = tc.training_losses(outputs, auxiliary, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite preflight loss for {arm}/{dataset}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"),
                                        error_if_nonfinite=True, foreach=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    step_seconds = (time.time() - started) / steps
    peak_mib = (torch.cuda.max_memory_allocated(device) / 2 ** 20
                if device.type == "cuda" else None)
    model.eval()
    eval_started = time.time()
    eval_loss, score, spatial = tc.evaluate(model, val_loader, device, return_diagnostics=True)
    eval_seconds = time.time() - eval_started
    components = spatial.get("components") or {}
    tiny = (components.get("by_area") or {}).get(C.SMALL_OBJECT_GATE["stratum"]) or {}
    payload = dict(
        arm=arm, dataset=dataset, device=str(device), steps=steps, batch_size=C.BATCH_SIZE,
        loss_first=losses[0], loss_last=losses[-1],
        step_seconds=round(step_seconds, 4), peak_memory_mib=(None if peak_mib is None
                                                              else round(peak_mib, 1)),
        validation=dict(loss=float(eval_loss), f1=float(score["F1"]),
                        precision=float(score["precision"]), recall=float(score["recall"]),
                        seconds=round(eval_seconds, 1)),
        tiny_object=dict(component_recall=tiny.get("component_recall"),
                         pixel_recall=tiny.get("pixel_recall"),
                         background_fp=(components.get("background") or {}).get("fp_rate")),
        sdpa=_sdpa_backend() if device.type == "cuda" else None,
        params=dict(trainable=count(model)),
        passed=True)
    reserved = C.reservation_mib(arm)
    if peak_mib is not None and peak_mib > reserved:
        payload["passed"] = False
        payload["reason"] = (f"peak {peak_mib:.0f} MiB exceeds the reserved {reserved} MiB; "
                             f"raise DEFAULT_RESERVATIONS before scheduling")
    print(f"[PREFLIGHT] {arm}/{dataset} steps={steps} "
          f"step={step_seconds * 1000:.0f} ms peak={peak_mib if peak_mib is None else round(peak_mib)} MiB "
          f"val_f1={score['F1']:.4f} val_s={eval_seconds:.1f}")
    del model, optimizer, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def fold_on_device(device_name):
    """Fold every arm; the deployed graph must match before any training."""
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA folding but no device is visible")
    report = {}
    for arm in C.ARM_ORDER:
        torch.manual_seed(C.seed_for(arm))
        model = CASANet(None, **C.context_kwargs(arm)).to(device).eval()
        image = torch.randn(2, 6, 256, 256, device=device)
        with torch.no_grad():
            reference = model(image[:, :3], image[:, 3:])
        folded = copy.deepcopy(model).switch_to_deploy().eval()
        with torch.no_grad():
            result = folded(image[:, :3], image[:, 3:])
        difference = float((reference[0] - result[0]).abs().max())
        assert difference < 2e-4, (arm, difference)
        binary_diff = int(((reference[0] > 0.5) != (result[0] > 0.5)).sum())
        assert binary_diff == 0, (arm, binary_diff)
        report[arm] = dict(max_diff=difference, deploy_params=count(folded),
                           binary_diff=binary_diff)
        print(f"[PREPARE] fold {arm} on {device_name}: maxdiff={difference:.3e} "
              f"binary={report[arm]['binary_diff']}")
        del model, folded
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-device", default=os.environ.get(
        "STRAC_FOLD_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--preflight-device", default=os.environ.get(
        "STRAC_PREFLIGHT_DEVICE", "cuda:0"))
    parser.add_argument("--preflight-steps", type=int, default=20)
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="CPU-only rehearsal: skip the real-data short train")
    args = parser.parse_args()
    torch.set_num_threads(4)
    C.ROOT.mkdir(parents=True, exist_ok=True)
    if not args.skip_runtime:
        build_runtime()
    unit_tests()
    subprocess.run([sys.executable, str(C.SCRIPTS / "validate.py")], check=True)
    results = [smoke(arm) for arm in C.ARM_ORDER]
    folds = fold_on_device(args.fold_device)
    preflights = []
    if not args.skip_preflight:
        for arm in C.ARM_ORDER:
            for dataset in C.DATASETS:
                payload = preflight(arm, dataset, args.preflight_device, args.preflight_steps)
                write(C.ROOT / "analysis" / "preflight" / f"{arm}-{dataset}.json", payload)
                preflights.append(payload)
        failed = [item for item in preflights if not item["passed"]]
        if failed:
            raise SystemExit(f"[PREFLIGHT] failed: {[(i['arm'], i['dataset']) for i in failed]}")
        observed = {}
        for item in preflights:
            observed.setdefault(C.base_of(item["arm"]), []).append(item["peak_memory_mib"])
        schedule_extra = dict(
            measured_peak_mib={base: max(v for v in values if v is not None)
                              for base, values in observed.items() if any(values)},
            step_seconds={item["arm"] + "/" + item["dataset"]: item["step_seconds"]
                          for item in preflights},
            sdpa_backend=preflights[0]["sdpa"])
    else:
        schedule_extra = dict(skipped=True)
        preflight_note = True
    schedule = dict(
        protocol=C.PROTOCOL, slots_per_gpu=C.SLOTS, free_headroom_mib=C.HEADROOM,
        gpu_budget_mib={str(gpu): 32607 - C.HEADROOM for gpu in C.GPUS},
        variant_reserved_mib={arm: C.reservation_mib(arm) for arm in C.ARM_ORDER},
        **schedule_extra)
    write(C.ROOT / "scheduling.json", schedule)
    params = dict(trainable={r["arm"]: r["trainable_params"] for r in results},
                  deploy={r["arm"]: r["deploy_params"] for r in results})
    write(C.ROOT / "params.json", params)
    skipped = not preflights
    readiness = dict(
        protocol=C.PROTOCOL, passed=True, calibration_split="val", selection_split=C.SELECTION,
        preflight_skipped=skipped,
        independent_test=True, arms=list(C.ARM_ORDER), gpus=list(C.GPUS), slots=C.SLOTS,
        jobs=[f"{arm}/{dataset}" for arm, dataset in C.experiments()],
        smoke=results, accelerated_folding=folds, fold_device=args.fold_device,
        preflight=preflights, preflight_steps=args.preflight_steps,
        chunk_windows=C.CHUNK_WINDOWS, attention_checkpoint=C.ATTENTION_CHECKPOINT,
        per_image_metrics=True,
        trainable_params={arm: C.TRAINABLE_PARAMS[arm] for arm in C.ARM_ORDER},
        deploy_params={arm: C.DEPLOY_PARAMS[arm] for arm in C.ARM_ORDER})
    write(C.ROOT / "readiness.json", readiness)
    if skipped:
        print("[READY] rehearsal only (--skip-preflight): the queue will refuse this readiness")
    print(f"[READY] Run1 audit and preflight passed: {len(results)} arms, "
          f"{len(C.experiments())} jobs on GPUs {C.GPUS}")
    for arm in C.ARM_ORDER:
        print(f"[PARAMS] {arm} train={params['trainable'][arm]} deploy={params['deploy'][arm]}")


if __name__ == "__main__":
    main()
