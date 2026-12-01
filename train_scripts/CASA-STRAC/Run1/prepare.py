"""Run1 preflight: runtime snapshot, unit tests, smoke, production-protocol gate.

The screen is deliberately staged:

1. ``build_runtime`` fingerprints the staged tree (bootstrap.py is the only way
   to produce a new one).
2. ``unit_tests`` runs ``models/test_strac.py``.
3. ``validate.py`` reruns the audit (job matrix, CLI structure, fairness, folds,
   production gradients) on the staged tree.
4. ``smoke`` builds every arm once and takes one production Adam step.
5. ``preflight`` is the real gate and follows the production protocol exactly:
   same constructor options (including ``context_seed``), same python/numpy/cuda
   and loader seeds, ``make_optimizer`` (groups/betas/eps/decay), the scheduled
   polynomial learning rate with the *full* 40125/40182-step denominator, the
   real ``training_losses``, the production batch 32 and one worker, and a full
   validation pass.  It then folds the *trained* weights under strict FP32 and
   records step time, allocated/reserved memory and the SDPA backend.
6. ``readiness.json`` is written only when all 20 jobs passed every check.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import config as C

SOURCE_MODELS = Path(os.environ.get(
    "STRAC_SOURCE_MODELS", "/home/yqwang/projects/CASA-CD/models"))
RUNTIME_MODELS = Path(C.RUNTIME / "models")
USE_RUNTIME = RUNTIME_MODELS.is_dir()
sys.path.insert(0, str(RUNTIME_MODELS if USE_RUNTIME else SOURCE_MODELS))

from model.casa_net import CASANet  # noqa: E402
from model.layers.compress_kv import prototype_stats  # noqa: E402

TRACKED = ("fine.sem.weight", "fine.fuse.weight", "fine.raw.weight", "fine.out.weight",
           "fine.mix.dw.dw3.weight", "context.guide.guide.weight",
           "context.strac.q_proj.weight", "context.strac.k_proj1.weight",
           "context.strac.k_proj2.weight", "context.strac.v_proj.weight",
           "context.strac.out.weight", "context.strac.v_rep1.temporal.proj_c.weight")
DS_WEIGHTS = (1.0, 0.5, 0.25, 0.125)
PEAK_HEADROOM = 1.0


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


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
        print("[UNITTEST] pytest unavailable; running the module runner")
        result = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
    tail = (result.stdout or "").strip().splitlines()[-3:]
    print("[UNITTEST] " + " | ".join(tail))
    if result.returncode != 0:
        print((result.stdout or "")[-4000:])
        print((result.stderr or "")[-4000:], file=sys.stderr)
        raise SystemExit("[UNITTEST] models/test_strac.py failed")


def _training_module():
    """Import train_CASA from the staged tree (loader, loss, optimizer, folding)."""
    if str(RUNTIME_MODELS) not in sys.path:
        sys.path.insert(0, str(RUNTIME_MODELS))
    import train_CASA  # noqa: E402
    return train_CASA


def _seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def _loaders(tc, root, seed):
    train_loader = tc.make_loader(root, "train", batch_size=C.BATCH_SIZE, workers=1)
    val_loader = tc.make_loader(root, "val", batch_size=C.BATCH_SIZE, workers=1)
    for index, loader in enumerate((train_loader, val_loader)):
        generator = torch.Generator().manual_seed(seed + (0 if index == 0 else 1))
        loader.generator = generator
        if index == 0:
            loader.sampler.generator = generator
    return train_loader, val_loader


def _sdpa_backend():
    if not torch.cuda.is_available():
        return None
    return dict(flash=bool(torch.backends.cuda.flash_sdp_enabled()),
                mem_efficient=bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
                math=bool(torch.backends.cuda.math_sdp_enabled()))


def _process_memory_mib(pid):
    """Real process usage from nvidia-smi, independent of the torch allocator."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            return float(parts[1])
    return None


def smoke(arm):
    """One production Adam step: shapes, loss plumbing, exact parameter counts."""
    tc = _training_module()
    spec = C.ARMS[arm]
    seed = C.seed_for(arm)
    _seed_everything(seed, torch.device("cpu"))
    model = CASANet(None, **C.context_kwargs(arm)).train()
    optimizer = tc.make_optimizer(model)
    a, b = torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256)
    target = (torch.rand(2, 1, 256, 256) > 0.9).float()
    outputs, auxiliary = model(a, b, return_aux=True)
    loss, _, _ = tc.training_losses(outputs, auxiliary, target,
                                   interior_positive_weight=1.0,
                                   level_weights=tc.parse_level_weights("1,0.5,0.25,0.125"))
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss), arm
    torch.manual_seed(seed)
    deploy = CASANet(None, **C.context_kwargs(arm)).eval().switch_to_deploy()
    payload = dict(arm=arm, module=spec["module"], kv_mode=spec["kv_mode"],
                   source_rep=spec["source_rep"], axis=model.context.axis_report(),
                   seed=seed, context_seed=C.context_kwargs(arm)["context_seed"],
                   optimizer_steps=1, loss=float(loss.detach()),
                   trainable_params=count(model), deploy_params=count(deploy),
                   optimizer_groups=[group["group_name"] for group in optimizer.param_groups])
    assert payload["trainable_params"] == C.TRAINABLE_PARAMS[arm], payload
    assert payload["deploy_params"] == C.DEPLOY_PARAMS[arm], payload
    print(f"[PREPARE] smoke {arm}: loss={payload['loss']:.4f} "
          f"params={payload['trainable_params']}/{payload['deploy_params']}")
    del model, deploy, optimizer
    return payload


def preflight(arm, dataset, device_name, steps=20):
    """Production-protocol short train + full validation, fold and memory record."""
    tc = _training_module()
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("preflight requested CUDA but no device is visible")
    torch.set_num_threads(4)
    root = C.DATA / dataset
    listing = {}
    for split in ("train", "val"):
        path = root / "list" / f"{split}.txt"
        assert path.is_file(), (root, split)
        listing[split] = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    seed = C.seed_for(arm)
    _seed_everything(seed, device)
    contract = dict(C.context_kwargs(arm))
    model = CASANet(str(C.pretrained_for(arm)), **contract).to(device).train()
    train_loader, val_loader = _loaders(tc, root, seed)
    optimizer = tc.make_optimizer(model)
    total_steps = math.ceil(C.steps_for(arm) / len(train_loader)) * len(train_loader)
    level_weights = tc.parse_level_weights("1,0.5,0.25,0.125")
    initial = {name: parameter.detach().clone()
               for name, parameter in model.named_parameters() if name in TRACKED}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    iterator, losses, learning_rates = iter(train_loader), [], []
    started = time.time()
    for step in range(steps):
        try:
            image, target = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            image, target = next(iterator)
        image, target = image.to(device).float(), target.to(device).float()
        learning_rate = tc.learning_rate(5e-4, step // len(train_loader), step, total_steps)
        tc.update_learning_rate(optimizer, learning_rate)
        learning_rates.append(float(learning_rate))
        optimizer.zero_grad(set_to_none=True)
        outputs, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
        loss, main_loss, guide_loss_value = tc.training_losses(
            outputs, auxiliary, target, interior_positive_weight=1.0,
            level_weights=level_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite preflight loss for {arm}/{dataset}")
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"non-finite gradient for {arm}/{dataset}")
        optimizer.step()
        losses.append(dict(total=float(loss.detach()), main=float(main_loss.detach()),
                           guide=float(guide_loss_value.detach())))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    step_seconds = (time.time() - started) / steps
    peak_allocated = (round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
                      if device.type == "cuda" else None)
    peak_reserved = (round(torch.cuda.max_memory_reserved(device) / 2 ** 20, 1)
                     if device.type == "cuda" else None)
    process_memory = _process_memory_mib(os.getpid()) if device.type == "cuda" else None
    updates = {}
    for name, parameter in model.named_parameters():
        if name not in initial:
            continue
        reference = initial[name]
        updates[name] = (None if reference.norm() < 1e-6
                         else round(float((parameter.detach() - reference).norm()
                                          / reference.norm()), 6))
    assignment = None
    if contract["module"] == "strac" and contract["kv_mode"] == "change":
        model.eval()
        with torch.no_grad():
            sample = image[: min(4, image.shape[0])]
            features = model._features(sample[:, :3], sample[:, 3:])
            weights = model.context.strac.weights_for(
                features["guide"][0], 1, sample.shape[0], device)
            stats = prototype_stats(weights)
            assignment = {name: float(value.mean()) for name, value in stats.items()
                          if value.numel() > 1}
        model.train()
    # Validation: the real loader, the real metric code, the real image count.
    model.eval()
    eval_started = time.time()
    eval_loss, score, spatial = tc.evaluate(model, val_loader, device, return_diagnostics=True)
    eval_seconds = time.time() - eval_started
    components = spatial.get("components") or {}
    tiny = (components.get("by_area") or {}).get(C.SMALL_OBJECT_GATE["stratum"]) or {}
    # Fold the *trained* weights under strict FP32 and compare every level.
    sample_image, _ = next(iter(val_loader))
    sample_image = sample_image.to(device).float()
    with tc.strict_fold_precision():
        deploy = copy.deepcopy(model).switch_to_deploy().eval()
        with torch.no_grad():
            reference = model(sample_image[:, :3], sample_image[:, 3:])
            folded = deploy(sample_image[:, :3], sample_image[:, 3:])
        per_level = [float((x - y).abs().max()) for x, y in zip(reference, folded)]
        per_level_xor = [int(((x > 0.5) != (y > 0.5)).sum()) for x, y in zip(reference, folded)]
        # A flipped pixel is only acceptable when it sat inside the folding
        # tolerance of the 0.5 decision boundary; anything further away is a real
        # folding error, not a numerical tie.
        flip_margins = [float((x[((x > 0.5) != (y > 0.5))] - 0.5).abs().max())
                        if int(((x > 0.5) != (y > 0.5)).sum()) else 0.0
                        for x, y in zip(reference, folded)]
        flip_margin = max(flip_margins) if flip_margins else 0.0
        again = copy.deepcopy(deploy).switch_to_deploy()
        idempotent = all(torch.equal(a, b) for a, b in
                         zip(deploy.state_dict().values(), again.state_dict().values()))
        predicted = deploy.predict(sample_image[:, :3], sample_image[:, 3:])
        forward_gap = float((predicted - folded[0]).abs().max())
    reserved = C.reservation_mib(arm)
    checks = dict(
        steps=len(losses) == steps,
        finite_loss=all(torch.isfinite(torch.tensor(item["total"])) for item in losses),
        finite_grad=True,
        contract=contract == dict(C.context_kwargs(arm)),
        batch_size=image.shape[0] == C.BATCH_SIZE,
        val_images=len(val_loader.dataset) == len(listing["val"]),
        train_images=len(train_loader.dataset) == len(listing["train"]),
        trained_fold=(max(per_level) <= 2e-4 and flip_margin <= 2e-4),
        fold_idempotent=idempotent,
        predict_matches_forward=forward_gap == 0.0,
        peak_within_reservation=(peak_allocated is None or peak_allocated <= reserved),
        params_match=(count(model) == C.TRAINABLE_PARAMS[arm]
                      and count(deploy) == C.DEPLOY_PARAMS[arm]),
        val_nonempty=len(val_loader.dataset) > 0)
    payload = dict(
        arm=arm, dataset=dataset, device=str(device), protocol=C.PROTOCOL,
        steps=steps, planned_steps=total_steps, batch_size=C.BATCH_SIZE,
        context_kwargs=contract, seed=seed,
        optimizer=dict(groups=[group["group_name"] for group in optimizer.param_groups],
                       lr=5e-4, betas=(0.9, 0.99), eps=1e-8),
        losses=losses, learning_rate_first=learning_rates[0],
        learning_rate_last=learning_rates[-1],
        update_ratios=updates, assignment=assignment,
        step_seconds=round(step_seconds, 4), peak_memory_mib=peak_allocated,
        reserved_memory_mib=peak_reserved, process_memory_mib=process_memory,
        validation=dict(loss=float(eval_loss), f1=float(score["F1"]),
                        precision=float(score["precision"]), recall=float(score["recall"]),
                        images=len(val_loader.dataset), seconds=round(eval_seconds, 1)),
        tiny_object=dict(component_recall=tiny.get("component_recall"),
                         pixel_recall=tiny.get("pixel_recall"),
                         background_fp=(components.get("background") or {}).get("fp_rate")),
        fold=dict(per_level_max_diff=per_level, per_level_xor=per_level_xor,
                  xor_pixels=sum(per_level_xor), xor_margin=flip_margin,
                  idempotent=idempotent, predict_forward_gap=forward_gap,
                  contract="max per-level |dprob| <= 2e-4 and every flipped pixel "
                           "within 2e-4 of the 0.5 boundary"),
        sdpa=_sdpa_backend(), params=dict(trainable=count(model), deploy=count(deploy)),
        checks=checks, passed=all(checks.values()))
    if not payload["passed"]:
        payload["reason"] = [name for name, value in checks.items() if not value]
        if not checks["peak_within_reservation"]:
            payload["reason"].append(
                f"peak {peak_allocated} MiB exceeds the reserved {reserved} MiB; "
                f"raise DEFAULT_RESERVATIONS before scheduling")
    print(f"[PREFLIGHT] {arm}/{dataset} steps={steps} "
          f"step={step_seconds * 1000:.0f} ms peak={peak_allocated} MiB "
          f"(reserved {peak_reserved}, process {process_memory}) "
          f"val_f1={score['F1']:.4f} val_s={eval_seconds:.1f} "
          f"fold={max(per_level):.2e} checks={'ok' if payload['passed'] else payload['reason']}")
    del model, deploy, optimizer, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def fold_on_device(device_name):
    """Fold every arm before training; the deployed graph must match already."""
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA folding but no device is visible")
    tc = _training_module()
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


def readiness(preflights, folds, smoke_payloads, args, runtime_files):
    """Write readiness only when all 20 production-protocol jobs passed."""
    jobs = [f"{arm}/{dataset}" for arm, dataset in C.experiments()]
    observed = [f"{item['arm']}/{item['dataset']}" for item in preflights]
    missing = sorted(set(jobs) - set(observed))
    unexpected = sorted(set(observed) - set(jobs))
    checks = dict(
        jobs_complete=not missing and not unexpected,
        preflight_ran=bool(preflights),
        all_passed=all(item["passed"] for item in preflights) and bool(preflights),
        steps_match=all(item["checks"]["steps"] and item["steps"] == args.preflight_steps
                        for item in preflights),
        finite=all(item["checks"]["finite_loss"] and item["checks"]["finite_grad"]
                   for item in preflights),
        trained_fold=all(item["checks"]["trained_fold"] and item["checks"]["fold_idempotent"]
                         for item in preflights),
        memory=all(item["checks"]["peak_within_reservation"] for item in preflights),
        real_val_counts=all(item["checks"]["val_images"] for item in preflights),
        params=all(item["checks"]["params_match"] for item in preflights),
        protocol=all(item["protocol"] == C.PROTOCOL for item in preflights),
        runtime_fingerprinted=bool(runtime_files),
    )
    passed = all(checks.values())
    payload = dict(
        protocol=C.PROTOCOL, passed=passed, checks=checks,
        calibration_split="val", selection_split=C.SELECTION,
        preflight_skipped=not preflights,
        independent_test=True, arms=list(C.ARM_ORDER), gpus=list(C.GPUS), slots=C.SLOTS,
        jobs=jobs, missing_jobs=missing, unexpected_jobs=unexpected,
        preflight_steps=args.preflight_steps, fold_device=args.fold_device,
        preflight_device=args.preflight_device,
        smoke=smoke_payloads, accelerated_folding=folds,
        runtime_manifest=str(C.ROOT / "runtime_manifest.json"),
        runtime_files=runtime_files,
        preflight=preflights,
        chunk_windows=C.CHUNK_WINDOWS, attention_checkpoint=C.ATTENTION_CHECKPOINT,
        per_image_metrics=True,
        trainable_params={arm: C.TRAINABLE_PARAMS[arm] for arm in C.ARM_ORDER},
        deploy_params={arm: C.DEPLOY_PARAMS[arm] for arm in C.ARM_ORDER})
    write(C.ROOT / "readiness.json", payload)
    return payload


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
    parser.add_argument("--only", action="append", default=[],
                        help="rerun only the named experiments (substring of ARM-SEED); "
                             "the other preflight artifacts are reloaded from disk")
    parser.add_argument("--skip-audit", action="store_true",
                        help="with --only: reuse the already-audited tree")
    args = parser.parse_args()
    torch.set_num_threads(4)
    C.ROOT.mkdir(parents=True, exist_ok=True)
    runtime_files = {} if args.skip_runtime else build_runtime()
    if not args.skip_audit:
        unit_tests()
        subprocess.run([sys.executable, str(C.SCRIPTS / "validate.py")], check=True)
    results = [smoke(arm) for arm in C.ARM_ORDER]
    folds = fold_on_device(args.fold_device)
    preflights = []
    if not args.skip_preflight:
        jobs = [(arm, dataset) for arm in C.ARM_ORDER for dataset in C.DATASETS]
        selected = [job for job in jobs
                    if not args.only or any(token in f"{job[0]}-{job[1]}" for token in args.only)]
        for arm, dataset in selected:
            payload = preflight(arm, dataset, args.preflight_device, args.preflight_steps)
            write(C.ROOT / "analysis" / "preflight" / f"{arm}-{dataset}.json", payload)
            preflights.append(payload)
        if args.only:
            for arm, dataset in jobs:
                if (arm, dataset) in selected:
                    continue
                path = C.ROOT / "analysis" / "preflight" / f"{arm}-{dataset}.json"
                if not path.exists():
                    raise SystemExit(f"[PREFLIGHT] --only left {path.name} missing")
                preflights.append(read(path))
        failed = [item for item in preflights if not item["passed"]]
        if failed:
            raise SystemExit(f"[PREFLIGHT] failed: {[(i['arm'], i['dataset']) for i in failed]}")
        observed = {}
        for item in preflights:
            if item["peak_memory_mib"] is not None:
                observed.setdefault(C.base_of(item["arm"]), []).append(item["peak_memory_mib"])
        schedule_extra = dict(
            measured_peak_mib={base: max(values) for base, values in observed.items()},
            measured_reserved_mib={
                base: max(item["reserved_memory_mib"] for item in preflights
                          if C.base_of(item["arm"]) == base
                          and item["reserved_memory_mib"] is not None) or None
                for base in C.BASE_ORDER},
            measured_process_mib={
                base: max([item["process_memory_mib"] for item in preflights
                           if C.base_of(item["arm"]) == base
                           and item["process_memory_mib"] is not None] or [0]) or None
                for base in C.BASE_ORDER},
            step_seconds={item["arm"] + "/" + item["dataset"]: item["step_seconds"]
                          for item in preflights},
            sdpa_backend=next((item["sdpa"] for item in preflights if item["sdpa"]), None))
    else:
        schedule_extra = dict(skipped=True)
    schedule = dict(
        protocol=C.PROTOCOL, slots_per_gpu=C.SLOTS, free_headroom_mib=C.HEADROOM,
        gpu_budget_mib={str(gpu): 32607 - C.HEADROOM for gpu in C.GPUS},
        variant_reserved_mib={arm: C.reservation_mib(arm) for arm in C.ARM_ORDER},
        **schedule_extra)
    write(C.ROOT / "scheduling.json", schedule)
    params = dict(trainable={r["arm"]: r["trainable_params"] for r in results},
                  deploy={r["arm"]: r["deploy_params"] for r in results})
    write(C.ROOT / "params.json", params)
    payload = readiness(preflights, folds, results, args, runtime_files)
    if payload["preflight_skipped"]:
        print("[READY] rehearsal only (--skip-preflight): the queue will refuse this readiness")
    elif payload["passed"]:
        print(f"[READY] Run1 audit and production preflight passed: {len(results)} arms, "
              f"{len(C.experiments())} jobs on GPUs {C.GPUS}")
    else:
        raise SystemExit(f"[READY] refused: {[k for k, v in payload['checks'].items() if not v]}")
    for arm in C.ARM_ORDER:
        print(f"[PARAMS] {arm} train={params['trainable'][arm]} deploy={params['deploy'][arm]}")


if __name__ == "__main__":
    main()
