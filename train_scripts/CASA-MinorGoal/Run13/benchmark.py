"""Inference benchmark for the Run13 arms (deploy form, batch 1, 256x256, FP32).

The task book asks for at least 100 warm-up iterations and 300 timed repeats
on an idle card, reporting p50/p95 alongside the mean.
"""
import json
import os
import statistics
import sys
import time

import torch

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
sys.path.insert(0, RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS)

from model.casa_net import CASANet  # noqa: E402

WARMUP, REPEATS = 100, 300


def profile_flops(model, a, b):
    """FLOPs of one deployed prediction (conv/matmul aten ops)."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, with_flops=True) as recorder:
        with torch.no_grad():
            model.predict(a, b)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    total = 0
    for event in recorder.key_averages():
        total += int(getattr(event, "flops", 0) or 0)
    return total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    a = torch.randn(1, 3, 256, 256, device=device)
    b = torch.randn(1, 3, 256, 256, device=device)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    payload = {}
    for arm in C.ARM_ORDER:
        # the same constructor options prepare/validate use, so the relation and
        # geometry switches are benchmarked in their real deployed form
        model = CASANet(None, **C.context_kwargs(arm)).to(device).eval().switch_to_deploy()
        with torch.no_grad():
            model.predict(a, b)
            if device == "cuda":
                torch.cuda.synchronize()
            flops = profile_flops(model, a, b)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for _ in range(WARMUP):
                model.predict(a, b)
            if device == "cuda":
                torch.cuda.synchronize()
            timings = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                model.predict(a, b)
                if device == "cuda":
                    torch.cuda.synchronize()
                timings.append((time.perf_counter() - start) * 1e3)
        if device == "cuda":
            peak_allocated = torch.cuda.max_memory_allocated() / 1024 ** 2
            peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
        else:
            peak_allocated = peak_reserved = None
        payload[arm] = dict(median_ms=statistics.median(timings),
                            mean_ms=statistics.fmean(timings),
                            p95_ms=sorted(timings)[int(0.95 * (len(timings) - 1))],
                            deploy_params=sum(p.numel() for p in model.parameters()),
                            flops_g=flops / 1e9, peak_allocated_mib=peak_allocated,
                            peak_reserved_mib=peak_reserved)
        peak_text = f"{peak_allocated:.0f}" if peak_allocated is not None else "n/a"
        print(f"[BENCH] {arm}: p50={payload[arm]['median_ms']:.3f} "
              f"p95={payload[arm]['p95_ms']:.3f} ms, "
              f"{payload[arm]['deploy_params']} deploy params, "
              f"{flops / 1e9:.2f} GFLOPs, peak {peak_text} MiB")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    (C.ROOT / "inference_benchmark.json").write_text(json.dumps(dict(
        device=device, gpu=gpu, batch=1, input=256, precision="float32",
        coverage="deploy form, eval().predict(), TF32 off not enforced by torch version; "
                 "FLOPs from torch.profiler with_flops (conv/matmul aten ops only, "
                 "elementwise/hyperbolic ops usually absent)",
        warmup=WARMUP, repeats=REPEATS, arms=payload), indent=2))


if __name__ == "__main__":
    main()
