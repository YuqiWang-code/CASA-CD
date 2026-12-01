"""Inference benchmark for the Run1 arms (deployed form, batch 1, 256x256, FP32).

The benchmark measures the *folded, trained* model unless ``--random-weights`` is
given: latency of an untrained network is fine for a sanity smoke, but the
numbers quoted in a report have to belong to the checkpoint that produced them.
TF32 is set explicitly (default off) so timings and FLOPs are comparable across
hosts, and the selected SDPA backend is recorded.

``torch.profiler(with_flops=True)`` counts conv/matmul/attention matrix products;
it does not count elementwise kernels, normalisation, pooling or softmax, so the
analytic cross-attention cost is reported separately instead of pretending the
profiler total is complete.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
sys.path.insert(0, RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS)

from model.casa_net import CASANet  # noqa: E402

WARMUP, REPEATS = 100, 300
# 2 directions x 2 (QK + AV) x 16384 queries x 40 keys/values x 32 channels MACs.
ATTENTION_MACS = 2 * 2 * 16384 * 40 * 32


def set_precision(tf32):
    """Set TF32 explicitly with the 2.9 API, falling back to the legacy flags."""
    mode = "tf32" if tf32 else "ieee"
    try:
        torch.backends.cudnn.conv.fp32_precision = mode
        torch.backends.cuda.matmul.fp32_precision = mode
    except AttributeError:
        torch.backends.cudnn.allow_tf32 = bool(tf32)
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if tf32 else "highest")


def sdpa_backend():
    if not torch.cuda.is_available():
        return dict(device="cpu")
    return dict(device="cuda", flash=torch.backends.cuda.flash_sdp_enabled(),
                memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                math=torch.backends.cuda.math_sdp_enabled())


def profile_flops(model, a, b):
    """Profiler FLOPs of one deployed prediction (conv/matmul/attention only)."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, with_flops=True) as recorder:
        with torch.inference_mode():
            model.predict(a, b)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    total = 0
    for event in recorder.key_averages():
        total += int(getattr(event, "flops", 0) or 0)
    return total


def load_weights(model, arm, checkpoint_root):
    """Fold the selected checkpoint into *model*; returns the provenance string."""
    state = None
    if checkpoint_root and arm:
        directory = Path(checkpoint_root) / arm
        for candidate in (directory / "best_model.pth", directory / "last.pth"):
            if candidate.is_file():
                payload = torch.load(candidate, map_location="cpu", weights_only=False)
                state = payload.get("best_state_dict") or payload.get("state_dict")
                if state is not None:
                    model.load_state_dict(state)
                    return str(candidate)
    return "random weights (no checkpoint)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", default=str(C.CHECKPOINTS),
                        help="directory holding <arm>/<seed>/best_model.pth")
    parser.add_argument("--arm", action="append", default=None,
                        help="benchmark only these arms (default: all five, seeds pooled)")
    parser.add_argument("--tf32", choices=("off", "on"), default="off")
    parser.add_argument("--random-weights", action="store_true",
                        help="benchmark the initial network instead of the checkpoints")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_precision(args.tf32 == "on")
    torch.backends.cudnn.benchmark = True
    arms = args.arm or list(C.ARM_ORDER)
    for arm in arms:
        if arm not in C.BASE_ORDER:
            raise SystemExit(f"unknown arm {arm!r}")
    a = torch.randn(1, 3, 256, 256, device=device)
    b = torch.randn(1, 3, 256, 256, device=device)
    payload = {}
    for arm in arms:
        run_arm = C.arm_name(arm, C.SEEDS[0])
        model = CASANet(None, **C.context_kwargs(run_arm)).to(device).eval()
        source = "random weights (--random-weights)"
        if not args.random_weights:
            source = load_weights(model, run_arm, args.checkpoint_root)
        registered = sum(parameter.numel() for parameter in model.parameters())
        model.switch_to_deploy()
        deployed = sum(parameter.numel() for parameter in model.parameters())
        with torch.inference_mode():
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
        peak_allocated = (torch.cuda.max_memory_allocated() / 1024 ** 2
                          if device == "cuda" else None)
        peak_reserved = (torch.cuda.max_memory_reserved() / 1024 ** 2
                         if device == "cuda" else None)
        ordered = sorted(timings)
        payload[arm] = dict(
            source=source, weights=source,
            median_ms=statistics.median(timings), mean_ms=statistics.fmean(timings),
            p95_ms=ordered[int(0.95 * (len(ordered) - 1))],
            fps=1000.0 / statistics.fmean(timings),
            registered_params=registered, deploy_params=deployed,
            profiler_flops_g=flops / 1e9,
            analytic_attention_macs_g=ATTENTION_MACS / 1e9,
            peak_allocated_mib=peak_allocated, peak_reserved_mib=peak_reserved)
        peak_text = f"{peak_allocated:.0f}" if peak_allocated is not None else "n/a"
        print(f"[BENCH] {arm}: p50={payload[arm]['median_ms']:.3f} "
              f"p95={payload[arm]['p95_ms']:.3f} ms, {payload[arm]['fps']:.2f} FPS, "
              f"{deployed} deploy params ({registered} registered), "
              f"{flops / 1e9:.3f} GFLOPs, attention {ATTENTION_MACS / 1e9:.3f} GMACs, "
              f"peak {peak_text} MiB, from {source}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    output = Path(args.output) if args.output else C.ROOT / "inference_benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(
        protocol=C.PROTOCOL, device=device,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        sdpa=sdpa_backend(), batch=1, input=256, precision="float32",
        tf32=args.tf32, warmup=WARMUP, repeats=REPEATS,
        coverage="deploy form, eval(), torch.inference_mode(), predict(); FLOPs from "
                 "torch.profiler(with_flops=True) covering conv/matmul/attention only; "
                 "norm/softmax/pool/elementwise are excluded and the analytic "
                 "cross-attention MACs are reported separately",
        arms=payload), indent=2))
    print(f"[BENCH] wrote {output}")


if __name__ == "__main__":
    main()
