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


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    a = torch.randn(1, 3, 256, 256, device=device)
    b = torch.randn(1, 3, 256, 256, device=device)
    payload = {}
    for arm in C.ARM_ORDER:
        # the same constructor options prepare/validate use, so the relation and
        # geometry switches are benchmarked in their real deployed form
        model = CASANet(None, **C.context_kwargs(arm)).to(device).eval().switch_to_deploy()
        with torch.no_grad():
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
        payload[arm] = dict(median_ms=statistics.median(timings),
                            mean_ms=statistics.fmean(timings),
                            p95_ms=sorted(timings)[int(0.95 * (len(timings) - 1))],
                            deploy_params=sum(p.numel() for p in model.parameters()))
        print(f"[BENCH] {arm}: p50={payload[arm]['median_ms']:.3f} "
              f"p95={payload[arm]['p95_ms']:.3f} ms, "
              f"{payload[arm]['deploy_params']} deploy params")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    (C.ROOT / "inference_benchmark.json").write_text(
        json.dumps(dict(device=device, batch=1, input=256, precision="float32", arms=payload), indent=2))


if __name__ == "__main__":
    main()
