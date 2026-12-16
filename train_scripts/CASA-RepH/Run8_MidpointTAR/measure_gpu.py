#!/usr/bin/env python3
"""Measure single-process GPU step cost and peak memory for a v8 Midpoint arm.

Writes `<ROOT>/gpu_measurement.json`, which pipeline.py requires before it will
run with SLOTS > 1.  Run it from the runtime scripts directory:
  CUDA_VISIBLE_DEVICES=0 python ../scripts/measure_gpu.py --out $ROOT/gpu_measurement.json
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CODE = Path(__file__).resolve().parent.parent / "Code"
PROTOCOL = "rep_h_v8_midtar_v1"
DEFAULT_PRETRAINED = ("/home/yqwang/projects/CASA-CD/pretrained_weight/"
                      "mobilenet_v2-b0353104.pth")
DEFAULT_ROOT = "/home/yqwang/outputs/CASA-CD/CASA-RepH/Run8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default=os.environ.get("RUNTIME", str(DEFAULT_CODE)))
    parser.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    parser.add_argument("--arm", default="cg_mid_h_rep")
    parser.add_argument("--mid-scale", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=os.environ.get("ROOT", DEFAULT_ROOT)
                        + "/gpu_measurement.json")
    parser.add_argument("--protocol", default=PROTOCOL)
    args = parser.parse_args()

    code = Path(args.code).resolve()
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    os.chdir(str(code))
    import torch
    import train_CASA as T
    from model.casa_net import CASANet

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; GPU measurement requires a GPU host")
    torch.manual_seed(2333)
    torch.cuda.manual_seed_all(2333)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    fresh = args.arm != "cg"
    model = CASANet(
        args.pretrained, module="none", tar_variant=args.arm,
        decoder_variant="reparam", reparam_mode="reparam",
        edge_supervision=False, mid_scale=(args.mid_scale if fresh else None),
    ).to(device).train()
    optimizer = T.make_optimizer(model, encoder_lr_mult=1.0, matched_ids=None)
    batch = args.batch_size
    image = torch.rand(batch, 6, 256, 256, device=device)
    target = (torch.rand(batch, 1, 256, 256, device=device) > 0.9).float()

    def one_step():
        optimizer.zero_grad(set_to_none=True)
        outputs, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
        loss, _, _ = T.training_losses(outputs, auxiliary, target, 1.0, 0.0,
                                       1.0, 0.0, 1, "all")
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite measurement loss")
        loss.backward()
        optimizer.step()
        return float(loss.detach())

    for _ in range(args.warmup):
        one_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    losses = []
    for _ in range(args.steps):
        losses.append(one_step())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    seconds_per_step = elapsed / args.steps
    result = {
        "protocol": args.protocol,
        "arm": args.arm,
        "batch_size": batch,
        "steps": args.steps,
        "warmup": args.warmup,
        "sec_per_step": seconds_per_step,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "measured_at": datetime.now(timezone.utc).isoformat(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
