# -*- coding: utf-8 -*-
"""Deployment / training accounting for the MCS module (no hidden hooks).

Reports, for a given arm:
  * training parameters (geometry / rep / evidence) split by level,
  * deployed coefficients (full W vs compact upper-triangular form),
  * persistent buffers (scales) and state_dict bytes,
  * analytic MAC of the deployed geometry (W v + evidence projection per group),
  * optional latency of a folded module forward on CUDA/CPU.

The analytic MAC intentionally excludes the pointwise lift/midpoint/asinh/log1p
and memory traffic; those are reported as "not counted" and measured separately.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

D = 8
LEVELS = {1: dict(channels=32, groups=4, size=32), 2: dict(channels=96, groups=12, size=16)}


def analytic(arm: str):
    family, mode = arm.split("-")[1], arm.split("-")[2]
    total = dict(train=0, geometry=0, rep=0, evidence=0, deploy_full=0, deploy_compact=0,
                 deploy_buffers=0, mac=0)
    for level, spec in LEVELS.items():
        g, c, size = spec["groups"], spec["channels"], spec["size"]
        geom = 0 if mode == "fixed" else g * D * (D + 1) // 2
        rep = g * (D + 1) if mode == "rep" else 0
        ev = g * 64
        pixels = g * size * size
        w_mac = 0 if mode == "fixed" else pixels * D * D
        mac = w_mac + pixels * 64
        total["train"] += geom + rep + ev
        total["geometry"] += geom
        total["rep"] += rep
        total["evidence"] += ev
        total["deploy_full"] += (0 if mode == "fixed" else g * D * D) + ev
        total["deploy_compact"] += geom + ev
        total["deploy_buffers"] += 1
        total["mac"] += mac
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="mcs-h-plain")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--latency", action="store_true")
    args = parser.parse_args()

    from model.layers.mcs_rep import ARMS, MultiScaleMCS

    module = MultiScaleMCS(args.arm, scales={"1": 1.0, "2": 1.0})
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    payload = dict(arm=args.arm, config=ARMS[args.arm], analytic=analytic(args.arm),
                   module_trainable=trainable,
                   state_dict_bytes=sum(t.numel() * t.element_size()
                                        for t in module.state_dict().values()))
    if args.latency:
        device = torch.device(args.device)
        module = module.to(device).eval()
        inputs = {1: (torch.randn(8, 32, 32, 32, device=device),
                      torch.randn(8, 32, 32, 32, device=device)),
                  2: (torch.randn(8, 96, 16, 16, device=device),
                      torch.randn(8, 96, 16, 16, device=device))}
        with torch.no_grad():
            for _ in range(10):
                for level, (fa, fb) in inputs.items():
                    module.levels[str(level)](fa, fb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times = []
            for _ in range(50):
                start = time.perf_counter()
                for level, (fa, fb) in inputs.items():
                    module.levels[str(level)](fa, fb)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1e3)
        times.sort()
        payload["latency_ms"] = dict(p50=times[len(times) // 2], p90=times[int(0.9 * len(times))],
                                     device=str(device), batch=8,
                                     note="training-parameterisation module only, not the full net")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
