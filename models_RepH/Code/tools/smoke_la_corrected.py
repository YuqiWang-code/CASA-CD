# -*- coding: utf-8 -*-
"""S0 smoke for LA-LGR-Corrected: initial identity, gradients, deploy, memory.

Runs entirely on synthetic tensors; the real-data smoke is the same script
with --pretrained (and on the server GPU) for one short forward/backward.
"""
import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model.casa_net import CASANet
from model.layers.la_lgr_corrected import LA_CORRECTED_ARMS, low_rank_parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="h-la-c-rep")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--pretrained", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    torch.manual_seed(0)
    base = CASANet(args.pretrained, module="none", la_arm="none")
    model = CASANet(args.pretrained, module="none", la_arm=args.arm)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    unexpected = [k for k in unexpected if not k.startswith("la.")]
    assert not unexpected, unexpected
    print("[S0] missing (expected la.* only):", sum(1 for k in missing), flush=True)
    assert all(k.startswith("la.") for k in missing), missing[:5]
    model.to(args.device).eval()
    a = torch.randn(2, 3, args.size, args.size, device=args.device)
    b = torch.randn(2, 3, args.size, args.size, device=args.device)
    with torch.no_grad():
        y_base = base.to(args.device).eval()(a, b)
        y_new = model(a, b)
    init_diff = max(float((x - y).abs().max()) for x, y in zip(y_base, y_new))
    print("[S0] initial max diff (all levels):", init_diff, flush=True)

    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    target = (torch.rand_like(y_new[0]) > 0.5).float()
    for step in range(args.steps):
        out = model(a, b)
        levels = [x for x in out] if isinstance(out, (tuple, list)) else [out]
        levels = [x for x in levels if isinstance(x, torch.Tensor)]
        loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(
            l.float().reshape_as(target.float()), target.float()) for l in levels) / len(levels)
        opt.zero_grad(); loss.backward(); opt.step()
        print(f"[S0] step {step} loss {float(loss.detach()):.4f}", flush=True)

    if args.arm in LA_CORRECTED_ARMS and LA_CORRECTED_ARMS[args.arm] and \
            LA_CORRECTED_ARMS[args.arm].get("lowrank"):
        la = model.la.layers[1]
        b_aux, om_aux = low_rank_parts(la.f, la.g)
        print("[S0] A_aux b:", float(b_aux.abs().max()),
              "om:", float(om_aux.abs().max()), flush=True)

    model.eval()
    with torch.no_grad():
        y = model(a, b)
    deploy = copy.deepcopy(model).eval()
    deploy.switch_to_deploy()
    with torch.no_grad():
        yd = deploy(a, b)
    diffs = [float((x - z).abs().max()) for x, z in zip(y, yd)]
    print("[S0] deploy maxdiff per level:", diffs, flush=True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    deployable = sum(p.numel() for p in deploy.parameters())
    print(f"[S0] trainable {trainable} deployable {deployable}", flush=True)
    if torch.cuda.is_available() and args.device != "cpu":
        print("[S0] max memory MiB",
              torch.cuda.max_memory_allocated() / 2**20, flush=True)
    print("[S0] OK", flush=True)


if __name__ == "__main__":
    main()
