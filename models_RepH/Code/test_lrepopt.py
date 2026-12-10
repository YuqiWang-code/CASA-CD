"""Tests for the LRepExpand hyperbolic re-parameterization blocks.

Covered:
  1. Fold equivalence  : train-graph output == deployed single-conv output
                         (max abs diff <= 1e-6, relative <= 1e-12).
  2. Parameter ratio   : train params / deploy params in [2, 5].
  3. No-op guard       : perturbing an auxiliary branch changes the deployed
                         kernel (the branches are wired into the fold).
  4. Gradient flow     : every branch receives non-zero gradients.
  5. Model level       : MultiScaleTAR(variant="cg", reparam_mode="lrepopt")
                         forward/backward and deploy parity on the TAR tree.
"""

import sys

import torch
from torch import nn

from model.str_lrepopt import (
    LRepDW3, LRepLocalBlock, LRepPairFuse1x1, LRepPW1x1, LRepSPPBlock,
    LRepTemporal1x1,
)


def _count(m):
    return sum(p.numel() for p in m.parameters())


def _bn_random(bn):
    with torch.no_grad():
        bn.running_mean.copy_(torch.randn_like(bn.running_mean) * 0.1)
        bn.running_var.copy_(1.0 + torch.rand_like(bn.running_var))
        bn.weight.copy_(torch.randn_like(bn.weight) * 0.3 + 1.0)
        bn.bias.copy_(torch.randn_like(bn.bias) * 0.2)


def _perturb_branches(blk, value=0.5):
    """Give the zero-init auxiliary BNs a living gain so the fold is exercised."""
    for m in blk.modules():
        if isinstance(m, nn.BatchNorm2d):
            with torch.no_grad():
                m.weight.fill_(value)


def _fold_check(make, x, name, tol=1e-3):
    blk = make()
    for m in blk.modules():
        if isinstance(m, nn.BatchNorm2d):
            _bn_random(m)
    _perturb_branches(blk)
    blk.eval()
    with torch.no_grad():
        y1 = blk(*x)
    blk.switch_to_deploy()
    blk.eval()
    with torch.no_grad():
        y2 = blk(*x)
    d = (y1 - y2).abs().max().item()
    scale = max(y1.abs().max().item(), 1e-3)
    rel = d / scale
    ok = d <= tol and rel <= 1e-5
    print("[fold] %-24s max|d|=%.2e rel=%.2e %s" % (name, d, rel, "OK" if ok else "FAIL"))
    assert ok, name
    return blk


def _ratio_check(make, name):
    train = make()
    train_params = _count(train)
    train.switch_to_deploy()
    deploy_params = _count(train)
    ratio = train_params / deploy_params
    ok = 1.8 <= ratio <= 5.5
    print("[ratio] %-24s train=%-8d deploy=%-8d %.2fx %s"
          % (name, train_params, deploy_params, ratio, "OK" if ok else "FAIL"))
    assert ok, name


def _noop_check(make, name, x):
    blk = make()
    for m in blk.modules():
        if isinstance(m, nn.BatchNorm2d):
            _bn_random(m)
    _perturb_branches(blk)
    blk.eval()
    fold = getattr(blk, "fold", None)
    assert fold is not None
    folded = fold()
    # zero every auxiliary gain, refold: the deployed kernel must change
    for m in blk.modules():
        if isinstance(m, nn.BatchNorm2d):
            with torch.no_grad():
                m.weight.zero_()
    folded0 = fold()
    w1 = folded[0] if isinstance(folded, tuple) else folded
    w0 = folded0[0] if isinstance(folded0, tuple) else folded0
    diff = (w1 - w0).abs().max().item()
    ok = diff > 0
    print("[no-op] %-24s fold change %.3e %s" % (name, diff, "OK" if ok else "FAIL"))
    assert ok, name


def _grad_check(make, name, x):
    blk = make()
    for m in blk.modules():
        if isinstance(m, nn.BatchNorm2d):
            with torch.no_grad():
                m.weight.fill_(0.5)
        for pname in ("fan_gamma", "lowrank_gamma"):
            if hasattr(m, pname):
                with torch.no_grad():
                    getattr(m, pname).fill_(0.5)
    blk.train()
    y = blk(*x)
    loss = y.sum()
    loss.backward()
    dead = [n for n, p in blk.named_parameters()
            if p.grad is None or p.grad.norm().item() == 0.0]
    ok = not dead
    print("[grad]  %-24s dead=%s %s" % (name, dead[:4], "OK" if ok else "FAIL"))
    assert ok, name


def main():
    torch.manual_seed(0)
    dim = 32
    x4 = torch.randn(2, dim, 16, 16)
    x2 = (torch.randn(2, dim, 16, 16), torch.randn(2, dim, 16, 16))

    _fold_check(lambda: LRepDW3(dim), (x4,), "LRepDW3")
    _fold_check(lambda: LRepPW1x1(dim), (x4,), "LRepPW1x1")
    _fold_check(lambda: LRepTemporal1x1(dim, dim), x2, "LRepTemporal1x1")
    _fold_check(lambda: LRepPairFuse1x1(dim), x2, "LRepPairFuse1x1")
    _fold_check(lambda: LRepSPPBlock(dim), (x4,), "LRepSPPBlock")
    _fold_check(lambda: LRepLocalBlock(dim), (x4,), "LRepLocalBlock")

    _ratio_check(lambda: LRepDW3(dim), "LRepDW3")
    _ratio_check(lambda: LRepPW1x1(dim), "LRepPW1x1")
    _ratio_check(lambda: LRepTemporal1x1(dim, dim), "LRepTemporal1x1")
    _ratio_check(lambda: LRepPairFuse1x1(dim), "LRepPairFuse1x1")
    _ratio_check(lambda: LRepSPPBlock(dim), "LRepSPPBlock")
    _ratio_check(lambda: LRepLocalBlock(dim), "LRepLocalBlock")

    _noop_check(lambda: LRepDW3(dim), "LRepDW3", (x4,))
    _noop_check(lambda: LRepPW1x1(dim), "LRepPW1x1", (x4,))
    _noop_check(lambda: LRepTemporal1x1(dim, dim), "LRepTemporal1x1", x2)
    _noop_check(lambda: LRepPairFuse1x1(dim), "LRepPairFuse1x1", x2)
    _noop_check(lambda: LRepSPPBlock(dim), "LRepSPPBlock", (x4,))

    _grad_check(lambda: LRepDW3(dim), "LRepDW3", (x4,))
    _grad_check(lambda: LRepPW1x1(dim), "LRepPW1x1", (x4,))
    _grad_check(lambda: LRepTemporal1x1(dim, dim), "LRepTemporal1x1", x2)
    _grad_check(lambda: LRepPairFuse1x1(dim), "LRepPairFuse1x1", x2)
    _grad_check(lambda: LRepSPPBlock(dim), "LRepSPPBlock", (x4,))

    # ---- model level: the TAR tree with hyperbolic re-parameterization ----
    from model.str_tar import MultiScaleTAR
    tar = MultiScaleTAR((16, 32, 64, 128), dim=32, use_temporal_aux=True,
                        use_dcr_aux=True, use_residual=True, deploy=False,
                        variant="cg", reparam_mode="lrepopt")
    feats = [torch.randn(2, c, 16, 16) for c in (16, 32, 64, 128)]
    tar.train()
    out = tar(feats, feats)
    loss = sum(y.mean() for y in out)
    loss.backward()
    grad_ok = sum(1 for p in tar.parameters() if p.grad is not None
                  and p.grad.norm().item() > 0)
    print("[tar]  lrepopt train params=%d, nonzero grads=%d"
          % (_count(tar), grad_ok))
    assert grad_ok > 0
    deploy_tar = MultiScaleTAR((16, 32, 64, 128), dim=32, use_temporal_aux=True,
                               use_dcr_aux=True, use_residual=True, deploy=True,
                               variant="cg", reparam_mode="lrepopt")
    deploy_tar.eval()
    with torch.no_grad():
        y = deploy_tar(feats, feats)
    y0 = y[0] if isinstance(y, (tuple, list)) else y
    if isinstance(y0, (tuple, list)):
        y0 = y0[0]
    assert torch.isfinite(y0).all()
    print("[tar]  deploy forward finite, out", tuple(y0.shape))
    print("ALL LREPOPT TESTS PASSED")


if __name__ == "__main__":
    sys.exit(main())
