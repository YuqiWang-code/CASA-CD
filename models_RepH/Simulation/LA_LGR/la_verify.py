# -*- coding: utf-8 -*-
"""LA1-LA4 acceptance for LA-LGR (run from models_RepH/Simulation/LA_LGR).

Writes results/la_acceptance.csv and prints a summary.  The same checks live
in models_RepH/Code/tests/test_la_lgr.py; this script records the numbers the
research document quotes.
"""
import csv
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Code"))

from model.layers.la_lgr import (  # noqa: E402
    LA_ARMS, LAModule, MultiScaleLA, algebra_from_parts, lorentz_exp_apply,
)

torch.set_default_dtype(torch.float64)
g = lambda s: torch.Generator().manual_seed(s)
B, G, D = 2, 2, 8


def points():
    z = 0.5 * torch.randn(B, G, D, 4, 4, generator=g(0))
    return torch.cat([torch.sqrt(1 + (z * z).sum(2, keepdim=True)), z], dim=2)


def generator(scale=0.2):
    return (scale * torch.randn(G, 28, generator=g(1)),
            scale * torch.randn(G, 8, generator=g(2)))


def q(X):
    return (X[:, :, :1] ** 2) - (X[:, :, 1:] ** 2).sum(2, keepdim=True)


def rows():
    X = points()
    up, b = generator()
    A = algebra_from_parts(up, b)
    Y = lorentz_exp_apply(X, A)
    expA = torch.matrix_exp(A)
    yield "LA1.expm", (Y - torch.einsum("gij,bgjhw->bgihw", expA, X)).abs().max().item(), 1e-12
    yield "LA1.manifold", (q(Y) - 1).abs().max().item(), 1e-12
    # isometry: exp(A)^T J exp(A) = J
    J = torch.diag(torch.tensor([1.0] + [-1.0] * D))
    yield "LA1.isometry", (expA.transpose(1, 2) @ J @ expA - J).abs().max().item(), 1e-12
    # LA2: boost grows the radius, rotation preserves it
    zb = (lorentz_exp_apply(X, algebra_from_parts(torch.zeros(G, 28), 0.2 * b))[:, :, 1:] ** 2).sum(2).mean()
    zr = (lorentz_exp_apply(X, algebra_from_parts(0.2 * torch.randn(G, 28, generator=g(3)), torch.zeros(G, 8)))[:, :, 1:] ** 2).sum(2).mean()
    r0 = (X[:, :, 1:] ** 2).sum(2).mean()
    yield "LA2.boost_radius", (zb - r0).item(), 0.0
    yield "LA2.rotation_radius", (zr - r0).abs().item(), 1e-9
    # LA3: deploy matches training for every arm
    for arm in ("h-la-plain", "h-la-rep", "h-la-channel", "h-la-diag", "e-la-plain"):
        module = MultiScaleLA(family=LA_ARMS[arm]["family"], kind=LA_ARMS[arm]["kind"])
        for p_ in module.parameters():
            with torch.no_grad():
                p_.normal_(0, 0.2, generator=g(4))
        module.eval()
        feat = [0.5 * torch.randn(2, 64, 16, 16, generator=g(5)) for _ in range(4)]
        deploy = MultiScaleLA(family=LA_ARMS[arm]["family"], kind=LA_ARMS[arm]["kind"])
        deploy.load_state_dict(module.state_dict())
        deploy.eval()
        a = module(feat)
        deploy.switch_to_deploy()
        b_ = deploy(feat)
        yield f"LA3.fold_{arm}", (a[1] - b_[1]).abs().max().item(), 1e-12
    # LA4: finite-difference gradient of the kernel coefficient
    module = LAModule(D, G, "h", "plain")
    torch.manual_seed(9)
    with torch.no_grad():
        module.free["main"].normal_(0, 0.2, generator=g(6))
        module.b.normal_(0, 0.2, generator=g(7))
        module.upper.normal_(0, 0.2, generator=g(8))
    X4 = points()
    module.zero_grad()
    (module(X4) ** 2).sum().backward()
    analytic = module.free["main"].grad.clone()
    eps = 1e-6
    fd = torch.zeros_like(analytic)
    base = module.free["main"].detach().clone()
    for i in range(base.shape[1]):
        module.free["main"].data = base.clone()
        module.free["main"].data[0, i] += eps
        with torch.no_grad():
            lp = (module(X4) ** 2).sum()
        module.free["main"].data = base.clone()
        module.free["main"].data[0, i] -= eps
        with torch.no_grad():
            lm = (module(X4) ** 2).sum()
        module.free["main"].data = base.clone()
        fd[0, i] = (lp - lm) / (2 * eps)
    module.free["main"].grad = analytic
    rel = (analytic[0] - fd[0]).abs().max() / (fd[0].abs().max() + 1e-12)
    yield "LA4.grad_rel", rel.item(), 1e-4


def main():
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    rows_ = list(rows())
    with open(os.path.join(out_dir, "la_acceptance.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "value", "tolerance"])
        for name, value, tol in rows_:
            w.writerow([name, f"{value:.6e}", f"{tol:.1e}"])
    print("check,value,tolerance")
    for name, value, tol in rows_:
        print(f"{name},{value:.6e},{tol:.1e}")
    print("[LA-ACCEPTANCE] rows:", len(rows_))


if __name__ == "__main__":
    main()
