# -*- coding: utf-8 -*-
"""RepH v3 LA-LGR acceptance: LA1 geometry, LA2 contraction, LA3 fold, LA4 signal."""
import pytest
import torch

from model.layers.la_lgr import (
    LA_ARMS, LAModule, MultiScaleLA, algebra_from_parts, la_parameter_count,
    lorentz_exp_apply, omega_from_upper,
)
from model.casa_net import CASANet


def _random_points(batch=2, groups=2, d=8, h=4, w=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    xs = torch.randn(batch, groups, d, h, w, generator=g, dtype=torch.float64)
    x0 = torch.sqrt(1.0 + (xs * xs).sum(dim=2, keepdim=True))
    return torch.cat([x0, xs], dim=2)


def _random_generator(groups=2, seed=0, scale=0.2):
    g = torch.Generator().manual_seed(seed)
    upper = scale * torch.randn(groups, 28, generator=g, dtype=torch.float64)
    b = scale * torch.randn(groups, 8, generator=g, dtype=torch.float64)
    return upper, b


def test_la1_exp_matches_matrix_exponential():
    torch.set_default_dtype(torch.float64)
    X = _random_points()
    upper, b = _random_generator()
    A = algebra_from_parts(upper, b)
    Y = lorentz_exp_apply(X, A)
    # reference: expm(A) @ X, with expm computed on the ambient matrix
    A_flat = A.reshape(-1, 9, 9)
    expA = torch.matrix_exp(A_flat).reshape(A.shape)
    Y_ref = torch.einsum("gij,bgjhw->bgihw", expA, X)
    assert (Y - Y_ref).abs().max() < 1e-12
    torch.set_default_dtype(torch.float32)


def test_la1_manifold_and_tangent():
    torch.set_default_dtype(torch.float64)
    X = _random_points()
    upper, b = _random_generator(seed=3)
    Y = lorentz_exp_apply(X, algebra_from_parts(upper, b))
    q = (Y[:, :, :1] ** 2) - (Y[:, :, 1:] ** 2).sum(dim=2, keepdim=True)
    assert (q - 1.0).abs().max() < 1e-12
    torch.set_default_dtype(torch.float32)


def test_la2_contraction_direction():
    torch.set_default_dtype(torch.float64)
    X = _random_points(groups=1)
    # boost-only generator: the spatial radius grows; rotation-only: bounded
    _, b = _random_generator(groups=1, seed=5)
    Yb = lorentz_exp_apply(X, algebra_from_parts(torch.zeros(1, 28, dtype=torch.float64), 0.2 * b))
    rb = (Yb[:, :, 1:] ** 2).sum(dim=2).mean()
    r0 = (X[:, :, 1:] ** 2).sum(dim=2).mean()
    assert float(rb) > float(r0)
    upper = 0.2 * torch.randn(1, 28, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    Yr = lorentz_exp_apply(X, algebra_from_parts(upper, torch.zeros(1, 8, dtype=torch.float64)))
    rr = (Yr[:, :, 1:] ** 2).sum(dim=2).mean()
    assert abs(float(rr) - float(r0)) < 1e-9
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("family,kind", [("h", "plain"), ("h", "rep"), ("h", "channel"),
                                         ("h", "diag"), ("e", "plain"), ("e", "rep")])
def test_la3_deploy_matches_train(family, kind):
    torch.set_default_dtype(torch.float64)
    module = LAModule(8, 2, family, kind)
    with torch.no_grad():
        if hasattr(module, "free"):
            for name in module.free:
                module.free[name].normal_(0.0, 0.2, generator=torch.Generator().manual_seed(11))
        module.b.normal_(0.0, 0.2, generator=torch.Generator().manual_seed(12))
        module.upper.normal_(0.0, 0.2, generator=torch.Generator().manual_seed(13))
        if kind == "rep":
            module.u.normal_(0.0, 0.1, generator=torch.Generator().manual_seed(14))
            module.v.normal_(0.0, 0.1, generator=torch.Generator().manual_seed(15))
    X = _random_points()
    module.eval()
    deploy = module.to_deploy()
    with torch.no_grad():
        a = module(X)
        b = deploy(X)
    assert (a - b).abs().max() < 1e-12
    torch.set_default_dtype(torch.float32)
    module32 = module.float()
    with torch.no_grad():
        a32 = module32(X.float())
        b32 = module32.to_deploy()(X.float())
    assert (a32 - b32).abs().max() < 2e-4


@pytest.mark.parametrize("kind", ["plain", "rep", "diag", "channel"])
def test_la4_training_signal(kind):
    torch.set_default_dtype(torch.float64)
    module = LAModule(8, 2, "h", kind)
    X = _random_points()
    Y = module(X)
    loss = (Y * Y).sum()
    loss.backward()
    params = [p for p in module.parameters() if p.requires_grad]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert any(p.grad.abs().sum() > 0 for p in params)
    torch.set_default_dtype(torch.float32)


def test_la_arm_table():
    assert set(LA_ARMS) == {"none", "e-la-plain", "h-la-plain", "h-la-rep",
                            "h-la-channel", "h-la-diag"}


@pytest.mark.parametrize("arm", ["e-la-plain", "h-la-plain", "h-la-rep",
                                 "h-la-channel", "h-la-diag"])
def test_la_network_forward_backward_deploy(arm):
    model = CASANet(None, module="none", reph_arm="legacy", la_arm=arm,
                    tar_variant="reparam", decoder_variant="reparam")
    model.train()
    a = torch.randn(2, 3, 128, 128)
    b = torch.randn(2, 3, 128, 128)
    out = model(a, b)
    out[0].mean().backward()
    la_params = [p for p in model.la.parameters() if p.requires_grad] if model.la else []
    if arm != "legacy":
        assert la_params and all(p.grad is not None for p in la_params)
    model.eval()
    deploy = (CASANet(None, module="none", reph_arm="legacy", la_arm=arm,
                      tar_variant="reparam", decoder_variant="reparam")
              .eval())
    deploy.load_state_dict(model.state_dict())
    deploy.switch_to_deploy()
    with torch.no_grad():
        p1 = model(a, b)[0]
        p2 = deploy(a, b)[0]
    assert (p1 - p2).abs().max() < 2e-4
    assert int(((p1 > 0.5) != (p2 > 0.5)).sum()) == 0
    assert la_parameter_count(model) >= 0
