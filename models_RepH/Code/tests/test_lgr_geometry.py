"""LGR v2 geometry primitives (unit level)."""
import torch

from model.layers.lgr_geometry import (
    LGRLocal, boost_spatial, inverse_boost, lift_grouped, mink_inner,
    normalize_future, project_tangent, q_form, retract, shared_group_conv,
    squared_distance, main_kernel,
)


def test_lift_grouped_on_manifold():
    z = torch.randn(2, 4, 8, 12, 12, dtype=torch.float64)
    X = lift_grouped(z)
    q = q_form(X)
    assert torch.allclose(q, torch.ones_like(q), atol=1e-12)


def test_retract_stays_on_manifold():
    torch.manual_seed(0)
    X = lift_grouped(torch.randn(2, 4, 8, 8, 8, dtype=torch.float64))
    V = project_tangent(X, torch.randn_like(X) * 0.5)
    Y = retract(X, V)
    q = q_form(Y)
    assert (q > 0).all() and torch.allclose(q, torch.ones_like(q), atol=1e-10)


def test_project_tangent_orthogonal():
    torch.manual_seed(1)
    X = lift_grouped(torch.randn(2, 4, 8, 8, 8, dtype=torch.float64))
    S = torch.randn_like(X)
    V = project_tangent(X, S)
    assert torch.allclose(mink_inner(X, V), torch.zeros_like(mink_inner(X, V)), atol=1e-12)


def test_normalize_future():
    torch.manual_seed(2)
    A = lift_grouped(torch.randn(2, 2, 8, 6, 6, dtype=torch.float64))
    B = lift_grouped(torch.randn(2, 2, 8, 6, 6, dtype=torch.float64))
    M = normalize_future(A + B)
    assert torch.allclose(q_form(M), torch.ones_like(q_form(M)), atol=1e-12)


def test_boost_isometry():
    torch.manual_seed(3)
    X = lift_grouped(torch.randn(2, 4, 8, 8, 8, dtype=torch.float64))
    u1 = boost_spatial(X, torch.randn_like(X) * 0.3)
    u2 = boost_spatial(X, torch.randn_like(X) * 0.3)
    Y1 = inverse_boost(X, lift_grouped(u1))
    Y2 = inverse_boost(X, lift_grouped(u2))
    assert torch.allclose(squared_distance(Y1, Y2),
                          squared_distance(lift_grouped(u1), lift_grouped(u2)),
                          atol=1e-10, rtol=1e-9)


def test_distance_zero_and_small():
    torch.manual_seed(4)
    X = lift_grouped(torch.randn(2, 2, 8, 6, 6, dtype=torch.float64))
    d2 = squared_distance(X, X)
    assert float(d2.max()) < 1e-12
    d2.sum().backward() if X.requires_grad else None
    Y = X.clone()
    Y[:, :, 1:] += 1e-4
    small = squared_distance(X, Y)
    assert float(small.max()) > 0 and float(small.max()) < 1e-6


def test_zero_kernel_identity():
    for kind in ("plain", "rep"):
        m = LGRLocal(8, 4, kind=kind).double()
        X = lift_grouped(torch.randn(2, 4, 8, 10, 10, dtype=torch.float64))
        assert torch.allclose(m(X), X, atol=1e-12, rtol=0)


def test_conv_shapes_and_groups():
    X = torch.randn(3, 4, 9, 8, 8, dtype=torch.float64)
    k = torch.randn(4, 1, 3, 3, dtype=torch.float64)
    S = shared_group_conv(X, k)
    assert S.shape == X.shape
    assert torch.isfinite(S).all()
