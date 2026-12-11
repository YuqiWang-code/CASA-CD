"""Unit tests for the local geometric re-parameterization (LGR) primitives."""
import torch

from model.layers.lgr_geometry import (
    ELGRPlain, ELGRRep, LGRDeploy, LGRPlain, LGRRep,
    apply_env_kernel, boost_spatial, inverse_boost, lift_grouped, mink_inner,
    project_tangent, q_form, retract, squared_distance, zero_sum_kernel,
)


def _lift(z):
    return lift_grouped(z)


def test_lift_grouped_on_manifold():
    z = torch.randn(2, 4, 8, 12, 12, dtype=torch.float64)
    X = _lift(z)
    q = q_form(X)
    assert torch.allclose(q, torch.ones_like(q), atol=1e-12)


def test_retract_stays_on_manifold():
    torch.manual_seed(0)
    z = torch.randn(2, 4, 8, 8, 8, dtype=torch.float64)
    X = _lift(z)
    V = project_tangent(X, torch.randn_like(X) * 0.5)
    Y = retract(X, V)
    q = q_form(Y)
    assert (q > 0).all() and torch.allclose(q, torch.ones_like(q), atol=1e-10)


def test_project_tangent_orthogonal():
    torch.manual_seed(1)
    X = _lift(torch.randn(2, 4, 8, 8, 8, dtype=torch.float64))
    S = torch.randn_like(X)
    V = project_tangent(X, S)
    assert torch.allclose(mink_inner(X, V), torch.zeros_like(mink_inner(X, V)), atol=1e-12)


def test_boost_isometry():
    torch.manual_seed(2)
    X = _lift(torch.randn(2, 4, 8, 8, 8, dtype=torch.float64))
    S1 = torch.randn_like(X) * 0.3
    S2 = torch.randn_like(X) * 0.3
    u1 = boost_spatial(X, S1)
    u2 = boost_spatial(X, S2)
    Y1 = inverse_boost(X, lift_grouped(u1))
    Y2 = inverse_boost(X, lift_grouped(u2))
    d_lorentz = squared_distance(Y1, Y2)
    d_origin = squared_distance(lift_grouped(u1), lift_grouped(u2))
    assert torch.allclose(d_lorentz, d_origin, atol=1e-10, rtol=1e-9)


def test_zero_params_identity():
    for cls in (LGRPlain, LGRRep):
        m = cls(4).double()
        X = _lift(torch.randn(2, 4, 8, 10, 10, dtype=torch.float64))
        Y = m(X)
        assert torch.allclose(Y, X, atol=1e-12, rtol=0)


def test_euclidean_zero_params_identity():
    m = ELGRPlain(4).double()
    X = _lift(torch.randn(2, 4, 8, 10, 10, dtype=torch.float64))
    Y = m(X)
    assert torch.allclose(Y, X, atol=1e-12, rtol=0)


def _perturb(m, scale=0.05):
    torch.manual_seed(7)
    for p in m.parameters():
        if p.numel():
            with torch.no_grad():
                p.add_(torch.randn_like(p) * scale)


def test_lgr_rep_fold_equivalence():
    torch.manual_seed(3)
    X = _lift(torch.randn(2, 4, 8, 12, 12, dtype=torch.float64) * 0.5)
    for cls in (LGRPlain, LGRRep):
        m = cls(4).double()
        _perturb(m)
        y = m(X)
        d = LGRDeploy(4, kernel=m.deploy_kernel().detach().clone()).double()
        y2 = d(X)
        assert torch.allclose(y, y2, atol=1e-12, rtol=0), cls.__name__


def test_e_lgr_fold_equivalence():
    torch.manual_seed(4)
    X = _lift(torch.randn(2, 4, 8, 12, 12, dtype=torch.float64) * 0.5)
    for cls in (ELGRPlain, ELGRRep):
        m = cls(4).double()
        _perturb(m)
        y = m(X)
        from model.layers.lgr_geometry import ELGRDeploy
        d = ELGRDeploy(4, kernel=m.deploy_kernel().detach().clone()).double()
        y2 = d(X)
        assert torch.allclose(y, y2, atol=1e-12, rtol=0), cls.__name__
