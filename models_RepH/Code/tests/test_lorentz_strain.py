# -*- coding: utf-8 -*-
"""Acceptance tests for Lorentz Strain (RepH v5)."""
import pytest
import torch

from model.layers.lgr_geometry import lift_grouped, q_form, spatial_readout
from model.layers.lorentz_strain import (
    MultiScaleStrain, StrainDeploy, StrainLocal, calibrate_scale,
)

_HW = 5


def _batch(B=2, G=8, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = 0.3 * torch.randn(B, G, d, _HW, _HW, generator=g, dtype=torch.float64)
    return z, lift_grouped(z)


def _filled(family="h", strain="diag", trep=False, seed=1, scale=0.05):
    torch.manual_seed(seed)
    m = StrainLocal(8, 8, family=family, strain=strain, trep=trep,
                    scale=scale, dtype=torch.float64)
    with torch.no_grad():
        m.free.normal_(0.0, 0.2)
        m.b.normal_(0.0, 0.1)
        m.upper.normal_(0.0, 0.1)
        if strain == "diag":
            m.t_diag.normal_(0.0, 0.1)
        else:
            m.t_sym.normal_(0.0, 0.1)
        if trep:
            m.t_rep.normal_(0.0, 0.1)
            m.t_alpha.fill_(0.5)
    return m


def test_ls1_identity_at_init():
    z, X = _batch()
    m = StrainLocal(8, 8, family="h", dtype=torch.float64)
    with torch.no_grad():
        y = m(X)
    assert float((y - X).abs().max()) < 1e-13
    me = StrainLocal(8, 8, family="e", dtype=torch.float64)
    with torch.no_grad():
        ye = me(z)
    assert float((ye - z).abs().max()) < 1e-15


def test_ls2_on_manifold():
    z, X = _batch(seed=3)
    for family in ("h", "e"):
        for strain, trep in (("diag", False), ("sym", False), ("diag", True)):
            m = _filled(family, strain, trep)
            with torch.no_grad():
                y = m(X if family == "h" else z)
            if family == "h":
                assert float((q_form(y) - 1.0).abs().max()) < 1e-12


def test_ls3_q_and_scale():
    z, X = _batch(seed=4)
    m = _filled("h", "sym", True, seed=2, scale=0.3)
    with torch.no_grad():
        y = m(X)
    assert float((q_form(y) - 1.0).abs().max()) < 1e-12
    assert float(y[:, :, 1:].abs().max()) > float(z.abs().max()) * 0.1


def test_ls4_near_euclidean_h():
    z, X = _batch(seed=7)
    m = _filled("h", "diag", False, seed=14, scale=1e-5)
    with torch.no_grad():
        m.b.zero_(); m.upper.zero_(); m.t_diag.zero_()
    with torch.no_grad():
        out = spatial_readout(m(X))
    assert float((out.reshape_as(z) - z).abs().max()) < 1e-4


def test_ls5_group_and_batch_independence():
    z, X = _batch(B=3, seed=8)
    m = _filled("h", "diag", False, seed=15)
    with torch.no_grad():
        y0 = m(X)
        m.b[0].fill_(0.5)
        y1 = m(X)
    assert float((y1[:, :1] - y0[:, :1]).abs().max()) > 1e-6
    assert float((y1[:, 1:] - y0[:, 1:]).abs().max()) < 1e-12
    with torch.no_grad():
        y_1 = m(X[:1])
    assert float((y1[:1] - y_1).abs().max()) < 1e-13


def test_ls6_gradients():
    z, X = _batch(seed=9)
    for family in ("h", "e"):
        m = _filled(family, "diag", True, seed=16)
        x = X if family == "h" else z
        y = m(x)
        (y * y).mean().backward()
        for name in ("free", "b", "upper", "t_diag", "t_rep", "t_alpha"):
            g = getattr(m, name).grad
            assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0, name


def test_ls7_deploy_reload():
    z, X = _batch(seed=10)
    for family in ("h", "e"):
        m = _filled(family, "diag", False, seed=17)
        with torch.no_grad():
            y = m(X if family == "h" else z)
            dep = m.to_deploy().to(torch.float64)
            y2 = dep(X if family == "h" else z)
        assert float((y2 - y).abs().max()) < 1e-8, family


def test_ls8_calibrate_scale():
    z, _ = _batch(seed=11)
    s = calibrate_scale(z)
    assert 0.0 < s <= 1.0
    m = MultiScaleStrain(groups=8, family="h", scales=[s, s, s, s])
    feats = [0.2 * torch.randn(1, 64, s_, s_, dtype=torch.float32) for s_ in (16, 8, 4, 2)]
    with torch.no_grad():
        out = m(feats)
    assert len(out) == 4 and out[0].shape[1] == 64
    m.switch_to_deploy()
    with torch.no_grad():
        out2 = m(feats)
    for a, b in zip(out, out2):
        assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("arm", ["e-strain-p", "h-strain-p", "e-strain-sym",
                                 "h-strain-sym", "h-strain-trep"])
def test_ls9_network_forward_backward_deploy(arm):
    from model.casa_net import CASANet
    model = CASANet(None, module="none", reph_arm="legacy", strain_arm=arm,
                    tar_variant="reparam", decoder_variant="reparam")
    model.train()
    a = torch.randn(2, 3, 128, 128)
    b = torch.randn(2, 3, 128, 128)
    out = model(a, b)
    out[0].mean().backward()
    params = [p for p in model.strain.parameters() if p.requires_grad]
    assert params and all(p.grad is not None for p in params)
    model.eval()
    deploy = (CASANet(None, module="none", reph_arm="legacy", strain_arm=arm,
                      tar_variant="reparam", decoder_variant="reparam").eval())
    deploy.load_state_dict(model.state_dict())
    deploy.switch_to_deploy()
    with torch.no_grad():
        p1 = model(a, b)[0]
        p2 = deploy(a, b)[0]
    assert (p1 - p2).abs().max() < 2e-4
    assert int(((p1 > 0.5) != (p2 > 0.5)).sum()) == 0


def test_ls9_la_and_strain_exclusive():
    from model.casa_net import CASANet
    with pytest.raises(ValueError):
        CASANet(None, module="none", reph_arm="legacy", la_arm="h-lgr-c-plain",
                strain_arm="h-strain-p")
