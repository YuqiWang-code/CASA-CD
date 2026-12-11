"""Shapes, identifiability and behaviour of the shared-W hyperbolic TAR."""
import copy
import torch

from model.str_hyper_tar import ETARScale, HyperTARScale, MultiScaleHyperTAR


def test_scale_shapes_h():
    torch.manual_seed(0)
    s = HyperTARScale(16, 2).double()
    a = torch.randn(2, 2, 8, 8, 8, dtype=torch.float64)
    b = torch.randn(2, 2, 8, 8, 8, dtype=torch.float64)
    T, info = s(a, b)
    assert T.shape == (2, 2, 9, 8, 8) and info["a"].shape == (2, 2, 8, 8)


def test_scale_shapes_e():
    torch.manual_seed(1)
    s = ETARScale(16, 2).double()
    a = torch.randn(2, 2, 8, 8, 8, dtype=torch.float64)
    out, info = s(a, b := torch.randn_like(a))
    assert out.shape == a.shape


def test_gate_in_range():
    torch.manual_seed(2)
    s = HyperTARScale(16, 2).double()
    a = torch.randn(2, 2, 8, 4, 4, dtype=torch.float64)
    T, info = s(a, a.clone())
    g = info["g"]
    assert g.min() > 0.99 and g.max() < 2.01


def test_identity_when_a_equals_b():
    torch.manual_seed(3)
    s = HyperTARScale(16, 2).double()
    a = torch.randn(2, 2, 8, 4, 4, dtype=torch.float64)
    T, info = s(a, a)
    assert torch.allclose(info["a"], torch.zeros_like(info["a"]), atol=1e-6)


def test_multi_scale_shapes():
    torch.manual_seed(4)
    tar = MultiScaleHyperTAR((16, 16, 16, 16), dim=16, variant="h", mode="rep", groups=2).double()
    xs = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    out = tar(xs, xs)
    assert [tuple(o.shape) for o in out] == [(2, 16, 32, 32), (2, 16, 16, 16),
                                             (2, 16, 8, 8), (2, 16, 4, 4)]
