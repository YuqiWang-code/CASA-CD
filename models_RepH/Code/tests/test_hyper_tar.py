"""Shapes and behaviour of the shared-W H-TAR/E-TAR v2."""
import torch

from model.layers.lgr_geometry import lift_grouped
from model.str_hyper_tar import HyperTARScale, MultiScaleHyperTAR


def test_scale_shapes_h():
    torch.manual_seed(0)
    s = HyperTARScale(16, 16, 2).double()
    a = torch.randn(2, 16, 8, 8, dtype=torch.float64)
    b = torch.randn(2, 16, 8, 8, dtype=torch.float64)
    Y = s(a, b)
    assert Y.shape == (2, 2, 9, 8, 8)


def test_scale_shapes_e():
    torch.manual_seed(1)
    s = HyperTARScale(16, 16, 2, euclid=True).double()
    a = torch.randn(2, 16, 8, 8, dtype=torch.float64)
    Y = s(a, a + 0.5)
    assert Y.shape == (2, 2, 8, 8, 8)


def test_gate_in_range():
    torch.manual_seed(2)
    s = HyperTARScale(16, 16, 2).double()
    a = torch.randn(2, 16, 4, 4, dtype=torch.float64)
    za = s.proj(a).reshape(2, 2, 8, 4, 4)
    XA = lift_grouped(za)
    M = XA
    v = torch.zeros_like(XA[:, :, 1:])
    g = s.gate(M[:, :, 1:], v.norm(dim=2))
    assert float(g.min()) >= 1.0 and float(g.max()) <= 2.0001


def test_multi_scale_shapes():
    torch.manual_seed(4)
    tar = MultiScaleHyperTAR((16, 16, 16, 16), dim=16, groups=2, family="h", kind="rep").double()
    xs = [torch.randn(2, 16, s, s, dtype=torch.float64) for s in (32, 16, 8, 4)]
    out = tar(xs, xs)
    assert [tuple(o.shape) for o in out] == [(2, 16, 32, 32), (2, 16, 16, 16),
                                             (2, 16, 8, 8), (2, 16, 4, 4)]
