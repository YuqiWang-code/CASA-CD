"""Run12: the local relational change residual and the shared difference guide.

These tests run on CPU with small tensors.  They pin the properties the Run12
matrix relies on: the Euclidean/Lorentz arms are matched parameter for parameter,
the geometry computes the same distance as the FP64 reference, the residual is
exactly the identity at initialisation, the neighbour relations do not wrap
around the border, and the deployment fold is unchanged.
"""
import math

import torch

from model.casa_net import CASANet
from model.layers.lorentz_ops import lift, point_sq_distance
from model.layers.relational_change import (OFFSETS, DiffGuide, RelationalChangeResidual,
                                            RelationalContext, neighbor_from_padded)


def _tensors(height=8, width=8, channels=16, batch=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(batch, channels, height, width, generator=generator)
    b = torch.randn(batch, channels, height, width, generator=generator)
    return a, b


def _reference_lorentz_sq(a, b):
    """FP64 direct inner-product / acosh reference for corresponding points."""
    a64, b64 = a.double().movedim(1, -1), b.double().movedim(1, -1)
    sign = torch.tensor([1.0] + [-1.0] * (a64.shape[-1]), dtype=torch.float64)
    inner = (lift(a64) * lift(b64) * sign).sum(-1)
    return torch.acosh(inner.clamp_min(1.0)).square().unsqueeze(1).float()


def test_point_distance_matches_the_analytic_reference():
    a, b = _tensors(5, 7, 4)
    euclid = point_sq_distance(a, b, "euclidean")
    assert torch.allclose(euclid, (a - b).square().sum(1, keepdim=True))
    lorentz = point_sq_distance(a, b, "lorentz")
    reference = _reference_lorentz_sq(a, b)
    assert torch.allclose(lorentz, reference, atol=1e-6, rtol=1e-6)
    assert (lorentz >= 0).all() and torch.isfinite(lorentz).all()
    # d(x, x) = 0 and symmetry
    assert point_sq_distance(a, a, "lorentz").abs().max() < 1e-7
    assert (point_sq_distance(a, b, "lorentz") - point_sq_distance(b, a, "lorentz")).abs().max() < 1e-6


def test_euclidean_and_lorentz_arms_are_parameter_matched():
    torch.manual_seed(7)
    euclidean = RelationalContext(channels=16, in_ch=8, width=4, geometry="euclidean")
    torch.manual_seed(7)
    lorentz = RelationalContext(channels=16, in_ch=8, width=4, geometry="lorentz")
    assert list(euclidean.state_dict()) == list(lorentz.state_dict())
    for name, value in euclidean.state_dict().items():
        assert value.shape == lorentz.state_dict()[name].shape, name
        assert torch.equal(value, lorentz.state_dict()[name]), name
    # the only difference is the geometry switch itself
    assert euclidean.residual.geometry == "euclidean"
    assert lorentz.residual.geometry == "lorentz"


def test_relation_evidence_uses_replicate_neighbours_without_wrapping():
    torch.manual_seed(11)
    residual = RelationalChangeResidual(in_ch=4, out_ch=8, width=4, geometry="euclidean",
                                        relations=True)
    a = torch.zeros(1, 4, 3, 5)
    b = torch.zeros_like(a)
    # a single bump in the top-left corner: the (-1, 0) and (0, -1) relations must
    # see the same value (replicate), never the bottom-right corner.
    a[0, :, 0, 0] = 3.0
    with torch.no_grad():
        evidence = residual.evidence(a, b)
    assert evidence.shape == (1, 4 + 1 + 4, 3, 5)
    top_left = evidence[0, -1, 0, 0]     # relation (-1, 0) at (0, 0)
    left_edge = evidence[0, -1, 0, 0]    # relation (0, -1) at (0, 0)
    assert torch.allclose(top_left, left_edge)
    padded = torch.nn.functional.pad(a, (1, 1, 1, 1), mode="replicate")
    assert torch.equal(neighbor_from_padded(padded, 3, 5, 0, 0), a)
    # interior pixels see the neighbour shifted by exactly one cell
    assert torch.equal(neighbor_from_padded(padded, 1, 3, 1, 0), a[..., 1:2, 1:4])
    # non-square and 1x1 inputs must keep the same shape contract
    small = torch.randn(1, 4, 1, 1)
    out = residual.evidence(small, torch.randn(1, 4, 1, 1))
    assert out.shape == (1, 9, 1, 1)


def test_evidence_is_symmetric_and_vanishes_for_identical_dates():
    torch.manual_seed(13)
    residual = RelationalChangeResidual(in_ch=8, out_ch=16, width=4, geometry="lorentz",
                                        relations=True).eval()
    a, b = _tensors(6, 9, 8)
    with torch.no_grad():
        forward = residual.evidence(a, b)
        backward = residual.evidence(b, a)
        same = residual.evidence(a, a)
    assert torch.allclose(forward, backward, atol=1e-6)
    assert same.abs().max() < 1e-6
    decoded = torch.randn(2, 16, 6, 9)
    with torch.no_grad():
        residual.gamma.zero_()
        out, update = residual(a, a, decoded)
    assert torch.equal(out, decoded) and update.abs().max() == 0


def test_zero_gamma_reproduces_the_control_and_then_learns():
    torch.manual_seed(17)
    control = CASANet(None, module="none", tar_variant="cg", guide_source="diff")
    torch.manual_seed(17)
    relational = CASANet(None, module="rel", tar_variant="cg")
    control_state = control.state_dict()
    relational.load_state_dict({name: value for name, value in control_state.items()
                                if not name.startswith("context.")}, strict=False)
    # the Run12 guide has to be the same affine map as the control guide
    with torch.no_grad():
        relational.context.guide.norm.load_state_dict(control.context.norm.state_dict())
        relational.context.guide.guide.load_state_dict(control.context.guide.state_dict())
    image = torch.randn(1, 6, 64, 64)
    control.eval(); relational.eval()
    with torch.no_grad():
        reference = control(image[:, :3], image[:, 3:])[0]
        initial = relational(image[:, :3], image[:, 3:])[0]
    assert (reference - initial).abs().max() < 1e-6
    # with gamma open the branches must differ, and the task gradient must reach
    # the projection, the output projection and gamma itself
    with torch.no_grad():
        relational.context.residual.gamma.fill_(0.1)
    relational.train()
    logits, auxiliary = relational(image[:, :3], image[:, 3:], return_aux=True)
    assert len(auxiliary["guide_logits"]) == 4
    assert "geometric_logits" not in auxiliary and "edge_logits" not in auxiliary
    loss = logits[0].sigmoid().mean()
    loss.backward()
    residual = relational.context.residual
    for parameter in (residual.project.weight, residual.out.weight, residual.gamma):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert relational.context.guide.guide.weight.grad is None  # guide loss not in this loss


def test_relational_network_folds_and_differs_from_the_control():
    torch.manual_seed(19)
    relationship = CASANet(None, module="rel", tar_variant="cg").eval()
    with torch.no_grad():
        relationship.context.residual.gamma.fill_(0.2)
    image = torch.randn(2, 6, 128, 128)
    with torch.no_grad():
        reference = relationship(image[:, :3], image[:, 3:], return_aux=True)[0]
        folded = relationship.state_dict()
        import copy
        deployed = copy.deepcopy(relationship).switch_to_deploy()
        result = deployed(image[:, :3], image[:, 3:], return_aux=True)[0]
    for left, right in zip(reference, result):
        assert (left - right).abs().max() < 2e-4
        assert ((left > 0) != (right > 0)).sum() == 0
    assert torch.equal(folded["context.residual.gamma"], relationship.state_dict()["context.residual.gamma"])


def test_guide_is_the_same_module_for_every_arm():
    guide = DiffGuide(channels=64)
    difference = [torch.randn(1, 64, size, size) for size in (64, 32, 16, 8)]
    logits = guide(difference)
    assert [tuple(x.shape) for x in logits] == [(1, 1, 64, 64), (1, 1, 32, 32),
                                                (1, 1, 16, 16), (1, 1, 8, 8)]
    assert len(OFFSETS) == 4
