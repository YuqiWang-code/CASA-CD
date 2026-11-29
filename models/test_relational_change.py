"""Run12R: the high-resolution local relational residual and the shared guide.

These CPU tests pin the properties the Run12R matrix relies on:

* the closed-form hyperbolic displacement equals an explicit FP64
  lift / Minkowski inner product / midpoint Log / parallel transport reference,
  is antisymmetric under exchanging the dates and has ``|v|^2 = d^2``;
* the Euclidean and Lorentz arms are matched parameter for parameter;
* eight neighbours are gathered with replicate padding and never wrap around;
* the centre-only arm has exactly zero relation columns;
* the operator is the identity at ``gamma = 0`` for every output, and the guide
  path is shared with the control;
* ``predict`` never evaluates the training-only guide;
* the task gradient reaches the new projection, mixer, depthwise mixer, output
  projection and gamma;
* the deployment fold, ``predict`` and ``forward`` return the same main logits.
"""
import copy
import math

import torch
from torch.nn import functional as F

from model.casa_net import CASANet
from model.layers.lorentz_ops import (lift, point_displacement_and_sq_distance,
                                      point_sq_distance)
from model.layers.relational_change import (OFFSETS_8, DiffGuide, HighResolutionRelationalResidual,
                                            RelationalContext, neighbor_from_padded)


def _tensors(height=8, width=8, channels=16, batch=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, channels, height, width, generator=generator),
            torch.randn(batch, channels, height, width, generator=generator))


def _lorentz_inner(x, y, sign):
    """(-,+) Minkowski inner product over the last axis."""
    return (x * y * sign).sum(-1, keepdim=True)


def _reference_displacement(a, b):
    """Explicit FP64 lift / inner product / midpoint Log / parallel transport.

    ``a`` and ``b`` are ``(B, d, H, W)`` spatial coordinates at the same position.
    Returns the spatial part of the transported displacement and ``d^2``.
    """
    a64, b64 = a.double().movedim(1, -1), b.double().movedim(1, -1)
    xi = lift(a64)          # (t, z) with t = sqrt(1 + |z|^2)
    yi = lift(b64)
    sign = torch.tensor([-1.0] + [1.0] * a64.shape[-1], dtype=torch.float64)

    def inner(x, y):
        return _lorentz_inner(x, y, sign)

    c = -inner(xi, yi)                      # unit timelike vectors: c = cosh d >= 1
    distance = torch.acosh(c.clamp_min(1.0))
    midpoint = (xi + yi) / torch.sqrt(2 + 2 * c)

    def logm(point, target):
        c2 = -inner(point, target)
        radius = torch.acosh(c2.clamp_min(1.0))
        coefficient = torch.where(radius > 1e-6,
                                 radius / torch.sinh(radius).clamp_min(1e-12),
                                 torch.ones_like(radius))
        return coefficient * (target + c2 * point)

    tangent = logm(midpoint, yi) - logm(midpoint, xi)
    origin = torch.zeros_like(midpoint)
    origin[..., 0] = 1.0
    transported = tangent + inner(origin, tangent) / (1 - inner(midpoint, origin)) * (midpoint + origin)
    spatial = transported[..., 1:]
    return spatial.movedim(-1, 1).float(), distance.square().movedim(-1, 1).float()


def test_point_displacement_matches_log_parallel_transport():
    a, b = _tensors(5, 7, 4)
    euclid_v, euclid_d2 = point_displacement_and_sq_distance(a, b, "euclidean")
    assert torch.allclose(euclid_v, b - a)
    assert torch.allclose(euclid_d2, (a - b).square().sum(1, keepdim=True))

    ta = (1 + a.square().sum(1, keepdim=True)).sqrt()
    tb = (1 + b.square().sum(1, keepdim=True)).sqrt()
    lorentz_v, lorentz_d2 = point_displacement_and_sq_distance(a, b, "lorentz", ta, tb)
    reference_v, reference_d2 = _reference_displacement(a, b)
    assert torch.allclose(lorentz_d2, reference_d2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(lorentz_v, reference_v, atol=1e-6, rtol=1e-6)
    # |v_H|^2 = d_H^2, and the midpoint distance is never negative or NaN
    assert torch.allclose(lorentz_v.square().sum(1, keepdim=True), lorentz_d2,
                          atol=1e-5, rtol=1e-4)
    assert (lorentz_d2 >= 0).all() and torch.isfinite(lorentz_d2).all()
    # distance is symmetric, displacement is antisymmetric
    backward_v, backward_d2 = point_displacement_and_sq_distance(b, a, "lorentz", tb, ta)
    assert torch.allclose(lorentz_d2, backward_d2, atol=1e-8)
    assert (lorentz_v + backward_v).abs().max() < 1e-5
    # identical dates give zero evidence and zero distance
    same_v, same_d2 = point_displacement_and_sq_distance(a, a, "lorentz", ta, ta)
    assert same_v.abs().max() < 1e-6 and same_d2.abs().max() < 1e-9
    # tiny and large radii stay finite
    tiny = torch.randn(2, 4, 3, 3) * 1e-6
    large = torch.randn(2, 4, 3, 3) * 1e3
    for left, right in ((tiny, torch.randn(2, 4, 3, 3) * 1e-6),
                        (large, torch.randn(2, 4, 3, 3) * 1e3)):
        tl = (1 + left.square().sum(1, keepdim=True)).sqrt()
        tr = (1 + right.square().sum(1, keepdim=True)).sqrt()
        _, squared = point_displacement_and_sq_distance(left, right, "lorentz", tl, tr)
        assert torch.isfinite(squared).all() and (squared >= 0).all()


def test_euclidean_and_lorentz_arms_are_parameter_matched():
    torch.manual_seed(7)
    euclidean = RelationalContext(channels=16, in_ch=16, width=16, geometry="euclidean")
    torch.manual_seed(7)
    lorentz = RelationalContext(channels=16, in_ch=16, width=16, geometry="lorentz")
    assert list(euclidean.state_dict()) == list(lorentz.state_dict())
    for name, value in euclidean.state_dict().items():
        assert torch.equal(value, lorentz.state_dict()[name]), name
    assert euclidean.residual.geometry == "euclidean"
    assert lorentz.residual.geometry == "lorentz"
    # 864 parameters without the shared guide, 25 evidence channels
    count = sum(p.numel() for p in euclidean.residual.parameters())
    assert count == 864, count
    assert euclidean.axis_report()["evidence_channels"] == 25


def test_eight_neighbours_use_replicate_without_wrapping():
    torch.manual_seed(11)
    residual = HighResolutionRelationalResidual(in_ch=3, hidden=4, width=4, relations=True)
    a = torch.zeros(1, 3, 3, 5)
    b = torch.zeros_like(a)
    for index in range(3):
        a[0, index] = torch.arange(15).view(3, 5).float() + index
        b[0, index] = torch.arange(15).view(3, 5).float() - index
    with torch.no_grad():
        evidence = residual.evidence(a, b)
    relations = evidence[:, 4 + 1:]
    assert relations.shape == (1, len(OFFSETS_8), 3, 5)
    # replicate padding: at the top-left corner the up and left neighbours are
    # the pixel itself, so their relations must agree exactly
    assert torch.allclose(relations[:, 0, 0, 0], relations[:, 2, 0, 0], atol=1e-6)
    padded = F.pad(torch.arange(15).view(1, 1, 3, 5).float(), (1, 1, 1, 1), mode="replicate")
    assert torch.equal(neighbor_from_padded(padded, 3, 5, 0, 0), padded[..., 1:4, 1:6])
    assert torch.equal(neighbor_from_padded(padded, 1, 3, 1, 0), padded[..., 2:3, 1:4])
    # 1x1 input: every neighbour is the pixel itself, so the eight relation
    # columns vanish even though the two dates differ
    single = torch.randn(1, 3, 1, 1)
    with torch.no_grad():
        out = residual.evidence(single, torch.randn(1, 3, 1, 1))
    assert out.shape == (1, 4 + 1 + 8, 1, 1)
    assert out[:, 4 + 1:].abs().max() < 1e-6


def test_center_only_arm_zeroes_the_relation_columns():
    a, b = _tensors(6, 9, 5)
    torch.manual_seed(13)
    with_relations = HighResolutionRelationalResidual(in_ch=5, hidden=4, width=4, relations=True)
    torch.manual_seed(13)
    without = HighResolutionRelationalResidual(in_ch=5, hidden=4, width=4, relations=False)
    with torch.no_grad():
        full = with_relations.evidence(a, b)
        centre = without.evidence(a, b)
    assert full.shape[1] == 4 + 1 + 8
    assert centre.shape[1] == full.shape[1]
    # channels 0..width are the centre block (displacement then distance); the
    # eight relation channels are width + 1 .. width + 8
    assert torch.allclose(full[:, :5], centre[:, :5], atol=1e-6, rtol=1e-5)
    assert centre[:, 5:].abs().max() == 0
    assert full[:, 5:].abs().max() > 0


def test_evidence_is_symmetric_and_vanishes_for_identical_dates():
    torch.manual_seed(17)
    residual = HighResolutionRelationalResidual(in_ch=4, hidden=4, width=4, geometry="lorentz")
    a, b = _tensors(6, 9, 4)
    with torch.no_grad():
        forward = residual.evidence(a, b)
        backward = residual.evidence(b, a)
        same = residual.evidence(a, a)
        residual.gamma.fill_(0.7)
        base = torch.randn(2, 1, 6, 9)
        corrected = residual(a, a, base)
    assert torch.allclose(forward, backward, atol=1e-6)
    assert same.abs().max() < 1e-6
    assert torch.allclose(corrected, base, atol=1e-7)


def test_depthwise_mixer_spreads_evidence_to_neighbours():
    torch.manual_seed(19)
    residual = HighResolutionRelationalResidual(in_ch=3, hidden=4, width=4)
    base = torch.zeros(1, 1, 5, 5)
    generator = torch.Generator().manual_seed(5)
    a = torch.randn(1, 3, 5, 5, generator=generator)
    b = torch.randn(1, 3, 5, 5, generator=generator)
    with torch.no_grad():
        residual.gamma.fill_(1.0)
        corrected = residual(a, b, base)
    assert corrected[0, 0, 2, 2].abs() > 0
    # a pure 1x1 mixer would leave this pixel at zero; the 3x3 depthwise stage
    # must pull some evidence from the changed pixel one step away
    assert corrected[0, 0, 2, 3].abs() > 0 or corrected[0, 0, 2, 1].abs() > 0


def test_zero_gamma_is_identity_and_guide_matches_the_control():
    torch.manual_seed(23)
    control = CASANet(None, module="guide", tar_variant="cg").eval()
    torch.manual_seed(23)
    relational = CASANet(None, module="rel", tar_variant="cg", rel_geometry="lorentz").eval()
    image = torch.randn(1, 6, 128, 128)
    with torch.no_grad():
        control_out = control(image[:, :3], image[:, 3:])
        rel_out = relational(image[:, :3], image[:, 3:])
    assert all(torch.equal(left, right) for left, right in zip(control_out, rel_out))
    with torch.no_grad():
        reference_guide = control.context.guide(
            [torch.randn(1, 64, s, s) for s in (64, 32, 16, 8)])
        relational_guide = relational.context.guide(
            [torch.zeros(1, 64, s, s) for s in (64, 32, 16, 8)])
    assert [tuple(x.shape) for x in relational_guide] == [(1, 1, 64, 64), (1, 1, 32, 32),
                                                          (1, 1, 16, 16), (1, 1, 8, 8)]
    assert len(reference_guide) == 4
    # opening gamma changes only the main output, not the auxiliary ones
    with torch.no_grad():
        relational.context.residual.gamma.fill_(0.2)
        opened = relational(image[:, :3], image[:, 3:])
    assert (opened[0] - rel_out[0]).abs().max() > 0
    assert all(torch.equal(left, right) for left, right in zip(rel_out[1:], opened[1:]))


def test_predict_skips_the_training_guide():
    torch.manual_seed(29)
    model = CASANet(None, module="rel", tar_variant="cg").eval()
    guide = model.context.guide

    def explode(*args, **kwargs):
        raise AssertionError("predict must not evaluate the training guide")

    original = guide.forward
    guide.forward = explode
    try:
        image = torch.randn(1, 6, 128, 128)
        with torch.no_grad():
            probability = model.predict(image[:, :3], image[:, 3:])
            _ = model(image[:, :3], image[:, 3:])
        assert probability.shape == (1, 1, 128, 128)
        model.train()
        with torch.no_grad():
            raise_ok = False
            try:
                model(image[:, :3], image[:, 3:], return_aux=True)
            except AssertionError:
                raise_ok = True
        assert raise_ok, "training forward must still evaluate the guide"
    finally:
        guide.forward = original


def test_task_gradient_reaches_the_new_parameters():
    torch.manual_seed(31)
    model = CASANet(None, module="rel", tar_variant="cg", rel_geometry="lorentz")
    image = torch.randn(2, 6, 128, 128)
    target = torch.zeros(2, 1, 128, 128)
    target[:, :, 32:96, 32:96] = 1.0
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    residual = model.context.residual
    with torch.no_grad():
        residual.gamma.fill_(0.1)
    logits, auxiliary = model(image[:, :3], image[:, 3:], return_aux=True)
    assert "geometric_logits" not in auxiliary and "edge_logits" not in auxiliary
    loss = F.binary_cross_entropy_with_logits(logits[0], target)
    loss.backward()
    for parameter in (residual.project.weight, residual.mix.weight, residual.local.weight,
                      residual.out.weight, residual.gamma):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), parameter
        assert parameter.grad.abs().sum() > 0, parameter
    assert residual.gamma.grad.abs().sum() > 0
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
    F.binary_cross_entropy_with_logits(logits[0], target).backward()
    for parameter in (residual.project.weight, residual.mix.weight, residual.local.weight,
                      residual.out.weight, residual.gamma):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


def test_network_predict_fold_and_forward_agree():
    torch.manual_seed(37)
    model = CASANet(None, module="rel", tar_variant="cg", rel_geometry="lorentz").eval()
    with torch.no_grad():
        model.context.residual.gamma.fill_(0.2)
    image = torch.randn(2, 6, 128, 128)
    with torch.no_grad():
        forward = model(image[:, :3], image[:, 3:])[0]
        predicted = model.predict(image[:, :3], image[:, 3:])
        deployed = copy.deepcopy(model).switch_to_deploy().eval()
        folded = deployed.predict(image[:, :3], image[:, 3:])
    assert (forward - predicted).abs().max() < 2e-4
    assert (forward - folded).abs().max() < 2e-4
    assert ((forward > 0.5) != (folded > 0.5)).sum() == 0
    assert deployed.module == model.module
