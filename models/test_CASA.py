"""Unit tests for CASA-DualStream Run5.

Run from the repository root with:

    python models/test_CASA.py
"""
import copy
import json
import math
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import str_dcr
from model.casa_net import ARMS, CASANet
from model.dual_tar import (
    MCCDDecompositionStage,
    MultiScaleDualTAR,
    PlainDualDecompositionStage,
    RMSNorm,
    energy_radii,
    mccd_terms,
)
from model.layers.hyperbolic_attention import (
    HyperbolicJointAttention,
    HyperbolicPairedAttention,
    geodesic_content_score,
    lorentz_distance,
    lorentz_lift,
)
from model.metric_tool import ConfuseMatrixMeter
from operating_point import ThresholdCounts
from train_CASA import (
    BASE_LR,
    DEEP_SUPERVISION_WEIGHTS,
    ENCODER_LR_MULT,
    DATA_PROTOCOL,
    ModelEMA,
    binary_segmentation_loss,
    attention_decay_names,
    build_module_config,
    empty_augmentation_counts,
    guide_loss,
    is_better_candidate,
    learning_rate,
    loss_function,
    make_optimizer,
    read_checkpoint_elapsed,
    restore_resume_augmentation_counts,
    restore_track_bests,
    resolve_dataset_name,
    restore_augmentation_counts,
    serialize_augmentation_counts,
    training_losses,
    update_track_best,
    update_learning_rate,
    verify_deployment,
    write_augmentation_report,
)


def _reference_group_norm(stage, difference, r_d, r_p):
    half = stage.half
    eps = stage.norm_d.eps
    gain = stage.norm_d.weight.view(1, -1, 1, 1)
    signed = difference[:, :half]
    magnitude = difference[:, half:]
    signed_scale = torch.rsqrt(
        signed.pow(2).mean(dim=1, keepdim=True) + eps)
    magnitude_scale = torch.rsqrt(
        magnitude.pow(2).mean(dim=1, keepdim=True) + eps)
    return torch.cat((
        signed * signed_scale * gain[:, :half] * r_d,
        magnitude * magnitude_scale * gain[:, half:] * r_p,
    ), dim=1)


def test_rms_norm_and_mccd_formula():
    torch.manual_seed(0)
    norm = RMSNorm(4)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    x = torch.randn(2, 4, 3, 3)
    expected = (x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + norm.eps)
                * norm.weight.view(1, -1, 1, 1))
    assert torch.allclose(norm(x), expected, atol=1e-6)
    assert torch.allclose(norm(-x), -norm(x), atol=1e-6)

    a = torch.tensor([[[[2.0, -1.0], [0.5, 3.0]],
                       [[1.0, 0.0], [2.0, -2.0]]]])
    b = torch.tensor([[[[0.0, 1.0], [-0.5, 1.0]],
                       [[2.0, 0.0], [-1.0, 2.0]]]])
    m, d, p, c, r = mccd_terms(a, b)
    assert torch.allclose(m, 0.5 * (a + b))
    assert torch.allclose(d, a - b)
    assert torch.allclose(p, a.abs() - b.abs())
    assert torch.allclose(c, torch.sign(m) * F.relu(m.abs() - 0.5 * d.abs()))
    assert torch.allclose(r, m - c)
    assert torch.allclose(c + r, m)
    swap_m, swap_d, swap_p, swap_c, swap_r = mccd_terms(b, a)
    assert torch.allclose(swap_m, m)
    assert torch.allclose(swap_d, -d)
    assert torch.allclose(swap_p, -p)
    assert torch.allclose(swap_c, c)
    assert torch.allclose(swap_r, r)

    r_d, r_p, radius = energy_radii(a, b)
    channels = a.shape[1]
    denom = ((a.pow(2).sum(dim=1, keepdim=True)
              + b.pow(2).sum(dim=1, keepdim=True)) / channels + 1e-6)
    d_norm = torch.linalg.vector_norm(d, dim=1, keepdim=True)
    p_norm = torch.linalg.vector_norm(p, dim=1, keepdim=True)
    factor = math.sqrt(2.0 / channels)
    expected_rd = factor * d_norm * torch.rsqrt(denom)
    expected_rp = factor * p_norm * torch.rsqrt(denom)
    expected_radius = torch.sqrt(
        (d_norm.square() + p_norm.square()) / (channels * denom))
    assert torch.allclose(r_d, expected_rd, atol=1e-6)
    assert torch.allclose(r_p, expected_rp, atol=1e-6)
    assert torch.allclose(radius, expected_radius, atol=1e-6)
    assert torch.allclose(radius.square(), 0.5 * (r_d.square() + r_p.square()),
                          atol=1e-6)

    # Zero input must keep the radii and their gradients finite.
    zero_a = torch.zeros(1, 3, 2, 2, requires_grad=True)
    zero_b = torch.zeros(1, 3, 2, 2, requires_grad=True)
    zr_d, zr_p, zr = energy_radii(zero_a, zero_b)
    assert torch.isfinite(zr_d).all() and torch.isfinite(zr_p).all()
    assert torch.isfinite(zr).all()
    (zr_d.sum() + zr_p.sum() + zr.sum()).backward()
    assert torch.isfinite(zero_a.grad).all() and torch.isfinite(zero_b.grad).all()

    stage = MCCDDecompositionStage(in_channels=2, dim=8)
    content = torch.cat((stage.proj_c(c), stage.proj_r(r)), dim=1)
    difference = torch.cat((stage.proj_d(d), stage.proj_p(p)), dim=1)
    expected_m = stage.norm_m(content)
    expected_d = _reference_group_norm(stage, difference, r_d, r_p)
    actual_m, actual_d, actual_rd, actual_rp, actual_r = stage.forward_detail(a, b)
    assert torch.allclose(actual_m, expected_m, atol=1e-6)
    assert torch.allclose(actual_d, expected_d, atol=1e-6)
    assert torch.allclose(actual_rd, r_d, atol=1e-6)
    assert torch.allclose(actual_rp, r_p, atol=1e-6)
    assert torch.allclose(actual_r, radius, atol=1e-6)
    control_m, control_d, _, _, _ = stage.plain_control_detail(a, b)
    assert not torch.allclose(actual_m, control_m)
    assert not torch.allclose(actual_d, control_d)


def test_dual_tar_modes():
    torch.manual_seed(1)
    channels, sizes = (24, 32, 96, 320), (64, 32, 16, 8)
    pre = [torch.randn(2, c, s, s) for c, s in zip(channels, sizes)]
    post = [torch.randn(2, c, s, s) for c, s in zip(channels, sizes)]
    for use_mccd in (True, False):
        module = MultiScaleDualTAR((24, 32, 96, 320), dim=64, use_mccd=use_mccd)
        assert sum(p.numel() for p in module.parameters()) == 62_851
        assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in module.modules())
        gates = torch.sigmoid(module.prop_gate_logits)
        assert torch.allclose(gates, torch.tensor([0.25, 0.45, 0.80]), atol=1e-6)
        check = torch.randn(1, 64, 5, 5)
        for conv in module.align_convs:
            assert conv.groups == 64 and conv.kernel_size == (3, 3)
            assert torch.allclose(conv(check), check, atol=1e-6)
        for index, stage in enumerate(module.stages):
            want_mccd = use_mccd and index in (1, 2)
            assert isinstance(stage, MCCDDecompositionStage) == want_mccd
            if not want_mccd:
                assert isinstance(stage, PlainDualDecompositionStage)
                assert stage.use_energy == (use_mccd and index == 3)

        m_a, d_a, radii_a = module(pre, post)
        m_b, d_b, radii_b = module(post, pre)
        assert len(m_a) == len(d_a) == len(radii_a) == 4
        assert all(m.shape == (2, 64, s, s) for m, s in zip(m_a, sizes))
        assert all(d.shape == (2, 64, s, s) for d, s in zip(d_a, sizes))
        assert all(r.shape == (2, 1, s, s) for r, s in zip(radii_a, sizes))
        assert all(torch.allclose(x, y, atol=1e-5, rtol=1e-5)
                   for x, y in zip(m_a, m_b))
        assert all(torch.allclose(x, -y, atol=1e-5, rtol=1e-5)
                   for x, y in zip(d_a, d_b))
        assert all(torch.allclose(x, y, atol=1e-5, rtol=1e-5)
                   for x, y in zip(radii_a, radii_b))
        if use_mccd:
            assert all(torch.count_nonzero(r) > 0 for r in radii_a[1:])
            assert all(torch.allclose(r, torch.ones_like(r))
                       for r in radii_a[:1])
        else:
            assert all(torch.allclose(r, torch.ones_like(r)) for r in radii_a)

        module.zero_grad(set_to_none=True)
        loss = sum(x.pow(2).mean() + y.pow(2).mean() + r.mean()
                   for x, y, r in zip(m_a, d_a, radii_a))
        loss.backward()
        for stage in module.stages:
            if isinstance(stage, MCCDDecompositionStage):
                layers = (stage.proj_c, stage.proj_r, stage.proj_d, stage.proj_p,
                          stage.norm_m, stage.norm_d)
            else:
                layers = (stage.proj_m, stage.proj_d, stage.norm_m, stage.norm_d)
            for layer in layers:
                grad = layer.weight.grad
                assert grad is not None and torch.isfinite(grad).all()
                assert grad.abs().sum() > 0
        for name in ("prop_gate_logits",):
            grad = getattr(module, name).grad
            assert grad is not None and torch.isfinite(grad).all()
            assert grad.abs().sum() > 0
        for group in (module.prop_norms, module.align_convs):
            for layer in group:
                grad = layer.weight.grad
                assert grad is not None and torch.isfinite(grad).all()
                assert grad.abs().sum() > 0


def _attention_manual(attention, m_list, d_list, radii, index):
    m_hat = attention.norm_m[index](m_list[index])
    d_hat = attention.norm_d[index](d_list[index])
    batch, _, height, width = m_hat.shape
    scale = torch.exp(attention.proj_log_scale[index].float())
    radius = attention._radius_map(radii, index, batch, height, width, m_hat)
    u = attention.proj_m(m_hat.float()) * scale[0]
    v = attention.proj_d(d_hat.float()).abs() * scale[1] * radius
    q = lorentz_lift(u.flatten(2).transpose(1, 2))
    x = lorentz_lift(v.flatten(2).transpose(1, 2))
    raw_anchors = attention.anchors[index].float()
    directions = raw_anchors / raw_anchors.norm(
        dim=-1, keepdim=True).clamp_min(1e-8)
    anchors = lorentz_lift(
        directions * torch.exp(attention.anchor_log_radius[index].float()))
    keys, positive, negative = anchors[:, 0], anchors[:, 1], anchors[:, 2]

    def distance(a, b):
        return (a[..., :1] * b[:, 0].view(1, 1, -1)
                - torch.einsum("bnd,gd->bng", a[..., 1:], b[:, 1:]))

    logits = -geodesic_content_score(distance(q, keys)) / attention.temperature
    alpha = torch.softmax(logits, dim=-1)
    xp_plus = distance(x, positive)
    xp_minus = distance(x, negative)
    contrast = (xp_minus - xp_plus) / (xp_minus + xp_plus).clamp_min(1e-6)
    value = (torch.exp(attention.evidence_log_scale[index].float()) * contrast
             + attention.evidence_bias[index].float())
    control = (alpha * value).sum(dim=-1)
    total = (alpha * value.abs()).sum(dim=-1)
    radius_flat = radius.reshape(batch, 1, height * width).transpose(1, 2)
    radius_flat = radius_flat.squeeze(-1)
    delta = 0.5 * radius_flat.square()
    coefficient = 2.0 * delta - 1.0
    final = (0.75 * control + 0.25 * coefficient * total).view(
        batch, 1, height, width)
    guide = (attention.guide(d_hat.abs())
             if attention.guide is not None else None)
    return final, guide


def test_hyperbolic_attention_geometry_and_function():
    torch.manual_seed(2)
    point = torch.randn(2, 5, 3)
    lifted = lorentz_lift(point)
    assert lifted.shape == (2, 5, 4)
    assert torch.allclose(
        lifted[..., 0], torch.sqrt(1.0 + point.pow(2).sum(dim=-1)))
    assert torch.allclose(lorentz_distance(lifted, lifted),
                          torch.ones(2, 5), atol=1e-5)
    other = lorentz_lift(torch.randn(2, 5, 3))
    assert torch.allclose(lorentz_distance(lifted, other),
                          lorentz_distance(other, lifted), atol=1e-5)
    assert (lorentz_distance(lifted, other) >= 1.0).all()

    near = torch.tensor([1.0, 1.0 + 1e-8, 1.0 + 1e-4],
                        dtype=torch.float32, requires_grad=True)
    score = geodesic_content_score(near)
    assert torch.isfinite(score).all()
    assert torch.allclose(score[0], torch.tensor(0.0), atol=1e-8)
    assert torch.allclose(score[1], near[1] - 1.0
                          - (near[1] - 1.0).square() / 6.0, atol=1e-12)
    score.sum().backward()
    assert torch.isfinite(near.grad).all()

    torch.manual_seed(3)
    attention = HyperbolicPairedAttention(collect_diag=True)
    assert sum(p.numel() for p in attention.parameters()) == 4_181
    assert attention.anchors.shape == (4, 8, 3, 16)
    assert 0.20 < float(attention.anchors.detach().std()) < 0.30
    assert torch.allclose(attention.anchor_log_radius, torch.zeros(4))
    assert torch.all(torch.exp(attention.anchor_log_radius) > 0)
    assert not hasattr(attention, "anchor_radius")
    assert torch.allclose(attention.proj_log_scale,
                          torch.full((4, 2), math.log(0.25)))
    assert torch.allclose(attention.evidence_log_scale,
                          torch.full((4,), math.log(2.0)))
    assert torch.allclose(attention.evidence_bias, torch.zeros(4))
    for index in range(4):
        raw = attention.anchors[index].float()
        directions = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        lifted_anchors = lorentz_lift(directions * 1.0)
        assert torch.allclose(lifted_anchors[..., 0],
                              torch.full((8, 3), math.sqrt(2.0)),
                              atol=1e-5)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in attention.modules())

    small = HyperbolicPairedAttention(
        channels=4, dim=2, groups=2, scales=4, collect_diag=True)
    m = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    d = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    radii = [torch.rand(2, 1, 2, 2) * 1.5 + 0.1 for _ in range(4)]
    evidence, auxiliary = small(
        m, d, radii, return_aux=True)
    assert len(evidence) == 4 and len(auxiliary["guide_logits"]) == 4
    assert len(auxiliary["evidence_logits"]) == 4
    assert all(e.shape == (2, 1, 2, 2) for e in evidence)
    assert all(g.shape == (2, 1, 2, 2) for g in auxiliary["guide_logits"])
    assert all(torch.isfinite(e).all() for e in evidence)
    for index in range(4):
        expected_e, expected_g = _attention_manual(small, m, d, radii, index)
        assert torch.allclose(evidence[index], expected_e, atol=1e-6)
        assert torch.allclose(auxiliary["guide_logits"][index],
                              expected_g, atol=1e-6)

    swapped, swapped_aux = small(
        m, [-item for item in d], radii, return_aux=True)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(evidence, swapped))
    diag = small.diagnostics()
    assert set(diag) == {"attention_entropy", "evidence_abs_mean", "anchors"}
    assert diag["anchors"] == small.anchors.numel()
    assert len(diag["attention_entropy"]) == 4
    assert all(math.isfinite(v) for v in diag["attention_entropy"])

    # Full-size gradient check: all attention parameters must receive gradient.
    torch.manual_seed(4)
    full = HyperbolicPairedAttention(collect_diag=False).train()
    sizes = (64, 32, 16, 8)
    m = [torch.randn(1, 64, s, s) for s in sizes]
    d = [torch.randn(1, 64, s, s) for s in sizes]
    full_radii = [torch.rand(1, 1, s, s) * 1.5 + 0.1 for s in sizes]
    target = torch.randint(0, 2, (1, 1, 64, 64)).float()
    evidence, auxiliary = full(m, d, full_radii, return_aux=True)
    loss = sum(e.pow(2).mean() * 4.0 for e in evidence)
    loss = loss + sum(F.binary_cross_entropy_with_logits(
        z, F.adaptive_avg_pool2d(target, z.shape[-2:]))
        for z in auxiliary["guide_logits"])
    loss.backward()
    for name, parameter in full.named_parameters():
        grad = parameter.grad
        assert grad is not None and torch.isfinite(grad).all(), name
        assert grad.abs().sum() > 0, name

    # The guide is training-only and removing it must not change evidence.
    full.zero_grad(set_to_none=True)
    full.eval()
    with torch.no_grad():
        reference, reference_aux = full(m, d, full_radii, return_aux=True)
        deploy = copy.deepcopy(full).eval().switch_to_deploy()
        assert sum(p.numel() for p in deploy.parameters()) == 4_116
        assert deploy.guide is None
        deployed, auxiliary_deploy = deploy(m, d, full_radii, return_aux=True)
        assert "guide_logits" not in auxiliary_deploy
        assert all(torch.equal(a, b) for a, b in zip(reference, deployed))
        assert deploy.switch_to_deploy() is deploy
        assert sum(p.numel() for p in deploy.parameters()) == 4_116


def _joint_attention_manual(attention, m_list, d_list, radii, index):
    m_hat = attention.norm_m[index](m_list[index])
    d_hat = attention.norm_d[index](d_list[index])
    batch, _, height, width = m_hat.shape
    scale = torch.exp(attention.proj_log_scale[index].float())
    radius = attention._radius_map(radii, index, batch, height, width, m_hat)
    u = attention.proj_m(m_hat.float()) * scale[0]
    v = attention.proj_d(d_hat.float()).abs() * scale[1] * radius
    q = lorentz_lift(u.flatten(2).transpose(1, 2))
    x = lorentz_lift(v.flatten(2).transpose(1, 2))
    if attention.tied_radius:
        keys = attention.content_keys[index].float()
        directions = attention.diff_directions[index].float()
        directions = directions / directions.norm(
            dim=-1, keepdim=True).clamp_min(1e-8)
        diff = directions * torch.exp(
            attention.diff_log_radius[index].float())[:, None, None]
        positive, negative = diff[:, 0], diff[:, 1]
    else:
        raw = attention.prototypes[index].float()
        keys, positive, negative = raw[:, 0], raw[:, 1], raw[:, 2]
    keys = lorentz_lift(keys)
    positive = lorentz_lift(positive)
    negative = lorentz_lift(negative)

    def dot(a, b):
        return (a[..., :1] * b[:, 0].view(1, 1, -1)
                - torch.einsum("bnd,gd->bng", a[..., 1:], b[:, 1:]))

    m_g = dot(q, keys).clamp_min(1.0)
    h_plus = dot(x, positive).clamp_min(1.0)
    h_minus = dot(x, negative).clamp_min(1.0)
    a_plus = 1.0 / (m_g * h_plus)
    a_minus = 1.0 / (m_g * h_minus)
    denominator = 1.0 + (a_plus + a_minus).sum(dim=-1)
    out = 4.0 * ((a_plus - a_minus).sum(dim=-1) / denominator)
    guide = (attention.guide(d_hat.abs())
             if attention.guide is not None else None)
    return out.view(batch, 1, height, width), guide


def test_run5_joint_attention_formula_and_arms():
    torch.manual_seed(5)
    tied = HyperbolicJointAttention(tied_radius=True, collect_diag=True)
    all_attention = HyperbolicJointAttention(
        tied_radius=False, collect_diag=True)
    assert sum(p.numel() for p in tied.parameters()) == 4_201
    assert sum(p.numel() for p in all_attention.parameters()) == 4_169
    assert tied.content_keys.shape == (4, 8, 16)
    assert tied.diff_directions.shape == (4, 8,2, 16)
    assert tied.diff_log_radius.shape == (4, 8)
    assert torch.allclose(tied.diff_log_radius, torch.zeros(4, 8))
    assert all_attention.prototypes.shape == (4, 8, 3, 16)
    assert not hasattr(tied, "prototypes")
    assert not hasattr(all_attention, "content_keys")
    assert not hasattr(all_attention, "diff_directions")
    assert not hasattr(all_attention, "diff_log_radius")
    for module in (tied, all_attention):
        assert torch.allclose(
            module.proj_log_scale,
            torch.full((4, 2), math.log(0.25)))
        assert not hasattr(module, "temperature")
        assert not hasattr(module, "evidence_log_scale")
        assert not hasattr(module, "evidence_bias")
        assert isinstance(module.guide, nn.Conv2d)

    # TIED and ALL consume identical RNG order, so equal seeds and init
    # variance produce identical prototypes before optimization.
    torch.manual_seed(23)
    tied_same = HyperbolicJointAttention(tied_radius=True)
    torch.manual_seed(23)
    all_same = HyperbolicJointAttention(tied_radius=False)
    assert torch.equal(tied_same.content_keys, all_same.prototypes[:, :, 0])
    normalized = all_same.prototypes / all_same.prototypes.norm(
        dim=-1, keepdim=True)
    assert torch.allclose(tied_same.diff_directions, normalized[:, :, 1:])

    small_kwargs = dict(channels=4, dim=2, groups=2, scales=4)
    torch.manual_seed(31)
    small_tied = HyperbolicJointAttention(
        tied_radius=True, collect_diag=True, **small_kwargs)
    torch.manual_seed(31)
    small_all = HyperbolicJointAttention(
        tied_radius=False, collect_diag=True, **small_kwargs)
    m = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    d = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    radii = [torch.rand(2, 1, 2, 2) * 1.5 + 0.1 for _ in range(4)]
    init_tied, _ = small_tied(m, d, radii)
    init_all, _ = small_all(m, d, radii)
    assert all(torch.allclose(a, b, atol=1e-7)
               for a, b in zip(init_tied, init_all))

    # A learned shared radius changes only the TIED difference geometry.
    with torch.no_grad():
        small_tied.diff_log_radius.copy_(torch.randn_like(
            small_tied.diff_log_radius) * 0.2)
    tied_changed, tied_aux = small_tied(m, d, radii)
    assert not all(torch.allclose(a, b, atol=1e-6)
                   for a, b in zip(init_tied, tied_changed))
    for module in (small_tied, small_all):
        evidence, auxiliary = module(m, d, radii)
        assert len(evidence) == 4
        assert len(auxiliary["guide_logits"]) == 4
        assert all(e.shape == (2, 1, 2, 2) for e in evidence)
        assert all(torch.isfinite(e).all() for e in evidence)
        for index in range(4):
            expected, expected_guide = _joint_attention_manual(
                module, m, d, radii, index)
            assert torch.allclose(evidence[index], expected, atol=1e-6)
            assert torch.allclose(
                auxiliary["guide_logits"][index], expected_guide, atol=1e-6)
        swapped, _ = module(m, [-item for item in d], radii)
        assert all(torch.allclose(a, b, atol=1e-6)
                   for a, b in zip(evidence, swapped))
        diag = module.diagnostics()
        assert set(diag) == {
            "attention_entropy", "neutral_probability",
            "evidence_abs_mean", "prototype_count", "tied_radius"}
        assert diag["prototype_count"] == 24
        assert diag["tied_radius"] is module.tied_radius
        assert len(diag["attention_entropy"]) == 4
        assert all(math.isfinite(v) for v in diag["attention_entropy"])
        assert all(0.0 < v < 1.0 for v in diag["neutral_probability"])

    # Full-size gradient check and deploy-guide removal for both joint arms.
    sizes = (64, 32, 16, 8)
    full_m = [torch.randn(1, 64, s, s) for s in sizes]
    full_d = [torch.randn(1, 64, s, s) for s in sizes]
    full_radii = [torch.rand(1, 1, s, s) * 1.5 + 0.1 for s in sizes]
    target = torch.randint(0, 2, (1, 1, 64, 64)).float()
    for tied_flag, trainable, deployable in (
            (True, 4_201, 4_136), (False, 4_169, 4_104)):
        torch.manual_seed(43)
        full = HyperbolicJointAttention(tied_radius=tied_flag).train()
        assert sum(p.numel() for p in full.parameters()) == trainable
        evidence, auxiliary = full(full_m, full_d, full_radii)
        loss = sum(e.pow(2).mean() * 4.0 for e in evidence)
        loss = loss + sum(F.binary_cross_entropy_with_logits(
            z, F.adaptive_avg_pool2d(target, z.shape[-2:]))
            for z in auxiliary["guide_logits"])
        loss.backward()
        required = {
            "proj_m.weight", "proj_d.weight", "proj_log_scale", "guide.weight",
            "guide.bias", *[f"norm_m.{i}.weight" for i in range(4)],
            *[f"norm_d.{i}.weight" for i in range(4)],
        }
        if tied_flag:
            required |= {"content_keys", "diff_directions", "diff_log_radius"}
        else:
            required |= {"prototypes"}
        grads = {name: parameter.grad
                 for name, parameter in full.named_parameters()}
        for name in required:
            grad = grads[name]
            assert grad is not None and torch.isfinite(grad).all(), name
            assert grad.abs().sum() > 0, name
        full.zero_grad(set_to_none=True)
        full.eval()
        with torch.no_grad():
            reference, _ = full(full_m, full_d, full_radii)
            deploy = copy.deepcopy(full).eval().switch_to_deploy()
            assert deploy.guide is None
            assert sum(p.numel() for p in deploy.parameters()) == deployable
            deployed, deployed_aux = deploy(full_m, full_d, full_radii)
            assert "guide_logits" not in deployed_aux
            assert all(torch.equal(a, b)
                       for a, b in zip(reference, deployed))
        del full, deploy


def test_direct_evidence_fusion_and_legacy_removed():
    torch.manual_seed(6)
    z0 = torch.randn(2, 1, 4, 4, requires_grad=True)
    evidence = [torch.randn(2, 1, 2, 2, requires_grad=True)
                for _ in range(4)]
    output = CASANet._fuse_evidence(z0, evidence, (4, 4))
    expected = torch.stack([
        F.interpolate(item, size=(4, 4), mode="bilinear",
                      align_corners=False)
        for item in evidence], dim=0).mean(dim=0).float()
    assert torch.allclose(output, z0.float() + expected, atol=1e-6)
    upstream = torch.randn_like(output)
    (output * upstream).sum().backward()
    assert torch.allclose(z0.grad, upstream, atol=1e-5)
    for item in evidence:
        assert item.grad is not None
        assert torch.isfinite(item.grad).all()
        assert item.grad.abs().sum() > 0

    assert not hasattr(CASANet, "_center_evidence")
    assert not hasattr(str_dcr, "PlainDecoder")
    assert not hasattr(str_dcr, "build_decoder")
    old_context = Path(__file__).resolve().parent / "model" / "layers" / "dual_stream_context.py"
    assert not old_context.exists()


def test_model_arms_deploy_guards_and_gradients():
    torch.set_num_threads(4)
    expected = {
        "WO_ATTN": (1_988_943, 1_951_364),
        "R4_SUP": (1_993_124, 1_955_480),
        "TIED": (1_993_144, 1_955_500),
        "ALL": (1_993_112, 1_955_468),
    }
    attention_expected = {
        "R4_SUP": (HyperbolicPairedAttention, 4_181, 4_116),
        "TIED": (HyperbolicJointAttention, 4_201, 4_136),
        "ALL": (HyperbolicJointAttention, 4_169, 4_104),
    }
    a = torch.randn(1, 3, 128, 128)
    b = torch.randn(1, 3, 128, 128)
    target = torch.randint(0, 2, (1, 1, 128, 128)).float()

    for arm in ARMS:
        torch.manual_seed(3)
        model = CASANet(None, arm=arm).eval()
        assert sum(p.numel() for p in model.parameters()) == expected[arm][0]
        assert model.arm == arm
        assert model.use_mccd is True
        assert model.dual_tar is not None
        assert model.use_attention is (arm != "WO_ATTN")
        assert model.use_joint_attention is (arm in ("TIED", "ALL"))
        assert model.use_tied_radius is (arm == "TIED")
        assert (model.attention is not None) == (arm != "WO_ATTN")
        assert not hasattr(model, "encoder_fusion")
        assert not hasattr(model, "calibration")
        assert not any(isinstance(m, torch.nn.BatchNorm2d)
                       for m in model.dual_tar.modules())
        if model.attention is not None:
            cls, trainable, deployable = attention_expected[arm]
            assert isinstance(model.attention, cls)
            assert sum(p.numel() for p in model.attention.parameters()) == trainable
            assert not any(isinstance(m, torch.nn.BatchNorm2d)
                           for m in model.attention.modules())
        assert sum(p.numel() for p in model.fuse.parameters()) == 32_768

        with torch.no_grad():
            logits, auxiliary = model(a, b, return_aux=True)
            protected, auxiliary_default = model(
                a, b, return_aux=True)
            outputs = model(a, b)
            prediction = model.predict(a, b)
        assert len(logits) == 4 and len(outputs) == 4
        assert all(x.shape == target.shape for x in logits)
        assert all(torch.isfinite(x).all() for x in outputs)
        assert all(torch.equal(z.sigmoid(), p) for z, p in zip(logits, outputs))
        assert all(torch.equal(x, y) for x, y in zip(logits, protected))
        assert auxiliary_default.keys() == auxiliary.keys()
        for key in auxiliary:
            first, second = auxiliary_default[key], auxiliary[key]
            if isinstance(first, (tuple, list)):
                assert all(torch.equal(x, y) for x, y in zip(first, second))
            else:
                assert torch.equal(first, second)
        assert torch.allclose(prediction, outputs[0], atol=1e-6)
        if model.attention is not None:
            assert len(auxiliary["guide_logits"]) == 4
            assert len(auxiliary["evidence_logits"]) == 4
            assert all(g.shape[1] == 1 for g in auxiliary["guide_logits"])
            for key in ("z0", "evidence_mean"):
                assert key in auxiliary, (arm, key)
                assert auxiliary[key].shape == target.shape
            for key in ("evidence_control_mean", "evidence_net_mean"):
                assert key not in auxiliary, (arm, key)
        else:
            assert auxiliary == {}

        # No-op guards: module insertion / replacement must change logits.
        with torch.no_grad():
            if model.attention is not None:
                control = copy.deepcopy(model)
                control.attention = None
                changed = control(a, b, return_aux=True)[0][0]
                assert float((logits[0] - changed).abs().max()) > 1e-4, arm
                del control
            control = copy.deepcopy(model)
            for stage in control.dual_tar.stages:
                if isinstance(stage, MCCDDecompositionStage):
                    stage.forward_detail = stage.plain_control_detail
            changed = control(a, b, return_aux=True)[0][0]
            assert float((logits[0] - changed).abs().max()) > 1e-4, arm
            del control
            control = copy.deepcopy(model)
            control.dual_tar.stages[3].use_energy = False
            changed = control(a, b, return_aux=True)[0][0]
            assert float((logits[0] - changed).abs().max()) > 0.0, arm
            del control

        deploy, report = verify_deployment(model, torch.cat((a, b), 1))
        assert report["max_diff"] <= 2e-4 and report["binary_disagreement"] == 0
        assert sum(p.numel() for p in deploy.parameters()) == expected[arm][1]
        if deploy.attention is not None:
            assert deploy.attention.guide is None
        assert not any(hasattr(m, "dw3") or hasattr(m, "pw1") or hasattr(m, "fuse_c")
                       for m in deploy.decoder.modules())
        with torch.no_grad():
            folded = deploy(a, b)
        assert all(torch.isfinite(x).all() for x in folded)
        del deploy, model

    # Every replaced branch must receive nonzero finite gradients in a real step.
    for arm in ARMS:
        torch.manual_seed(4)
        model = CASANet(None, arm=arm).train()
        optimizer = make_optimizer(model, encoder_lr_mult=0.5)
        ds_weights = DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"]
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits, auxiliary = model(a, b, return_aux=True)
            loss, segmentation, guide = training_losses(
                logits, auxiliary, target, ds_weights, guide_weight=0.1)
            assert torch.isfinite(loss), arm
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters()
                       if p.grad is not None), arm
            optimizer.step()
        grads = {name: p.grad for name, p in model.named_parameters()}
        required = ["head.weight",
                    "decoder.fuse3.fuse_c.weight",
                    "decoder.block3.dw.dw3.weight",
                    "decoder.block3.pw.pw_main.weight",
                    "decoder.refine.pw.pw_main.weight",
                    "fuse.fuse.0.weight", "fuse.fuse.3.weight",
                    "dual_tar.prop_gate_logits",
                    *[f"dual_tar.prop_norms.{i}.weight" for i in range(3)],
                    *[f"dual_tar.align_convs.{i}.weight" for i in range(3)],
                    "dual_tar.stages.0.proj_m.weight",
                    "dual_tar.stages.1.proj_c.weight",
                    "dual_tar.stages.1.proj_r.weight",
                    "dual_tar.stages.1.proj_d.weight",
                    "dual_tar.stages.1.proj_p.weight",
                    "dual_tar.stages.1.norm_d.weight",
                    "dual_tar.stages.2.proj_c.weight",
                    "dual_tar.stages.2.norm_m.weight",
                    "dual_tar.stages.3.proj_d.weight",
                    "dual_tar.stages.3.norm_d.weight"]
        if arm != "WO_ATTN":
            required += [
                "attention.proj_m.weight", "attention.proj_d.weight",
                "attention.guide.weight", "attention.guide.bias",
                "attention.proj_log_scale",
                *[f"attention.norm_m.{i}.weight" for i in range(4)],
                *[f"attention.norm_d.{i}.weight" for i in range(4)]]
        if arm == "R4_SUP":
            required += ["attention.anchors", "attention.anchor_log_radius",
                         "attention.evidence_log_scale", "attention.evidence_bias"]
        elif arm == "TIED":
            required += ["attention.content_keys", "attention.diff_directions",
                         "attention.diff_log_radius"]
        elif arm == "ALL":
            required += ["attention.prototypes"]
        for name in required:
            grad = grads[name]
            assert grad is not None and torch.isfinite(grad).all(), (arm, name)
            assert grad.abs().sum() > 0, (arm, name)
        assert any(name.startswith("encoder.") and grad is not None
                   and grad.abs().sum() > 0 for name, grad in grads.items()), arm
        del model, optimizer


def test_optimizer_groups_and_loss():
    torch.set_num_threads(4)
    model = CASANet(None, arm="ALL").train()
    optimizer = make_optimizer(model, encoder_lr_mult=0.5)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["betas"] == (0.9, 0.99)
    assert optimizer.defaults["eps"] == 1e-8
    assert [g["group_name"] for g in optimizer.param_groups] == [
        "encoder", "body", "attention_decay", "attention_no_decay"]
    all_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(all_ids) == len(set(all_ids)) == len(list(model.parameters()))
    decay = attention_decay_names(model)
    assert decay == {"attention.proj_m.weight", "attention.proj_d.weight",
                     "attention.guide.weight"}
    for group in optimizer.param_groups:
        assert group["weight_decay"] in (0.0, 0.01)
        if group["group_name"] == "encoder":
            assert group["lr_scale"] == 0.5
        else:
            assert group["lr_scale"] == 1.0
        if group["group_name"] == "attention_decay":
            assert len(group["params"]) == 3
        if group["group_name"] == "attention_no_decay":
            assert group["weight_decay"] == 0.0
    update_learning_rate(optimizer, 0.001)
    for group in optimizer.param_groups:
        assert group["lr"] == 0.001 * group["lr_scale"]
    assert learning_rate(BASE_LR, 0, 1000) == BASE_LR * 0.9 * 1 / 200 + 0.1 * BASE_LR
    assert learning_rate(BASE_LR, 200, 1000) == BASE_LR * (1 - 0.2) ** 0.9
    assert learning_rate(BASE_LR, 1000, 1000) == 0.0

    no_attention = CASANet(None, arm="WO_ATTN").train()
    plain_opt = make_optimizer(no_attention)
    plain_ids = [id(p) for g in plain_opt.param_groups for p in g["params"]]
    assert len(plain_ids) == len(set(plain_ids)) == len(list(no_attention.parameters()))
    assert all(len(g["params"]) == 0 for g in plain_opt.param_groups
               if g["group_name"].startswith("attention"))

    a = torch.randn(1, 3, 128, 128)
    b = torch.randn(1, 3, 128, 128)
    target = torch.randint(0, 2, (1, 1, 128, 128)).float()
    weights = DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"]
    model.eval()
    with torch.no_grad():
        logits, auxiliary = model(a, b, return_aux=True)
        total, segmentation, raw_guide = training_losses(
            logits, auxiliary, target, weights, guide_weight=0.1)
        manual_mask = sum(
            weight * binary_segmentation_loss(z, target)
            for z, weight in zip(logits, weights))
        manual_fused = weights[0] * (
            0.8 * binary_segmentation_loss(logits[0], target)
            + 0.2 * binary_segmentation_loss(auxiliary["z0"], target))
        manual_fused += sum(
            weight * binary_segmentation_loss(z, target)
            for z, weight in zip(logits[1:], weights[1:]))
        manual_guide = 0.0
        for z in auxiliary["guide_logits"]:
            y = F.adaptive_avg_pool2d(target, z.shape[-2:])
            manual_guide = manual_guide + F.binary_cross_entropy_with_logits(
                z, y)
    assert torch.allclose(segmentation, manual_fused, atol=1e-6)
    assert torch.allclose(raw_guide, manual_guide, atol=1e-6)
    assert torch.allclose(total, manual_fused + 0.1 * manual_guide, atol=1e-6)
    assert manual_mask != manual_fused

    no_attention.eval()
    with torch.no_grad():
        logits_plain, auxiliary_plain = no_attention(a, b, return_aux=True)
        assert auxiliary_plain == {}
        total_plain, seg_plain, guide_plain = training_losses(
            logits_plain, auxiliary_plain, target, weights, guide_weight=0.1)
        manual_plain = sum(
            weight * binary_segmentation_loss(z, target)
            for z, weight in zip(logits_plain, weights))
    assert torch.allclose(seg_plain, manual_plain, atol=1e-6)
    assert float(guide_plain) == 0.0
    assert torch.allclose(total_plain, seg_plain)
    assert torch.allclose(guide_loss((), target), target.new_zeros(()))

    import train_CASA as train_module
    for name in ("evidence_loss", "evidence_variant_logits",
                 "build_all_calibration", "load_all_calibration_decision",
                 "write_calibration_decision", "inherited_calibration_record"):
        assert not hasattr(train_module, name), name


def test_run5_dataset_recipes_and_training_helpers():
    assert resolve_dataset_name(Path("/data/LEVIR-CD-256")) == "LEVIR-CD-256"
    try:
        resolve_dataset_name(Path("/data/WHU-CD-256"))
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported Run5 dataset accepted")
    assert DEEP_SUPERVISION_WEIGHTS["SYSU-CD-256"] == [1.0, 1.0, 1.0, 1.0]
    assert DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"] == [1.5, 1.0, 1.0, 0.5]
    assert ENCODER_LR_MULT["SYSU-CD-256"] == 0.25
    assert ENCODER_LR_MULT["LEVIR-CD-256"] == 1.0
    assert DATA_PROTOCOL["SYSU-CD-256"]["augmentation_version"] == "run5_v1"
    assert DATA_PROTOCOL["LEVIR-CD-256"]["augmentation_version"] == "run5_v1"
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_crop_p"] == 0.25
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_crop_p"] == 0.25
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_kind"] == "foreground_point"
    assert DATA_PROTOCOL["SYSU-CD-256"]["zoom_crop_p"] == 0.40
    assert DATA_PROTOCOL["LEVIR-CD-256"]["zoom_crop_p"] == 0.30
    assert DATA_PROTOCOL["SYSU-CD-256"]["photometric_shared_p"] == 0.5
    assert DATA_PROTOCOL["SYSU-CD-256"]["photometric_independent_p"] == 0.3
    assert DATA_PROTOCOL["SYSU-CD-256"]["photometric_none_p"] == 0.2

    assert is_better_candidate(0.9, "ema", 0.9, "online") is False
    assert is_better_candidate(0.9, "online", 0.9, "ema") is True
    assert is_better_candidate(0.9, "online", 0.9, "online") is True
    assert is_better_candidate(0.9, "ema", 0.9, "ema") is True
    assert is_better_candidate(0.89, "online", 0.9, "ema") is False
    assert is_better_candidate(0.91, "ema", 0.9, "online") is True

    torch.manual_seed(8)
    module = nn.Linear(2, 2)
    module.register_buffer("counter", torch.tensor(3, dtype=torch.long))
    ema = ModelEMA(module, decay=0.5)
    old_weight = ema.module.weight.detach().clone()
    old_bias = ema.module.bias.detach().clone()
    with torch.no_grad():
        module.weight.add_(1.0)
        module.bias.mul_(2.0)
        module.counter.fill_(7)
    ema.update(module)
    assert torch.allclose(ema.module.weight, 0.5 * old_weight + 0.5 * module.weight)
    assert torch.allclose(ema.module.bias, 0.5 * old_bias + 0.5 * module.bias)
    assert int(ema.module.counter) == 7
    state = ema.state_dict()
    assert "counter" in state and "weight" in state
    assert all(not parameter.requires_grad for parameter in ema.module.parameters())
    restored = ModelEMA(module, decay=0.5)
    restored.load_state_dict(state)
    assert torch.equal(restored.module.weight, ema.module.weight)

    counts = empty_augmentation_counts()
    counts["samples"] = 6
    counts["crop"].update(hit=2, empty=1, no_candidate=1, zoom=1, original=1)
    counts["photo"].update(shared=2, independent=2, none=2)
    counts["crop_before_sum"] = 60.0
    counts["crop_after_sum"] = 80.0
    counts["crop_before_by_branch"].update(
        hit=20.0, empty=10.0, no_candidate=10.0, zoom=10.0, original=10.0)
    counts["crop_after_by_branch"].update(
        hit=24.0, empty=12.0, no_candidate=12.0, zoom=16.0, original=16.0)
    serialized = serialize_augmentation_counts(counts)
    json.dumps(serialized)
    assert restore_augmentation_counts(serialized) == counts
    bad = copy.deepcopy(serialized)
    bad["samples"] = 7
    try:
        restore_augmentation_counts(bad)
    except RuntimeError as error:
        assert "invalid augmentation_counts in checkpoint" in str(error)
    else:
        raise AssertionError("inconsistent accumulation counts accepted")

    assert read_checkpoint_elapsed({}) == 0.0
    assert read_checkpoint_elapsed({"elapsed_seconds": 12.5}) == 12.5
    for value in (-1.0, float("inf"), float("nan"), True):
        try:
            read_checkpoint_elapsed({"elapsed_seconds": value})
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"invalid elapsed_seconds accepted: {value!r}")

    joint = build_module_config("ALL")
    assert joint["mccd_enabled"] is True
    assert "two independent 32-ch RMSNorm groups" in joint["decomposition_s2_s3"]
    assert "reuses one 32-ch half" in joint["decomposition_s2_s3"]
    assert "multiplies its own radius" in joint["decomposition_s2_s3"]
    assert "shared attention radius" in joint["energy"]
    assert "combined energy radius r" in joint["decomposition_s1_s4"]
    assert "RMSNorm applied before multiplying by r_s" in joint[
        "difference_propagation"]
    assert joint["decomposition_params"] == 62_851
    assert joint["attention"]["type"] == "HyperbolicJointAttention"
    assert joint["attention"]["trainable_params"] == 4_169
    assert joint["attention"]["deploy_params_without_guide"] == 4_104
    assert joint["attention"]["tied_radius"] is False
    assert joint["guide_objective"] == "raw_area_bce"
    assert "no independent evidence-classifier loss" in joint["objective"]["evidence"]
    tied = build_module_config("TIED")
    assert tied["attention"]["type"] == "HyperbolicJointAttention"
    assert tied["attention"]["tied_radius"] is True
    assert tied["attention"]["trainable_params"] == 4_201
    assert tied["attention"]["deploy_params_without_guide"] == 4_136
    r4 = build_module_config("R4_SUP")
    assert r4["attention"]["type"] == "HyperbolicPairedAttention"
    assert r4["attention"]["trainable_params"] == 4_181
    assert r4["attention"]["deploy_params_without_guide"] == 4_116
    plain = build_module_config("WO_ATTN")
    assert plain["mccd_enabled"] is True
    assert plain["attention"] is None
    assert plain["guide_objective"] is None
    assert "calibration" not in json.dumps(joint).lower()


def test_metrics_and_operating_point():
    probs = torch.tensor([[[[0.1, 0.49], [0.5, 0.9]]]], dtype=torch.float32)
    truth = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]], dtype=torch.float32)
    meter = ConfuseMatrixMeter(n_class=2)
    meter.update_cm(pr=(probs >= 0.5).long().numpy(), gt=truth.numpy())
    scores = meter.get_scores()
    manual_f1 = 2 * 2.0 / (2 * 2.0 + 0.0 + 0.0)
    assert abs(scores["F1"] - manual_f1) < 1e-6
    assert abs(scores["OA"] - 1.0) < 1e-6

    op = ThresholdCounts()
    op.update(probs.numpy(), truth.numpy())
    summary = op.summary()
    default = summary["default"]
    assert default["threshold"] == 0.5
    assert (default["tp"], default["fp"], default["fn"]) == (1, 0, 1)
    assert abs(default["F1"] - 2.0 / 3.0) < 1e-6
    best = summary["best"]
    assert best["F1"] >= default["F1"]
    point = next(p for p in summary["curve"] if abs(p["threshold"] - 0.3) < 1e-6)
    predicted = probs >= 0.3
    gt = truth >= 0.5
    tp = int((predicted & gt).sum())
    fp = int((predicted & ~gt).sum())
    fn = int((~predicted & gt).sum())
    assert (point["tp"], point["fp"], point["fn"]) == (tp, fp, fn)
    assert abs(point["recall"] - tp / max(tp + fn, 1)) < 1e-9


def test_track_best_selection_and_resume_report_validation():
    tracks = {}
    assert update_track_best(tracks, "online", 0, 0.80) is True
    assert update_track_best(tracks, "ema", 0, 0.79) is True
    assert tracks == {
        "online": {"epoch": 0, "val_f1": 0.80},
        "ema": {"epoch": 0, "val_f1": 0.79},
    }
    assert update_track_best(tracks, "online", 1, 0.80) is True
    assert tracks["online"] == {"epoch": 1, "val_f1": 0.80}
    assert update_track_best(tracks, "online", 1, 0.80) is False
    assert update_track_best(tracks, "online", 2, 0.75) is False
    assert update_track_best(tracks, "ema", 2, 0.81) is True
    assert tracks["ema"] == {"epoch": 2, "val_f1": 0.81}
    assert is_better_candidate(0.81, "ema", 0.80, "online") is True

    serialized_tracks = json.loads(json.dumps(tracks))
    assert restore_track_bests(serialized_tracks, "ema", 2, 0.81) == tracks
    assert restore_track_bests(None, "online", 1, 0.80) == {
        "online": {"epoch": 1, "val_f1": 0.80}}
    for bad in (
        [],
        {"unknown": {"epoch": 0, "val_f1": 0.8}},
        {"online": {"epoch": 0}},
        {"online": {"epoch": 0, "val_f1": float("nan")}},
        {"online": {"epoch": True, "val_f1": 0.8}},
    ):
        try:
            restore_track_bests(bad, "online", 0, 0.8)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"invalid track_bests accepted: {bad!r}")
    try:
        restore_track_bests(serialized_tracks, "online", 9, 0.80)
    except RuntimeError:
        pass
    else:
        raise AssertionError("mismatched global best accepted")
    for kind in ("bad", "", None):
        try:
            update_track_best(tracks, kind, 0, 0.8)
        except ValueError:
            pass
        else:
            raise AssertionError(f"unknown selection track accepted: {kind!r}")

    counts = empty_augmentation_counts()
    counts["samples"] = 4
    counts["crop"].update(hit=2, original=2)
    counts["photo"].update(shared=2, none=2)
    counts["crop_before_sum"] = 10.0
    counts["crop_after_sum"] = 14.0
    counts["crop_before_by_branch"].update(hit=7.0, original=3.0)
    counts["crop_after_by_branch"].update(hit=10.0, original=4.0)
    serialized_counts = serialize_augmentation_counts(counts)
    expected_counts = restore_augmentation_counts(serialized_counts)
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "augmentation_report.json"
        write_augmentation_report(report_path, counts, 4, "LEVIR-CD-256")
        checkpoint = {"augmentation_counts": serialized_counts}
        assert restore_resume_augmentation_counts(
            checkpoint, report_path, "LEVIR-CD-256") == expected_counts
        assert restore_resume_augmentation_counts(
            checkpoint, Path(tmp) / "missing.json", "LEVIR-CD-256") == expected_counts
        mismatched = serialized_counts
        mismatched["crop"]["hit"] = 3
        mismatched["crop"]["original"] = 1
        try:
            restore_resume_augmentation_counts(
                {"augmentation_counts": mismatched}, report_path, "LEVIR-CD-256")
        except RuntimeError as error:
            assert "does not match checkpoint" in str(error)
        else:
            raise AssertionError("mismatched augmentation report accepted")


def main():
    test_rms_norm_and_mccd_formula()
    test_dual_tar_modes()
    test_hyperbolic_attention_geometry_and_function()
    test_run5_joint_attention_formula_and_arms()
    test_direct_evidence_fusion_and_legacy_removed()
    test_model_arms_deploy_guards_and_gradients()
    test_optimizer_groups_and_loss()
    test_run5_dataset_recipes_and_training_helpers()
    test_metrics_and_operating_point()
    test_track_best_selection_and_resume_report_validation()
    print("CASA-DualStream Run5 model tests PASS")


if __name__ == "__main__":
    main()
