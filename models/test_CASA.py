"""Unit tests for CASA-DualStream Run6.

Run from the repository root with:

    python models/test_CASA.py
"""
import copy
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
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
    lorentz_distance,
    lorentz_lift,
    unit,
)
from model.metric_tool import ConfuseMatrixMeter
from operating_point import ThresholdCounts
from train_CASA import (
    BASE_LR,
    DEEP_SUPERVISION_WEIGHTS,
    EVALUATION_MANIFEST_REQUIRED,
    ENCODER_LR_MULT,
    GUIDE_WEIGHT,
    DATA_PROTOCOL,
    ModelEMA,
    binary_segmentation_loss,
    attention_decay_names,
    evidence_loss,
    build_module_config,
    empty_augmentation_counts,
    guide_loss,
    is_better_candidate,
    learning_rate,
    loss_function,
    make_optimizer,
    module_diagnostics_record,
    read_augmentation_report,
    load_per_image_cm,
    read_checkpoint_elapsed,
    reconcile_module_diagnostics,
    restore_resume_augmentation_counts,
    restore_last_epoch_val_f1,
    restore_track_bests,
    per_image_cm_array,
    per_image_cm_summary,
    save_per_image_cm,
    prototype_geometry,
    resolve_dataset_name,
    restore_augmentation_counts,
    serialize_augmentation_counts,
    training_losses,
    update_track_best,
    update_learning_rate,
    verify_deployment,
    write_evaluation_manifest,
    build_parser,
    paired_evidence_statistics,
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
    vector = torch.tensor([[3.0, 4.0]])
    expected = vector / math.sqrt(25.0 + 1e-6)
    assert torch.allclose(unit(vector), expected, atol=1e-7)
    zero = torch.zeros(3, 16)
    assert torch.equal(unit(zero), zero)
    assert torch.isfinite(unit(zero)).all()

    expected_counts = {
        "R6_QNORM": (4_169, 4_104, 4_169),
        "R6_MATCH": (4_177, 4_112, 4_177),
        "R6_SCALE": (4_181, 4_116, 4_181),
        "ALL": (4_181, 4_116, 4_181),
    }
    for arm, (trainable, deployable, attention_params) in expected_counts.items():
        torch.manual_seed(3)
        module = HyperbolicJointAttention(arm=arm, collect_diag=True)
        assert sum(p.numel() for p in module.parameters()) == trainable
        assert module.prototypes.shape == (4, 8, 3, 16)
        assert torch.allclose(module.query_log_radius,
                              torch.zeros(4, 2))
        assert torch.allclose(
            module._query_radii(), torch.ones(4, 2))
        norms = module.prototypes.detach().norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
        assert 0.20 < float(module.prototypes.detach().std()) < 0.30
        assert (module.match_log_scale is not None) == (
            arm in ("R6_MATCH", "R6_SCALE", "ALL"))
        assert (module.match_bias is not None) == (
            arm in ("R6_MATCH", "R6_SCALE", "ALL"))
        assert (module.scale_logits is not None) == (
            arm in ("R6_SCALE", "ALL"))
        assert not hasattr(module, "proj_log_scale")
        assert not any(isinstance(m, nn.BatchNorm2d)
                       for m in module.modules())
        with torch.no_grad():
            module.query_log_radius.fill_(10.0)
            radius = module._query_radii()
            assert torch.allclose(radius, torch.full((4, 2), math.exp(1.5)))
            module.query_log_radius.fill_(-10.0)
            radius = module._query_radii()
            assert torch.allclose(radius, torch.full((4, 2), math.exp(-1.5)))
        if module.match_log_scale is not None:
            with torch.no_grad():
                module.match_log_scale.fill_(10.0)
                assert torch.allclose(
                    module._betas(), torch.full((4,), 4.0))
                module.match_log_scale.fill_(-10.0)
                assert torch.allclose(
                    module._betas(), torch.full((4,), 0.25))
                module.match_bias.fill_(10.0)
                assert torch.allclose(
                    module._biases(), torch.full((4,), 2.0), atol=1e-3)
                module.match_bias.fill_(-10.0)
                assert torch.allclose(
                    module._biases(), torch.full((4,), -2.0), atol=1e-3)

    small_kwargs = dict(channels=4, dim=2, groups=2, scales=4)
    m = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    d = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    radii = [torch.rand(2, 1, 2, 2) * 1.5 + 0.1 for _ in range(4)]
    init_evidence = {}
    init_modules = {}
    for arm in ("R6_QNORM", "R6_MATCH", "R6_SCALE", "ALL"):
        torch.manual_seed(31)
        module = HyperbolicJointAttention(
            arm=arm, collect_diag=True, **small_kwargs)
        init_modules[arm] = module
        evidence, auxiliary = module(m, d, radii, return_aux=True)
        init_evidence[arm] = evidence
        assert len(evidence) == 4 and len(auxiliary["guide_logits"]) == 4
        assert len(auxiliary["evidence_logits"]) == 4
        assert all(e.shape == (2, 1, 2, 2) for e in evidence)
        assert all(e.abs().max() < 4.0 for e in evidence)
        assert all(g.shape == (2, 1, 2, 2)
                   for g in auxiliary["guide_logits"])
        weights = auxiliary["evidence_weights"]
        assert weights.shape == (4,)
        assert torch.allclose(weights.sum(), torch.tensor(1.0))
        if arm in ("R6_QNORM", "R6_MATCH"):
            assert torch.allclose(weights, torch.full((4,), 0.25))
        for index in range(4):
            expected_e, expected_g = _joint_attention_manual(
                module, m, d, radii, index)
            assert torch.allclose(evidence[index], expected_e, atol=1e-6)
            assert torch.allclose(
                auxiliary["guide_logits"][index], expected_g, atol=1e-6)
        swapped, _ = module(m, [-item for item in d], radii)
        assert all(torch.equal(a, b)
                   for a, b in zip(evidence, swapped))
        # Explicit 17-way softmax readout (8 positive, 8 negative, neutral 0).
        explicit = _joint_explicit_softmax(module, m, d, radii, 0)
        assert torch.allclose(evidence[0], explicit, atol=1e-6)
        # Extreme parameter values must remain finite and strictly inside (-4, 4).
        with torch.no_grad():
            if module.match_log_scale is not None:
                module.match_log_scale.fill_(10.0)
                module.match_bias.fill_(10.0)
            if module.scale_logits is not None:
                module.scale_logits.fill_(10.0)
            extreme, extreme_aux = module(
                [item * 50.0 for item in m], d, radii, return_aux=True)
        assert all(torch.isfinite(e).all() for e in extreme)
        assert all(e.abs().max() < 4.0 for e in extreme)
        extreme_summary = sum(
            extreme_aux["evidence_weights"][index] * extreme[index]
            for index in range(4))
        assert torch.isfinite(extreme_summary).all()
        assert extreme_summary.abs().max() < 4.0
        if module.scale_logits is not None:
            extreme_weights = extreme_aux["evidence_weights"]
            assert torch.isfinite(extreme_weights).all()
            assert torch.all(extreme_weights >= 0)
            assert torch.allclose(
                extreme_weights.sum(), torch.tensor(1.0), atol=1e-6)
        diag = module.diagnostics()
        for key in ("attention_entropy", "neutral_probability",
                    "positive_probability", "negative_probability",
                    "evidence_abs_mean", "evidence_std", "evidence_mean",
                    "conditional_entropy", "content_probability",
                    "content_balance", "prototype_count", "arm"):
            assert key in diag
        assert diag["prototype_count"] == 24 and diag["arm"] == arm
        assert len(diag["attention_entropy"]) == 4
        assert all(math.isfinite(v) for v in diag["attention_entropy"])
        assert len(diag["evidence_mean"]) == 4
        assert all(math.isfinite(v) for v in diag["evidence_mean"])
        assert all(0.0 < v < 1.0 for v in diag["neutral_probability"])
        assert len(diag["conditional_entropy"]) == 4
        assert all(0.0 <= v <= math.log(2 * module.groups) + 1e-6
                   for v in diag["conditional_entropy"])
        assert len(diag["content_probability"]) == 4
        assert all(0.0 <= v <= 1.0 for v in diag["content_probability"])
        for index in range(4):
            assert math.isclose(
                diag["content_probability"][index],
                diag["positive_probability"][index]
                + diag["negative_probability"][index],
                rel_tol=1e-6, abs_tol=1e-7)
            assert math.isclose(
                diag["content_balance"][index],
                diag["positive_probability"][index]
                - diag["negative_probability"][index],
                rel_tol=1e-6, abs_tol=1e-7)
    # All arms share the same initial geometry and neutral closed-form readout.
    for arm in ("R6_MATCH", "R6_SCALE", "ALL"):
        assert all(torch.allclose(a, b, atol=1e-6)
                   for a, b in zip(init_evidence["R6_QNORM"],
                                   init_evidence[arm]))

    # Four attention arms must participate through the formal Run6 training
    # objective, optimizer groups and initial learning-rate schedule.  Compare
    # final fused logits after one update rather than a custom surrogate loss.
    def trained_final_logits(arm):
        torch.manual_seed(2334)
        network = CASANet(None, arm=arm, attention_seed=2334).train()
        inputs = torch.randn(2, 3, 64, 64)
        target_logits, target_aux = network(
            inputs, inputs.flip(-1), return_aux=True)
        targets = torch.randint(0, 2, (2, 1, 64, 64)).float()
        targets[:, :, :8, :8] = 1.0
        optimizer = make_optimizer(
            network, encoder_lr_mult=ENCODER_LR_MULT["LEVIR-CD-256"])
        update_learning_rate(
            optimizer, learning_rate(BASE_LR, 0, 40000))
        config = build_module_config(arm)
        total, _, _, _ = training_losses(
            target_logits, target_aux, targets,
            list(DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"]),
            guide_weight=config["guide_weight"],
            evidence_weight=config["evidence_weight"])
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        parameter_grads = {
            name: parameter.grad for name, parameter in network.named_parameters()
            if name.startswith("attention.")}
        assert all(grad is not None and torch.isfinite(grad).all()
                   for grad in parameter_grads.values()), arm
        for name in ("prototypes", "query_log_radius",
                     "match_log_scale", "match_bias", "scale_logits"):
            if f"attention.{name}" in parameter_grads:
                assert float(
                    parameter_grads[f"attention.{name}"].abs().sum()) > 0.0
        optimizer.step()
        network.eval()
        with torch.no_grad():
            final_logits = network(
                inputs, inputs.flip(-1), return_aux=False)[0]
        del network, optimizer, target_logits, target_aux
        return final_logits

    stepped_logits = {
        arm: trained_final_logits(arm)
        for arm in ("R6_QNORM", "R6_MATCH", "R6_SCALE", "ALL")}
    for left, right in (("R6_QNORM", "R6_MATCH"),
                        ("R6_MATCH", "R6_SCALE"),
                        ("R6_SCALE", "ALL")):
        difference = float(
            (stepped_logits[left] - stepped_logits[right]).abs().max())
        assert math.isfinite(difference) and difference > 1e-7, (left, right)

    # Swapping the two dates preserves M and |D|, so ALL evidence E is
    # invariant even though the signed DCR main head / final z may change.
    torch.manual_seed(2334)
    swap_model = CASANet(None, arm="ALL").eval()
    first = torch.randn(2, 3, 64, 64)
    second = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        forward_aux = swap_model(first, second, return_aux=True)[1]
        swapped_aux = swap_model(second, first, return_aux=True)[1]
    assert len(forward_aux["evidence_logits"]) == 4
    assert max(
        float((left - right).abs().max())
        for left, right in zip(
            forward_aux["evidence_logits"], swapped_aux["evidence_logits"])
    ) == 0.0
    del swap_model

    # Full-size gradient check: all attention parameters must receive gradient.
    sizes = (64, 32, 16, 8)
    full_m = [torch.randn(1, 64, s, s) for s in sizes]
    full_d = [torch.randn(1, 64, s, s) for s in sizes]
    full_radii = [torch.rand(1, 1, s, s) * 1.5 + 0.1 for s in sizes]
    target = torch.randint(0, 2, (1, 1, 64, 64)).float()
    for arm, (trainable, deployable, _) in expected_counts.items():
        torch.manual_seed(43)
        full = HyperbolicJointAttention(arm=arm).train()
        assert sum(p.numel() for p in full.parameters()) == trainable
        evidence, auxiliary = full(full_m, full_d, full_radii)
        loss = sum(e.pow(2).mean() * 4.0 for e in evidence)
        loss = loss + evidence_loss(auxiliary["evidence_logits"], target)
        loss = loss + sum(F.binary_cross_entropy_with_logits(
            z, F.adaptive_avg_pool2d(target, z.shape[-2:]))
            for z in auxiliary["guide_logits"])
        if "evidence_weights" in auxiliary:
            loss = loss + sum(
                auxiliary["evidence_weights"][i] * evidence[i].mean()
                for i in range(4))
        loss.backward()
        required = {
            "proj_m.weight", "proj_d.weight", "prototypes",
            "query_log_radius", "guide.weight", "guide.bias",
            *[f"norm_m.{i}.weight" for i in range(4)],
            *[f"norm_d.{i}.weight" for i in range(4)],
        }
        if arm in ("R6_MATCH", "R6_SCALE", "ALL"):
            required |= {"match_log_scale", "match_bias"}
        if arm in ("R6_SCALE", "ALL"):
            required |= {"scale_logits"}
        for name, parameter in full.named_parameters():
            grad = parameter.grad
            assert grad is not None and torch.isfinite(grad).all(), name
            if name in required:
                assert grad.abs().sum() > 0, (arm, name)
        prototype_grad = full.prototypes.grad
        assert prototype_grad is not None
        assert torch.isfinite(prototype_grad).all()
        assert int((prototype_grad.abs() > 0).sum()) >= 96
        assert bool((prototype_grad.abs().sum(dim=-1) > 0).all())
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
            assert deploy.switch_to_deploy() is deploy
        del full, deploy


def _joint_attention_manual(attention, m_list, d_list, radii, index):
    m_hat = attention.norm_m[index](m_list[index])
    d_hat = attention.norm_d[index](d_list[index])
    batch, _, height, width = m_hat.shape
    rho = torch.exp(torch.clamp(
        attention.query_log_radius[index].float(), -1.5, 1.5))
    m_proj = attention.proj_m(m_hat.float())
    d_proj = attention.proj_d(d_hat.float()).abs()
    u = m_proj / torch.sqrt(
        m_proj.pow(2).sum(dim=1, keepdim=True) + 1e-6) * rho[0]
    v = d_proj / torch.sqrt(
        d_proj.pow(2).sum(dim=1, keepdim=True) + 1e-6)
    radius = attention._radius_map(
        radii, index, batch, height, width, m_hat)
    v = v * rho[1] * radius
    q = lorentz_lift(u.flatten(2).transpose(1, 2))
    x = lorentz_lift(v.flatten(2).transpose(1, 2))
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
    beta = (torch.exp(torch.clamp(attention.match_log_scale[index].float(),
                                  -math.log(4.0), math.log(4.0)))
            if attention.match_log_scale is not None else 1.0)
    bias = (2.0 * torch.tanh(attention.match_bias[index].float() / 2.0)
            if attention.match_bias is not None else 0.0)
    c_plus = torch.log(m_g) + torch.log(h_plus)
    c_minus = torch.log(m_g) + torch.log(h_minus)
    a_plus = torch.exp(bias - beta * c_plus)
    a_minus = torch.exp(bias - beta * c_minus)
    denominator = 1.0 + (a_plus + a_minus).sum(dim=-1)
    out = 4.0 * (a_plus - a_minus).sum(dim=-1) / denominator
    guide = (attention.guide(d_hat.abs())
             if attention.guide is not None else None)
    return out.view(batch, 1, height, width), guide


def _joint_explicit_softmax(attention, m_list, d_list, radii, index):
    """Compute the same evidence through an explicit 17-candidate softmax."""
    m_hat = attention.norm_m[index](m_list[index])
    d_hat = attention.norm_d[index](d_list[index])
    batch, _, height, width = m_hat.shape
    rho = torch.exp(torch.clamp(
        attention.query_log_radius[index].float(), -1.5, 1.5))
    m_proj = attention.proj_m(m_hat.float())
    d_proj = attention.proj_d(d_hat.float()).abs()
    u = m_proj / torch.sqrt(
        m_proj.pow(2).sum(dim=1, keepdim=True) + 1e-6) * rho[0]
    v = d_proj / torch.sqrt(
        d_proj.pow(2).sum(dim=1, keepdim=True) + 1e-6)
    radius = attention._radius_map(
        radii, index, batch, height, width, m_hat)
    v = v * rho[1] * radius
    q = lorentz_lift(u.flatten(2).transpose(1, 2))
    x = lorentz_lift(v.flatten(2).transpose(1, 2))
    raw = attention.prototypes[index].float()
    keys = lorentz_lift(raw[:, 0])
    positive = lorentz_lift(raw[:, 1])
    negative = lorentz_lift(raw[:, 2])

    def dot(a, b):
        return (a[..., :1] * b[:, 0].view(1, 1, -1)
                - torch.einsum("bnd,gd->bng", a[..., 1:], b[:, 1:]))

    m_g = dot(q, keys).clamp_min(1.0)
    h_plus = dot(x, positive).clamp_min(1.0)
    h_minus = dot(x, negative).clamp_min(1.0)
    beta = (torch.exp(torch.clamp(attention.match_log_scale[index].float(),
                                  -math.log(4.0), math.log(4.0)))
            if attention.match_log_scale is not None else 1.0)
    bias = (2.0 * torch.tanh(attention.match_bias[index].float() / 2.0)
            if attention.match_bias is not None else 0.0)
    c_plus = torch.log(m_g) + torch.log(h_plus)
    c_minus = torch.log(m_g) + torch.log(h_minus)
    logits = torch.cat((bias - beta * c_plus,
                        bias - beta * c_minus,
                        torch.zeros_like(c_plus[..., :1])), dim=-1)
    probabilities = torch.softmax(logits, dim=-1)
    groups = attention.groups
    positive_probability = probabilities[..., :groups].sum(dim=-1)
    negative_probability = probabilities[..., groups:2 * groups].sum(dim=-1)
    out = 4.0 * (positive_probability - negative_probability)
    return out.view(batch, 1, height, width)


def test_direct_evidence_fusion_and_legacy_removed():
    torch.manual_seed(6)
    z0 = torch.randn(2, 1, 4, 4, requires_grad=True)
    evidence = [torch.randn(2, 1, 2, 2, requires_grad=True)
                for _ in range(4)]
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
    output = CASANet._weighted_maps(evidence, weights, (4, 4))
    resized = torch.stack([
        F.interpolate(item, size=(4, 4), mode="bilinear",
                      align_corners=False).float()
        for item in evidence], dim=0)
    assert torch.allclose(
        output, (resized * weights.view(4, 1, 1, 1, 1)).sum(dim=0), atol=1e-6)
    fused = CASANet._weighted_maps(evidence, weights, (4, 4)).float()
    primary = z0.float() + fused
    upstream = torch.randn_like(primary)
    (primary * upstream).sum().backward()
    assert torch.allclose(z0.grad, upstream, atol=1e-5)
    for item in evidence:
        assert item.grad is not None
        assert torch.isfinite(item.grad).all()
        assert item.grad.abs().sum() > 0

    assert not hasattr(CASANet, "_fuse_evidence")
    assert not hasattr(str_dcr, "PlainDecoder")
    assert not hasattr(str_dcr, "build_decoder")
    import model.layers.hyperbolic_attention as attention_module
    assert not hasattr(attention_module, "HyperbolicPairedAttention")
    assert not hasattr(attention_module, "geodesic_content_score")
    old_context = Path(__file__).resolve().parent / "model" / "layers" / "dual_stream_context.py"
    assert not old_context.exists()


def test_model_arms_deploy_guards_and_gradients():
    torch.set_num_threads(4)
    expected = {
        "WO_ATTN": (1_988_943, 1_951_364),
        "R6_QNORM": (1_993_112, 1_955_468),
        "R6_MATCH": (1_993_120, 1_955_476),
        "R6_SCALE": (1_993_124, 1_955_480),
        "ALL": (1_993_124, 1_955_480),
    }
    attention_expected = {
        "R6_QNORM": (4_169, 4_104),
        "R6_MATCH": (4_177, 4_112),
        "R6_SCALE": (4_181, 4_116),
        "ALL": (4_181, 4_116),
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
        assert model.use_attention is (arm != "WO_ATTN")
        assert model.use_joint_attention is (arm != "WO_ATTN")
        assert not hasattr(model, "use_tied_radius")
        assert (model.attention is not None) == (arm != "WO_ATTN")
        assert not hasattr(model, "encoder_fusion")
        assert not hasattr(model, "calibration")
        if model.attention is not None:
            assert isinstance(model.attention, HyperbolicJointAttention)
            trainable, deployable = attention_expected[arm]
            assert sum(p.numel() for p in model.attention.parameters()) == trainable
        assert sum(p.numel() for p in model.fuse.parameters()) == 32_768

        with torch.no_grad():
            logits, auxiliary = model(a, b, return_aux=True)
            protected, auxiliary_default = model(a, b, return_aux=True)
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
            assert auxiliary["evidence_weights"].shape == (4,)
            for key in ("z0", "evidence_mean"):
                assert key in auxiliary, (arm, key)
                assert auxiliary[key].shape == target.shape
            for key in ("evidence_control_mean", "evidence_net_mean"):
                assert key not in auxiliary, (arm, key)
        else:
            assert auxiliary == {}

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
        point = torch.tensor([1.0])
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits, auxiliary = model(a, b, return_aux=True)
            loss, segmentation, guide, evidence_term = training_losses(
                logits, auxiliary, target, ds_weights, guide_weight=0.1,
                evidence_weight=0.2 if arm == "ALL" else 0.0)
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
                    "dual_tar.stages.0.proj_m.weight",
                    "dual_tar.stages.1.proj_c.weight",
                    "dual_tar.stages.1.proj_d.weight",
                    "dual_tar.stages.3.proj_d.weight"]
        if arm != "WO_ATTN":
            required += [
                "attention.proj_m.weight", "attention.proj_d.weight",
                "attention.guide.weight", "attention.prototypes",
                "attention.query_log_radius",
                *[f"attention.norm_m.{i}.weight" for i in range(4)],
                *[f"attention.norm_d.{i}.weight" for i in range(4)]]
        if arm in ("R6_MATCH", "R6_SCALE", "ALL"):
            required += ["attention.match_log_scale", "attention.match_bias"]
        if arm in ("R6_SCALE", "ALL"):
            required += ["attention.scale_logits"]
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
    no_decay_ids = {id(p) for p in optimizer.param_groups[-1]["params"]}
    named = dict(model.named_parameters())
    for name in ("attention.prototypes", "attention.query_log_radius",
                 "attention.match_log_scale", "attention.match_bias",
                 "attention.scale_logits"):
        assert id(named[name]) in no_decay_ids, name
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

    a = torch.randn(1, 3, 128, 128)
    b = torch.randn(1, 3, 128, 128)
    target = torch.randint(0, 2, (1, 1, 128, 128)).float()
    weights = DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"]
    model.eval()
    with torch.no_grad():
        logits, auxiliary = model(a, b, return_aux=True)
        total, segmentation, raw_guide, raw_evidence = training_losses(
            logits, auxiliary, target, weights, guide_weight=0.1,
            evidence_weight=0.2)
        manual_fused = weights[0] * (
            0.8 * binary_segmentation_loss(logits[0], target)
            + 0.2 * binary_segmentation_loss(auxiliary["z0"], target))
        manual_fused += sum(
            weight * binary_segmentation_loss(z, target)
            for z, weight in zip(logits[1:], weights[1:]))
        manual_guide = sum(
            F.binary_cross_entropy_with_logits(
                z, F.adaptive_avg_pool2d(target, z.shape[-2:]))
            for z in auxiliary["guide_logits"])
        manual_evidence = sum(
            F.binary_cross_entropy_with_logits(
                F.interpolate(z, size=target.shape[-2:], mode="bilinear",
                              align_corners=False), target)
            for z in auxiliary["evidence_logits"]) / 4.0
    assert torch.allclose(segmentation, manual_fused, atol=1e-6)
    assert torch.allclose(raw_guide, manual_guide, atol=1e-6)
    assert torch.allclose(raw_evidence, manual_evidence, atol=1e-6)
    assert torch.allclose(total, manual_fused + 0.1 * manual_guide
                          + 0.2 * manual_evidence, atol=1e-6)
    with torch.no_grad():
        total_zero, _, _, _ = training_losses(
            logits, auxiliary, target, weights, guide_weight=0.1,
            evidence_weight=0.0)
    assert torch.allclose(total_zero, manual_fused + 0.1 * manual_guide,
                          atol=1e-6)
    auxiliary_without_evidence = {
        key: value for key, value in auxiliary.items()
        if key != "evidence_logits"}
    total_missing, _, _, evidence_missing = training_losses(
        logits, auxiliary_without_evidence, target, weights,
        guide_weight=0.1, evidence_weight=0.0)
    assert torch.allclose(total_missing, total_zero, atol=1e-6)
    assert float(evidence_missing) == 0.0

    no_attention.eval()
    with torch.no_grad():
        logits_plain, auxiliary_plain = no_attention(a, b, return_aux=True)
        assert auxiliary_plain == {}
        total_plain, seg_plain, guide_plain, evidence_plain = training_losses(
            logits_plain, auxiliary_plain, target, weights, guide_weight=0.1,
            evidence_weight=0.5)
        manual_plain = sum(
            weight * binary_segmentation_loss(z, target)
            for z, weight in zip(logits_plain, weights))
    assert torch.allclose(seg_plain, manual_plain, atol=1e-6)
    assert float(guide_plain) == 0.0 and float(evidence_plain) == 0.0
    assert torch.allclose(total_plain, seg_plain)
    assert torch.allclose(guide_loss((), target), target.new_zeros(()))
    assert torch.allclose(evidence_loss((), target), target.new_zeros(()))

    # L_ev alone must reach the evidence maps and attention parameters.
    torch.manual_seed(21)
    small = HyperbolicJointAttention(
        arm="ALL", channels=4, dim=2, groups=2, scales=4).train()
    small_m = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    small_d = [torch.randn(2, 4, 2, 2) for _ in range(4)]
    small_radii = [torch.rand(2, 1, 2, 2) * 1.5 + 0.1 for _ in range(4)]
    small_target = torch.randint(0, 2, (2, 1, 2, 2)).float()
    small_evidence, small_aux = small(
        small_m, small_d, small_radii, return_aux=True)
    evidence_term = evidence_loss(
        small_aux["evidence_logits"], small_target)
    assert torch.isfinite(evidence_term) and float(evidence_term.detach()) > 0
    evidence_grads = torch.autograd.grad(
        evidence_term, small_aux["evidence_logits"], retain_graph=True)
    assert all(item is not None and torch.isfinite(item).all()
               and float(item.abs().sum()) > 0 for item in evidence_grads)
    evidence_term.backward()
    for name in ("prototypes", "proj_m.weight", "proj_d.weight",
                 "norm_m.0.weight", "norm_d.0.weight",
                 "query_log_radius", "match_log_scale", "match_bias"):
        parameter = dict(small.named_parameters())[name]
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert float(parameter.grad.abs().sum()) > 0, name

    import train_CASA as train_module
    for name in ("evidence_variant_logits", "build_all_calibration",
                 "load_all_calibration_decision", "write_calibration_decision",
                 "inherited_calibration_record"):
        assert not hasattr(train_module, name), name
    assert hasattr(train_module, "evidence_loss")


def test_run6_dataset_recipes_and_training_helpers():
    assert resolve_dataset_name(Path("/data/LEVIR-CD-256")) == "LEVIR-CD-256"
    try:
        resolve_dataset_name(Path("/data/WHU-CD-256"))
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported Run6 dataset accepted")
    assert DEEP_SUPERVISION_WEIGHTS["SYSU-CD-256"] == [1.0, 1.0, 1.0, 1.0]
    assert DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"] == [1.5, 1.0, 1.0, 0.5]
    assert ENCODER_LR_MULT["SYSU-CD-256"] == 0.25
    assert ENCODER_LR_MULT["LEVIR-CD-256"] == 1.0
    assert DATA_PROTOCOL["SYSU-CD-256"]["augmentation_version"] == "run5_v1"
    assert DATA_PROTOCOL["LEVIR-CD-256"]["augmentation_version"] == "run5_v1"
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_kind"] == "foreground_point"

    assert is_better_candidate(0.9, "ema", 0.9, "online") is False
    assert is_better_candidate(0.9, "online", 0.9, "ema") is True
    assert is_better_candidate(0.9, "online", 0.9, "online") is True
    assert is_better_candidate(0.9, "ema", 0.9, "ema") is True

    torch.manual_seed(8)
    module = nn.Linear(2, 2)
    module.register_buffer("counter", torch.tensor(3, dtype=torch.long))
    ema = ModelEMA(module, decay=0.5)
    old_weight = ema.module.weight.detach().clone()
    with torch.no_grad():
        module.weight.add_(1.0)
        module.counter.fill_(7)
    ema.update(module)
    assert torch.allclose(ema.module.weight, 0.5 * old_weight + 0.5 * module.weight)
    assert int(ema.module.counter) == 7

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

    for arm, trainable, deploy in (
            ("R6_QNORM", 4_169, 4_104),
            ("R6_MATCH", 4_177, 4_112),
            ("R6_SCALE", 4_181, 4_116),
            ("ALL", 4_181, 4_116)):
        config = build_module_config(arm)
        assert config["attention"]["type"] == "HyperbolicJointAttention"
        assert config["attention"]["trainable_params"] == trainable
        assert config["attention"]["deploy_params_without_guide"] == deploy
        assert "tied_radius" not in config["attention"]
        assert config["attention"]["match_calibration"] is (
            arm in ("R6_MATCH", "R6_SCALE", "ALL"))
        assert config["attention"]["scale_weights"] is (
            arm in ("R6_SCALE", "ALL"))
        assert config["attention"]["evidence_weight"] == (
            0.1 if arm == "ALL" else 0.0)
        assert config["attention"]["evidence_average"] == (
            "E=sum_s w_s*Up_bilinear(e_s); "
            "equal 1/4 weights on R6_QNORM/R6_MATCH")
        assert config["attention"]["fusion"] == "z=z0+E; no centering, no detach"
        assert config["attention"]["prototype_init"].startswith(
            "Run5-style one-time unit-length initialization")
        readout = config["attention"]["readout"]
        if arm in ("R6_MATCH", "R6_SCALE", "ALL"):
            assert "a_g^pm=exp(bias_s-beta_s*c_g^pm)" in readout
            assert "exp(-c_g^pm)" not in readout.replace(
                "exp(bias_s-beta_s*c_g^pm)", "")
            assert ("beta_s=exp(clamp(match_log_scale_s,-ln4,ln4))"
                    in config["attention"]["matching"])
            assert ("bias_s=2*tanh(match_bias_s/2)"
                    in config["attention"]["matching"])
        else:
            assert "a_g^pm=exp(-c_g^pm)" in readout
            assert "fixed beta_s=1, bias_s=0" in config["attention"]["matching"]
        if arm in ("R6_SCALE", "ALL"):
            assert "w_s=softmax(scale_logits_s), init logits=0" in readout
        else:
            assert "fixed scale weights 1/4" in readout
        assert config["evidence_objective"] == (
            "evidence_bce_mean_four_upsampled_scales"
            if arm == "ALL" else None)
    all_config = build_module_config("ALL")
    assert "combined energy radius r" in all_config["decomposition_s1_s4"]
    assert "two independent 32-ch RMSNorm groups" in all_config["decomposition_s2_s3"]
    assert all_config["decomposition_params"] == 62_851
    geometry = prototype_geometry(torch.randn(4, 8, 3, 16))
    assert "hyperboloid" in geometry["metric"]
    for key in ("key_positive_distance", "key_negative_distance",
                "positive_negative_distance",
                "positive_negative_direction_cosine",
                "key_radius", "positive_radius", "negative_radius"):
        assert len(geometry[key]) == 4
        assert all(len(row) == 8 for row in geometry[key])
        assert all(math.isfinite(value)
                   for row in geometry[key] for value in row)
    assert all(-1.0 <= value <= 1.0
               for row in geometry["positive_negative_direction_cosine"]
               for value in row)
    plain = build_module_config("WO_ATTN")
    assert plain["attention"] is None and plain["guide_objective"] is None
    assert plain["evidence_objective"] is None
    assert plain["requested_evidence_weight"] == 0.0
    assert plain["evidence_weight_source"] == "arm_default"
    default_all = build_module_config("ALL")
    assert default_all["requested_evidence_weight"] == 0.1
    assert default_all["evidence_weight"] == 0.1
    assert default_all["evidence_weight_source"] == "arm_default"
    assert default_all["attention"]["evidence_weight"] == 0.1
    assert "0.1 * mean_s" in default_all["objective"]["evidence"]
    explicit_scale = build_module_config("R6_SCALE", 0.25)
    assert explicit_scale["requested_evidence_weight"] == 0.25
    assert explicit_scale["evidence_weight"] == 0.25
    assert explicit_scale["evidence_weight_source"] == "explicit"
    assert explicit_scale["attention"]["evidence_weight"] == 0.25
    assert "0.25 * mean_s" in explicit_scale["objective"]["evidence"]
    explicit_zero = build_module_config("ALL", 0.0)
    assert explicit_zero["requested_evidence_weight"] == 0.0
    assert explicit_zero["evidence_weight"] == 0.0
    assert explicit_zero["evidence_weight_source"] == "explicit"
    assert explicit_zero["evidence_objective"] is None
    assert explicit_zero["attention"]["evidence_weight"] == 0.0
    assert "0 * mean_s" not in explicit_zero["objective"]["evidence"]
    assert "disabled" in explicit_zero["objective"]["evidence"]
    assert default_all["guide_weight"] == GUIDE_WEIGHT
    assert default_all["attention"]["guide_weight"] == GUIDE_WEIGHT
    assert f"{GUIDE_WEIGHT:g} * sum_s BCE" in default_all["objective"]["guide"]
    explicit_guide_zero = build_module_config("ALL", guide_weight=0.0)
    assert explicit_guide_zero["guide_weight"] == 0.0
    assert explicit_guide_zero["attention"]["guide_weight"] == 0.0
    assert explicit_guide_zero["guide_objective"] is None
    assert "disabled" in explicit_guide_zero["objective"]["guide"]
    assert "guide_weight is 0" in explicit_guide_zero["objective"]["guide"]
    plain_guide = build_module_config("WO_ATTN")
    assert plain_guide["guide_weight"] == 0.0
    assert plain_guide["attention"] is None
    assert "no area guide head" in plain_guide["objective"]["guide"]
    for invalid_guide in (-0.1, float("nan"), float("inf")):
        try:
            build_module_config("ALL", guide_weight=invalid_guide)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid guide weight accepted: {invalid_guide}")
    for invalid_arm, invalid_weight in (
            ("WO_ATTN", 0.1), ("WO_ATTN", 0.0001),
            ("ALL", -0.1), ("ALL", float("nan")),
            ("R6_MATCH", float("inf"))):
        try:
            build_module_config(invalid_arm, invalid_weight)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"invalid evidence weight accepted: {invalid_arm} {invalid_weight}")
    parser = build_parser()
    parsed = parser.parse_args([
        "--dataset-root", "/data/LEVIR-CD-256",
        "--output-dir", "out", "--checkpoint-dir", "ckpt",
        "--pretrained", "weights.pth", "--arm", "ALL",
    ])
    assert parsed.evidence_weight is None
    assert parsed.guide_weight == GUIDE_WEIGHT
    parsed_zero = parser.parse_args([
        "--dataset-root", "/data/LEVIR-CD-256",
        "--output-dir", "out", "--checkpoint-dir", "ckpt",
        "--pretrained", "weights.pth", "--arm", "ALL",
        "--guide-weight", "0",
    ])
    assert parsed_zero.guide_weight == 0.0
    assert build_module_config(parsed.arm, parsed.evidence_weight)[
        "evidence_weight"] == 0.1
    for arm in ARMS:
        config_text = json.dumps(build_module_config(arm)).lower()
        assert "calibration_decision" not in config_text
        assert "evidence_calibration" not in config_text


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
        # A report written at N+1 (or from an interrupted validation) is
        # derived output and must be rebuilt from the N-epoch checkpoint.
        later_counts = copy.deepcopy(counts)
        later_counts["samples"] += 4
        later_counts["crop"]["hit"] += 2
        later_counts["crop"]["original"] += 2
        later_counts["photo"]["shared"] += 2
        later_counts["photo"]["none"] += 2
        write_augmentation_report(
            report_path, later_counts, later_counts["samples"],
            "LEVIR-CD-256")
        restored = restore_resume_augmentation_counts(
            checkpoint, report_path, "LEVIR-CD-256")
        assert restored == expected_counts
        assert read_augmentation_report(
            report_path, "LEVIR-CD-256") == expected_counts
        mismatched = copy.deepcopy(serialized_counts)
        mismatched["samples"] += 1
        try:
            restore_resume_augmentation_counts(
                {"augmentation_counts": mismatched}, report_path, "LEVIR-CD-256")
        except RuntimeError as error:
            assert "invalid augmentation_counts in checkpoint" in str(error)
        else:
            raise AssertionError("invalid checkpoint counts accepted")


def test_run6_review_regressions():
    torch.set_num_threads(4)
    assert restore_last_epoch_val_f1(None) == {"online": None, "ema": None}
    assert restore_last_epoch_val_f1(
        {"online": 0.75, "ema": None}) == {"online": 0.75, "ema": None}
    assert restore_last_epoch_val_f1(
        {"online": 0.0, "ema": 1.0}) == {"online": 0.0, "ema": 1.0}
    for bad in (
            [], "online", {"unknown": 0.5}, {"online": True},
            {"online": float("nan")}, {"ema": 1.1}, {"ema": -0.1},
            {"online": object()}):
        try:
            restore_last_epoch_val_f1(bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"invalid last_epoch_val_f1 accepted: {bad!r}")

    # Non-uniform learned scale weights: compare final z, raw training target
    # and deploy-folded output against explicit formulas after a real step.
    torch.manual_seed(37)
    device = torch.device("cpu")
    a = torch.randn(1, 3, 64, 64)
    b = torch.randn(1, 3, 64, 64)
    target = torch.randint(0, 2, (1, 1, 64, 64)).float()
    if float(target.mean()) < 0.1:
        target[0, 0, :16, :16] = 1.0
    model = CASANet(None, arm="R6_SCALE").train()
    with torch.no_grad():
        model.attention.scale_logits.copy_(
            torch.tensor([-1.4, 0.3, 1.8, 0.1]))
    optimizer = make_optimizer(model, encoder_lr_mult=0.5)
    ds_weights = DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"]
    optimizer.zero_grad(set_to_none=True)
    logits_train, aux_train = model(a, b, return_aux=True)
    total, segmentation, _, evidence_zero = training_losses(
        logits_train, aux_train, target, ds_weights,
        guide_weight=0.1, evidence_weight=0.0)
    manual_segmentation = ds_weights[0] * (
        0.8 * binary_segmentation_loss(logits_train[0], target)
        + 0.2 * binary_segmentation_loss(aux_train["z0"], target))
    manual_segmentation += sum(
        weight * binary_segmentation_loss(logit, target)
        for logit, weight in zip(logits_train[1:], ds_weights[1:]))
    assert torch.allclose(segmentation, manual_segmentation, atol=1e-6)
    assert float(evidence_zero) == 0.0
    total.backward()
    for name in ("scale_logits", "match_log_scale", "match_bias",
                 "prototypes", "query_log_radius"):
        parameter = dict(model.named_parameters())[f"attention.{name}"]
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert float(parameter.grad.abs().sum()) > 0.0, name
    optimizer.step()
    model.eval()
    with torch.no_grad():
        logits, auxiliary = model(a, b, return_aux=True)
        probabilities = model(a, b, return_aux=False)
        weights = auxiliary["evidence_weights"]
        assert weights.shape == (4,)
        assert float((weights.max() - weights.min()).detach()) > 0.05
        assert torch.allclose(
            weights, torch.softmax(model.attention.scale_logits.detach().float(), 0),
            atol=1e-7)
        manual_evidence = sum(
            weights[index] * F.interpolate(
                evidence, size=a.shape[-2:], mode="bilinear",
                align_corners=False)
            for index, evidence in enumerate(auxiliary["evidence_logits"]))
        manual_z = auxiliary["z0"].float() + manual_evidence
        assert torch.allclose(auxiliary["evidence_mean"], manual_evidence, atol=1e-6)
        assert torch.allclose(logits[0], manual_z, atol=1e-6)
        assert torch.allclose(probabilities[0], torch.sigmoid(manual_z), atol=1e-6)
        deploy = copy.deepcopy(model).eval().switch_to_deploy()
        deploy_logits, deploy_aux = deploy(a, b, return_aux=True)
        deploy_weights = torch.softmax(
            deploy.attention.scale_logits.detach().float(), 0)
        manual_deploy_evidence = sum(
            deploy_weights[index] * F.interpolate(
                evidence, size=a.shape[-2:], mode="bilinear",
                align_corners=False)
            for index, evidence in enumerate(deploy_aux["evidence_logits"]))
        manual_deploy_z = deploy_aux["z0"].float() + manual_deploy_evidence
        assert torch.allclose(deploy_aux["evidence_mean"],
                              manual_deploy_evidence, atol=1e-6)
        assert torch.allclose(deploy_logits[0], manual_deploy_z, atol=1e-6)
        deploy_probability = deploy(a, b, return_aux=False)[0]
        assert torch.allclose(deploy_probability,
                              torch.sigmoid(manual_deploy_z), atol=1e-6)
        assert float((deploy_probability - probabilities[0]).abs().max()) < 2e-4
        assert deploy.attention.guide is None
        del deploy
    del model, optimizer

    # Paired diagnostics must use the fixed validation batch and one model.
    torch.manual_seed(53)
    diagnostics_model = CASANet(None, arm="ALL").train()
    stale_image = torch.randn(1, 6, 64, 64)
    with torch.no_grad():
        diagnostics_model(
            stale_image[:, :3], stale_image[:, 3:], return_aux=True)
    fixed_images = torch.randn(2, 6, 64, 64)
    fixed_target = torch.randint(0, 2, (2, 1, 64, 64)).float()
    fixed_images[:, :3, :16, :16] = 1.0
    fixed_batch = (fixed_images, fixed_target)
    was_training = diagnostics_model.training
    was_collect = diagnostics_model.attention.collect_diag
    record = module_diagnostics_record(
        diagnostics_model, "ALL", True, epoch=3, step=120,
        loss_values=dict(total=1.0, segmentation=0.7, guide=0.1, evidence=0.2),
        gradient_state={"unit_test": True}, fixed_batch=fixed_batch,
        device=device, model_kind="online")
    assert record["schema"] == "run6_module_diagnostics_v2"
    assert record["fixed_batch"] == {
        "source": "val_loader_first_batch", "images": 2,
        "recorded_model": "online"}
    paired = record["paired_evidence"]
    assert paired["scope"] == "fixed_val_batch"
    assert paired["model"] == "online" and paired["images"] == 2
    assert paired["batches"] == 1
    assert sum(paired["z0_counts"].values()) == paired["pixels"]
    assert sum(paired["fused_counts"].values()) == paired["pixels"]
    assert set(paired["z0_counts"]) == {"tp", "fp", "fn", "tn"}
    assert set(paired["fused_counts"]) == {"tp", "fp", "fn", "tn"}
    assert set(paired["flips"]) == {
        "tp_to_fn", "fn_to_tp", "fp_to_tn", "tn_to_fp"}
    assert (paired["fused_counts"]["tp"] - paired["z0_counts"]["tp"]
            == paired["flips"]["fn_to_tp"] - paired["flips"]["tp_to_fn"])
    assert (paired["fused_counts"]["fp"] - paired["z0_counts"]["fp"]
            == paired["flips"]["tn_to_fp"] - paired["flips"]["fp_to_tn"])
    assert record["loss"]["source"] == "online_training_epoch_mean"
    for key in ("tn", "tp", "fused_tn", "fused_tp"):
        value = paired["image_mean_counts"][key]
        assert (math.isfinite(value) and 0.0 <= value
                <= paired["pixels"] / paired["images"])
    for key in ("_tp", "_fp", "_fn", "_tn"):
        assert key not in paired["image_mean_counts"]
    assert diagnostics_model.training is was_training
    assert diagnostics_model.attention.collect_diag is was_collect
    fresh = paired_evidence_statistics(
        diagnostics_model, [fixed_batch], device, "online",
        limit_batches=1, collect_attention=True)
    record_attention = record["attention"]
    fresh_attention = fresh["attention_diagnostics"]
    for key in ("attention_entropy", "conditional_entropy",
                "content_probability", "content_balance",
                "evidence_mean", "neutral_probability"):
        left = torch.tensor(record_attention[key], dtype=torch.float64)
        right = torch.tensor(fresh_attention[key], dtype=torch.float64)
        assert left.shape == right.shape
        assert torch.allclose(left, right, atol=1e-7, rtol=1e-7), key
    assert diagnostics_model.training is was_training
    assert diagnostics_model.attention.collect_diag is was_collect
    del diagnostics_model

    # Interrupted diagnostics appends are reconciled against the committed
    # checkpoint epoch: partial rows and post-checkpoint epochs are dropped,
    # while duplicate online/EMA rows keep the last complete payload.
    with tempfile.TemporaryDirectory() as temp_dir:
        diagnostics_path = Path(temp_dir) / "module_diagnostics.jsonl"
        rows = [
            json.dumps({"epoch": 1, "step": 10, "model": "online", "v": 1}),
            json.dumps({"epoch": 1, "step": 10, "model": "ema", "v": 1}),
            json.dumps({"epoch": 1, "step": 10, "model": "online", "v": 2}),
            json.dumps({"epoch": 2, "step": 20, "model": "online", "v": 3}),
        ]
        diagnostics_path.write_text(
            "\n".join(rows) + "\n{\"epoch\": 3, \"step\": 0",
            encoding="utf-8")
        kept = reconcile_module_diagnostics(diagnostics_path, 2)
        assert kept == 2
        parsed = [
            json.loads(line) for line in
            diagnostics_path.read_text(encoding="utf-8").splitlines()]
        assert parsed == [
            {"epoch": 1, "step": 10, "model": "online", "v": 2},
            {"epoch": 1, "step": 10, "model": "ema", "v": 1},
        ]
        assert reconcile_module_diagnostics(diagnostics_path, 2) == 2
        missing = Path(temp_dir) / "missing.jsonl"
        assert reconcile_module_diagnostics(missing, 2) == 0
        try:
            reconcile_module_diagnostics(diagnostics_path, -1)
        except ValueError:
            pass
        else:
            raise AssertionError("negative completed_epochs accepted")

    # Per-image helpers used by formal training and preflight must round-trip
    # through the same npz/manifest interface.
    rows = [(0, 2, 1, 1), (1, 0, 3, 2)]
    table = per_image_cm_array(rows)
    summary = per_image_cm_summary(table)
    assert table.shape == (2, 4)
    assert summary["tp"] == 2 and summary["fp"] == 4 and summary["fn"] == 3
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        dataset_root = root / "data" / "LEVIR-CD-256"
        (dataset_root / "list").mkdir(parents=True)
        (dataset_root / "list" / "test.txt").write_text(
            "a.png\tb.png\tlabel/a.png\n"
            "c.png\td.png\tlabel/c.png\n",
            encoding="utf-8")
        save_per_image_cm(
            root, rows, dataset_root, split="test", batch_size=2, threshold=0.5,
            seed=2334, arm="ALL", selection_split="val",
            evidence_weight=0.1)
        loaded, metadata = load_per_image_cm(root / "per_image_cm.npz")
        assert np.array_equal(loaded, table)
        assert per_image_cm_summary(loaded) == summary
        assert metadata["images"] == 2 and metadata["split"] == "test"
        assert metadata["arm"] == "ALL" and metadata["evidence_weight"] == 0.1
        manifest = {key: key for key in EVALUATION_MANIFEST_REQUIRED}
        write_evaluation_manifest(root / "evaluation_manifest.json", manifest)
        assert json.loads(
            (root / "evaluation_manifest.json").read_text(encoding="utf-8")
        ) == manifest
        incomplete = dict(manifest)
        incomplete.pop("protocol")
        try:
            write_evaluation_manifest(root / "bad.json", incomplete)
        except ValueError as error:
            assert "missing required keys" in str(error)
        else:
            raise AssertionError("incomplete evaluation manifest accepted")


def main():
    test_rms_norm_and_mccd_formula()
    test_dual_tar_modes()
    test_hyperbolic_attention_geometry_and_function()
    test_direct_evidence_fusion_and_legacy_removed()
    test_model_arms_deploy_guards_and_gradients()
    test_optimizer_groups_and_loss()
    test_run6_dataset_recipes_and_training_helpers()
    test_run6_review_regressions()
    test_metrics_and_operating_point()
    test_track_best_selection_and_resume_report_validation()
    print("CASA-DualStream Run6 model tests PASS")


if __name__ == "__main__":
    main()
