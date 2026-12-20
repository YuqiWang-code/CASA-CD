"""Unit tests for CASA-DualStream Run3.

Run from the repository root with:

    python models/test_CASA.py
"""
import copy
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import str_dcr
from model.casa_net import ARMS, CASANet
from model.dual_tar import (
    MCCDDecompositionStage,
    MultiScaleDualTAR,
    PlainDualDecompositionStage,
    RMSNorm,
    mccd_terms,
)
from model.layers.hyperbolic_attention import (
    HyperbolicPairedAttention,
    lorentz_distance,
    lorentz_lift,
)
from model.metric_tool import ConfuseMatrixMeter
from operating_point import ThresholdCounts
from train_CASA import (
    BASE_LR,
    attention_decay_names,
    evidence_loss,
    guide_loss,
    learning_rate,
    make_optimizer,
    training_losses,
    update_learning_rate,
    verify_deployment,
)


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

    stage = MCCDDecompositionStage(in_channels=2, dim=8)
    content = torch.cat((stage.proj_c(c), stage.proj_r(r)), dim=1)
    difference = torch.cat((stage.proj_d(d), stage.proj_p(p)), dim=1)
    expected_m, expected_d = stage.norm_m(content), stage.norm_d(difference)
    actual_m, actual_d = stage(a, b)
    assert torch.allclose(actual_m, expected_m, atol=1e-6)
    assert torch.allclose(actual_d, expected_d, atol=1e-6)
    control_m, control_d = stage.plain_control(a, b)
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
        expected_gates = torch.tensor([0.25, 0.45, 0.80])
        assert torch.allclose(gates, expected_gates, atol=1e-6)
        check = torch.randn(1, 64, 5, 5)
        for conv in module.align_convs:
            assert conv.groups == 64 and conv.kernel_size == (3, 3)
            assert torch.allclose(conv(check), check, atol=1e-6)
        for index, stage in enumerate(module.stages):
            want_mccd = use_mccd and index in (1, 2)
            assert isinstance(stage, MCCDDecompositionStage) == want_mccd
            if not want_mccd:
                assert isinstance(stage, PlainDualDecompositionStage)

        m_a, d_a = module(pre, post)
        m_b, d_b = module(post, pre)
        assert len(m_a) == len(d_a) == 4
        assert all(m.shape == (2, 64, s, s) for m, s in zip(m_a, sizes))
        assert all(torch.allclose(x, y, atol=1e-5, rtol=1e-5)
                   for x, y in zip(m_a, m_b))
        assert all(torch.allclose(x, -y, atol=1e-5, rtol=1e-5)
                   for x, y in zip(d_a, d_b))

        module.zero_grad(set_to_none=True)
        loss = sum(x.pow(2).mean() + y.pow(2).mean() for x, y in zip(*(m_a, d_a)))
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


def _attention_manual(attention, m_list, d_list, index):
    m_hat = attention.norm_m[index](m_list[index])
    d_hat = attention.norm_d[index](d_list[index])
    scale = torch.exp(attention.proj_log_scale[index].float())
    u = attention.proj_m(m_hat.float()) * scale[0]
    v = attention.proj_d(d_hat.float()).abs() * scale[1]
    batch, _, height, width = u.shape
    q = lorentz_lift(u.flatten(2).transpose(1, 2))
    x = lorentz_lift(v.flatten(2).transpose(1, 2))
    raw_anchors = attention.anchors[index].float()
    directions = raw_anchors / raw_anchors.norm(
        dim=-1, keepdim=True).clamp_min(1e-8)
    anchors = lorentz_lift(
        directions * torch.exp(attention.anchor_log_radius[index].float()))

    keys = anchors[:, 0]
    positive = anchors[:, 1]
    negative = anchors[:, 2]

    def distance(a, b):
        return (a[..., :1] * b[:, 0].view(1, 1, -1)
                - torch.einsum("bnd,gd->bng", a[..., 1:], b[:, 1:]))

    logits = -(distance(q, keys) - 1.0) / attention.temperature
    alpha = torch.softmax(logits, dim=-1)
    plus = distance(x, positive)
    minus = distance(x, negative)
    contrast = (minus - plus) / (minus + plus)
    evidence = (alpha * contrast).sum(dim=-1).view(batch, 1, height, width)
    calibrated = (
        torch.exp(attention.evidence_log_scale[index].float()) * evidence
        + attention.evidence_bias[index].float())
    return calibrated, attention.guide(d_hat.abs())


def test_hyperbolic_attention_geometry_and_function():
    torch.manual_seed(2)
    point = torch.randn(2, 5, 3)
    lifted = lorentz_lift(point)
    assert lifted.shape == (2, 5, 4)
    assert torch.allclose(
        lifted[..., 0], torch.sqrt(1.0 + point.pow(2).sum(dim=-1)))
    assert torch.allclose(lorentz_distance(lifted, lifted), torch.ones(2, 5), atol=1e-5)
    other = lorentz_lift(torch.randn(2, 5, 3))
    assert torch.allclose(lorentz_distance(lifted, other),
                          lorentz_distance(other, lifted), atol=1e-5)
    assert (lorentz_distance(lifted, other) >= 1.0).all()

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
    evidence, auxiliary = small(m, d, return_aux=True)
    assert len(evidence) == 4 and len(auxiliary["guide_logits"]) == 4
    assert len(auxiliary["evidence_logits"]) == 4
    assert all(e.shape == (2, 1, 2, 2) for e in evidence)
    assert all(g.shape == (2, 1, 2, 2) for g in auxiliary["guide_logits"])
    assert all(torch.isfinite(e).all() for e in evidence)
    for index in range(4):
        expected_e, expected_g = _attention_manual(small, m, d, index)
        assert torch.allclose(evidence[index], expected_e, atol=1e-6)
        assert torch.allclose(auxiliary["guide_logits"][index], expected_g, atol=1e-6)

    swapped, _ = small(m, [-item for item in d], return_aux=True)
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
    target = torch.randint(0, 2, (1, 1, 64, 64)).float()
    evidence, auxiliary = full(m, d, return_aux=True)
    loss = sum(e.pow(2).mean() for e in evidence)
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
    with torch.no_grad():
        reference, _ = full(m, d, return_aux=True)
        deploy = copy.deepcopy(full).eval().switch_to_deploy()
        assert sum(p.numel() for p in deploy.parameters()) == 4_116
        assert deploy.guide is None
        deployed, auxiliary_deploy = deploy(m, d, return_aux=True)
        assert "guide_logits" not in auxiliary_deploy
        assert all(torch.equal(a, b) for a, b in zip(reference, deployed))
        assert deploy.switch_to_deploy() is deploy
        assert sum(p.numel() for p in deploy.parameters()) == 4_116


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
        "ALL": (1_993_124, 1_955_480),
        "WO_ATTN": (1_988_943, 1_951_364),
        "WO_MCCD": (1_993_124, 1_955_480),
        "BASE": (1_953_740, 1_916_161),
    }
    a = torch.randn(1, 3, 128, 128)
    b = torch.randn(1, 3, 128, 128)
    target = torch.randint(0, 2, (1, 1, 128, 128)).float()

    for arm in ARMS:
        torch.manual_seed(3)
        model = CASANet(None, arm=arm).eval()
        assert sum(p.numel() for p in model.parameters()) == expected[arm][0]
        assert model.arm == arm
        assert (model.attention is not None) == (arm in ("ALL", "WO_MCCD"))
        assert (model.dual_tar is not None) == (arm != "BASE")
        if model.dual_tar is not None:
            assert not any(isinstance(m, torch.nn.BatchNorm2d)
                           for m in model.dual_tar.modules())
        if model.attention is not None:
            assert not any(isinstance(m, torch.nn.BatchNorm2d)
                           for m in model.attention.modules())
            assert sum(p.numel() for p in model.attention.parameters()) == 4_181
        if arm == "BASE":
            assert sum(p.numel() for p in model.encoder_fusion.parameters()) == 60_416
        else:
            assert sum(p.numel() for p in model.fuse.parameters()) == 32_768

        with torch.no_grad():
            logits, auxiliary = model(a, b, return_aux=True)
            outputs = model(a, b)
            prediction = model.predict(a, b)
        assert len(logits) == 4 and len(outputs) == 4
        assert all(x.shape == target.shape for x in logits)
        assert all(torch.isfinite(x).all() for x in outputs)
        assert all(torch.equal(z.sigmoid(), p) for z, p in zip(logits, outputs))
        assert torch.allclose(prediction, outputs[0], atol=1e-6)
        if model.attention is not None:
            assert len(auxiliary["guide_logits"]) == 4
            assert len(auxiliary["evidence_logits"]) == 4
            assert all(g.shape[1] == 1 for g in auxiliary["guide_logits"])
        else:
            assert auxiliary == {}

        # No-op guards: with identical weights, the added branch must change logits.
        with torch.no_grad():
            if model.attention is not None:
                control = copy.deepcopy(model)
                control.attention = None
                changed = control(a, b, return_aux=True)[0][0]
                assert float((logits[0] - changed).abs().max()) > 1e-4, arm
                del control
            if model.dual_tar is not None and arm in ("ALL", "WO_ATTN"):
                control = copy.deepcopy(model)
                for stage in control.dual_tar.stages:
                    if isinstance(stage, MCCDDecompositionStage):
                        stage.forward = stage.plain_control
                changed = control(a, b, return_aux=True)[0][0]
                assert float((logits[0] - changed).abs().max()) > 1e-4, arm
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

    torch.manual_seed(3)
    all_model = CASANet(None, arm="ALL").eval()
    torch.manual_seed(3)
    plain_mccd_model = CASANet(None, arm="WO_MCCD").eval()
    with torch.no_grad():
        all_output = all_model(a, b, return_aux=True)[0][0]
        plain_output = plain_mccd_model(a, b, return_aux=True)[0][0]
    assert float((all_output - plain_output).abs().max()) > 1e-4
    del all_model, plain_mccd_model

    # Every replaced branch must receive nonzero finite gradients in a real step.
    for arm in ARMS:
        torch.manual_seed(4)
        model = CASANet(None, arm=arm).train()
        optimizer = make_optimizer(model, encoder_lr_mult=0.5)
        attention_on = arm in ("ALL", "WO_MCCD")
        active = {"guide": 0.1 if attention_on else 0.0,
                  "evidence": 0.1 if attention_on else 0.0}
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits, auxiliary = model(a, b, return_aux=True)
            loss, main, auxiliary_loss = training_losses(
                logits, auxiliary, target, active)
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
                    "decoder.refine.pw.pw_main.weight"]
        if arm == "BASE":
            required += ["encoder_fusion.projections.0.weight",
                         "encoder_fusion.projections.3.weight"]
        else:
            required += ["fuse.fuse.0.weight", "fuse.fuse.3.weight"]
            required += [
                "dual_tar.prop_gate_logits",
                *[f"dual_tar.prop_norms.{i}.weight" for i in range(3)],
                *[f"dual_tar.align_convs.{i}.weight" for i in range(3)],
            ]
            if arm in ("ALL", "WO_ATTN"):
                required += [
                    "dual_tar.stages.0.proj_m.weight",
                    "dual_tar.stages.1.proj_c.weight",
                    "dual_tar.stages.1.proj_r.weight",
                    "dual_tar.stages.1.proj_d.weight",
                    "dual_tar.stages.1.proj_p.weight",
                    "dual_tar.stages.2.norm_m.weight",
                    "dual_tar.stages.3.proj_d.weight",
                ]
            else:
                required += [
                    f"dual_tar.stages.{i}.proj_m.weight" for i in range(4)
                ] + [f"dual_tar.stages.{i}.norm_d.weight" for i in range(4)]
            if arm in ("ALL", "WO_MCCD"):
                required += [
                    "attention.proj_m.weight", "attention.proj_d.weight",
                    "attention.anchors", "attention.guide.weight",
                    "attention.guide.bias",
                    "attention.anchor_log_radius", "attention.proj_log_scale",
                    "attention.evidence_log_scale", "attention.evidence_bias",
                ]
                required += [f"attention.norm_m.{i}.weight" for i in range(4)]
                required += [f"attention.norm_d.{i}.weight" for i in range(4)]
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
            assert all(group["weight_decay"] == 0.0 for _ in [0])
    update_learning_rate(optimizer, 0.001)
    for group in optimizer.param_groups:
        assert group["lr"] == 0.001 * group["lr_scale"]

    assert learning_rate(BASE_LR, 0, 1000) == BASE_LR * 0.9 * 1 / 200 + 0.1 * BASE_LR
    assert learning_rate(BASE_LR, 200, 1000) == BASE_LR * (1 - 0.2) ** 0.9
    assert learning_rate(BASE_LR, 1000, 1000) == 0.0

    base = CASANet(None, arm="BASE").train()
    base_opt = make_optimizer(base)
    base_ids = [id(p) for g in base_opt.param_groups for p in g["params"]]
    assert len(base_ids) == len(set(base_ids)) == len(list(base.parameters()))
    assert all(len(g["params"]) == 0 for g in base_opt.param_groups
               if g["group_name"].startswith("attention"))

    a = torch.randn(1, 3, 128, 128)
    b = torch.randn(1, 3, 128, 128)
    target = torch.randint(0, 2, (1, 1, 128, 128)).float()
    model.eval()
    with torch.no_grad():
        logits, auxiliary = model(a, b, return_aux=True)
        total, main, auxiliary_loss = training_losses(
            logits, auxiliary, target, {"guide": 0.1, "evidence": 0.1})
    expected_auxiliary = (
        0.1 * guide_loss(auxiliary["guide_logits"], target)
        + 0.1 * evidence_loss(auxiliary["evidence_logits"], target))
    assert torch.allclose(total, main + auxiliary_loss)
    assert torch.allclose(auxiliary_loss, expected_auxiliary, atol=1e-6)
    manual_evidence = target.new_zeros(())
    for z in auxiliary["evidence_logits"]:
        y = F.adaptive_avg_pool2d(target, z.shape[-2:])
        probability = z.sigmoid()
        dice = (2 * (probability * y).sum() + 1e-5) / (
            probability.sum() + y.sum() + 1e-5)
        manual_evidence = manual_evidence + (
            F.binary_cross_entropy_with_logits(z, y) + 1 - dice)
    manual_evidence = manual_evidence / len(auxiliary["evidence_logits"])
    assert torch.allclose(
        evidence_loss(auxiliary["evidence_logits"], target),
        manual_evidence, atol=1e-6)

    base.eval()
    with torch.no_grad():
        logits_base, auxiliary_base = base(a, b, return_aux=True)
        assert auxiliary_base == {}
        total_base, main_base, auxiliary_base_loss = training_losses(
            logits_base, auxiliary_base, target,
            {"guide": 0.0, "evidence": 0.0})
    assert float(auxiliary_base_loss) == 0.0
    assert torch.allclose(total_base, main_base)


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


def main():
    test_rms_norm_and_mccd_formula()
    test_dual_tar_modes()
    test_hyperbolic_attention_geometry_and_function()
    test_direct_evidence_fusion_and_legacy_removed()
    test_model_arms_deploy_guards_and_gradients()
    test_optimizer_groups_and_loss()
    test_metrics_and_operating_point()
    print("CASA-DualStream Run3 model tests PASS")


if __name__ == "__main__":
    main()
