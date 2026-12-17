"""Unit tests for the clean CASA-DualStream Run1 model and training loss.

Run from the repository root with:

    python models/test_CASA.py
"""
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model.casa_net import CASANet
from model.dual_tar import MultiScaleDualTAR
from model.layers.dual_stream_context import (
    DualStreamContext,
    DualStreamFusion,
    acosh1p_sq,
    lift,
    paired_geometry_losses,
)
from model.metric_tool import ConfuseMatrixMeter, cm2score
from operating_point import ThresholdCounts
from train_CASA import (
    BASE_LR,
    context_decay_names,
    guide_loss,
    learning_rate,
    make_optimizer,
    training_losses,
    verify_deployment,
)


def test_dual_tar_symmetry_and_gradients():
    torch.manual_seed(1)
    module = MultiScaleDualTAR((24, 32, 96, 320), dim=64)
    assert sum(p.numel() for p in module.parameters()) == 60_928
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in module.modules())

    channels = (24, 32, 96, 320)
    sizes = (64, 32, 16, 8)
    pre = [torch.randn(2, c, s, s) for c, s in zip(channels, sizes)]
    post = [torch.randn(2, c, s, s) for c, s in zip(channels, sizes)]
    for training in (True, False):
        module.train(training)
        m_a, d_a = module(pre, post)
        m_b, d_b = module(post, pre)
        assert len(m_a) == len(d_a) == 4
        assert all(m.shape == (2, 64, s, s) for m, s in zip(m_a, sizes))
        assert all(torch.allclose(x, y, atol=1e-5, rtol=1e-5) for x, y in zip(m_a, m_b))
        assert all(torch.allclose(x, -y, atol=1e-5, rtol=1e-5) for x, y in zip(d_a, d_b))

    loss = sum(x.pow(2).mean() + y.pow(2).mean() for x, y in zip(*module(pre, post)))
    loss.backward()
    for stage in module.stages:
        for layer in (stage.proj_m, stage.proj_d, stage.norm_m, stage.norm_d):
            assert layer.weight.grad is not None
            assert torch.isfinite(layer.weight.grad).all()
            assert layer.weight.grad.abs().sum() > 0


def test_dual_context_noop_geometry_and_gradients():
    torch.manual_seed(2)
    ctx = DualStreamContext(channels=64, heads=1, qk_dim=32, collect_diag=True)
    assert sum(p.numel() for p in ctx.parameters()) == 17_711
    assert ctx.gamma_m.abs().sum() == 0 and ctx.gamma_d.abs().sum() == 0
    assert ctx.gate_m.weight.abs().sum() == 0 and ctx.gate_d.weight.abs().sum() == 0

    sizes = (64, 32, 16, 8)
    m = [torch.randn(2, 64, s, s, requires_grad=True) for s in sizes]
    d = [torch.randn(2, 64, s, s, requires_grad=True) for s in sizes]
    m_out, d_out, aux = ctx(m, d, return_aux=True)
    assert all(torch.equal(x, y) for x, y in zip(m_out, m))
    assert all(torch.equal(x, y) for x, y in zip(d_out, d))
    assert len(aux["guide_logits"]) == 4
    assert all(logit.shape[0] == 2 and logit.shape[1] == 1 for logit in aux["guide_logits"])
    assert set(aux["dual_geom"]) >= {"orth", "sep", "cos2_mean", "sep_dist_mean"}
    assert all(torch.isfinite(x) for x in aux["dual_geom"].values())
    assert len(ctx.diagnostics()) == 15

    # With nonzero residual scale, every replaced/retrievable layer must receive gradient.
    with torch.no_grad():
        for p in list(ctx.gamma_m) + list(ctx.gamma_d):
            p.fill_(1e-3)
    ctx.zero_grad(set_to_none=True)
    target = torch.randint(0, 2, (2, 1, 64, 64)).float()
    m_out, d_out, aux = ctx(m, d, return_aux=True)
    loss = sum(x.pow(2).mean() for x in m_out) + sum(x.pow(2).mean() for x in d_out)
    loss = loss + guide_loss(aux["guide_logits"], target)
    loss = loss + aux["dual_geom"]["orth"] + aux["dual_geom"]["sep"]
    loss.backward()
    assert torch.isfinite(loss)
    names = (
        "guide.weight",
        "proj_q_m.weight", "proj_k_m.weight", "proj_v_m.weight", "proj_o_m.weight",
        "proj_q_d.weight", "proj_k_d.weight", "proj_v_d.weight", "proj_o_d.weight",
        "gate_m.weight", "gate_d.weight",
        "raw_temperature_m", "raw_temperature_d",
        "scale_log_temperature_m", "scale_log_temperature_d",
        "scale_bias_m", "scale_bias_d",
    )
    params = dict(ctx.named_parameters())
    for name in names:
        grad = params[name].grad
        assert grad is not None and torch.isfinite(grad).all(), name
        assert grad.abs().sum() > 0, name
    for i in range(4):
        assert ctx.norm_m[i].weight.grad.abs().sum() > 0
        assert ctx.norm_d[i].weight.grad.abs().sum() > 0
        assert ctx.gamma_m.grad[i].abs().sum() > 0
        assert ctx.gamma_d.grad[i].abs().sum() > 0
    # Inputs receive gradients as well.
    assert all(x.grad is not None and x.grad.abs().sum() > 0 for x in m)
    assert all(x.grad is not None and x.grad.abs().sum() > 0 for x in d)

    diag = ctx.diagnostics()
    assert all(math.isfinite(v) for k, v in diag.items() if isinstance(v, float))
    assert diag["tau_m"][0] > 0 and diag["gamma_norm_m"][0] > 0

    # Raw guide input and two heads are supported.
    raw = DualStreamContext(heads=2, qk_dim=32, guide_input="raw", collect_diag=False)
    raw.train()
    out_m, out_d, aux_raw = raw(m, d, return_aux=True)
    assert len(out_m) == len(out_d) == 4
    assert torch.isfinite(aux_raw["dual_geom"]["orth"])
    try:
        DualStreamContext(heads=3, qk_dim=32)
    except ValueError:
        pass
    else:
        raise AssertionError("expected qk_dim divisibility error")


def test_geometry_functions():
    e0 = torch.tensor([[1.0, 0.0, 0.0]])
    e1 = torch.tensor([[0.0, 1.0, 0.0]])
    orth_same, sep_same, cos_same, _ = paired_geometry_losses(e0, e0, 1.0, 0.5)
    orth_cross, sep_cross, cos_cross, dist_cross = paired_geometry_losses(e0, e1, 1.0, 0.5)
    assert abs(float(orth_same) - 1.0) < 1e-5 and abs(float(cos_same) - 1.0) < 1e-5
    assert abs(float(orth_cross)) < 1e-6 and abs(float(cos_cross)) < 1e-6
    assert float(sep_same) > 0.2 and float(sep_cross) == 0.0
    assert float(dist_cross) > 0.5
    assert float(acosh1p_sq(torch.tensor(0.0))) == 0.0
    point = lift(torch.zeros(1, 1, 2))
    assert torch.allclose(point[..., 0], torch.ones_like(point[..., 0]))
    # Separation is monotone in the margin: smaller margin is easier to satisfy.
    _, sep_tight, _, _ = paired_geometry_losses(e0, e1, 1.0, 1.8)
    _, sep_loose, _, _ = paired_geometry_losses(e0, e1, 1.0, 0.1)
    assert float(sep_tight) >= float(sep_loose)


def test_context_diagnostics_shape_and_auxiliary_detach():
    ctx = DualStreamContext(collect_diag=True)
    m = [torch.randn(1, 64, s * 8, s * 8) for s in ctx.grid_sizes]
    d = [torch.randn(1, 64, s * 8, s * 8) for s in ctx.grid_sizes]
    _, _, aux = ctx(m, d, return_aux=True)
    # Loss terms retain gradients; scalar diagnostics are detached.
    assert not aux["dual_geom"]["cos2_mean"].requires_grad
    assert ctx.last_diag["cos2_mean"] == float(aux["dual_geom"]["cos2_mean"])


def test_model_arms_deploy_and_gradients():
    torch.set_num_threads(4)
    a, b = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
    target = torch.randint(0, 2, (1, 1, 256, 256)).float()
    expected = {}
    for module in ("dualstream", "encoder"):
        for decoder in ("dcr", "plain"):
            torch.manual_seed(3)
            model = CASANet(None, module=module, decoder=decoder).eval()
            if module == "dualstream":
                assert sum(p.numel() for p in model.dual_tar.parameters()) == 60_928
            logits, auxiliary = model(a, b, return_aux=True)
            outputs = model(a, b)
            assert len(logits) == 4 and len(outputs) == 4
            assert all(x.shape == target.shape for x in logits)
            assert all(torch.equal(z.sigmoid(), p) for z, p in zip(logits, outputs))
            assert torch.allclose(model.predict(a, b), outputs[0], atol=1e-6)
            assert all(torch.isfinite(x).all() for x in outputs)
            if module == "dualstream":
                assert len(auxiliary["guide_logits"]) == 4
                assert "dual_geom" in auxiliary
                assert sum(p.numel() for p in model.context.parameters()) == 17_711
                assert sum(p.numel() for p in model.fuse.parameters()) == 32_768
            else:
                assert auxiliary == {}
                assert sum(p.numel() for p in model.encoder_fusion.parameters()) == 60_416
            trainable = sum(p.numel() for p in model.parameters())
            deploy, report = verify_deployment(model, torch.cat((a, b), 1))
            assert report["max_diff"] < 2e-4 and report["binary_disagreement"] == 0
            deployable = sum(p.numel() for p in deploy.parameters())
            if decoder == "dcr":
                assert deployable < trainable
                assert not any(hasattr(m, "dw3") or hasattr(m, "pw1") or hasattr(m, "fuse_c")
                               for m in deploy.decoder.modules())
                assert not any(hasattr(m, "fuse_c") for m in deploy.decoder.modules())
            else:
                assert deployable == trainable
            expected[(module, decoder)] = trainable

    # Replacements must receive gradient in one real training step of each full arm.
    for module, decoder in (("dualstream", "dcr"), ("dualstream", "plain")):
        torch.manual_seed(4)
        model = CASANet(None, module=module, decoder=decoder).train()
        optimizer = make_optimizer(model)
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            logits, auxiliary = model(a.clone().requires_grad_(False),
                                      b.clone().requires_grad_(False), return_aux=True)
            loss, main, auxiliary_loss = training_losses(
                logits, auxiliary, target,
                dict(guide=0.1, orth=0.02, sep=0.02),
            )
            assert torch.isfinite(loss), (module, decoder, step)
            loss.backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters()
                       if p.grad is not None)
            optimizer.step()
        gradients = {n: p.grad for n, p in model.named_parameters()}
        for name in ("dual_tar.stages.0.proj_m.weight", "dual_tar.stages.0.proj_d.weight",
                     "context.guide.weight", "context.proj_q_m.weight",
                     "context.proj_k_m.weight", "context.proj_v_m.weight",
                     "context.proj_o_m.weight", "context.proj_q_d.weight",
                     "context.proj_k_d.weight", "context.proj_v_d.weight",
                     "context.proj_o_d.weight", "context.gate_m.weight",
                     "context.gate_d.weight", "context.norm_m.0.weight",
                     "context.norm_d.0.weight", "context.gamma_m", "context.gamma_d",
                     "fuse.fuse.0.weight", "head.weight"):
            assert gradients[name] is not None and gradients[name].abs().sum() > 0, name
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for n, p in model.named_parameters() if n.startswith("encoder."))
        if decoder == "dcr":
            for name in ("decoder.fuse3.fuse_c.weight", "decoder.block3.dw.dw3.weight",
                         "decoder.block3.pw.pw_main.weight", "decoder.refine.pw.pw_main.weight"):
                assert gradients[name] is not None and gradients[name].abs().sum() > 0, name


def test_optimizer_groups_detail_head_and_loss_terms():
    torch.set_num_threads(4)
    model = CASANet(None, module="dualstream", decoder="dcr", detail_head=True).train()
    optimizer = make_optimizer(model, encoder_lr_mult=0.5)
    assert len(optimizer.param_groups) == 4
    all_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(all_ids) == len(set(all_ids)) == len(list(model.parameters()))
    decay_names = context_decay_names(model)
    for group in optimizer.param_groups:
        assert group["weight_decay"] in (0.0, 1e-4)
        if group["group_name"] == "context_no_decay":
            assert all(name not in decay_names for name, p in model.named_parameters()
                       if id(p) in {id(q) for q in group["params"]})
        if group["group_name"] == "encoder":
            assert group["lr_scale"] == 0.5
        else:
            assert group["lr_scale"] == 1.0

    assert learning_rate(BASE_LR, 0, 1000) == BASE_LR * 0.9 * 1 / 200 + 0.1 * BASE_LR
    assert learning_rate(BASE_LR, 200, 1000) == BASE_LR * (1 - 0.2) ** 0.9
    assert learning_rate(BASE_LR, 1000, 1000) == 0.0

    a, b = torch.randn(1, 3, 256, 256), torch.randn(1, 3, 256, 256)
    target = torch.randint(0, 2, (1, 1, 256, 256)).float()
    logits, auxiliary = model(a, b, return_aux=True)
    assert "detail_logits" in auxiliary and auxiliary["detail_target"] == "area"
    assert auxiliary["detail_logits"].shape == (1, 1, 128, 128)
    loss, main, auxiliary_loss = training_losses(
        logits, auxiliary, target, dict(guide=0.1, orth=0.02, sep=0.02))
    assert torch.allclose(loss, main + auxiliary_loss)
    loss.backward()
    assert model.detail[-1].weight.grad.abs().sum() > 0
    # Guide and both geometry terms are present in the auxiliary objective.
    expected_aux = (0.1 * guide_loss(auxiliary["guide_logits"], target)
                    + 0.02 * auxiliary["dual_geom"]["orth"]
                    + 0.02 * auxiliary["dual_geom"]["sep"])
    assert torch.allclose(auxiliary_loss, expected_aux, atol=1e-6)
    # Detail supervision adds the detail-scale loss to the main objective.
    detail_gt = F.adaptive_avg_pool2d(target, auxiliary["detail_logits"].shape[-2:])
    detail_loss = F.binary_cross_entropy_with_logits(auxiliary["detail_logits"], detail_gt)
    assert torch.isfinite(detail_loss)


def test_metrics_and_operating_point():
    probs = torch.tensor([[[[0.1, 0.49], [0.5, 0.9]]]], dtype=torch.float32)
    truth = torch.tensor([[[[0.0, 0.0], [1.0, 1.0]]]], dtype=torch.float32)
    meter = ConfuseMatrixMeter(n_class=2)
    meter.update_cm(pr=(probs >= 0.5).long().numpy(), gt=truth.numpy())
    scores = meter.get_scores()
    manual_tp = 2.0
    manual_fp = 0.0
    manual_fn = 0.0
    manual_f1 = 2 * manual_tp / (2 * manual_tp + manual_fp + manual_fn)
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
    # Brute-force check one threshold from the curve.
    point = next(p for p in summary["curve"] if abs(p["threshold"] - 0.3) < 1e-6)
    predicted = probs >= 0.3
    gt = truth >= 0.5
    tp = int((predicted & gt).sum())
    fp = int((predicted & ~gt).sum())
    fn = int((~predicted & gt).sum())
    assert (point["tp"], point["fp"], point["fn"]) == (tp, fp, fn)
    assert abs(point["recall"] - tp / max(tp + fn, 1)) < 1e-9


def main():
    test_dual_tar_symmetry_and_gradients()
    test_dual_context_noop_geometry_and_gradients()
    test_geometry_functions()
    test_context_diagnostics_shape_and_auxiliary_detach()
    test_model_arms_deploy_and_gradients()
    test_optimizer_groups_detail_head_and_loss_terms()
    test_metrics_and_operating_point()
    print("CASA-DualStream model tests PASS")


if __name__ == "__main__":
    main()
