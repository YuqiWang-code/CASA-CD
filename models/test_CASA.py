"""Structural and objective tests for the CASA-DualStream Run7 tree."""
import copy
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_CASA as T
from model.casa_net import ARM_INTERACTION_MODE, ARMS, CASANet
from model.dual_tar import mccd_terms
from model.temporal_interaction import (
    TemporalInteraction,
    bounded_norm_map,
    unit_last_dim,
)


PARAM_TARGETS = {
    "B": (1_988_943, 1_951_364),
    "L": (2_052_687, 2_015_108),
    "E": (2_058_831, 2_021_252),
    "H": (2_058_831, 2_021_252),
}


def _count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def test_parameter_counts_and_arm_config():
    for arm, expected in PARAM_TARGETS.items():
        model = CASANet(None, arm=arm).eval()
        assert _count(model) == expected[0], (arm, _count(model))
        assert ("s2" in model.interactions) == (arm != "B")
        assert ("s3" in model.interactions) == (arm != "B")
        for interaction in model.interactions.values():
            assert interaction.mode == ARM_INTERACTION_MODE[arm]
        model.switch_to_deploy()
        assert _count(model) == expected[1], (arm, _count(model))
    try:
        CASANet(None, arm="WO_ATTN")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown Run7 arm accepted")
    config_b = T.build_module_config("B")
    assert config_b["interaction_stages"] == []
    assert config_b["rank_objective"] is None
    assert config_b["loss_objective"] == T.SEGMENTATION_OBJECTIVE
    config_h = T.build_module_config("H", 0.05)
    assert config_h["interaction_mode"] == "hyperbolic"
    assert config_h["interaction_stages"] == ["s2", "s3"]
    assert config_h["geometry"] == "lorentz_parallel_transport_curvature_-1"
    assert config_h["curvature"] == -1
    assert config_h["rank_weight"] == 0.05
    assert config_h["rank_objective"] == T.RANK_OBJECTIVE
    assert config_h["loss_objective"] == T.LOSS_OBJECTIVE
    assert "L_ev" not in str(config_h)
    config_e = T.build_module_config("E", 0.0)
    assert config_e["geometry"] == "euclidean" and config_e["curvature"] == 0
    assert T.build_module_config("L")["retrieval"] is False
    for bad_arm in ("ALL", "R6_SCALE", "X"):
        try:
            T.build_module_config(bad_arm)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"invalid arm accepted: {bad_arm!r}")
    for bad_weight in (-0.1, float("nan"), float("inf")):
        try:
            T.build_module_config("H", bad_weight)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid rank weight accepted: {bad_weight!r}")


def test_shared_initialization_and_interaction_seed():
    torch.manual_seed(123)
    base = CASANet(None, arm="B", interaction_seed=9).eval()

    torch.manual_seed(123)
    shared = CASANet(None, arm="L", interaction_seed=9).eval()
    base_state = base.state_dict()
    shared_state = shared.state_dict()
    shared_prefixes = tuple(
        key for key in base_state if not key.startswith("interactions."))
    assert shared_prefixes
    for key in shared_prefixes:
        assert torch.equal(base_state[key], shared_state[key]), key

    torch.manual_seed(123)
    other_seed = CASANet(None, arm="L", interaction_seed=10).eval()
    other_state = other_seed.state_dict()
    for key in shared_prefixes:
        assert torch.equal(base_state[key], other_state[key]), key
    assert any(
        not torch.equal(shared_state[key], other_state[key])
        for key in shared_state if key.startswith("interactions."))
    # E/H consume extra RNG state for w_m/w_ctx; per-stage forked seeds must
    # keep all common S2/S3 interaction parameters identical at construction.
    states = {"L": shared_state}
    for other_arm in ("E", "H"):
        torch.manual_seed(123)
        other = CASANet(None, arm=other_arm, interaction_seed=9).eval()
        states[other_arm] = other.state_dict()
    for left_arm, right_arm in (("L", "E"), ("L", "H"), ("E", "H")):
        for stage in ("s2", "s3"):
            prefix = f"interactions.{stage}."
            left = {key[len(prefix):]: value
                    for key, value in states[left_arm].items()
                    if key.startswith(prefix)}
            right = {key[len(prefix):]: value
                     for key, value in states[right_arm].items()
                     if key.startswith(prefix)}
            common = set(left) & set(right)
            assert {"phi1.conv.weight", "phi3.conv.weight",
                    "w_loc.weight"} <= common
            for key in sorted(common):
                assert torch.equal(left[key], right[key]), (
                    left_arm, right_arm, stage, key)
            if (left_arm, right_arm) == ("E", "H"):
                assert {"w_m.weight", "w_ctx.weight"} <= common


def test_initial_output_and_update_gradients():
    torch.manual_seed(77)
    base = CASANet(None, arm="B", interaction_seed=5).eval()
    x = torch.randn(1, 6, 32, 32)
    with torch.no_grad():
        reference = base(x[:, :3], x[:, 3:])
    for arm in ("L", "E", "H"):
        torch.manual_seed(77)
        model = CASANet(None, arm=arm, interaction_seed=5).eval()
        with torch.no_grad():
            outputs = model(x[:, :3], x[:, 3:])
        for a, b in zip(outputs, reference):
            assert torch.allclose(a, b, atol=1e-7, rtol=0.0), arm

    for mode in ("local", "euclidean", "hyperbolic"):
        torch.manual_seed(21)
        interaction = TemporalInteraction(32, mode=mode).train()
        a = torch.randn(4, 32, 12, 12)
        b = torch.randn(4, 32, 12, 12)
        grad_a = torch.randn(4, 32, 12, 12)
        grad_b = torch.randn(4, 32, 12, 12)
        optimizer = torch.optim.AdamW(interaction.parameters(), lr=0.05)
        before = [p.detach().clone() for p in interaction.parameters()]
        out_a, out_b = interaction(a, b)
        loss = (out_a * grad_a).sum() + (out_b * grad_b).sum()
        loss.backward()
        assert interaction.w_loc.weight.grad is not None
        assert torch.count_nonzero(interaction.w_loc.weight.grad) > 0
        optimizer.step()
        after = [p.detach() for p in interaction.parameters()]
        assert any(not torch.equal(x0, x1) for x0, x1 in zip(before, after))
        optimizer.zero_grad()
        out_a2, out_b2 = interaction(a, b)
        loss2 = (out_a2 * grad_a).sum() + (out_b2 * grad_b).sum()
        loss2.backward()
        for name, parameter in interaction.named_parameters():
            if not parameter.requires_grad:
                continue
            assert parameter.grad is not None, (mode, name)
            assert torch.count_nonzero(parameter.grad) > 0, (mode, name)
        changed = torch.max((out_a2 - out_a).abs()).item()
        assert changed > 0.0, f"{mode} interaction update did not change output"


def test_temporal_interaction_symmetry_and_geometry():
    torch.manual_seed(3)
    local = TemporalInteraction(32, mode="local").eval()
    with torch.no_grad():
        nn.init.normal_(local.w_loc.weight, std=0.02)
    a = torch.randn(2, 32, 16, 16)
    b = torch.randn(2, 32, 16, 16)
    with torch.no_grad():
        out_a, out_b = local(a, b)
        swapped = local(b, a)
        same = local(a, a)
    assert torch.allclose(out_a, swapped[1], atol=1e-6)
    assert torch.allclose(out_b, swapped[0], atol=1e-6)
    assert torch.equal(same[0], a) and torch.equal(same[1], a)
    assert torch.allclose(0.5 * (out_a + out_b), 0.5 * (a + b), atol=1e-6)
    assert torch.allclose(out_a - out_b, a - b + 2 * (out_a - a), atol=1e-6)

    zero = torch.zeros(2, 3)
    assert torch.equal(unit_last_dim(zero), zero)
    zero_grad = zero.clone().requires_grad_(True)
    unit_last_dim(zero_grad).sum().backward()
    assert zero_grad.grad is not None
    assert torch.isfinite(zero_grad.grad).all()
    unit = unit_last_dim(torch.tensor([[3.0, 4.0, 0.0]]))
    assert torch.allclose(unit.norm(dim=-1), torch.ones(1))
    bounded = bounded_norm_map(torch.tensor([[3.0, 4.0]]))
    assert torch.allclose(bounded, torch.tensor([[6.0, 8.0]]) / math.sqrt(29.0))

    # Documented single-vector transport check: p=(0,1), k=d=(1,0).
    p = torch.zeros(1, 1, 4, 8)
    k = torch.zeros(1, 1, 4, 8)
    d = torch.zeros(1, 1, 4, 8)
    p[0, 0, 0, 1] = 1.0
    k[0, 0, 0, 0] = 1.0
    d[0, 0, 0, 0] = 1.0
    alpha = torch.zeros(1, 4, 1, 1)
    alpha[0, 0, 0, 0] = 1.0
    u_h = TemporalInteraction._aggregate_hyperbolic(
        p, k, d, alpha, 1, 1, curvature=1.0)
    u_e = TemporalInteraction._aggregate_euclidean(alpha, d, 1, 1)
    expected = torch.tensor([2.0 * math.sqrt(2.0) / 3.0, -1.0 / 3.0])
    assert torch.allclose(u_h[0, :2, 0, 0], expected, atol=1e-5)
    assert torch.allclose(u_h.norm(), u_e.norm(), atol=1e-5)

    # General alpha: curvature 0 reproduces E; curvature 1 differs, and a
    # single transported tangent vector conserves its norm.
    torch.manual_seed(8)
    p = torch.randn(1, 4, 4, 8)
    k = torch.randn(1, 3, 4, 8)
    values = torch.randn(1, 3, 4, 8)
    alpha_soft = torch.softmax(torch.randn(1, 4, 4, 3), dim=-1)
    e = TemporalInteraction._aggregate_euclidean(alpha_soft, values, 2, 2)
    h0 = TemporalInteraction._aggregate_hyperbolic(
        p, k, values, alpha_soft, 2, 2, curvature=0.0)
    h1 = TemporalInteraction._aggregate_hyperbolic(
        p, k, values, alpha_soft, 2, 2, curvature=1.0)
    assert torch.allclose(h0, e, atol=1e-6)
    assert not torch.allclose(h1, e, atol=1e-4)
    one_key_p = torch.randn(1, 1, 4, 8)
    one_key_k = torch.randn(1, 1,4, 8)
    one_key_d = torch.randn(1, 1, 4, 8)
    one_alpha = torch.ones(1, 4, 1, 1)
    moved = TemporalInteraction._aggregate_hyperbolic(
        one_key_p, one_key_k, one_key_d, one_alpha, 1, 1, curvature=1.0)
    euclid = TemporalInteraction._aggregate_euclidean(
        one_alpha, one_key_d, 1, 1)
    assert torch.allclose(moved.norm(), euclid.norm(), atol=1e-5)

    # E and H with identical weights use the same alpha but aggregate values
    # differently.
    torch.manual_seed(11)
    e_model = TemporalInteraction(32, mode="euclidean").eval()
    h_model = TemporalInteraction(32, mode="hyperbolic").eval()
    with torch.no_grad():
        nn.init.normal_(e_model.w_loc.weight, std=0.05)
        nn.init.normal_(e_model.w_ctx.weight, std=0.05)
        nn.init.normal_(e_model.w_m.weight, std=0.05)
    h_model.load_state_dict(e_model.state_dict(), strict=True)
    a = torch.randn(2, 32, 16, 16)
    b = torch.randn(2, 32, 16, 16)
    with torch.no_grad():
        e_a, e_b = e_model(a, b)
        h_a, h_b = h_model(a, b)
        # Restricting content bases to the origin must reproduce E exactly.
        p_e = e_model._local(a, b)[0]
        v_e = e_model._local(a, b)[1]
        p, k_value, d_value, alpha, h, w = e_model._alpha_and_values(p_e, v_e)
        h_at_origin = TemporalInteraction._aggregate_hyperbolic(
            torch.zeros_like(p), torch.zeros_like(k_value), d_value, alpha,
            h, w, curvature=1.0)
        e_aggregate = e_model._aggregate_euclidean(alpha, d_value, h, w)
        assert torch.allclose(h_at_origin, e_aggregate, atol=1e-5)
    assert torch.max((e_a - h_a).abs()).item() > 1e-6
    assert torch.max((e_b - h_b).abs()).item() > 1e-6


def test_mccd_terms_and_fold_smoke():
    pre = torch.tensor([[-2.0, -0.5, 1.0, 3.0]])
    post = torch.tensor([[-0.5, 1.0, 2.0, 0.0]])
    m, d, p, c, r = mccd_terms(pre, post)
    assert torch.allclose(m, 0.5 * (pre + post))
    assert torch.allclose(d, pre - post)
    assert torch.allclose(p, pre.abs() - post.abs())
    assert torch.allclose(c, torch.sign(m) * F.relu(m.abs() - 0.5 * d.abs()))
    assert torch.allclose(r, m - c)

    from model.dual_tar import MultiScaleDualTAR
    dual = MultiScaleDualTAR().eval()
    probe = torch.randn(2, 64, 8, 8)
    with torch.no_grad():
        for conv in dual.align_convs:
            assert torch.all(conv.weight[:, 0, 1, 1] == 1.0)
            assert torch.count_nonzero(conv.weight[:, 0, 1, 1] - 1.0) == 0
            assert torch.allclose(conv(probe), probe, atol=1e-6, rtol=0.0)

    torch.manual_seed(31)
    x = torch.randn(2, 6, 32, 32)
    for arm in ("B", "L", "E", "H"):
        model = CASANet(None, arm=arm).eval()
        model.train()
        with torch.no_grad():
            model(x[:, :3], x[:, 3:])
        model.eval()
        deploy, report = T.verify_deployment(model, x)
        assert report["tolerance"] == 2e-4
        assert report["max_diff"] <= 2e-4
        assert report["binary_disagreement"] == 0
        with torch.no_grad():
            y = model(x[:, :3], x[:, 3:])
            z = deploy(x[:, :3], x[:, 3:])
        assert all(torch.isfinite(output).all() for output in y)
        assert max(float((a - b).abs().max()) for a, b in zip(y, z)) <= 2e-4
        # Deployment switch is idempotent and does not remove live parameters.
        deploy.switch_to_deploy()
        assert sum(p.numel() for p in deploy.parameters()) == PARAM_TARGETS[arm][1]


def test_deployment_fold_preserves_device_and_dtype():
    from model.str_reparam import RepDW3, RepPW1x1, RepPairFuse1x1
    from model.temporal_interaction import ConvBNSiLU

    modules = (
        ("ConvBNSiLU", ConvBNSiLU(4, 4, 1)),
        ("RepDW3", RepDW3(4)),
        ("RepPW1x1", RepPW1x1(4)),
        ("RepPairFuse1x1", RepPairFuse1x1(4)),
    )
    for name, module in modules:
        module = module.to(device="meta")
        module.switch_to_deploy()
        parameters = list(module.parameters())
        assert parameters, name
        assert all(parameter.device.type == "meta"
                   and parameter.dtype == torch.float32
                   for parameter in parameters), name
        count = len(parameters)
        module.switch_to_deploy()
        assert len(list(module.parameters())) == count, name


def test_rank_loss_and_training_losses():
    # 8x8 grid cells: 20 positive candidates (only the lowest 16 selected),
    # 20 negative candidates (only the highest 16 selected), 24 neutral.
    scores = torch.zeros(8, 8)
    ratios = torch.full((8, 8), 0.5)
    flat_scores = scores.view(-1)
    flat_ratios = ratios.view(-1)
    positive_values = torch.arange(20, dtype=torch.float32)
    negative_values = torch.arange(100, 80, -1, dtype=torch.float32)
    flat_scores[:20] = positive_values
    flat_scores[20:40] = negative_values
    flat_scores[40:] = 1000.0
    flat_ratios[:20] = 1.0
    flat_ratios[20:40] = 0.0
    logits = (
        scores.repeat_interleave(8, 0)
        .repeat_interleave(8, 1)[None, None])
    target = (
        ratios.repeat_interleave(8, 0)
        .repeat_interleave(8, 1)[None, None])
    value = T.ranking_loss(logits, target)
    picked_pos = positive_values[:16]
    picked_neg = negative_values[:16]
    expected = F.softplus(
        picked_neg[:, None] - picked_pos[None, :]).mean()
    assert torch.allclose(value, expected, atol=1e-6)
    # An image with no valid positive grid and one with no valid negative grid
    # contribute nothing; average over valid images only.
    empty_logits = torch.zeros(2, 1, 64, 64)
    empty_target = torch.zeros(2, 1, 64, 64)
    empty_target[1] = 1.0
    assert float(T.ranking_loss(empty_logits, empty_target)) == 0.0
    mixed_logits = torch.cat((empty_logits, logits, logits), dim=0)
    mixed_target = torch.cat((empty_target, target, target), dim=0)
    assert torch.allclose(T.ranking_loss(mixed_logits, mixed_target),
                          expected, atol=1e-6)
    try:
        T.ranking_loss(torch.zeros(1, 2, 64, 64), target)
    except ValueError:
        pass
    else:
        raise AssertionError("rank loss accepted mismatched grid shapes")

    torch.manual_seed(2)
    outputs = tuple(torch.randn(2, 1, 16, 16) for _ in range(4))
    labels = (torch.rand(2, 1, 16, 16) > 0.5).float()
    weights = [1.5, 1.0, 1.0, 0.5]
    seg = T.loss_function(outputs, labels, weights)
    manual = sum(w * T.binary_segmentation_loss(o, labels)
                 for w, o in zip(weights, outputs))
    assert torch.allclose(seg, manual, atol=1e-6)
    total, segmentation, rank = T.training_losses(
        outputs, labels, weights, rank_weight=0.05)
    assert torch.allclose(segmentation, seg, atol=1e-6)
    assert torch.allclose(
        rank, T.ranking_loss(outputs[0], labels), atol=1e-6)
    assert torch.allclose(total, seg + 0.05 * rank, atol=1e-6)
    total0, segmentation0, rank0 = T.training_losses(
        outputs, labels, weights, rank_weight=0.0)
    assert torch.equal(total0, segmentation0)
    assert float(rank0) == 0.0
    try:
        T.loss_function(outputs[:3], labels, weights)
    except ValueError:
        pass
    else:
        raise AssertionError("loss accepted three logits")
    try:
        T.loss_function(outputs, labels, [1, 1, 1, float("nan")])
    except ValueError:
        pass
    else:
        raise AssertionError("loss accepted non-finite weights")


def test_lr_optimizer_and_tracking_helpers():
    assert math.isclose(T.learning_rate(1e-3, 0, 1000), 1e-3 * 0.1045)
    assert math.isclose(T.learning_rate(1e-3, 199, 1000), 1e-3)
    assert math.isclose(
        T.learning_rate(1e-3, 200, 1000), 1e-3 * (0.8 ** 0.9))

    model = CASANet(None, arm="H")
    optimizer = T.make_optimizer(model, encoder_lr_mult=0.25)
    assert [group["lr_scale"] for group in optimizer.param_groups] == [0.25, 1.0]
    groups = optimizer.param_groups
    names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    encoder_ids = {id(p) for n, p in model.named_parameters()
                   if p.requires_grad and n.startswith("encoder.")}
    assert {id(p) for p in groups[0]["params"]} == encoder_ids
    assert {id(p) for p in groups[1]["params"]} == (
        set(names) - encoder_ids)
    assert len({id(p) for g in groups for p in g["params"]}) == len(names)
    interaction_ids = {id(p) for n, p in model.named_parameters()
                       if n.startswith("interactions.")}
    assert interaction_ids.issubset(
        {id(p) for p in groups[1]["params"]})
    T.update_learning_rate(optimizer, 0.001)
    assert all(abs(g["lr"] - 0.001 * g["lr_scale"]) < 1e-12 for g in groups)

    assert T.is_better_candidate(0.8, "online", 0.79, "ema")
    assert not T.is_better_candidate(0.78, "online", 0.79, "ema")
    assert T.is_better_candidate(0.8, "online", 0.8, "ema")
    assert not T.is_better_candidate(0.8, "ema", 0.8, "online")
    assert T.is_better_candidate(0.8, "ema", 0.8, "ema")
    bests = {}
    assert T.update_track_best(bests, "online", 1, 0.5)
    assert not T.update_track_best(bests, "online", 2, 0.4)
    assert T.update_track_best(bests, "online", 3, 0.5)
    assert bests["online"] == {"epoch": 3, "val_f1": 0.5}
    assert T.update_track_best(bests, "ema", 2, 0.6)
    restored = T.restore_track_bests(bests, "ema", 2, 0.6)
    assert restored == bests
    try:
        T.restore_track_bests(bests, "online", 3, 0.6)
    except RuntimeError:
        pass
    else:
        raise AssertionError("inconsistent track_bests accepted")
    assert T.restore_track_bests(None, "ema", 4, 0.7) == {
        "ema": {"epoch": 4, "val_f1": 0.7}}
    try:
        T.restore_track_bests(None, "ema", True, 0.7)
    except RuntimeError:
        pass
    else:
        raise AssertionError("boolean best epoch accepted")

    assert T.restore_last_epoch_val_f1(None) == {"online": None, "ema": None}
    assert T.restore_last_epoch_val_f1({"online": 0.5, "ema": None}) == {
        "online": 0.5, "ema": None}
    for malformed in ({"online": float("nan"), "ema": 0.2},
                      {"online": 1.2, "ema": 0.2},
                      {"online": 0.5, "ema": 0.2, "extra": 0.1},
                      "bad"):
        try:
            T.restore_last_epoch_val_f1(malformed)
        except RuntimeError:
            pass
        else:
            raise AssertionError("malformed last_epoch_val_f1 accepted")


def test_ema_augmentation_manifest_and_per_image_helpers():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([1.0, 2.0]))
            self.register_buffer("floating", torch.tensor([1.0]))
            self.register_buffer("integer", torch.tensor([2], dtype=torch.long))

    model = TinyModel()
    ema = T.ModelEMA(model, decay=0.5)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([3.0, 6.0]))
        model.floating.copy_(torch.tensor([5.0]))
        model.integer.copy_(torch.tensor([9]))
    ema.update(model)
    assert torch.allclose(ema.module.weight, torch.tensor([2.0, 4.0]))
    assert torch.allclose(ema.module.floating, torch.tensor([3.0]))
    assert torch.equal(ema.module.integer, torch.tensor([9]))
    assert T.read_checkpoint_elapsed({"elapsed_seconds": 12.5}) == 12.5
    for invalid in (-1.0, float("nan"), "bad"):
        try:
            T.read_checkpoint_elapsed({"elapsed_seconds": invalid})
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid elapsed time accepted")

    counts = T.empty_augmentation_counts()
    counts["samples"] = 4
    counts["crop"].update(hit=2, empty=1, zoom=1)
    counts["photo"].update(shared=3, none=1)
    counts["crop_before_sum"], counts["crop_after_sum"] = 6.0, 7.0
    for key, value in zip(T.CROP_BRANCH_KEYS, (2.0, 1.0, 0.0, 1.5, 1.5)):
        counts["crop_before_by_branch"][key] = value
    for key, value in zip(T.CROP_BRANCH_KEYS, (3.0, 1.0, 0.0, 1.5, 1.5)):
        counts["crop_after_by_branch"][key] = value
    serialized = T.serialize_augmentation_counts(counts)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "augmentation_report.json"
        T.write_augmentation_report(path, counts, 4, "LEVIR-CD-256")
        restored = T.restore_resume_augmentation_counts(
            {"augmentation_counts": serialized}, path, "LEVIR-CD-256")
        assert restored["samples"] == 4
        for branch in T.CROP_BRANCH_KEYS:
            assert restored["crop"][branch] == counts["crop"].get(branch, 0)
        for branch in T.PHOTO_BRANCH_KEYS:
            assert restored["photo"][branch] == counts["photo"].get(branch, 0)
        assert T.read_augmentation_report(path, "LEVIR-CD-256")["samples"] == 4
        try:
            T.restore_resume_augmentation_counts(
                {"augmentation_counts": {"samples": 4}}, path, "LEVIR-CD-256")
        except RuntimeError:
            pass
        else:
            raise AssertionError("incomplete checkpoint counts accepted")

        manifest = {key: f"v:{key}" for key in T.EVALUATION_MANIFEST_REQUIRED}
        evaluation_path = Path(tmp) / "evaluation_manifest.json"
        loaded = T.write_evaluation_manifest(evaluation_path, manifest)
        assert loaded == manifest
        missing = dict(manifest)
        missing.pop("arm")
        try:
            T.write_evaluation_manifest(evaluation_path, missing)
        except ValueError:
            pass
        else:
            raise AssertionError("manifest with missing required key accepted")

        root = Path(tmp) / "LEVIR-CD-256"
        (root / "list").mkdir(parents=True)
        (root / "list" / "test.txt").write_text("a.png\nb.png", encoding="utf-8")
        rows = np.asarray([[0, 5, 1, 2], [1, 3, 2, 4]], dtype=np.int64)
        payload = T.save_per_image_cm(
            Path(tmp) / "out", rows, root, split="test", batch_size=2,
            threshold=0.5, seed=7, arm="H", rank_weight=0.05,
            selection_split="val")
        assert payload["images"] == 2 and payload["list_entries"] == 2
        loaded_rows, metadata = T.load_per_image_cm(
            Path(tmp) / "out" / "per_image_cm.npz")
        assert np.array_equal(loaded_rows, rows)
        assert metadata["protocol"] == T.PROTOCOL
        assert metadata["arm"] == "H" and metadata["rank_weight"] == 0.05
        summary = T.per_image_cm_summary(loaded_rows)
        assert summary["tp"] == 8 and summary["fp"] == 3 and summary["fn"] == 6
        expected_precision = 8 / (8 + 3 + np.finfo(np.float32).eps)
        expected_recall = 8 / (8 + 6 + np.finfo(np.float32).eps)
        assert math.isclose(summary["precision"], expected_precision,
                            rel_tol=1e-7)
        assert math.isclose(summary["recall"], expected_recall, rel_tol=1e-7)
        for bad in (np.asarray([[0, 1, 0, 0], [2, 0, 0, 0]]),
                    np.asarray([[0, -1, 0, 0]])):
            try:
                T.per_image_cm_array(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid per-image rows accepted")

    sources = T.source_files()
    assert "models/model/temporal_interaction.py" in sources
    assert "models/train_CASA.py" in sources
    assert all(name.endswith(".py") for name in sources)


def test_data_protocol_covers_four_datasets():
    assert set(T.DATA_PROTOCOL) == {
        "LEVIR-CD-256", "SYSU-CD-256", "WHU-CD-256", "CDD-CD-256"}
    assert T.ENCODER_LR_MULT["SYSU-CD-256"] == 0.25
    assert T.ENCODER_LR_MULT["CDD-CD-256"] == 0.25
    assert T.ENCODER_LR_MULT["LEVIR-CD-256"] == 1.0
    assert T.ENCODER_LR_MULT["WHU-CD-256"] == 1.0
    assert T.DATASET_MAX_STEPS == {
        "LEVIR-CD-256": 40182, "SYSU-CD-256": 40125,
        "WHU-CD-256": 40145, "CDD-CD-256": 40248}
    for name in T.DATA_PROTOCOL:
        assert DATA_PROTOCOL_KEY(name) in T.DATA_PROTOCOL
        assert T.DATA_PROTOCOL[name]["augmentation_version"] == "run7_v1"
    assert T.DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"] == [1.5, 1, 1, 0.5]
    assert T.DEEP_SUPERVISION_WEIGHTS["WHU-CD-256"] == [1.5, 1, 1, 0.5]
    assert T.DEEP_SUPERVISION_WEIGHTS["SYSU-CD-256"] == [1, 1, 1, 1]
    assert T.DEEP_SUPERVISION_WEIGHTS["CDD-CD-256"] == [1, 1, 1, 1]


def DATA_PROTOCOL_KEY(name):
    return name


def main():
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
    print("CASA-DualStream Run7 model tests PASS")


if __name__ == "__main__":
    main()
