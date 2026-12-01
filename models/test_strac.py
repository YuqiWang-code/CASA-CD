"""Run1 static and behavioural checks for the CASA-STRAC line.

Run with ``python -m pytest models/test_strac.py -q`` (or directly with
``python models/test_strac.py``).  Everything runs on CPU in float32; the folding
checks compare against a float64 reference path inside the fold helpers.

Coverage maps to the plan's S01-S12 plus the folding, initialisation-fairness and
gradient/no-op guards:

S01 five arms produce four 256x256 probabilities
S02 16384 queries per direction, 64 windows of 256 queries
S03 512 level-1 + 32 level-2 compressed tokens, 40 KV per query
S04 cell layout matches the explicit row-major reference
S05 ``undo_q_windows`` inverts ``q_windows``
S06 one cell assignment serves both dates of K and both directions of V
S07 prototype weights are valid, content-sensitive and degenerate-safe
S08 attention direction is A->B / B->A and asymmetric
S09 both source levels influence the context
S10 four heads of width eight match a float64 reference with one scaling
S11 PixelShuffle/PixelUnshuffle round-trip and the 256x256 main output
S12 labels, masks and ``return_aux`` do not move the primary logits
"""
import math
import os
import sys
from pathlib import Path

try:
    if os.environ.get("STRAC_TEST_RUNNER"):
        raise ModuleNotFoundError("forced runner mode")
    import pytest
except ModuleNotFoundError:  # the frozen server runtime has no pytest
    class _Parametrize:
        """Record parametrisation so ``run_all`` can replay it without pytest."""

        @staticmethod
        def parametrize(argnames, argvalues):
            def decorate(function):
                function.__parametrize__ = (argnames, argvalues)
                return function

            return decorate

    class _Pytest:
        mark = _Parametrize

    pytest = _Pytest()
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.casa_net import CASANet, MODULES  # noqa: E402
from model.layers.compress_kv import (cell_weights, fixed_cell_weights,  # noqa: E402
                                      global_tokens, local_windows,
                                      pool_with_weights, q_windows, to_cells,
                                      undo_q_windows)
from model.layers.strac import (GLOBAL_TOKENS, HEADS, HEAD_DIM,  # noqa: E402
                               KV_PER_QUERY, LOCAL_TOKENS, STRAC)

ARMS = (
    ("legacy", "change", "rep"),
    ("refine", "change", "rep"),
    ("strac", "fixed", "rep"),
    ("strac", "change", "plain"),
    ("strac", "change", "rep"),
)
SEED = 2333


def build(module="strac", kv_mode="change", source_rep="rep", seed=SEED):
    torch.manual_seed(seed)
    return CASANet(None, module=module, context_seed=seed, kv_mode=kv_mode,
                   source_rep=source_rep)


def batch(height=256, batch_size=1, seed=7):
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(batch_size, 3, height, height, generator=generator)
    b = torch.randn(batch_size, 3, height, height, generator=generator)
    return a, b


def features(batch_size=1, seed=3):
    generator = torch.Generator().manual_seed(seed)
    stem_a = torch.randn(batch_size, 16, 128, 128, generator=generator)
    stem_b = torch.randn(batch_size, 16, 128, 128, generator=generator)
    level_a = (torch.randn(batch_size, 24, 64, 64, generator=generator),
               torch.randn(batch_size, 32, 32, 32, generator=generator))
    level_b = (torch.randn(batch_size, 24, 64, 64, generator=generator),
               torch.randn(batch_size, 32, 32, 32, generator=generator))
    semantics = (torch.randn(batch_size, 32, 64, 64, generator=generator),
                 torch.randn(batch_size, 32, 32, 32, generator=generator))
    guide = (torch.randn(batch_size, 1, 64, 64, generator=generator),
             torch.randn(batch_size, 1, 32, 32, generator=generator))
    return stem_a, stem_b, level_a, level_b, semantics, guide


def count(module):
    return sum(parameter.numel() for parameter in module.parameters())


# ---------------------------------------------------------------- S01 / S12
@pytest.mark.parametrize("module,kv_mode,source_rep", ARMS)
def test_s01_every_arm_returns_four_probabilities(module, kv_mode, source_rep):
    net = build(module, kv_mode, source_rep).eval()
    a, b = batch()
    with torch.no_grad():
        probabilities = net(a, b)
        logits, auxiliary = net(a, b, return_aux=True)
        primary = net.predict(a, b)
    assert len(probabilities) == 4
    for value in probabilities:
        assert tuple(value.shape) == (1, 1, 256, 256)
        assert torch.isfinite(value).all()
        assert float(value.min()) >= 0.0 and float(value.max()) <= 1.0
    for value in logits:
        assert tuple(value.shape) == (1, 1, 256, 256)
    assert tuple(auxiliary["guide_logits"][0].shape) == (1, 1, 64, 64)
    assert len(auxiliary["guide_logits"]) == 4
    assert torch.allclose(primary, probabilities[0], atol=1e-6)
    assert count(net) > 0


def test_s01_parameter_budget_is_near_the_hand_estimate():
    deploy = {module: count(build(module, kv_mode, source_rep).eval().switch_to_deploy())
              for module, kv_mode, source_rep in ARMS}
    # The LEGACY control must reproduce the frozen Run13 parameter counts.
    assert deploy["legacy"] == 2_025_667
    assert count(build("legacy")) == 2_072_276
    # REFINE replaces the 3,009-parameter legacy head; FULL adds the ~20.1k attention.
    assert 2_025_000 < deploy["refine"] < 2_035_000
    assert deploy["strac"] > deploy["refine"]
    assert 2_035_000 < deploy["strac"] < 2_050_000


@pytest.mark.parametrize("module,kv_mode,source_rep", ARMS)
def test_s12_labels_and_masks_do_not_move_the_primary_logits(module, kv_mode, source_rep):
    net = build(module, kv_mode, source_rep).eval()
    a, b = batch()
    target = (a[:, :1] > b[:, :1]).float()
    with torch.no_grad():
        plain, _ = net(a, b, return_aux=True)
        masked, _ = net(a, b, return_aux=True, mask=target)
        probabilities = net(a, b)
    assert torch.allclose(plain[0], masked[0], atol=1e-6)
    assert torch.allclose(plain[0].sigmoid(), probabilities[0], atol=1e-6)


def test_s12_identity_pair_is_finite():
    net = build("strac").eval()
    a, _ = batch()
    with torch.no_grad():
        swapped = net(a.clone(), a.clone())[0]
    assert torch.isfinite(swapped).all()
    assert float(swapped.max()) < 1.0 and float(swapped.min()) > 0.0


# ---------------------------------------------------------------- S02 / S03
def test_s02_queries_cover_the_full_128_grid():
    net = build("strac", source_rep="rep")
    stem_a, stem_b, _, _, semantics, _ = features()
    u = semantics[0]
    u = F.interpolate(u, size=(128, 128), mode="bilinear", align_corners=False)
    q = net.context.strac.query(stem_a, u)
    windows = q_windows(q)
    assert tuple(q.shape) == (1, 32, 128, 128)
    assert tuple(windows.shape) == (1, 64, 256, 32)
    assert windows.shape[1] * windows.shape[2] == 16384
    rebuilt = undo_q_windows(windows)
    assert torch.allclose(rebuilt, q, atol=1e-6)


def test_s03_compressed_tokens_and_kv_per_query():
    net = build("strac").context.strac
    stem_a, stem_b, level_a, level_b, semantics, guide = features()
    weights1 = net.weights_for(guide[0], 1, 1, torch.device("cpu"))
    weights2 = net.weights_for(guide[1], 2, 1, torch.device("cpu"))
    k1 = net.compress(net.keys(level_a[0], 1), 1, weights1, True)
    k2 = net.compress(net.keys(level_a[1], 2), 2, weights2, True)
    assert tuple(k1.shape) == (1, 64, LOCAL_TOKENS, 32)
    assert tuple(k2.shape) == (1, GLOBAL_TOKENS, 32)
    assert k1.shape[1] * k1.shape[2] == 512
    assert KV_PER_QUERY == LOCAL_TOKENS + GLOBAL_TOKENS == 40
    # The attention receives exactly 8 + 32 tokens per window.
    v1 = net.compress(net.values(level_a[0], level_b[0], semantics[0], 1)[0],
                      1, weights1, False)
    v2 = net.compress(net.values(level_a[1], level_b[1], semantics[1], 2)[0],
                      2, weights2, False)
    u = F.interpolate(semantics[0], size=(128, 128), mode="bilinear", align_corners=False)
    qw = q_windows(torch.cat((net.query(stem_a, u), net.query(stem_b, u)), dim=0))
    local_k = torch.cat((k1, k1), dim=0)
    merged = net.attend(qw, local_k, torch.cat((v1, v1), dim=0),
                        torch.cat((k2, k2), dim=0), torch.cat((v2, v2), dim=0))
    assert tuple(merged.shape) == (2, 64, 256, 32)


# ---------------------------------------------------------------- S04 / S05
def test_s04_cell_layout_matches_the_explicit_reference():
    x = torch.arange(1 * 2 * 8 * 8, dtype=torch.float32).reshape(1, 2, 8, 8)
    cells = to_cells(x, 4)
    assert tuple(cells.shape) == (1, 2, 2, 16, 2)
    reference = torch.empty(1, 2, 2, 16, 2)
    for gh in range(2):
        for gw in range(2):
            block = x[0, :, gh * 4:(gh + 1) * 4, gw * 4:(gw + 1) * 4]
            reference[0, gh, gw] = block.permute(1, 2, 0).reshape(16, 2)
    assert torch.equal(cells, reference)


def test_s05_window_gather_round_trip():
    q = torch.randn(2, 32, 128, 128)
    windows = q_windows(q)
    assert tuple(windows.shape) == (2, 64, 256, 32)
    assert torch.allclose(undo_q_windows(windows), q, atol=1e-6)
    # The 16x16 window at (i, j) contains the same positions as its 4x4 source cell region.
    cell = to_cells(q[:, :, :16, :16], 16)
    assert torch.allclose(cell.reshape(2, 1, 256, 32), windows[:, :1], atol=1e-6)


# ---------------------------------------------------------------- S06 / S07
def test_s06_one_assignment_serves_both_dates_and_directions():
    net = build("strac").context.strac
    flat = torch.randn(1, 32, 64, 64)
    guide = torch.randn(1, 1, 64, 64)
    weights = net.weights_for(guide, 1, 1, torch.device("cpu"))
    first = pool_with_weights(flat, 4, weights)
    second = pool_with_weights(flat, 4, weights)
    assert torch.equal(first, second)
    # Uniform weights must reproduce the plain cell mean for any tensor.
    uniform = torch.full_like(weights, 1.0 / weights.shape[-1])
    mean = to_cells(flat, 4).mean(3)
    pooled = pool_with_weights(flat, 4, uniform)
    assert torch.allclose(pooled[..., 0, :], mean, atol=1e-6)
    assert torch.allclose(pooled[..., 1, :], mean, atol=1e-6)


def test_s07_prototype_weights_are_valid_and_degenerate_safe():
    constant = torch.zeros(2, 1, 64, 64)
    weights = cell_weights(constant, 4, "change")
    assert weights.shape == (2, 16, 16, 2, 16)
    assert torch.isfinite(weights).all()
    assert (weights >= 0).all()
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)), atol=1e-5)
    # A constant guide has no within-cell variation, so both prototypes collapse
    # to the uniform average instead of dividing by a zero standard deviation.
    assert torch.allclose(weights, torch.full_like(weights, 1.0 / 16), atol=1e-5)
    varied = torch.randn(2, 1, 64, 64) * 5
    adaptive = cell_weights(varied, 4, "change")
    assert torch.isfinite(adaptive).all()
    assert (adaptive.sum(-1) - 1).abs().max() < 1e-5
    fixed = fixed_cell_weights(4, 2, 16, 16)
    assert not torch.allclose(fixed[..., 0, :], fixed[..., 1, :])
    assert torch.allclose(fixed.sum(-1), torch.ones_like(fixed.sum(-1)), atol=1e-5)


# ---------------------------------------------------------------- S08 / S09
def test_s08_direction_is_cross_date_and_asymmetric():
    net = build("strac").eval().context.strac
    stem_a, stem_b, level_a, level_b, semantics, guide = features()
    u = F.interpolate(semantics[0], size=(128, 128), mode="bilinear", align_corners=False)
    with torch.no_grad():
        forward = net(stem_a, stem_b, level_a, level_b, u, semantics, guide)
        swapped = net(stem_b, stem_a, level_b, level_a, u, semantics, guide)
    assert torch.isfinite(forward).all()
    # Averaging the two directions makes the context invariant to swapping the
    # dates; the direction contract is therefore checked token by token below.
    assert torch.allclose(forward, swapped, atol=1e-5)
    level_b_alt = (level_b[0] + 3.0, level_b[1] + 3.0)
    with torch.no_grad():
        perturbed = net(stem_a, stem_b, level_a, level_b_alt, u, semantics, guide)
    assert (forward - perturbed).abs().max() > 0

    weights1 = net.weights_for(guide[0], 1, 1, torch.device("cpu"))
    k1_a = net.compress(net.keys(level_a[0], 1), 1, weights1, True)
    k1_b = net.compress(net.keys(level_b[0], 1), 1, weights1, True)
    v1_ab = net.compress(net.values(level_a[0], level_b[0], semantics[0], 1)[0],
                         1, weights1, False)
    v1_ba = net.compress(net.values(level_a[0], level_b[0], semantics[0], 1)[1],
                         1, weights1, False)
    qw = q_windows(torch.cat((net.query(stem_a, u), net.query(stem_b, u)), dim=0))
    with torch.no_grad():
        clean = net.attend(qw, torch.cat((k1_b, k1_a), dim=0),
                           torch.cat((v1_ab, v1_ba), dim=0),
                           torch.zeros(2, 32, 32), torch.zeros(2, 32, 32))
        dirty = net.attend(qw, torch.cat((k1_b, k1_a), dim=0),
                           torch.cat((v1_ab + 1.0, v1_ba), dim=0),
                           torch.zeros(2, 32, 32), torch.zeros(2, 32, 32))
    # V_AB only feeds Q_A: the first batch half moves, the second does not.
    assert (clean - dirty)[:1].abs().max() > 0
    assert (clean - dirty)[1:].abs().max() == 0


def test_s09_both_source_levels_are_used():
    net = build("strac").eval().context.strac
    stem_a, stem_b, level_a, level_b, semantics, guide = features()
    u = F.interpolate(semantics[0], size=(128, 128), mode="bilinear", align_corners=False)
    with torch.no_grad():
        base = net(stem_a, stem_b, level_a, level_b, u, semantics, guide)
        low_off = net(stem_a, stem_b, (level_a[0] + 1.0, level_a[1]),
                      (level_b[0] + 1.0, level_b[1]), u, semantics, guide)
        high_off = net(stem_a, stem_b, (level_a[0], level_a[1] + 1.0),
                       (level_b[0], level_b[1] + 1.0), u, semantics, guide)
    assert (base - low_off).abs().max() > 0
    assert (base - high_off).abs().max() > 0


# ---------------------------------------------------------------- S10
def test_s10_attention_matches_a_float64_reference():
    net = build("strac").context.strac
    qw, local_k, local_v, global_k, global_v = (
        torch.randn(2, 64, 256, 32, dtype=torch.float64),
        torch.randn(2, 64, 8, 32, dtype=torch.float64),
        torch.randn(2, 64, 8, 32, dtype=torch.float64),
        torch.randn(2, 32, 32, dtype=torch.float64),
        torch.randn(2, 32, 32, dtype=torch.float64),
    )
    with torch.no_grad():
        merged = net.attend(qw, local_k, local_v, global_k, global_v)
    window = 7
    q = qw[:, window].reshape(2, 256, HEADS, HEAD_DIM).transpose(1, 2)
    k = torch.cat((local_k[:, window],
                   global_k[:, None].expand(-1, 1, -1, -1)[:, 0]), dim=1)
    v = torch.cat((local_v[:, window],
                   global_v[:, None].expand(-1, 1, -1, -1)[:, 0]), dim=1)
    k = k.reshape(2, 40, HEADS, HEAD_DIM).transpose(1, 2)
    v = v.reshape(2, 40, HEADS, HEAD_DIM).transpose(1, 2)
    reference = (q @ k.transpose(-1, -2) / math.sqrt(HEAD_DIM)).softmax(-1) @ v
    reference = reference.transpose(1, 2).reshape(2, 256, 32)
    assert torch.allclose(merged[:, window], reference, atol=1e-9, rtol=1e-9)


# ---------------------------------------------------------------- S11
def test_s11_subpixel_round_trip_and_direct_256_output():
    x = torch.randn(2, 4, 128, 128)
    assert torch.allclose(F.pixel_shuffle(F.pixel_unshuffle(x, 2), 2), x, atol=1e-6)
    net = build("refine").eval()
    a, b = batch()
    with torch.no_grad():
        logits, _ = net(a, b, return_aux=True)
    assert tuple(logits[0].shape) == (1, 1, 256, 256)
    # The primary logit is produced by PixelShuffle from a 4-channel 128x128 map.
    stem_a, stem_b = net.encoder(a)[0], net.encoder(b)[0]
    with torch.no_grad():
        pyramid = net.decoder.forward_pyramid(net.tar(net.encoder(a)[1:], net.encoder(b)[1:])[0])
        semantic1 = net.fine.project_semantics(pyramid[0])
        u = F.interpolate(semantic1, size=(128, 128), mode="bilinear", align_corners=False)
        direct = net.fine(a, b, stem_a, stem_b, u)
    assert torch.allclose(logits[0], direct, atol=1e-6)


# ---------------------------------------------------------------- folding
@pytest.mark.parametrize("module,kv_mode,source_rep", ARMS)
def test_every_arm_folds_to_within_2e_4(module, kv_mode, source_rep):
    net = build(module, kv_mode, source_rep).eval()
    a, b = batch()
    with torch.no_grad():
        reference = net(a, b)[0]
        net.switch_to_deploy()
        folded = net(a, b)[0]
    difference = (reference - folded).abs().max().item()
    assert difference <= 2e-4, f"{module} fold gap {difference:.3e}"
    threshold = torch.tensor(0.5)
    assert torch.equal(reference > threshold, folded > threshold)


def test_fold_is_idempotent_and_reports_deployables():
    net = build("strac").eval()
    net.switch_to_deploy()
    first = count(net)
    net.switch_to_deploy()
    assert count(net) == first
    assert not hasattr(net.fine.local.temporal, "bn_c")
    assert not hasattr(net.fine, "norm")


# ---------------------------------------------------------------- init fairness
def test_same_seed_reproduces_every_tensor():
    left = build("strac").state_dict()
    right = build("strac").state_dict()
    assert set(left) == set(right)
    for name in left:
        assert torch.equal(left[name], right[name]), name


def test_arms_share_the_frozen_prefix():
    legacy = build("legacy").state_dict()
    refine = build("refine").state_dict()
    strac = build("strac").state_dict()
    for name in legacy:
        if name.startswith(("encoder.", "tar.", "decoder.", "head.", "context.guide.")):
            assert torch.equal(legacy[name], refine[name]), name
            assert torch.equal(legacy[name], strac[name]), name
    for name in refine:
        if name.startswith(("fine.sem.", "fine.local.", "fine.raw.", "fine.mix.",
                            "fine.out.")):
            assert torch.equal(refine[name], strac[name]), name
    # The shared 80 fusion columns are copied verbatim into the STRAC head.
    assert torch.equal(refine["fine.fuse.weight"],
                       strac["fine.fuse.weight"][:, :80])


def test_controls_differ_only_through_the_intended_switches():
    a, b = batch()
    plain = build("strac", "change", "plain").eval()
    full = build("strac", "change", "rep").eval()
    fixed = build("strac", "fixed", "rep").eval()

    def context(net):
        features = net._features(a, b)
        stem_a, stem_b = features["encoder_a"][0], features["encoder_b"][0]
        semantic1 = net.fine.project_semantics(features["pyramid"][0])
        condition = F.interpolate(semantic1, size=stem_a.shape[-2:], mode="bilinear",
                                  align_corners=False)
        semantic2 = net.fine.project_semantics(features["pyramid"][1])
        guide = tuple(features["guide"][:2]) if net.kv_mode == "change" else None
        return net.context.strac(stem_a, stem_b, features["encoder_a"][1:3],
                                 features["encoder_b"][1:3], condition,
                                 (semantic1, semantic2), guide)

    with torch.no_grad():
        assert torch.allclose(plain(a, b)[0], full(a, b)[0], atol=1e-6)
        assert torch.allclose(context(plain), context(full), atol=1e-6)
        assert not torch.allclose(context(full), context(fixed), atol=1e-5)
        assert not torch.allclose(full(a, b)[0], fixed(a, b)[0], atol=1e-7)


# ---------------------------------------------------------------- gradients
def test_gradients_reach_every_replaced_layer():
    net = build("strac").train()
    a, b = batch()
    target = (a[:, :1] > b[:, :1]).float()
    logits, auxiliary = net(a, b, return_aux=True)
    loss = torch.zeros(())
    for value in logits:
        loss = loss + F.binary_cross_entropy_with_logits(
            value, F.interpolate(target, size=value.shape[-2:], mode="nearest"))
    guide_loss = torch.zeros(())
    for value in auxiliary["guide_logits"]:
        guide_loss = guide_loss + F.binary_cross_entropy_with_logits(
            value, F.interpolate(target, size=value.shape[-2:], mode="nearest"))
    (loss + 0.1 * guide_loss).backward()
    watched = {
        "encoder.features.0.0.weight": 1e-6,
        "tar.stage1.content.weight": 1e-6,
        "decoder.block1.dw.dw3.weight": 1e-6,
        "fine.sem.weight": 1e-6,
        "fine.local.temporal.proj_c.weight": 1e-6,
        "fine.raw.weight": 1e-6,
        "fine.fuse.weight": 1e-6,
        "fine.mix.dw.dw3.weight": 1e-6,
        "context.guide.guide.weight": 1e-6,
        "context.strac.q_proj.weight": 1e-6,
        "context.strac.k_proj1.weight": 1e-6,
        "context.strac.k_proj2.weight": 1e-6,
        "context.strac.v_proj.weight": 1e-6,
        "context.strac.out.weight": 1e-6,
        "context.strac.v_rep1.temporal.proj_c.weight": 1e-6,
    }
    grads = dict(net.named_parameters())
    for name, floor in watched.items():
        assert name in grads, name
        assert grads[name].grad is not None, name
        assert float(grads[name].grad.abs().max()) > floor, name


def test_no_op_guard_switches_change_the_output():
    a, b = batch()
    net = build("strac").eval()
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        reference = net(a, b)[0].clone()
        for name, module in (("q_proj", net.context.strac.q_proj),
                             ("k_proj1", net.context.strac.k_proj1),
                             ("v_proj", net.context.strac.v_proj),
                             ("out", net.context.strac.out),
                             ("ssr_fuse", net.fine.fuse),
                             ("mix", net.fine.mix.dw.dw3)):
            noise = torch.randn(module.weight.shape, generator=generator) * 0.05
            module.weight.add_(noise)
            changed = net(a, b)[0]
            assert not torch.allclose(reference, changed, atol=1e-7), name
            module.weight.sub_(noise)


def expect_error(function, *args, **kwargs):
    """Assert that a call raises, without relying on ``pytest.raises``."""
    try:
        function(*args, **kwargs)
    except Exception:
        return
    raise AssertionError(f"{function} was expected to raise")


# ------------------------------------------------- review-driven checks (S13-S18)
def test_structure_report_matches_each_arm():
    legacy = build("legacy").context.axis_report()
    assert legacy["mode"] == "guide" and legacy["geometry"] == "none"
    assert legacy["kv_tokens"] == 0 and legacy["prototypes"] is False
    refine = build("refine").context.axis_report()
    assert refine["geometry"] == "none" and refine["kv_tokens"] == 0
    for arm in (("strac", "fixed", "rep"), ("strac", "change", "plain"),
                ("strac", "change", "rep")):
        report = build(*arm).context.axis_report()
        assert report["mode"] == "strac" and report["geometry"] == "euclidean"
        assert report["kv_tokens"] == 544 == sum(report["unique_kv_tokens"])
        assert report["prototypes_per_cell"] == 2
        assert report["positions_per_cell"] == [16, 64]
        assert report["grid_sizes"] == [16, 4]
        assert report["per_query_kv"] == 40
        assert "tokens_per_cell" not in report


def test_chunk_windows_and_guide_shapes_are_validated():
    expect_error(STRAC, chunk_windows=0)
    expect_error(STRAC, chunk_windows=65)
    strac = build("strac").context.strac
    weights = strac.weights_for(torch.zeros(1, 1, 64, 64), 1, 1, torch.device("cpu"))
    assert tuple(weights.shape) == (1, 16, 16, 2, 16)
    expect_error(strac.weights_for, torch.zeros(1, 1, 32, 32), 1, 1, torch.device("cpu"))


def test_diagnostics_are_opt_in_and_never_change_predictions():
    a, b = batch()
    net = build("strac").eval()
    import model.layers.compress_kv as compress_kv

    with torch.no_grad():
        reference = net(a, b)[0].clone()
        assert net.context.diagnostics() == {}
        # A plain predict must not touch the prototype statistics at all.
        original = compress_kv.prototype_stats
        compress_kv.prototype_stats = None
        try:
            quiet = net(a, b)[0].clone()
        finally:
            compress_kv.prototype_stats = original
        assert torch.equal(reference, quiet)
        net.context.collect_diag = True
        net.context.begin_diagnostics()
        during = net(a, b)[0].clone()
        stats = net.context.finish_diagnostics()
        net.context.collect_diag = False
    assert torch.equal(reference, during)
    assert stats, stats
    assert all(math.isfinite(value) for value in stats.values()), stats
    assert stats["compression.level1.cells"] == 256
    assert stats["compression.level2.cells"] == 16
    assert 0 < stats["compression.level1.entropy_pos"] < 1
    assert net.context.diagnostics() == stats


def test_main_loss_reaches_the_guide_only_when_the_assignment_needs_it():
    a, b = batch()
    target = (a[:, :1] > b[:, :1]).float()
    for mode, expected in (("change", True), ("fixed", False)):
        net = build("strac", mode, "rep").train()
        logits = net(a, b)[0]
        net.zero_grad()
        F.binary_cross_entropy_with_logits(logits, target).backward()
        gradient = net.context.guide.guide.weight.grad
        reached = gradient is not None and float(gradient.abs().max()) > 1e-9
        assert reached is expected, mode


def test_identical_dates_are_finite_and_the_raw_evidence_is_constant():
    a, _ = batch(batch_size=2, seed=5)
    net = build("strac").eval()
    with torch.no_grad():
        outputs, _ = net(a, a, return_aux=True)
        raw = net.fine.raw(F.pixel_unshuffle((a - a).abs(), 2))
    assert all(torch.isfinite(value).all() for value in outputs)
    assert float(raw.std(dim=(2, 3)).max()) < 1e-6  # only the bias survives


def test_each_subpixel_phase_maps_to_its_own_output_channel():
    a, b = batch()
    net = build("refine").eval()
    original = net.fine.out.weight.detach().clone()
    with torch.no_grad():
        features = net._features(a, b)
        for channel in range(4):
            row, column = divmod(channel, 2)
            net.fine.out.weight.zero_()
            net.fine.out.bias.zero_()
            net.fine.out.weight[channel].fill_(1.0)
            logits = net._primary(features, a, b)
            mask = torch.zeros_like(logits)
            mask[:, :, row::2, column::2] = 1.0
            assert torch.allclose(logits * mask, logits), channel
            assert float((logits * (1.0 - mask)).abs().max()) == 0.0, channel
    with torch.no_grad():
        net.fine.out.weight.copy_(original)


def test_batch_samples_share_no_context():
    generator = torch.Generator().manual_seed(19)
    a = torch.randn(3, 3, 256, 256, generator=generator)
    b = torch.randn(3, 3, 256, 256, generator=generator)
    net = build("strac").eval()
    with torch.no_grad():
        full = net(a, b)[0]
        single = net(a[:1], b[:1])[0]
        swapped = net.predict(b, a)
        direct = net.predict(a, b)
    assert torch.allclose(full[:1], single, atol=1e-6)
    assert not torch.allclose(swapped, direct, atol=1e-7)


def run_all():
    """Run every test function in this module without pytest (server fallback)."""
    passed = 0
    for name, value in list(globals().items()):
        if not (name.startswith("test_") and callable(value)):
            continue
        spec = getattr(value, "__parametrize__", None)
        cases = spec[1] if spec else [()]
        for index, case in enumerate(cases):
            arguments = case if isinstance(case, tuple) else (case,)
            print(f"[TEST] {name}[{index}]")
            value(*arguments)
            passed += 1
    print(f"[TESTS] {passed} passed")
    return 0


if __name__ == "__main__":
    if not hasattr(pytest, "main"):
        sys.exit(run_all())
    sys.exit(pytest.main([__file__, "-q"]))
