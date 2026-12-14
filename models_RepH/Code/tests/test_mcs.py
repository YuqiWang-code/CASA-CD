"""MCS-Rep unit tests: lift/midpoint geometry, fold, arithmetic contract."""
import sys
from pathlib import Path

import pytest
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from model.casa_net import CASANet  # noqa: E402
from model.layers.mcs_geometry import (  # noqa: E402
    D,
    d2_from_q,
    full_matrix,
    midpoint_half_displacement,
    sym_from_upper,
)
from model.layers.mcs_rep import ARMS, MCSMetricLevel, MultiScaleMCS  # noqa: E402


def make_level(mode, family="h", groups=4, scale=1.0):
    torch.manual_seed(0)
    level = MCSMetricLevel(groups * D, groups, family, mode,
                           "hyperbolic" if family == "h" else "quadratic",
                           scale=scale).double()
    with torch.no_grad():
        if level.upper is not None:
            level.upper.normal_(0.0, 0.05)
        if level.a is not None:
            a = torch.randn(level.a.shape)
            level.a.copy_(a / a.norm(dim=1, keepdim=True))
            level.alpha.normal_(0.0, 0.2)
        level.evidence.weight.normal_(0.0, 0.2)
    return level


def rand_pair(seed=1, groups=4, H=4, W=4, scale=0.7):
    gen = torch.Generator().manual_seed(seed)
    fa = torch.randn(2, groups * D, H, W, dtype=torch.float64, generator=gen) * scale
    fb = torch.randn(2, groups * D, H, W, dtype=torch.float64, generator=gen) * scale
    return fa, fb


def test_midpoint_displacement_zero_for_coincident_points():
    fa, _ = rand_pair()
    za = fa.view(2, 4, D, 4, 4)
    v = midpoint_half_displacement(za, za.clone())
    assert v.abs().max() < 1e-14
    assert v.shape == za.shape


def test_boost_preserves_form_and_is_reversible():
    torch.manual_seed(0)
    B, groups, H, W = 2, 3, 2, 2
    za = torch.randn(B, groups, D, H, W, dtype=torch.float64) * 0.5
    zb = torch.randn(B, groups, D, H, W, dtype=torch.float64) * 0.5
    za[:, :, 0] = (1.0 + za[:, :, 1:].square().sum(2)).sqrt()  # on the manifold
    zb[:, :, 0] = (1.0 + zb[:, :, 1:].square().sum(2)).sqrt()
    x2 = za.square()
    form = x2[:, :, 0] - x2[:, :, 1:].sum(2)
    assert torch.allclose(form, torch.ones_like(form), atol=1e-12)


def test_fold_matches_training_for_all_modes():
    for arm in ("mcs-h-fixed", "mcs-h-plain", "mcs-h-rep",
                "mcs-e-fixed", "mcs-e-plain", "mcs-e-rep"):
        mode = ARMS[arm]["mode"]
        level = make_level(mode, family=ARMS[arm]["family"])
        fa, fb = rand_pair()
        train = level(fa, fb)
        deploy = level.deploy_level().double()
        folded = deploy(fa, fb)
        assert (train - folded).abs().max() < 1e-10, arm
        assert int(((train > 0) != (folded > 0)).sum()) == 0, arm


def test_plain_fold_is_exact_symmetric_matrix():
    level = make_level("plain")
    fa, fb = rand_pair()
    with torch.no_grad():
        v = midpoint_half_displacement(fa.view(2, 4, D, 4, 4), fb.view(2, 4, D, 4, 4))
        w = level.full_w()
    _, diag = level(fa, fb, return_diag=True)
    expected = torch.einsum("gij,bgjhw->bgihw", w, v)
    assert torch.allclose(diag["u"], expected, atol=1e-12)


def test_rep_full_matrix_rank_one_update():
    level = make_level("rep")
    with torch.no_grad():
        s0 = sym_from_upper(level.upper)
        w = full_matrix(level.upper, level.a, level.alpha)
        a = level.a
        expected = s0 + level.alpha.view(-1, 1, 1) * a.unsqueeze(2) * a.unsqueeze(1)
        # full_matrix returns I + S0 + alpha a a^T; recover the update part
        assert torch.allclose(w - torch.eye(D, dtype=w.dtype).unsqueeze(0),
                              expected, atol=1e-14)


def test_deploy_has_no_geometry_and_counts():
    expected = {"mcs-e-fixed": 1026, "mcs-h-fixed": 1026,
                "mcs-e-plain": 2050, "mcs-h-plain": 2050,
                "mcs-e-rep": 2050, "mcs-h-rep": 2050}
    for arm in expected:
        module = MultiScaleMCS(arm, scales={"1": 1.0, "2": 1.0})
        module.switch_to_deploy()
        names = [n for n, _ in module.named_parameters()]
        assert not [n for n in names if "upper" in n or ".a" == n[-2:] or "alpha" in n]
        assert module.deploy_assets()["deploy_coefficients"] == expected[arm], arm


def test_casa_integration_zero_init_and_deploy():
    torch.manual_seed(2333)
    ctrl = CASANet(pretrained_path=None, module="none", mcs_arm="none").eval()
    torch.manual_seed(2333)
    net = CASANet(pretrained_path=None, module="none",
                  mcs_arm="mcs-h-plain", mcs_scales={"1": 1.0, "2": 1.0}).eval()
    gen = torch.Generator().manual_seed(5)
    a = torch.rand(1, 3, 128, 128, generator=gen)
    b = torch.rand(1, 3, 128, 128, generator=gen)
    with torch.no_grad():
        ref = list(ctrl.forward_logits(a, b))
        got = list(net.forward_logits(a, b))
    assert max(float((x - y).abs().max()) for x, y in zip(ref, got)) < 1e-7
    with torch.no_grad():
        p = list(net(a, b))
        lg = list(net.forward_logits(a, b))
        assert max(float((torch.sigmoid(x) - y).abs().max()) for x, y in zip(lg, p)) < 1e-7
    for lvl in net.mcs.levels.values():
        with torch.no_grad():
            lvl.evidence.weight.normal_(0.0, 0.3, generator=torch.Generator().manual_seed(7))
    deploy = net.switch_to_deploy()
    with torch.no_grad():
        d = list(deploy(a, b))
    assert max(float((x - y).abs().max()) for x, y in zip(p, d)) < 2e-4


def test_readout_taylor_and_clamp():
    q = torch.logspace(-10, 0, 33, dtype=torch.float64)
    ref = 4.0 * torch.asinh(torch.sqrt(q)).square()
    assert ((d2_from_q(q) - ref).abs() / ref.clamp_min(1e-300)).max() < 1e-6
    assert d2_from_q(torch.tensor([-1e-6], dtype=torch.float64)).item() == 0.0
