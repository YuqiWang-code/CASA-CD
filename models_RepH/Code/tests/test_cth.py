"""CTH-Rep unit tests: geometry, fold, zero-sum kernel, gradients, wiring."""
import sys
from pathlib import Path

import pytest
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from model.casa_net import CASANet  # noqa: E402
from model.layers.cth_geometry import (  # noqa: E402
    CTHGeometryLevel,
    apply_spatial_kernel,
    kernel_from_branches,
    lift_grouped,
    local_update,
    squared_distance_stable,
)
from model.layers.cth_rep import (  # noqa: E402
    CTHDeployLevel,
    CTHMetricLevel,
)

SPATIAL = ("plain", "rep")


def make_level(spatial, d=8):
    torch.manual_seed(0)
    level = CTHGeometryLevel(groups=2, family="h", spatial=spatial).double()
    with torch.no_grad():
        for name, param in level.named_parameters():
            if name != "f":
                param.add_(0.05 * torch.randn_like(param))
    return level


def test_empty_geometry_is_identity():
    level = CTHGeometryLevel(groups=2, family="h", spatial="rep").double()
    b, om = level.parts()
    x = lift_grouped(torch.randn(2, 2, 8, 5, 5, dtype=torch.float64))
    u = apply_spatial_kernel(x, level.spatial_kernel())
    assert torch.allclose(local_update(x, u, b, om), x, atol=1e-12)


@pytest.mark.parametrize("spatial", SPATIAL)
def test_spatial_kernel_zero_sum_and_center(spatial):
    level = make_level(spatial)
    w = level.spatial_kernel()
    # fp32 coefficients: the zero-sum identity holds to ~1e-8
    assert float(w.sum().abs().max()) <= 2e-7
    centre = w[:, 0, 0, 0]
    rest = w.sum(dim=(1, 2, 3)) - centre
    assert torch.allclose(centre, -rest, atol=2e-7)


@pytest.mark.parametrize("branch", ["h", "v", "d", "diag"])
def test_branch_kernels_zero_sum(branch):
    torch.manual_seed(3)
    g = 2
    z2, z4 = torch.zeros(g, 2), torch.zeros(g, 4)
    args = dict(main=torch.zeros(g, 8), h=z2, v=z2, diag=z4)
    if branch == "d":
        # the d-branch occupies the first two diagonal slots
        args["diag"] = torch.cat([0.2 * torch.randn(g, 2), z2], dim=1)
    elif branch == "diag":
        args["diag"] = torch.cat([z2, 0.2 * torch.randn(g, 2)], dim=1)
    else:
        args[branch] = 0.2 * torch.randn(g, 2)
    kernel = kernel_from_branches("rep", args["main"], args["h"], args["v"],
                                  args["diag"], g)
    assert float(kernel.sum().abs().max()) <= 2e-7
    centre = kernel[:, 0, 0, 0]
    rest = kernel.sum(dim=(1, 2, 3)) - centre
    assert torch.allclose(centre, -rest, atol=2e-7)


@pytest.mark.parametrize("spatial", SPATIAL)
def test_level_fold_is_exact(spatial):
    level = CTHMetricLevel(channels=16, groups=2, family="h", spatial=spatial,
                           scale=0.7).double()
    with torch.no_grad():
        level.evidence.weight.normal_(std=0.2)
        for name, param in level.geo.named_parameters():
            if name != "f":
                param.add_(0.05 * torch.randn_like(param))
    level.eval()
    a = torch.randn(2, 16, 5, 5, dtype=torch.float64)
    b = torch.randn(2, 16, 5, 5, dtype=torch.float64)
    with torch.no_grad():
        delta, d2 = level(a, b)
        deploy = CTHDeployLevel(level.folded(), 16, 2, "h", spatial).double().eval()
        delta_f, d2_f = deploy(a, b)
    assert torch.allclose(delta, delta_f, atol=1e-12, rtol=0)
    assert torch.allclose(d2, d2_f, atol=1e-12, rtol=0)


@pytest.mark.parametrize("spatial", SPATIAL)
def test_gradients_finite_difference(spatial):
    level = make_level(spatial)
    za = torch.randn(1, 2, 8, 4, 4, dtype=torch.float64)
    zb = torch.randn(1, 2, 8, 4, 4, dtype=torch.float64)
    scale = torch.tensor(0.8, dtype=torch.float64)

    def loss():
        return level.forward(za, zb, scale)[0].sum()

    trainable = [p for p in level.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss(), trainable)
    lookup = {id(p): g for p, g in zip(trainable, grads)}
    for name, param in level.named_parameters():
        if not param.requires_grad:
            continue
        grad = lookup[id(param)]
        for _ in range(2):
            index = tuple(torch.randint(0, s, (1,)).item() for s in param.shape)
            eps = 1e-6
            with torch.no_grad():
                original = param[index].item()
                param[index] = original + eps
                plus = float(loss())
                param[index] = original - eps
                minus = float(loss())
                param[index] = original
            numeric = (plus - minus) / (2 * eps)
            analytic = float(grad[index])
            assert abs(numeric - analytic) <= 2e-4 + 5e-3 * abs(numeric), (
                name, numeric, analytic)


def test_distance_properties():
    level = make_level("rep")
    torch.manual_seed(1)
    za = torch.randn(2, 2, 8, 4, 4, dtype=torch.float64) * 0.5
    zb = torch.randn(2, 2, 8, 4, 4, dtype=torch.float64) * 0.5
    zc = torch.randn(2, 2, 8, 4, 4, dtype=torch.float64) * 0.5
    kernel = level.spatial_kernel()
    b, om = level.parts()

    def dist(x, y):
        xa = local_update(lift_grouped(x), apply_spatial_kernel(lift_grouped(x), kernel), b, om)
        yb = local_update(lift_grouped(y), apply_spatial_kernel(lift_grouped(y), kernel), b, om)
        return squared_distance_stable(xa, yb).squeeze(2).sqrt()

    assert float(dist(za, za).max()) <= 1e-12
    assert float((dist(za, zb) - dist(zb, za)).abs().max()) <= 1e-12
    gap = float((dist(za, zc) - dist(za, zb) - dist(zb, zc)).max())
    assert gap <= 1e-9


@pytest.mark.parametrize("arm", ["e-metric-rep", "h-metric-rep", "h-metric-plain"])
def test_network_init_is_ctrl_and_folds(arm):
    def build(cth):
        torch.manual_seed(0)
        return CASANet(module="none", reph_arm="legacy", cth_arm=cth,
                       tar_variant="reparam", decoder_variant="reparam",
                       reparam_mode="reparam", cth_scales={"1": 0.5, "2": 0.3}).eval()

    control, model = build("none"), build(arm)
    x = torch.rand(1, 6, 256, 256, generator=torch.Generator().manual_seed(2)) * 500.0
    with torch.no_grad():
        ref = control.forward_logits(x[:, :3], x[:, 3:])
        out = model.forward_logits(x[:, :3], x[:, 3:])
    assert max(float((a - b).abs().max()) for a, b in zip(ref, out)) <= 1e-9

    with torch.no_grad():
        for level in model.cth.levels.values():
            level.evidence.weight.normal_(std=1.0)
        train = model.forward_logits(x[:, :3], x[:, 3:])
    assert max(float((a - b).abs().max()) for a, b in zip(ref, train)) >= 1e-5

    model.switch_to_deploy()
    with torch.no_grad():
        deploy = model.forward_logits(x[:, :3], x[:, 3:])
    assert max(float((a - b).abs().max()) for a, b in zip(train, deploy)) <= 2e-4
    assert all(isinstance(lv, CTHDeployLevel) for lv in model.cth.levels.values())
    for name, param in model.named_parameters():
        assert not (param.requires_grad and name.startswith("cth.")
                    and "evidence" not in name and not name.startswith("cth.gate"))
