"""Run11: the three HRA axes and the LOCAL control.

The tests use small contexts and random tensors so they run on CPU in seconds.
They pin the properties the run relies on: the all-lorentz default is the Run10
implementation, each axis changes exactly the tensor it should, and the LOCAL
arm carries no retrieval parameters.
"""
import math

import torch

from model.casa_net import CASANet
from model.layers.hra_context import HRAContext, LocalContext, euclidean_squared_distance
from model.layers.lorentz_ops import lift
from model.layers.manifold_context import ManifoldContext


def _tensors(batch=2, channels=16, sizes=(32, 16, 8, 8), seed=0):
    generator = torch.Generator().manual_seed(seed)
    tar = [torch.randn(batch, channels, size, size, generator=generator) for size in sizes]
    difference = [torch.randn_like(x) for x in tar]
    return tar, difference


def _context_pair():
    """HRA(all lorentz, flat) and ManifoldContext start from the same weights."""
    torch.manual_seed(3)
    manifold = ManifoldContext(channels=16, heads=1, head_dim=8)
    torch.manual_seed(3)
    hra = HRAContext(channels=16, heads=1, head_dim=8)
    hra.load_state_dict(manifold.state_dict())
    return hra.eval(), manifold.eval()


def test_hra_default_is_the_run10_implementation():
    hra, manifold = _context_pair()
    tar, difference = _tensors()
    with torch.no_grad():
        hra_out, hra_aux = hra(tar, difference)
        ref_out, ref_aux = manifold(tar, difference)
    for left, right in zip(hra_out, ref_out):
        assert (left - right).abs().max() == 0.0
    for left, right in zip(hra_aux["guide_logits"], ref_aux["guide_logits"]):
        assert (left - right).abs().max() == 0.0


def test_each_axis_changes_the_output():
    torch.manual_seed(5)
    reference = HRAContext(channels=16, heads=1, head_dim=8).eval()
    tar, difference = _tensors()
    with torch.no_grad():
        reference.gamma_context.fill_(0.5)
        reference.level_scale.fill_(0.5)
        baseline, _ = reference(tar, difference)
    variants = {
        "member_pool": dict(member_pool="euclidean"),
        "distance": dict(distance="euclidean"),
        "value_aggregate": dict(value_aggregate="euclidean"),
    }
    for name, kwargs in variants.items():
        torch.manual_seed(5)
        model = HRAContext(channels=16, heads=1, head_dim=8, **kwargs).eval()
        with torch.no_grad():
            model.gamma_context.fill_(0.5)
            model.level_scale.fill_(0.5)
            changed, _ = model(tar, difference)
        delta = (changed[0] - baseline[0]).abs().max().item()
        assert delta > 1e-4, (name, delta)


def test_distance_axis_owns_the_chart():
    torch.manual_seed(7)
    lorentz = HRAContext(channels=16, heads=1, head_dim=8).eval()
    euclid = HRAContext(channels=16, heads=1, head_dim=8, distance="euclidean").eval()
    euclid.load_state_dict(lorentz.state_dict())
    tar, _ = _tensors()
    with torch.no_grad():
        q_l = lorentz.project_queries(tar[0])
        q_e = euclid.project_queries(tar[0])
    assert q_l.shape[-1] == 9 and q_e.shape[-1] == 8
    assert q_l[..., 0].min() > 0
    # the same ambient point must give the same squared distance under both charts
    point = torch.randn(1, 1, 4, 8, dtype=torch.float64)
    other = torch.randn(1, 1, 5, 8, dtype=torch.float64)
    lifted_l, lifted_o = lift(point), lift(other)
    inner = (lifted_l[..., :1] * lifted_o[..., :1].transpose(-1, -2)
             - lifted_l[..., 1:] @ lifted_o[..., 1:].transpose(-1, -2))
    reference = torch.acosh(inner.clamp_min(1.0)).square()
    assert torch.allclose(lorentz.squared_distance(lifted_l, lifted_o), reference, atol=1e-8)
    chord = (point.square().sum(-1, keepdim=True)
             + other.square().sum(-1).unsqueeze(-2)
             - 2 * (point @ other.transpose(-1, -2)))
    assert torch.allclose(euclidean_squared_distance(point, other), chord, atol=1e-8)


def test_local_has_no_retrieval_and_only_touches_fine_scales():
    context = LocalContext(channels=16).eval()
    for name in ("qk", "v", "out", "gate", "support_head", "level"):
        assert getattr(context, name, None) is None, name
    tar, difference = _tensors()
    with torch.no_grad():
        outputs, auxiliary = context(tar, difference, return_aux=True)
    assert len(outputs) == len(tar) == len(auxiliary["guide_logits"])
    assert auxiliary["guide_logits"][0].shape == (2, 1, 32, 32)
    for index in (2, 3):
        assert (outputs[index] - tar[index]).abs().max() == 0.0
    try:
        context(tar)
    except ValueError as error:
        assert "temporal difference" in str(error)
    else:
        raise AssertionError("LocalContext must require the difference stream")


def test_network_arms_fold_and_differ_from_the_control():
    images = torch.randn(1, 3, 128, 128)
    specs = {
        "hra": dict(module="hra", tar_variant="cg", hra_grids=(2, 2, 2, 2)),
        "local": dict(module="local", tar_variant="cg"),
        "control": dict(module="none", tar_variant="reparam"),
    }
    outputs = {}
    for name, spec in specs.items():
        torch.manual_seed(11)
        model = CASANet(None, **spec).eval()
        with torch.no_grad():
            outputs[name] = model(images, images)[0]
            reference = outputs[name]
            deploy = CASANet(None, **spec).eval()
            deploy.load_state_dict(model.state_dict())
            deploy.switch_to_deploy()
            folded = deploy(images, images)[0]
        assert outputs[name].shape == (1, 1, *images.shape[-2:])
        assert (reference - folded).abs().max() <= 2e-4
    for name in ("hra", "local"):
        assert (outputs[name] - outputs["control"]).abs().max() > 1e-4, name


def main():
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print(f"[OK] {len(tests)} Run11 checks passed")


if __name__ == "__main__":
    main()
