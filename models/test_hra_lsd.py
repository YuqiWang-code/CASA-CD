"""Run13 HRA-LSD: local spatial decomposition, semantic write-back and the guide.

These CPU tests pin the properties the Run13 matrix relies on:

* the stabilised NCHW Log / parallel transport match an explicit FP64
  lift / Minkowski inner product / Log / transport reference;
* the decomposition is antisymmetric under swapping the dates, is zero for two
  identical dates, and reconstructs the transported centre change;
* a uniform neighbourhood change has (almost) no local-detail component, while
  an isolated change does;
* the Lorentz and Euclidean residuals are matched parameter for parameter and
  the shared guide is bit-identical across arms;
* the low-pass arm zeroes the detail block and receives no gradient in the
  matching input columns;
* the write-back is exactly the identity at ``gamma = 0`` and only then becomes
  active; the task gradient reaches the branch after FineRefine's own output
  layer has left zero (double zero-init is intentional);
* the deployment fold, ``predict`` and ``forward`` agree, and ``predict`` never
  evaluates the training-only guide.
"""
import copy

import torch
from torch.nn import functional as F

from model.casa_net import CASANet
from model.layers.hra_lsd import (DiffGuideContext, HRALocalDecomposition,
                                  HRALSDContext)
from model.layers.lorentz_ops import (avg3, lift_map, log_map, pt_origin_space,
                                      spatial_change_split)


def _tensors(height=9, width=11, channels=3, batch=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, channels, height, width, generator=generator),
            torch.randn(batch, channels, height, width, generator=generator))


def _tuple_arrays(x):
    return x.movedim(1, -1).double().contiguous()


def _inner(x, y):
    """``[x, y]_L = t_x t_y - x . y`` with the time component first."""
    return x[..., :1] * y[..., :1] - (x[..., 1:] * y[..., 1:]).sum(-1, keepdim=True)


def _reference_split(a, b):
    """Explicit FP64 reference for the Lorentz local decomposition."""
    a, b = _tuple_arrays(a), _tuple_arrays(b)

    def lift(z):
        return torch.cat(((1 + z.square().sum(-1, keepdim=True)).sqrt(), z), -1)

    def pool(point):
        nchw = point.movedim(-1, 1)
        weight = nchw.new_tensor(((1., 2., 1.), (2., 4., 2.), (1., 2., 1.))) / 16.
        weight = weight.view(1, 1, 3, 3).expand(nchw.shape[1], 1, 3, 3)
        padded = F.pad(nchw, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(padded, weight, groups=nchw.shape[1]).movedim(1, -1)

    def normalise(point):
        norm2 = _inner(point, point).clamp_min(1)
        return lift(point[..., 1:] / norm2.sqrt())

    def logm(m, p):
        c = _inner(m, p)
        radius = torch.acosh(c.clamp_min(1.0))
        ratio = torch.where(radius > 1e-8, radius / torch.sinh(radius).clamp_min(1e-30),
                            torch.ones_like(radius))
        return ratio * (p - c * m)

    def transport(m, u):
        # PT_{m -> o}(u) = u - <o,u>/(1 + <m,o>) (m + o); <o,u> = u_t
        origin = torch.zeros_like(m)
        origin[..., 0] = 1.0
        return u - u[..., :1] / (1 + m[..., :1]) * (m + origin)

    x, y = lift(a), lift(b)
    ca, cb = normalise(pool(x)), normalise(pool(y))
    m = normalise((ca + cb) * 0.5)
    regional = logm(m, cb) - logm(m, ca)
    centre = logm(m, y) - logm(m, x)
    low = transport(m, regional)[..., 1:]
    high = transport(m, centre - regional)[..., 1:]
    return low.movedim(-1, 1).float(), high.movedim(-1, 1).float()


def test_split_matches_explicit_fp64_reference():
    a, b = _tensors(9, 11, 4)
    low, high = spatial_change_split(a, b, "lorentz")
    ref_low, ref_high = _reference_split(a, b)
    assert torch.allclose(low, ref_low, atol=1e-5, rtol=1e-4), (low - ref_low).abs().max()
    assert torch.allclose(high, ref_high, atol=1e-5, rtol=1e-4), (high - ref_high).abs().max()


def test_euclidean_is_the_plain_matched_control():
    a, b = _tensors(7, 5, 3)
    low, high = spatial_change_split(a, b, "euclidean")
    assert torch.allclose(low, avg3(b) - avg3(a))
    assert torch.allclose(high, (b - a) - low)


def test_split_is_antisymmetric_and_zero_for_identical_dates():
    a, b = _tensors(9, 11, 5)
    for geometry in ("euclidean", "lorentz"):
        low, high = spatial_change_split(a, b, geometry)
        low_swapped, high_swapped = spatial_change_split(b, a, geometry)
        assert torch.allclose(low, -low_swapped, atol=1e-6)
        assert torch.allclose(high, -high_swapped, atol=1e-6)
        zero_low, zero_high = spatial_change_split(a, a, geometry)
        assert zero_low.abs().max() < 1e-5 and zero_high.abs().max() < 1e-5


def test_uniform_change_has_no_detail_and_isolated_change_does():
    generator = torch.Generator().manual_seed(3)
    a = torch.randn(1, 4, 9, 11, generator=generator)
    uniform = a + 0.7
    _, uniform_high = spatial_change_split(a, uniform, "euclidean")
    assert uniform_high.abs().max() < 1e-6
    isolated = a.clone()
    isolated[:, :, 4, 5] += 1.5
    _, isolated_high = spatial_change_split(a, isolated, "euclidean")
    assert isolated_high[:, :, 4, 5].abs().max() > 0.1


def test_low_plus_high_reconstructs_the_transported_centre():
    a, b = _tensors(9, 11, 4)
    low, high = spatial_change_split(a, b, "lorentz")
    x, y = lift_map(a.double()), lift_map(b.double())
    ca = _normalise_for_test(avg3(x))
    cb = _normalise_for_test(avg3(y))
    m = _normalise_for_test((ca + cb) * 0.5)
    centre = log_map(m.float(), y.float()) - log_map(m.float(), x.float())
    transported = pt_origin_space(m.float(), centre)
    assert torch.allclose(low + high, transported, atol=2e-5)


def _normalise_for_test(point):
    norm2 = point[:, :1].square() - point[:, 1:].square().sum(1, keepdim=True)
    return lift_map(point[:, 1:] / norm2.clamp_min(1).sqrt())


def _minkowski(x, y):
    return x[:, :1] * y[:, :1] - (x[:, 1:] * y[:, 1:]).sum(1, keepdim=True)


def test_log_and_transport_stay_on_the_manifold():
    m = lift_map(torch.randn(2, 8, 5, 7))
    p = lift_map(torch.randn(2, 8, 5, 7))
    u = log_map(m, p)
    assert _minkowski(m, u).abs().max() < 1e-4
    radius = torch.acosh(_minkowski(m, p).clamp_min(1.0))
    assert torch.allclose(u[:, 1:].square().sum(1, keepdim=True) - u[:, :1].square(),
                          radius.square(), atol=1e-3)


def test_avg3_uses_replicate_padding():
    ramp = torch.arange(35, dtype=torch.float32).reshape(1, 1, 5, 7)
    pooled = avg3(ramp)
    assert pooled.shape == ramp.shape
    # fixed centre-weighted kernel (1,2,1;2,4,2;1,2,1)/16, replicate padded
    assert torch.allclose(pooled[0, 0, 0, 0], torch.tensor(32 / 16))
    assert torch.allclose(pooled[0, 0, 0, 3], torch.tensor(76 / 16))
    assert torch.allclose(pooled[0, 0, 0, 6], torch.tensor(120 / 16))


def _decomposition(geometry, detail=True):
    torch.manual_seed(31)
    return HRALocalDecomposition(geometry=geometry, detail=detail)


def test_geometry_arms_are_matched_parameter_for_parameter():
    euclid = _decomposition("euclidean")
    lorentz = _decomposition("lorentz")
    left, right = dict(euclid.named_parameters()), dict(lorentz.named_parameters())
    assert set(left) == set(right)
    for name in left:
        assert left[name].shape == right[name].shape
        assert torch.equal(left[name], right[name])


def test_low_arm_zeroes_the_detail_columns_and_their_gradient():
    torch.manual_seed(5)
    a, b = _tensors(7, 9, 16)
    d1 = torch.randn(2, 64, 4, 5)
    hidden = torch.randn(2, 64, 7, 9)
    low_arm = HRALocalDecomposition(geometry="euclidean", detail=False)
    _, high = spatial_change_split(low_arm.embed(a), low_arm.embed(b), "euclidean")
    with torch.no_grad():
        low_arm.gamma.fill_(0.5)
    out = low_arm(a, b, d1, hidden)
    (out - hidden).square().mean().backward()
    assert low_arm.mix.weight.grad[:, low_arm.d:].abs().max() == 0
    assert low_arm.mix.weight.grad[:, :low_arm.d].abs().max() > 0


def test_gamma_zero_is_the_identity_and_gamma_opens_the_write_back():
    torch.manual_seed(7)
    a, b = _tensors(7, 9, 16)
    d1 = torch.randn(2, 64, 4, 5)
    hidden = torch.randn(2, 64, 7, 9)
    for geometry in ("euclidean", "lorentz"):
        module = HRALocalDecomposition(geometry=geometry)
        assert torch.equal(module(a, b, d1, hidden), hidden)
        with torch.no_grad():
            module.gamma.fill_(0.3)
        assert not torch.allclose(module(a, b, d1, hidden), hidden)


def _network(module="lsd", geometry="euclidean", detail=True):
    torch.manual_seed(13)
    return CASANet(None, module=module, context_seed=2333, lsd_geometry=geometry,
                   lsd_detail=detail)


def test_arms_share_the_guide_and_the_network_folds():
    image = torch.randn(2, 6, 128, 128)
    control = _network("guide")
    arms = {key: _network("lsd", key[0], key[1])
            for key in (("euclidean", False), ("euclidean", True), ("lorentz", True))}
    guide_keys = [n for n, _ in control.named_parameters() if n.startswith("context.guide.")]
    with torch.no_grad():
        reference = control(image[:, :3], image[:, 3:])
        for key, arm in arms.items():
            assert all(torch.equal(control.state_dict()[n], arm.state_dict()[n])
                       for n in guide_keys)
            outputs = arm(image[:, :3], image[:, 3:])
            assert max(float((x - y).abs().max()) for x, y in zip(outputs, reference)) == 0
    for arm in arms.values():
        folded = copy.deepcopy(arm).eval().switch_to_deploy()
        with torch.no_grad():
            original = arm.eval()(image[:, :3], image[:, 3:])
            folded_out = folded(image[:, :3], image[:, 3:])
        assert max(float((x - y).abs().max()) for x, y in zip(original, folded_out)) <= 2e-4


def test_predict_skips_the_guide_and_matches_forward():
    torch.manual_seed(17)
    image = torch.randn(2, 6, 128, 128)
    model = CASANet(None, module="lsd", context_seed=2333, lsd_geometry="lorentz")
    model.eval()
    calls = []
    handle = model.context.guide.register_forward_hook(
        lambda *_: calls.append(1))
    with torch.no_grad():
        probability = model.predict(image[:, :3], image[:, 3:])
        assert calls == []
        logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
    handle.remove()
    assert calls, "the training forward must still evaluate the guide"
    assert torch.allclose(probability, logits[0].sigmoid(), atol=1e-5)


def test_task_gradient_reaches_the_branch_after_fine_out_learns():
    torch.manual_seed(19)
    image = torch.randn(2, 6, 128, 128)
    target = (torch.rand(2, 1, 128, 128) > 0.7).float()
    model = CASANet(None, module="lsd", context_seed=2333, lsd_geometry="euclidean")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trace = []
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
        F.binary_cross_entropy_with_logits(logits[0], target).backward()
        trace.append({n.split("residual.")[1]: float(p.grad.abs().max())
                      for n, p in model.named_parameters()
                      if p.grad is not None and n.startswith("context.residual")})
        optimizer.step()
    assert trace[0]["gamma"] == 0
    assert trace[-1]["gamma"] > 0
    assert trace[-1]["out.weight"] > 0
    assert trace[-1]["project.weight"] > 0
    assert trace[-1]["semantic.weight"] > 0
    assert trace[-1]["mix.weight"] > 0


def test_guide_context_is_a_pure_identity():
    torch.manual_seed(23)
    tar = [torch.randn(2, 64, size, size) for size in (64, 32, 16, 8)]
    difference = [torch.randn(2, 64, size, size) for size in (64, 32, 16, 8)]
    context = DiffGuideContext()
    enhanced, auxiliary = context(tar, difference, return_aux=True)
    assert all(torch.equal(a, b) for a, b in zip(enhanced, tar))
    assert len(auxiliary["guide_logits"]) == 4
    _, auxiliary = context(tar, difference, return_aux=False)
    assert auxiliary is None
    assert isinstance(HRALSDContext(), HRALSDContext)


def test_component_labels_match_scipy():
    """The row-run union-find must reproduce scipy's 8-connected component areas."""
    try:
        import numpy as np
        from scipy import ndimage
    except ImportError:
        print("[SKIP] scipy is not installed")
        return
    import numpy as np
    from model.metric_tool import component_stats

    rng = np.random.default_rng(0)
    for _ in range(100):
        shape = (int(rng.integers(1, 18)), int(rng.integers(1, 18)))
        mask = rng.random(shape) < float(rng.uniform(0.05, 0.5))
        labeled, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        expected = sorted(np.bincount(labeled.ravel())[1:].tolist())
        actual = sorted(area for area, _ in component_stats(mask, mask))
        assert actual == expected, (shape, expected, actual)


def test_component_recall_reads_area_strata_and_background():
    """Tiny objects count by 8-connected area; uncovered ones are not detected."""
    import numpy as np
    from model.metric_tool import ComponentRecall

    truth = np.zeros((8, 8), dtype=bool)
    truth[1, 1] = True                      # one component, area 1
    truth[6, 5:7] = True                    # one component, area 2
    covered = truth.copy()                  # recalls both tiny objects
    missed = truth.copy()
    missed[1, 1] = False                    # drops the 1 px object entirely
    meter = ComponentRecall()
    meter.update(covered[None], truth[None])
    meter.update(missed[None], truth[None])
    scores = meter.scores()
    tiny = scores["by_area"]["1-16"]
    assert tiny["components"] == 4 and tiny["detected"] == 3
    assert abs(tiny["component_recall"] - 0.75) < 1e-9
    assert scores["background"]["fp_pixels"] == 0
    assert scores["background"]["fp_rate"] == 0.0


def test_hra_diagnostics_accumulate_over_validation():
    """Diagnostics must cover every validation batch, not only the last one."""
    torch.manual_seed(23)
    model = HRALocalDecomposition(geometry="lorentz", detail=True, d=16)
    model.collect_diag = True
    model.begin_accumulation()
    for _ in range(2):
        stem_a = torch.randn(2, 16, 32, 16)
        stem_b = stem_a + 0.3 * torch.randn_like(stem_a)
        d1 = torch.randn(2, 64, 16, 8)
        hidden = torch.randn(2, 64, 32, 16)
        mask = torch.zeros(2, 1, 64, 32)
        mask[:, :, 8:24, 8:24] = 1.0
        model(stem_a, stem_b, d1, hidden, mask=mask)
    summary = model.finish_accumulation()
    assert summary["validation_batches"] == 2
    assert summary["low_rms"] > 0 and summary["high_rms"] > 0
    assert summary["evidence_rms"] > 0 and summary["update_rms"] >= 0
    assert summary["update_to_fine_ratio"] >= 0
    assert 0.25 <= summary["gate_mean"] <= 1.0
    assert 0.25 <= summary["gate_change_mean"] <= 1.0
    assert 0.25 <= summary["gate_background_mean"] <= 1.0
    assert "gamma_rms" in summary and summary["gamma_rms"] >= 0
    assert "gamma_max" in summary and summary["gamma_max"] >= 0
    assert model.accumulator is None


def test_centre_weight_keeps_more_of_an_isolated_pixel():
    isolated = torch.zeros(1, 1, 5, 5)
    isolated[0, 0, 2, 2] = 1.0
    pooled = avg3(isolated)
    assert torch.allclose(pooled[0, 0, 2, 2], torch.tensor(4 / 16))
    uniform = torch.nn.functional.avg_pool2d(
        torch.nn.functional.pad(isolated, (1, 1, 1, 1), mode="replicate"), 3, 1)
    assert float(pooled.max()) > float(uniform.max())


def test_update_is_not_a_linear_logit_residual():
    torch.manual_seed(13)
    from model.casa_net import FineRefine
    fine = FineRefine(stem_channels=32, dim=64).eval()
    with torch.no_grad():
        fine.out.weight.normal_(0, 0.05)
        fine.out.bias.fill_(0.01)
    h1, h2 = torch.randn(1, 64, 8, 8), torch.randn(1, 64, 8, 8)
    update = torch.randn(1, 64, 8, 8)
    with torch.no_grad():
        first = fine.head_out(h1 + update) - fine.head_out(h1)
        second = fine.head_out(h2 + update) - fine.head_out(h2)
    assert not torch.allclose(first, second, atol=1e-5)


if __name__ == "__main__":
    # ``python models/test_hra_lsd.py`` (pytest also collects the same test_*
    # functions); the runner keeps the precheck usable without pytest.
    failures = 0
    for _name in sorted(name for name in dir() if name.startswith("test_")):
        try:
            globals()[_name]()
        except Exception as _error:  # noqa: BLE001 - reported, then the run fails
            failures += 1
            print(f"[FAIL] {_name}: {_error!r}")
        else:
            print(f"[PASS] {_name}")
    if failures:
        raise SystemExit(f"{failures} test(s) failed")
    print("[PASS] all Run13 HRA-LSD tests")
