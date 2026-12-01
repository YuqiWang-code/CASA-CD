"""Unit tests for the Run13 pre-Run14 diagnostics.

Run with ``python tools/CASA-MinorGoal/Run13_diagnostics/test_diagnostics.py``
(the repository has no pytest on the training machine).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODELS = Path(os.environ.get("RUN13_MODELS", str(HERE.parents[2] / "runtime" / "models")))
if not (MODELS / "model").is_dir():
    MODELS = HERE.parents[2] / "models"
sys.path.insert(0, str(MODELS))

import common as C
import branch_probe


def _lsd_model(geometry="euclidean", detail=True, seed=7):
    from model.casa_net import CASANet
    torch.manual_seed(seed)
    model = CASANet(None, module="lsd", context_seed=seed, tar_variant="cg",
                    decoder_variant="reparam", lsd_geometry=geometry,
                    lsd_detail=detail, lsd_dim=16)
    model.eval()
    with torch.no_grad():
        torch.nn.init.normal_(model.fine.out.weight, std=0.02)
        torch.nn.init.constant_(model.fine.out.bias, 0.01)
        model.context.residual.gamma.fill_(0.3)
    return model


def _ctrl_model(seed=7):
    from model.casa_net import CASANet
    torch.manual_seed(seed)
    model = CASANet(None, module="guide", context_seed=seed, tar_variant="cg",
                    decoder_variant="reparam")
    model.eval()
    return model


def test_full_matches_native_forward():
    model = _lsd_model()
    torch.manual_seed(0)
    a = torch.randn(2, 3, 128, 128)
    b = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        logits, _, _ = branch_probe.readouts(model, a, b)
        reference = model(a, b)[0]
    full = model._resize(logits["full"], a.shape[-2:]).sigmoid()
    assert torch.allclose(full, reference, atol=1e-6), "full != forward"
    assert torch.equal(full > 0.5, reference > 0.5)


def test_ctrl_has_no_update():
    model = _ctrl_model()
    torch.manual_seed(1)
    a = torch.randn(1, 3, 128, 128)
    b = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        logits, internals, _ = branch_probe.readouts(model, a, b)
    assert torch.equal(logits["full"], logits["no_hra"])
    assert torch.equal(logits["no_original_fine"], logits["zero_hidden"])
    assert float(internals["update"].abs().max()) == 0.0


def test_zero_hidden_differs_from_coarse_only():
    model = _lsd_model()
    torch.manual_seed(2)
    a = torch.randn(1, 3, 128, 128)
    b = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        logits, _, _ = branch_probe.readouts(model, a, b)
    assert not torch.allclose(logits["zero_hidden"], logits["coarse_only"], atol=1e-5)
    assert float((logits["zero_hidden"] - logits["coarse_only"]).abs().mean()) > 1e-4


def test_component_labels_match_scipy():
    rng = np.random.default_rng(0)
    for _ in range(200):
        height = int(rng.integers(1, 18))
        width = int(rng.integers(1, 18))
        mask = rng.random((height, width)) < rng.uniform(0.05, 0.6)
        labels, areas = C.label_components(mask)
        try:
            from scipy import ndimage
        except ImportError:
            return
        reference, count = ndimage.label(mask, structure=np.ones((3, 3)))
        expected = np.bincount(reference.ravel())[1:]
        assert sorted(areas.tolist()) == sorted(int(v) for v in expected), "area mismatch"
        assert labels.shape == mask.shape
    single = np.zeros((5, 5), dtype=bool)
    single[2, 2] = True
    _, areas = C.label_components(single)
    assert areas.tolist() == [1]


def test_extract_lsd_matches_module():
    model = _lsd_model("lorentz")
    res = model.context.residual
    torch.manual_seed(3)
    stem_a = torch.randn(2, 16, 128, 128)
    stem_b = torch.randn(2, 16, 128, 128)
    d1 = torch.randn(2, 64, 64, 64)
    hidden = torch.randn(2, 64, 128, 128)
    with torch.no_grad():
        native = C.extract_lsd(res, stem_a, stem_b, d1)
        expected = res(stem_a, stem_b, d1, hidden)
    assert torch.allclose(hidden + native["update"], expected, atol=1e-6)


def test_same_inputs_zero_evidence():
    model = _lsd_model("lorentz")
    res = model.context.residual
    torch.manual_seed(4)
    stem = torch.randn(1, 16, 128, 128)
    d1 = torch.randn(1, 64, 64, 64)
    with torch.no_grad():
        parts = C.extract_lsd(res, stem, stem, d1)
    assert float(parts["low"].abs().max()) == 0.0
    assert float(parts["high"].abs().max()) == 0.0
    assert float(parts["update"].abs().max()) == 0.0


def test_geometry_swap_does_not_touch_parameters():
    model = _lsd_model("euclidean")
    res = model.context.residual
    before = {name: value.clone() for name, value in model.state_dict().items()
              if ".running_" in name or ".num_batches" in name}
    params = {name: value.clone() for name, value in model.named_parameters()}
    torch.manual_seed(5)
    stem_a = torch.randn(1, 16, 128, 128)
    stem_b = torch.randn(1, 16, 128, 128)
    d1 = torch.randn(1, 64, 64, 64)
    with torch.no_grad():
        C.extract_lsd(res, stem_a, stem_b, d1, geometry="euclidean")
        C.extract_lsd(res, stem_a, stem_b, d1, geometry="lorentz")
    for name, value in model.named_parameters():
        assert torch.equal(params[name], value), f"parameter changed: {name}"
    for name, value in model.state_dict().items():
        if name in before:
            assert torch.equal(before[name], value), f"buffer changed: {name}"


def test_temporal_swap_antisymmetry():
    model = _lsd_model("lorentz")
    res = model.context.residual
    torch.manual_seed(6)
    stem_a = torch.randn(1, 16, 128, 128)
    stem_b = torch.randn(1, 16, 128, 128)
    d1 = torch.randn(1, 64, 64, 64)
    with torch.no_grad():
        forward = C.extract_lsd(res, stem_a, stem_b, d1)
        backward = C.extract_lsd(res, stem_b, stem_a, d1)
    assert torch.allclose(forward["low"], -backward["low"], atol=1e-5)
    assert torch.allclose(forward["high"], -backward["high"], atol=1e-5)
    assert torch.allclose(forward["low"].abs(), backward["low"].abs(), atol=1e-5)


def test_fp64_distance_reference():
    from model.layers.lorentz_ops import point_displacement_and_sq_distance
    torch.manual_seed(7)
    a = torch.randn(3, 16, 32, 32, dtype=torch.float64)
    b = torch.randn(3, 16, 32, 32, dtype=torch.float64)
    displacement, squared = point_displacement_and_sq_distance(a, b, "lorentz")
    ta = torch.sqrt(1 + a.square().sum(1, keepdim=True))
    tb = torch.sqrt(1 + b.square().sum(1, keepdim=True))
    inner = ta * tb - (a * b).sum(1, keepdim=True)
    xi = (inner - 1).clamp_min(0)
    reference = torch.log1p(xi + torch.sqrt(xi * (xi + 2))).square()
    assert torch.allclose(squared, reference, atol=1e-8, rtol=1e-7)
    assert torch.allclose(displacement.square().sum(1, keepdim=True), squared,
                          atol=1e-8, rtol=1e-7)


def test_fast_component_recall_matches_metric_tool():
    from model.metric_tool import ComponentRecall
    rng = np.random.default_rng(31)
    fast, slow = C.FastComponentRecall(), ComponentRecall()
    for _ in range(15):
        gt = rng.random((3, 64, 64)) < 0.05
        pred = rng.random((3, 64, 64)) < 0.04
        fast.update(pred, gt)
        slow.update(pred, gt)
    left, right = fast.scores(), slow.scores()
    assert left["overall"] == right["overall"]
    assert left["background"] == right["background"]
    for label in left["by_area"]:
        assert left["by_area"][label] == right["by_area"][label], label


def test_component_update_thresholds_float_probabilities():
    rng = np.random.default_rng(5)
    gt = rng.random((2, 32, 32)) < 0.1
    probability = gt.astype(np.float32) * 0.9 + 0.05
    accumulator = C.FastComponentRecall()
    accumulator.update(probability, gt)
    scores = accumulator.scores()
    assert scores["overall"]["tp_pixels"] == int(gt.sum())
    assert scores["background"]["fp_pixels"] == 0


def test_streaming_counts_match_single_batch():
    rng = np.random.default_rng(8)
    prediction = rng.random((4, 32, 32)) > 0.5
    target = rng.random((4, 32, 32)) > 0.7
    whole = C.Counts()
    whole.add(prediction, target)
    split = C.Counts()
    split.add(prediction[:2], target[:2])
    split.add(prediction[2:], target[2:])
    assert whole.rates() == split.rates()
    whole_boundary = C.BoundaryCounts()
    whole_boundary.add(prediction, target)
    split_boundary = C.BoundaryCounts()
    split_boundary.add(prediction[:2], target[:2])
    split_boundary.add(prediction[2:], target[2:])
    assert whole_boundary.scores() == split_boundary.scores()


def test_auc_ap_sanity():
    scores = np.array([0.9, 0.8, 0.3, 0.2])
    labels = np.array([True, True, False, False])
    result = __import__("discrimination").auc_ap(scores, labels)
    assert abs(result["auc"] - 1.0) < 1e-12
    assert abs(result["ap"] - 1.0) < 1e-12
    inverted = __import__("discrimination").auc_ap(-scores, labels)
    assert abs(inverted["auc"] - 0.0) < 1e-12
    same = __import__("discrimination").auc_ap(np.ones(4), labels)
    assert abs(same["auc"] - 0.5) < 1e-12


def test_paired_bootstrap_is_reproducible():
    deltas = np.linspace(-0.5, 0.9, 37)
    first = C.paired_bootstrap(deltas)
    second = C.paired_bootstrap(deltas)
    assert first == second


def test_no_nan_on_constant_input():
    model = _lsd_model("lorentz")
    res = model.context.residual
    stem_a = torch.zeros(1, 16, 128, 128)
    stem_b = torch.zeros(1, 16, 128, 128)
    d1 = torch.zeros(1, 64, 64, 64)
    with torch.no_grad():
        parts = C.extract_lsd(res, stem_a, stem_b, d1)
    for key in ("low", "high", "evidence", "gate", "update"):
        assert torch.isfinite(parts[key]).all(), f"non-finite {key}"


def main():
    failures = 0
    for name in sorted(globals()):
        if not name.startswith("test_"):
            continue
        try:
            globals()[name]()
        except Exception as error:  # noqa: BLE001 - report every failure
            failures += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
        else:
            print(f"PASS {name}")
    print(f"{'FAILED' if failures else 'OK'}: {failures} failure(s)")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
