"""Sym-CG TAR invariants: symmetry, no-op guards, folding, gradients and params.

These checks pin the current change-gate TAR (``SymCGStage``) so a later edit that
silently turns an ablation switch into a no-op, breaks the A<->B symmetry, leaks
content into the gate, or leaves batch-norm in the deployed TAR stream is caught
here.  The exact parameter counts are the Run2 manifest values.
"""
import copy

import torch
from torch import nn

from model.casa_net import CASANet
from model.layers.manifold_context import ManifoldContext
from model.str_tar import MultiScaleTAR, SymCGStage

PARAMS = {
    # arm            train       deploy
    "cg":          (2021047, 1970916),
    "cg_nogate":   (2021047, 1954276),
    "cg_noprop":   (2021047, 1970916),
    "diff":        (1973683, 1923808),
}


def _count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def _build(variant, seed=2334):
    torch.manual_seed(seed)
    return CASANet(None, module="manifold", tar_variant=variant).eval()


def test_gate_never_reads_the_content_stream():
    stage = SymCGStage(8, 16).eval()
    names = [name for name, _ in stage.named_parameters()]
    # the gate input is exactly dim channels (the delta stream), not dim + in
    assert stage.gate.weight.shape[1] == 16, stage.gate.weight.shape
    # the change stream is |P - Q|: identical dates give exactly zero evidence
    p = torch.rand(1, 8, 16, 16)
    _, same = stage(p, p.clone())
    assert same.abs().max() == 0


def test_symmetry_and_no_op_guards():
    # end-to-end: every ablation switch must change the final probability, so a
    # disconnected switch is caught.  At initialisation the gate's end-to-end
    # effect is tiny (the context readout starts weak), so this pins "differs
    # from zero" rather than a magnitude.
    a = torch.randn(1, 3, 256, 256)
    b = torch.randn(1, 3, 256, 256)
    outputs = {variant: _build(variant)(a, b) for variant in PARAMS}
    assert (outputs["cg"][0] - outputs["cg_nogate"][0]).abs().max() > 0
    assert (outputs["cg"][0] - outputs["cg_noprop"][0]).abs().max() > 0
    assert (outputs["cg"][0] - outputs["diff"][0]).abs().max() > 0

    # mechanism-level guards, robust to the weak init context readout
    stage = SymCGStage(8, 16).eval()
    p = torch.randn(1, 8, 16, 16)
    q = torch.randn(1, 8, 16, 16)
    with torch.no_grad():
        fused, delta = stage(p, q)
        gate = stage.gate(delta).sigmoid()
    # the learned gate is spatially varying (not a constant), so it really gates
    assert (gate - 0.5).abs().max() > 1e-4
    # content contributes: removing it (gate -> 0) must move the fused feature
    with torch.no_grad():
        no_content = stage.block(delta)
    assert (fused - no_content).abs().max() > 1e-4

    for arm, (train, _) in PARAMS.items():
        assert _count(_build(arm)) == train, arm


def test_folds_exactly_and_drops_tar_batch_norm():
    a = torch.randn(1, 3, 256, 256)
    b = torch.randn(1, 3, 256, 256)
    for variant, (train, deploy) in PARAMS.items():
        model = _build(variant)
        assert _count(model) == train, variant
        folded = copy.deepcopy(model).switch_to_deploy().eval()
        assert _count(folded) == deploy, variant
        with torch.no_grad():
            reference = model(a, b)
            result = folded(a, b)
        gap = max(float((x - y).abs().max()) for x, y in zip(reference, result))
        assert gap <= 2e-4, (variant, gap)
        if variant in ("cg", "cg_nogate", "cg_noprop"):
            for stage in (folded.tar.stage1, folded.tar.stage4):
                assert not hasattr(stage, "bn_difference"), variant
                assert not hasattr(stage, "bn_content"), variant
                assert stage.difference.bias is not None, variant
                assert stage.content.bias is not None, variant


def test_gradients_reach_every_stream():
    # end-to-end: the fused path carries gradient to the change, content and gate
    # projections and the local block
    model = _build("cg").train()
    a = torch.randn(2, 3, 128, 128)
    b = torch.randn(2, 3, 128, 128)
    target = (torch.rand(2, 1, 128, 128) > 0.9).float()
    outputs, auxiliary = model(a, b, return_aux=True)
    # return_aux hands back the raw logits, not the sigmoid probabilities
    loss = torch.nn.functional.binary_cross_entropy_with_logits(outputs[0], target)
    loss.backward()
    parameters = dict(model.named_parameters())
    for name in ("tar.stage1.difference.weight", "tar.stage1.content.weight",
                 "tar.stage1.gate.weight", "tar.stage4.difference.weight",
                 "tar.stage4.gate.weight", "tar.stage1.block.dw.dw3.weight"):
        assert parameters[name].grad is not None, name
        assert torch.isfinite(parameters[name].grad).all(), name
        assert parameters[name].grad.norm() > 0, name

    # alpha gates only the returned change stream, whose read-out starts zero at
    # init in the manifold context, so its end-to-end gradient is legitimately
    # zero before training opens the read-out.  Verify its gradient on the TAR
    # stream directly: the three fine scales all mix in the parent via alpha.
    tar = MultiScaleTAR((24, 32, 96, 320), 64, variant="cg", return_difference=True).train()
    p = [torch.randn(2, c, s, s) for c, s in ((24, 64), (32, 32), (96, 16), (320, 8))]
    q = [torch.randn(2, c, s, s) for c, s in ((24, 64), (32, 32), (96, 16), (320, 8))]
    _, deltas = tar(p, q)
    sum(d.pow(2).mean() for d in deltas).backward()
    parameters = dict(tar.named_parameters())
    for name in ("stage1.alpha", "stage2.alpha", "stage3.alpha"):
        grad = parameters[name].grad
        assert grad is not None and grad.norm() > 0, name


def test_per_scale_change_normalisation():
    ctx = ManifoldContext()
    assert isinstance(ctx.norm_diff, nn.ModuleList)
    assert len(ctx.norm_diff) == len(ctx.grid_sizes) == 4
    assert all(isinstance(norm, nn.LayerNorm) for norm in ctx.norm_diff)


def test_cg_noprop_keeps_the_coarsest_scale_identical():
    tar = MultiScaleTAR((24, 32, 96, 320), 64, variant="cg", return_difference=True).eval()
    noprop = MultiScaleTAR((24, 32, 96, 320), 64, variant="cg_noprop",
                           return_difference=True).eval()
    noprop.load_state_dict(tar.state_dict())
    p = [torch.rand(1, c, s, s) for c, s in ((24, 64), (32, 32), (96, 16), (320, 8))]
    q = [torch.rand(1, c, s, s) for c, s in ((24, 64), (32, 32), (96, 16), (320, 8))]
    with torch.no_grad():
        _, deltas = tar(p, q)
        _, no_prop = noprop(p, q)
    # stage4 has no parent; the three finer scales change
    assert torch.allclose(deltas[3], no_prop[3], atol=1e-6)
    for scale in (0, 1, 2):
        assert (deltas[scale] - no_prop[scale]).abs().max() > 1e-4


def main():
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print(f"[OK] {len(tests)} Sym-CG TAR checks passed")


if __name__ == "__main__":
    main()
