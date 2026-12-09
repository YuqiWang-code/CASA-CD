"""LRepOpt: single-conv Grad-Mult re-parameterization vs the multi-branch reparam tree.

Covers: same-seed initialization equivalence (LRepOpt starts from the folded
function of the reparam arm), parameter budgets (lrepopt trains exactly at the
reparam deploy budget), no-op deployment (max diff 0), GradMultAdam gradient
multiplicity, wiring for every TAR variant and non-zero gradients.
"""
import copy

import torch
from torch import nn

from model.casa_net import CASANet
from model.str_dcr import DCRDecoder, build_decoder
from model.str_lrepopt import (LRepDW3, LRepLocalBlock, LRepPairFuse1x1, LRepPW1x1,
                               LRepSPPBlock, LRepTemporal1x1)
from model.str_tar import MultiScaleTAR
from train_CASA import GradMultAdam


def init_equivalence(variant, image):
    """Both arms, same seed: the LRepOpt model must start from the folded reparam function."""
    torch.manual_seed(2333)
    reparam = CASANet(None, module="none", context_seed=2333, tar_variant=variant,
                      decoder_variant="reparam").eval()
    folded = copy.deepcopy(reparam).eval().switch_to_deploy()
    torch.manual_seed(2333)
    lrepopt = CASANet(None, module="none", context_seed=2333, tar_variant=variant,
                      decoder_variant="reparam", reparam_mode="lrepopt").eval()
    with torch.no_grad():
        reparam_outputs = reparam(image[:, :3], image[:, 3:])
        folded_outputs = folded(image[:, :3], image[:, 3:])
        lrepopt_outputs = lrepopt(image[:, :3], image[:, 3:])
    assert all(torch.allclose(a, b, atol=2e-4) for a, b in zip(reparam_outputs, folded_outputs)), variant
    difference = max(float((a - b).abs().max()) for a, b in zip(folded_outputs, lrepopt_outputs))
    assert difference < 5e-2, (variant, difference)
    print(f"init equivalence [{variant}]: lrepopt vs folded reparam max diff {difference:.3e}")
    return reparam, folded, lrepopt, reparam_outputs, lrepopt_outputs


def main():
    torch.set_num_threads(4)
    image = torch.randn(2, 6, 64, 64)

    # 1. same seed => same starting function for every foldable TAR variant.
    reparam, folded, lrepopt, base, moved = init_equivalence("cg", image)
    for variant in ("reparam", "spp", "spp1"):
        init_equivalence(variant, image)

    # 2. parameter budgets: lrepopt trains exactly at the reparam deploy budget.
    reparam_train = sum(p.numel() for p in reparam.parameters())
    reparam_deploy = sum(p.numel() for p in folded.parameters())
    lrepopt_train = sum(p.numel() for p in lrepopt.parameters())
    assert reparam_train > lrepopt_train, (reparam_train, lrepopt_train)
    assert lrepopt_train == reparam_deploy, (lrepopt_train, reparam_deploy)
    print(f"params: reparam train {reparam_train} -> deploy {reparam_deploy}; "
          f"lrepopt train == deploy {lrepopt_train}")

    # 3. deployment is a no-op for lrepopt: the deployed model is bit-identical.
    lrepopt_deploy = copy.deepcopy(lrepopt).eval().switch_to_deploy()
    with torch.no_grad():
        before = lrepopt(image[:, :3], image[:, 3:])
        after = lrepopt_deploy(image[:, :3], image[:, 3:])
    deploy_difference = max(float((a - b).abs().max()) for a, b in zip(before, after))
    assert deploy_difference == 0.0, deploy_difference
    assert sum(p.numel() for p in lrepopt_deploy.parameters()) == lrepopt_train
    print("lrepopt switch_to_deploy is a no-op: max diff 0.0")

    # 4. no-op guard: under identical training data both arms actually train and
    #    diverge from their common start (LRepOpt is not a frozen copy of CTRL).
    torch.manual_seed(7)
    reparam2 = CASANet(None, module="none", context_seed=2333, tar_variant="cg",
                       decoder_variant="reparam")
    torch.manual_seed(7)
    lrepopt2 = CASANet(None, module="none", context_seed=2333, tar_variant="cg",
                       decoder_variant="reparam", reparam_mode="lrepopt")
    optimizer_r = torch.optim.Adam(reparam2.parameters(), lr=5e-4)
    optimizer_l = GradMultAdam(lrepopt2, lrepopt2.parameters(), lr=5e-4)
    losses = nn.BCEWithLogitsLoss()
    target = (torch.rand(2, 1, 64, 64) > 0.5).float()
    for _ in range(50):
        for model, optimizer in ((reparam2, optimizer_r), (lrepopt2, optimizer_l)):
            optimizer.zero_grad()
            logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
            losses(logits[0], target).backward()
            optimizer.step()
    with torch.no_grad():
        out_r = reparam2(image[:, :3], image[:, 3:])[0]
        out_l = lrepopt2(image[:, :3], image[:, 3:])[0]
    assert torch.isfinite(out_r).all() and torch.isfinite(out_l).all()
    trained_difference = float((out_r - out_l).abs().max())
    assert trained_difference > 1e-3, trained_difference
    print(f"after 50 identical training steps the arms diverge: {trained_difference:.3e}")

    # 5. GradMultAdam multiplies the stored gradients by the branch multiplicity.
    for block, expected_w, expected_b in ((LRepDW3(8), 4.0, 3.0),
                                          (LRepPW1x1(8), 2.0, 2.0),
                                          (LRepTemporal1x1(8, 8), 3.0, 3.0),
                                          (LRepPairFuse1x1(8), 3.0, 3.0)):
        x = torch.randn(2, 8, 16, 16)
        target = block(x) if block.__class__.__name__ not in ("LRepTemporal1x1", "LRepPairFuse1x1") \
            else block(x, x)
        target.pow(2).mean().backward()
        parameters = [parameter for parameter in block.parameters()]
        weight = block.dw.weight if hasattr(block, "dw") else \
            block.pw.weight if hasattr(block, "pw") else \
            block.proj.weight if hasattr(block, "proj") else block.fuse.weight
        bias = weight if False else [parameter for parameter in block.parameters()
                                     if parameter is not weight][0]
        saved = (weight.grad.clone(), bias.grad.clone())
        GradMultAdam(block, parameters, lr=1e-3).step()
        assert torch.allclose(weight.grad, saved[0] * expected_w), block.__class__.__name__
        assert torch.allclose(bias.grad, saved[1] * expected_b), block.__class__.__name__
    print("GradMultAdam: weight/bias multiplicities applied (DW3 4/3, PW 2/2, temporal 3/3, fuse 3/3)")

    # ... and degenerates to plain Adam for a model without LRepOpt convolutions.
    assert len(GradMultAdam(reparam, reparam.parameters())._grad_mult) == 0
    assert len(GradMultAdam(lrepopt, lrepopt.parameters())._grad_mult) > 0

    # 6. wiring and validation.
    for factory in (lambda: MultiScaleTAR(reparam_mode="bogus"),
                    lambda: DCRDecoder(reparam_mode="bogus"),
                    lambda: build_decoder(reparam_mode="bogus"),
                    lambda: CASANet(None, reparam_mode="bogus")):
        try:
            factory()
        except ValueError:
            pass
        else:
            raise AssertionError("unknown reparam_mode must be rejected")
    stage = MultiScaleTAR(variant="reparam", reparam_mode="lrepopt")
    assert isinstance(stage.stage1.temporal, LRepTemporal1x1)
    assert isinstance(stage.stage1.block, LRepLocalBlock)
    assert hasattr(stage.stage1.block.dw.dw, "grad_mult_w")
    spp_stage = MultiScaleTAR(variant="spp", reparam_mode="lrepopt")
    assert isinstance(spp_stage.stage1.spp, LRepSPPBlock)
    assert hasattr(spp_stage.stage1.spp.dw, "grad_mult_w")
    assert hasattr(spp_stage.stage1.spp.pw, "grad_mult_w")
    cg_stage = MultiScaleTAR(variant="cg", reparam_mode="lrepopt")
    assert isinstance(cg_stage.stage1.block, LRepLocalBlock)
    decoder = DCRDecoder(variant="reparam", reparam_mode="lrepopt")
    assert isinstance(decoder.fuse1, LRepPairFuse1x1) and isinstance(decoder.refine, LRepLocalBlock)

    # 7. gradients reach every lrepopt block family.
    model = CASANet(None, module="none", context_seed=2333, tar_variant="cg",
                    decoder_variant="reparam", reparam_mode="lrepopt")
    losses = nn.BCEWithLogitsLoss()
    logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
    losses(logits[0], (torch.rand(2, 1, 64, 64) > .5).float()).backward()
    parameters = dict(model.named_parameters())
    for name in ("tar.stage1.block.dw.dw.weight", "tar.stage1.block.pw.pw.weight",
                 "tar.stage4.block.dw.dw.weight", "tar.stage1.content.weight",
                 "decoder.fuse1.fuse.weight", "decoder.refine.dw.dw.weight"):
        assert parameters[name].grad is not None, name
        assert torch.isfinite(parameters[name].grad).all(), name
        assert parameters[name].grad.norm() > 0, name

    print("LRepOpt: init equivalence, parameter budgets, no-op deploy, Grad-Mult and gradients PASS")


if __name__ == "__main__":
    main()
