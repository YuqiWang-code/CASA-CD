"""CPU audit for Run1: job matrix, CLI, parameters, deploy parity, folding, gradients.

The two arms differ by one factor only: ``CTRL`` trains the multi-branch
structural re-parameterization graph, ``LREPOPT`` replaces every foldable block
with its single-convolution Grad-Mult equivalent.  The audit proves (a) the
parameter budgets, (b) that the deployed networks are structurally identical,
(c) the fold consistency, and (d) that gradients actually enter the replaced
layers in both arms.
"""
import copy
import os
import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models_RepH" / "Code")
sys.path.insert(0, RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS)

from model.casa_net import CASANet  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm, seed=0):
    torch.manual_seed(seed)
    return CASANet(None, **C.context_kwargs(arm)).eval()


def check_matrix():
    jobs = C.experiments()
    expected = {(arm, dataset) for dataset in C.DATASETS for arm in C.ARM_ORDER}
    assert len(jobs) == 8 and set(jobs) == expected, (len(jobs), jobs)
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.SEEDS == (2334, 2335), C.SEEDS
    for base in C.BASE_ORDER:
        seeds = sorted(C.seed_of(arm) for arm in C.ARM_ORDER if C.base_of(arm) == base)
        assert seeds == list(C.SEEDS), (base, seeds)
    assert C.BASE_ARMS["CTRL"] == dict(module="manifold", tar="cg", reparam_mode="reparam")
    assert C.BASE_ARMS["LREPOPT"] == dict(module="manifold", tar="cg", reparam_mode="lrepopt")
    assert C.ACCURACY_GATE["floor"] == -0.39 and C.ACCURACY_GATE["improvement"] == 0.39
    assert C.ACCURACY_GATE["versus"] == "CTRL" and C.ACCURACY_GATE["candidate"] == "LREPOPT"
    assert C.EFFICIENCY_GATE["train_params_saved"] == 49619
    assert C.EFFICIENCY_GATE["deploy_params_delta"] == 0
    assert C.PRIMARY_CONTRAST == ("LREPOPT", "CTRL")
    print("[VALIDATE] matrix: 2 arms x 2 seeds x 2 datasets = 8 jobs, no reused weights")


def check_cli():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {none,hyperbolic,qkv,matched,difference,manifold}",
                 "--tar-variant", "--decoder-variant {reparam,plain,none}",
                 "--reparam-mode {reparam,lrepopt}", "--aggregate {lorentz,euclidean}",
                 "--prototype-pooling {euclidean,lorentz}",
                 "--selection-split {test,val}", "--per-image-metrics"):
        assert flag in help_text, flag
    print("[VALIDATE] CLI")


def deploy_signature(model):
    """The (class, weight shape, bias shape) sequence of every parameterised module."""
    rows = []
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.LayerNorm)):
            weight = tuple(module.weight.shape) if hasattr(module, "weight") and module.weight is not None else None
            bias = tuple(module.bias.shape) if module.bias is not None else None
            rows.append((module.__class__.__name__, weight, bias))
    return rows


def check_models():
    a = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(3))
    b = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(4))
    models = {}
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        with torch.no_grad():
            values = model(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 256, 256) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        folded = copy.deepcopy(model).switch_to_deploy().eval()
        with torch.no_grad():
            folded_values = folded(a, b)
        difference = float((values[0] - folded_values[0]).abs().max())
        binary = int(((values[0] > 0.5) != (folded_values[0] > 0.5)).sum())
        if base == "CTRL":
            assert difference < 2e-4, (arm, difference)
        else:
            assert difference == 0.0, (arm, difference)
        assert binary == 0, (arm, binary)
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        models[base] = (model, folded)
        print(f"[VALIDATE] {arm}: params {count(model)}, fold maxdiff {difference:.3e}, binary {binary}")
    # Deploy parity: the deployed networks must be the same architecture.
    sig_ctrl = deploy_signature(models["CTRL"][1])
    sig_lrep = deploy_signature(models["LREPOPT"][1])
    assert sig_ctrl == sig_lrep, "deploy graphs differ"
    assert C.DEPLOY_PARAMS["CTRL-2334"] == C.DEPLOY_PARAMS["LREPOPT-2334"]
    print("[VALIDATE] deploy parity: identical parameterised layer sequences "
          f"({len(sig_ctrl)} layers, {count(models['LREPOPT'][1])} params)")


def check_gradients():
    """One real BCE step: gradients must enter the replaced layers of both arms."""
    target = (torch.rand(2, 1, 256, 256, generator=torch.Generator().manual_seed(5)) > 0.9).float()
    probes = dict(CTRL=["tar.stage1.block.dw.dw3", "decoder.fuse3.fuse_c"],
                  LREPOPT=["tar.stage1.block.dw.dw", "decoder.fuse3.fuse"])
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        torch.manual_seed(C.seed_for(arm))
        model = CASANet(None, **C.context_kwargs(arm)).train()
        a = torch.randn(2, 3, 256, 256, generator=torch.Generator().manual_seed(6))
        b = torch.randn(2, 3, 256, 256, generator=torch.Generator().manual_seed(7))
        outputs = model(a, b)
        logits = [torch.logit(v.clamp(1e-6, 1 - 1e-6)) for v in outputs]
        loss = sum(F.binary_cross_entropy_with_logits(v, target) for v in logits) / 4
        loss.backward()
        names = dict(model.named_modules())
        for name in probes[base]:
            module = names.get(name)
            assert module is not None, (arm, name)
            assert module.weight.grad is not None, (arm, name, "no gradient")
            assert float(module.weight.grad.abs().max()) > 0, (arm, name, "zero gradient")
        print(f"[VALIDATE] gradients enter {arm}: {probes[base]}")
        del model


def main():
    torch.set_num_threads(4)
    check_matrix()
    check_cli()
    check_models()
    check_gradients()
    print("[VALIDATE] Run1 CPU audit passed")


if __name__ == "__main__":
    main()
