"""CPU audit for Run2: job matrix, CLI, parameters, deploy parity, folding, gradients.

Three arms share one backbone: ``REPARAM`` trains the BN-based multi-branch
re-parameterization, ``LREPEXPAND`` replaces every foldable block with the
hyperbolic multi-branch LRepExpand graph (train branches -> one folded conv,
exact at deploy through the shared anchor), and ``LREPEXPAND_HRA`` adds the
``hra_opt`` residual on top of the Lorentz-manifold readout.  The audit proves
(a) the parameter budgets, (b) that the deployed graphs are structurally the
same, (c) the fold consistency, and (d) that gradients actually enter the
replaced layers in every arm.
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
    assert len(jobs) == 12 and set(jobs) == expected, (len(jobs), jobs)
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.SEEDS == (2334, 2335), C.SEEDS
    for base in C.BASE_ORDER:
        seeds = sorted(C.seed_of(arm) for arm in C.ARM_ORDER if C.base_of(arm) == base)
        assert seeds == list(C.SEEDS), (base, seeds)
    assert C.BASE_ARMS["REPARAM"] == dict(module="manifold", tar="cg", reparam_mode="reparam",
                                          hra_opt=False)
    assert C.BASE_ARMS["LREPEXPAND"] == dict(module="manifold", tar="cg",
                                             reparam_mode="lrep_expand", hra_opt=False)
    assert C.BASE_ARMS["LREPEXPAND_HRA"] == dict(module="manifold", tar="cg",
                                                 reparam_mode="lrep_expand", hra_opt=True)
    assert C.ACCURACY_GATE["floor"] == -0.39 and C.ACCURACY_GATE["improvement"] == 0.39
    assert C.ACCURACY_GATE["versus"] == "REPARAM" and C.ACCURACY_GATE["candidate"] == "LREPEXPAND"
    assert C.HRA_GATE["versus"] == "LREPEXPAND" and C.HRA_GATE["candidate"] == "LREPEXPAND_HRA"
    assert C.EFFICIENCY_GATE["train_params_delta"] > 0
    assert C.EFFICIENCY_GATE["deploy_params_delta"] == 19  # one anchor scalar per block
    assert C.PRIMARY_CONTRAST == ("LREPEXPAND", "REPARAM")
    print("[VALIDATE] matrix: 3 arms x 2 seeds x 2 datasets = 12 jobs, no reused weights")


def check_cli():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {none,hyperbolic,qkv,matched,difference,manifold}",
                 "--tar-variant", "--decoder-variant {reparam,plain,none}",
                 "--reparam-mode {reparam,lrepopt,lrep_expand}", "--hra-opt",
                 "--aggregate {lorentz,euclidean}",
                 "--prototype-pooling {euclidean,lorentz}",
                 "--selection-split {test,val}", "--per-image-metrics"):
        assert flag in help_text, flag
    print("[VALIDATE] CLI")


def deploy_signature(model):
    """The (class, weight shape, bias shape) sequence of every parameterised module.

    ``residual_proj`` is the HRA arm's own deploy parameter (it only exists when
    ``hra_opt`` is on), so it is excluded from the structural parity check.
    """
    rows = []
    for name, module in model.named_modules():
        if "residual_proj" in name:
            continue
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
        if base == "REPARAM":
            assert difference < 2e-4, (arm, difference)
        else:
            assert difference == 0.0, (arm, difference)
        assert binary == 0, (arm, binary)
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        models[base] = (model, folded)
        print(f"[VALIDATE] {arm}: params {count(model)}, fold maxdiff {difference:.3e}, binary {binary}")
    # Deploy parity: the deployed graphs must be the same architecture.  The
    # LRepExpand anchors are plain Parameters (not modules), so the parameterised
    # layer sequences match REPARAM; the 19-scalar deploy delta is documented.
    base_deploy = deploy_signature(models["REPARAM"][1])
    for base in ("LREPEXPAND", "LREPEXPAND_HRA"):
        assert deploy_signature(models[base][1]) == base_deploy, (base, "deploy graphs differ")
    print("[VALIDATE] deploy parity: identical parameterised layer sequences "
          f"({len(base_deploy)} layers, {count(models['LREPEXPAND'][1])} params)")
    assert C.DEPLOY_PARAMS["REPARAM-2334"] + 19 == C.DEPLOY_PARAMS["LREPEXPAND-2334"]


def check_gradients():
    """One real BCE step: gradients must enter the replaced layers in every arm."""
    target = (torch.rand(2, 1, 256, 256, generator=torch.Generator().manual_seed(5)) > 0.9).float()
    probes = dict(
        REPARAM=["tar.stage1.block.dw.dw3", "decoder.fuse3.fuse_c"],
        LREPEXPAND=["tar.stage1.block.dw.dw3", "tar.stage1.block.pw.pw_main"],
        LREPEXPAND_HRA=["tar.stage1.block.dw.dw3", "tar.stage1.block.pw.pw_main",
                        "context.residual_proj"],
    )
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        torch.manual_seed(C.seed_for(arm))
        model = CASANet(None, **C.context_kwargs(arm)).train()
        if base == "LREPEXPAND_HRA":
            # the read-out weighting gamma_context is zero-initialized by design
            # (it keeps the initialization identical to the arm without hra_opt);
            # open it so the residual path actually carries gradient.
            model.context.gamma_context.data.fill_(0.1)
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
            grad = module.weight.grad if hasattr(module, "weight") else None
            if grad is None and hasattr(module, "bias"):
                grad = module.bias.grad
            assert grad is not None, (arm, name, "no gradient")
            assert float(grad.abs().max()) > 0, (arm, name, "zero gradient")
        print(f"[VALIDATE] gradients enter {arm}: {probes[base]}")
        del model


def main():
    torch.set_num_threads(4)
    check_matrix()
    check_cli()
    check_models()
    check_gradients()
    print("[VALIDATE] Run2 CPU audit passed")


if __name__ == "__main__":
    main()
