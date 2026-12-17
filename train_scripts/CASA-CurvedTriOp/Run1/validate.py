"""CPU audit for CASA-CurvedTriOp Run1: matrix, CLI, parameters, folding, gradients."""
import copy
import os
import subprocess
import sys

import torch

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
sys.path.insert(0, RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS)

from model.casa_net import CASANet  # noqa: E402
from model.layers.curved_tar import GATE_INIT, ParallelCurvedTARStage  # noqa: E402
from model.str_tar import ChangeGateTARStage  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm):
    spec = C.ARMS[arm]
    return CASANet(None, module=spec["module"], tar_variant=spec["tar"],
                   decoder_variant=spec["decoder"], support=spec["support"],
                   detail_head=spec["detail"],
                   edge_supervision=spec["edge_weight"] > 0,
                   edge_detach=spec.get("edge_detach", "retrieval"),
                   aggregate_mode=spec.get("aggregate", "lorentz"),
                   prototype_pooling=spec.get("prototype_pooling", "euclidean")).eval()


def check_matrix():
    jobs = C.experiments()
    assert len(jobs) == 8, jobs
    assert {job for job in jobs} == {(arm, dataset) for dataset in C.DATASETS
                                     for arm in C.ARM_ORDER}, jobs
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.GPUS == (1,), C.GPUS
    assert C.SLOTS == 2, C.SLOTS
    assert all(C.seed_for(arm) == 2334 for arm in C.ARM_ORDER)
    assert jobs[:2] == [("ALL", "SYSU-CD-256"), ("ALL", "LEVIR-CD-256")], jobs
    assert all(job[0] == "ALL" for job in jobs[:2])
    expected = {
        "ALL": ("manifold", "cg_curved_all", "lorentz"),
        "NO_CURVED": ("manifold", "cg", "lorentz"),
        "NO_HRA": ("none", "cg_curved_all", "euclidean"),
        "NO_BOTH": ("none", "cg", "euclidean"),
    }
    for arm, (module, tar, pooling) in expected.items():
        spec = C.ARMS[arm]
        assert (spec["module"], spec["tar"], spec["prototype_pooling"]) == (module, tar, pooling), arm
        assert spec["edge_weight"] == 0.0, arm
        assert spec["aggregate"] == "lorentz", arm
    assert C.uses_curvature("ALL") and C.uses_curvature("NO_HRA")
    assert not C.uses_curvature("NO_CURVED") and not C.uses_curvature("NO_BOTH")
    assert len({C.TRAINABLE_PARAMS[a] for a in C.ARM_ORDER}) == 4
    assert len({C.DEPLOY_PARAMS[a] for a in C.ARM_ORDER}) == 4
    print("[VALIDATE] matrix (ALL-first barrier, GPU1, 2 slots)")


def check_cli():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {none,hyperbolic,qkv,matched,difference,manifold}",
                 "--tar-variant", "cg_curved_all",
                 "--curvature {learn,fixed}", "--curv-attn {uniform,hyp,euc}",
                 "--curv-h-mode {cyclic,reverse,commutator,both}",
                 "--curv-calibration", "--curv-branches", "--curv-gate-init",
                 "--head {euc,plane,proto}", "--decoder-variant {reparam,plain,none}",
                 "--selection-split {test,val}", "--support", "--edge-weight",
                 "--aggregate {lorentz,euclidean}",
                 "--prototype-pooling {euclidean,lorentz}", "--per-image-metrics"):
        assert flag in help_text, flag
    print("[VALIDATE] CLI")


def check_models():
    torch.manual_seed(0)
    a, b = torch.randn(1, 3, 128, 128), torch.randn(1, 3, 128, 128)
    torch.manual_seed(11)
    control = CASANet(None, module="none", tar_variant="reparam").eval()
    with torch.no_grad():
        control_output = control(a, b)[0]
    for arm in C.ARM_ORDER:
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        with torch.no_grad():
            values = model(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 128, 128) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        diff_control = float((values[0] - control_output).abs().max())
        assert diff_control > 1e-6, f"{arm} is a no-op against the reparam control ({diff_control:.3e})"
        folded = copy.deepcopy(model).switch_to_deploy()
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        with torch.no_grad():
            deployed = folded(a, b)
        delta = max(float((x - y).abs().max()) for x, y in zip(values, deployed))
        assert delta <= 2e-4, (arm, delta)
        flip = sum(int(((x > 0.5) != (y > 0.5)).sum()) for x, y in zip(values, deployed))
        assert flip == 0, (arm, flip)
        print(f"[VALIDATE] {arm} trainable={count(model)} deploy={count(folded)} "
              f"fold_maxdiff={delta:.3e} control_diff={diff_control:.3e} binary_flip={flip}")
        del model, folded


def check_pooling_modes():
    """HRA arms pool on the manifold; curved TAR arms carry four parallel curved stages."""
    for arm in ("ALL", "NO_CURVED"):
        model = build(arm)
        assert model.context.prototype_pooling == "lorentz", arm
        assert model.context.aggregate_mode == "lorentz", arm
    for arm in ("NO_HRA", "NO_BOTH"):
        model = build(arm)
        assert getattr(model.context, "prototype_pooling", "euclidean") == "euclidean", arm
    for arm in ("ALL", "NO_HRA"):
        model = build(arm)
        for index in range(1, 5):
            stage = getattr(model.tar, f"stage{index}")
            assert isinstance(stage, ParallelCurvedTARStage), (arm, index)
            assert isinstance(stage.cg, ChangeGateTARStage), (arm, index)
            assert stage.curved.block is None and stage.cg.block is not None, (arm, index)
            expected = torch.sigmoid(torch.tensor(GATE_INIT)).item()
            gates = stage.gate_values()
            assert set(gates) == {"curved"}, (arm, index)
            assert abs(float(gates["curved"]) - expected) < 1e-6, (arm, index)
    for arm in ("NO_CURVED", "NO_BOTH"):
        model = build(arm)
        for index in range(1, 5):
            assert isinstance(getattr(model.tar, f"stage{index}"), ChangeGateTARStage), (arm, index)
    print("[VALIDATE] pooling modes, curved-TAR stage and gate structure")


def check_manifold_aggregation():
    model = build("ALL")
    context = model.context
    with torch.no_grad():
        values = torch.randn(2, 1, 7, 8)
        weights = torch.softmax(torch.randn(2, 1, 5, 7), dim=-1)
        manifold = context.aggregate(weights, values)
        euclidean = weights @ values
    difference = float((manifold - euclidean).abs().max())
    assert difference > 1e-3, difference
    print(f"[VALIDATE] manifold vs euclidean aggregation maxdiff={difference:.3e}")


def check_gradients():
    torch.manual_seed(0)
    a, b = torch.randn(2, 3, 128, 128), torch.randn(2, 3, 128, 128)
    target = (torch.rand(2, 1, 128, 128) > 0.9).float()
    for arm in C.ARM_ORDER:
        model = build(arm).train()
        if C.ARMS[arm]["module"] == "manifold":
            with torch.no_grad():
                model.context.gamma_context.fill_(0.5)
                model.context.level_scale.fill_(0.5)
        values = model(a, b)
        logits = [torch.logit(value.clamp(1e-6, 1 - 1e-6)) for value in values]
        sum(torch.nn.functional.binary_cross_entropy_with_logits(value, target)
            for value in logits).backward()
        names = ["head.weight"]
        tar = C.ARMS[arm]["tar"]
        if tar == "cg_curved_all":
            names += ["tar.stage1.cg.content.weight", "tar.stage1.cg.gate.weight",
                      "tar.stage1.curved.fuse.weight",
                      "tar.stage1.curved.difference.weight",
                      "tar.stage1.curved.op.log_s", "tar.stage1.raw_gate_fuse"]
        elif tar == "cg":
            names += ["tar.stage1.content.weight", "tar.stage1.difference.weight",
                      "tar.stage1.gate.weight"]
        if C.ARMS[arm]["module"] == "manifold":
            names += ["context.qk.weight", "context.out.weight", "context.gate.weight",
                      "context.level_scale", "context.support_head.weight"]
        for name in names:
            grad = model.get_parameter(name).grad
            assert grad is not None and float(grad.norm()) > 0, (arm, name)
        print(f"[VALIDATE] {arm} carrier gradients non-zero")


def main():
    check_matrix()
    check_cli()
    check_models()
    check_pooling_modes()
    check_manifold_aggregation()
    check_gradients()
    print("[VALIDATE] CASA-CurvedTriOp Run1 audit passed")


if __name__ == "__main__":
    main()
