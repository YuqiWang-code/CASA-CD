"""CPU audit for Run3: matrix, CLI, parameters, folding, guards and gradients."""
import copy
import os
import subprocess
import sys
import types

import torch
import torch.nn.functional as F

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
MODELS = RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS
sys.path.insert(0, MODELS)

from model.casa_net import CASANet  # noqa: E402
from model.layers.hyperbolic_attention import HyperbolicPairedAttention  # noqa: E402
from model.str_dcr import DCRDecoder  # noqa: E402
from train_CASA import BASE_LR, make_optimizer, training_losses  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm):
    return CASANet(None, arm=arm, attention_seed=C.seed_for(arm)).eval()


def check_matrix():
    jobs = C.experiments()
    assert len(jobs) == 8, jobs
    assert set(jobs) == {(arm, dataset) for arm in C.ARM_ORDER for dataset in C.DATASETS}
    assert C.DATASETS == ("LEVIR-CD-256", "SYSU-CD-256"), C.DATASETS
    assert C.ARM_ORDER == ("ALL", "WO_ATTN", "WO_MCCD", "BASE")
    expected = {
        "ALL": (True, True, True),
        "WO_ATTN": (True, True, False),
        "WO_MCCD": (True, False, True),
        "BASE": (False, False, False),
    }
    for arm, flags in expected.items():
        spec = C.ARMS[arm]
        assert (spec["dualstream"], spec["mccd"], spec["attention"]) == flags, (arm, spec)
    assert all(C.seed_for(arm) == 2334 for arm in C.ARM_ORDER)
    assert C.SELECTION == "val" and C.SEED == 2334
    assert C.GPUS == (1,), C.GPUS
    assert C.TRAINABLE_PARAMS == {
        "ALL": 1993124, "WO_ATTN": 1988943, "WO_MCCD": 1993124, "BASE": 1953740}
    assert C.DEPLOY_PARAMS == {
        "ALL": 1955480, "WO_ATTN": 1951364, "WO_MCCD": 1955480, "BASE": 1916161}
    assert C.EVIDENCE_WEIGHT == 0.1
    print("[VALIDATE] matrix")


def check_cli_and_clean_tree():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--arm {ALL,WO_ATTN,WO_MCCD,BASE}", "--selection-split {test,val}",
                 "--attention-seed", "--seed", "--resume", "--guide-weight",
                 "--evidence-weight", "--encoder-lr-mult", "--max-steps", "--batch-size"):
        assert flag in help_text, flag
    for old_flag in ("--module", "--decoder", "--detail-head", "--context-seed",
                     "--orth-weight", "--sep-weight", "--dual-guide-input"):
        assert old_flag not in help_text, f"stale CLI flag remains: {old_flag}"
    from model import str_dcr
    assert not hasattr(str_dcr, "PlainDecoder"), "stale PlainDecoder remains"
    assert not hasattr(str_dcr, "build_decoder"), "stale build_decoder remains"
    assert not os.path.exists(os.path.join(MODELS, "model", "layers", "dual_stream_context.py")), \
        "stale dual_stream_context.py remains"
    assert not hasattr(CASANet, "_center_evidence"), "stale evidence centering remains"
    print("[VALIDATE] CLI and clean-tree")


def check_models():
    torch.manual_seed(0)
    a, b = torch.randn(1, 3, 128, 128), torch.randn(1, 3, 128, 128)
    for arm in C.ARM_ORDER:
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        if arm in ("ALL", "WO_MCCD"):
            assert isinstance(model.attention, HyperbolicPairedAttention)
            assert sum(p.numel() for p in model.attention.parameters()) == 4181
        else:
            assert model.attention is None
        if arm == "BASE":
            assert model.dual_tar is None and model.encoder_fusion is not None
        else:
            assert model.dual_tar is not None and not hasattr(model, "encoder_fusion")
            assert sum(p.numel() for p in model.dual_tar.parameters()) == 62851, arm
            assert torch.allclose(
                torch.sigmoid(model.dual_tar.prop_gate_logits),
                torch.tensor([0.25, 0.45, 0.80]), atol=1e-6), arm
            probe = torch.randn(1, 64, 5, 5)
            for conv in model.dual_tar.align_convs:
                assert conv.groups == 64 and conv.kernel_size == (3, 3), arm
                assert torch.allclose(conv(probe), probe, atol=1e-6), arm
        assert isinstance(model.decoder, DCRDecoder)
        with torch.no_grad():
            values = model(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 128, 128) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        assert all((v >= 0).all() and (v <= 1).all() for v in values), arm
        folded = copy.deepcopy(model).switch_to_deploy().eval()
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        if arm in ("ALL", "WO_MCCD"):
            assert folded.attention.guide is None
        with torch.no_grad():
            deployed = folded(a, b)
        delta = max(float((x - y).abs().max()) for x, y in zip(values, deployed))
        assert delta <= 2e-4, (arm, delta)
        binary = int(((values[0] > 0.5) != (deployed[0] > 0.5)).sum())
        assert binary == 0, (arm, binary)
        print(f"[VALIDATE] {arm} trainable={count(model)} deploy={count(folded)} "
              f"fold_maxdiff={delta:.3e}")
        del model, folded


def _logits(model, a, b):
    with torch.no_grad():
        return model(a, b, return_aux=True)[0][0]


def check_guards_and_gradients():
    torch.manual_seed(4)
    a, b = torch.randn(2, 3, 128, 128), torch.randn(2, 3, 128, 128)
    target = (torch.rand(2, 1, 128, 128) > 0.9).float()
    for arm in C.ARM_ORDER:
        model = build(arm)
        if arm in ("ALL", "WO_ATTN"):
            def plain_forward(self, pre, post):
                return self.plain_control(pre, post)
            control = copy.deepcopy(model)
            for stage in control.dual_tar.stages:
                if hasattr(stage, "plain_control"):
                    stage.forward = types.MethodType(plain_forward, stage)
            difference = float((_logits(model, a, b) - _logits(control, a, b)).abs().max())
            assert difference > 1e-4, (arm, "MCCD guard", difference)
            print(f"[VALIDATE] {arm} MCCD on-vs-plain guard maxdiff={difference:.3e}")
            del control
        if arm in ("ALL", "WO_MCCD"):
            control = copy.deepcopy(model)
            control.attention = None
            difference = float((_logits(model, a, b) - _logits(control, a, b)).abs().max())
            assert difference > 1e-4, (arm, "attention guard", difference)
            print(f"[VALIDATE] {arm} attention on-vs-off guard maxdiff={difference:.3e}")
            del control

        train_model = build(arm).train()
        optimizer = make_optimizer(train_model)
        assert isinstance(optimizer, torch.optim.AdamW), arm
        named = dict(train_model.named_parameters())
        groups = {group["group_name"]: group for group in optimizer.param_groups}
        assert set(groups) == {
            "encoder", "body", "attention_decay", "attention_no_decay"}, arm
        assert groups["encoder"]["weight_decay"] == 0.01
        assert groups["body"]["weight_decay"] == 0.01
        assert groups["attention_decay"]["weight_decay"] == 0.01
        assert groups["attention_no_decay"]["weight_decay"] == 0.0
        assert groups["encoder"]["params"] and groups["body"]["params"], arm
        if arm in ("ALL", "WO_MCCD"):
            assert groups["attention_decay"]["params"], arm
            assert groups["attention_no_decay"]["params"], arm
        else:
            assert not groups["attention_decay"]["params"], arm
            assert not groups["attention_no_decay"]["params"], arm
        optimizer_params = [p for group in optimizer.param_groups
                            for p in group["params"]]
        assert len(optimizer_params) == len(named), arm
        assert {id(p) for p in optimizer_params} == {
            id(p) for p in named.values()}, arm
        for group in optimizer.param_groups:
            assert group["lr"] == BASE_LR, arm
            assert tuple(group["betas"]) == (0.9, 0.99), arm
            assert group["eps"] == 1e-8, arm
        logits, auxiliary = train_model(a, b, return_aux=True)
        guide_weight = 0.1 if train_model.attention is not None else 0.0
        evidence_weight = C.EVIDENCE_WEIGHT if train_model.attention is not None else 0.0
        loss, primary, auxiliary_loss = training_losses(
            logits, auxiliary, target,
            {"guide": guide_weight, "evidence": evidence_weight})
        assert torch.allclose(loss, primary + auxiliary_loss, atol=1e-6), arm
        if arm in ("ALL", "WO_MCCD"):
            assert float(auxiliary_loss.detach()) > 0, arm
        else:
            assert float(auxiliary_loss.detach()) == 0, arm
        loss.backward()
        params = dict(train_model.named_parameters())

        def assert_grad(name):
            assert name in params, (arm, f"missing parameter {name}")
            grad = params[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, \
                (arm, name)

        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for n, p in params.items() if n.startswith("encoder.")), arm
        assert_grad("head.weight")
        assert any(p.grad is not None and p.abs().sum() > 0
                   for n, p in params.items() if n.startswith("decoder.")), arm
        if train_model.dual_tar is not None:
            for index, stage in enumerate(train_model.dual_tar.stages):
                prefix = f"dual_tar.stages.{index}."
                if hasattr(stage, "plain_control"):
                    for name in ("proj_c.weight", "proj_r.weight",
                                 "proj_d.weight", "proj_p.weight",
                                 "norm_m.weight", "norm_d.weight"):
                        assert_grad(prefix + name)
                else:
                    for name in ("proj_m.weight", "proj_d.weight",
                                 "norm_m.weight", "norm_d.weight"):
                        assert_grad(prefix + name)
            assert_grad("dual_tar.prop_gate_logits")
            for index in range(3):
                assert_grad(f"dual_tar.prop_norms.{index}.weight")
                assert_grad(f"dual_tar.align_convs.{index}.weight")
            for index in range(4):
                assert_grad(f"fuse.fuse.{index}.weight")
        else:
            assert_grad("encoder_fusion.projections.0.weight")
            assert_grad("encoder_fusion.projections.3.weight")
        if train_model.attention is not None:
            for name in ("proj_m.weight", "proj_d.weight", "anchors",
                         "guide.weight", "guide.bias",
                         "anchor_log_radius", "evidence_log_scale", "evidence_bias",
                         "proj_log_scale",
                         "norm_m.0.weight", "norm_d.0.weight",
                         "norm_m.3.weight", "norm_d.3.weight"):
                assert_grad("attention." + name)
        assert torch.isfinite(loss) and torch.isfinite(primary)
        optimizer.zero_grad(set_to_none=True)
        print(f"[VALIDATE] {arm} guards/gradients nonzero loss={float(loss.detach()):.4f}")


def main():
    torch.set_num_threads(4)
    check_matrix()
    check_cli_and_clean_tree()
    check_models()
    check_guards_and_gradients()
    print("[VALIDATE] CASA-DualStream Run3 audit passed")


if __name__ == "__main__":
    main()
