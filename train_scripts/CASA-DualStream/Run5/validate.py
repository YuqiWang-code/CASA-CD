"""CPU audit for Run5: matrix, CLI, parameters, folding, guards and gradients."""
import copy
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import torch

import config as C
import pipeline as P

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
MODELS = RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS
sys.path.insert(0, MODELS)

import train_CASA as T  # noqa: E402
from model import casa_net  # noqa: E402
from model.casa_net import CASANet  # noqa: E402
from model.layers.hyperbolic_attention import (  # noqa: E402
    HyperbolicJointAttention,
    HyperbolicPairedAttention,
)
from model.str_dcr import DCRDecoder  # noqa: E402
from train_CASA import (  # noqa: E402
    BASE_LR, CROP_BRANCH_KEYS, DATA_PROTOCOL, DEEP_SUPERVISION_WEIGHTS,
    ENCODER_LR_MULT, GUIDE_OBJECTIVE, ModelEMA, PHOTO_BRANCH_KEYS,
    build_module_config, empty_augmentation_counts, make_optimizer,
    read_checkpoint_elapsed, restore_augmentation_counts,
    serialize_augmentation_counts, training_losses, verify_deployment,
)


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm):
    return CASANet(None, arm=arm, attention_seed=C.seed_for(arm)).eval()


def check_matrix():
    assert C.PROTOCOL == "casa_dualstream_run5_v1" == T.PROTOCOL, C.PROTOCOL
    jobs = C.experiments()
    assert len(jobs) == 8, jobs
    assert set(jobs) == {(arm, dataset) for arm in C.ARM_ORDER for dataset in C.DATASETS}
    assert C.DATASETS == ("LEVIR-CD-256", "SYSU-CD-256"), C.DATASETS
    assert C.ARM_ORDER == ("WO_ATTN", "R4_SUP", "TIED", "ALL")
    assert tuple(casa_net.ARMS) == C.ARM_ORDER
    assert C.JOBS[0] == ("ALL", "LEVIR-CD-256") and C.JOBS[1] == ("ALL", "SYSU-CD-256")
    assert set(C.JOBS) == set(jobs)
    assert C.PLAN_JOB_IDS == {
        ("WO_ATTN", "SYSU-CD-256"): "01",
        ("R4_SUP", "SYSU-CD-256"): "02",
        ("TIED", "SYSU-CD-256"): "03",
        ("ALL", "SYSU-CD-256"): "04",
        ("WO_ATTN", "LEVIR-CD-256"): "05",
        ("R4_SUP", "LEVIR-CD-256"): "06",
        ("TIED", "LEVIR-CD-256"): "07",
        ("ALL", "LEVIR-CD-256"): "08",
    }
    expected = {
        "WO_ATTN": (True, True, False, False, False, "none"),
        "R4_SUP": (True, True, True, False, False, "paired"),
        "TIED": (True, True, True, True, True, "joint_tied"),
        "ALL": (True, True, True, True, False, "joint_free"),
    }
    for arm, flags in expected.items():
        spec = C.ARMS[arm]
        actual = (spec["dualstream"], spec["mccd"], spec["attention"],
                  spec["joint"], spec["tied"], spec["attention_mode"])
        assert actual == flags, (arm, actual)
    assert all(C.seed_for(arm) == 2334 for arm in C.ARM_ORDER)
    assert C.SELECTION == "val" and C.SEED == 2334
    assert C.GPUS == (1,), C.GPUS
    assert C.SLOTS == 3 and C.HEADROOM == 1024
    assert C.GUIDE_WEIGHT == 0.1
    assert not hasattr(C, "EVIDENCE_WEIGHT")
    assert C.TRAINABLE_PARAMS == {
        "WO_ATTN": 1988943, "R4_SUP": 1993124, "TIED": 1993144, "ALL": 1993112}
    assert C.DEPLOY_PARAMS == {
        "WO_ATTN": 1951364, "R4_SUP": 1955480, "TIED": 1955500, "ALL": 1955468}
    assert DATA_PROTOCOL["SYSU-CD-256"]["augmentation_version"] == "run5_v1"
    assert DATA_PROTOCOL["LEVIR-CD-256"]["augmentation_version"] == "run5_v1"
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_crop_p"] == 0.25
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_kind"] == "target_object"
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_window"] == [192, 224]
    assert DATA_PROTOCOL["LEVIR-CD-256"]["target_area"] == [256, 1023]
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_crop_p"] == 0.25
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_kind"] == "foreground_point"
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_window"] == [144, 200]
    assert DATA_PROTOCOL["SYSU-CD-256"]["target_area"] is None
    assert DEEP_SUPERVISION_WEIGHTS == {
        "SYSU-CD-256": [1.0, 1.0, 1.0, 1.0],
        "LEVIR-CD-256": [1.5, 1.0, 1.0, 0.5],
    }
    assert ENCODER_LR_MULT == {"SYSU-CD-256": 0.25, "LEVIR-CD-256": 1.0}
    print("[VALIDATE] matrix")


def check_cli_and_clean_tree():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--arm {WO_ATTN,R4_SUP,TIED,ALL}", "--selection-split {test,val}",
                 "--attention-seed", "--seed", "--resume", "--guide-weight",
                 "--encoder-lr-mult", "--max-steps", "--batch-size",
                 "--deep-supervision-weights", "--use-ema", "--no-use-ema", "--ema-decay"):
        assert flag in help_text, flag
    for old_flag in ("--evidence-weight", "--module", "--decoder", "--detail-head",
                     "--context-seed", "--orth-weight", "--sep-weight", "--dual-guide-input"):
        assert old_flag not in help_text, f"stale CLI flag remains: {old_flag}"
    from model import str_dcr
    assert not hasattr(str_dcr, "PlainDecoder"), "stale PlainDecoder remains"
    assert not hasattr(str_dcr, "build_decoder"), "stale build_decoder remains"
    assert not os.path.exists(os.path.join(MODELS, "model", "layers", "dual_stream_context.py")), \
        "stale dual_stream_context.py remains"
    assert not hasattr(CASANet, "_center_evidence")
    assert not hasattr(CASANet, "encoder_fusion")
    for stale in ("build_all_calibration", "build_all_calibration_legacy",
                  "load_all_calibration_decision", "inherited_calibration_record",
                  "write_calibration_decision", "calibration_decision_path"):
        assert not hasattr(T, stale), f"stale calibration symbol remains: {stale}"
    assert not hasattr(T, "EVIDENCE_WEIGHT")
    assert GUIDE_OBJECTIVE == "raw_area_bce"
    print("[VALIDATE] CLI and clean-tree")


def check_models():
    torch.manual_seed(0)
    a, b = torch.randn(1, 3, 128, 128), torch.randn(1, 3, 128, 128)
    for arm in C.ARM_ORDER:
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        assert model.dual_tar is not None and not hasattr(model, "encoder_fusion")
        assert sum(p.numel() for p in model.dual_tar.parameters()) == 62851, arm
        assert torch.allclose(
            torch.sigmoid(model.dual_tar.prop_gate_logits),
            torch.tensor([0.25, 0.45, 0.80]), atol=1e-6), arm
        probe = torch.randn(1, 64, 5, 5)
        for conv in model.dual_tar.align_convs:
            assert conv.groups == 64 and conv.kernel_size == (3, 3), arm
            assert torch.allclose(conv(probe), probe, atol=1e-6), arm
        if arm == "WO_ATTN":
            assert model.attention is None
        elif arm == "R4_SUP":
            assert isinstance(model.attention, HyperbolicPairedAttention)
            assert sum(p.numel() for p in model.attention.parameters()) == 4181
        elif arm == "TIED":
            assert isinstance(model.attention, HyperbolicJointAttention)
            assert model.attention.tied_radius is True
            assert sum(p.numel() for p in model.attention.parameters()) == 4201
        else:
            assert isinstance(model.attention, HyperbolicJointAttention)
            assert model.attention.tied_radius is False
            assert sum(p.numel() for p in model.attention.parameters()) == 4169
        assert isinstance(model.decoder, DCRDecoder)
        with torch.no_grad():
            values = model(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 128, 128) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        assert all((v >= 0).all() and (v <= 1).all() for v in values), arm
        with torch.no_grad():
            logits, auxiliary = model(a, b, return_aux=True)
        assert len(logits) == 4 and torch.isfinite(logits[0]).all(), arm
        if arm != "WO_ATTN":
            assert "evidence_logits" in auxiliary and "guide_logits" in auxiliary, arm
            assert len(auxiliary["guide_logits"]) == 4, arm
            assert "z0" in auxiliary and "evidence_mean" in auxiliary, arm
            assert "evidence_control_logits" not in auxiliary, arm
            assert "evidence_net_logits" not in auxiliary, arm
        else:
            assert auxiliary == {}, auxiliary
        folded = copy.deepcopy(model).switch_to_deploy().eval()
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        if arm != "WO_ATTN":
            assert folded.attention.guide is None
        with torch.no_grad():
            deployed = folded(a, b)
        delta = max(float((x - y).abs().max()) for x, y in zip(values, deployed))
        assert delta <= 2e-4, (arm, delta)
        _, report = verify_deployment(model, torch.cat((a, b), dim=1))
        assert report["max_diff"] == max(report["per_scale_max_diff"]), arm
        assert report["max_diff"] <= 2e-4, arm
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
    weights = DEEP_SUPERVISION_WEIGHTS["LEVIR-CD-256"]
    for arm in C.ARM_ORDER:
        model = build(arm)
        control = copy.deepcopy(model)

        def plain_forward_detail(self, pre, post):
            return self.plain_control_detail(pre, post)

        for stage in control.dual_tar.stages:
            if hasattr(stage, "plain_control_detail"):
                stage.forward_detail = types.MethodType(plain_forward_detail, stage)
        difference = float((_logits(model, a, b) - _logits(control, a, b)).abs().max())
        assert difference > 1e-4, (arm, "MCCD guard", difference)
        print(f"[VALIDATE] {arm} MCCD on-vs-plain guard maxdiff={difference:.3e}")
        del control

        if arm != "WO_ATTN":
            control = copy.deepcopy(model)
            control.attention = None
            difference = float((_logits(model, a, b) - _logits(control, a, b)).abs().max())
            assert difference > 1e-4, (arm, "attention guard", difference)
            print(f"[VALIDATE] {arm} attention on-vs-off guard maxdiff={difference:.3e}")
            del control

        control = copy.deepcopy(model)
        control.dual_tar.stages[3].use_energy = False
        difference = float((_logits(model, a, b) - _logits(control, a, b)).abs().max())
        assert difference > 0.0, (arm, "S4 energy guard", difference)
        print(f"[VALIDATE] {arm} S4 energy guard maxdiff={difference:.3e}")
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
        if train_model.attention is not None:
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
        guide_weight = C.GUIDE_WEIGHT if train_model.attention is not None else 0.0
        loss, segmentation, guide = training_losses(
            logits, auxiliary, target, weights, guide_weight=guide_weight)
        assert torch.allclose(loss, segmentation + guide_weight * guide, atol=1e-6), arm
        if train_model.attention is not None:
            assert float(guide.detach()) > 0, arm
            assert auxiliary["guide_logits"], arm
        else:
            assert float(guide.detach()) == 0, arm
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
                   for p in params.values() if p.grad is not None), arm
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
        assert any(
            name.startswith("decoder.") and parameter.grad is not None
            and parameter.grad.abs().sum() > 0
            for name, parameter in params.items()), arm
        if train_model.attention is not None:
            names = ["proj_m.weight", "proj_d.weight", "proj_log_scale",
                     "guide.weight", "guide.bias",
                     "norm_m.0.weight", "norm_d.0.weight",
                     "norm_m.3.weight", "norm_d.3.weight"]
            if arm == "R4_SUP":
                names += ["anchors", "anchor_log_radius", "evidence_log_scale", "evidence_bias"]
            elif arm == "TIED":
                names += ["content_keys", "diff_directions", "diff_log_radius"]
            else:
                names += ["prototypes"]
            for name in names:
                assert_grad("attention." + name)
        test_ema = ModelEMA(train_model)
        test_ema.update(train_model)
        assert all(torch.isfinite(value).all()
                   for value in test_ema.state_dict().values()), arm
        del test_ema
        assert torch.isfinite(loss) and torch.isfinite(segmentation)
        optimizer.zero_grad(set_to_none=True)
        print(f"[VALIDATE] {arm} guards/gradients nonzero loss={float(loss.detach()):.4f}")
        del model, train_model


def check_run5_regressions():
    wo = build_module_config("WO_ATTN")
    assert wo["mccd_enabled"] is True and wo["attention"] is None
    r4 = build_module_config("R4_SUP")
    assert r4["mccd_enabled"] is True and r4["attention"]["type"] == "HyperbolicPairedAttention"
    assert r4["attention"]["trainable_params"] == 4181
    tied = build_module_config("TIED")
    assert tied["attention"]["type"] == "HyperbolicJointAttention"
    assert tied["attention"]["tied_radius"] is True
    assert tied["attention"]["trainable_params"] == 4201
    all_config = build_module_config("ALL")
    assert all_config["mccd_enabled"] is True
    assert all_config["attention"]["type"] == "HyperbolicJointAttention"
    assert all_config["attention"]["tied_radius"] is False
    assert all_config["attention"]["trainable_params"] == 4169
    assert "combined energy radius r" in all_config["decomposition_s1_s4"]
    assert "two independent 32-ch RMSNorm groups" in all_config["decomposition_s2_s3"]
    assert "always enabled for Run5" in all_config["difference_propagation"]
    assert all_config["attention"]["normalized_readout"].startswith("Z=1+")

    counts = empty_augmentation_counts()
    counts["samples"] = 3
    counts["crop"].update({CROP_BRANCH_KEYS[0]: 2, CROP_BRANCH_KEYS[-1]: 1})
    counts["photo"].update({PHOTO_BRANCH_KEYS[0]: 2, PHOTO_BRANCH_KEYS[-1]: 1})
    counts["crop_before_sum"] = 6.0
    counts["crop_after_sum"] = 9.0
    counts["crop_before_by_branch"].update({CROP_BRANCH_KEYS[0]: 4.0, CROP_BRANCH_KEYS[-1]: 2.0})
    counts["crop_after_by_branch"].update({CROP_BRANCH_KEYS[0]: 6.0, CROP_BRANCH_KEYS[-1]: 3.0})
    serialized = serialize_augmentation_counts(counts)
    assert restore_augmentation_counts(serialized) == counts
    assert read_checkpoint_elapsed({}) == 0.0
    assert read_checkpoint_elapsed({"elapsed_seconds": 12.5}) == 12.5

    root = Path(P.ROOT)
    run_one = os.fsencode(
        root / "runtime" / "train_scripts" / "CASA-DualStream" / "Run5" / "run_one.py")
    train = os.fsencode(root / "runtime" / "models" / "train_CASA.py")
    assert P.command_is_run5_child(run_one + b"\0--arm\0ALL\0")
    assert P.command_is_run5_child(train + b"\0--arm\0ALL\0")
    assert not P.command_is_run5_child(b"/tmp/unrelated/train_CASA.py\0")
    print("[VALIDATE] Run5 regressions")


def main():
    torch.set_num_threads(4)
    check_matrix()
    check_cli_and_clean_tree()
    check_models()
    check_guards_and_gradients()
    check_run5_regressions()
    print("[VALIDATE] CASA-DualStream Run5 audit passed")


if __name__ == "__main__":
    main()
