"""CPU audit for Run7: four model arms, seven labels, eight planned jobs.

Checks configuration/job coverage, the train_CASA CLI and loss/optimizer
contracts, initial no-op guards and nonzero gradients in the temporal
interactions, full CASANet forward/backward/folding for B/L/E/H, and the
Run7 protocol and pipeline wiring.  It does not start training.
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import torch

import config as C
import compare as CMP
import pipeline as P

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
MODELS = RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS
sys.path.insert(0, MODELS)

import train_CASA as T  # noqa: E402
from model import casa_net as CN  # noqa: E402
from model import dual_tar as DT  # noqa: E402
from model import temporal_interaction as TI  # noqa: E402
from model.casa_net import ARM_INTERACTION_MODE, CASANet  # noqa: E402
from model.temporal_interaction import (  # noqa: E402
    TemporalInteraction,
    bounded_norm_map,
    unit_last_dim,
)
from train_CASA import (  # noqa: E402
    BASE_LR,
    CROP_BRANCH_KEYS,
    DATA_PROTOCOL,
    DEEP_SUPERVISION_KEYS,
    DEEP_SUPERVISION_WEIGHTS,
    ENCODER_LR_MULT,
    PHOTO_BRANCH_KEYS,
    RANK_OBJECTIVE,
    SELECTION_TRACKS,
    ModelEMA,
    build_module_config,
    learning_rate,
    loss_function,
    make_optimizer,
    ranking_loss,
    training_losses,
    update_learning_rate,
    verify_deployment,
)

MODEL_ARMS = ("B", "L", "E", "H")
EXPECTED_JOBS = (
    ("B", "SYSU-CD-256"),
    ("B_R", "SYSU-CD-256"),
    ("E_R", "SYSU-CD-256"),
    ("B", "LEVIR-CD-256"),
    ("L", "LEVIR-CD-256"),
    ("E", "LEVIR-CD-256"),
    ("H", "LEVIR-CD-256"),
    ("H_R", "SYSU-CD-256"),
)
EXPECTED_TRAINABLE = {
    "B": 1_988_943, "L": 2_052_687, "E": 2_058_831, "H": 2_058_831}
EXPECTED_DEPLOY = {
    "B": 1_951_364, "L": 2_015_108, "E": 2_021_252, "H": 2_021_252}
EXPECTED_RANK = {
    "B": 0.0, "B_R": 0.05, "L": 0.0, "E": 0.0, "E_R": 0.05,
    "H": 0.0, "H_R": 0.05,
}


def count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def grad_nonzero(parameter):
    return (parameter.grad is not None
            and bool(torch.isfinite(parameter.grad).all())
            and torch.count_nonzero(parameter.grad).item() > 0)


def audit_config():
    assert C.PROTOCOL == "casa_dualstream_run7_v1" == T.PROTOCOL
    assert C.SEED == 2334 and C.SELECTION == "val"
    assert C.GPUS == (1,), C.GPUS
    assert C.SLOTS == 3 and C.HEADROOM == 1024
    assert C.NUM_WORKERS == 1 and C.BATCH_SIZE == 32
    assert C.RANK_WEIGHT == 0.05 and T.RANK_WEIGHT == 0.05
    assert C.RANK_OBJECTIVE == RANK_OBJECTIVE == T.RANK_OBJECTIVE
    assert C.ARM_ORDER == ("B", "B_R", "L", "E", "E_R", "H", "H_R")
    assert set(C.ARMS) == set(C.ARM_ORDER)
    assert tuple(C.experiments()) == EXPECTED_JOBS
    assert len(C.experiments()) == 8 and len(set(C.experiments())) == 8
    assert C.PLAN_JOB_IDS == {
        job: f"{index:02d}" for index, job in enumerate(EXPECTED_JOBS, 1)}
    for job in C.ARM_ORDER:
        assert C.ARMS[job]["model_arm"] in CN.ARMS
        assert C.ARMS[job]["rank_weight"] == EXPECTED_RANK[job], job
        assert C.rank_weight(job) == EXPECTED_RANK[job]
        assert C.reservation_mib(job) >= 10_000
        assert C.reservation_mib(job) % 500 == 0
        assert C.seed_for(job) == C.SEED
        options = C.model_options(job)
        assert options[:2] == ["--arm", C.model_arm(job)]
        assert options[2] == "--rank-weight"
        assert abs(float(options[3]) - C.rank_weight(job)) < 1e-12
    assert set(C.FORECAST_HOURS) == set(EXPECTED_JOBS)
    assert all(math.isfinite(hours) and hours > 0 for hours in C.FORECAST_HOURS.values())
    assert set(P.FORECAST_HOURS) == {
        f"{job}/{dataset}" for job, dataset in EXPECTED_JOBS}
    assert P.PROTOCOL == C.PROTOCOL and P.ARM_ORDER == C.ARM_ORDER
    assert set(C.DATASETS) == {"LEVIR-CD-256", "SYSU-CD-256"}
    for name in ("LEVIR-CD-256", "SYSU-CD-256", "WHU-CD-256", "CDD-CD-256"):
        assert C.MAX_STEPS[name] == T.DATASET_MAX_STEPS[name]
        assert C.ENCODER_LR_MULT[name] == ENCODER_LR_MULT[name]
        assert C.DEEP_SUPERVISION_WEIGHTS[name] == DEEP_SUPERVISION_WEIGHTS[name]
        assert len(C.DEEP_SUPERVISION_WEIGHTS[name]) == 4
    assert set(C.MODEL_TRAINABLE_PARAMS) == set(MODEL_ARMS)
    assert set(C.MODEL_DEPLOY_PARAMS) == set(MODEL_ARMS)
    for arm in MODEL_ARMS:
        assert C.MODEL_TRAINABLE_PARAMS[arm] == EXPECTED_TRAINABLE[arm]
        assert C.MODEL_DEPLOY_PARAMS[arm] == EXPECTED_DEPLOY[arm]
    assert C.TRAINABLE_PARAMS == {
        job: EXPECTED_TRAINABLE[C.model_arm(job)] for job in C.ARM_ORDER}
    assert C.DEPLOY_PARAMS == {
        job: EXPECTED_DEPLOY[C.model_arm(job)] for job in C.ARM_ORDER}
    assert set(T.DATA_PROTOCOL) == {
        "LEVIR-CD-256", "SYSU-CD-256", "WHU-CD-256", "CDD-CD-256"}
    for name, protocol in T.DATA_PROTOCOL.items():
        assert protocol["input_size"] == [256, 256]
        assert protocol["augmentation_version"] == "run7_v1"
    assert T.CROP_BRANCH_KEYS == CROP_BRANCH_KEYS == (
        "hit", "empty", "no_candidate", "zoom", "original")
    assert T.PHOTO_BRANCH_KEYS == PHOTO_BRANCH_KEYS == (
        "shared", "independent", "none")
    assert DEEP_SUPERVISION_KEYS == ("z1", "z2", "z3", "z4")
    assert SELECTION_TRACKS == ("online", "ema")
    for arm in MODEL_ARMS:
        config = build_module_config(arm)
        assert config["arm"] == arm
        assert config["use_mccd"] is True
        assert config["interaction_stages"] == (
            [] if arm == "B" else ["s2", "s3"])
        assert config["rank_objective"] is None
        assert "L_ev" not in str(config)
    for arm in ("R6_SCALE", "ALL", "L_ev", ""):
        try:
            build_module_config(arm)
        except ValueError:
            pass
        else:
            raise AssertionError(f"old/invalid arm accepted: {arm!r}")
    for bad in (-0.01, float("nan"), float("inf")):
        try:
            build_module_config("H", bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid rank weight accepted: {bad!r}")
    print("[VALIDATE] config matrix and protocol metadata OK")


def audit_cli():
    parser = T.build_parser()
    actions = {action.dest: action for action in parser._actions}
    for dest in ("dataset_root", "output_dir", "checkpoint_dir", "pretrained",
                 "arm", "max_steps", "batch_size", "num_workers",
                 "encoder_lr_mult", "seed", "interaction_seed", "rank_weight",
                 "deep_supervision_weights", "use_ema", "ema_decay",
                 "selection_split", "device", "resume"):
        assert dest in actions, dest
    for dest in ("module", "decoder", "attention_seed", "guide_weight",
                 "evidence_weight", "use_mccd", "detail_head", "dualstream"):
        assert dest not in actions, f"stale Run6 CLI option still present: {dest}"
    arm_action = actions["arm"]
    assert set(arm_action.choices) == set(CN.ARMS) == set(MODEL_ARMS)
    assert set(actions["selection_split"].choices) == {"test", "val"}
    assert actions["selection_split"].default == "val"
    assert actions["device"].default == "cuda"
    assert actions["rank_weight"].default == 0.0
    assert actions["use_ema"].default is None
    assert actions["batch_size"].default == 32
    assert actions["num_workers"].default == 1
    for job in C.ARM_ORDER:
        argv = [
            "--dataset-root", "data", "--output-dir", "out",
            "--checkpoint-dir", "ckpt", "--pretrained", "weight.pth",
            *C.model_options(job), "--seed", str(C.seed_for(job)),
            "--interaction-seed", str(C.seed_for(job)),
        ]
        args = parser.parse_args(argv)
        assert args.arm == C.model_arm(job), job
        assert abs(args.rank_weight - C.rank_weight(job)) < 1e-12
        assert args.max_steps is None and args.deep_supervision_weights is None
        assert args.encoder_lr_mult is None and args.use_ema is None
    print("[VALIDATE] train_CASA CLI matches Run7 options")


def audit_formulas():
    a = torch.tensor([[1.0, -2.0], [0.0, 3.0]])
    b = torch.tensor([[-1.0, 1.0], [2.0, 1.0]])
    m, d, p, c, r = DT.mccd_terms(a, b)
    assert torch.equal(m, 0.5 * (a + b))
    assert torch.equal(d, a - b)
    assert torch.equal(p, a.abs() - b.abs())
    assert torch.equal(c, torch.sign(m) * torch.relu(m.abs() - d.abs() / 2))
    assert torch.equal(r, m - c)

    torch.manual_seed(9)
    a = torch.randn(1, 32, 12, 12)
    b = torch.randn(1, 32, 12, 12)
    modes = {}
    for mode in ("local", "euclidean", "hyperbolic"):
        torch.manual_seed(21)
        interaction = TemporalInteraction(32, mode=mode).train()
        assert interaction.mode == mode
        assert torch.count_nonzero(interaction.w_loc.weight) == 0
        if mode == "local":
            assert interaction.w_ctx is None and interaction.w_m is None
        else:
            assert interaction.w_ctx is not None and interaction.w_m is not None
            assert torch.count_nonzero(interaction.w_ctx.weight) == 0
        out_a, out_b = interaction(a, b)
        assert torch.allclose(out_a, a, atol=1e-7, rtol=0.0), mode
        assert torch.allclose(out_b, b, atol=1e-7, rtol=0.0), mode
        modes[mode] = interaction

    # A nonzero local projection must preserve a/b symmetry and update all
    # interaction parameters (including the shared local phi1/phi3 and, for
    # E/H, the retrieval path) after the zero-initialized gates move.
    for mode, interaction in modes.items():
        optimizer = torch.optim.AdamW(interaction.parameters(), lr=0.05)
        grad_a = torch.randn_like(a)
        grad_b = torch.randn_like(b)
        out_a, out_b = interaction(a, b)
        ((out_a * grad_a).sum() + (out_b * grad_b).sum()).backward()
        assert grad_nonzero(interaction.w_loc.weight), mode
        if mode != "local":
            assert grad_nonzero(interaction.w_ctx.weight), mode
        optimizer.step()
        optimizer.zero_grad()
        out_a2, out_b2 = interaction(a, b)
        ((out_a2 * grad_a).sum() + (out_b2 * grad_b).sum()).backward()
        for name, parameter in interaction.named_parameters():
            if parameter.requires_grad:
                assert grad_nonzero(parameter), (mode, name)
        changed = max(
            float((out_a2.detach() - out_a.detach()).abs().max()),
            float((out_b2.detach() - out_b.detach()).abs().max()))
        assert changed > 0.0, f"{mode} trained interaction is a no-op"
        with torch.no_grad():
            swapped = interaction(b, a)
            same = interaction(a, a)
            average = 0.5 * (out_a2 + out_b2)
        assert torch.allclose(out_a2, swapped[1], atol=1e-5)
        assert torch.allclose(out_b2, swapped[0], atol=1e-5)
        assert torch.allclose(average, 0.5 * (a + b), atol=1e-5)
        assert torch.allclose(same[0], a, atol=1e-6)
        assert torch.allclose(same[1], a, atol=1e-6)
        if mode != "local":
            assert torch.count_nonzero(interaction.phi1.conv.weight) > 0
            assert torch.count_nonzero(interaction.w_ctx.weight) > 0

    zero = torch.zeros(3, 8)
    assert torch.equal(unit_last_dim(zero), zero)
    unit = unit_last_dim(torch.tensor([[3.0, 4.0, 0.0]]))
    assert torch.allclose(unit.norm(dim=-1), torch.ones(1))
    bounded = bounded_norm_map(torch.tensor([[3.0, 4.0]]))
    assert torch.allclose(bounded, torch.tensor([[3.0, 4.0]]) * 2 / math.sqrt(29))

    # Rank loss: same-image hard 8x8 grid, differentiable when pairs exist,
    # zero (not NaN) when the target has no positive grid.
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    target = torch.zeros(2, 1, 32, 32)
    target[0, :, 0:8, 0:8] = 1.0
    rank = ranking_loss(logits, target)
    assert torch.isfinite(rank) and rank.item() > 0
    rank.backward()
    assert logits.grad is not None and torch.count_nonzero(logits.grad) > 0
    empty = ranking_loss(
        torch.randn(1, 1, 32, 32, requires_grad=True),
        torch.zeros(1, 1, 32, 32))
    assert empty.item() == 0.0 and empty.requires_grad
    total, seg, rank_part = training_losses(
        (logits.detach(), logits.detach(), logits.detach(), logits.detach()),
        target, [1.0, 1.0, 1.0, 1.0], 0.0)
    assert rank_part.item() == 0.0 and torch.allclose(total, seg)
    total2, seg2, rank2 = training_losses(
        (logits.detach(), logits.detach(), logits.detach(), logits.detach()),
        target, [1.0, 1.0, 1.0, 1.0], 0.05)
    assert torch.allclose(total2, seg2 + 0.05 * rank2)
    for bad_weights in ([1.0, 1.0, 1.0],
                        [1.0, -1.0, 1.0, 1.0],
                        [1.0, float("nan"), 1.0, 1.0]):
        try:
            loss_function((logits.detach(),) * 4, target, bad_weights)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid DS weights accepted: {bad_weights}")

    assert learning_rate(BASE_LR, 0, 40182) > 0
    assert learning_rate(BASE_LR, 40182, 40182) == 0.0
    assert learning_rate(BASE_LR, 50, 40182) > learning_rate(
        BASE_LR, 0, 40182)
    print("[VALIDATE] MCCD/ranking/interaction formulas and guards OK")


def audit_model_arm(arm, base_outputs, image, target):
    torch.manual_seed(77)
    model = CASANet(None, arm=arm, interaction_seed=C.SEED).eval()
    assert count(model) == EXPECTED_TRAINABLE[arm], (arm, count(model))
    assert ("s2" in model.interactions) == (arm != "B")
    assert ("s3" in model.interactions) == (arm != "B")
    for interaction in model.interactions.values():
        assert interaction.mode == ARM_INTERACTION_MODE[arm]

    with torch.no_grad():
        initial = model(image[:, :3], image[:, 3:], return_aux=True)[0]
    if arm != "B":
        for ref, got in zip(base_outputs, initial):
            assert torch.allclose(ref, got, atol=1e-7, rtol=0.0), arm

    deploy, report = verify_deployment(model, image)
    assert report["policy"] == "strict_fp32_fold_v1"
    assert report["tolerance"] == 2e-4
    assert 0.0 <= report["max_diff"] <= 2e-4, (arm, report)
    assert report["binary_disagreement"] == 0
    assert len(report["per_scale_max_diff"]) == 4
    assert count(deploy) == EXPECTED_DEPLOY[arm], (arm, count(deploy))
    del deploy

    model.train()
    rank_weight = 0.0 if arm == "L" else C.RANK_WEIGHT
    optimizer = make_optimizer(model, encoder_lr_mult=0.25)
    assert {group["group_name"] for group in optimizer.param_groups} == {
        "encoder", "body"}
    assert {group["lr_scale"] for group in optimizer.param_groups} == {
        0.25, 1.0}
    assert all(group["weight_decay"] == 0.01 for group in optimizer.param_groups)
    assert optimizer.param_groups[0]["betas"] == (0.9, 0.99)
    assert optimizer.param_groups[0]["eps"] == 1e-8
    base_lr = learning_rate(BASE_LR, 0, C.max_steps("LEVIR-CD-256"))
    update_learning_rate(optimizer, base_lr)
    assert abs(optimizer.param_groups[0]["lr"] - base_lr * 0.25) < 1e-12
    assert abs(optimizer.param_groups[1]["lr"] - base_lr) < 1e-12

    logits, aux = model(image[:, :3], image[:, 3:], return_aux=True)
    assert len(logits) == 4
    assert aux["arm"] == arm and aux["interaction_mode"] == ARM_INTERACTION_MODE[arm]
    total, seg, ranking = training_losses(
        logits, target, [1.5, 1.0, 1.0, 0.5], rank_weight)
    assert all(torch.isfinite(value) for value in (total, seg, ranking))
    if rank_weight == 0.0:
        assert ranking.item() == 0.0 and torch.allclose(total, seg)
    else:
        assert ranking.item() > 0.0
        assert torch.allclose(total, seg + rank_weight * ranking)
    total.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    for prefix in ("dual_tar.", "fuse.", "decoder.", "head."):
        assert any(grad_nonzero(parameter)
                   for name, parameter in model.named_parameters()
                   if name.startswith(prefix)), f"{arm}: zero gradient in {prefix}"
    if arm != "B":
        for stage, interaction in model.interactions.items():
            assert grad_nonzero(interaction.w_loc.weight), (arm, stage)
            if arm in ("E", "H"):
                assert grad_nonzero(interaction.w_ctx.weight), (arm, stage)

    optimizer.step()
    optimizer.zero_grad()
    model.eval()
    updated_deploy, updated_report = verify_deployment(model, image)
    assert updated_report["max_diff"] <= 2e-4, (arm, updated_report)
    assert updated_report["binary_disagreement"] == 0, (arm, updated_report)
    assert count(updated_deploy) == EXPECTED_DEPLOY[arm], (arm, count(updated_deploy))
    del updated_deploy
    with torch.no_grad():
        updated = model(image[:, :3], image[:, 3:], return_aux=True)[0]
    changed = max(float((before - after).abs().max())
                  for before, after in zip(initial, updated))
    assert changed > 0.0, f"{arm}: initial backward/step did not change output"

    ema = ModelEMA(model)
    ema.update(model)
    assert all(torch.isfinite(value).all()
               for value in ema.state_dict().values()
               if value.is_floating_point())
    print(f"[VALIDATE] {arm} params={EXPECTED_TRAINABLE[arm]}/"
          f"{EXPECTED_DEPLOY[arm]} fold_maxdiff={report['max_diff']:.3e} "
          f"rank={float(ranking.detach()):.4f} output_changed={changed:.3e}")
    del model, ema


def audit_models():
    torch.set_num_threads(4)
    torch.manual_seed(31)
    image = torch.randn(2, 6, 32, 32)
    target = torch.zeros(2, 1, 32, 32)
    target[0, :, 0:8, 0:8] = 1.0
    target[1, :, 8:16, 8:16] = 1.0
    torch.manual_seed(77)
    base = CASANet(None, arm="B", interaction_seed=C.SEED).eval()
    with torch.no_grad():
        base_outputs = base(image[:, :3], image[:, 3:], return_aux=True)[0]
    del base
    for arm in MODEL_ARMS:
        audit_model_arm(arm, base_outputs, image, target)


def audit_runtime_scripts():
    scripts = C.SCRIPTS
    for name in ("config.py", "run_one.py", "pipeline.py", "validate.py",
                 "prepare.py", "bootstrap.py", "environment_probe.py",
                 "environment.sh", "collect_results.py"):
        assert (scripts / name).is_file(), name
    # A stale Run6 protocol or option name in the active Run7 scripts would
    # silently run the wrong matrix.
    forbidden = ("casa_dualstream_run6_v1", "R6_SCALE", "R6_QNORM",
                 "R6_MATCH", "--evidence-weight", "--guide-weight",
                 "--attention-seed", "RUN6_SCRIPT_REL")
    for path in scripts.iterdir():
        if path.suffix not in (".py", ".sh", ".md"):
            continue
        if path.name == "validate.py":
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                raise AssertionError(
                    f"stale Run6 token {token!r} in {path.name}")
    result = subprocess.run(
        [sys.executable, str(scripts / "pipeline.py"), "--dry-run"],
        cwd=str(scripts), capture_output=True, text=True, check=True)
    assert "Run7" in (result.stdout + result.stderr)
    print("[VALIDATE] Run7 runtime scripts and pipeline --dry-run OK")


def audit_pipeline_memory_regression():
    """Guard fit() against counting neither external use nor unspent reserves."""
    original = (P.free_memory, P.total_memory, P.process_memory)
    try:
        total, external, reserved = 32607, 6144, 10500
        candidate = ("B", "SYSU-CD-256")
        # Review scenario: external 6144 MiB, two active B jobs each actually
        # using 2000 MiB of their 10500 MiB reservation, 1024 MiB headroom.
        active = {101: dict(reserved=reserved), 102: dict(reserved=reserved)}
        P.total_memory = lambda gpu: total
        P.free_memory = lambda gpu: total - external - 2000 * len(active)
        P.process_memory = lambda gpu: {pid: 2000 for pid in active}
        chosen = P.fit([candidate], active, total, 1, {"B": reserved})
        assert chosen is None, "fit() ignores external use/unspent reservations"

        # One active job with 2000 MiB actually used leaves enough for a
        # second B job after charging external use, unspent reservation and
        # headroom.
        active_one = {101: dict(reserved=reserved)}
        P.free_memory = lambda gpu: total - external - 2000
        P.process_memory = lambda gpu: {101: 2000}
        chosen = P.fit([candidate], active_one, total, 1, {"B": reserved})
        assert chosen == candidate, "fit() rejects a feasible second B job"
    finally:
        P.free_memory, P.total_memory, P.process_memory = original
    print("[VALIDATE] Run7 pipeline memory scheduling regression OK")


def audit_comparison_rendering():
    """Guard compare.py markdown rendering for formatted and missing diagnostics."""
    numeric = {
        "fixed_tp": 1, "fixed_fp": 2, "fixed_fn": 3,
        "ap": 0.891234, "p_at_r80": 0.823456, "p_at_r90": 0.723456,
        "peak_f1": 0.812345, "deep_interior_fn": 4,
        "equal_fp_deep_interior_fn": 5.6789,
        "small_component_miss_rate": 0.123456,
        "boundary_net_tp": 6, "interior_net_tp": 7,
    }
    line = CMP.format_validation_row("B", "SYSU-CD-256", numeric)
    assert line == (
        "| B | SYSU-CD-256 | 1/2/3 | 0.8912 | 0.8235 | 0.7235 | "
        "0.8123 | 4 | 5.679 | 0.1235 | 6 | 7 |"), line
    missing = CMP.format_validation_row("B", "SYSU-CD-256", {"fixed_tp": 1})
    assert missing == (
        "| B | SYSU-CD-256 | 1/—/— | — | — | — | — | — | — | — | — | — |"), missing
    blank = CMP.format_validation_row("B", "SYSU-CD-256", None)
    assert blank.count("—") == 10, blank
    print("[VALIDATE] Run7 comparison rendering regression OK")


def main():
    torch.set_num_threads(4)
    audit_config()
    audit_cli()
    audit_formulas()
    audit_models()
    audit_runtime_scripts()
    audit_pipeline_memory_regression()
    audit_comparison_rendering()
    print("[VALIDATE] Run7 audit passed")


if __name__ == "__main__":
    main()
