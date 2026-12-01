"""CPU audit for Run1: job matrix, CLI, parameters, folding, attention, gradients.

The five arms differ by one factor at a time: ``LEGACY`` is the frozen Run13
guide-mode FineRefine, ``REFINE`` swaps in the sub-pixel semantic refinement
(SSR), ``STRAC_FIXED`` adds attention whose two prototypes come from a
checkerboard, ``STRAC_PLAIN`` uses a plain value source, and ``STRAC_FULL``
combines the guide-driven prototypes with the reparameterised value source.

The audit checks that the frozen trunk is bit-identical across arms, that every
arm is folded to the same function before training (so the deploy graph is not a
surprise), that the attention report describes the real tensor shapes, and that
the production task loss and the guide objective reach every new projection.

Two checks go beyond pure in-process construction:

* ``check_structure_through_cli`` runs the real ``train_CASA.py`` command line on
  a synthetic fixture and reads back ``run_manifest.json``/``arch.json``/
  ``evaluation_manifest.json``/``result.json`` plus the ``=== TEST RESULTS ===``
  block, including a resume, so a missing manifest field or a construction path
  that only works in-process fails here.
* ``check_gradients`` back-propagates the production ``training_losses`` (not a
  hand-written surrogate), separates primary-only and guide-only updates, and
  prints a per-module gradient/update table.
"""
import copy
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
sys.path.insert(0, RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS)

from model.casa_net import CASANet  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm):
    torch.manual_seed(C.seed_for(arm))
    return CASANet(None, **C.context_kwargs(arm)).eval()


def batch(size=1):
    a = torch.randn(size, 3, 256, 256, generator=torch.Generator().manual_seed(3))
    b = torch.randn(size, 3, 256, 256, generator=torch.Generator().manual_seed(4))
    return a, b


def probe_root():
    override = os.environ.get("STRAC_PROBE")
    return C.Path(override) if override else C.ROOT / "probe"


def training_script():
    script = C.train_script()
    return script if script.is_file() else C.SCRIPTS.parents[2] / "models" / "train_CASA.py"


def check_matrix():
    jobs = C.experiments()
    expected = {(arm, dataset) for dataset in C.DATASETS for arm in C.ARM_ORDER}
    assert len(jobs) == 20 and set(jobs) == expected, (len(jobs), jobs)
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.SEEDS == (2334, 2335), C.SEEDS
    for base in C.BASE_ORDER:
        seeds = sorted(C.seed_of(arm) for arm in C.ARM_ORDER if C.base_of(arm) == base)
        assert seeds == list(C.SEEDS), (base, seeds)
    assert C.BASE_ARMS["LEGACY"] == dict(module="legacy", kv_mode=None,
                                         source_rep=None), C.BASE_ARMS["LEGACY"]
    assert C.BASE_ARMS["REFINE"] == dict(module="refine", kv_mode=None,
                                         source_rep=None), C.BASE_ARMS["REFINE"]
    assert C.BASE_ARMS["STRAC_FIXED"] == dict(module="strac", kv_mode="fixed",
                                              source_rep="rep"), C.BASE_ARMS["STRAC_FIXED"]
    assert C.BASE_ARMS["STRAC_PLAIN"] == dict(module="strac", kv_mode="change",
                                              source_rep="plain"), C.BASE_ARMS["STRAC_PLAIN"]
    assert C.BASE_ARMS["STRAC_FULL"] == dict(module="strac", kv_mode="change",
                                             source_rep="rep"), C.BASE_ARMS["STRAC_FULL"]
    assert set(C.GATES) == {"REFINE", "STRAC_FULL"}, C.GATES
    for name, gate in C.GATES.items():
        assert gate["versus"] in C.BASE_ORDER, (name, gate)
        assert gate["minimum"] > 0, (name, gate)
    pairs = {(item["candidate"], item["versus"]) for item in C.CONTRASTS}
    assert pairs == {("REFINE", "LEGACY"), ("STRAC_FULL", "REFINE"),
                     ("STRAC_FULL", "STRAC_FIXED"), ("STRAC_FULL", "STRAC_PLAIN"),
                     ("STRAC_FULL", "LEGACY")}, pairs
    # Every pre-registered contrast carries one threshold per library and the
    # verdict is per seed; averaging seeds would hide a single-seed failure.
    assert set(C.LIMITS) == {item["name"] for item in C.CONTRASTS}, C.LIMITS
    assert C.LIMITS["SSR"] == (0.36, -0.36), C.LIMITS["SSR"]
    assert C.LIMITS["final"] == (0.59, -0.36), C.LIMITS["final"]
    for item in C.CONTRASTS:
        assert C.LIMITS[item["name"]][0] == item["minimum"], (item, C.LIMITS)
    assert C.FINAL_GATE["versus"] == "LEGACY"
    assert C.PRIMARY_CONTRAST == ("STRAC_FULL", "REFINE"), C.PRIMARY_CONTRAST
    assert C.ATTENTION_GATE["candidate"] == "STRAC_FULL"
    assert C.EDGE_GATE["limits"] == {"boundary_f1_2": (0.36, -0.36),
                                     "boundary_f1_1": (-0.36, -0.36)}, C.EDGE_GATE
    assert C.EDGE_GATE["radii"] == (1, 2), C.EDGE_GATE
    assert C.SMALL_OBJECT_GATE["versus"] == "LEGACY"
    assert C.SMALL_OBJECT_GATE["recall_floor"] == -1.0
    assert C.SMALL_OBJECT_GATE["background_fp_ceiling"] == 0.05
    print("[VALIDATE] matrix: 5 arms x 2 seeds x 2 datasets = 20 jobs, per-seed gates")


def check_cli():
    script = str(training_script())
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {legacy,refine,strac}", "--tar-variant {cg}",
                 "--decoder-variant {reparam}", "--selection-split {test,val}",
                 "--kv-mode {fixed,change}", "--source-rep {plain,rep}",
                 "--chunk-windows", "--attention-checkpoint", "--ds-weights",
                 "--per-image-metrics", "--guide-weight", "--device"):
        assert flag in help_text, flag
    print("[VALIDATE] CLI")


def check_models():
    a, b = batch()
    control = build(C.arm_name("LEGACY", C.SEEDS[0]))
    with torch.no_grad():
        control_output = control(a, b)
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        with torch.no_grad():
            values = model(a, b)
            logits, auxiliary = model(a, b, return_aux=True)
            predicted = model.predict(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 256, 256) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        guide_shapes = [tuple(v.shape) for v in auxiliary["guide_logits"]]
        assert guide_shapes == [(1, 1, 64, 64), (1, 1, 32, 32), (1, 1, 16, 16), (1, 1, 8, 8)], \
            (arm, guide_shapes)
        assert torch.allclose(predicted, values[0], atol=0, rtol=0), arm
        delta = max(float((x - y).abs().max()) for x, y in zip(values, control_output))
        if base == "LEGACY":
            assert delta == 0.0, (arm, "the control is not its own reference")
        else:
            # SSR has normal non-zero initialisation, so a fresh arm must not be
            # a copy of the control's coarse-logit path.
            assert delta > 1e-6, (arm, "SSR is an exact identity at initialisation", delta)
        folded = copy.deepcopy(model).switch_to_deploy()
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        with torch.no_grad():
            deployed = folded(a, b)
        fold_delta = max(float((x - y).abs().max()) for x, y in zip(values, deployed))
        assert fold_delta <= 2e-4, (arm, fold_delta)
        # compare the binary maps pixel by pixel: summing the changed-pixel
        # counts would silently cancel two opposite flips.
        mismatches = [int(((x > 0.5) != (y > 0.5)).sum()) for x, y in zip(values, deployed)]
        assert mismatches[0] == 0, (arm, "finest-level binary mismatch", mismatches)
        print(f"[VALIDATE] {arm} trainable={count(model)} deploy={count(folded)} "
              f"fold_maxdiff={fold_delta:.3e} binary_mismatch={mismatches}")
        del model, folded

    # Same-seed fairness: PLAIN and FULL differ only through the value source,
    # and that source starts as a zero-auxiliary branch, so they must agree
    # exactly at construction; FIXED must not.
    plain = build(C.arm_name("STRAC_PLAIN", C.SEEDS[0]))
    full = build(C.arm_name("STRAC_FULL", C.SEEDS[0]))
    fixed = build(C.arm_name("STRAC_FIXED", C.SEEDS[0]))
    with torch.no_grad():
        plain_values, full_values = plain(a, b), full(a, b)
        fixed_values = fixed(a, b)
    plain_delta = max(float((x - y).abs().max()) for x, y in zip(plain_values, full_values))
    fixed_delta = max(float((x - y).abs().max()) for x, y in zip(fixed_values, full_values))
    assert plain_delta < 1e-6, ("PLAIN != FULL at initialisation", plain_delta)
    assert fixed_delta > 1e-7, ("FIXED == FULL at initialisation", fixed_delta)
    print(f"[VALIDATE] initial switches: PLAIN-vs-FULL {plain_delta:.2e}, "
          f"FIXED-vs-FULL {fixed_delta:.2e}")


def check_fairness():
    """Frozen trunk, guide and SSR columns are bit-identical across arms."""
    models = {base: build(C.arm_name(base, C.SEEDS[0])) for base in C.BASE_ORDER}
    reference = models["LEGACY"].state_dict()
    prefixes = ("encoder.", "tar.", "decoder.", "head.", "context.guide.")
    for base in C.BASE_ORDER[1:]:
        state = models[base].state_dict()
        for key in reference:
            if key.startswith(prefixes):
                assert key in state, (base, key, "missing frozen parameter")
                assert torch.equal(state[key], reference[key]), (base, key, "frozen parameter differs")
        report = models[base].context.axis_report()
        if base == "REFINE":
            assert report["kv_tokens"] == 0 and report["prototypes"] is False, (base, report)
            assert report["query_tokens"] == 0, (base, report)
            assert report["positions_per_cell"] == [], (base, report)
        else:
            assert report["mode"] == "strac", (base, report)
            assert report["geometry"] == "euclidean", (base, report)
            assert report["query_hw"] == [128, 128], (base, report)
            assert report["query_tokens"] == 2 * 16384, (base, report)
            assert report["per_query_kv"] == 40, (base, report)
            assert report["unique_kv_tokens"] == [512, 32], (base, report)
            assert report["kv_tokens"] == 544, (base, report)
            assert report["heads"] == 4 and report["head_dim"] == 8, (base, report)
            assert report["cross_date"] is True and report["cross_level"] is True, (base, report)
            assert report["writeback"] == "ssr_context_fusion", (base, report)
            assert report["prototypes"] is True, (base, report)
            assert report["prototypes_per_cell"] == 2, (base, report)
            assert report["positions_per_cell"] == [16, 64], (base, report)
            assert report["grid_sizes"] == [16, 4], (base, report)
            assert "tokens_per_cell" not in report, (base, report)
    assert models["REFINE"].context.axis_report()["geometry"] == "none"
    assert models["STRAC_FIXED"].context.axis_report()["kv_mode"] == "fixed"
    assert models["STRAC_PLAIN"].context.axis_report()["source_rep"] == "plain"
    refine = models["REFINE"].state_dict()
    full = models["STRAC_FULL"].state_dict()
    assert torch.equal(refine["fine.fuse.weight"], full["fine.fuse.weight"][:, :80]), \
        "the SSR common columns are not shared between REFINE and STRAC"
    assert torch.equal(refine["fine.out.weight"], full["fine.out.weight"])
    print("[VALIDATE] fairness: frozen trunk/guide/SSR columns identical, attention report real")


def _fixture():
    """Synthetic A/B/label fixture with a loadable MobileNetV2 checkpoint."""
    import cv2

    root = probe_root() / "fixture"
    rng = np.random.RandomState(7)
    for split, amount in (("train", 2), ("val", 2), ("test", 2)):
        names = []
        for index in range(amount):
            name = f"{split}-{index:02d}.png"
            first = rng.randint(0, 256, (256, 256, 3)).astype(np.uint8)
            second = first.copy()
            second[64:192, 64:192] = rng.randint(0, 256, (128, 128, 3)).astype(np.uint8)
            label = np.zeros((256, 256), np.uint8)
            label[64:192, 64:192] = 255
            for sub, image in (("A", first), ("B", second), ("label", label)):
                (root / sub).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / sub / name), image)
            names.append(name)
        (root / "list").mkdir(parents=True, exist_ok=True)
        (root / "list" / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    checkpoint = root / "pretrained.pth"
    if not checkpoint.is_file():
        from model.mobilenet_v2 import mobilenet_v2
        torch.save(mobilenet_v2(None).state_dict(), checkpoint)
    return root


def _run_cli(arm, fixture, output, max_steps, resume=False):
    spec = C.ARMS[arm]
    seed = C.seed_for(arm)
    command = [sys.executable, str(training_script()),
               "--dataset-root", str(fixture),
               "--output-dir", str(output),
               "--checkpoint-dir", str(output / "checkpoints"),
               "--pretrained", str(fixture / "pretrained.pth"),
               "--module", spec["module"],
               "--seed", str(seed), "--context-seed", str(seed),
               "--batch-size", "2", "--max-steps", str(max_steps),
               "--num-workers", "0", "--device", "cpu",
               "--per-image-metrics", "--selection-split", "val"]
    if spec["module"] == "strac":
        command += ["--kv-mode", spec["kv_mode"], "--source-rep", spec["source_rep"]]
    if resume:
        command.append("--resume")
    environment = dict(os.environ, PYTHONUNBUFFERED="1")
    result = subprocess.run(command, capture_output=True, text=True, env=environment)
    assert result.returncode == 0, (arm, result.returncode,
                                    result.stdout[-3000:], result.stderr[-3000:])
    return result.stdout


def check_structure_through_cli():
    """The real CLI must emit every manifest the comparator reads back."""
    fixture = _fixture()
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        spec = C.ARMS[arm]
        output = probe_root() / "cli" / base / str(C.seed_for(arm))
        shutil.rmtree(output, ignore_errors=True)
        stdout = _run_cli(arm, fixture, output, max_steps=2)
        assert "=== TEST RESULTS ===" in stdout and "=== END TEST RESULTS ===" in stdout, arm
        manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
        arch = json.loads((output / "arch.json").read_text(encoding="utf-8"))
        evaluation = json.loads((output / "evaluation_manifest.json").read_text(encoding="utf-8"))
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        assert manifest["protocol"] == C.PROTOCOL, (arm, manifest["protocol"])
        assert manifest["module"] == spec["module"], (arm, manifest["module"])
        assert manifest["device"] == "cpu", (arm, manifest["device"])
        assert manifest["context_geometry"] == ("euclidean" if spec["module"] == "strac"
                                                else "none"), (arm, manifest["context_geometry"])
        axis = manifest["context_axis"]
        assert axis["mode"] == ("strac" if spec["module"] == "strac" else "guide"), (arm, axis)
        assert manifest["head"] == ("legacy_finerefine" if spec["module"] == "legacy"
                                    else "subpixel_semantic_refine"), (arm, manifest["head"])
        assert manifest["context_readout"] == (
            "ssr_context_fusion" if spec["module"] == "strac"
            else "identity" if spec["module"] == "refine" else "coarse_logit_residual"), arm
        assert manifest["context_values"] == (
            "bidirectional_temporal_spatial_pair" if spec["module"] == "strac"
            else "not_used"), arm
        assert manifest["reliability_prior"] == (
            "fixed_checkerboard" if (spec["module"] == "strac" and spec["kv_mode"] == "fixed")
            else "area_bce_change_guide" if spec["module"] == "strac" else "not_used"), arm
        assert manifest["kv_mode"] == spec["kv_mode"], (arm, manifest["kv_mode"])
        assert manifest["source_rep"] == spec["source_rep"], (arm, manifest["source_rep"])
        assert manifest["kv_tokens"] == (544 if spec["module"] == "strac" else 0), arm
        assert manifest["attention"] == (axis if spec["module"] == "strac" else None), arm
        assert arch["context_axis"] == axis, (arm, "arch.json and manifest disagree")
        assert evaluation["protocol"] == C.PROTOCOL, (arm, evaluation["protocol"])
        assert result["protocol"] == C.PROTOCOL and result["module"] == spec["module"], arm
        assert result["selection_split"] == "val" and result["independent_test"] is True, arm
        assert abs(result["total_params_m"] * 1e6 - C.TRAINABLE_PARAMS[arm]) < 0.5, \
            (arm, result["total_params_m"], C.TRAINABLE_PARAMS[arm])
        assert abs(result["deploy_params_m"] * 1e6 - C.DEPLOY_PARAMS[arm]) < 0.5, \
            (arm, result["deploy_params_m"], C.DEPLOY_PARAMS[arm])
        assert result["deploy_binary_disagreement"] == 0, (arm, result["deploy_binary_disagreement"])
        assert result["deploy_max_diff"] <= 2e-4, (arm, result["deploy_max_diff"])
        assert result["optimizer_steps"] == manifest["actual_steps"], arm
        for name in ("per_image_cm.npz", "operating_point.json", "deploy_check.json",
                     "auxiliary_validation.json"):
            assert (output / name).is_file(), (arm, name)
        for name in ("last.pth", "best_model.pth"):
            assert (output / "checkpoints" / name).is_file(), (arm, name)
        print(f"[VALIDATE] CLI structure {arm}: steps={result['optimizer_steps']} "
              f"params={result['total_params_m']:.6f}/{result['deploy_params_m']:.6f} "
              f"fold={result['deploy_max_diff']:.2e}")

    # Resume: re-enter the finished LEGACY run through the checkpoint path.  The
    # budget guard requires the same actual_steps, so this proves that the
    # manifest/rng/optimizer state reload and the continuation record work; the
    # extra epochs themselves are exercised by the preflight.
    arm = C.arm_name("LEGACY", C.SEEDS[0])
    output = probe_root() / "cli" / "LEGACY" / str(C.seed_for(arm))
    stdout = _run_cli(arm, fixture, output, max_steps=2, resume=True)
    assert "[RESUME]" in stdout, arm
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert result["continuation"] is not None, (arm, "resume was not recorded")
    assert result["continuation"]["start_step"] == 2, (arm, result["continuation"])
    assert result["continuation"]["remaining_steps"] == 0, (arm, result["continuation"])
    assert result["optimizer_steps"] == 2, (arm, result["optimizer_steps"])
    assert (output / "continuations.json").is_file(), arm
    print(f"[VALIDATE] CLI resume {arm}: {result['continuation']}")


def check_predict_skips_the_guide():
    model = build(C.arm_name("REFINE", C.SEEDS[0]))
    guide = model.context.guide
    original = guide.forward

    def explode(*args, **kwargs):
        raise AssertionError("predict must not evaluate the training guide")

    guide.forward = explode
    try:
        image = torch.randn(1, 6, 256, 256)
        with torch.no_grad():
            probability = model.predict(image[:, :3], image[:, 3:])
        assert tuple(probability.shape) == (1, 1, 256, 256)
    finally:
        guide.forward = original
    print("[VALIDATE] predict skips the training-only guide")


def check_bridge_is_a_competition():
    """The change gate must mix, not boost: weights sum to one at init."""
    from model.str_tar import ChangeGateTARStage
    stage = ChangeGateTARStage(64, 64)
    p = torch.randn(2, 64, 8, 8)
    q = torch.randn(2, 64, 8, 8)
    fused, delta = stage(p, q)
    assert fused.shape == delta.shape == (2, 64, 8, 8)
    with torch.no_grad():
        gate = torch.sigmoid(stage.gate(torch.zeros_like(p)))
        assert torch.allclose(gate, torch.full_like(gate, 0.5), atol=1e-6)
        assert torch.sigmoid(-torch.ones_like(gate)).mean() < 0.5
    print("[VALIDATE] TAR change gate is a competition at initialisation")


REQUIRED = {
    "LEGACY": ("fine.fuse.weight", "fine.out.weight", "fine.dw.weight"),
    "REFINE": ("fine.sem.weight", "fine.fuse.weight", "fine.raw.weight",
               "fine.mix.dw.dw3.weight", "fine.mix.pw.pw_main.weight", "fine.out.weight",
               "fine.local.temporal.proj_c.weight", "fine.local.temporal.proj_s.weight",
               "fine.local.spatial.dw3.weight", "fine.local.spatial.dw13.weight"),
    "STRAC_FIXED": ("context.strac.q_proj.weight", "context.strac.k_proj1.weight",
                    "context.strac.k_proj2.weight", "context.strac.v_proj.weight",
                    "context.strac.out.weight", "context.strac.v_rep1.temporal.proj_c.weight",
                    "context.strac.v_rep1.temporal.proj_s.weight",
                    "context.strac.v_rep1.temporal.proj_d.weight",
                    "context.strac.v_rep1.spatial.dw3.weight",
                    "context.strac.v_rep1.spatial.dw13.weight",
                    "context.strac.v_rep2.temporal.proj_c.weight"),
    "STRAC_PLAIN": ("context.strac.q_proj.weight", "context.strac.k_proj1.weight",
                    "context.strac.k_proj2.weight", "context.strac.v_proj.weight",
                    "context.strac.out.weight", "context.strac.v_rep1.temporal.proj_c.weight"),
    "STRAC_FULL": ("context.strac.q_proj.weight", "context.strac.k_proj1.weight",
                   "context.strac.k_proj2.weight", "context.strac.v_proj.weight",
                   "context.strac.out.weight", "context.strac.v_rep1.temporal.proj_c.weight",
                   "context.strac.v_rep1.temporal.proj_s.weight",
                   "context.strac.v_rep1.temporal.proj_d.weight",
                   "context.strac.v_rep1.spatial.dw3.weight",
                   "context.strac.v_rep1.spatial.dw13.weight",
                   "context.strac.v_rep2.temporal.proj_c.weight"),
}


def _named_grads(model):
    return {name: float(p.grad.abs().max()) for name, p in model.named_parameters()
            if p.grad is not None}


def check_gradients():
    """The production losses must reach every new projection, per module."""
    from train_CASA import guide_terms, make_optimizer, training_losses

    a, b = batch(size=2)
    target = (torch.rand(2, 1, 256, 256, generator=torch.Generator().manual_seed(22)) > 0.7).float()
    level_weights = (1.0, 0.5, 0.25, 0.125)
    for base in ("LEGACY", "REFINE", "STRAC_FIXED", "STRAC_PLAIN", "STRAC_FULL"):
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm).train()
        optimizer = make_optimizer(model)
        initial = {name: p.detach().clone() for name, p in model.named_parameters()
                   if name in REQUIRED[base]}
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            outputs, auxiliary = model(a, b, return_aux=True)
            loss, _, _ = training_losses(outputs, auxiliary, target,
                                         interior_positive_weight=1.0,
                                         level_weights=level_weights)
            loss.backward()
            optimizer.step()
        grads = _named_grads(model)
        for name in REQUIRED[base]:
            assert name in grads, (arm, name, "no gradient tensor")
            if name.endswith(("proj_s.weight", "proj_d.weight", "dw13.weight")):
                # Zero-initialised auxiliary branches may start silent but have to
                # be reached by the task loss within the first few steps.
                assert grads[name] > 0, (arm, name, grads[name])
            else:
                assert grads[name] > 0, (arm, name, grads[name])
        assert grads["context.guide.guide.weight"] > 0, (arm, "guide has no task gradient")
        table = []
        for name in REQUIRED[base]:
            parameter = dict(model.named_parameters())[name]
            if initial[name].norm() < 1e-6:
                ratio = float("nan")
                ratio_text = "new-branch"
            else:
                ratio = float((parameter.detach() - initial[name]).norm()
                              / initial[name].norm())
                ratio_text = f"{ratio:.1e}"
            label = ".".join(name.split(".")[-4:])
            table.append(f"{label}={grads[name]:.1e}/{ratio_text}")
        print(f"[VALIDATE] gradients {arm}: " + " ".join(table))
        del model, optimizer

    # Primary-only and guide-only updates are checked separately: a joint loss can
    # hide a projection that only reacts to the auxiliary objective.
    for base in ("REFINE", "STRAC_FULL"):
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm).train()
        outputs, auxiliary = model(a, b, return_aux=True)
        F.binary_cross_entropy(outputs[0].clamp(1e-6, 1 - 1e-6), target).backward()
        primary = _named_grads(model)
        for name in REQUIRED[base]:
            assert primary.get(name, 0.0) > 0, (arm, name, "primary loss does not reach it")
        model.zero_grad(set_to_none=True)
        outputs, auxiliary = model(a, b, return_aux=True)
        guide_terms(auxiliary, target)["guide"].backward()
        guided = _named_grads(model)
        assert guided["context.guide.guide.weight"] > 0, arm
        del model

    # The assignment path: FIXED must not receive a guide gradient from the main
    # objective, the change arms must.
    for base in ("STRAC_FIXED", "STRAC_FULL", "STRAC_PLAIN"):
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm).train()
        outputs, _ = model(a, b, return_aux=True)
        F.binary_cross_entropy(outputs[0].clamp(1e-6, 1 - 1e-6), target).backward()
        gradient = dict(model.named_parameters())["context.guide.guide.weight"].grad
        magnitude = 0.0 if gradient is None else float(gradient.abs().max())
        if base == "STRAC_FIXED":
            assert magnitude == 0.0, (arm, "the checkerboard assignment uses the guide", magnitude)
        else:
            assert magnitude > 1e-9, (arm, "the guide is not on the assignment path", magnitude)
        print(f"[VALIDATE] assignment path {arm}: guide gradient {magnitude:.2e}")
        del model


def check_no_op_guard():
    """Perturbing each new projection separately must move the logits."""
    a, b = batch()
    arm = C.arm_name("STRAC_FULL", C.SEEDS[0])
    model = build(arm).eval()
    with torch.no_grad():
        before = model(a, b)[0]
    generator = torch.Generator().manual_seed(11)
    modules = (("context.strac.q_proj", model.context.strac.q_proj),
               ("context.strac.k_proj1", model.context.strac.k_proj1),
               ("context.strac.k_proj2", model.context.strac.k_proj2),
               ("context.strac.v_proj", model.context.strac.v_proj),
               ("context.strac.out", model.context.strac.out),
               ("fine.sem", model.fine.sem),
               ("fine.raw", model.fine.raw),
               ("fine.mix.dw.dw3", model.fine.mix.dw.dw3),
               ("fine.fuse", model.fine.fuse))
    for name, module in modules:
        original = module.weight.detach().clone()
        with torch.no_grad():
            module.weight.copy_(original + torch.randn(original.shape, generator=generator) * 0.05)
            after = model(a, b)[0]
            module.weight.copy_(original)
        delta = float((after - before).abs().max())
        assert delta > 1e-7, (name, "is a no-op", delta)
        print(f"[VALIDATE] no-op guard {name}: logit change {delta:.2e}")
    with torch.no_grad():
        restored = model(a, b)[0]
    assert torch.equal(restored, before), "the perturbation was not rolled back"


def main():
    check_matrix()
    check_cli()
    check_models()
    check_fairness()
    check_structure_through_cli()
    check_predict_skips_the_guide()
    check_bridge_is_a_competition()
    check_gradients()
    check_no_op_guard()
    print("[VALIDATE] Run1 audit passed")


if __name__ == "__main__":
    main()
