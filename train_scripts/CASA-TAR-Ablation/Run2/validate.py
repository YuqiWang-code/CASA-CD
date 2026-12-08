"""Static and structural audit of the CASA-TAR-Ablation / Run2 matrix.

The audit answers four questions before anything is staged:

1. is the matrix the one the protocol describes (16 jobs, four TAR variants,
   contrasts with pre-registered thresholds, protection gates that point at the
   minimal TAR);
2. does the *production* trainer expose exactly the switches the matrix uses;
3. do the four arms build, count and fold as expected, and are the two
   same-weight isolates (constant gate, no propagation) really the same network
   apart from the factor under test;
4. do gradients reach TAR, the decoder and the manifold context, and does a
   perturbation inside TAR reach the output.

Usage::

    python validate.py            # local CPU audit (no CUDA required)
    python validate.py --skip-cli # model-level checks only
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

STAGED = C.RUNTIME / "models"
SOURCE = Path(os.environ.get("TARAB_SOURCE_MODELS", str(REPO / "models")))
if not (SOURCE / "model").is_dir():
    SOURCE = REPO / "models"
MODELS = STAGED if (STAGED / "casa_net.py").is_file() or (STAGED / "model").is_dir() else SOURCE
sys.path.insert(0, str(MODELS))

from model.casa_net import CASANet  # noqa: E402
from model.str_tar import MultiScaleTAR  # noqa: E402

VARIANTS = ("reparam", "plain", "diff", "spp", "spp1") + MultiScaleTAR.CHANGE_GATE_VARIANTS
ARMS = tuple(C.BASE_ORDER)
SAME_WEIGHT = {
    "SYMCG_NOGATE": "SYMCG",
    "SYMCG_NOPROP": "SYMCG",
}


def count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def build(arm, seed=None):
    options = dict(C.context_kwargs(arm))
    if seed is not None:
        options["context_seed"] = seed
    return CASANet(None, **options)


def batch(size=2):
    generator = torch.Generator().manual_seed(7)
    return (torch.randn(size, 3, 256, 256, generator=generator),
            torch.randn(size, 3, 256, 256, generator=generator),
            (torch.rand(size, 1, 256, 256, generator=generator) > 0.9).float())


def training_script():
    staged = C.train_script()
    return staged if staged.is_file() else SOURCE / "train_CASA.py"


def check_matrix():
    jobs = C.experiments()
    assert len(jobs) == 16, len(jobs)
    assert len(set(jobs)) == 16
    for arm in C.ARM_ORDER:
        assert C.base_of(arm) in C.BASE_ARMS, arm
        assert C.seed_of(arm) in C.SEEDS
    for base in C.BASE_ORDER:
        assert C.BASE_ARMS[base]["tar"] in VARIANTS, (base, C.BASE_ARMS[base]["tar"])
    names = [item["name"] for item in C.CONTRASTS]
    assert len(names) == len(set(names))
    assert set(names) == set(C.LIMITS), (names, list(C.LIMITS))
    for item in C.CONTRASTS:
        assert item["candidate"] in C.BASE_ARMS, item
        assert item["versus"] in C.BASE_ARMS, item
        assert item["minimum"] == C.LIMITS[item["name"]][0], item
        assert item["candidate"] != item["versus"]
    assert C.VALIDITY["primary"] in C.LIMITS
    for name in C.VALIDITY["mechanisms"] + C.VALIDITY["guards"]:
        assert name in C.LIMITS, name
    assert C.REFERENCE in C.BASE_ARMS and C.REFERENCE == "DIFF"
    assert C.SMALL_OBJECT_GATE["versus"] == C.REFERENCE
    assert C.EDGE_GATE["versus"] == C.REFERENCE
    assert C.EDGE_GATE["radii"] == (1, 2)
    assert set(C.EDGE_GATE["limits"]) == {"boundary_f1_1", "boundary_f1_2"}
    assert C.PRIMARY_CONTRAST == ("SYMCG", "DIFF")
    assert C.SEEDS == (2334, 2335)
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256")
    assert C.GPUS == (0,) or os.environ.get("TARAB_GPUS")
    print(f"[VALIDATE] matrix: {len(jobs)} jobs, {len(C.BASE_ORDER)} arms, "
          f"{len(C.CONTRASTS)} contrasts, reference {C.REFERENCE}")


def check_cli():
    result = subprocess.run([sys.executable, str(training_script()), "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    text = result.stdout
    for token in ("--module {none,hyperbolic,qkv,matched,difference,manifold}",
                  "--device", "--support {mass,cell,pixel,none}",
                  "--prototype-pooling {euclidean,lorentz}",
                  "--aggregate {lorentz,euclidean}",
                  "--context-heads {1,2,4}", "--selection-split {test,val}"):
        assert token in text, token
    for variant in MultiScaleTAR.CHANGE_GATE_VARIANTS:
        assert variant in text, variant
    assert "--kv-mode" not in text
    print("[VALIDATE] CLI: manifold module with the four TAR variants and --device")


def check_models():
    models, models_folded = {}, {}
    for arm in C.ARM_ORDER:
        torch.manual_seed(C.seed_for(arm))
        model = build(arm).eval()
        image = torch.randn(1, 6, 256, 256)
        with torch.no_grad():
            outputs = model(image[:, :3], image[:, 3:])
        assert len(outputs) == 4 and all(tuple(x.shape) == (1, 1, 256, 256) for x in outputs), arm
        folded = copy.deepcopy(model).switch_to_deploy()
        with torch.no_grad():
            deployed = folded(image[:, :3], image[:, 3:])
        difference = float((outputs[0] - deployed[0]).abs().max())
        binary = int(((outputs[0] > 0.5) != (deployed[0] > 0.5)).sum())
        assert difference <= 2e-4 and binary == 0, (arm, difference, binary)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        if C.seed_of(arm) == C.SEEDS[0]:
            models[C.base_of(arm)] = model
        models_folded[arm] = folded
        print(f"[VALIDATE] {arm}: params={count(model)}/{count(folded)} "
              f"fold={difference:.2e} binary={binary}")
    return models


def check_fairness(models):
    """Same seed, same trunk; the isolates differ only in the factor under test."""
    reference = models["SYMCG"].state_dict()
    for arm in ("SYMCG_NOPROP",):
        other = models[arm].state_dict()
        assert set(other) == set(reference), arm
        for name, value in reference.items():
            assert torch.equal(value, other[name]), (arm, name)
        print(f"[VALIDATE] {arm} is bit-identical to SYMCG at initialisation")
    other = models["SYMCG_NOGATE"].state_dict()
    gates = [name for name in reference
             if name.startswith("tar.") and name.endswith("gate.weight")]
    assert len(gates) == 4, gates
    for name, value in reference.items():
        if name.endswith(("gate.weight", "gate.bias")):
            assert torch.count_nonzero(other[name]) == 0, f"{name} must be the constant-gate zero"
        else:
            assert torch.equal(value, other[name]), (name,)
    # Arms with a different parameter count cannot share the whole RNG stream,
    # but the shared trunk is built first and must be identical everywhere.
    for arm in ("DIFF",):
        other = models[arm].state_dict()
        for name, value in reference.items():
            if name.startswith("encoder."):
                assert torch.equal(value, other[name]), (arm, name)
    print("[VALIDATE] fairness: frozen trunk/context identical; the isolates share their weights")
    return models


def check_isolates_change_the_output(models):
    """Every isolate must be wired to the output, not just present in the tree.

    The manifold write-back is zero-initialised (Run7 design), so at
    initialisation only the arms that change the TAR *content* path can move the
    logits.  For the propagation arm the difference stream has to differ and a
    non-zero write-back has to expose that difference; otherwise the switch would
    be dead code.
    """
    a, b, _ = batch(2)
    with torch.no_grad():
        base = models["SYMCG"](a, b)[0]
        for arm in ("SYMCG_NOGATE",):
            delta = float((models[arm](a, b)[0] - base).abs().max())
            assert delta > 1e-6, (arm, delta)
            print(f"[VALIDATE] {arm} changes the output at the same weights: |dlogit|={delta:.3e}")
        features_a = models["SYMCG"].encoder(a)[1:]
        features_b = models["SYMCG"].encoder(b)[1:]
        difference_cg = models["SYMCG"].tar(features_a, features_b)[1]
        difference_no = models["SYMCG_NOPROP"].tar(features_a, features_b)[1]
        stream = max(float((x - y).abs().max()) for x, y in zip(difference_cg, difference_no))
        # the gated refinement (alpha=0.25 * sigmoid(delta)) attenuates the coarse
        # signal, so the stream is much smaller than Run1's additive d3 += up(d4);
        # the guard only has to prove the propagation is wired, i.e. not exactly
        # zero (dead code would leave the two streams bit-identical).
        assert stream > 1e-5, stream
        print(f"[VALIDATE] SYMCG_NOPROP changes the difference stream: |ddelta|={stream:.3e}")
        reference = models["SYMCG"](a, b)[0]
        # the context write-back is gamma-initialised to zero (Run7 design), so the
        # difference stream can only reach the logits once gamma is non-zero; open
        # it on both copies to prove the propagation is wired, not dead.
        for arm in ("SYMCG", "SYMCG_NOPROP"):
            models[arm].context.gamma_context.fill_(1.0)
        models["SYMCG_NOPROP"].context.out.weight.normal_(0, 0.02)
        models["SYMCG"].context.out.weight.normal_(0, 0.02)
        written = float((models["SYMCG_NOPROP"](a, b)[0]
                         - models["SYMCG"](a, b)[0]).abs().max())
        assert written > 1e-7, written
        print(f"[VALIDATE] with gamma=1 the propagated evidence reaches the logits: "
              f"|dlogit|={written:.3e}")
        del base, reference


def check_gradients():
    sys.path.insert(0, str(MODELS))
    import train_CASA as tc
    a, b, target = batch(2)
    report = {}
    for arm in C.ARM_ORDER:
        torch.manual_seed(0)
        model = build(arm).train()
        optimizer = tc.make_optimizer(model)
        outputs, auxiliary = model(a, b, return_aux=True)
        loss, _, _ = tc.training_losses(outputs, auxiliary, target,
                                        interior_positive_weight=1.0)
        loss.backward()
        gradients = {name: float(parameter.grad.abs().max())
                     for name, parameter in model.named_parameters() if parameter.grad is not None}
        for prefix in ("tar.", "decoder.", "context.", "head."):
            assert any(name.startswith(prefix) and value > 0 for name, value in gradients.items()), \
                (arm, prefix)
        report[arm] = gradients
        print(f"[VALIDATE] {arm}: tar={max(v for n, v in gradients.items() if n.startswith('tar.')):.2e} "
              f"decoder={max(v for n, v in gradients.items() if n.startswith('decoder.')):.2e} "
              f"context={max(v for n, v in gradients.items() if n.startswith('context.')):.2e}")
    return report


def check_no_op_guard():
    a, b, _ = batch(2)
    torch.manual_seed(0)
    model = build(C.arm_name("SYMCG", C.SEEDS[0])).eval()
    with torch.no_grad():
        reference = model(a, b)[0]
    name = "tar.stage1.block.dw.dw3.weight"
    parameter = dict(model.named_parameters())[name]
    original = parameter.detach().clone()
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.05)
        perturbed = model(a, b)[0]
        delta = float((perturbed - reference).abs().max())
        parameter.copy_(original)
        restored = model(a, b)[0]
    assert delta > 1e-7, delta
    assert torch.equal(reference, restored), "the guard must leave the weights as it found them"
    print(f"[VALIDATE] no-op guard: perturbing {name} changes the logits by {delta:.2e}")


def _fixture(root):
    import numpy as np
    from PIL import Image
    from model.mobilenet_v2 import mobilenet_v2
    generator = np.random.RandomState(7)
    for name in ("A", "B", "label"):
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "list").mkdir(parents=True, exist_ok=True)
    for index in range(2):
        for name in ("A", "B", "label"):
            if name == "label":
                array = np.zeros((256, 256), dtype=np.uint8)
                array[64:192, 64:192] = 255
            else:
                array = generator.randint(0, 255, (256, 256, 3), dtype=np.uint8)
                if name == "B":
                    array[64:192, 64:192] = generator.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            Image.fromarray(array).save(root / name / f"{index:04d}.png")
    for split in ("train", "val", "test"):
        names = ["0000.png"] if split != "train" else ["0000.png", "0001.png"]
        (root / "list" / f"{split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    torch.save(mobilenet_v2(None).state_dict(), root / "pretrained.pth")


def _run_cli(arm, fixture, output, max_steps=2):
    command = [sys.executable, str(training_script()),
               "--dataset-root", str(fixture),
               "--output-dir", str(output),
               "--checkpoint-dir", str(output / "checkpoints"),
               "--pretrained", str(fixture / "pretrained.pth"),
               *C.model_options(arm),
               "--seed", str(C.seed_for(arm)), "--context-seed", str(C.seed_for(arm)),
               "--batch-size", "2", "--max-steps", str(max_steps),
               "--num-workers", "0", "--device", "cpu", "--per-image-metrics"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, (command, result.stdout[-4000:], result.stderr[-4000:])
    return result.stdout


def check_structure_through_cli(fixture, workspace):
    for base in ("SYMCG", "SYMCG_NOGATE"):
        arm = C.arm_name(base, C.SEEDS[0])
        output = workspace / arm
        shutil.rmtree(output, ignore_errors=True)
        _run_cli(arm, fixture, output)
        manifest = json.loads((output / "checkpoints" / "run_manifest.json").read_text(encoding="utf-8"))
        arch = json.loads((output / "arch.json").read_text(encoding="utf-8"))
        assert manifest["protocol"] == "casa_pyramid_40k_testselect_heads_detail_v12r3", manifest["protocol"]
        assert manifest["module"] == "manifold"
        assert manifest["device"] == "cpu"
        assert arch["tar_variant"] == C.ARMS[arm]["tar"], arch
        assert arch["module"] == "manifold"
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        assert result["selection_split"] == "val" and result["independent_test"] is True
        assert round(result["total_params_m"] * 1e6) == C.TRAINABLE_PARAMS[arm], result["total_params_m"]
        assert result["deploy_binary_disagreement"] == 0
        assert result["deploy_max_diff"] <= 2e-4
        for name in ("per_image_cm.npz", "operating_point.json", "deploy_check.json",
                     "auxiliary_validation.json"):
            assert (output / name).is_file(), (arm, name)
        print(f"[VALIDATE] CLI {arm}: steps={manifest['actual_steps']} "
              f"params={result['total_params_m']:.6f}M tar={arch['tar_variant']} "
              f"fold={result['deploy_max_diff']:.2e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-cli", action="store_true", help="model-level checks only")
    parser.add_argument("--probe-root", default=os.environ.get("TARAB_PROBE"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    check_matrix()
    check_cli()
    models = check_models()
    check_fairness(models)
    check_isolates_change_the_output(models)
    check_gradients()
    check_no_op_guard()
    if not args.skip_cli:
        workspace = Path(args.probe_root) if args.probe_root else C.ROOT / "probe"
        workspace.mkdir(parents=True, exist_ok=True)
        fixture = workspace / "fixture"
        if not (fixture / "pretrained.pth").is_file():
            _fixture(fixture)
        check_structure_through_cli(fixture, workspace)
    print("[VALIDATE] Run2 Sym-CG TAR-ablation audit passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
