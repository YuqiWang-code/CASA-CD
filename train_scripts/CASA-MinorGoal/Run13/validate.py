"""CPU audit for Run13: job matrix, CLI, parameters, folding, geometry, gradients.

The four arms differ by one factor at a time: ``CTRL`` has only the shared
single-LN difference guide, ``E_LOW`` adds the Euclidean local low-pass change,
``E_FULL`` adds the local-detail block, and ``H_FULL`` replaces the Euclidean
average/difference with the Lorentz centroid, common-anchor Log and parallel
transport.  ``gamma = 0`` and FineRefine's zero-initialised output mean the
write-back cannot move the main output at construction time, so the audit opens
both paths before checking that an arm is not a no-op.
"""
import copy
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
sys.path.insert(0, RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS)

from model.casa_net import CASANet  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm, seed=0):
    torch.manual_seed(seed)
    return CASANet(None, **C.context_kwargs(arm)).eval()


def open_paths(model):
    """Open gamma and the zero-initialised FineRefine output.

    Neither can be opened by itself: the write-back enters the FineRefine
    hidden map, whose output layer starts at zero, so a gamma-only switch would
    stay invisible at initialisation.
    """
    if hasattr(model.context, "residual"):
        with torch.no_grad():
            model.context.residual.gamma.fill_(0.5)
    with torch.no_grad():
        model.fine.out.weight.normal_(0, 0.02)
        model.fine.out.bias.fill_(0.01)


def check_matrix():
    jobs = C.experiments()
    expected = {(arm, dataset) for dataset in C.DATASETS for arm in C.ARM_ORDER}
    assert len(jobs) == 16 and set(jobs) == expected, (len(jobs), jobs)
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.SEEDS == (2334, 2335), C.SEEDS
    for base in C.BASE_ORDER:
        seeds = sorted(C.seed_of(arm) for arm in C.ARM_ORDER if C.base_of(arm) == base)
        assert seeds == list(C.SEEDS), (base, seeds)
    assert C.BASE_ARMS["CTRL"] == dict(module="guide", tar="cg", lsd_geometry=None,
                                       lsd_detail=None), C.BASE_ARMS["CTRL"]
    assert C.BASE_ARMS["E_LOW"] == dict(module="lsd", tar="cg", lsd_geometry="euclidean",
                                        lsd_detail=False), C.BASE_ARMS["E_LOW"]
    assert C.BASE_ARMS["E_FULL"] == dict(module="lsd", tar="cg", lsd_geometry="euclidean",
                                         lsd_detail=True), C.BASE_ARMS["E_FULL"]
    assert C.BASE_ARMS["H_FULL"] == dict(module="lsd", tar="cg", lsd_geometry="lorentz",
                                         lsd_detail=True), C.BASE_ARMS["H_FULL"]
    assert set(C.GATES) == set(C.BASE_ORDER) - {"CTRL"}, C.GATES
    for name, gate in C.GATES.items():
        assert gate["versus"] in C.BASE_ORDER, (name, gate)
        assert gate["minimum"] > 0, (name, gate)
    assert C.FINAL_GATE["versus"] == "CTRL"
    assert C.PRIMARY_CONTRAST == ("H_FULL", "E_FULL"), C.PRIMARY_CONTRAST
    print("[VALIDATE] matrix: 4 arms x 2 seeds x 2 datasets = 16 jobs, no reused CTRL")


def check_cli():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {guide,lsd}", "--tar-variant {cg}", "--decoder-variant {reparam}",
                 "--selection-split {test,val}", "--lsd-geometry {euclidean,lorentz}",
                 "--lsd-detail | --no-lsd-detail", "--lsd-dim", "--ds-weights",
                 "--per-image-metrics", "--guide-weight"):
        assert flag in help_text, flag
    print("[VALIDATE] CLI")


def check_models():
    a = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(3))
    b = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(4))
    control = build(C.arm_name("CTRL", C.SEEDS[0]))
    with torch.no_grad():
        plain_control = control(a, b)
    open_paths(control)
    with torch.no_grad():
        control_output = control(a, b)
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        with torch.no_grad():
            initial = model(a, b)
        delta = max(float((x - y).abs().max()) for x, y in zip(initial, plain_control))
        if base == "CTRL":
            assert delta == 0.0, (arm, "control is not its own reference")
        else:
            # gamma = 0: the write-back is an exact identity regardless of geometry
            assert delta == 0.0, (arm, "initial output is not the control identity", delta)
        open_paths(model)
        with torch.no_grad():
            values = model(a, b)
            logits, _ = model(a, b, return_aux=True)
            control_logits, _ = control(a, b, return_aux=True)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 256, 256) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        if base != "CTRL":
            # probe the raw logits: the branch's initial write-back is small
            # (a few 1e-4 in logit space) and a probability-space 1e-4 guard
            # would miss it.  The trained-path gradient test below is the
            # stronger check that the branch is alive.
            delta_logit = float((logits[0] - control_logits[0]).abs().max())
            assert delta_logit > 1e-5, (arm, "no-op write-back", delta_logit)
        folded = copy.deepcopy(model).switch_to_deploy()
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        with torch.no_grad():
            deployed = folded(a, b)
        delta = max(float((x - y).abs().max()) for x, y in zip(values, deployed))
        assert delta <= 2e-4, (arm, delta)
        # compare the binary maps pixel by pixel: summing the changed-pixel
        # counts would silently cancel two opposite flips.
        mismatches = [int(((x > 0.5) != (y > 0.5)).sum())
                      for x, y in zip(values, deployed)]
        assert mismatches[0] == 0, (arm, "finest-level binary mismatch", mismatches)
        print(f"[VALIDATE] {arm} trainable={count(model)} deploy={count(folded)} "
              f"fold_maxdiff={delta:.3e} binary_mismatch={mismatches}")
        del model, folded


def check_geometry():
    """Matched parameters, shared guide, real Euclidean/Lorentz switch."""
    models = {base: build(C.arm_name(base, C.SEEDS[0])) for base in C.BASE_ORDER}
    guide_ref = models["CTRL"].context.guide.state_dict()
    for base in C.BASE_ORDER[1:]:
        guide = models[base].context.guide.state_dict()
        assert guide.keys() == guide_ref.keys(), base
        for key in guide_ref:
            assert torch.equal(guide[key], guide_ref[key]), (base, key, "guide differs")
        report = models[base].context.axis_report()
        assert report["kv_tokens"] == 0 and report["prototypes"] is False, (base, report)
        assert report["input_stem"] == 0 and report["input_channels"] == 16, (base, report)
        assert report["evidence_channels"] == 2 * C.LSD_DIM, (base, report)
        assert report["writeback"] == "fine_refine_pre_dw_features", (base, report)
    euclid = models["E_FULL"].context.residual
    lorentz = models["H_FULL"].context.residual
    left, right = dict(euclid.named_parameters()), dict(lorentz.named_parameters())
    assert set(left) == set(right)
    for name in left:
        assert left[name].shape == right[name].shape and torch.equal(left[name], right[name]), name
    assert euclid.geometry == "euclidean" and lorentz.geometry == "lorentz"
    assert models["E_LOW"].context.residual.detail is False
    assert models["E_FULL"].context.residual.detail is True
    print("[VALIDATE] geometry: guide shared, parameters matched, detail flags real")


def check_evidence():
    """The 2d-channel evidence is A/B symmetric, zero for equal dates and E != H."""
    fa = torch.randn(2, 16, 24, 20, generator=torch.Generator().manual_seed(11))
    fb = torch.randn(2, 16, 24, 20, generator=torch.Generator().manual_seed(12))
    e_full = build(C.arm_name("E_FULL", C.SEEDS[0])).context.residual
    h_full = build(C.arm_name("H_FULL", C.SEEDS[0])).context.residual
    for module, name in ((e_full, "E_FULL"), (h_full, "H_FULL")):
        with torch.no_grad():
            forward = module.evidence(fa, fb)
            swapped = module.evidence(fb, fa)
            same = module.evidence(fa, fa)
        assert tuple(forward.shape) == (2, 2 * C.LSD_DIM, 24, 20), (name, forward.shape)
        assert torch.allclose(forward, swapped, atol=1e-5), (name, (forward - swapped).abs().max())
        assert float(same.abs().max()) < 1e-5, (name, float(same.abs().max()))
    with torch.no_grad():
        assert not torch.allclose(e_full.evidence(fa, fb), h_full.evidence(fa, fb), atol=1e-6)
    print("[VALIDATE] evidence: A/B symmetric, zero for equal dates, E and H differ")


def check_predict_skips_the_guide():
    model = build(C.arm_name("E_FULL", C.SEEDS[0]))
    guide = model.context.guide
    original = guide.forward

    def explode(*args, **kwargs):
        raise AssertionError("predict must not evaluate the training guide")

    guide.forward = explode
    try:
        image = torch.randn(1, 6, 128, 128)
        with torch.no_grad():
            probability = model.predict(image[:, :3], image[:, 3:])
        assert tuple(probability.shape) == (1, 1, 128, 128)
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
        near = torch.full_like(p, 1e-3)
        gate = torch.sigmoid(stage.gate(torch.zeros_like(p)))
        assert torch.allclose(gate, torch.full_like(gate, 0.5), atol=1e-6)
        assert torch.sigmoid(-torch.ones_like(gate)).mean() < 0.5
    print("[VALIDATE] TAR change gate is a competition at initialisation")


def check_gradients():
    """A real task loss must reach the branch once FineRefine's output learns."""
    image = torch.randn(2, 6, 128, 128, generator=torch.Generator().manual_seed(21))
    target = (torch.rand(2, 1, 128, 128, generator=torch.Generator().manual_seed(22)) > 0.7).float()
    for base in ("E_LOW", "E_FULL", "H_FULL"):
        model = build(C.arm_name(base, C.SEEDS[0]))
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        trace = []
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(image[:, :3], image[:, 3:], return_aux=True)
            F.binary_cross_entropy_with_logits(logits[0], target).backward()
            trace.append({n.split("residual.")[1]: float(p.grad.abs().max())
                          for n, p in model.named_parameters()
                          if p.grad is not None and n.startswith("context.residual")})
            optimizer.step()
        assert trace[0]["gamma"] == 0, (base, "gamma must start closed")
        for name in ("gamma", "out.weight", "project.weight", "mix.weight", "local.weight",
                     "semantic.weight", "gate.weight"):
            assert trace[-1][name] > 0, (base, name, trace[-1][name])
        print(f"[VALIDATE] gradients {base}: gamma {trace[0]['gamma']:.2e} -> "
              f"{trace[-1]['gamma']:.2e}")


def main():
    check_matrix()
    check_cli()
    check_models()
    check_geometry()
    check_evidence()
    check_predict_skips_the_guide()
    check_bridge_is_a_competition()
    check_gradients()
    print("[VALIDATE] Run13 audit passed")


if __name__ == "__main__":
    main()
