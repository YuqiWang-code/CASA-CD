"""CPU audit for Run12R: job matrix, CLI, parameters, folding, axes, gradients.

The four arms are one factor apart: ``CTRL`` has only the shared single-LN
difference guide, ``POINT`` adds the centre (displacement and distance) residual
with eight zero relation columns, ``E_REL`` adds the eight neighbour relations and
``H_REL`` swaps the distance of the centre *and* the relations to Lorentz with a
midpoint Log / parallel-transport displacement.  At initialisation ``gamma = 0``,
so all four arms must produce the identical main output; the write-back is opened
here before folding and gradient checks so a dead branch cannot pass.  ``CTRL``
must keep the Run12 control budget, which is the graph-equivalence witness for
reusing the completed SYSU CTRL pair.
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


def open_gate(model):
    """Open the relational write-back so the branch is exercised by checks."""
    context = model.context
    if hasattr(context, "residual"):
        with torch.no_grad():
            context.residual.gamma.fill_(0.5)


def check_matrix():
    jobs = C.experiments()
    expected = {(arm, dataset) for dataset in C.DATASETS for arm in C.ARM_ORDER
                if (arm, dataset) not in C.SKIP_JOBS}
    assert len(jobs) == 14 and set(jobs) == expected, (len(jobs), jobs)
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.SEEDS == (2334, 2335), C.SEEDS
    for base in C.BASE_ORDER:
        seeds = sorted(C.seed_of(arm) for arm in C.ARM_ORDER if C.base_of(arm) == base)
        assert seeds == list(C.SEEDS), (base, seeds)
    point, e_rel, h_rel = (C.BASE_ARMS[name] for name in ("POINT", "E_REL", "H_REL"))
    assert C.BASE_ARMS["CTRL"] == dict(module="guide", tar="cg"), C.BASE_ARMS["CTRL"]
    assert point == dict(module="rel", tar="cg", rel_center_only=True,
                         rel_geometry="euclidean"), point
    assert e_rel == dict(point, rel_center_only=False), e_rel
    assert h_rel == dict(e_rel, rel_geometry="lorentz"), h_rel
    assert set(C.GATES) == set(C.BASE_ORDER) - {"CTRL"}, C.GATES
    for name, gate in C.GATES.items():
        assert gate["versus"] in C.BASE_ORDER, (name, gate)
    # the two completed Run12 CTRL runs are read-only references, never jobs
    assert set(C.REFERENCE) == {("CTRL-2334", "SYSU-CD-256"),
                                ("CTRL-2335", "SYSU-CD-256")}, C.REFERENCE
    assert all(dataset == "SYSU-CD-256" for _, dataset in C.SKIP_JOBS)
    print("[VALIDATE] matrix: 4 arms x 2 seeds x 2 datasets - 2 reference CTRL = 14 jobs")


def check_cli():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {none,hyperbolic,qkv,matched,difference,manifold,hra,local,rel,guide}",
                 "--tar-variant {reparam,plain,diff,spp,spp1,cg}",
                 "--decoder-variant {reparam,plain,none}",
                 "--selection-split {test,val}", "--support",
                 "--rel-width", "--rel-geometry {euclidean,lorentz}", "--rel-center-only",
                 "--guide-source {tar,diff}", "--ds-weights", "--per-image-metrics"):
        assert flag in help_text, flag
    print("[VALIDATE] CLI")


def check_models():
    a = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(3))
    b = torch.randn(1, 3, 256, 256, generator=torch.Generator().manual_seed(4))
    control = build(C.arm_name("CTRL", C.SEEDS[0]))
    with torch.no_grad():
        control_output = control(a, b)[0]
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        with torch.no_grad():
            initial = model(a, b)[0]
        # gamma is zero: the relational arms must be an exact identity on the main path
        delta = float((initial - control_output).abs().max())
        assert delta == 0.0, (arm, "initial output is not the control identity", delta)
        open_gate(model)
        with torch.no_grad():
            values = model(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 256, 256) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        if base != "CTRL":
            assert not torch.allclose(values[0], control_output, atol=1e-4), f"{arm} is a no-op"
        folded = copy.deepcopy(model).switch_to_deploy()
        assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded))
        with torch.no_grad():
            deployed = folded(a, b)
        delta = max(float((x - y).abs().max()) for x, y in zip(values, deployed))
        assert delta <= 2e-4, (arm, delta)
        binary = sum(int((x > 0.5).sum()) for x in values) - sum(int((y > 0.5).sum()) for y in deployed)
        assert binary == 0, (arm, binary)
        print(f"[VALIDATE] {arm} trainable={count(model)} deploy={count(folded)} "
              f"fold_maxdiff={delta:.3e}")
        del model, folded


def check_relational_axes():
    """Geometry and relation switches must be real, the guide must be shared."""
    a = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(5))
    b = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(6))
    models = {base: build(C.arm_name(base, C.SEEDS[0])) for base in C.BASE_ORDER}
    for base, model in models.items():
        context = model.context
        assert sum(context.tokens_per_scale) == 0, base
        assert not hasattr(context, "qk") and not hasattr(context, "support_head"), base
        report = context.axis_report()
        assert report["kv_tokens"] == 0, (base, report)
        if base != "CTRL":
            assert report["writeback"] == "post_fine_128_logit", report
            assert report["evidence_channels"] == 25, report
            assert report["input_stem"] == 0 and report["input_channels"] == 16, report
            assert report["neighbourhood"] == ("eight" if base != "POINT" else "centre_only"), report
    # compare guide parameters directly: same context seed, same construction order
    guide_ref = models["CTRL"].context.guide.state_dict()
    for base in C.BASE_ORDER[1:]:
        guide = models[base].context.guide.state_dict()
        assert guide.keys() == guide_ref.keys(), base
        for key in guide_ref:
            assert torch.equal(guide[key], guide_ref[key]), (base, key, "guide differs")
    # the residual operates on the 16ch stem, not the 24ch s0
    fa = torch.randn(2, 16, 32, 32, generator=torch.Generator().manual_seed(7))
    fb = torch.randn(2, 16, 32, 32, generator=torch.Generator().manual_seed(8))
    point = models["POINT"].context.residual
    e_rel = models["E_REL"].context.residual
    h_rel = models["H_REL"].context.residual
    assert point.relations is False and e_rel.relations is True, (point.relations, e_rel.relations)
    assert point.geometry == e_rel.geometry == "euclidean", point.geometry
    assert h_rel.geometry == "lorentz", h_rel.geometry
    with torch.no_grad():
        point_evidence = point.evidence(fa, fb)
        e_evidence = e_rel.evidence(fa, fb)
        h_evidence = h_rel.evidence(fa, fb)
    assert point_evidence.shape == e_evidence.shape == h_evidence.shape == (2, 25, 32, 32)
    assert float(point_evidence[:, 17:].abs().max()) == 0.0, "POINT relation columns are not zero"
    assert float(e_evidence[:, 17:].abs().max()) > 0.0, "E_REL relation columns are dead"
    assert not torch.allclose(e_evidence, h_evidence, atol=1e-6)
    print("[VALIDATE] axes: guide shared, POINT relation columns zero, E/H differ")
    with torch.no_grad():
        swapped = e_rel.evidence(fb, fa)
        same = e_rel.evidence(fa, fa)
    assert torch.allclose(swapped, e_evidence, atol=1e-6), float((swapped - e_evidence).abs().max())
    assert float(same.abs().max()) == 0.0, float(same.abs().max())
    print("[VALIDATE] evidence is A/B symmetric and zero for identical dates")


def check_predict_skips_the_guide():
    model = build(C.arm_name("E_REL", C.SEEDS[0]))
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
        gate = stage.gate(torch.zeros(2, 64, 8, 8) + 1e-3).sigmoid()
    assert torch.allclose(gate, torch.full_like(gate, 0.5), atol=1e-4), gate.mean()
    assert float(delta.detach().mean()) < 0.5 and float(delta.detach().min()) < 0.0
    print("[VALIDATE] bridge gate is a 50/50 mix at init and delta stays signed")


def check_gradients():
    a = torch.randn(2, 3, 128, 128, generator=torch.Generator().manual_seed(9))
    b = torch.randn(2, 3, 128, 128, generator=torch.Generator().manual_seed(10))
    target = (torch.rand(2, 1, 128, 128, generator=torch.Generator().manual_seed(11)) > 0.9).float()
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        torch.manual_seed(0)
        model = CASANet(None, **C.context_kwargs(arm)).train()
        open_gate(model)
        logits, auxiliary = model(a, b, return_aux=True)
        loss = sum(F.binary_cross_entropy_with_logits(value, target) for value in logits)
        for guide in auxiliary["guide_logits"]:
            pooled = F.adaptive_avg_pool2d(target, guide.shape[-2:])
            loss = loss + 0.1 * F.binary_cross_entropy_with_logits(guide, pooled)
        loss.backward()
        names = ["head.weight", "fine.out.weight",
                 "tar.stage1.content.weight", "tar.stage1.difference.weight",
                 "tar.stage1.gate.weight", "context.guide.guide.weight"]
        if base != "CTRL":
            names += ["context.residual.project.weight", "context.residual.mix.weight",
                      "context.residual.local.weight", "context.residual.out.weight",
                      "context.residual.gamma"]
        for name in names:
            grad = model.get_parameter(name).grad
            assert grad is not None and float(grad.norm()) > 0, (arm, name)
        if base == "POINT":
            # the eight relation columns are structurally zero inputs to the mixer,
            # so their incoming weights can never receive a task gradient
            weight_grad = model.context.residual.mix.weight.grad
            assert float(weight_grad[:, 17:].abs().max()) == 0.0, "POINT relation grads are not zero"
        print(f"[VALIDATE] {arm} carrier gradients non-zero")
        del model


def check_control_budget_is_the_run12_control():
    """Reusing the completed SYSU CTRL pair is only valid if the graph is equal."""
    for seed in C.SEEDS:
        arm = C.arm_name("CTRL", seed)
        assert C.TRAINABLE_PARAMS[arm] == 2072276, (arm, C.TRAINABLE_PARAMS[arm])
        assert C.DEPLOY_PARAMS[arm] == 2025667, (arm, C.DEPLOY_PARAMS[arm])
    print("[VALIDATE] CTRL keeps the Run12 control budget (2072276 / 2025667)")


def main():
    check_matrix()
    check_cli()
    check_models()
    check_relational_axes()
    check_predict_skips_the_guide()
    check_bridge_is_a_competition()
    check_gradients()
    check_control_budget_is_the_run12_control()
    print("[VALIDATE] Run12R audit passed")


if __name__ == "__main__":
    main()
