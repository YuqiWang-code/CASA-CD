"""CPU audit for Run12: job matrix, CLI, parameters, folding, axes, gradients.

The four arms are one factor apart:
``CTRL`` has only the shared single-LN difference guide, ``POINT`` adds the
centre (displacement + Euclidean distance) residual with four zero relation
columns, ``E_REL`` adds the four neighbour relations and ``H_REL`` swaps the
distance of the centre *and* the relations to Lorentz.  At initialisation
``gamma = 0``, so all four arms must produce the identical main output; the
write-back is opened here before folding and gradient checks so a dead branch
cannot pass.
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
    assert len(jobs) == len(C.ARM_ORDER) * len(C.DATASETS), jobs
    assert {job for job in jobs} == {(arm, dataset) for dataset in C.DATASETS
                                     for arm in C.ARM_ORDER}, jobs
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.SEEDS == (2334, 2335), C.SEEDS
    for base in C.BASE_ORDER:
        seeds = sorted(C.seed_of(arm) for arm in C.ARM_ORDER if C.base_of(arm) == base)
        assert seeds == list(C.SEEDS), (base, seeds)
    point, e_rel, h_rel = (C.BASE_ARMS[name] for name in ("POINT", "E_REL", "H_REL"))
    assert C.BASE_ARMS["CTRL"]["module"] == "guide", C.BASE_ARMS["CTRL"]
    assert C.BASE_ARMS["CTRL"]["tar"] == "cg", C.BASE_ARMS["CTRL"]
    assert point == dict(module="rel", tar="cg", rel_center_only=True,
                         rel_geometry="euclidean"), point
    assert e_rel == dict(point, rel_center_only=False), e_rel
    assert h_rel == dict(e_rel, rel_geometry="lorentz"), h_rel
    assert set(C.GATES) == set(C.BASE_ORDER) - {"CTRL"}, C.GATES
    for name, gate in C.GATES.items():
        assert gate["versus"] in C.BASE_ORDER, (name, gate)
    print("[VALIDATE] matrix: 4 arms x 2 seeds x 2 datasets = 16 jobs")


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
    a = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(3))
    b = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(4))
    control = build(C.arm_name("CTRL", C.SEEDS[0]))
    with torch.no_grad():
        control_output = control(a, b)[0]
    for base in C.BASE_ORDER:
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm)
        expected = C.TRAINABLE_PARAMS.get(arm, 0)
        if expected:
            assert count(model) == expected, (arm, count(model), expected)
        with torch.no_grad():
            initial = model(a, b)[0]
        # gamma is zero: the relational arms must be an exact identity on the main path
        delta = float((initial - control_output).abs().max())
        assert delta == 0.0, (arm, "initial output is not the control identity", delta)
        open_gate(model)
        with torch.no_grad():
            values = model(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 128, 128) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        if base != "CTRL":
            assert not torch.allclose(values[0], control_output, atol=1e-4), f"{arm} is a no-op"
        folded = copy.deepcopy(model).switch_to_deploy()
        if expected:
            assert count(folded) == C.DEPLOY_PARAMS[arm], (arm, count(folded), C.DEPLOY_PARAMS[arm])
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
    """The geometry and relation switches must be real, and the guide must be shared."""
    a = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(5))
    b = torch.randn(1, 3, 128, 128, generator=torch.Generator().manual_seed(6))
    models = {base: build(C.arm_name(base, C.SEEDS[0])) for base in C.BASE_ORDER}
    for base, model in models.items():
        context = model.context
        assert sum(context.tokens_per_scale) == 0, base
        assert not hasattr(context, "qk") and not hasattr(context, "support_head"), base
        assert float(getattr(model.context, "mean_gate", torch.zeros(1)).detach()) == 0.0, base
        report = context.axis_report()
        assert report["kv_tokens"] == 0, (base, report)
    # compare guide parameters directly: same context seed, same construction order
    guide_ref = models["CTRL"].context.guide.state_dict()
    for base in C.BASE_ORDER[1:]:
        guide = models[base].context.guide.state_dict()
        assert guide.keys() == guide_ref.keys(), base
        for key in guide_ref:
            assert torch.equal(guide[key], guide_ref[key]), (base, key, "guide differs")
    # POINT's four relation columns are exact zeros
    fa = torch.randn(2, 24, 16, 16, generator=torch.Generator().manual_seed(7))
    fb = torch.randn(2, 24, 16, 16, generator=torch.Generator().manual_seed(8))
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
    assert point_evidence.shape == e_evidence.shape == h_evidence.shape == (2, 21, 16, 16)
    assert float(point_evidence[:, 17:].abs().max()) == 0.0, "POINT relation columns are not zero"
    # the same relation columns actually differ between dates in E_REL
    assert float(e_evidence[:, 5:].abs().max()) > 0.0, "E_REL relation columns are dead"
    # Lorentz vs Euclidean: only the distance columns may move
    assert not torch.allclose(e_evidence, h_evidence, atol=1e-6)
    print("[VALIDATE] relational axes: guide shared, POINT relation columns zero, "
          "E/H distances differ")
    # swapping the dates must not change the evidence (A/B symmetry)
    with torch.no_grad():
        swapped = e_rel.evidence(fb, fa)
    assert torch.allclose(swapped, e_evidence, atol=1e-6), float((swapped - e_evidence).abs().max())
    # identical dates produce an all-zero evidence field
    with torch.no_grad():
        same = e_rel.evidence(fa, fa)
    assert float(same.abs().max()) == 0.0, float(same.abs().max())
    print("[VALIDATE] relational evidence is A/B symmetric and zero for identical dates")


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
    assert float(delta.mean()) < 0.5 and float(delta.min()) < 0.0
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
            names += ["context.residual.project.weight", "context.residual.out.weight",
                      "context.residual.gamma"]
        for name in names:
            grad = model.get_parameter(name).grad
            assert grad is not None and float(grad.norm()) > 0, (arm, name)
        if base == "POINT":
            # the four relation columns are unused, so their columns of the write-back
            # projection must have zero gradient (they are structurally zero input)
            weight_grad = model.context.residual.out.weight.grad
            assert float(weight_grad[:, 17:].abs().max()) == 0.0, "POINT relation grads are not zero"
        print(f"[VALIDATE] {arm} carrier gradients non-zero")
        del model


def main():
    check_matrix()
    check_cli()
    check_models()
    check_relational_axes()
    check_bridge_is_a_competition()
    check_gradients()
    print("[VALIDATE] Run12 audit passed")


if __name__ == "__main__":
    main()
