"""CPU audit for Run1: job matrix, CLI, parameters, folding, attention, gradients.

The five arms differ by one factor at a time: ``LEGACY`` is the frozen Run1
guide-mode FineRefine, ``REFINE`` swaps in the sub-pixel semantic refinement
(SSR), ``STRAC_FIXED`` adds attention whose two prototypes come from a
checkerboard, ``STRAC_PLAIN`` uses a plain value source, and ``STRAC_FULL``
combines the guide-driven prototypes with the reparameterised value source.

The audit checks that the frozen trunk is bit-identical across arms, that every
arm is folded to the same function before training (so the deploy graph is not a
surprise), that the attention report describes the real tensor shapes, and that
a task loss reaches every new projection.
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


def build(arm):
    torch.manual_seed(C.seed_for(arm))
    return CASANet(None, **C.context_kwargs(arm)).eval()


def batch(size=1):
    a = torch.randn(size, 3, 256, 256, generator=torch.Generator().manual_seed(3))
    b = torch.randn(size, 3, 256, 256, generator=torch.Generator().manual_seed(4))
    return a, b


def open_control_output(model):
    """Open FineRefine's zero-initialised output so the LEGACY head is audible."""
    with torch.no_grad():
        model.fine.out.weight.normal_(0, 0.02)
        model.fine.out.bias.fill_(0.01)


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
    assert C.FINAL_GATE["versus"] == "LEGACY"
    assert C.PRIMARY_CONTRAST == ("STRAC_FULL", "REFINE"), C.PRIMARY_CONTRAST
    assert C.ATTENTION_GATE["candidate"] == "STRAC_FULL"
    assert C.EDGE_GATE["radius"] == 2 and C.EDGE_GATE["floor_radius"] == 1
    assert C.SMALL_OBJECT_GATE["versus"] == "LEGACY"
    print("[VALIDATE] matrix: 5 arms x 2 seeds x 2 datasets = 20 jobs, no reused arm")


def check_cli():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {legacy,refine,strac}", "--tar-variant {cg}",
                 "--decoder-variant {reparam}", "--selection-split {test,val}",
                 "--kv-mode {fixed,change}", "--source-rep {plain,rep}",
                 "--chunk-windows", "--attention-checkpoint", "--ds-weights",
                 "--per-image-metrics", "--guide-weight"):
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
        else:
            assert report["mode"] == "strac", (base, report)
            assert report["query_hw"] == [128, 128], (base, report)
            assert report["query_tokens"] == 2 * 16384, (base, report)
            assert report["per_query_kv"] == 40, (base, report)
            assert report["unique_kv_tokens"] == [512, 32], (base, report)
            assert report["heads"] == 4 and report["head_dim"] == 8, (base, report)
            assert report["cross_date"] is True and report["cross_level"] is True, (base, report)
            assert report["writeback"] == "ssr_context_fusion", (base, report)
            assert sum(report["unique_kv_tokens"]) == 544, (base, report)
            assert report["prototypes"] is True, (base, report)
    assert models["STRAC_FIXED"].context.axis_report()["kv_mode"] == "fixed"
    assert models["STRAC_PLAIN"].context.axis_report()["source_rep"] == "plain"
    refine = models["REFINE"].state_dict()
    full = models["STRAC_FULL"].state_dict()
    assert torch.equal(refine["fine.fuse.weight"], full["fine.fuse.weight"][:, :80]), \
        "the SSR common columns are not shared between REFINE and STRAC"
    assert torch.equal(refine["fine.out.weight"], full["fine.out.weight"])
    print("[VALIDATE] fairness: frozen trunk/guide/SSR columns identical, attention report real")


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


def check_gradients():
    """A real task loss must reach every new projection after a few steps."""
    a, b = batch(size=2)
    target = (torch.rand(2, 1, 256, 256, generator=torch.Generator().manual_seed(22)) > 0.7).float()
    from train_CASA import guide_loss  # noqa: E402  (runtime models tree)
    required = {
        "REFINE": ("fine.sem.weight", "fine.fuse.weight", "fine.raw.weight",
                   "fine.mix.dw.dw3.weight", "fine.out.weight",
                   "fine.local.temporal.proj_c.weight"),
        "STRAC_FULL": ("context.strac.q_proj.weight", "context.strac.k_proj1.weight",
                       "context.strac.k_proj2.weight", "context.strac.v_proj.weight",
                       "context.strac.out.weight",
                       "context.strac.v_rep1.temporal.proj_c.weight"),
    }
    for base in ("REFINE", "STRAC_FIXED", "STRAC_PLAIN", "STRAC_FULL"):
        arm = C.arm_name(base, C.SEEDS[0])
        model = build(arm).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        trace = []
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            outputs, auxiliary = model(a, b, return_aux=True)
            loss = F.binary_cross_entropy(outputs[0].clamp(1e-6, 1 - 1e-6), target)
            loss = loss + 0.1 * guide_loss(auxiliary["guide_logits"], target)
            loss.backward()
            trace.append({name: float(p.grad.abs().max()) for name, p in model.named_parameters()
                          if p.grad is not None})
            optimizer.step()
        probe = "STRAC_FULL" if base.startswith("STRAC") else base
        for name in required[probe]:
            assert name in trace[-1], (arm, name, "no gradient tensor")
            assert trace[-1][name] > 0, (arm, name, trace[-1][name])
        assert trace[-1]["context.guide.guide.weight"] > 0, (arm, "guide has no gradient")
        print(f"[VALIDATE] gradients {arm}: guide {trace[-1]['context.guide.guide.weight']:.2e}, "
              f"head {trace[-1].get('fine.fuse.weight', 0):.2e}, "
              f"q {trace[-1].get('context.strac.q_proj.weight', 0):.2e}")


def check_no_op_guard():
    """Perturbing the new projections must change the deployed-free logits."""
    a, b = batch()
    model = build(C.arm_name("STRAC_FULL", C.SEEDS[0])).eval()
    with torch.no_grad():
        before, _ = model(a, b, return_aux=True)
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for module in (model.context.strac.q_proj, model.context.strac.k_proj1,
                       model.context.strac.v_proj, model.context.strac.out,
                       model.fine.mix.dw.dw3, model.fine.fuse):
            module.weight.add_(torch.randn(module.weight.shape, generator=generator) * 0.05)
        after, _ = model(a, b, return_aux=True)
    delta = float((after[0] - before[0]).abs().max())
    assert delta > 1e-7, ("the new projections are a no-op", delta)
    print(f"[VALIDATE] no-op guard: logit change {delta:.2e}")


def main():
    check_matrix()
    check_cli()
    check_models()
    check_fairness()
    check_predict_skips_the_guide()
    check_bridge_is_a_competition()
    check_gradients()
    check_no_op_guard()
    print("[VALIDATE] Run1 audit passed")


if __name__ == "__main__":
    main()
