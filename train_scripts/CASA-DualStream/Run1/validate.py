"""CPU audit for Run1: job matrix, CLI, parameters, folding, gradients."""
import copy
import os
import subprocess
import sys

import torch

import config as C

RUNTIME_MODELS = str(C.RUNTIME / "models")
LOCAL_MODELS = str(C.SCRIPTS.parents[2] / "models")
MODELS = RUNTIME_MODELS if os.path.isdir(RUNTIME_MODELS) else LOCAL_MODELS
sys.path.insert(0, MODELS)

from model.casa_net import CASANet  # noqa: E402
from model.layers.dual_stream_context import DualStreamContext  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


def build(arm):
    spec = C.ARMS[arm]
    return CASANet(None, module=spec["module"], decoder=spec["decoder"]).eval()


def check_matrix():
    jobs = C.experiments()
    assert len(jobs) == 8, jobs
    assert set(jobs) == {(arm, dataset) for dataset in C.DATASETS for arm in C.ARM_ORDER}
    assert C.DATASETS == ("SYSU-CD-256", "LEVIR-CD-256"), C.DATASETS
    assert C.ARM_ORDER == ("FULL", "WO_DUALSTREAM", "WO_DCR", "BASE")
    expected = {
        "FULL": ("dualstream", "dcr"),
        "WO_DUALSTREAM": ("encoder", "dcr"),
        "WO_DCR": ("dualstream", "plain"),
        "BASE": ("encoder", "plain"),
    }
    for arm, pair in expected.items():
        spec = C.ARMS[arm]
        assert (spec["module"], spec["decoder"]) == pair, (arm, spec)
    assert all(C.seed_for(arm) == 2334 for arm in C.ARM_ORDER)
    assert C.GPUS == (1,), C.GPUS
    assert len({C.TRAINABLE_PARAMS[a] for a in C.ARM_ORDER}) == 4
    assert len({C.DEPLOY_PARAMS[a] for a in C.ARM_ORDER}) == 4
    print("[VALIDATE] matrix")


def check_cli():
    script = str(C.train_script())
    if not os.path.isfile(script):
        script = os.path.join(LOCAL_MODELS, "train_CASA.py")
    help_text = subprocess.run([sys.executable, script, "--help"],
                               capture_output=True, text=True, check=True).stdout
    for flag in ("--module {dualstream,encoder}", "--decoder {dcr,plain}",
                 "--selection-split {test,val}", "--dual-guide-input {abs,raw}",
                 "--context-seed", "--seed", "--resume", "--detail-head",
                 "--guide-weight", "--orth-weight", "--sep-weight"):
        assert flag in help_text, flag
    print("[VALIDATE] CLI")


def check_models():
    torch.manual_seed(0)
    a, b = torch.randn(1, 3, 128, 128), torch.randn(1, 3, 128, 128)
    for arm in C.ARM_ORDER:
        model = build(arm)
        assert count(model) == C.TRAINABLE_PARAMS[arm], (arm, count(model))
        with torch.no_grad():
            values = model(a, b)
        assert len(values) == 4 and all(tuple(v.shape) == (1, 1, 128, 128) for v in values), arm
        assert all(torch.isfinite(v).all() for v in values), arm
        assert all((v >= 0).all() and (v <= 1).all() for v in values), arm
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


def check_context_noop_and_gradients():
    ctx = DualStreamContext(collect_diag=True)
    assert sum(p.numel() for p in ctx.parameters()) == 17711
    assert ctx.gamma_m.abs().sum() == 0 and ctx.gamma_d.abs().sum() == 0
    m = [torch.randn(1, 64, s, s) for s in (64, 32, 16, 8)]
    d = [torch.randn(1, 64, s, s) for s in (64, 32, 16, 8)]
    out_m, out_d, aux = ctx(m, d, return_aux=True)
    assert all(torch.equal(x, y) for x, y in zip(out_m, m))
    assert all(torch.equal(x, y) for x, y in zip(out_d, d))
    assert len(aux["guide_logits"]) == 4 and "dual_geom" in aux

    torch.manual_seed(4)
    a, b = torch.randn(2, 3, 128, 128), torch.randn(2, 3, 128, 128)
    target = (torch.rand(2, 1, 128, 128) > 0.9).float()
    for arm in C.ARM_ORDER:
        model = build(arm).train()
        if model.module == "dualstream":
            with torch.no_grad():
                model.context.gamma_m.fill_(0.05)
                model.context.gamma_d.fill_(0.05)
        logits, auxiliary = model(a, b, return_aux=True)
        loss = sum(torch.nn.functional.binary_cross_entropy_with_logits(z, target)
                   for z in logits) / 4
        if model.module == "dualstream":
            guide = sum(torch.nn.functional.binary_cross_entropy_with_logits(
                z, torch.nn.functional.adaptive_avg_pool2d(target, z.shape[-2:]))
                for z in auxiliary["guide_logits"])
            loss = loss + 0.1 * guide + auxiliary["dual_geom"]["orth"] + auxiliary["dual_geom"]["sep"]
        loss.backward()
        params = dict(model.named_parameters())
        names = ["head.weight"]
        if model.module == "dualstream":
            names += ["dual_tar.stages.0.proj_m.weight", "dual_tar.stages.0.proj_d.weight",
                      "context.guide.weight", "context.proj_q_m.weight",
                      "context.proj_k_m.weight", "context.proj_v_m.weight",
                      "context.proj_o_m.weight", "context.gate_m.weight",
                      "context.raw_temperature_m", "context.scale_bias_m",
                      "context.gamma_m", "fuse.fuse.0.weight"]
        else:
            names += ["encoder_fusion.projections.0.weight"]
        for name in names:
            grad = params[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, (arm, name)
        if model.decoder_name == "dcr":
            decoder_grads = [p.grad for n, p in params.items() if n.startswith("decoder.") and p.grad is not None]
            assert any(g.abs().sum() > 0 for g in decoder_grads), arm
        print(f"[VALIDATE] {arm} guide/gradients non-zero loss={float(loss.detach()):.4f}")


def main():
    torch.set_num_threads(4)
    check_matrix()
    check_cli()
    check_models()
    check_context_noop_and_gradients()
    print("[VALIDATE] CASA-DualStream Run1 audit passed")


if __name__ == "__main__":
    main()
