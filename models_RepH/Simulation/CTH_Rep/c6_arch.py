"""C6 -- parameter budget, CTRL equivalence, no-op guard and deploy topology."""
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2] / "Code"
sys.path.insert(0, str(CODE))

from _common import check, report, write_csv  # noqa: E402
from model.casa_net import CASANet  # noqa: E402
from model.layers.cth_rep import CTHDeployLevel, CTHMetricLevel  # noqa: E402


def build(arm, seed=0, scales=None):
    config = dict(module="none", reph_arm="legacy", cth_arm=arm,
                  tar_variant="reparam", decoder_variant="reparam",
                  reparam_mode="reparam")
    torch.manual_seed(seed)
    return CASANet(cth_scales=scales, **config)


def main():
    torch.manual_seed(0)
    rows, checks = [], []
    image = torch.rand(2, 6, 256, 256, generator=torch.Generator().manual_seed(1))

    control = build("none", 0).eval()
    with torch.no_grad():
        reference = control.forward_logits((image * 500.0)[:, :3],
                                           (image * 500.0)[:, 3:])

    for arm in ("e-metric-fixed", "h-metric-fixed", "e-metric-plain",
                "h-metric-plain", "e-metric-rep", "h-metric-rep"):
        model = build(arm, 0, {"1": 0.5, "2": 0.5}).eval()
        assets = model.cth.assets()
        checks.append(dict(label=f"{arm} train params", value=assets["train_params"],
                           threshold=5000.0, passed=assets["train_params"] <= 5000))
        checks.append(dict(label=f"{arm} deploy params", value=assets["deploy_params"],
                           threshold=5000.0, passed=assets["deploy_params"] <= 5000))
        checks.append(dict(label=f"{arm} compact geometry", value=assets["compact_geometry"],
                           threshold=1000.0, passed=assets["compact_geometry"] <= 1000))

        shared = [k for k in model.state_dict() if k.startswith("encoder.")]
        sd_control = control.state_dict()
        same = all(torch.equal(sd_control[k], model.state_dict()[k]) for k in shared)
        checks.append(dict(label=f"{arm} encoder weights match CTRL", value=0 if same else 1,
                           threshold=0, passed=same))

        # random-init encoders emit tiny features; scale the input so their RMS
        # matches a pretrained backbone (~0.4) and the metric leaves its linear
        # regime -- the real calibration is measured by S0 on the server.
        probe = image * 500.0
        with torch.no_grad():
            logits = model.forward_logits(probe[:, :3], probe[:, 3:])
        delta = max(float((a - b).abs().max()) for a, b in zip(reference, logits))
        checks.append(dict(label=f"{arm} init equivalence with CTRL", value=delta,
                           threshold=1e-9, passed=delta <= 1e-9))

        # no-op guard: the geometry branch must be able to change the output
        with torch.no_grad():
            for level in model.cth.levels.values():
                level.evidence.weight.normal_(std=1.0)
            moved = model.forward_logits(probe[:, :3], probe[:, 3:])
        guard = max(float((a - b).abs().max()) for a, b in zip(reference, moved))
        checks.append(dict(label=f"{arm} no-op guard (evidence moved)", value=guard,
                           threshold=1e-4, passed=guard >= 1e-4))
        rows.append(dict(arm=arm, train=assets["train_params"],
                         deploy=assets["deploy_params"],
                         compact=assets["compact_geometry"], guard=guard, init=delta))

        deploy = build(arm, 0, {"1": 0.5, "2": 0.5})
        deploy.load_state_dict(model.state_dict())
        deploy.switch_to_deploy().eval()
        # the evidence readout (P^l_s, 1024 params) is a deployable part of the
        # module; the geometry branches (main/h/v/diag/spatial) must be gone.
        trainable = [n for n, p in deploy.named_parameters()
                     if p.requires_grad and n.startswith("cth.")
                     and "evidence" not in n and not n.startswith("cth.gate")]
        checks.append(dict(label=f"{arm} deploy has no trainable geometry",
                           value=len(trainable), threshold=0, passed=not trainable))
        buffers = sum(t.numel() for n, t in deploy.named_buffers() if "cth" in n)
        checks.append(dict(label=f"{arm} deploy buffers", value=buffers,
                           threshold=5000.0, passed=buffers <= 5000))
        assert all(isinstance(lv, CTHDeployLevel) for lv in deploy.cth.levels.values())

    ok = report("C6 arch", checks)
    write_csv("c6_arch.csv", rows)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
