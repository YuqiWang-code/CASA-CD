"""C2 -- exact deployment fold of the CTH metric level and the full network."""
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2] / "Code"
sys.path.insert(0, str(CODE))

from _common import check, random_features, report, write_csv  # noqa: E402
from model.casa_net import CASANet  # noqa: E402
from model.layers.cth_rep import CTHDeployLevel, CTHMetricLevel, LEVELS  # noqa: E402


def perturb(module, seed, scale=0.08):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if name == "f" or not param.requires_grad:
                continue
            param.add_(scale * torch.randn(param.shape, generator=generator))
        for name, tensor in module.named_buffers():
            if name == "scale":
                continue


def run_level(groups, channels, height, width, family, spatial, seed):
    level = CTHMetricLevel(channels, groups, family, spatial, scale=0.7)
    perturb(level, seed)
    level.eval()
    a = random_features(groups, 8, height, width, batch=2, scale=0.6, seed=seed)
    b = random_features(groups, 8, height, width, batch=2, scale=0.6, seed=seed + 1)
    a = a.reshape(a.shape[0], channels, height, width)
    b = b.reshape(b.shape[0], channels, height, width)
    with torch.no_grad():
        delta, d2 = level(a, b)
        folded = level.folded()
        deploy = CTHDeployLevel(folded, channels, groups, family, level.spatial_kind).eval()
        delta_f, d2_f = deploy(a, b)
    return dict(
        family=family, spatial=spatial, groups=groups, height=height, seed=seed,
        delta_abs=float((delta - delta_f).abs().max()),
        delta_rel=float((delta - delta_f).abs().max() / delta.abs().max().clamp_min(1e-12)),
        d2_abs=float((d2 - d2_f).abs().max()),
        d2_rel=float((d2 - d2_f).abs().max() / d2.abs().max().clamp_min(1e-12)),
        evidence_norm=float(level.evidence.weight.norm()),
        scale=float(level.scale),
    )


def run_network(arm, seed):
    config = dict(module="none", reph_arm="legacy", cth_arm=arm,
                  tar_variant="reparam", decoder_variant="reparam",
                  reparam_mode="reparam")
    torch.manual_seed(seed)
    model = CASANet(cth_scales={"1": 0.5, "2": 0.3}, **config).eval()
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for level in model.cth.levels.values():
            level.evidence.weight.normal_(std=0.2, generator=generator)
            for name, param in level.geo.named_parameters():
                if name == "f":
                    continue
                param.add_(0.05 * torch.randn(param.shape, generator=generator))
    image = torch.rand(2, 6, 256, 256, generator=torch.Generator().manual_seed(seed))
    deploy = CASANet(cth_scales={"1": 0.5, "2": 0.3}, **config)
    deploy.load_state_dict(model.state_dict())
    deploy.switch_to_deploy().eval()
    with torch.no_grad():
        logits = model.forward_logits(image[:, :3], image[:, 3:])
        logits_f = deploy.forward_logits(image[:, :3], image[:, 3:])
        probs = model(image[:, :3], image[:, 3:])
        probs_f = deploy(image[:, :3], image[:, 3:])
    return dict(
        arm=arm, seed=seed,
        logit_abs=max(float((x - y).abs().max()) for x, y in zip(logits, logits_f)),
        prob_abs=max(float((x - y).abs().max()) for x, y in zip(probs, probs_f)),
        binary=int(sum(int(((x > 0.5) != (y > 0.5)).sum()) for x, y in zip(probs, probs_f))),
    )


def main():
    rows, checks = [], []
    for family in ("e", "h"):
        for spatial in ("fixed", "plain", "rep"):
            for seed in range(3):
                row = run_level(4, 32, 32, 32, family, spatial, seed)
                rows.append(row)
                checks.append(dict(label=f"level delta {family}/{spatial}/{seed}",
                                   value=row["delta_abs"], threshold=2e-5,
                                   passed=row["delta_abs"] <= 2e-5))
    for arm in ("e-metric-fixed", "h-metric-fixed", "e-metric-plain",
                "h-metric-plain", "e-metric-rep", "h-metric-rep"):
        for seed in (0, 1):
            row = run_network(arm, seed)
            rows.append(dict(kind="network", **row))
            checks.append(dict(label=f"network fold {arm}/{seed}",
                               value=row["prob_abs"], threshold=2e-4,
                               passed=row["prob_abs"] <= 2e-4))
            checks.append(dict(label=f"network binary {arm}/{seed}",
                               value=row["binary"], threshold=0,
                               passed=row["binary"] == 0))

    worst = max(r["delta_abs"] for r in rows if "delta_abs" in r)
    checks.append(dict(label="worst level fold", value=worst, threshold=2e-5,
                       passed=worst <= 2e-5))
    ok = report("C2 fold", checks)
    write_csv("c2_fold.csv", rows)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
