"""C5 -- metric topology, monotonicity and change separability (D5 preview)."""
import sys
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[2] / "Code"
sys.path.insert(0, str(CODE))

from _common import check, report, write_csv  # noqa: E402
from model.layers.cth_geometry import (  # noqa: E402
    CTHGeometryLevel,
    apply_spatial_kernel,
    lift_grouped,
    local_update,
    squared_distance_stable,
)


def auc(scores_pos, scores_neg):
    values = torch.cat([scores_pos, scores_neg])
    labels = torch.cat([torch.ones_like(scores_pos), torch.zeros_like(scores_neg)])
    order = values.argsort()
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, values.numel() + 1, dtype=torch.float64)
    positives = labels.sum()
    negatives = labels.numel() - positives
    return float((ranks[labels > 0].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def main():
    torch.manual_seed(0)
    rows, checks = [], []
    G, d, H, W, B = 4, 8, 8, 8, 3
    level = CTHGeometryLevel(groups=G, family="h", spatial="rep").double()
    with torch.no_grad():
        for name, param in level.named_parameters():
            if name != "f":
                param.add_(0.05 * torch.randn_like(param))
    kernel = level.spatial_kernel()
    b, om = level.parts()

    def dist(za, zb):
        X = lift_grouped(za)
        Y = lift_grouped(zb)
        Xa = local_update(X, apply_spatial_kernel(X, kernel), b, om)
        Yb = local_update(Y, apply_spatial_kernel(Y, kernel), b, om)
        return squared_distance_stable(Xa, Yb).squeeze(2)

    za = torch.randn(B, G, d, H, W, dtype=torch.float64) * 0.5
    zb = torch.randn(B, G, d, H, W, dtype=torch.float64) * 0.5
    zc = torch.randn(B, G, d, H, W, dtype=torch.float64) * 0.5
    dab = dist(za, zb).sqrt()
    dbc = dist(zb, zc).sqrt()
    dac = dist(za, zc).sqrt()
    gap = float((dac - dab - dbc).max())
    checks.append(dict(label="triangle inequality (max violation)", value=gap,
                       threshold=1e-6, passed=gap <= 1e-6))

    # distance to itself is zero and grows with the change amplitude
    same = float(dist(za, za).max())
    checks.append(dict(label="d(x,x)=0 at pixel level", value=same, threshold=1e-12,
                       passed=same <= 1e-12))
    direction = torch.randn_like(za)
    direction = direction / direction.norm(dim=2, keepdim=True).clamp_min(1e-9)
    amps = [1e-3, 1e-2, 1e-1, 0.5]
    means = [float(dist(za, za + amp * direction).mean()) for amp in amps]
    ratios = [means[i + 1] / means[i] for i in range(len(means) - 1)]
    checks.append(dict(label="monotone in change amplitude",
                       value=float(min(ratios)), threshold=1.0,
                       passed=all(r > 1.0 for r in ratios)))
    slope = (torch.log(torch.tensor(means[2] / means[0])) /
             torch.log(torch.tensor(amps[2] / amps[0]))).item()
    checks.append(dict(label="quadratic regime slope (2 = local Euclidean)",
                       value=slope, threshold=0.35, passed=abs(slope - 2.0) <= 0.35))

    # weak change vs noise separability on synthetic features
    # controlled amplitude classes: unchanged (2% noise) vs changed (20% shift);
    # random features carry no semantics, so this only verifies the metric does
    # not collapse or saturate in the range the detector relies on.
    d_small = dist(za, za + 0.02 * torch.randn_like(za))
    d_large = dist(za, za + 0.20 * torch.randn_like(za))
    amp_auc = auc(d_large.flatten(), d_small.flatten())
    checks.append(dict(label="amplitude separability AUC (2% vs 20%)", value=amp_auc,
                       threshold=0.99, passed=amp_auc >= 0.99))
    rows.append(dict(metric="amplitude_auc", value=amp_auc))
    rows.append(dict(metric="tri_gap", value=gap))
    rows.append(dict(metric="slope", value=slope))
    for amp, mean in zip(amps, means):
        rows.append(dict(metric=f"d2_amp_{amp}", value=mean))

    ok = report("C5 metric", checks)
    write_csv("c5_metric.csv", rows)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
