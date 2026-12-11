"""G3: overlapping 4-support group kernels -> mass-preserving 9-coef fold (static check).

Branches per group (support inside a 3x3 window):
  J1 : center only
  J3 : full 3x3
  Jh : 1x3 horizontal row
  Jv : 3x1 vertical column
Composed kernel = w1*J1 + w3*J3 + wh*Jh + wv*Jv, then normalised to sum 1 (non-negative
measure -> non-negative kernel).  Fold check: branch path output == single 9-coef path
(FP64 exact up to rounding; FP32 error reported).  Also: legality (q>0 after aggregation),
normalisation, and deploy MAC count.
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
RES.mkdir(exist_ok=True)
torch.set_default_dtype(torch.float64)


def branch_supports():
    d, w = 3, 3
    J1 = torch.zeros(d, w); J1[1, 1] = 1.0
    J3 = torch.ones(d, w) / 9.0
    Jh = torch.zeros(d, w); Jh[1, :] = 1 / 3
    Jv = torch.zeros(d, w); Jv[:, 1] = 1 / 3
    return torch.stack([J1, J3, Jh, Jv])  # (4,3,3), each sums to 1


def rand_weights(gen, groups):
    w = torch.rand((groups, 4), generator=gen) + 0.05
    return w / w.sum(dim=1, keepdim=True)


def build_kernels(weights, supports):
    return torch.einsum('gb,buv->guv', weights, supports)


def aggregate(x, kernels, pad=True):
    """x: (B,G,D,H,W) -> y: (B,G,D,H,W) using per-(g,d) 3x3 kernel."""
    B, Gg, D, H, W = x.shape
    k = kernels[:, None].expand(Gg, D, 3, 3).reshape(Gg * D, 1, 3, 3)
    y = F.conv2d(F.pad(x.reshape(B, Gg * D, H, W), (1, 1, 1, 1), mode='replicate') if pad
                 else x.reshape(B, Gg * D, H, W), k, groups=Gg * D)
    return y.reshape(B, Gg, D, H, W)


def fold_branches(x, weights, supports):
    outs = []
    for b in range(4):
        kb = (weights[:, b].reshape(-1, 1, 1) * supports[b][None]).expand(-1, 3, 3)
        outs.append(aggregate(x, kb))
    return sum(outs)


def main():
    gen = torch.Generator().manual_seed(2333)
    Gg, D, H, W, B = 8, 8, 8, 8, 2
    x = torch.randn((B, Gg, D, H, W), generator=gen) * 0.5
    x = torch.nn.functional.normalize(x, dim=2)  # channel-wise unit norm, like S4 features
    supports = branch_supports()
    weights = rand_weights(gen, Gg)

    kernels = build_kernels(weights, supports)
    y_branch = fold_branches(x, weights, supports)
    y_fold = aggregate(x, kernels)
    e64 = float((y_branch - y_fold).abs().max())
    rel64 = float((y_branch - y_fold).norm() / y_fold.norm())

    # FP32
    x32 = x.float(); k32 = kernels.float()
    yb32 = None
    outs = []
    for b in range(4):
        kb = (weights[:, b].float().reshape(-1, 1, 1) * supports[b].float()[None]).expand(-1, 3, 3)
        outs.append(aggregate(x32, kb))
    yb32 = sum(outs)
    yf32 = aggregate(x32, k32)
    e32 = float((yb32 - yf32).abs().max())
    rel32 = float(((yb32 - yf32).norm() / yf32.norm()))

    # normalisation / mass
    ksum = kernels.sum(dim=(1, 2))
    mass_err = float((ksum - 1).abs().max())
    nonneg = bool((kernels >= 0).all())

    # legality after aggregation (weighted sum of future timelike points must be timelike)
    t = (1 + (x ** 2).sum(2)).sqrt()
    X = torch.cat([t[:, :, None], x], dim=2)
    q = X[:, :, 0] ** 2 - (X[:, :, 1:] ** 2).sum(2)
    Wt = aggregate(x, kernels)  # weighted spatial sum
    tt = aggregate(t[:, :, None], kernels)[:, :, 0]
    qy = tt ** 2 - (Wt ** 2).sum(2)
    qmin = float(qy.min())

    # deploy MAC: fold = 9 coefs/site/group; train = 1+9+3+3 = 16
    mac_fold = 9 * Gg
    mac_train = 16 * Gg

    rows = [dict(exp='branch==fold FP64', value=e64, extra=rel64),
            dict(exp='branch==fold FP32', value=e32, extra=rel32),
            dict(exp='kernel mass err', value=mass_err, extra=0.0),
            dict(exp='min q after agg', value=qmin, extra=0.0),
            dict(exp='deploy MAC/site', value=mac_fold, extra=mac_train)]
    with open(RES / 'g3_fold.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    txt = ('G3 fold check (static, no training)\n'
           f'  branch==fold FP64       : max|d| {e64:.3e}  rel {rel64:.3e}\n'
           f'  branch==fold FP32       : max|d| {e32:.3e}  rel {rel32:.3e}\n'
           f'  kernel mass err         : {mass_err:.3e}\n'
           f'  kernels non-negative    : {nonneg}\n'
           f'  min q after aggregation : {qmin:.3e}\n'
           f'  MAC/site deploy         : {mac_fold}  (train {mac_train}, ratio {mac_train/mac_fold:.2f}x)\n')
    (RES / 'g3_summary.txt').write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
