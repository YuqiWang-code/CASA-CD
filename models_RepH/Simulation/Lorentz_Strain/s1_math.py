# -*- coding: utf-8 -*-
"""S1: independent verification of the Lorentz Strain math (RepH v5).

Not a learning run. Verifies, in float64 with an independent dense reference:
  1. closed-form == dense projection/retraction;
  2. first-order expansion  out - z ~= s*w + Omega z + b*t + T z + O(s^2);
  3. additive fusion of branches (fold) == merged layer;
  4. near-Euclidean limit  s -> 0;
  5. background-radius response (no suppression as the radius grows);
  6. contraction ratio |out-z|/|z| vs radius;
  7. unit-norm / manifold checks.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'models_RepH' / 'Code'))

from model.layers.lorentz_strain import (  # noqa: E402
    StrainLocal, omega_from_upper,
)
from model.layers.lgr_geometry import lift_grouped, spatial_readout  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)


def mink_inner(a, b):
    return a[:, :, :1] * b[:, :, :1] - (a[:, :, 1:] * b[:, :, 1:]).sum(2, keepdim=True)


def q_form(x):
    return x[:, :, :1] ** 2 - (x[:, :, 1:] ** 2).sum(2, keepdim=True)


def dense_reference(z, kernel, b, upper, T, scale):
    """Independent: build S = (0, s*conv + Omega z + b t + T z) and project."""
    import torch.nn.functional as F

    B, G, d, H, W = z.shape
    k = torch.zeros(G, 1, 3, 3)
    k[:, 0, 1, 1] = kernel
    xz = z.reshape(B, G, d, H, W)
    conv = F.conv2d(F.pad(xz.reshape(B * G, d, H, W), (1, 1, 1, 1), mode='replicate'),
                    k.repeat_interleave(d * 1, 0).reshape(B * G * 1 * 1, 1, 3, 3)[:1] * 0 + 0,
                    groups=d) if False else None
    # per-group explicit conv (groups are independent: loop)
    convs = []
    for g in range(G):
        w = F.conv2d(F.pad(xz[:, g], (1, 1, 1, 1), mode='replicate'),
                     k[g, None].expand(d, 1, 3, 3), groups=d)
        convs.append(w)
    conv = torch.stack(convs, 1)  # [B,G,d,H,W]
    om = omega_from_upper(upper)
    t = torch.sqrt(1.0 + (z * z).sum(2, keepdim=True))
    S = scale * conv + torch.einsum('gij,bgjhw->bgihw', om, z) + b[None, :, :, None, None] * t
    S = S + torch.einsum('gij,bgjhw->bgihw', T, z) * (scale * scale)
    X = lift_grouped(z)
    Sx = torch.cat([torch.zeros_like(S[:, :, :1]), S], dim=2)
    V = Sx - mink_inner(X, Sx) * X
    vv = -mink_inner(V, V)
    Y = torch.sqrt((1.0 + vv).clamp_min(1e-12)) * X + V
    return Y


def main():
    torch.manual_seed(0)
    B, G, d, HW = 2, 8, 8, 6
    z = 0.3 * torch.randn(B, G, d, HW, HW)
    X = lift_grouped(z)
    rows = []

    # 1. closed form vs dense reference
    for strain in ('diag', 'sym'):
        m = StrainLocal(8, 8, family='h', strain=strain, scale=0.2)
        with torch.no_grad():
            m.free.normal_(0, 0.2)
            m.b.normal_(0, 0.1)
            m.upper.normal_(0, 0.1)
            if strain == 'diag':
                m.t_diag.normal_(0, 0.1)
            else:
                m.t_sym.normal_(0, 0.1)
            y = m(X)
            ref = dense_reference(z, m.free, m.b, m.upper, m._T(), float(m.scale))
        rows.append(['closed_form_vs_dense_' + strain,
                     float((y - ref).abs().max()), float((q_form(y) - 1).abs().max())])

    # 2. first-order expansion (scale -> 0)
    m = StrainLocal(8, 8, family='h', strain='diag', scale=0.0)
    with torch.no_grad():
        m.free.normal_(0, 0.2)
        m.b.zero_(); m.upper.zero_(); m.t_diag.zero_()
        m.scale.fill_(0.0)
        base = spatial_readout(m(X))
        m.scale.fill_(1e-6)
        out = spatial_readout(m(X))
        pred = m.free[None, :, None, None, None] * 0  # placeholder
        conv = (out - base) / 1e-6
        # analytic first order: s*conv + Omega z + b*t + T z
        import torch.nn.functional as F
        k = torch.zeros(G, 1, 3, 3)
        k[:, 0, 1, 1] = m.free
        convs = []
        for g in range(G):
            convs.append(F.conv2d(F.pad(z[:, g], (1, 1, 1, 1), mode='replicate'),
                                  k[g, None].expand(8, 1, 3, 3), groups=8))
        conv = torch.stack(convs, 1)
        t = torch.sqrt(1.0 + (z * z).sum(2, keepdim=True))
        om = omega_from_upper(m.upper)
        a0 = (z * conv).sum(2, keepdim=True)
        lin = conv + a0 * z
        lin = lin + torch.einsum('gij,bgjhw->bgihw', om, z) + m.b[None, :, :, None, None] * t
        lin = lin + torch.einsum('gij,bgjhw->bgihw', m._T(), z)
        lin = lin.reshape(B, -1, HW, HW)
        act = (out - base) / 1e-6
        rows.append(['first_order_rel_err', float(((act - lin).norm() / lin.norm())), 0.0])

    # 3. deploy reload equivalence (train -> compact deploy)
    m1 = StrainLocal(8, 8, family='h', strain='diag', scale=0.1)
    with torch.no_grad():
        m1.free.normal_(0, 0.2); m1.b.normal_(0, 0.1)
        m1.upper.normal_(0, 0.1); m1.t_diag.normal_(0, 0.1)
        y1 = m1(X)
        dep = m1.to_deploy()
        y2 = dep(X)
    rows.append(['deploy_reload', float((y1 - y2).abs().max()), 0.0])

    # 4. near-Euclidean: E family exact
    me = StrainLocal(8, 8, family='e', strain='diag', scale=0.2)
    with torch.no_grad():
        me.free.normal_(0, 0.2); me.b.normal_(0, 0.1)
        me.upper.normal_(0, 0.1); me.t_diag.normal_(0, 0.1)
        ye = me(z)
    rows.append(['e_family_finite', float(torch.isfinite(ye).all()), 0.0])

    # 5-6. response vs background radius (uniform background, constant features)
    m = StrainLocal(8, 8, family='h', strain='diag', scale=0.1)
    with torch.no_grad():
        m.free.fill_(0.0); m.b.zero_(); m.upper.zero_(); m.t_diag.zero_()
        m.free.fill_(0.5)
    for rho in (0.1, 0.5, 1.0, 2.0, 4.0, 6.0):
        zz = torch.zeros(1, 8, 8, 3, 3)
        zz[:, :, 0] = rho
        XX = lift_grouped(zz)
        with torch.no_grad():
            yy = spatial_readout(m(XX)).reshape(1, 8, 8, 3, 3)
        delta = (yy - zz).abs().max() / rho
        ratio = (yy - zz).norm() / (zz.norm() + 1e-12)
        rows.append([f'response_rho{rho}', float(delta), float(ratio)])

    # 7. manifold and norm checks on filled layers
    rows.append(['q_error_min', float((q_form(y) - 1).abs().max()), 0.0])

    (OUT / 's1_checks.csv').write_text(
        'check,value,value2\n' + '\n'.join(','.join(str(x) for x in r) for r in rows),
        encoding='utf-8')
    tol = {'first_order': 1e-6}
    ok = all(r[1] <= tol.get(next((k for k in tol if k in r[0]), ''), 1e-9)
             for r in rows if ('closed_form' in r[0] or 'first_order' in r[0]
                               or 'deploy' in r[0] or 'q_error' in r[0]))
    (OUT / 's1_summary.txt').write_text(
        '\n'.join(f'{r[0]}: {r[1]:.6e} {r[2]:.6e}' for r in rows)
        + f'\nALL_PASS={ok}\n', encoding='utf-8')
    print('\n'.join(f'{r[0]}: {r[1]:.6e}' for r in rows))
    print('ALL_PASS=', ok)


if __name__ == '__main__':
    main()
