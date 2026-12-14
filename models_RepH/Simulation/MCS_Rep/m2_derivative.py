# -*- coding: utf-8 -*-
"""M2: derivatives of the metric readouts with respect to W (FP64).

Items:
  * directional derivative of D_H and D_E against central differences,
  * gradient dD_H/dW against autograd on a random symmetric W,
  * rank-one update: D(I + S0 + eta a a^T), derivative wrt eta via a^T G_S a
    and wrt a via 2 eta G_S a,
  * antisymmetric perturbation at W = I has no first-order effect,
  * gradcheck over the full W parameterisation for both readouts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import D, write_csv, write_json

from model.layers.mcs_geometry import (  # noqa: E402
    d2_from_q,
    full_matrix,
    midpoint_half_displacement,
    sym_from_upper,
)


def apply(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.einsum("gij,bgjhw->bgihw", w, v)


def d_h(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return d2_from_q(apply(w, v).square().sum(dim=2, keepdim=True))


def d_e(w: torch.Tensor, v_e: torch.Tensor) -> torch.Tensor:
    return 4.0 * apply(w, v_e).square().sum(dim=2, keepdim=True)


def rand_psd(groups, generator, scale=0.3):
    a = torch.randn(groups, D, D, dtype=torch.float64, generator=generator) * scale
    return a @ a.transpose(-1, -2) / D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    gen = torch.Generator().manual_seed(7)
    g, b, h = 4, 3, 6
    za = torch.randn(b, g, D, h, h, dtype=torch.float64, generator=gen) * 0.6
    zb = torch.randn(b, g, D, h, h, dtype=torch.float64, generator=gen) * 0.6
    v = midpoint_half_displacement(za, zb)
    v_e = 0.5 * (zb - za)
    w = torch.eye(D, dtype=torch.float64).unsqueeze(0) + rand_psd(g, gen)
    s_sym = rand_psd(g, gen, 0.2)
    s_ant = torch.randn(g, D, D, dtype=torch.float64, generator=gen) * 0.2
    s_ant = 0.5 * (s_ant - s_ant.transpose(-1, -2))

    rows = []

    def directional(fn, s, eps=1e-6):
        return ((fn(w + eps * s) - fn(w - eps * s)) / (2 * eps)).sum()

    # analytic coefficient 8 asinh(r) / (r sqrt(1 + r^2))
    wv = apply(w, v)
    r2 = wv.square().sum(dim=2, keepdim=True)
    r = r2.sqrt()
    coeff = 8.0 * torch.asinh(r) / (r * (1.0 + r2).sqrt()).clamp_min(1e-12)
    sv = apply(s_sym, v)
    anal_h = (coeff * (wv * sv).sum(dim=2, keepdim=True)).sum()
    num_h = directional(lambda x: d_h(x, v), s_sym)
    rows.append(dict(item="dH_direction", analytic=float(anal_h), numeric=float(num_h),
                     rel=float((anal_h - num_h).abs() / anal_h.abs().clamp_min(1e-12))))
    wve = apply(w, v_e)
    anal_e = 8.0 * (wve * apply(s_sym, v_e)).sum()
    num_e = directional(lambda x: d_e(x, v_e), s_sym)
    rows.append(dict(item="dE_direction", analytic=float(anal_e), numeric=float(num_e),
                     rel=float((anal_e - num_e).abs() / anal_e.abs().clamp_min(1e-12))))

    # gradient wrt W vs autograd
    c2 = coeff.squeeze(2).squeeze(2)                      # [B,G,H,W]
    g_h = torch.einsum("bghw,bgihw,bgjhw->gij", c2, wv, v)
    g_e = 8.0 * torch.einsum("bgihw,bgjhw->gij", wve, v_e)
    w_req = w.clone().requires_grad_(True)
    gauto_h = torch.autograd.grad(d_h(w_req, v).sum(), w_req)[0]
    gauto_e = torch.autograd.grad(d_e(w_req, v_e).sum(), w_req)[0]
    rows.append(dict(item="dH_grad_vs_autograd", analytic=float(g_h.sum()),
                     numeric=float(gauto_h.sum()),
                     rel=float((g_h - gauto_h).abs().max() / gauto_h.abs().max().clamp_min(1e-12))))
    rows.append(dict(item="dE_grad_vs_autograd", analytic=float(g_e.sum()),
                     numeric=float(gauto_e.sum()),
                     rel=float((g_e - gauto_e).abs().max() / gauto_e.abs().max().clamp_min(1e-12))))

    # rank-one update derivative
    p = torch.randn(g, D * (D + 1) // 2, dtype=torch.float64, generator=gen) * 0.05
    a = torch.randn(g, D, dtype=torch.float64, generator=gen)
    a = a / a.norm(dim=-1, keepdim=True)
    alpha = torch.full((g,), 0.3, dtype=torch.float64)
    vv = apply(full_matrix(p, a, alpha), v)
    q = vv.square().sum(dim=2, keepdim=True)
    coeff_q = (8.0 * torch.asinh(q.sqrt()) / (q.sqrt() * (1 + q).sqrt()).clamp_min(1e-12))
    grad_w = coeff_q.unsqueeze(2) * vv.unsqueeze(3) * v.unsqueeze(2)      # [B,G,d,d,H,W]
    gs = grad_w.sum(dim=(0, 4, 5))                            # [G,d,d]
    gs_sym = 0.5 * (gs + gs.transpose(-1, -2))
    da_analytic = 2.0 * alpha.view(-1, 1) * (gs_sym @ a.unsqueeze(-1)).squeeze(-1)
    dalpha_analytic = torch.einsum("gij,gi,gj->g", gs_sym, a, a)
    eps = 1e-6
    da_num = []
    for i in range(D):
        ap, am = a.clone(), a.clone()
        ap[:, i] += eps
        am[:, i] -= eps
        da_num.append((d_h(full_matrix(p, ap, alpha), v).sum() -
                       d_h(full_matrix(p, am, alpha), v).sum()) / (2 * eps))
    da_num = torch.stack(da_num)
    num_alpha = (d_h(full_matrix(p, a, alpha + eps), v).sum() -
                 d_h(full_matrix(p, a, alpha - eps), v).sum()) / (2 * eps)
    rows.append(dict(item="rank1_alpha", analytic=float(dalpha_analytic.sum()),
                     numeric=float(num_alpha),
                     rel=float((dalpha_analytic.sum() - num_alpha).abs()
                               / num_alpha.abs().clamp_min(1e-12))))
    da_all = da_analytic.sum(dim=0)   # numeric perturbs every group at once
    rows.append(dict(item="rank1_a", analytic=float(da_all.norm()),
                     numeric=float(da_num.norm()),
                     rel=float((da_all - da_num).norm() / da_num.norm().clamp_min(1e-12))))

    # antisymmetric first order at W = I
    eye = torch.eye(D, dtype=torch.float64).unsqueeze(0).expand(g, D, D)
    eps = 1e-5
    plus = d_h(eye + eps * s_ant, v)
    minus = d_h(eye - eps * s_ant, v)
    zero = d_h(eye, v)
    first = ((plus - minus) / (2 * eps)).abs().max()
    second = ((plus + minus - 2 * zero) / eps ** 2).abs().max()
    rows.append(dict(item="antisym_first_order", analytic=0.0, numeric=float(first),
                     rel=float(first), second_order=float(second)))

    # gradcheck through the full parameterisation
    def func(p_, a_, al_):
        w_ = full_matrix(p_, a_, al_)
        return d_h(w_, v).sum() / 1e3 + d_e(w_, v_e).sum() / 1e3

    ok = torch.autograd.gradcheck(func, (p.clone().requires_grad_(True),
                                         a.clone().requires_grad_(True),
                                         alpha.clone().requires_grad_(True)),
                                  eps=1e-6, atol=1e-6, rtol=1e-4)
    rows.append(dict(item="gradcheck", analytic=float(ok), numeric=float(ok), rel=0.0))

    write_csv(args.out / "M2_derivative.csv", rows)
    failures = [r["item"] for r in rows
                if r["item"] not in ("antisym_first_order",) and r.get("rel", 0.0) > 1e-4]
    summary = dict(items=len(rows), failures=failures,
                   antisym_first=str(rows[-2]["numeric"]),
                   passed=bool(ok) and not failures and rows[-2]["numeric"] <= 1e-6)
    write_json(args.out / "M2_summary.json", summary)
    print(f"[M2] {json.dumps(summary)}")
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
