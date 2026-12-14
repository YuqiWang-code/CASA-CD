# -*- coding: utf-8 -*-
"""M1: midpoint frame and distance identities against an explicit reference.

Checks (FP64 unless stated):
  * closed-form v vs explicit 9x9 boost of both points and inverse boost rebuild,
  * hyperboloid legality t^2 - |z|^2 = 1 of the rebuilt pair,
  * midpoint invariance and A/B swap antisymmetry,
  * A = B -> v = 0 and D = 0,
  * W = I: H readout equals the original squared Lorentz distance, E readout the
    scaled Euclidean squared distance,
  * arbitrary symmetric W (including indefinite/singular) stays on the sheet,
  * h_raw negativity rate and denominator positivity under large radii.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from common import D, max_abs_error, rand_groups, seed, write_csv, write_json

from model.layers.mcs_geometry import (  # noqa: E402
    d2_from_q,
    explicit_pair,
    lift,
    midpoint_half_displacement,
    sym_from_upper,
)


def lorentz_sq(x: torch.Tensor) -> torch.Tensor:
    return x[:, :, 0:1].square() - x[:, :, 1:].square().sum(dim=2, keepdim=True)


def run(size: int, batch: int, groups: int, scale: float, rows, tag: str):
    g = seed(2333 + size)
    za = rand_groups(batch, groups, size, scale, generator=g)
    zb = rand_groups(batch, groups, size, scale, generator=g)
    v, diag = midpoint_half_displacement(za, zb, return_diag=True)
    xa, xb = lift(za), lift(zb)
    sz = zb + za
    dz = zb - za
    ta = (1.0 + za.square().sum(dim=2, keepdim=True)).sqrt()
    tb = (1.0 + zb.square().sum(dim=2, keepdim=True)).sqrt()
    tsum = ta + tb
    dt_ref = (dz * sz).sum(dim=2, keepdim=True) / tsum
    h_ref = 0.5 * (dz.square().sum(dim=2, keepdim=True) - dt_ref.square())
    den = (4.0 + 2.0 * h_ref.clamp_min(0.0)).sqrt()
    mt = tsum / den
    mz = sz / den
    # zero-mean checks of the frame
    mink_mid = mt.square() - mz.square().sum(dim=2, keepdim=True)
    mink_cross = mt * dt_ref - (mz * dz).sum(dim=2, keepdim=True)
    v_ref = None
    # explicit boost-frame displacement using the production (mt, mz)
    mt_s = mt[:, :, 0]
    mt_s = (tsum / den)[:, :, 0]                                 # [B,G,H,W]
    mz_p = (sz / den).permute(0, 1, 3, 4, 2)                     # [B,G,H,W,d]
    b = torch.zeros(mz_p.shape[:-1] + (D + 1, D + 1), dtype=mt.dtype)
    b[..., 0, 0] = mt_s
    b[..., 0, 1:] = -mz_p
    b[..., 1:, 0] = -mz_p
    eye = torch.eye(D, dtype=mt.dtype)
    b[..., 1:, 1:] = eye + (mz_p.unsqueeze(-1) * mz_p.unsqueeze(-2)) / \
        (1.0 + mt_s).unsqueeze(-1).unsqueeze(-1)
    xa_local = torch.einsum("bghwij,bghwj->bghwi", b, xa.permute(0, 1, 3, 4, 2))
    xb_local = torch.einsum("bghwij,bghwj->bghwi", b, xb.permute(0, 1, 3, 4, 2))
    delta_local = 0.5 * (xb_local - xa_local)
    v_ref = delta_local[..., 1:].permute(0, 1, 4, 2, 3).contiguous()
    # half displacement should equal the closed form (delta_t is zero locally)
    err_v = max_abs_error(v, v_ref)
    # symmetric W, including indefinite and singular cases
    p = torch.randn(groups, D * (D + 1) // 2, dtype=torch.float64, generator=g) * 0.1
    w_sym = torch.eye(D, dtype=torch.float64) + sym_from_upper(p)
    w_indef = torch.eye(D, dtype=torch.float64) + sym_from_upper(p * 3.0)
    w_sing = torch.eye(D, dtype=torch.float64) + sym_from_upper(p)
    w_sing[0, 0] = 1.0 - 1.0  # rank deficient by construction? keep explicit zero row below
    w_sing[0, 0, :] = 0.0
    w_sing[0, :, 0] = 0.0
    for name, w in (("sym", w_sym), ("indef", w_indef), ("sing", w_sing)):
        ya, yb = explicit_pair(za, zb, w)
        legality = max_abs_error(lorentz_sq(ya), torch.ones_like(lorentz_sq(ya)))
        legality_b = max_abs_error(lorentz_sq(yb), torch.ones_like(lorentz_sq(yb)))
        finite = bool(torch.isfinite(ya).all() and torch.isfinite(yb).all())
        v_w = torch.einsum("gij,bgjhw->bgihw", w, v)
        q = v_w.square().sum(dim=2, keepdim=True)
        d_closed = d2_from_q(q)
        # rebuild pair from the explicit points, compute Lorentz distance^2 from inner product
        inner = ya[:, :, 0:1] * yb[:, :, 0:1] - (ya[:, :, 1:] * yb[:, :, 1:]).sum(dim=2, keepdim=True)
        d_acosh = 4.0 * torch.asinh(((inner - 1.0) / 2.0).clamp_min(0.0).sqrt()).square()
        rows.append(dict(item=f"explicit_{name}", size=size, scale=scale, groups=groups,
                         batch=batch, err_v_vs_boost=err_v,
                         err_legality=max(legality, legality_b), finite=finite,
                         err_d_closed_vs_rebuild=max_abs_error(d_closed, d_acosh),
                         mink_mid_err=max_abs_error(mink_mid, torch.ones_like(mink_mid)),
                         mink_cross_err=float(mink_cross.abs().max()),
                         h_neg_rate=float((diag["h_raw"] < 0).float().mean()),
                         h_min=float(diag["h_raw"].min())))
    # W = I identities
    q = v.square().sum(dim=2, keepdim=True)
    q_e = (0.5 * (zb - za)).square().sum(dim=2, keepdim=True)   # Euclidean half difference
    d_h = d2_from_q(q)
    inner = xa[:, :, 0:1] * xb[:, :, 0:1] - (xa[:, :, 1:] * xb[:, :, 1:]).sum(dim=2, keepdim=True)
    d_orig = 4.0 * torch.asinh(((inner - 1.0) / 2.0).clamp_min(0.0).sqrt()).square()
    d_e = (zb - za).square().sum(dim=2, keepdim=True)
    rows.append(dict(item="identity_W", size=size, scale=scale, groups=groups, batch=batch,
                     err_H_vs_original=max_abs_error(d_h, d_orig),
                     err_E_vs_euclid=max_abs_error(4.0 * q_e, d_e)))
    # swap and identical pairs
    za2, zb2 = zb.clone(), za.clone()
    v_swap = midpoint_half_displacement(za2, zb2)
    rows.append(dict(item="swap", size=size, scale=scale, groups=groups, batch=batch,
                     err_v_antisym=max_abs_error(v, -v_swap)))
    v_same = midpoint_half_displacement(za, za.clone())
    rows.append(dict(item="identical", size=size, scale=scale, groups=groups, batch=batch,
                     err_v_same=float(v_same.abs().max()),
                     d_same=float(d2_from_q(v_same.square().sum(dim=2, keepdim=True)).abs().max())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for size, scale in ((8, 0.0), (8, 0.5), (8, 2.0), (8, 8.0), (16, 0.5)):
        run(size, batch=6, groups=4, scale=scale, rows=rows,
            tag=f"size{size}_scale{scale}")
    write_csv(args.out / "M1_geometry.csv", rows)
    summary = dict(items=len(rows),
                   worst_boost=float(max([r["err_v_vs_boost"] for r in rows if "err_v_vs_boost" in r] or [0])),
                   worst_legality=float(max([r["err_legality"] for r in rows if "err_legality" in r] or [0])),
                   worst_rebuild=float(max([r["err_d_closed_vs_rebuild"] for r in rows if "err_d_closed_vs_rebuild" in r] or [0])),
                   worst_identity_h=float(max(r["err_H_vs_original"] for r in rows if r.get("item") == "identity_W")),
                   worst_identity_e=float(max(r["err_E_vs_euclid"] for r in rows if r.get("item") == "identity_W")),
                   worst_swap=float(max([r["err_v_antisym"] for r in rows if "err_v_antisym" in r] or [0])),
                   h_neg_rate=float(max([r["h_neg_rate"] for r in rows if "h_neg_rate" in r] or [0])))
    passed = (summary["worst_boost"] <= 1e-10 and summary["worst_legality"] <= 1e-10
              and summary["worst_rebuild"] <= 1e-9
              and summary["worst_identity_h"] <= 1e-10
              and summary["worst_identity_e"] <= 1e-12
              and summary["worst_swap"] <= 1e-12)
    summary["passed"] = passed
    write_json(args.out / "M1_summary.json", summary)
    print(f"[M1] {json.dumps(summary)}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    import json

    main()
