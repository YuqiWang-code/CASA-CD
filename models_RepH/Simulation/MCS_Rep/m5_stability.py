# -*- coding: utf-8 -*-
"""M5: numerical envelope of the MCS readout and of the folded deploy path.

Sweeps feature radius (0.5, 2, 5, 8), perturbation amplitude (0, 1e-3, 0.1, 1),
family (e/h), parameterisation (plain/rep), dtype (fp32/fp64):
  * must stay finite for every configuration,
  * the folded deploy path must match the training path,
  * the Taylor branch at small q must match 4 asinh^2(sqrt(q)),
  * q below the clamp must not produce a negative squared distance.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common import write_csv, write_json

from model.layers.mcs_geometry import D, d2_from_q  # noqa: E402
from model.layers.mcs_rep import MCSMetricLevel  # noqa: E402

B, H, W = 2, 6, 6
G = 8
CHANNELS = G * D


def make_level(family, mode, scale, dtype, seed=3):
    level = MCSMetricLevel(CHANNELS, G, family, mode,
                           "hyperbolic" if family == "h" else "quadratic", scale=scale)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        if level.upper is not None:
            level.upper.normal_(0.0, 0.1, generator=gen)
        if level.a is not None:
            a = torch.randn(level.a.shape, generator=gen)
            level.a.copy_(a / a.norm(dim=1, keepdim=True))
            level.alpha.normal_(0.0, 0.2, generator=gen)
        level.evidence.weight.normal_(0.0, 0.3, generator=gen)
    return level.to(dtype).eval()


def run_pair(level, radius, amp, dtype, seed=7):
    gen = torch.Generator().manual_seed(seed)
    fa = torch.randn(B, CHANNELS, H, W, dtype=dtype, generator=gen) * radius
    noise = torch.randn(B, CHANNELS, H, W, dtype=dtype, generator=gen)
    fb = fa + amp * noise * radius
    with torch.no_grad():
        delta, diag = level(fa, fb, return_diag=True)
        deploy = level.deploy_level().to(dtype)
        delta_d = deploy(fa, fb)
    return delta, diag["q"], delta_d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for radius in (0.5, 2.0, 5.0, 8.0):
        for amp in (0.0, 1e-3, 0.1, 1.0):
            for family in ("e", "h"):
                for mode in ("plain", "rep"):
                    for dtype, tag in ((torch.float32, "fp32"), (torch.float64, "fp64")):
                        level = make_level(family, mode, scale=1.0, dtype=dtype)
                        delta, q, delta_d = run_pair(level, radius, amp, dtype)
                        fold = float((delta - delta_d).abs().max())
                        denom = max(float(delta.abs().max()), 1e-12)
                        rows.append(dict(radius=radius, amp=amp, family=family, mode=mode,
                                         dtype=tag, q_min=float(q.min()), q_max=float(q.max()),
                                         h_min=0.0, finite=int(bool(torch.isfinite(delta).all())),
                                         fold_abs=fold, fold_rel=fold / denom))
    # Taylor branch
    q = torch.logspace(-12, 0, 61, dtype=torch.float64)
    got = d2_from_q(q)
    ref = 4.0 * torch.asinh(torch.sqrt(q)).square()
    rel = ((got - ref).abs() / ref.clamp_min(1e-300)).max()
    small = q[q < 1e-4]
    small_rel = ((d2_from_q(small) - 4.0 * torch.asinh(torch.sqrt(small)).square()).abs()
                 / (4.0 * small)).max()
    neg = d2_from_q(torch.tensor([-1e-12, -1.0], dtype=torch.float64))
    rows.append(dict(radius=float("nan"), amp=float("nan"), family="taylor", mode="q",
                     dtype="fp64", q_min=float(q.min()), q_max=1.0, h_min=0.0,
                     finite=1, fold_abs=float(rel), fold_rel=float(small_rel)))
    summary = dict(
        rows=len(rows),
        nonfinite=sum(1 for r in rows if not r["finite"]),
        max_fold_fp32=max(r["fold_rel"] for r in rows if r["dtype"] == "fp32"),
        max_fold_fp64=max(r["fold_rel"] for r in rows if r["dtype"] == "fp64"),
        taylor_rel=float(rel), taylor_small_rel=float(small_rel),
        negative_q_out=neg.tolist(),
        passed=bool(all(r["finite"] for r in rows)
                    and max(r["fold_rel"] for r in rows if r["dtype"] == "fp32") <= 2e-5
                    and float(rel) <= 1e-6
                    and float(small_rel) <= 1e-9
                    and all(v == 0.0 for v in neg.tolist())),
    )
    write_csv(args.out / "M5_stability.csv", rows)
    write_json(args.out / "M5_summary.json", summary)
    print(f"[M5] rows={len(rows)} max_fold_fp32={summary['max_fold_fp32']:.3e} "
          f"taylor_rel={summary['taylor_rel']:.3e} small={summary['taylor_small_rel']:.3e} "
          f"passed={summary['passed']}")
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
