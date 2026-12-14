#!/usr/bin/env python3
"""M3: MIDPOINT ablation on the shipped geometry code.

Compares three ways to read the relative displacement of a pair (x, y) on the
hyperboloid H^n (c = -1), then pushes each through the MCS distance:

  A. shipped code (from_pair + d2_from_q): exact squared Lorentz distance,
  B. textbook: 4 asinh^2(sqrt((<x,y> - 1)/2)),  i.e. acosh(<x,y>)^2,
  C. naive: half Euclidean difference of the spatial parts with no boost.

A and B must agree to machine precision; C is the "drop the midpoint
correction" ablation and is expected to be wrong in norm and direction.
"""
import numpy as np
import torch

from common import HERE, write_csv, write_json

import sys

sys.path.insert(0, str(HERE.parents[1] / "Code"))
from model.layers.mcs_geometry import d2_from_q, midpoint_half_displacement  # noqa: E402


def random_pairs(n, dim, rng):
    zx = rng.standard_normal((n, dim))
    dz = rng.standard_normal((n, dim)) * 0.3
    za = torch.tensor(zx, dtype=torch.float64)
    zb = torch.tensor(zx + dz, dtype=torch.float64)
    return za, zb


def main():
    rng = np.random.default_rng(20261214)
    rows = []
    for dim in (2, 8, 32):
        for n in (64, 256):
            za, zb = random_pairs(n, dim, rng)
            # A: shipped implementation (half displacement v; D = 4 asinh^2(|v|))
            va = za.view(n, 1, dim, 1, 1)
            vb = zb.view(n, 1, dim, 1, 1)
            v, diag = midpoint_half_displacement(va, vb, return_diag=True)
            d_a = d2_from_q((v * v).sum(dim=2)).reshape(n)
            # B: textbook squared Lorentz distance from the inner product
            ta = (1.0 + (za ** 2).sum(1)).sqrt()
            tb = (1.0 + (zb ** 2).sum(1)).sqrt()
            inner = ta * tb - (za * zb).sum(1)
            d_b = 4.0 * torch.asinh(((inner - 1.0) / 2.0).clamp_min(0.0).sqrt()).square()
            # C: naive half difference of spatial parts
            dz = 0.5 * (zb - za)
            d_c = d2_from_q((dz * dz).sum(1))
            rel_ab = ((d_a - d_b).abs() / d_b.clamp_min(1e-12)).max().item()
            rel_ac = ((d_a - d_c).abs() / d_a.clamp_min(1e-12)).max().item()
            rows.append(dict(dim=dim, n=n, ab_rel=rel_ab,
                             ac_rel=rel_ac, naive_max_rel=rel_ac,
                             d_max=d_a.max().item()))
    write_csv(HERE / "results" / "M3_midpoint.csv", rows)
    worst_ab = max(r["ab_rel"] for r in rows)
    naive = float(np.median([r["ac_rel"] for r in rows]))
    ok = worst_ab < 1e-10
    write_json(HERE / "results" / "M3_summary.json",
               dict(items=len(rows), worst_ab_rel=worst_ab, naive_median_rel=naive,
                    passed=bool(ok)))
    print(f"[M3] AB agreement {worst_ab:.3g}, naive median rel {naive:.3g}, passed={ok}")


if __name__ == "__main__":
    main()
