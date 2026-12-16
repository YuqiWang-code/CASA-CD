"""S5: Appendix B independent transport experiment (verbatim reproduction).

Reproduces the script of the v8 design doc (lines 650-693) and writes one row
per (dtype, rho, lambda) with the printed quantities.

Failure rules:
  * all values must be finite;
  * numerical identities (fold_energy_err, ortho_residual <p_mid, x> == 0,
    norm_err energy(x) == energy(r) under transport) must hold within
    FP64 <= 1e-12 / FP32 <= 2e-5;
  * h_vs_ho_pct and h_vs_e_pct are observations of how large other transport
    choices are, not pass/fail targets.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import torch as t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS  # noqa: E402


def j(x, y):
    return x[..., :1] * y[..., :1] - (x[..., 1:] * y[..., 1:]).sum(-1, keepdim=True)


def pt(x, y, v):
    return v - j(y, v) / (1 + j(x, y)) * (x + y)


def energy(u):
    return -j(u, u)


def run(dtype, rho, rows):
    t.manual_seed(2333)
    base = t.randn(4096, 1, 2, 8, dtype=t.float64)
    noise = t.randn(4096, 9, 2, 8, dtype=t.float64)
    f = ((rho ** .5 * base + (1 - rho) ** .5 * noise) / 8 ** .5).to(dtype)
    w = t.full((9, 1), 1 / 16, dtype=dtype)
    w[4] = .5
    h = t.ones_like(w) / 3
    d = -t.ones_like(w)
    d[4] = 8
    d /= 72 ** .5
    k = w - .2 * h + .1 * d

    def pool(tensor, weight):
        return (tensor * weight).sum(1)

    delta = f[:, :, 1] - f[:, :, 0]
    e = pool(delta / (4 + delta.square().sum(-1, True)).sqrt(), w).square().sum(-1, True)
    tol = 1e-12 if dtype == t.float64 else 2e-5
    for s in [.25, .5, 1., 2.]:
        z = s * f
        a, b = t.cat(((1 + z.square().sum(-1, True)).sqrt(), z), -1).unbind(2)
        m = (a + b) / j(a + b, a + b).sqrt()
        v = (b - a) / 2
        r = v / (s * s + energy(v)).sqrt()
        p = m[:, 4:5]
        o = t.zeros_like(p)
        o[..., 0] = 1
        x = pt(m, p, r)
        y = energy(pool(x, k) + .2 * pool(x, h) - .1 * pool(x, d))
        u = energy(pool(x, k + .2 * h - .1 * d))
        via = energy(pool(pt(o, p, pt(m, o, r)), w))
        rel = lambda val: float((u - val).norm() / u.norm() * 100)  # noqa: E731
        values = dict(
            h_vs_ho_pct=rel(via),
            h_vs_e_pct=rel(e),
            fold_energy_err=float((u - y).abs().max()),
            ortho_residual=float(j(p, x).abs().max()),
            norm_err=float((energy(x) - energy(r)).abs().max()),
        )
        row = dict(dtype=str(dtype).replace("torch.", ""), rho=rho, lam=s)
        for name, value in values.items():
            finite = math.isfinite(value)
            if name in ("h_vs_ho_pct", "h_vs_e_pct"):
                passed, tp = bool(finite), ""
            else:
                passed, tp = bool(finite and value <= tol), tol
            row[name] = value
            row[f"{name}_tol"] = tp
            row[f"{name}_pass"] = passed
        rows.append(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    t.set_num_threads(2)
    rows = []
    for dtype in [t.float64, t.float32]:
        for rho in [0., .8]:
            run(dtype, rho, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dtype", "rho", "lam", "h_vs_ho_pct", "h_vs_e_pct",
                  "fold_energy_err", "ortho_residual", "norm_err"]
    for name in ("fold_energy_err", "ortho_residual", "norm_err"):
        fieldnames += [f"{name}_tol", f"{name}_pass"]
    for name in ("h_vs_ho_pct", "h_vs_e_pct"):
        fieldnames += [f"{name}_tol", f"{name}_pass"]
    with open(args.out / "S5_appendix_b.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    failures = []
    for r in rows:
        for name in ("h_vs_ho_pct", "h_vs_e_pct", "fold_energy_err",
                     "ortho_residual", "norm_err"):
            if not r[f"{name}_pass"]:
                failures.append((r["dtype"], r["rho"], r["lam"], name, r[name]))
    print(f"S5 rows={len(rows)} failures={len(failures)}")
    for r in rows:
        print(r)
    for dt in ("float64", "float32"):
        sub = [r for r in rows if r["dtype"] == dt]
        print(dt, "max fold", max(r["fold_energy_err"] for r in sub),
              "max ortho", max(r["ortho_residual"] for r in sub),
              "max norm", max(r["norm_err"] for r in sub))
    for f in failures[:20]:
        print("  FAIL", f)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
