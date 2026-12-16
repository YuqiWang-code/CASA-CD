"""S5: Appendix B independent transport experiment (verbatim reproduction).

Reproduces the script of the v8 design doc (lines 650-693) and writes one row
per (dtype, rho, lambda) with the printed quantities.
"""
import argparse
import csv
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
        rows.append(dict(
            dtype=str(dtype).replace("torch.", ""), rho=rho, lam=s,
            h_vs_ho_pct=rel(via), h_vs_e_pct=rel(e),
            fold_energy_err=float((u - y).abs().max()),
            ortho_residual=float(j(p, x).abs().max()),
            norm_err=float((energy(x) - energy(r)).abs().max()),
        ))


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
    with open(args.out / "S5_appendix_b.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"S5 rows={len(rows)}")
    for r in rows:
        print(r)
    for dt in ("float64", "float32"):
        sub = [r for r in rows if r["dtype"] == dt]
        print(dt, "max fold", max(r["fold_energy_err"] for r in sub),
              "max ortho", max(r["ortho_residual"] for r in sub),
              "max norm", max(r["norm_err"] for r in sub))


if __name__ == "__main__":
    main()
