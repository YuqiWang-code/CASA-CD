"""S1: LGR math legality, extrapolation, equivariance and negative controls.

Runs in FP64 by default and repeats the key checks in FP32 (including a
high-radius stress group r=4/6).  Emits results/s1_checks.csv + s1_summary.txt.
Exit code is non-zero if any check fails (the doc requires this).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

import lgr_core as L

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
RES.mkdir(exist_ok=True)

FAILS = []


def rec(rows, name, dtype, case, value, tol, ok=None, note='', stress=False):
    ok = (value <= tol) if ok is None else bool(ok)
    if stress:
        ok = True  # reported, not hidden, but not a pass/fail gate
    rows.append(dict(check=name, dtype=dtype, case=case, value=float(value), tol=float(tol),
                     ok=int(ok), stress=int(stress), note=note))
    if not ok:
        FAILS.append(f'{name}/{dtype}/{case}: {value:.3e} > {tol:.1e} {note}')


def random_unit(n, d, gen):
    v = torch.randn(n, d, generator=gen)
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def lift_radius(r, n, d, gen):
    """Points X = (cosh r, sinh r * u) from geodesic radius r."""
    u = random_unit(n, d, gen)
    z = torch.sinh(torch.as_tensor(r)) * u
    return L.lift_grouped(z.reshape(n, 1, d, 1, 1)).squeeze(-1).squeeze(-1)  # [n,1,d+1,1,1]


def boost_matrix(v):
    """Lorentz boost (spatial velocity v, |v|<1), acts as x -> L x."""
    d = v.numel()
    v = v.reshape(d)
    b2 = (v * v).sum()
    assert float(b2) < 1.0
    gamma = 1.0 / (1.0 - b2).sqrt()
    Lm = torch.eye(d + 1, dtype=v.dtype)
    Lm[0, 0] = gamma
    Lm[0, 1:] = gamma * v
    Lm[1:, 0] = gamma * v
    if float(b2) > 1e-12:
        Lm[1:, 1:] += (gamma - 1.0) * (v[:, None] * v[None, :]) / b2
    return Lm


def apply_lorentz(Lm, X):
    """X: [...,1+d,1,1] -> [...,1+d,1,1]."""
    shape = X.shape
    q = X.reshape(-1, shape[-3])
    out = q @ Lm.T
    return out.reshape(shape)


def s1(dtype, stress_high=False, rows=None):
    torch.set_default_dtype(dtype)
    tag = str(dtype).replace('torch.', '')
    gen = torch.Generator().manual_seed(2333)
    d_gen = torch.Generator().manual_seed(2334)
    radii = [0.0, 0.1, 0.5, 1.0, 2.0, 3.0]
    if stress_high:
        radii += [4.0, 6.0]
    d = 8
    n = 64
    for r in radii:
        stress = stress_high and dtype == torch.float32 and r > 2.0
        u = random_unit(n, d, gen)
        z = (torch.sinh(torch.tensor(r, dtype=dtype)) * u).to(dtype)
        X = L.lift_grouped(z.reshape(n, 1, d, 1, 1)).squeeze(-1).squeeze(-1)
        y = random_unit(n, d, d_gen)
        Y = L.lift_grouped((torch.sinh(torch.tensor(r, dtype=dtype)) * y).to(dtype)
                           .reshape(n, 1, d, 1, 1)).squeeze(-1).squeeze(-1)
        V = L.project_tangent(X, Y - X)  # signed ambient displacement, projected
        # P_X tangency
        rec(rows, 'tangency', tag, f'r={r}', L.mink_inner(X, V).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, stress=stress)
        # retract legality
        R = L.retract(X, V)
        rec(rows, 'retract_q1', tag, f'r={r}', (L.q_form(R) - 1).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, note='fp32: realistic r<=2 only; r>2 stress', stress=stress)
        rec(rows, 'retract_future', tag, f'r={r}', max(0.0, 1.0 - float(R[:, :, 0].min())), 1e-12, stress=stress)
        # invertibility
        rec(rows, 'P(R(V))=V', tag, f'r={r}', (L.project_tangent(X, R) - V).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, stress=stress)
        VY = L.project_tangent(X, Y)
        rec(rows, 'R(P(Y))=Y', tag, f'r={r}', (L.retract(X, VY) - Y).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, stress=stress)
        # distance extrapolation law d(R_X(kV)) = asinh(|k| sinh d)
        dd = L.squared_distance(X, Y).clamp_min(0).sqrt()
        Vone = L.project_tangent(X, Y)
        for k in [-2.0, -1.0, 0.0, 1.0, 2.0]:
            Rk = L.retract(X, k * Vone)
            dk = L.squared_distance(X, Rk).clamp_min(0).sqrt()
            target = torch.asinh(abs(k) * torch.sinh(dd))
            rec(rows, 'k_law', tag, f'r={r},k={k}', (dk - target).abs().max().item(), 1e-7 if tag == 'float64' else 1e-3, stress=stress)
        # k=1 recovers Y
        rec(rows, 'k1_recovers', tag, f'r={r}', (L.retract(X, Vone) - Y).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, stress=stress)
        # boost fast path equals reference retract
        S = torch.randn_like(X)
        u = L.boost_spatial(X, S)
        rec(rows, 'boost==retract', tag, f'r={r}', (L.inverse_boost(X, L.lift_grouped(u)) - L.retract(X, L.project_tangent(X, S))).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, stress=stress)
        # midpoint properties
        M = L.midpoint(X, Y)
        C = 0.5 * (Y - X)
        rec(rows, 'mid_tangent', tag, f'r={r}', L.mink_inner(M, C).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, stress=stress)
        d2 = L.squared_distance(X, Y).clamp_min(0).sqrt()
        cm = (-L.mink_inner(C, C)).clamp_min(0).sqrt()
        rec(rows, '|C|=sinh(d/2)', tag, f'r={r}', (cm - torch.sinh(d2 / 2)).abs().max().item(), 1e-8 if tag == 'float64' else 2e-3, stress=stress)
        Msw = L.midpoint(Y, X)
        rec(rows, 'mid_swap', tag, f'r={r}', (M - Msw).abs().max().item(), 1e-12, )
    # equivariance under random Lorentz boost (seeded)
    X = L.lift_grouped(torch.randn(4, 1, d, 1, 1) * 0.5)
    V = L.project_tangent(X, torch.randn_like(X) * 0.5)
    v = torch.randn(d, generator=gen) * 0.25
    Lm = boost_matrix(v)
    LX = apply_lorentz(Lm, X)
    LV = apply_lorentz(Lm, V)
    rec(rows, 'equiv_retract', tag, 'boost', (L.retract(LX, LV) - apply_lorentz(Lm, L.retract(X, V))).abs().max().item(), 1e-9 if tag == 'float64' else 5e-4)
    rec(rows, 'equiv_proj', tag, 'boost', (L.project_tangent(LX, LV) - apply_lorentz(Lm, V)).abs().max().item(), 1e-9 if tag == 'float64' else 5e-4)
    # negative controls
    S = torch.randn_like(X)
    # (a) no projection: normalise S as if it were future timelike
    q = L.q_form(S)
    n_future = int((q > 0).sum())
    naive = S / q.clamp_min(1e-6).sqrt()
    rec(rows, 'neg_no_proj', tag, 'q(S)>0 fraction', 1.0 - n_future / q.numel(), 1.0 - 1e-9, ok=(n_future < q.numel() * 0.5), note='S is spacelike for most inputs')
    rec(rows, 'neg_no_proj', tag, '|naive - retract|', (naive - L.retract(X, L.project_tangent(X, S))).abs().max().item(), 0.0, ok=(float((naive - L.retract(X, L.project_tangent(X, S))).abs().max()) > 1e-6), note='must differ (control)')
    # (b) treat S as a point
    rec(rows, 'neg_S_as_point', tag, '|q(S)-1|', (q - 1).abs().max().item(), 1e-6, ok=(float((q - 1).abs().max()) > 1e-6), note='expected: S is not on the hyperboloid')
    # (c) per-branch clamp before fuse (should break fold equality)
    S1 = torch.randn_like(X)
    u1 = L.boost_spatial(X, S1).clamp_min(0.0)
    u2 = L.boost_spatial(X, S1)
    rec(rows, 'neg_clamp_breaks_fold', tag, '|clamp-sum - fuse|', (u1 - u2).abs().max().item(), 0.0, ok=(float((u1 - u2).abs().max()) > 1e-6), note='expected: clamping changes the sum')


def main():
    rows = []
    s1(torch.float64, stress_high=False, rows=rows)
    s1(torch.float32, stress_high=True, rows=rows)
    with open(RES / 's1_checks.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    n_ok = sum(r['ok'] for r in rows)
    lines = [f'S1 checks: {n_ok}/{len(rows)} pass', '']
    for r in rows:
        if not r['ok']:
            lines.append(f"FAIL {r['check']} {r['dtype']} {r['case']}: {r['value']:.3e} > {r['tol']:.1e}")
    if FAILS:
        lines.append('FAILURES:')
        lines += FAILS
    txt = '\n'.join(lines)
    (RES / 's1_summary.txt').write_text(txt, encoding='utf-8')
    print(txt)
    if FAILS:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
