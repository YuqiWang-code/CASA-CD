"""Numerical checks required by the acceptance list (A-J)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)

from core.geometry import lift, normalize_checked, distance, b_mu_apply, b_mu_inv_apply, R
from core.ops import (fold_coeffs, plain_coeffs_from_folded, folded_kernels_from_plain,
                      operator_folded, operator_expanded, LCOperator, conv3x3_shared, shifted)

torch.manual_seed(0)
g = torch.Generator().manual_seed(1)
d = 6
H = W = 10


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (" | " + detail if detail else ""))
    return cond


def main():
    ok = True
    # --- geometry ---
    z = torch.randn(d, H, W, generator=g, dtype=torch.float64)
    X = lift(z)
    Y = lift(torch.randn(d, H, W, generator=g, dtype=torch.float64) * 0.7)
    mu = X
    V = torch.randn(d + 1, H, W, generator=g, dtype=torch.float64)
    qb = (b_mu_apply(V, mu)[0] ** 2 - (b_mu_apply(V, mu)[1:] ** 2).sum(0))
    qv = V[0] ** 2 - (V[1:] ** 2).sum(0)
    ok &= check("isometry q(BV)=q(V)", torch.allclose(qb, qv, atol=1e-12), f"{float((qb - qv).abs().max()):.1e}")
    Bmu = b_mu_apply(mu, mu)
    ok &= check("B_mu mu = O", torch.allclose(Bmu, torch.cat([torch.ones_like(Bmu[:1]), torch.zeros_like(Bmu[1:])], 0), atol=1e-12))
    inv_ok = torch.allclose(b_mu_inv_apply(b_mu_apply(V, mu), mu), V, atol=1e-12)
    ok &= check("B^-1 B = I", inv_ok)
    d1 = distance(X, Y); d2 = distance(b_mu_apply(X, mu), b_mu_apply(Y, mu))
    ok &= check("distance preserved", torch.allclose(d1, d2, atol=1e-12), f"{float((d1 - d2).abs().max()):.1e}")

    # --- fold equivalence ---
    c0 = torch.full((3, 3), 0.02, dtype=torch.float64); c0[2, 2] = 0.30
    h0 = torch.tensor([0.05, 0.03], dtype=torch.float64); v0 = torch.tensor([0.04, 0.02], dtype=torch.float64)
    i0 = torch.tensor(0.30, dtype=torch.float64)
    a, b = fold_coeffs(c0, h0, v0, i0)
    Ye, _ = operator_expanded(X, c0, h0, v0, i0, local=False)
    Yf, _ = operator_folded(X, a, b, local=False)
    ok &= check("expanded==folded (global)", torch.allclose(Ye, Yf, atol=1e-12), f"{float((Ye - Yf).abs().max()):.1e}")
    Yel, _ = operator_expanded(X, c0, h0, v0, i0, local=True)
    Yfl, _ = operator_folded(X, a, b, local=True)
    ok &= check("expanded==folded (local ref)", torch.allclose(Yel, Yfl, atol=1e-12), f"{float((Yel - Yfl).abs().max()):.1e}")

    # --- init equivalence ---
    for kind_multi, kind_plain, label in [
        ('h_rep_lc', 'h_plain_lc', 'H-Rep-LC vs H-Plain-LC'),
        ('h_rep_common', 'h_common', 'H-Rep-Common vs H-Plain-Common'),
        ('e_rep', 'e_plain', 'E-Rep vs E-Plain')]:
        m = LCOperator(d, kind_multi).double(); p = LCOperator(d, kind_plain).double()
        xm = m(X); xp = p(X)
        ok &= check(f"init matched {label}", torch.allclose(xm, xp, atol=1e-12), f"{float((xm - xp).abs().max()):.1e}")
    for kind_multi, kind_plain in [('h_rep_lr', 'h_plain_lr')]:
        pass
    # --- plain kernel reconstruction ---
    ua, ub = plain_coeffs_from_folded(a, b)
    a2, b2 = folded_kernels_from_plain(ua, ub)
    ok &= check("plain->fold exact", torch.allclose(a, a2, atol=1e-12) and torch.allclose(b, b2, atol=1e-12),
                f"a {float((a - a2).abs().max()):.1e} b {float((b - b2).abs().max()):.1e}")

    # --- gradient check (autograd vs FD) for the plain LC operator ---
    ua0 = plain_coeffs_from_folded(a, b)[0]
    ub0 = plain_coeffs_from_folded(a, b)[1]
    def loss_fn(p1, p2):
        aa, bb = folded_kernels_from_plain(p1, p2)
        y, _ = operator_folded(X, aa, bb, local=False)
        return (y[1:] ** 2).sum()
    p1 = ua0.clone().requires_grad_(True); p2 = ub0.clone().requires_grad_(True)
    an = torch.autograd.grad(loss_fn(p1, p2), [p1, p2])
    eps = 1e-6
    def fd(param, idx, which):
        e = torch.zeros_like(param); e[idx] = eps
        if which == 0:
            g = (loss_fn(param + e, ub0) - loss_fn(param - e, ub0)) / (2 * eps)
        else:
            g = (loss_fn(ua0, param + e) - loss_fn(ua0, param - e)) / (2 * eps)
        return g
    errs = []
    for idx in [(1, 1), (0, 0), (1, 2)]:
        errs.append(abs(float(an[0][idx] - fd(ua0, idx, 0))))
        errs.append(abs(float(an[1][idx] - fd(ub0, idx, 1))))
    rel = max(errs) / (max(float(an[0].abs().max()), float(an[1].abs().max())) + 1e-12)
    ok &= check("autograd vs FD (plain LC)", rel < 1e-4, f"rel {rel:.1e}")

    # --- batch accumulation ---
    model = torch.nn.Sequential(torch.nn.Conv2d(d, d, 1), torch.nn.ReLU(), torch.nn.Conv2d(d, d, 1)).double()
    xs = [torch.randn(d, H, W, generator=g, dtype=torch.float64) for _ in range(4)]
    ys = [torch.rand(d, H, W, generator=g, dtype=torch.float64) for _ in range(4)]
    def batch_loss():
        b_loss = 0.0
        for x, y in zip(xs, ys):
            b_loss = b_loss + ((model(x) - y) ** 2).mean()
        return b_loss / len(xs)
    gb = torch.autograd.grad(batch_loss(), model.parameters())
    model.zero_grad()
    for x, y in zip(xs, ys):
        l = ((model(x) - y) ** 2).mean() / len(xs)
        l.backward()
    gs = [p.grad for p in model.parameters()]
    ok &= check("batch accumulation consistent", all(torch.allclose(a, b, atol=1e-12) for a, b in zip(gb, gs)))

    # --- legality monitor under random params ---
    m = LCOperator(d, 'h_rep_lc').double()
    with torch.no_grad():
        for _ in range(5):
            x = lift(0.5 * torch.randn(d, H, W, generator=torch.Generator().manual_seed(7)))
            y = m(x)
            y, diag = normalize_checked(y, "y", strict=False)
            assert diag['min_q'] > 0, diag
    ok &= check("legality monitor positive margin", diag['min_margin'] > 0, f"margin {diag['min_margin']:.3e}")

    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
