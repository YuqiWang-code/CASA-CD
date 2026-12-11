"""R0 geometry checks: radius convention, legality, true Log, LR closed form."""
from _util import torch
from core.geometry import (lift, rho, q_form, normalize_checked, GeometryError,
                           log_map, spatial, distance, lr_closed, lr_explicit)

torch.manual_seed(0)
res = []

def rec(name, val, ok):
    res.append((name, float(val), bool(ok)))

z = torch.randn(8, 64) * 2
X = lift(z)
t = X[0]
rec('rho vs acosh(t)', (rho(X) - torch.acosh(t)).abs().max(), (rho(X) - torch.acosh(t)).abs().max() < 1e-12)
rec('rho vs atanh(|z|/t)', (rho(X) - torch.atanh((spatial(X).norm(dim=0) / t).clamp(max=1 - 1e-15))).abs().max(),
    (rho(X) - torch.atanh((spatial(X).norm(dim=0) / t).clamp(max=1 - 1e-15))).abs().max() < 1e-12)
Y, diag = normalize_checked(X * 0.7)
rec('normalise residual', (q_form(Y) - 1).abs().max(), (q_form(Y) - 1).abs().max() < 1e-12)
rec('normalise diag finite', float('nan') if diag['illegal'] else 0.0, not diag['illegal'])
try:
    bad = torch.cat([torch.full((1, 1), 0.3), torch.full((8, 1), 1.0)], 0)  # q<0, t>0
    normalize_checked(bad, 'bad')
    rec('illegal raises', 0.0, False)
except GeometryError:
    rec('illegal raises', 0.0, True)
v = log_map(torch.zeros_like(X[:, :1]), X)
rec('true Log norm == rho', (v.norm(dim=0) - rho(X)).abs().max(), (v.norm(dim=0) - rho(X)).abs().max() < 1e-12)
rec('spatial != Log', ((spatial(X) - v).abs().max() > 1e-3).float(), True)

# LR: A, B positive combinations of future points (as conv(a,X) with a>0), mu unit
P = lift(torch.randn(8, 32, 6))
w = torch.rand(6, 32)
A = torch.einsum('dnk,kn->dn', P, w)
B = torch.einsum('dnk,kn->dn', P, torch.rand(6, 32))
mu = lift(torch.randn(8, 32))
Yc, _ = lr_closed(A, B, mu)
Ye, _ = lr_explicit(A, B, mu)
rec('LR closed vs explicit (fp64)', (Yc - Ye).abs().max(), (Yc - Ye).abs().max() < 1e-10)
rec('LR output q residual', (q_form(Yc) - 1).abs().max(), (q_form(Yc) - 1).abs().max() < 1e-10)
rec('LR output t>0', (Yc[0] <= 0).sum().float(), (Yc[0] > 0).all())

torch.set_default_dtype(torch.float32)
A32, B32, mu32 = A.float(), B.float(), mu.float()
Yc, _ = lr_closed(A32, B32, mu32)
Ye, _ = lr_explicit(A32, B32, mu32)
d32 = (Yc - Ye).abs().max()
rec('LR closed vs explicit (fp32)', d32, d32 < 2e-4)
torch.set_default_dtype(torch.float64)

d0 = distance(X, X)
rec('distance self ~ 0', d0.max(), d0.max() < 1e-9)

print('=== verify_geometry ===')
ok = True
for n, v, g in res:
    ok &= g
    print(f'{n:34s} {v:.3e}  {"OK" if g else "FAIL"}')
print('RESULT:', 'PASS' if ok else 'FAIL')
