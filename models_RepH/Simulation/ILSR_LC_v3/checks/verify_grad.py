"""R0 gradient checks on the actual detector loss (autograd vs central differences)."""
from _util import torch
import torch.nn.functional as F
from core.probe import Detector

torch.manual_seed(0)
X = torch.randn(4, 8, 8, 8)
Y = (torch.rand(4, 1, 8, 8) > 0.6).to(X.dtype)


def loss_of(det, X, Y):
    logits = det(X)
    bce = F.binary_cross_entropy_with_logits(logits, Y)
    p = torch.sigmoid(logits)
    inter = (p * Y).sum()
    dice = 1.0 - (2 * inter + 1e-8) / (p.sum() + Y.sum() + 1e-8)
    return bce + dice


def fd_dir(det, X, Y, eps):
    """Central difference in the direction of a fresh random unit vector."""
    g = {}
    for name, p in det.named_parameters():
        g[name] = torch.randn_like(p)
        g[name] = g[name] / g[name].norm()
    def L(shift):
        with torch.no_grad():
            orig = {n: p.detach().clone() for n, p in det.named_parameters()}
            for n, p in det.named_parameters():
                p.copy_(orig[n] + shift * g[n])
            val = float(loss_of(det, X, Y))
            for n, p in det.named_parameters():
                p.copy_(orig[n])
        return val
    num = (L(eps) - L(-eps)) / (2 * eps)
    det.zero_grad()
    loss = loss_of(det, X, Y)
    loss.backward()
    ana = sum((p.grad * g[n]).sum() for n, p in det.named_parameters() if p.grad is not None)
    return abs(float(ana) - num) / max(abs(num), 1e-30), abs(float(ana) - num)


print('=== verify_grad ===')
ok = True
for arm in ['pixel', 'e_shared_rep', 'h_lc_plain', 'h_lr_rep']:
    det = Detector(arm, in_ch=8, dim=8, groups=4, head_width=8, seed=11)
    det.eval()
    for eps in (1e-6, 1e-5):
        rel, ab = fd_dir(det, X, Y, eps)
        good = rel < 1e-6 or ab < 1e-8
        ok &= good
        print(f'{arm:14s} eps={eps:.0e} directional FD rel={rel:.2e} abs={ab:.2e}  {"OK" if good else "FAIL"}')

# input gradient via FD on one pixel entry
det = Detector('h_lr_rep', in_ch=8, dim=8, groups=4, head_width=8, seed=12)
det.eval()
X2 = X.clone()
loss = loss_of(det, X2, Y); det.zero_grad(); loss.backward()
g_in = X2.grad.clone() if X2.grad is not None else None
with torch.no_grad():
    with torch.enable_grad():
        pass
Xp = X2.clone().detach().requires_grad_(True)
lp = loss_of(det, Xp, Y); lp.backward()
gal = Xp.grad.clone()
idx = (0, 0, 0, 0); d = torch.zeros_like(X2); d[idx] = 1.0
eps = 1e-5
Xa = (X2 + eps * d).detach(); Xb = (X2 - eps * d).detach()
with torch.no_grad():
    num = (float(loss_of(det, Xa, Y)) - float(loss_of(det, Xb, Y))) / (2 * eps)
rel_in = abs(num - float(gal[idx])) / max(abs(num), 1e-30)
good_in = (rel_in < 1e-6) or (abs(num - float(gal[idx])) < 1e-8)
ok &= good_in
print(f'input FD rel={rel_in:.2e} abs={abs(num-float(gal[idx])):.2e}  {"OK" if good_in else "FAIL"}')

# batch accumulation with the real detector loss
det = Detector('e_shared_rep', in_ch=8, dim=8, groups=4, head_width=8, seed=13)
det.eval()
def bce_only(d, X_, Y_):
    return torch.nn.functional.binary_cross_entropy_with_logits(d(X_), Y_)
l_full = bce_only(det, X, Y)
det.zero_grad(); l_full.backward()
g_full = det.stem.weight.grad.clone()
det.zero_grad()
l_half = 0.5 * (bce_only(det, X[:2], Y[:2]) + bce_only(det, X[2:], Y[2:]))
l_half.backward()
g_half = det.stem.weight.grad.clone()
d = (g_full - g_half).abs().max()
ok &= d < 1e-12
print(f'batch accumulation diff={d:.2e}  {"OK" if d < 1e-12 else "FAIL"}')
print('RESULT:', 'PASS' if ok else 'FAIL')
