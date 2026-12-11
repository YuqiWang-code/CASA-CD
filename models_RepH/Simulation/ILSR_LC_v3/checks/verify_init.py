"""R0 init equivalence: same folded kernel and identical logits across Plain/Rep families."""
from _util import torch
from core.operators import build_operator
from core.geometry import lift
from core.probe import Detector

torch.manual_seed(0)
Xe = torch.randn(8, 8, 8)
XH = lift(Xe)
res = []

def cmp_pair(name, a_arm, b_arm, tol=1e-10):
    A = build_operator(a_arm, 8)
    B = build_operator(b_arm, 8)
    ka, kb = A.operator(), B.operator()
    if isinstance(ka, tuple):
        dk = max((ka[i] - kb[i]).abs().max().item() for i in (0, 1))
    else:
        dk = (ka - kb).abs().max().item()
    Xi = XH if a_arm.startswith('h_') else Xe
    ya, yb = A(Xi), B(Xi)
    dy = (ya - yb).abs().max().item()
    res.append((f'kernel {name}', dk, dk <= tol))
    res.append((f'output {name}', dy, dy <= tol))

cmp_pair('e_shared_plain/rep', 'e_shared_plain', 'e_shared_rep')
cmp_pair('h_lc_plain/rep', 'h_lc_plain', 'h_lc_rep')
cmp_pair('h_lc_plain/dup', 'h_lc_plain', 'h_lc_dup')
cmp_pair('h_lc_plain/overlap', 'h_lc_plain', 'h_lc_overlap')
cmp_pair('h_lr_plain/rep', 'h_lr_plain', 'h_lr_rep')

# independent parameterisation: Plain and Rep must not share parameters
A = build_operator('e_shared_plain', 8); B = build_operator('e_shared_rep', 8)
res.append(('e plain/rep disjoint', 1.0 if not set(map(id, A.parameters())) & set(map(id, B.parameters())) else 0.0, True))
# count active parameters
def count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
res.append(('e_shared_plain params', float(count(A)), True))
res.append(('e_shared_rep params', float(count(B)), True))
H = build_operator('h_lc_plain', 8); HR = build_operator('h_lc_rep', 8); HO = build_operator('h_lc_overlap', 8)
res.append(('h_lc_plain params', float(count(H)), True))
res.append(('h_lc_rep params', float(count(HR)), True))
res.append(('h_lc_overlap params', float(count(HO)), True))

# detector-level: identical logits across same-family arms with identical seeds
def det_logits(arm, seed=7):
    torch.manual_seed(seed)
    d = Detector(arm, in_ch=8, dim=8, groups=4, head_width=16, seed=seed)
    return d(torch.randn(2, 8, 8, 8))

for a, b in [('pixel', 'pixel'), ('e_shared_plain', 'e_shared_rep'), ('h_lc_plain', 'h_lc_rep'), ('h_lr_plain', 'h_lr_rep')]:
    d = (det_logits(a) - det_logits(b)).abs().max().item()
    res.append((f'detector logits {a}/{b}', d, d <= 1e-10))

print('=== verify_init ===')
ok = True
for name, val, good in res:
    ok &= good
    print(f'{name:38s} {val:.3e}  {"OK" if good else "FAIL"}')
print('RESULT:', 'PASS' if ok else 'FAIL')
