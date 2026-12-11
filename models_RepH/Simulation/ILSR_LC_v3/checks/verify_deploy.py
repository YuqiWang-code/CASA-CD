"""R0 deploy check: explicit branch eval vs folded-kernel deploy eval after short training."""
from _util import torch
import torch.nn.functional as F
from core.probe import Detector
from core.geometry import lift
from core.kernels import conv3x3_shared
from core.operators import grouped_conv, op_global, op_lr

torch.manual_seed(0)
X = torch.randn(4, 8, 8, 8)
Y = (torch.rand(4, 1, 8, 8) > 0.65).to(X.dtype)


def train(det, steps=40, lr=0.05):
    opt = torch.optim.Adam(det.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(det(X), Y)
        loss.backward()
        opt.step()


def deploy_one(det, f):
    arm = det.arm
    if det.is_lorentz:
        Fl = lift(f)
        a, b = det.op.operator()
        Yg = op_lr(Fl, a, b, mode='explicit')[0] if 'lr' in arm else op_global(Fl, a, b)[0]
        feats = Yg[1:]
    else:
        if arm == 'e_shared_rep':
            feats = grouped_conv(f, det.op.folded(), det.op.groups) + det.op.gamma.view(-1, 1, 1) * f
        else:
            feats = det.op(f)
    return det.head(feats)


def deploy_batch(det, Xin):
    return torch.stack([deploy_one(det, det.stem(Xin[i])) for i in range(Xin.shape[0])])


def assembly_check(det, X):
    f = det.stem(X[0])
    if det.arm == 'h_lc_rep':
        a_sum, b_sum = det.op.set.folded()
        A1 = conv3x3_shared(f, a_sum); B1 = conv3x3_shared(f, b_sum)
        A2 = sum(conv3x3_shared(f, br.folded()[0]) for br in det.op.set.branches)
        B2 = sum(conv3x3_shared(f, br.folded()[1]) for br in det.op.set.branches)
        return max((A1 - A2).abs().max().item(), (B1 - B2).abs().max().item())
    if det.arm == 'e_shared_rep':
        Y1 = grouped_conv(f, det.op.folded(), det.op.groups)
        parts = [det.op.k3]
        kh = torch.zeros_like(det.op.k3); kh[:, :, 1, :] = det.op.kh[:, :, 0, :]
        kv = torch.zeros_like(det.op.k3); kv[:, :, :, 1] = det.op.kv[:, :, :, 0]
        k1 = torch.zeros_like(det.op.k3); k1[:, :, 1, 1] = det.op.k1[:, :, 0, 0]
        parts += [kh, kv, k1]
        Y2 = sum(grouped_conv(f, p, det.op.groups) for p in parts)
        return (Y1 - Y2).abs().max().item()
    return 0.0


print('=== verify_deploy ===')
ok = True
for arm in ['e_shared_rep', 'h_lc_rep', 'h_lr_rep']:
    det = Detector(arm, in_ch=8, dim=8, groups=4, head_width=8, seed=21)
    train(det)
    det.eval()
    with torch.no_grad():
        y_ref = det(X)
        y_dep = deploy_batch(det, X)
        d64 = (y_ref - y_dep).abs().max().item()
    import copy; det32 = copy.deepcopy(det).float()
    with torch.no_grad():
        x32 = X.float()
        y_ref32 = det32(x32)
        y_dep32 = deploy_batch(det32, x32)
        d32 = (y_ref32 - y_dep32).abs().max().item()
        bin_bad = int((torch.sigmoid(y_ref32) > 0.5).ne(torch.sigmoid(y_dep32) > 0.5).sum())
    with torch.no_grad():
        asm = assembly_check(det, X)
    good = d64 < 1e-10 and d32 < 2e-4 and bin_bad == 0 and asm < 1e-12
    ok &= good
    print(f'{arm:14s} fp64={d64:.2e} fp32={d32:.2e} binary_diff={bin_bad} assembly={asm:.2e}  {"OK" if good else "FAIL"}')
print('RESULT:', 'PASS' if ok else 'FAIL')
