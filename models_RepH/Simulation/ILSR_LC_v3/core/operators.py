"""Euclidean and Lorentz operators for ILSR-LC v3 (R0 scope).

All Lorentz arms use the unified legal kernel of kernels.py; Local Comparison (LC)
acts in the global frame, Local Lorentz Reference (LR) uses the per-pixel anchor.
Euclidean arms cover: pixel identity, shared scalar kernel, shared reparam family,
equal-budget u/v kernel, depthwise and dense convolution.
"""
import torch
import torch.nn.functional as F

from .geometry import normalize_checked, lr_closed, lr_explicit, b_mu_apply, R
from .kernels import (LorentzKernel, BranchSet, conv3x3_shared, SUPPORTS)

TARGET_A = torch.full((3, 3), 0.025)
TARGET_A[1, 1] = 0.70
TARGET_B = torch.zeros(3, 3)
TARGET_B[1, 0] = TARGET_B[2, 1] = TARGET_B[1, 2] = TARGET_B[0, 1] = 0.025


# ---------------------------------------------------------------- Lorentz ops
def op_global(X, a, b, name='h_global'):
    A = conv3x3_shared(X, a)
    B = conv3x3_shared(X, b)
    Y, diag = normalize_checked(A + R(B), name)
    return Y, diag


def op_lr(X, a, b, mode='explicit'):
    A = conv3x3_shared(X, a)
    B = conv3x3_shared(X, b)
    mu = X
    if mode == 'closed':
        Y, diag = lr_closed(A, B, mu)
    else:
        Y, diag = lr_explicit(A, B, mu)
    return Y, diag


class HPlain(torch.nn.Module):
    """Single legal Lorentz kernel; kind selects Common / LC / LR."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.kernel = LorentzKernel(with_v=(kind != 'h_common_plain'))
        if kind == 'h_common_plain':
            self.kernel.set_from_folded(TARGET_A, torch.zeros_like(TARGET_B))
        else:
            self.kernel.set_from_folded(TARGET_A, TARGET_B)

    def operator(self):
        return self.kernel.folded()

    def forward(self, X):
        a, b = self.kernel.folded()
        if self.kind == 'h_lr_plain':
            return op_lr(X, a, b, mode='explicit')[0]
        return op_global(X, a, b, name=self.kind)[0]


class HRep(torch.nn.Module):
    """Explicit multi-branch kernel; duplicate=True repeats the same support."""

    def __init__(self, kind, duplicate=False, overlap=False):
        super().__init__()
        self.kind = kind
        self.duplicate = duplicate
        if overlap:
            supports = ['J3', 'Jh', 'Jv', 'J1']
        elif duplicate:
            supports = ['J3', 'J3']
        else:
            supports = ['J3', 'J1']
        self.set = BranchSet(supports, TARGET_A, TARGET_B)

    def operator(self):
        return self.set.folded()

    def forward(self, X):
        a, b = self.set.folded()
        if 'lr' in self.kind:
            return op_lr(X, a, b, mode='explicit')[0]
        return op_global(X, a, b, name=self.kind)[0]


# ------------------------------------------------------------------ Euclid ops
def grouped_conv(X, k, groups):
    """k: (G,1,3,3) shared by channels inside each group; groups=G."""
    dim = X.shape[0]
    per = dim // groups
    w = k.repeat_interleave(per, dim=0)
    Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(Xp, w, groups=dim)


class EPlain(torch.nn.Module):
    def __init__(self, dim, groups=8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.k = torch.nn.Parameter(torch.randn(groups, 1, 3, 3, generator=g) / 9 ** 0.5)
        self.groups = groups

    def forward(self, X):
        return grouped_conv(X, self.k, self.groups)

    def operator(self):
        return self.k

    def deploy(self):
        return self.k.detach()


class EPixel(torch.nn.Module):
    def forward(self, X):
        return X


class ERep(torch.nn.Module):
    """RepVGG-style family: 3x3 + 1x3 + 3x1 + 1x1 + centre identity."""

    def __init__(self, dim, groups=8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        k3 = torch.randn(groups, 1, 3, 3, generator=g) / 9 ** 0.5
        self.k3 = torch.nn.Parameter(k3)
        self.kh = torch.nn.Parameter(torch.zeros(groups, 1, 1, 3))
        self.kv = torch.nn.Parameter(torch.zeros(groups, 1, 3, 1))
        self.k1 = torch.nn.Parameter(torch.zeros(groups, 1, 1, 1))
        self.gamma = torch.nn.Parameter(torch.zeros(dim, 1, 1))
        self.groups = groups

    def folded(self):
        k = self.k3.clone()
        k[:, :, 1, :] = k[:, :, 1, :] + self.kh[:, :, 0, :]
        k[:, :, :, 1] = k[:, :, :, 1] + self.kv[:, :, :, 0]
        k[:, :, 1, 1] = k[:, :, 1, 1] + self.k1[:, :, 0, 0]
        return k

    def forward(self, X):
        Y = grouped_conv(X, self.folded(), self.groups)
        if self.gamma is not None:
            Y = Y + self.gamma.view(-1, 1, 1) * X
        return Y

    def operator(self):
        return self.folded()

    def deploy(self):
        return self.folded().detach(), self.gamma.detach().view(-1, 1, 1)


class EEqualBudget(torch.nn.Module):
    """LC-structured coefficients acting on Euclidean coordinates (kernel (a-b)/mass)."""

    def __init__(self, dim, groups=8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.groups = groups
        self.u_raw = torch.nn.Parameter(torch.randn(groups, 9, generator=g) * 0.1)
        self.v_raw = torch.nn.Parameter(torch.randn(groups, 4, generator=g) * 0.1)

    def kernels(self):
        u = F.softplus(self.u_raw)
        v = F.softplus(self.v_raw)
        a = u.view(-1, 3, 3).clone()
        b = torch.zeros_like(a)
        b[:, 1, 0] = v[:, 0]; b[:, 2, 1] = v[:, 1]
        b[:, 1, 2] = v[:, 2]; b[:, 0, 1] = v[:, 3]
        a[:, 1, 1] = a[:, 1, 1] + v.sum(1)
        return a, b

    def operator(self):
        a, b = self.kernels()
        mass = (a + b).sum((1, 2)).clamp_min(1e-8)
        return ((a - b) / mass.view(-1, 1, 1)).unsqueeze(1)

    def forward(self, X):
        a, b = self.kernels()
        num = grouped_conv(X, (a - b).unsqueeze(1), self.groups)
        mass = (a + b).sum((1, 2)).clamp_min(1e-8)  # (G,)
        per = X.shape[0] // self.groups
        return num / mass.repeat_interleave(per).view(-1, 1, 1)


class EDW(torch.nn.Module):
    def __init__(self, dim, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(dim, 1, 3, 3, generator=g) / 9 ** 0.5)

    def operator(self):
        return self.w

    def forward(self, X):
        Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
        return F.conv2d(Xp, self.w, groups=self.w.shape[0])


class EDense(torch.nn.Module):
    def __init__(self, dim, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(dim, dim, 3, 3, generator=g) / (dim * 9) ** 0.5)

    def operator(self):
        return self.w

    def forward(self, X):
        Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
        return F.conv2d(Xp, self.w)


def build_operator(arm, dim, groups=8, seed=0):
    table = {
        'pixel': lambda: EPixel(),
        'e_shared_plain': lambda: EPlain(dim, groups, seed),
        'e_shared_rep': lambda: ERep(dim, groups, seed),
        'e_shared_equal': lambda: EEqualBudget(dim, groups, seed),
        'e_dw': lambda: EDW(dim, seed),
        'e_dense': lambda: EDense(dim, seed),
        'h_common_plain': lambda: HPlain('h_common_plain'),
        'h_lc_plain': lambda: HPlain('h_lc_plain'),
        'h_lr_plain': lambda: HPlain('h_lr_plain'),
        'h_lc_rep': lambda: HRep('h_lc_rep'),
        'h_lr_rep': lambda: HRep('h_lr_rep'),
        'h_lc_dup': lambda: HRep('h_lc_dup', duplicate=True),
        'h_lr_dup': lambda: HRep('h_lr_dup', duplicate=True),
        'h_lc_overlap': lambda: HRep('h_lc_overlap', overlap=True),
        'h_lr_overlap': lambda: HRep('h_lr_overlap', overlap=True),
    }
    if arm not in table:
        raise KeyError(f'unknown arm {arm}')
    return table[arm]()
