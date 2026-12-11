"""Structured Lorentz convolution: expanded multi-branch and folded single-kernel paths.

Folded form: S = B_mu A + R B_mu B,  A = conv(X,a), B = conv(X,b)
  - global frame: B_mu = I
  - local reference: B_mu from the centre input X(p)
"""
import torch
import torch.nn.functional as F

from .geometry import b_mu_apply, b_mu_inv_apply, normalize_checked, R, lift


def inv_softplus(y: float) -> float:
    import math
    return math.log(math.expm1(y))


def softplus_param(p: torch.Tensor) -> torch.Tensor:
    return F.softplus(p)


def conv3x3_shared(X: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Conv2d 3x3 with one scalar kernel applied to every channel, replicate padding."""
    c = X.shape[0]
    w = k.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(Xp, w, stride=1, padding=0, groups=c)


def shifted(X: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Y(p) = X(p+(dy,dx)) with replicate padding."""
    H, W = X.shape[-2:]
    Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
    return Xp[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]


DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
H_DIRS = [(0, -1), (0, 1)]
V_DIRS = [(-1, 0), (1, 0)]


def fold_coeffs(c, h, v, i):
    """LC branch coefficients -> folded (a,b) 3x3 kernels (global or local reference)."""
    a = c.clone()
    a[1, 1] += i + h.sum() + v.sum()
    b = torch.zeros_like(c)
    b[1, 0] = h[0]
    b[1, 2] = h[1]
    b[0, 1] = v[0]
    b[2, 1] = v[1]
    return a, b


def plain_coeffs_from_folded(a, b):
    """Single-branch (u_a, u_b) parameters whose folded kernels equal (a, b)."""
    ua = torch.log(torch.expm1(a.clamp_min(1e-9)))
    ub = torch.where(b > 0, torch.log(torch.expm1(b)), torch.full_like(b, -60.0))
    cross = b.clone()
    cross[1, 1] = 0.0
    ua[1, 1] = torch.log(torch.expm1((a[1, 1] - cross.sum()).clamp_min(1e-9)))
    return ua, ub


def folded_kernels_from_plain(ua, ub):
    a = torch.nn.functional.softplus(ua)
    b = torch.nn.functional.softplus(ub)
    b[1, 1] = 0.0
    a = a.clone()
    a[1, 1] = torch.nn.functional.softplus(ua[1, 1]) + b.sum()
    return a, b


def operator_folded(X, a, b, local: bool):
    """S = B_mu A + R B_mu B; returns (Y, diag)."""
    A = conv3x3_shared(X, a)
    Bk = conv3x3_shared(X, b)
    if local:
        mu = X
        S = b_mu_apply(A, mu) + R(b_mu_apply(Bk, mu))
        Y, diag = normalize_checked(S, "operator_folded")
        return b_mu_inv_apply(Y, mu), diag
    S = A + R(Bk)
    Y, diag = normalize_checked(S, "operator_folded")
    return Y, diag


def operator_expanded(X, c, h, v, i, local: bool):
    """Four-branch expanded path (neighbour features in the frame of the centre pixel)."""
    def U(dy, dx):
        T = shifted(X, dy, dx)
        return b_mu_apply(T, X) if local else T

    U00 = U(0, 0)
    S = c[1, 1] * U00
    for (dy, dx) in DIRS:
        if (dy, dx) == (0, 0):
            continue
        S = S + c[dy + 1, dx + 1] * U(dy, dx)
    for (dy, dx) in H_DIRS:
        S = S + h[0 if dx < 0 else 1] * (U00 + R(U(dy, dx)))
    for (dy, dx) in V_DIRS:
        S = S + v[0 if dy < 0 else 1] * (U00 + R(U(dy, dx)))
    S = S + i * U00
    Y, diag = normalize_checked(S, "operator_expanded")
    if local:
        return b_mu_inv_apply(Y, X), diag
    return Y, diag


class LCOperator(torch.nn.Module):
    """Trainable operator with matched init for plain/multi-branch (and LR) variants."""

    def __init__(self, dim: int, kind: str, seed: int = 0):
        super().__init__()
        self.dim = dim
        self.kind = kind
        g = torch.Generator().manual_seed(seed)

        if kind in ('e_plain', 'e_rep'):
            k3 = torch.randn(dim, dim, 3, 3, generator=g) / (dim * 9) ** 0.5
            k1 = torch.randn(dim, dim, 1, 1, generator=g) / dim ** 0.5
            gamma = torch.ones(dim, 1, 1)
            self.k3, self.k1, self.gamma = (torch.nn.Parameter(x) for x in (k3, k1, gamma))
            if kind == 'e_rep':
                pass
            else:
                folded = k3 + torch.nn.functional.pad(k1, (1, 1, 1, 1))
                idx = torch.arange(dim)
                folded[idx, idx, 1, 1] += gamma.view(-1)
                self.register_buffer('folded_init', folded)
                self.k3.data = folded.clone()
                self.k1.data = torch.zeros_like(k1)
                self.gamma.data = torch.zeros_like(gamma)
            return

        # Lorentz arms
        c0 = torch.full((3, 3), 0.025)
        c0[1, 1] = 0.30
        h0 = torch.full((2,), 0.025)
        v0 = torch.full((2,), 0.025)
        i0 = torch.tensor(0.30)
        if kind in ('h_common', 'h_rep_common'):
            h0 = torch.zeros(2)
            v0 = torch.zeros(2)
            i0 = torch.tensor(0.30)
            c0 = torch.full((3, 3), 0.025)
            c0[1, 1] = 0.30

        if kind in ('h_common', 'h_rep_common', 'h_dup'):
            a, b = fold_coeffs(c0, h0, v0, i0)
            ua, _ = plain_coeffs_from_folded(a, b)
            self.ua = torch.nn.Parameter(ua)
            self.i = torch.nn.Parameter(torch.tensor(inv_softplus(0.30)))
            self.register_buffer('folded_init', a.clone())
            return
        if kind in ('h_plain_lc', 'h_plain_lr'):
            a, b = fold_coeffs(c0, h0, v0, i0)
            ua, ub = plain_coeffs_from_folded(a, b)
            self.ua = torch.nn.Parameter(ua)
            self.ub = torch.nn.Parameter(ub)
            self.register_buffer('folded_init', a.clone())
            return
        # multi-branch Lorentz: rep_lc / rep_lr / rep_common / rep_dup
        self.theta_c = torch.nn.Parameter(torch.log(torch.expm1(c0)))
        self.theta_h = torch.nn.Parameter(torch.log(torch.expm1(h0)))
        self.theta_v = torch.nn.Parameter(torch.log(torch.expm1(v0)))
        self.theta_i = torch.nn.Parameter(torch.log(torch.expm1(i0)))
        if kind == 'h_rep_dup':
            self.dup = torch.nn.Parameter(torch.log(torch.expm1(c0 / 4.0)))
        self.register_buffer('folded_init', fold_coeffs(c0, h0, v0, i0)[0].clone())

    # ---- folded kernels shown to the deployable layer ----
    def folded_kernels(self):
        k = self.kind
        if k in ('e_plain', 'e_rep'):
            return self.k3 + torch.nn.functional.pad(self.k1, (1, 1, 1, 1)) + self.gamma
        if k in ('h_common', 'h_rep_common', 'h_dup'):
            a = torch.nn.functional.softplus(self.ua).clone()
            a[1, 1] = torch.nn.functional.softplus(self.ua[1, 1]) + torch.nn.functional.softplus(self.i)
            return a, torch.zeros_like(a)
        if k in ('h_plain_lc', 'h_plain_lr'):
            a, b = folded_kernels_from_plain(self.ua, self.ub)
            return a, b
        c = torch.nn.functional.softplus(self.theta_c)
        h = torch.nn.functional.softplus(self.theta_h)
        v = torch.nn.functional.softplus(self.theta_v)
        i = torch.nn.functional.softplus(self.theta_i)
        if k == 'h_rep_dup':
            c = c * 0 + torch.nn.functional.softplus(self.dup)
            h = h * 0
            v = v * 0
            i = i * 0
        return fold_coeffs(c, h, v, i)

    def forward(self, X):
        if self.kind.startswith('e_'):
            Xz = X[1:]
            Xp = F.pad(Xz, (1, 1, 1, 1), mode='replicate')
            Y = F.conv2d(Xp, self.k3, stride=1, padding=0)
            if self.kind == 'e_rep':
                Y1 = F.conv2d(Xz, self.k1)
                Y = Y + Y1 + self.gamma * Xz
            return Y
        local = self.kind.endswith('_lr')
        if self.kind in ('h_common', 'h_rep_common', 'h_plain_lc', 'h_plain_lr'):
            a, b = self.folded_kernels()
            return operator_folded(X, a, b, local)[0]
        if self.kind in ('h_mean_lc',):
            a, b = self.folded_kernels()
            return operator_folded(X, a, b, local)[0]
        if self.kind == 'h_rep_dup':
            a, _ = self.folded_kernels()
            return operator_folded(X, a, torch.zeros_like(a), local)[0]
        c = torch.nn.functional.softplus(self.theta_c)
        h = torch.nn.functional.softplus(self.theta_h)
        v = torch.nn.functional.softplus(self.theta_v)
        i = torch.nn.functional.softplus(self.theta_i)
        return operator_expanded(X, c, h, v, i, local)[0]
