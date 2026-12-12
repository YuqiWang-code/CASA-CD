"""LGR geometry core (PyTorch, FP64-first): Lorentz model, J=diag(1,-I), curvature -1.

Tensor convention for images: [B, G, Q, H, W] with Q = D+1, time at index 0.
All J-inner products act on dim=2 (the Q axis) and never reduce batch/group.

Operators
---------
- project_tangent(X, S)  -> P_X(S) = S - <X,S>_J X            (S may be a signed ambient vector)
- retract(X, V)          -> R_X(V) = sqrt(1+|V|^2_X) X + V    (V in T_X)
- boost_spatial(X, S)    -> spatial part of B_X S = w + z*(c/(1+t) - s)  (local tangent vector)
- inverse_boost(X, y0)   -> B_X^{-1}(y0) for a unit point y0=(t0,u)
- midpoint(a, b)         -> normalize_future(a+b)  (equal-weight geodesic midpoint)
- squared_distance(a, b) -> d^2 from full unit points (stable, backward-safe)

The reference implementation is R_X; the production fast path is boost_spatial /
inverse_boost, which are mathematically equivalent (checked in tests).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-12


# ---------------------------------------------------------------- geometry ---
def lift_grouped(z: torch.Tensor) -> torch.Tensor:
    """z: [B,G,D,H,W] -> X: [B,G,D+1,H,W], t = sqrt(1+|z|^2)."""
    t = (1.0 + (z * z).sum(dim=2, keepdim=True)).sqrt()
    return torch.cat([t, z], dim=2)


def q_form(X: torch.Tensor) -> torch.Tensor:
    """Minkowski norm <X,X>_J, keepdim over Q."""
    return X[:, :, 0:1] ** 2 - (X[:, :, 1:] ** 2).sum(dim=2, keepdim=True)


def mink_inner(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    return X[:, :, 0:1] * Y[:, :, 0:1] - (X[:, :, 1:] * Y[:, :, 1:]).sum(dim=2, keepdim=True)


def check_unit_future(X: torch.Tensor, tol: float = 5e-6) -> dict:
    q = q_form(X)
    return {
        'max_q_err': float((q - 1.0).abs().max()),
        'min_t': float(X[:, :, 0].min()),
        'finite': bool(torch.isfinite(X).all()),
    }


def normalize_future(S: torch.Tensor) -> torch.Tensor:
    """Project a future timelike ambient vector onto the hyperboloid."""
    q = q_form(S)
    if bool((q <= 0).any()):
        raise ValueError(f'normalize_future: q<=0 (min {float(q.min()):.3e})')
    return S / q.sqrt()


def midpoint(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return normalize_future(a + b)


def project_tangent(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    return S - mink_inner(X, S) * X


def retract(X: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """Reference R_X(V); V must be tangent (checked in debug)."""
    n2 = -mink_inner(V, V)  # |V|^2_X, keepdim
    return (1.0 + n2).clamp_min(0.0).sqrt() * X + V


def boost_spatial(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """u = [B_X S]_space = w + z*(c/(1+t) - s), c = z . w, S=(s,w)."""
    t = X[:, :, 0:1]
    z = X[:, :, 1:]
    s = S[:, :, 0:1]
    w = S[:, :, 1:]
    c = (z * w).sum(dim=2, keepdim=True)
    return w + z * (c / (1.0 + t) - s)


def inverse_boost(X: torch.Tensor, y0: torch.Tensor) -> torch.Tensor:
    """Y = B_X^{-1}(y0) for unit point y0=(t0,u)."""
    t = X[:, :, 0:1]
    z = X[:, :, 1:]
    u = y0[:, :, 1:]
    zu = (z * u).sum(dim=2, keepdim=True)
    r = (1.0 + (u * u).sum(dim=2, keepdim=True)).sqrt()
    zY = u + z * (zu / (1.0 + t) + r)
    tY = t * r + zu
    return torch.cat([tY, zY], dim=2)


def squared_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Stable d^2 between full unit points (backward-safe at zero)."""
    d2 = ((a[:, :, 1:] - b[:, :, 1:]) ** 2).sum(dim=2, keepdim=True)
    dt = (a[:, :, 0:1] - b[:, :, 0:1]) ** 2
    h = 0.5 * (d2 - dt)  # cosh d - 1
    h = h.clamp_min(0.0)
    small = h < 1e-6
    h_regular = h.clamp_min(1e-6)
    regular = 4.0 * torch.asinh((0.5 * h_regular).sqrt()).square()
    taylor = 2.0 * h - h * h / 3.0
    return torch.where(small, taylor, regular)


def spatial_readout(X: torch.Tensor) -> torch.Tensor:
    """[B,G,D+1,H,W] -> [B,64,H,W] spatial coordinates."""
    B, G, Q, H, W = X.shape
    return X[:, :, 1:].reshape(B, G * (Q - 1), H, W)


def log_origin_readout(X: torch.Tensor) -> torch.Tensor:
    """Log_O spatial coords: atanh-like stable d/sinh(d) form, for diagnostics."""
    z = X[:, :, 1:]
    r = z.norm(dim=2, keepdim=True)
    out = z.clone()
    big = r > 1e-6
    scale = torch.where(big, torch.asinh(r) / r.clamp_min(EPS), torch.ones_like(r))
    return out * scale


# ---------------------------------------------------------------- kernels ----
def zero_sum_kernel(noncenter: torch.Tensor, support: str) -> torch.Tensor:
    """Build a [G,1,3,3] zero-sum kernel from non-centre coefficients.

    support: 'main' (8 neighbours), 'h' (left/right), 'v' (up/down), 'diag' (4 corners).
    """
    G = noncenter.shape[0]
    k = noncenter.new_zeros((G, 1, 3, 3))
    if support == 'main':
        k[:, 0, 0, 0] = noncenter[:, 0]; k[:, 0, 0, 1] = noncenter[:, 1]; k[:, 0, 0, 2] = noncenter[:, 2]
        k[:, 0, 1, 0] = noncenter[:, 3]; k[:, 0, 1, 2] = noncenter[:, 4]
        k[:, 0, 2, 0] = noncenter[:, 5]; k[:, 0, 2, 1] = noncenter[:, 6]; k[:, 0, 2, 2] = noncenter[:, 7]
    elif support == 'h':
        k[:, 0, 1, 0] = noncenter[:, 0]; k[:, 0, 1, 2] = noncenter[:, 1]
    elif support == 'v':
        k[:, 0, 0, 1] = noncenter[:, 0]; k[:, 0, 2, 1] = noncenter[:, 1]
    elif support == 'diag':
        k[:, 0, 0, 0] = noncenter[:, 0]; k[:, 0, 0, 2] = noncenter[:, 1]
        k[:, 0, 2, 0] = noncenter[:, 2]; k[:, 0, 2, 2] = noncenter[:, 3]
    else:
        raise ValueError(support)
    k[:, 0, 1, 1] = -k.sum(dim=(2, 3)).squeeze(-1)
    return k


def apply_env_kernel(X: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Apply per-group [G,1,3,3] kernel to every coordinate of [B,G,Q,H,W]."""
    B, G, Q, H, W = X.shape
    kh, kw = K.shape[-2], K.shape[-1]
    ph, pw = kh // 2, kw // 2
    w = K.repeat_interleave(Q, dim=0)  # [G*Q,1,kh,kw]
    x = X.reshape(B, G * Q, H, W)
    x = F.pad(x, (pw, pw, ph, ph), mode='replicate')
    s = F.conv2d(x, w, groups=G * Q)
    return s.reshape(B, G, Q, H, W)


def apply_spatial_kernel(z: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Zero-sum kernel on [B,G,D,H,W] spatial features only (E path)."""
    B, G, D, H, W = z.shape
    kh, kw = K.shape[-2], K.shape[-1]
    w = K.repeat_interleave(D, dim=0)
    x = z.reshape(B, G * D, H, W)
    x = F.pad(x, (kw // 2, kw // 2, kh // 2, kh // 2), mode='replicate')
    return F.conv2d(x, w, groups=G * D).reshape(B, G, D, H, W)


# ---------------------------------------------------------------- operators --
class LGRPlain(torch.nn.Module):
    """Signed local Lorentz update: Y = R_X(P_X(conv_zerp(X)))."""

    def __init__(self, groups=8, dim=8, init_scale=0.0):
        super().__init__()
        self.groups, self.dim = groups, dim
        self.k = torch.nn.Parameter(torch.full((groups, 8), init_scale))

    def kernel(self):
        return zero_sum_kernel(self.k, 'main')  # [G,1,3,3]

    def forward(self, X):
        S = apply_env_kernel(X, self.kernel())
        u = boost_spatial(X, S)
        return inverse_boost(X, lift_grouped(u))


class LGRRep(torch.nn.Module):
    """Four overlapping branches (main/h/v/diag) fused in one tangent space.

    Optional per-branch geometric RMS (train-time dynamic, eval-time frozen):
        alpha = gamma * (1 + e/tau^2)^(-1/2),  e = mean_{batch,space} |u_b|_X^2 per group.
    """

    def __init__(self, groups=8, dim=8, init_scale=0.025, rms=False, tau=1.0):
        super().__init__()
        self.groups, self.dim = groups, dim
        self.rms, self.tau = rms, float(tau)
        sizes = {'main': 8, 'h': 2, 'v': 2, 'diag': 4}
        self.noncenter = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(torch.full((groups, n), init_scale)) for name, n in sizes.items()})
        if rms:
            self.log_gamma = torch.nn.ParameterDict(
                {name: torch.nn.Parameter(torch.zeros(groups)) for name in sizes})
            for name in sizes:
                self.register_buffer(f'mean_e_{name}', torch.zeros(groups))

    def branch_kernels(self):
        return {name: zero_sum_kernel(p, name) for name, p in self.noncenter.items()}

    def alphas(self):
        out = {}
        for name in self.noncenter.keys():
            gamma = torch.nn.functional.softplus(self.log_gamma[name]) + 1e-6
            e = getattr(self, f'mean_e_{name}')
            out[name] = gamma * (1.0 + e / (self.tau ** 2)).rsqrt()
        return out

    def deploy_kernel(self):
        G = self.noncenter['main'].shape[0]
        kern = self.noncenter['main'].new_zeros(G, 1, 3, 3)
        for name, p in self.noncenter.items():
            w = zero_sum_kernel(p, name)
            if self.rms:
                kern = kern + self.alphas()[name].view(-1, 1, 1, 1) * w
            else:
                kern = kern + w
        return kern

    def forward(self, X):
        us, stats = [], {}
        af = self.alphas() if self.rms else {k: 1.0 for k in self.noncenter}
        for name, p in self.noncenter.items():
            u = boost_spatial(X, apply_env_kernel(X, zero_sum_kernel(p, name)))
            if self.rms:
                e = (u * u).sum(dim=2).mean(dim=(0, 2, 3))  # [G]
                stats[name] = float(e.detach().mean())
                if self.training:
                    with torch.no_grad():
                        buf = getattr(self, f'mean_e_{name}')
                        buf.mul_(0.9).add_(e.detach(), alpha=0.1)
            us.append(af[name].view(1, -1, 1, 1, 1) * u if self.rms else u)
        self.last_stats = stats
        return inverse_boost(X, lift_grouped(sum(us)))


class LGRDeploy(torch.nn.Module):
    """Deployed single-kernel operator (no training branches)."""

    def __init__(self, groups=8, dim=8, kernel=None):
        super().__init__()
        self.groups, self.dim = groups, dim
        self.register_buffer('kernel', kernel if kernel is not None else torch.zeros((groups, 1, 3, 3)))

    def forward(self, X):
        S = apply_env_kernel(X, self.kernel)
        u = boost_spatial(X, S)
        return inverse_boost(X, lift_grouped(u))


class ELGRPlain(torch.nn.Module):
    """Euclidean signed local update y = x + conv_zerp(x)."""

    def __init__(self, groups=8, dim=8, init_scale=0.0):
        super().__init__()
        self.k = torch.nn.Parameter(torch.full((groups, 8), init_scale))

    def forward(self, z):
        K = zero_sum_kernel(self.k, 'main')
        return z + apply_spatial_kernel(z, K)


class ELGRRep(torch.nn.Module):
    def __init__(self, groups=8, dim=8, init_scale=0.025):
        super().__init__()
        sizes = {'main': 8, 'h': 2, 'v': 2, 'diag': 4}
        self.noncenter = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(torch.full((groups, n), init_scale)) for name, n in sizes.items()})

    def forward(self, z):
        K = sum(zero_sum_kernel(p, name) for name, p in self.noncenter.items())
        return z + apply_spatial_kernel(z, K)


def point_reference_forward(X, S):
    """Explicit branch-point path: retract each branch, project back, fuse, retract."""
    V = project_tangent(X, S)
    Y = retract(X, V)
    return retract(X, project_tangent(X, Y))
