"""Local Lorentz geometric re-parameterization (LGR) for CASA-CD.

Geometry is a *design*-level finite model: points live in the top branch of the
hyperboloid q(x)=1, and each group of 8 spatial dims is lifted to 9 coordinates
by L(z) = (sqrt(1+|z|^2), z).

Training uses one kernel per signed branch (main 3x3, horizontal 1x3, vertical
3x1, diagonal 3x3) fused in the tangent bundle of every reference point; the
deploy path fuses the four kernels into a single signed 3x3 kernel and advances
the point by one exponential map.  d(x, L(z)) is kept as the only distance
definition (spatial part only); the temporal part never enters the kernel
normalization.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def lift_grouped(z: torch.Tensor) -> torch.Tensor:
    """z: [B,G,D,H,W] -> [B,G,D+1,H,W] on q=1 (grouped lift)."""
    t = torch.sqrt(1.0 + (z * z).sum(dim=2, keepdim=True))
    return torch.cat([t, z], dim=2)


def lift_one(z: torch.Tensor) -> torch.Tensor:
    """z: [B,D,H,W] -> [B,D+1,H,W]."""
    t = torch.sqrt(1.0 + (z * z).sum(dim=1, keepdim=True))
    return torch.cat([t, z], dim=1)


def q_form(X: torch.Tensor) -> torch.Tensor:
    """Minkowski form q(X)=t^2-|x|^2 for [B,G,d+1,H,W] (dim 2 is coordinates)."""
    t = X[:, :, :1]
    return t * t - (X[:, :, 1:] ** 2).sum(dim=2, keepdim=True)


def mink_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """<a,b>_J for [B,G,d+1,H,W] tensors (dim 2 is coordinates)."""
    return a[:, :, :1] * b[:, :, :1] - (a[:, :, 1:] * b[:, :, 1:]).sum(dim=2, keepdim=True)


def project_tangent(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """P_X(S) = S - <X,S>_J X (orthogonal projection to T_X H^d)."""
    return S - mink_inner(X, S) * X


def retract(X: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """R_X(V) = sqrt(1+|V|^2) X + V with |V|^2=-<V,V>_J; returns q=1 points."""
    vv = -mink_inner(V, V)
    n2 = -mink_inner(X, V) * mink_inner(X, V)  # |<X,V>|^2 (kept for symmetry)
    return torch.sqrt((1.0 + vv).clamp_min(1e-12)) * X + V


def boost_spatial(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """u = [B_X S]_space with S=(s,w): (0,u).  Grouped [B,G,...] layout."""
    z = X[:, :, 1:]
    s0 = S[:, :, :1]
    w = S[:, :, 1:]
    c = (z * w).sum(dim=2, keepdim=True)
    return w + z * (c / (1.0 + X[:, :, :1]) - s0)


def inverse_boost(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Y = B_X^{-1}(0,u) for a unit point Y=(tY,u); returns X + B_X^{-1} H_Y."""
    z = X[:, :, 1:]
    u = Y[:, :, 1:]
    zu = (z * u).sum(dim=2, keepdim=True)
    r = torch.sqrt(1.0 + (u * u).sum(dim=2, keepdim=True))
    zy = u + z * (zu / (1.0 + X[:, :, :1]) + r)
    ty = X[:, :, :1] * r + zu
    return torch.cat([ty, zy], dim=2)


def squared_distance(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Stable d^2 between full unit points (backward safe at zero).

    h = cosh d - 1 = 0.5*(|x-y|^2 - (t_x-t_y)^2); d^2 = 4 asinh(sqrt(h/2))^2,
    Taylor 2h - h^2/3 for small h (design document CALE fix).
    """
    ds = ((X[:, :, 1:] - Y[:, :, 1:]) ** 2).sum(dim=2, keepdim=True)
    dt = (X[:, :, :1] - Y[:, :, :1]) ** 2
    h = (0.5 * (ds - dt)).clamp_min(0.0)
    small = h < 1e-6
    h_reg = h.clamp_min(1e-6)
    regular = 4.0 * torch.asinh((0.5 * h_reg).sqrt()).square()
    taylor = 2.0 * h - h * h / 3.0
    return torch.where(small, taylor, regular)


def spatial_readout(Y: torch.Tensor) -> torch.Tensor:
    """[B,G,d+1,H,W] -> [B,G*d,H,W] spatial coordinates."""
    return Y[:, :, 1:].reshape(Y.shape[0], -1, Y.shape[3], Y.shape[4])


def zero_sum_kernel(free, name: str) -> torch.Tensor:
    """Free 8 coefficients -> [G,1,3,3] with zero sum (identity is implicit)."""
    G = free.shape[0]
    k = free.new_zeros(G, 1, 3, 3)
    k[:, 0, 0, 1] = free[:, 0]
    k[:, 0, 1, 2] = free[:, 1]
    k[:, 0, 2, 1] = free[:, 2]
    k[:, 0, 1, 0] = free[:, 3]
    k[:, 0, 0, 0] = free[:, 4]
    k[:, 0, 0, 2] = free[:, 5]
    k[:, 0, 2, 0] = free[:, 6]
    k[:, 0, 2, 2] = free[:, 7]
    k[:, 0, 1, 1] = -k.sum(dim=(2, 3)).squeeze(-1)
    return k


def apply_env_kernel(X: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Signed 3x3 kernel over all d+1 coordinates with replicate padding.

    S = sum_delta k_delta X_{p+delta}; zero-sum kernels leave a constant field
    unchanged (S=0 -> the point is unchanged by retraction at X).
    """
    B, G, C, H, W = X.shape
    s = X.reshape(B * G, C, H, W)
    pad = F.pad(s, (1, 1, 1, 1), mode="replicate").reshape(1, B * G * C, H + 2, W + 2)
    w = kernel.view(G, 1, 3, 3).unsqueeze(0).expand(B, -1, -1, -1, -1)
    w = w.reshape(B * G, 1, 3, 3).unsqueeze(1).expand(B * G, C, 1, 3, 3)
    w = w.reshape(B * G * C, 1, 3, 3)
    return F.conv2d(pad, w, groups=B * G * C).reshape(B, G, C, H, W)


class LGRBase(nn.Module):
    """Shared 4-branch implementation (main/h/v/diag)."""

    branch_shape = {"main": (8, 3, 3), "h": (2, 1, 3), "v": (2, 3, 1), "diag": (4, 3, 3)}

    def __init__(self, in_groups: int, in_dim: int = 8, rms: bool = False, tau: float = 1.0):
        super().__init__()
        assert in_dim == 8 and in_groups > 0
        self.groups = in_groups
        self.dim = in_dim
        self.rms = rms
        self.tau = tau
        self.noncenter = nn.ParameterDict()
        for name, (k, h, w) in self.branch_shape.items():
            self.noncenter[name] = nn.Parameter(torch.zeros(in_groups, k))
        self.log_gamma = nn.ParameterDict()
        if rms:
            for name in self.branch_shape:
                self.log_gamma[name] = nn.Parameter(torch.zeros(in_groups))
                self.register_buffer(f"mean_e_{name}", torch.zeros(in_groups))

    def branch_kernels(self):
        return {name: self._kernel(name, p) for name, p in self.noncenter.items()}

    def _kernel(self, name: str, free: torch.Tensor) -> torch.Tensor:
        if name == "main":
            return zero_sum_kernel(free, name)
        if name == "h":
            k = free.new_zeros(free.shape[0], 1, 3, 3)
            k[:, 0, 0, 0] = free[:, 0]
            k[:, 0, 0, 2] = free[:, 1]
            k[:, 0, 0, 1] = -k.sum(dim=(2, 3)).squeeze(-1)
            return k
        if name == "v":
            k = free.new_zeros(free.shape[0], 1, 3, 3)
            k[:, 0, 0, 0] = free[:, 0]
            k[:, 0, 2, 0] = free[:, 1]
            k[:, 0, 1, 0] = -k.sum(dim=(2, 3)).squeeze(-1)
            return k
        k = free.new_zeros(free.shape[0], 1, 3, 3)
        k[:, 0, 0, 0] = free[:, 0]
        k[:, 0, 0, 2] = free[:, 1]
        k[:, 0, 2, 0] = free[:, 2]
        k[:, 0, 2, 2] = free[:, 3]
        k[:, 0, 1, 1] = -k.sum(dim=(2, 3)).squeeze(-1)
        return k

    def alphas(self):
        out = {}
        for name, p in self.noncenter.items():
            if self.rms:
                g = F.softplus(self.log_gamma[name]) + 1e-6
                e = getattr(self, f"mean_e_{name}")
                out[name] = g * (1.0 + e / (self.tau ** 2)).rsqrt()
            else:
                out[name] = 1.0
        return out

    def deploy_kernel(self) -> torch.Tensor:
        kern = None
        for name, p in self.noncenter.items():
            w = self._kernel(name, p)
            a = self.alphas()[name]
            if isinstance(a, torch.Tensor):
                w = w * a.view(-1, 1, 1, 1)
            kern = w if kern is None else kern + w
        return kern

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        stats = {}
        af = self.alphas() if self.rms else {k: 1.0 for k in self.noncenter}
        S = None
        for name, p in self.noncenter.items():
            s_k = apply_env_kernel(X, self._kernel(name, p))
            if self.rms:
                u = boost_spatial(X, s_k)
                e = (u * u).sum(dim=2).mean(dim=(0, 2, 3))
                stats[name] = float(e.detach().mean())
                if self.training:
                    with torch.no_grad():
                        buf = getattr(self, f"mean_e_{name}")
                        buf.mul_(0.9).add_(e.detach(), alpha=0.1)
                s_k = af[name].view(1, -1, 1, 1, 1) * s_k
            S = s_k if S is None else S + s_k
        self.last_stats = stats
        return inverse_boost(X, lift_grouped(boost_spatial(X, S)))


class LGRPlain(LGRBase):
    pass


class LGRRep(LGRBase):
    def __init__(self, in_groups, in_dim=8, rms=False, tau=1.0):
        super().__init__(in_groups, in_dim=in_dim, rms=rms, tau=tau)


class ELGRBase(nn.Module):
    """Euclidean signed-update analogue with identical branch topology."""

    branch_shape = LGRBase.branch_shape

    def __init__(self, in_groups: int, in_dim: int = 8):
        super().__init__()
        self.groups = in_groups
        self.noncenter = nn.ParameterDict()
        for name in self.branch_shape:
            self.noncenter[name] = nn.Parameter(torch.zeros(in_groups, self.branch_shape[name][0]))

    def _kernel(self, name: str) -> torch.Tensor:
        return LGRBase._kernel(self, name, self.noncenter[name])

    def deploy_kernel(self):
        kern = None
        for name in self.noncenter:
            w = self._kernel(name)
            kern = w if kern is None else kern + w
        return kern

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """X is the lifted [B,G,9,H,W]; update the 8 spatial coordinates only."""
        delta = sum((apply_env_kernel(X, self._kernel(name))[:, :, 1:]
                     for name in self.noncenter))
        return lift_grouped(X[:, :, 1:] + delta)


class ELGRPlain(ELGRBase):
    pass


class ELGRRep(ELGRBase):
    pass


class ELGRDeploy(nn.Module):
    """Static deploy instance of the Euclidean arm: one signed 3x3 kernel."""

    def __init__(self, in_groups: int, in_dim: int = 8, kernel: torch.Tensor | None = None):
        super().__init__()
        self.groups = in_groups
        self.dim = in_dim
        self.register_buffer("kernel", torch.zeros(in_groups, 1, 3, 3) if kernel is None
                             else kernel.detach().clone())

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        delta = apply_env_kernel(X, self.kernel)[:, :, 1:]
        return lift_grouped(X[:, :, 1:] + delta)


class LGRDeploy(nn.Module):
    """Static deploy instance: one signed 3x3 kernel, no training branches."""

    def __init__(self, in_groups: int, in_dim: int = 8, kernel: torch.Tensor | None = None):
        super().__init__()
        self.groups = in_groups
        self.dim = in_dim
        self.register_buffer("kernel", torch.zeros(in_groups, 1, 3, 3) if kernel is None
                             else kernel.detach().clone())

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        u = boost_spatial(X, apply_env_kernel(X, self.kernel))
        return inverse_boost(X, lift_grouped(u))
