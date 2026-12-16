"""Hyperbolic decision heads for the v9 simulations.

Both heads first encode the block's output features (the same [L, u, L*u]
features seen by the Euclidean Probe) with a small shared MLP, place the
resulting per-group tangent vector at the origin of the learnable-curvature
hyperboloid via the Riemannian exponential map, and then make the decision
with manifold-only statistics:

* HypProtoHead: log-sum-exp Lorentz inner products with learnable
  prototypes P_{g,c,k} on the hyperboloid (i.e. negative cosh geodesic
  distances to the prototype sets).
* HypPlaneHead: signed hyperbolic distance to a learnable hyperplane through
  the origin (a gyroplane ``<Y, W>_L = 0`` with ``W=(0,w)``).

The per-group curvature ``s = op.get_scale()`` is shared with the operator,
so the representation point Y and the operator's transport geometry live on
the same learnable manifold.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import hyperbolic as H


def _feature_vector(parts):
    L, u = parts["L"], parts["u"]
    B, G, d, Hh, Ww = L.shape
    x = torch.cat((L, u, L * u), dim=2).reshape(B, 3 * G * d, Hh, Ww)
    return x


def _origin(B, G, d, Hh, Ww, dtype, device):
    m = torch.zeros(B, G, d + 1, Hh, Ww, dtype=dtype, device=device)
    m[:, :, 0] = 1.0
    return m


class _Encoder(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, x):
        # x: [B, in_dim, H, W] -> [B, out_dim, H, W]
        B, C, Hh, Ww = x.shape
        ff = x.permute(0, 2, 3, 1).reshape(B, Hh * Ww, C)
        return self.net(self.norm(ff)).reshape(B, Hh, Ww, -1).permute(0, 3, 1, 2)


class HypProtoHead(nn.Module):
    """Prototype classifier on the learnable hyperboloid.

    The encoded feature tangent v_g(x) is sent to the hyperboloid at the
    origin by exp_0(v_g) with curvature from the operator, then every group
    scores the two classes by log-sum-exp of Lorentz inner products
    <Y_g, P_{g,c,k}>_L (monotone in minus the geodesic distance).  A
    learnable non-negative group weight and one bias form the logit.
    """

    def __init__(self, groups: int, d: int, prototypes: int = 2, hidden: int = 64,
                 in_dim: int | None = None):
        super().__init__()
        self.groups, self.d = groups, d
        self.prototypes = prototypes
        in_dim = in_dim if in_dim is not None else 3 * groups * d
        self.encoder = _Encoder(in_dim, hidden, groups * d)
        self.p = nn.Parameter(torch.randn(groups, 2, prototypes, d) * 0.35)
        self.raw_w = nn.Parameter(torch.full((groups,), 0.5413))  # softplus->1
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, parts, op):
        x = _feature_vector(parts)
        B, G, d, Hh, Ww = x.shape[0], self.groups, self.d, x.shape[2], x.shape[3]
        v = self.encoder(x).reshape(B, G, d, Hh, Ww)
        y = H.exp_map(_origin(B, G, d, Hh, Ww, x.dtype, x.device), v, op.get_scale())
        yt = y[:, :, 0]                 # [B,G,H,W]
        yz = y[:, :, 1:]                # [B,G,d,H,W]
        pz = self.p                      # [G,2,K,d]
        p0 = (1.0 + pz.square().sum(-1)).sqrt()   # [G,2,K]
        dot = (torch.einsum("bghw,gck->bghwck", yt, p0)
               - torch.einsum("bgdhw,gckd->bghwck", yz, pz))
        # dot = -cosh(distance); larger means closer to prototype.
        dot = torch.logsumexp(dot, dim=-1)        # [B,G,H,W,2]
        margin = dot[..., 1] - dot[..., 0]        # [B,G,H,W]
        w = F.softplus(self.raw_w).view(1, -1, 1, 1)
        logit = (w * margin).sum(dim=1) + self.bias
        return logit.reshape(logit.shape[0], -1)


class HypPlaneHead(nn.Module):
    """Per-group hyperbolic hyperplane (gyroplane) through the origin.

    Score per group is the signed hyperbolic distance to the learnable
    hyperplane with spatial normal w_g at the origin: for a point Y on the
    hyperboloid, ``s = asinh(-<y_sp,w>/|w|)``.  The encoded tangent is mapped
    to the hyperboloid with the operator's learnable curvature first, so the
    decision lives on the same manifold as the representation.
    """

    def __init__(self, groups: int, d: int, hidden: int = 64,
                 in_dim: int | None = None):
        super().__init__()
        self.groups, self.d = groups, d
        in_dim = in_dim if in_dim is not None else 3 * groups * d
        self.encoder = _Encoder(in_dim, hidden, groups * d)
        self.w = nn.Parameter(torch.randn(groups, d) * 0.5)
        self.raw_scale = nn.Parameter(torch.full((groups,), 0.5413))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, parts, op):
        x = _feature_vector(parts)
        B, G, d, Hh, Ww = x.shape[0], self.groups, self.d, x.shape[2], x.shape[3]
        v = self.encoder(x).reshape(B, G, d, Hh, Ww)
        y = H.exp_map(_origin(B, G, d, Hh, Ww, x.dtype, x.device), v, op.get_scale())
        yz = y[:, :, 1:]                    # [B,G,d,H,W]
        wn = F.normalize(self.w, dim=-1)    # [G,d]
        proj = torch.einsum("bgdhw,gd->bghw", yz, wn)
        sc = torch.asinh(-proj)             # signed gyroplane distance
        w = F.softplus(self.raw_scale).view(1, -1, 1, 1)
        logit = (w * sc).sum(dim=1) + self.bias
        return logit.reshape(logit.shape[0], -1)
