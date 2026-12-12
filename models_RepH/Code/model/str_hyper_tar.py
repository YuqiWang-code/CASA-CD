"""H-TAR v2 / E-TAR v2: content-preserving symmetric dual-phase fusion (RepH v2).

Per scale the two phases share one unbiased 1x1 projection W_s.  With grouped
points A = L(z_A), B = L(z_B) the module computes

    M = N_L(A + B)                        # geodesic midpoint (content base)
    v = [B_M (B-A)/2]_space               # half-difference, ||v|| = sinh(d/2)
    D = |v| (elementwise)                 # swap-symmetric change code
    g = 1 + sigmoid(w^T [M_s, ||v||, ||v||^2] + b)   # per position, per group
    Y = B_M^{-1} L(g D)                   # full Lorentz point, not a log vector

The Euclidean twin uses m=(zA+zB)/2, v=(zB-zA)/2, Y = m + g*|v|.  The local
geometric re-parameterisation (LGR/ELGR v2) is applied to the full point Y.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from model.layers.lgr_geometry import (
    boost_spatial, build_local, inverse_boost, lift_grouped, normalize_future,
    spatial_readout)


class PixelGroupGate(nn.Module):
    """Per-position, per-group gate reading [M_s (d), a, a^2]; g in (1,2)."""

    def __init__(self, groups: int = 8, d: int = 8):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(groups, d + 2))
        self.bias = nn.Parameter(torch.zeros(groups))

    def forward(self, m: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # m [B,G,d,H,W], a [B,G,H,W]
        feat = torch.cat([m, a.unsqueeze(2), a.square().unsqueeze(2)], dim=2)
        logits = (feat * self.weight[None, :, :, None, None]).sum(dim=2)
        logits = logits + self.bias[None, :, None, None]
        return (1.0 + logits.sigmoid()).unsqueeze(2)


class HyperTARScale(nn.Module):
    """One scale of H-TAR v2 (or E-TAR v2 when euclid=True)."""

    def __init__(self, in_ch: int, dim: int = 64, groups: int = 8,
                 local: nn.Module | None = None, euclid: bool = False):
        super().__init__()
        assert dim % groups == 0
        self.groups = groups
        self.d = dim // groups
        self.euclid = euclid
        self.proj = nn.Conv2d(in_ch, dim, 1, bias=False)
        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out")
        self.gate = PixelGroupGate(groups, self.d)
        self.local = local

    def _grouped(self, z: torch.Tensor) -> torch.Tensor:
        B, C, H, W = z.shape
        return z.reshape(B, self.groups, C // self.groups, H, W)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        za, zb = self.proj(a), self.proj(b)
        zag, zbg = self._grouped(za), self._grouped(zb)
        if self.euclid:
            m = 0.5 * (zag + zbg)
            v = 0.5 * (zbg - zag)
            aa = v.norm(dim=2)
            g = self.gate(m, aa)
            Y = m + g * v.abs()
        else:
            XA, XB = lift_grouped(zag), lift_grouped(zbg)
            M = normalize_future(XA + XB)
            v = boost_spatial(M, 0.5 * (XB - XA))
            aa = torch.linalg.vector_norm(v, dim=2)
            g = self.gate(M[:, :, 1:], aa)
            Y = inverse_boost(M, lift_grouped(g * v.abs()))
        if self.local is not None:
            Y = self.local(Y)
        return Y


class MultiScaleHyperTAR(nn.Module):
    """Four-scale shared-W TAR v2 followed by LGR/ELGR v2.

    `forward(features_a, features_b)` returns a list of [B,64,H_i,W_i] spatial
    feature maps, matching the MultiScaleTAR contract used by CASANet.
    """

    def __init__(self, encoder_dims=(24, 32, 96, 320), dim: int = 64,
                 groups: int = 8, family: str = "h", kind: str = "id",
                 rms: str | None = None, dc: bool = False):
        super().__init__()
        assert family in ("h", "e")
        self.family = family
        self.kind = kind
        self.groups = groups
        self.dim = dim
        local_cls = None
        scales = []
        for in_ch in encoder_dims:
            local = build_local(family, kind, groups=groups, d=dim // groups,
                                rms=rms, dc=dc) if kind != "id" else None
            scales.append(HyperTARScale(in_ch, dim, groups, local, euclid=(family == "e")))
        self.scales = nn.ModuleList(scales)
        self.deploy = False

    def forward(self, features_a, features_b):
        fused = []
        for scale, fa, fb in zip(self.scales, features_a, features_b):
            Y = scale(fa, fb)
            if self.family == "e":
                B, G, d, H, W = Y.shape
                fused.append(Y.reshape(B, G * d, H, W))
            else:
                fused.append(spatial_readout(Y))
        return fused

    def switch_to_deploy(self):
        for scale in self.scales:
            if scale.local is not None:
                scale.local = scale.local.to_deploy()
        self.deploy = True
        return self

    def kernel_parameters(self):
        out = []
        for scale in self.scales:
            if scale.local is not None and hasattr(scale.local, "kernel_parameters"):
                out.extend(scale.local.kernel_parameters())
        return out
