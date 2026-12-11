"""H-TAR / E-TAR: shared dual-phase projection and the gated geometric change.

Design document (RepH_1.md §5): each scale projects both phases with a shared
1x1 W into 64 spatial dims, splits them into 8 groups of 8 and lifts to the
Lorentz hyperboloid.  The temporal branch takes the geodesic midpoint M and the
tangent half-difference C = (B-A)/2, boosts C from the frame of M to O, forms
the gated change T = L(g*v) with g in (1,2) from the content gate, and hands T
to the local geometric re-parameterization (LGR) before the unchanged DCR.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from model.layers.lgr_geometry import (lift_grouped, spatial_readout, LGRPlain, LGRRep,
                                       LGRDeploy, ELGRPlain, ELGRRep, ELGRDeploy, boost_spatial)


class _Gate(nn.Module):
    """Per-group content gate reading [spatial(M) 8, a, a^2] (10 inputs)."""

    def __init__(self, groups=8):
        super().__init__()
        self.groups = groups
        self.weight = nn.Parameter(torch.zeros(groups, 10))
        self.bias = nn.Parameter(torch.zeros(groups))

    def forward(self, m: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        m_mean = m.mean(dim=(0, 2, 3, 4))          # [G]
        a_mean = a.mean(dim=(0, 2, 3))             # [G]
        q_mean = (a * a).mean(dim=(0, 2, 3))       # [G]
        logits = (self.weight[:, :8] * m_mean.unsqueeze(1)).sum(dim=1) + \
            self.weight[:, 8] * a_mean + self.weight[:, 9] * q_mean + self.bias
        return 1.0 + torch.sigmoid(logits)         # [G] in (1,2)


class HyperTARScale(nn.Module):
    """One scale of H-TAR.

    Consumes grouped spatial feature maps [B,G,8,H,W] and returns the fused
    Lorentz points [B,G,9,H,W].
    """

    def __init__(self, dim=64, groups=8):
        super().__init__()
        assert dim == groups * 8
        self.groups = groups
        self.gate = _Gate(groups)

    @staticmethod
    def split_groups(z: torch.Tensor, groups: int):
        B, C, H, W = z.shape
        return z.reshape(B, groups, 8, H, W)

    def _points(self, za: torch.Tensor, zb: torch.Tensor):
        Xa = lift_grouped(za)
        Xb = lift_grouped(zb)
        Mraw = Xa + Xb
        q = (Mraw[:, :, :1] ** 2 - (Mraw[:, :, 1:] ** 2).sum(dim=2, keepdim=True))
        Mn = Mraw / torch.sqrt(q.clamp_min(1e-12))
        C = 0.5 * (Xb - Xa)                      # tangent vector at Mn
        v = boost_spatial(Mn, C)                 # [B,G,8,H,W]
        a = v.norm(dim=2)                        # [B,G,H,W]
        g = self.gate(Mn[:, :, 1:], a).view(1, -1, 1, 1, 1)
        return Mn, v, a, g

    def forward(self, za: torch.Tensor, zb: torch.Tensor):
        M, v, a, g = self._points(za, zb)
        T = lift_grouped(g * v)                  # origin-frame Lorentz point
        return T, dict(a=a, g=g.squeeze(), v=v, M=M)


class ETARScale(HyperTARScale):
    """Same topology in Euclidean space: M=(A+B)/2, v=(B-A)/2, T=g*v."""

    def forward(self, za: torch.Tensor, zb: torch.Tensor):
        M = 0.5 * (za + zb)
        v = 0.5 * (zb - za)
        a = v.norm(dim=2)
        g = self.gate(M, a).view(1, -1, 1, 1, 1)
        T = g * v
        return T, dict(a=a, g=g.squeeze(), v=v, M=M)


class MultiScaleHyperTAR(nn.Module):
    """Four-scale shared-W TAR followed by LGR/ELGR (H or E family).

    `forward(features_a, features_b)` returns a list of [B,64,H_i,W_i] fused
    maps, matching the list contract of `MultiScaleTAR`.
    """

    def __init__(self, encoder_dims=(24, 32, 96, 320), dim=64, variant="h",
                 mode="rep", rms=False, groups=8):
        super().__init__()
        self.variant = variant
        self.mode = mode
        self.groups = groups
        self.proj = nn.ModuleList(nn.Conv2d(c, dim, 1, bias=False) for c in encoder_dims)
        for m in self.proj:
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            m.weight.data = m.weight.data * (1.0 / math.sqrt(2.0))
        if variant == "h":
            self.tar_scales = nn.ModuleList(HyperTARScale(dim, groups) for _ in encoder_dims)
            if mode == "plain":
                self.lgr = nn.ModuleList(LGRPlain(groups) for _ in encoder_dims)
            else:
                self.lgr = nn.ModuleList(LGRRep(groups, rms=rms) for _ in encoder_dims)
        elif variant == "e":
            self.tar_scales = nn.ModuleList(ETARScale(dim, groups) for _ in encoder_dims)
            if mode == "plain":
                self.lgr = nn.ModuleList(ELGRPlain(groups) for _ in encoder_dims)
            else:
                self.lgr = nn.ModuleList(ELGRRep(groups) for _ in encoder_dims)
        else:
            raise ValueError(f"unknown TAR variant: {variant}")
        self.deploy = False

    def forward(self, features_a, features_b):
        fused = []
        for i, (fa, fb) in enumerate(zip(features_a, features_b)):
            za = self.proj[i](fa)
            zb = self.proj[i](fb)
            zag = HyperTARScale.split_groups(za, self.groups)
            zbg = HyperTARScale.split_groups(zb, self.groups)
            T, _ = self.tar_scales[i](zag, zbg)
            if self.variant == "h":
                fused.append(spatial_readout(self.lgr[i](T)))
            else:
                Y = self.lgr[i](lift_grouped(T))
                fused.append(Y[:, :, 1:].reshape(Y.shape[0], self.groups * 8,
                                                 Y.shape[3], Y.shape[4]))
        return fused

    def switch_to_deploy(self):
        cls = LGRDeploy if self.variant == "h" else ELGRDeploy
        self.lgr = nn.ModuleList(cls(self.groups, kernel=blk.deploy_kernel().detach().clone())
                                 for blk in self.lgr)
        self.deploy = True
        return self
