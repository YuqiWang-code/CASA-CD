"""RepH v8 midpoint-tangent TAR: content/difference decoupling with foldable
structural re-parameterization.

This is the reference implementation from the RepH v8 design document
(``docs/temporary/RepH/RepH_v8_双曲结构重参数化复盘与中点切向场方案.md``,
section 6.2).  It is used by :class:`model.str_tar.MultiScaleTAR` for the
``cg_mid_*`` variants, which replace the second scale of the change-gate TAR.

Geometry, per position and per group of 8 channels:
  * the two dates are lifted after a shared scale ``lambda``; ``M`` is the
    geodesic midpoint, ``V`` the half difference, ``s = -<V,V>`` and
    ``R = V / sqrt(lambda^2 + s)`` is the tangent vector;
  * ``Z_{i,d} = w_ij (P_{j->i} R_j - R_i)`` with the hyperbolic weight
    ``w_ij = 2 / (1 + <M_i, M_j>)``; ``family="h"`` parallels-transports
    ``R_j`` directly, ``"via_o"`` shares the same weight without transport,
    ``"e"`` is the Euclidean control (chordal weight);
  * the spatial branches are a free kernel ``k`` (8 offsets), an antipodal
    gain ``eta`` (4 opposite pairs) and a ring gain ``alpha`` (1); deployment
    folds ``eta`` and ``alpha`` into ``k`` exactly;
  * the read-out uses the radial part ``|r|`` and the local contrast
    ``-r * u`` where ``u`` is the spatial part of the boosted tangent sum.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers.lgr_geometry import boost_spatial, mink_inner
from model.layers.mcs_geometry import midpoint_half_displacement
from model.str_dcr import RepLocalBlock

__all__ = ["fields", "offsets", "increments", "TangentRep", "MidpointTARStage",
           "MID_FAMILIES", "MID_VARIANTS"]

MID_FAMILIES = ("e", "h", "via_o")
# --tar-variant name -> (family, rep)
MID_VARIANTS = {
    "cg_mid_e_plain": ("e", False),
    "cg_mid_e_rep": ("e", True),
    "cg_mid_h_plain": ("h", False),
    "cg_mid_h_rep": ("h", True),
    "cg_mid_o_rep": ("via_o", True),
}


def fields(p, q, scale, family):
    """Midpoint geometry of two [N, C, H, W] features (C divisible by 8)."""
    n, c, h, w = p.shape
    if c % 8 != 0:
        raise ValueError(f"feature channels must be divisible by 8, got {c}")
    if not torch.is_tensor(scale):
        scale = torch.as_tensor(float(scale), dtype=p.dtype, device=p.device)
    a, b = [x.reshape(n, c // 8, 8, h, w) * scale for x in (p, q)]
    if family == "e":
        m, v = (a + b) / 2, (b - a) / 2
        r = v / (scale.square() + v.square().sum(2, True)).sqrt()
        return m, m / scale, r, r
    v, aux = midpoint_half_displacement(a, b, return_diag=True)
    m = torch.cat((aux["mt"], aux["mz"]), 2)
    den = (scale.square() + v.square().sum(2, True)).sqrt()
    r = v / den
    R = torch.cat((aux["dt"], b - a), 2) / (2 * den)
    return m, aux["mz"] / scale, r, R


# order: (top-left, top, top-right, left, bottom-right, bottom, bottom-left, right)
_OFFSET_INDEX = ((0, 0), (0, 1), (0, 2), (1, 0), (2, 2), (2, 1), (2, 0), (1, 2))


def offsets(x):
    n, g, d, h, w = x.shape
    z = F.pad(x.flatten(1, 2), (1, 1, 1, 1), mode="replicate")
    for i, j in _OFFSET_INDEX:
        yield z[:, :, i:i + h, j:j + w].reshape(n, g, d, h, w)


def increments(m, r, R, family):
    """Per-neighbour tangent differences Z_{i,d} (generator)."""
    x = R if family == "h" else r
    for y, v in zip(offsets(m), offsets(x)):
        if family == "e":
            weight = 1 / (1 + (y - m).square().sum(2, True) / 4)
        else:
            den = 1 + mink_inner(y, m)
            weight = 2 / den
            if family == "h":
                v = v - mink_inner(m, v) / den * (y + m)
        yield weight * (v - x)


class TangentRep(nn.Module):
    """Foldable spatial mixing of the eight neighbouring tangent increments."""

    def __init__(self, groups, rep=True):
        super().__init__()
        self.groups = groups
        self.k = nn.Parameter(torch.full((groups, 8), 1 / 16))
        if rep:
            self.eta = nn.Parameter(torch.zeros(groups, 4))
            self.alpha = nn.Parameter(torch.zeros(groups, 1))

    def forward(self, edges):
        z = list(edges)
        if len(z) != 8:
            raise ValueError("TangentRep expects eight neighbour increments")

        def mix(seq, w):
            return sum(x * w[None, :, i, None, None, None]
                       for i, x in enumerate(seq))

        out = mix(z, self.k)
        if hasattr(self, "eta"):
            pairs = [(z[i] + z[i + 4]) / math.sqrt(2) for i in range(4)]
            out = out + mix(pairs, self.eta)
            out = out + self.alpha[None, :, :, None, None] * (sum(z) / math.sqrt(8))
        return out

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, "eta"):
            k = self.k.double() + self.eta.double().repeat(1, 2) / math.sqrt(2)
            self.k.copy_(k + self.alpha.double() / math.sqrt(8))
            del self.eta, self.alpha
        return self


class MidpointTARStage(nn.Module):
    """Second-scale TAR stage: midpoint content stream + tangent difference stream."""

    def __init__(self, scale, family="h", rep=True):
        super().__init__()
        if family not in MID_FAMILIES:
            raise ValueError(f"unknown midpoint family: {family}")
        if float(scale) <= 0:
            raise ValueError(f"midpoint scale must be positive, got {scale}")
        self.family = family
        self.rep = bool(rep)
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.content = nn.Sequential(nn.Conv2d(64, 64, 1, bias=False),
                                     nn.BatchNorm2d(64), nn.SiLU())
        self.difference = nn.Conv2d(64, 64, 1, bias=False)
        self.gate = nn.Conv2d(96, 64, 1, bias=False)
        self.pt = TangentRep(4, rep)
        self.block = RepLocalBlock(64)

    def forward(self, P, Q):
        def norm(x):
            return x / F.avg_pool2d(x.abs(), 7, 1, 3).clamp_min(1e-3)

        m, mid, r, R = fields(norm(P), norm(Q), self.scale, self.family)
        C = self.content(torch.cat(((P + Q) / 2, mid.flatten(1, 2)), 1))
        z = self.pt(increments(m, r, R, self.family))
        z = boost_spatial(m, z) if self.family == "h" else z
        A, B = r.abs().flatten(1, 2), (-r * z).flatten(1, 2)
        D = self.difference(torch.cat((A, B), 1))
        G = 2 * self.gate(torch.cat((D, A), 1)).sigmoid()
        return self.block(C * G + D), D

    def switch_to_deploy(self):
        self.pt.switch_to_deploy()
        self.block.switch_to_deploy()
        return self
