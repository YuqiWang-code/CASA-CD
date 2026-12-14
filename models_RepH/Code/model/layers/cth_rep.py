# -*- coding: utf-8 -*-
"""CTH-Rep modules: cross-time hyperbolic metric + foldable local re-parameterization.

Two native encoder levels are lifted group-wise to the Lorentz model (or kept
Euclidean), both dates go through the *same* local map, and the invariant
squared distance d^2 feeds a zero-initialised 1x1 evidence head:

    C   = log1p(d^2 / s_l^2)                       [B, G, H, W]
    F'  = F_TAR + W_c C                            [B, 64, H, W]

Deployment folds every branch into one structural kernel per group and one
generator per group (45 coefficients per group: 9 kernel + 8 b + 28 Omega),
which is the same function family as the training-time sum (CTH-Fold).
"""
from __future__ import annotations

import torch
from torch import nn

from model.layers.cth_geometry import (
    CTHGeometryLevel,
    apply_spatial_kernel,
    euclid_update,
    lift_grouped,
    local_update,
    low_rank_parts,
    omega_from_upper,
    squared_distance_stable,
)

D = 8
LEVELS = {1: dict(channels=32, groups=4), 2: dict(channels=96, groups=12)}
FAMILY = {"e": "e", "h": "h"}


def _level_forward(fa, fb, kernel, b, om, family, scale, evidence):
    """Shared train/deploy computation for one level."""
    B, C, H, W = fa.shape
    G = b.shape[0]
    za = (fa.view(B, G, D, H, W)) * scale
    zb = (fb.view(B, G, D, H, W)) * scale
    if family == "h":
        Xa = lift_grouped(za)
        Xb = lift_grouped(zb)
        Ya = local_update(Xa, apply_spatial_kernel(Xa, kernel), b, om)
        Yb = local_update(Xb, apply_spatial_kernel(Xb, kernel), b, om)
        d2 = squared_distance_stable(Ya, Yb)
    else:
        za2 = euclid_update(za, apply_spatial_kernel(za, kernel), b, om)
        zb2 = euclid_update(zb, apply_spatial_kernel(zb, kernel), b, om)
        d2 = ((za2 - zb2) ** 2).sum(dim=2, keepdim=True)
    Cm = torch.log1p(d2 / (scale * scale).clamp_min(1e-12)).squeeze(2)
    return evidence(Cm), d2


class CTHMetricLevel(nn.Module):
    """Training-time level: re-parameterizable geometry + zero-init evidence."""

    def __init__(self, channels: int, groups: int, family: str, spatial: str,
                 scale: float = 1.0, dim: int = 64):
        super().__init__()
        assert channels == groups * D
        assert spatial in ("fixed", "plain", "rep")
        self.channels, self.groups = channels, groups
        self.family = family
        self.spatial_kind = "none" if spatial == "fixed" else spatial
        self.geo = CTHGeometryLevel(groups=groups, family=family,
                                    spatial=self.spatial_kind)
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.evidence = nn.Conv2d(groups, dim, 1, bias=False)
        nn.init.zeros_(self.evidence.weight)

    def forward(self, fa: torch.Tensor, fb: torch.Tensor):
        kernel = self.geo.spatial_kernel()
        b, om = self.geo.parts()
        return _level_forward(fa, fb, kernel, b, om, self.family,
                              self.scale, self.evidence)

    # -- folding -----------------------------------------------------------
    def folded(self):
        return dict(kernel=self.geo.spatial_kernel().detach().clone(),
                    b=self.geo.parts()[0].detach().clone(),
                    om=self.geo.parts()[1].detach().clone(),
                    scale=self.scale.detach().clone(),
                    evidence_weight=self.evidence.weight.detach().clone())

    def trainable_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def deploy_count(self) -> int:
        g = self.groups
        return g * (9 + D + len(range(D * (D - 1) // 2))) + g * 64


class CTHDeployLevel(nn.Module):
    """Compact deployed level: buffers only, same function as the folded sum."""

    def __init__(self, folded: dict, channels: int, groups: int, family: str,
                 spatial: str, dim: int = 64):
        super().__init__()
        self.channels, self.groups, self.family = channels, groups, family
        self.spatial_kind = "none" if spatial == "fixed" else spatial
        self.register_buffer("kernel", folded["kernel"].clone())
        self.register_buffer("b", folded["b"].clone())
        self.register_buffer("om", folded["om"].clone())
        self.register_buffer("scale", folded["scale"].clone())
        weight = folded["evidence_weight"]
        self.evidence = nn.Conv2d(groups, dim, 1, bias=False,
                                  dtype=weight.dtype, device=weight.device)
        with torch.no_grad():
            self.evidence.weight.copy_(folded["evidence_weight"])

    def forward(self, fa: torch.Tensor, fb: torch.Tensor):
        return _level_forward(fa, fb, self.kernel, self.b, self.om,
                              self.family, self.scale, self.evidence)


class MultiScaleCTH(nn.Module):
    """CTH attached to TAR levels 2 and 3 (32ch@32^2 and 96ch@16^2)."""

    def __init__(self, arm: str, scales=None, dim: int = 64):
        super().__init__()
        assert arm in ARMS, f"unknown CTH arm: {arm}"
        cfg = ARMS[arm]
        self.arm = arm
        self.family, self.spatial = cfg["family"], cfg["spatial"]
        self.scales = dict(scales or {})
        self.levels = nn.ModuleDict()
        for index, spec in LEVELS.items():
            key = str(index)
            self.levels[key] = CTHMetricLevel(
                spec["channels"], spec["groups"], self.family, self.spatial,
                scale=float(self.scales.get(str(index), self.scales.get(index, 1.0))),
                dim=dim)

    def forward(self, pre_feats, post_feats):
        """pre/post: encoder features [1:] (24,32,96,320) -> four deltas."""
        deltas = [None, None, None, None]
        for index in LEVELS:
            key = str(index)
            fa, fb = pre_feats[index], post_feats[index]
            deltas[index], _ = self.levels[key](fa, fb)
        return deltas

    def switch_to_deploy(self):
        for key, level in list(self.levels.items()):
            folded = level.folded()
            spec = LEVELS[int(key)]
            self.levels[key] = CTHDeployLevel(
                folded, spec["channels"], spec["groups"], level.family,
                level.spatial_kind)
        return self

    def assets(self) -> dict:
        train = sum(sum(p.numel() for p in m.parameters()) for m in self.levels.values()
                    if isinstance(m, CTHMetricLevel))
        deploy = sum((m.deploy_count() if isinstance(m, CTHMetricLevel)
                      else sum(b.numel() for b in m.buffers()) + m.evidence.weight.numel())
                     for m in self.levels.values())
        return dict(train_params=train, deploy_params=deploy,
                    compact_geometry=sum(m.groups * 45 for m in self.levels.values()))


ARMS = {
    "none": None,
    "e-metric-fixed": dict(family="e", spatial="fixed"),
    "h-metric-fixed": dict(family="h", spatial="fixed"),
    "e-metric-plain": dict(family="e", spatial="plain"),
    "h-metric-plain": dict(family="h", spatial="plain"),
    "e-metric-rep": dict(family="e", spatial="rep"),
    "h-metric-rep": dict(family="h", spatial="rep"),
}
