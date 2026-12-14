# -*- coding: utf-8 -*-
"""Midpoint-Centered Strain (MCS) as a foldable structural re-parameterization.

Per native encoder level the two dates are lifted group-wise (d=8, groups
4 and 12), a geometric midpoint frame is built and the relative half
displacement v is deformed by a symmetric matrix W:

    plain:  W = I + S0
    rep:    W = I + S0 + alpha a a^T          (rank-1, both a and alpha learned)
    fixed:  W = I                             (no geometry parameters at all)

The invariant readout is the pair functional D_H = 4 asinh^2(|W v|) fed to a
zero-initialised 1x1 evidence head; the deployed level folds S0 / alpha a a^T
into a single W* and performs one 8x8 matmul per group.  Fixed/plain/rep share
the same deployed function family; rep only changes the training-time
parameterisation.
"""
from __future__ import annotations

import torch
from torch import nn

from model.layers.mcs_geometry import (
    D,
    apply_sym,
    d2_from_q,
    full_matrix,
    midpoint_half_displacement,
    sym_from_upper,
)

LEVELS = {1: dict(channels=32, groups=4), 2: dict(channels=96, groups=12)}

ARMS = {
    "mcs-e-fixed": dict(family="e", mode="fixed", readout="quadratic"),
    "mcs-h-fixed": dict(family="h", mode="fixed", readout="hyperbolic"),
    "mcs-e-plain": dict(family="e", mode="plain", readout="quadratic"),
    "mcs-h-plain": dict(family="h", mode="plain", readout="hyperbolic"),
    "mcs-e-rep": dict(family="e", mode="rep", readout="quadratic"),
    "mcs-h-rep": dict(family="h", mode="rep", readout="hyperbolic"),
    # conditional mechanism controls (2x2 readout probe); only run if needed
    "mcs-e-softread-plain": dict(family="e", mode="plain", readout="hyperbolic"),
    "mcs-h-chord-plain": dict(family="h", mode="plain", readout="quadratic"),
}


def readout_d2(q: torch.Tensor, readout: str) -> torch.Tensor:
    """q = |u|^2 -> squared distance readout."""
    if readout == "hyperbolic":
        return d2_from_q(q)
    if readout == "quadratic":
        return 4.0 * q
    raise ValueError(f"unknown MCS readout: {readout}")


class MCSMetricLevel(nn.Module):
    """Training-time MCS level (fixed / plain / rep) for one encoder level."""

    def __init__(self, channels: int, groups: int, family: str, mode: str,
                 readout: str, scale: float = 1.0, dim: int = 64):
        super().__init__()
        if family not in ("e", "h"):
            raise ValueError(family)
        if mode not in ("fixed", "plain", "rep"):
            raise ValueError(mode)
        if readout not in ("hyperbolic", "quadratic"):
            raise ValueError(readout)
        self.channels, self.groups, self.family = channels, groups, family
        self.mode, self.readout = mode, readout
        self.register_buffer("scale", torch.tensor(float(scale)))
        if mode in ("plain", "rep"):
            self.upper = nn.Parameter(torch.zeros(groups, D * (D + 1) // 2))
        else:
            self.upper = None
        if mode == "rep":
            a = torch.zeros(groups, D)
            # deterministic non-zero unit a, local generator only
            g = torch.Generator().manual_seed(20261214 + groups)
            a = torch.randn(groups, D, generator=g)
            a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
            self.a = nn.Parameter(a)
            self.alpha = nn.Parameter(torch.zeros(groups))
        else:
            self.a = None
            self.alpha = None
        self.evidence = nn.Conv2d(groups, dim, 1, bias=False)
        nn.init.zeros_(self.evidence.weight)

    # -- shared math -------------------------------------------------------
    def _displacement(self, fa, fb):
        B, C, H, W = fa.shape
        za = fa.view(B, self.groups, D, H, W) * self.scale
        zb = fb.view(B, self.groups, D, H, W) * self.scale
        if self.family == "h":
            return midpoint_half_displacement(za, zb)
        return 0.5 * (zb - za)

    def _deform(self, v):
        if self.mode == "fixed":
            return v
        u = v + apply_sym(sym_from_upper(self.upper), v)
        if self.mode == "rep":
            a = self.a.view(1, self.groups, D, 1, 1)
            u = u + self.alpha.view(1, self.groups, 1, 1, 1) * a * (a * v).sum(2, keepdim=True)
        return u

    def forward(self, fa, fb, return_diag: bool = False):
        v = self._displacement(fa, fb)
        u = self._deform(v)
        q = u.square().sum(dim=2)
        d2 = readout_d2(q, self.readout)
        c = torch.log1p(d2 / self.scale.square().clamp_min(1e-12))
        delta = self.evidence(c)
        if return_diag:
            return delta, dict(v=v, u=u, q=q, d2=d2)
        return delta

    # -- re-parameterization ----------------------------------------------
    def full_w(self) -> torch.Tensor:
        if self.mode == "fixed":
            return torch.eye(D, device=self.scale.device, dtype=self.scale.dtype).unsqueeze(0)
        return full_matrix(self.upper, self.a if self.mode == "rep" else
                           torch.zeros(self.groups, D, device=self.upper.device,
                                       dtype=self.upper.dtype),
                           self.alpha if self.mode == "rep" else
                           torch.zeros(self.groups, device=self.upper.device,
                                       dtype=self.upper.dtype))

    def deploy_level(self) -> "MCSDeployLevel":
        dtype = self.evidence.weight.dtype
        w = None if self.mode == "fixed" else self.full_w().detach().clone()
        level = MCSDeployLevel(self.channels, self.groups, self.family, self.readout,
                               float(self.scale.detach().cpu()), w)
        level.to(device=self.evidence.weight.device, dtype=dtype)
        if w is not None:
            level.w = w.to(dtype=dtype)
        level.evidence.weight.data.copy_(self.evidence.weight.data)
        return level

    def assets(self) -> dict:
        geom = 0 if self.mode == "fixed" else self.upper.numel()
        train = geom + (self.a.numel() + self.alpha.numel() if self.mode == "rep" else 0)
        return dict(groups=self.groups, mode=self.mode, family=self.family,
                    geometry_parameters=geom, rep_parameters=train - geom,
                    trainable_geometry=train, evidence=self.evidence.weight.numel())


class MCSDeployLevel(nn.Module):
    """Deployment level: one folded W* (or identity) + evidence head."""

    def __init__(self, channels: int, groups: int, family: str, readout: str,
                 scale: float, w: torch.Tensor | None):
        super().__init__()
        self.channels, self.groups, self.family = channels, groups, family
        self.readout = readout
        self.register_buffer("scale", torch.tensor(float(scale)))
        if w is None:
            self.register_buffer("w", torch.zeros(0))
            self.fixed = True
        else:
            self.register_buffer("w", w)
            self.fixed = False
        self.evidence = nn.Conv2d(groups, 64, 1, bias=False)

    def forward(self, fa, fb):
        B, C, H, W = fa.shape
        za = fa.view(B, self.groups, D, H, W) * self.scale
        zb = fb.view(B, self.groups, D, H, W) * self.scale
        v = midpoint_half_displacement(za, zb) if self.family == "h" else 0.5 * (zb - za)
        u = v if self.fixed else apply_sym(self.w, v)
        q = u.square().sum(dim=2)
        d2 = readout_d2(q, self.readout)
        c = torch.log1p(d2 / self.scale.square().clamp_min(1e-12))
        return self.evidence(c)


class MultiScaleMCS(nn.Module):
    """MCS on encoder levels 1 and 2, injected as residuals into TAR outputs."""

    def __init__(self, arm: str, scales: dict | None = None):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown --mcs-arm: {arm}")
        cfg = ARMS[arm]
        self.arm = arm
        self.levels = nn.ModuleDict()
        for idx, spec in LEVELS.items():
            key = str(idx)
            s = 1.0
            if scales:
                if key not in scales:
                    raise ValueError(f"MCS scale file lacks level {key}")
                s = float(scales[key])
            self.levels[key] = MCSMetricLevel(spec["channels"], spec["groups"],
                                              cfg["family"], cfg["mode"],
                                              cfg["readout"], scale=s)

    def forward(self, features_a, features_b):
        out = [None, None, None, None]
        for idx, key in zip((1, 2), ("1", "2")):
            out[idx] = self.levels[key](features_a[idx], features_b[idx])
        return out

    def switch_to_deploy(self):
        for key in list(self.levels.keys()):
            self.levels[key] = self.levels[key].deploy_level()
        return self

    def assets(self) -> dict:
        return {key: level.assets() for key, level in self.levels.items()}

    def deploy_assets(self) -> dict:
        total = 0
        for key, level in self.levels.items():
            w = 0 if getattr(level, "fixed", False) else level.w.numel()
            total += w + level.evidence.weight.numel()
        return dict(deploy_coefficients=total + 2)  # + two fixed scale buffers
