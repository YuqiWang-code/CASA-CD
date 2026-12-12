# -*- coding: utf-8 -*-
"""Lorentz Strain (RepH v5): fixed-scale metric perturbation in tangent space.

Convention (same as lgr_geometry): a spatial field z [B,G,d,H,W] lifts to
X = (sqrt(1+|z|^2), z) [B,G,9,H,W] with q(X) = -1 (time first).

A strain layer adds an ambient signal built from the spatial field

    S = (0, s * Conv_replicate(z) + Omega z + b * t + D z)

with a fixed, pre-calibrated scale s (buffer, never learned), Omega antisym-
metric and b the translation part of the Lorentz algebra, D = diag(0, T) with
T symmetric (Strain-Diag: T diagonal; Strain-Sym: full T; TRep: T0 + a a^T).

Then the exact tangent projection and retraction are used:

    V = P_X(S)            (spatial part V_z = S_z + t^2 a z, a = <z, S_z>)
    Y = sqrt(1 + |V|^2) X + V

which keeps Y on the hyperboloid. The Euclidean family (E) applies the same
linear perturbation directly in z. Folding sums the branch kernels, algebras
and strains, so train and deploy compute the same function.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers.lgr_geometry import (
    fold_kernels,
    mink_inner,
    project_tangent,
    retract,
    shared_group_conv,
    spatial_readout,
)

_D = 8  # RepH grouped lift dimension (fixed by the architecture)
_OMEGA_PARAMS = _D * (_D - 1) // 2
_SYM_N = _D * (_D + 1) // 2


def _zero_sum_kernel_stub(free: torch.Tensor) -> torch.Tensor:
    k = torch.zeros(free.shape[0], 1, 3, 3, dtype=free.dtype, device=free.device)
    k[:, 0, 1, 1] = free
    return k


def calibrate_scale(feats: torch.Tensor, q: float = 0.95) -> float:
    norms = torch.linalg.vector_norm(feats.reshape(feats.shape[0], -1), dim=1)
    return float(min(1.0, 2.0 / (torch.quantile(norms, q).item() + 1e-8)))


def omega_from_upper(upper: torch.Tensor) -> torch.Tensor:
    G = upper.shape[0]
    omega = upper.new_zeros(G, _D, _D)
    idx = torch.triu_indices(_D, _D, 1)
    omega[:, idx[0], idx[1]] = upper[:, : idx[0].numel()]
    omega = omega - omega.transpose(1, 2)
    return omega


def diag_from_vector(v: torch.Tensor) -> torch.Tensor:
    return torch.diag_embed(v)


def sym_from_upper(upper: torch.Tensor) -> torch.Tensor:
    G = upper.shape[0]
    T = torch.zeros(G, _D, _D, dtype=upper.dtype, device=upper.device)
    idx = torch.triu_indices(_D, _D, 0)
    T[:, idx[0], idx[1]] = upper
    T = 0.5 * (T + T.transpose(1, 2))
    return T


def _strain_update(X, S_spatial, b, om, T, scale):
    """Closed-form projection + retraction for spatial-only perturbation."""
    t = X[:, :, :1]
    z = X[:, :, 1:]
    sp = 0.0 if S_spatial is None else S_spatial
    u0 = sp * scale + torch.einsum("gij,bgjhw->bgihw", om, z) + b[None, :, :, None, None] * t
    u0 = u0 + torch.einsum("gij,bgjhw->bgihw", T, z) * (scale * scale)
    a = (z * u0).sum(2, keepdim=True)              # a = <z, S_z>
    u = u0 + a * z                                 # V_z (unit speed: t = 1)
    st = X[:, :, :1]                               # s = X_time
    vt = a * st                                    # V_t = a s
    vv = (u * u).sum(2, keepdim=True) - vt * vt   # -<V,V> in q=+1 convention
    g = torch.sqrt((1.0 + vv).clamp_min(1e-12))
    yt = g * st + vt
    yz = g * z + u
    return torch.cat([yt, yz], dim=2)


class StrainLocal(nn.Module):
    """One Strain layer, H or E family, all parameters per group."""

    def __init__(self, d=8, groups=8, family="h", strain="diag", trep=False,
                 scale=0.1, dtype=None, device=None):
        super().__init__()
        self.d, self.groups, self.family = d, groups, family
        self.strain, self.trep = strain, trep
        fac = dict(dtype=dtype, device=device)
        self.free = nn.Parameter(torch.zeros(groups, **fac))
        self.b = nn.Parameter(torch.zeros(groups, _D, **fac))
        self.upper = nn.Parameter(torch.zeros(groups, _OMEGA_PARAMS, **fac))
        if strain == "diag":
            self.t_diag = nn.Parameter(torch.zeros(groups, _D, **fac))
        else:
            self.t_sym = nn.Parameter(torch.zeros(groups, _SYM_N, **fac))
        if trep:
            self.t_rep = nn.Parameter(torch.zeros(groups, _D, **fac))
            self.t_alpha = nn.Parameter(torch.zeros(groups, **fac))
        self.register_buffer("scale", torch.tensor(float(scale), **fac))

    # -- parameters -----------------------------------------------------
    def _kernel(self) -> torch.Tensor:
        return _zero_sum_kernel_stub(self.free)

    def _T(self) -> torch.Tensor:
        if self.strain == "diag":
            T = diag_from_vector(self.t_diag)
        else:
            T = sym_from_upper(self.t_sym)
        if self.trep:
            a = torch.zeros(self.groups, _D, dtype=T.dtype, device=T.device)
            a[:, 1:] = self.t_rep[:, 1:]
            T = T + self.t_alpha[:, None, None] * (a[:, :, None] * a[:, None, :])
        return T

    def train_input(self):
        return "h" if self.family == "h" else "e"

    def forward(self, x):
        if self.family == "h":
            X = x
            S = shared_group_conv(X[:, :, 1:], self._kernel())
            Y = _strain_update(X, S, self.b, omega_from_upper(self.upper),
                               self._T(), self.scale)
            return Y
        z = x
        S = shared_group_conv(z, self._kernel()) * self.scale
        S = S + torch.einsum("gij,bgjhw->bgihw", omega_from_upper(self.upper), z)
        S = S + self.b[None, :, :, None, None]
        S = S + torch.einsum("gij,bgjhw->bgihw", self._T(), z) * (self.scale * self.scale)
        return z + S

    def to_deploy(self):
        return StrainDeploy(self.family, self._T(), self.b,
                            omega_from_upper(self.upper), self._kernel(),
                            float(self.scale))


class StrainDeploy(nn.Module):
    """Compact deployment: one folded kernel + b/Omega/T buffers."""

    def __init__(self, family, T, b, om, kernel, scale, dtype=None, device=None):
        super().__init__()
        self.family = family
        self.register_buffer("T", T.clone())
        self.register_buffer("b", b.clone())
        self.register_buffer("om", om.clone())
        if kernel is not None:
            self.register_buffer("kernel", kernel.clone())
        else:
            self.kernel = None
        self.register_buffer("scale", torch.tensor(float(scale)))

    def forward(self, x):
        if self.family == "h":
            S = None if self.kernel is None else shared_group_conv(x[:, :, 1:], self.kernel)
            return _strain_update(x, S, self.b, self.om, self.T, self.scale)
        z = x
        S = None if self.kernel is None else shared_group_conv(z, self.kernel) * self.scale
        S = 0.0 if S is None else S
        S = S + torch.einsum("gij,bgjhw->bgihw", self.om, z)
        S = S + self.b[None, :, :, None, None]
        S = S + torch.einsum("gij,bgjhw->bgihw", self.T, z) * (self.scale * self.scale)
        return z + S


class MultiScaleStrain(nn.Module):
    """Four decoder-stage Strain layers (one per scale)."""

    def __init__(self, groups=8, family="h", strain="diag", trep=False,
                 scales=None):
        super().__init__()
        self.family = family
        self.groups = groups
        self.d = 8
        scales = [0.1] * 4 if scales is None else list(scales)
        self.layers = nn.ModuleList([
            StrainLocal(8, groups, family, strain, trep, scale=scales[i])
            for i in range(4)])

    def forward(self, feats):
        out = []
        G = self.groups
        d = self.d
        for layer, f in zip(self.layers, feats):
            z = f.reshape(f.shape[0], G, d, f.shape[2], f.shape[3])
            if self.family == "h":
                from model.layers.lgr_geometry import lift_grouped
                y = layer(lift_grouped(z))
                out.append(spatial_readout(y).reshape(f.shape[0], G * d, f.shape[2], f.shape[3]))
            else:
                out.append(layer(z).reshape(f.shape[0], G * d, f.shape[2], f.shape[3]))
        return out

    def switch_to_deploy(self):
        self.layers = nn.ModuleList([layer.to_deploy()
                                     if isinstance(layer, StrainLocal) else layer
                                     for layer in self.layers])
        return self


STRAIN_ARMS = {
    "none": None,
    "e-strain-p": dict(family="e", strain="diag", trep=False),
    "h-strain-p": dict(family="h", strain="diag", trep=False),
    "e-strain-sym": dict(family="e", strain="sym", trep=False),
    "h-strain-sym": dict(family="h", strain="sym", trep=False),
    "e-strain-trep": dict(family="e", strain="diag", trep=True),
    "h-strain-trep": dict(family="h", strain="diag", trep=True),
}
