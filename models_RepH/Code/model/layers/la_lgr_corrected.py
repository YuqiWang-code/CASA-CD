# -*- coding: utf-8 -*-
"""LA-LGR-Corrected (RepH v4): base-point projection + one shared retraction.

Layout [B, G, C, H, W], C = d+1 = 9 time-first Lorentz coordinates.  Given the
spatial field S_sp = sum_b shared_conv(X, K_b) and the central generator
A = [[0, b^T], [b, Omega]] in so(1, d), the trained map is

    S = S_sp + A X,
    V = P_X(S) = P_X(S_sp) + A X,
    Y = R_X(V) = sqrt(1 + |V|^2) X + V.

The local closed form used in production is

    u = boost_spatial(X, S_sp) + u_A,
    u_A = Omega z + t b - z (z^T b) / (1 + t),
    Y = B_X^{-1} L(u) = (t r + c,  u + z (r + c / (1 + t))),
    r = sqrt(1 + |u|^2),  c = z^T u,

which is algebraically identical to the ambient projection + retraction
(dense reference) and differs from the old LA only by projecting at the base
point instead of the post-exp point, using the exact local algebra, and by
initialising the low-rank branch so that A_aux can move (f != 0, g = 0).

The low-rank auxiliary generator is

    A_aux = f g^T J - g f^T J,     f, g in R^{d+1}, time-first,
    b_aux = g0 f_s - f0 g_s,       Omega_aux = g_s f_s^T - f_s g_s^T.

Fold: k* = sum_j k_j, A* = A_main + A_aux, W_delta = k*_delta I (delta != 0),
W_0 = k*_0 I + A*.  Deploy assets: CompactRef (buffers, production candidate)
and DenseRef (independent FP64 reference, projection + retraction).
"""
from __future__ import annotations

import torch
from torch import nn

from model.layers.lgr_geometry import (
    boost_spatial,
    diag_kernel,
    fold_kernels,
    h_kernel,
    inverse_boost,
    lift_grouped,
    main_kernel,
    mink_inner,
    shared_group_conv,
    spatial_readout,
    v_kernel,
)

_D = 8
_UPPER = [(i, j) for i in range(_D) for j in range(i + 1, _D)]


def low_rank_parts(f: torch.Tensor, g: torch.Tensor):
    """[G,d+1] x [G,d+1] -> b [G,d], Omega [G,d,d] with A_aux = f g^T J - g f^T J."""
    f0, g0 = f[:, :1], g[:, :1]
    fs, gs = f[:, 1:], g[:, 1:]
    b = g0 * fs - f0 * gs
    om = (gs.unsqueeze(-1) * fs.unsqueeze(-2)
          - fs.unsqueeze(-1) * gs.unsqueeze(-2))
    return b, om


def omega_from_upper(upper: torch.Tensor) -> torch.Tensor:
    G = upper.shape[0]
    omega = upper.new_zeros(G, _D, _D)
    for k, (i, j) in enumerate(_UPPER):
        omega[:, i, j] = upper[:, k]
        omega[:, j, i] = -upper[:, k]
    return omega


def algebra_from_parts(b: torch.Tensor, om: torch.Tensor) -> torch.Tensor:
    """[G,d] + [G,d,d] -> [G,9,9] time-first ambient generator."""
    G = b.shape[0]
    A = b.new_zeros(G, _D + 1, _D + 1)
    A[:, 1:, 1:] = om
    A[:, 1:, 0] = b
    A[:, 0, 1:] = b
    return A


def corrected_h(X: torch.Tensor, S_sp, b: torch.Tensor, om: torch.Tensor) -> torch.Tensor:
    """Closed-form local (B_X^{-1} L(u)) update; returns [B,G,9,H,W] q=1 points."""
    t, z = X[:, :, :1], X[:, :, 1:]
    bmap = b[None, :, :, None, None]
    dot = (z * bmap).sum(dim=2, keepdim=True)
    ua = torch.einsum("gij,bgjhw->bgihw", om, z) + t * bmap - z * dot / (1.0 + t)
    u = (0.0 if S_sp is None else boost_spatial(X, S_sp)) + ua
    return inverse_boost(X, lift_grouped(u))


def corrected_e(z: torch.Tensor, S_sp, b: torch.Tensor, om: torch.Tensor) -> torch.Tensor:
    """Euclidean counterpart: z' = z + S_sp_e + b + Omega z."""
    bmap = b[None, :, :, None, None]
    out = z + bmap + torch.einsum("gij,bgjhw->bgihw", om, z)
    if S_sp is not None:
        out = out + S_sp
    return out


class LGCorrectedLocal(nn.Module):
    """One corrected level: d=8 per group, G groups, 64 channels in/out."""

    def __init__(self, d: int = 8, groups: int = 8, family: str = "h",
                 spatial: str = "plain", center: bool = True, lowrank: bool = False):
        super().__init__()
        assert d == _D
        assert family in ("h", "e")
        assert spatial in ("plain", "rep", "none")
        self.family, self.spatial, self.center, self.lowrank = family, spatial, center, lowrank
        self.groups = groups
        if spatial != "none":
            self.free = nn.ParameterDict({"main": nn.Parameter(torch.zeros(groups, 8))})
            if spatial == "rep":
                self.free["h"] = nn.Parameter(torch.zeros(groups, 2))
                self.free["v"] = nn.Parameter(torch.zeros(groups, 2))
                self.free["diag"] = nn.Parameter(torch.zeros(groups, 4))
        if center or lowrank:
            self.b = nn.Parameter(torch.zeros(groups, d))
            self.upper = nn.Parameter(torch.zeros(groups, len(_UPPER)))
        if lowrank:
            # f != 0 with a time component; g == 0 so A_aux = 0 at init but
            # dA_aux/dg != 0 (the old branch had u = v = 0 and was dead).
            f = torch.zeros(groups, d + 1)
            f[:, 0] = 0.8
            f[:, 1:] = 0.6 / (d ** 0.5)
            self.f = nn.Parameter(f)
            self.g = nn.Parameter(torch.zeros(groups, d + 1))

    # -- compact coefficients --------------------------------------------- #
    def spatial_kernel(self):
        if self.spatial == "none":
            return None
        kernels = [main_kernel(self.free["main"])]
        if self.spatial == "rep":
            kernels += [h_kernel(self.free["h"]), v_kernel(self.free["v"]),
                        diag_kernel(self.free["diag"])]
        return fold_kernels(kernels)

    def generator(self):
        if not (self.center or self.lowrank):
            zero = self.free["main"].new_zeros(self.groups, _D)
            return zero.new_zeros(self.groups, len(_UPPER)), zero
        b = self.b
        upper = self.upper
        if self.lowrank:
            b_aux, om_aux = low_rank_parts(self.f, self.g)
            b = b + b_aux
            upper = upper + torch.stack([om_aux[:, i, j] for (i, j) in _UPPER], dim=1)
        return upper, b

    # -- forward ------------------------------------------------------------ #
    # Contract: H consumes [B,G,d+1,H,W] (lifted by the caller); E consumes
    # [B,G,d,H,W] directly and never performs the unused Lift / 9-channel conv.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel = self.spatial_kernel()
        upper, b = self.generator()
        om = omega_from_upper(upper)
        if self.family == "h":
            S_sp = None if kernel is None else shared_group_conv(x, kernel)
            return spatial_readout(corrected_h(x, S_sp, b, om))
        S_e = None if kernel is None else shared_group_conv(x, kernel)
        return corrected_e(x, S_e, b, om).reshape(
            x.shape[0], -1, x.shape[3], x.shape[4])

    # -- accounting --------------------------------------------------------- #
    def audit(self):
        """Coefficient ledger: trained coefficients, deploy-function degrees of
        freedom, and the compact buffer coefficients actually stored."""
        spatial_train = {"none": 0, "plain": 8, "rep": 16}[self.spatial]
        centre = (self.groups * _D + self.groups * len(_UPPER)) if (self.center or self.lowrank) else 0
        lowrank = 2 * self.groups * (_D + 1) if self.lowrank else 0
        compact_kernel = 0 if self.spatial == "none" else self.groups * 9
        compact_centre = centre  # b + upper, identical in train and deploy
        return dict(
            coeff_train=spatial_train * self.groups + centre + lowrank,
            coeff_deploy_free=spatial_train * self.groups + centre,
            coeff_compact=compact_kernel + compact_centre,
        )

    # -- deploy -------------------------------------------------------------- #
    def to_deploy(self) -> "LGCorrectedDeploy":
        kernel = self.spatial_kernel()
        upper, b = self.generator()
        return LGCorrectedDeploy(
            None if kernel is None else kernel.detach().clone(),
            b.detach().clone(), upper.detach().clone(), family=self.family)


class LGCorrectedDeploy(nn.Module):
    """CompactRef: folded kernel + b/Omega buffers, one shared retraction."""

    def __init__(self, kernel, b: torch.Tensor, upper: torch.Tensor, family: str = "h"):
        super().__init__()
        if kernel is not None:
            self.register_buffer("kernel", kernel.clone())
        else:
            self.kernel = None
        self.register_buffer("b", b.clone())
        self.register_buffer("upper", upper.clone())
        self.family = family

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        om = omega_from_upper(self.upper)
        if self.family == "h":
            S_sp = None if self.kernel is None else shared_group_conv(x, self.kernel)
            return spatial_readout(corrected_h(x, S_sp, self.b, om))
        S_e = None if self.kernel is None else shared_group_conv(x, self.kernel)
        return corrected_e(x, S_e, self.b, om).reshape(
            x.shape[0], -1, x.shape[3], x.shape[4])


class LGCorrectedDenseRef(nn.Module):
    """DenseRef: whole map as one structured 3x3 kernel + projection/retraction.

    H: S = conv(X, W) with W_0 = k_0 I + A, W_delta = k_delta I, then
       V = P_X(S) and Y = sqrt(1 + |V|^2) X + V (generic formula).
    E: S = conv(z, W^e) + b with W^e_0 = k_0 I + Omega, W^e_delta = k_delta I.
    """

    def __init__(self, kernel, b: torch.Tensor, upper: torch.Tensor, family: str = "h"):
        super().__init__()
        G = b.shape[0]
        om = omega_from_upper(upper)
        if family == "h":
            W = b.new_zeros(G, _D + 1, _D + 1, 3, 3)
            A = algebra_from_parts(b, om)
            eye = torch.eye(_D + 1, dtype=b.dtype, device=b.device)
            if kernel is None:
                W[:, :, :, 1, 1] = A
            else:
                k = kernel.reshape(G, 3, 3)
                for i in range(3):
                    for j in range(3):
                        W[:, :, :, i, j] = (k[:, i, j].view(-1, 1, 1)) * eye
                        if i == 1 and j == 1:
                            W[:, :, :, 1, 1] += A
            self.register_buffer("W", W)
            self.b = None
        else:
            We = b.new_zeros(G, _D, _D, 3, 3)
            eye = torch.eye(_D, dtype=b.dtype, device=b.device)
            if kernel is None:
                We[:, :, :, 1, 1] = om
            else:
                k = kernel.reshape(G, 3, 3)
                for i in range(3):
                    for j in range(3):
                        We[:, :, :, i, j] = (k[:, i, j].view(-1, 1, 1)) * eye
                        if i == 1 and j == 1:
                            We[:, :, :, 1, 1] += om
            self.register_buffer("We", We)
            self.register_buffer("b", b.clone())
        self.family = family

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.family == "h":
            B, G, C, H, W = x.shape
            y = torch.nn.functional.conv2d(
                torch.nn.functional.pad(x.reshape(B, G * C, H, W), (1, 1, 1, 1),
                                        mode="replicate"),
                self.W.reshape(G * C, C, 3, 3), groups=G)
            S = y.reshape(B, G, C, H, W)
            V = S - mink_inner(x, S) * x
            vv = -mink_inner(V, V)
            return spatial_readout(torch.sqrt((1.0 + vv).clamp_min(1e-12)) * x + V)
        B, G, D, H, W = x.shape
        y = torch.nn.functional.conv2d(
            torch.nn.functional.pad(x.reshape(B, G * D, H, W), (1, 1, 1, 1),
                                    mode="replicate"),
            self.We.reshape(G * D, D, 3, 3), groups=G)
        out = x + y.reshape(B, G, D, H, W) + self.b[None, :, :, None, None]
        return out.reshape(B, -1, H, W)


class MultiScaleLGCorrected(nn.Module):
    """Corrected levels applied to the TAR outputs of levels 2 and 3."""

    def __init__(self, encoder_dims=(24, 32, 96, 320), dim=64, groups=8, family="h",
                 spatial="plain", center=True, lowrank=False):
        super().__init__()
        assert dim == groups * _D
        self.groups = groups
        self.family = family
        self.layers = nn.ModuleList([
            nn.Identity(),
            LGCorrectedLocal(_D, groups, family, spatial, center, lowrank),
            LGCorrectedLocal(_D, groups, family, spatial, center, lowrank),
            nn.Identity(),
        ])

    def _prepare(self, feature):
        b, c, h, w = feature.shape
        z = feature.reshape(b, self.groups, c // self.groups, h, w)
        # H needs the full Lorentz point; E consumes the Euclidean features.
        return lift_grouped(z) if self.family == "h" else z

    def forward(self, features):
        out = []
        for layer, feature in zip(self.layers, features):
            out.append(feature if isinstance(layer, nn.Identity) else layer(self._prepare(feature)))
        return out

    def switch_to_deploy(self):
        for index, layer in enumerate(self.layers):
            if isinstance(layer, LGCorrectedLocal):
                self.layers[index] = layer.to_deploy()
        return self


# Arm table for RepH v4 (additive adapter, legacy TAR + reparam everywhere).
# C1 plain-only H has no central generator (spatial-only ablation); C4 adds the
# centre; C5 adds the low-rank auxiliary generator; C2/C3 the Euclidean twins;
# C6 is the channel-only centre; C7 is the spatial-only Euclidean twin.
LA_CORRECTED_ARMS = {
    "none": None,
    "h-lgr-c-plain": dict(family="h", spatial="plain", center=False),
    "e-la-c-plain": dict(family="e", spatial="plain", center=True),
    "e-la-c-rep": dict(family="e", spatial="rep", center=True, lowrank=True),
    "h-la-c-plain": dict(family="h", spatial="plain", center=True),
    "h-la-c-rep": dict(family="h", spatial="rep", center=True, lowrank=True),
    "h-la-c-channel": dict(family="h", spatial="none", center=True),
    "e-lgr-c-plain": dict(family="e", spatial="plain", center=False),
}
