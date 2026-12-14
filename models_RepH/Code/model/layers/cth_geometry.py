# -*- coding: utf-8 -*-
"""CTH-Rep geometry: one shared local Lorentz map per group, applied to both dates.

Layout [B, G, C, H, W] with C = d + 1 = 9 time-first Lorentz coordinates.
For a group with scale-adapted features z (d coordinates) the lifted point is

    X = L(z) = (sqrt(1 + |z|^2), z),      q(X) = +1,

and the trainable local update is

    S   = S_sp + A X,                 S_sp = shared 3x3 zero-sum conv over X
    V   = P_X(S) = S - <X, S>_J X     (tangent projection at the base point)
    Y   = R_X(V) = sqrt(1 + |V|^2) X + V   (one local exponential retraction)

The production form is the algebraically identical closed form

    u   = boost_spatial(X, S_sp) + u_A,
    u_A = Omega z + t b - z (z^T b) / (1 + t),
    Y   = B_X^{-1} L(u) = (t r + c, u + z (r + c / (1 + t))),
    r = sqrt(1 + |u|^2), c = z^T u,

with A = [[0, b^T], [b, Omega]] in so(1, d) (A^T J + J A = 0).  The same map
acts on both dates, so the change signal is the invariant distance

    h  = cosh d - 1 = (|z_A - z_B|^2 - (t_A - t_B)^2) / 2,
    d^2 = 4 asinh^2(sqrt(h / 2)),        h < 1e-4:  2h - h^2/3,

and the Euclidean family replaces the lift with z' = z + S_sp + b + Omega z.
"""
from __future__ import annotations

import torch
from torch import nn

from model.layers.lgr_geometry import (
    _DIAG_SLOTS,
    _H_SLOTS,
    _MAIN_SLOTS,
    _V_SLOTS,
    boost_spatial,
    diag_kernel,
    fold_kernels,
    h_kernel,
    inverse_boost,
    lift_grouped,
    main_kernel,
    mink_inner,
    project_tangent,
    retract,
    shared_group_conv,
    v_kernel,
)

D = 8
UPPER = [(i, j) for i in range(D) for j in range(i + 1, D)]
SPATIAL_FREE = {"plain": 8, "rep": 16, "none": 0}


def omega_from_upper(upper: torch.Tensor) -> torch.Tensor:
    """[G, 28] upper-triangular coefficients -> [G, d, d] skew-symmetric Omega."""
    G = upper.shape[0]
    omega = upper.new_zeros(G, D, D)
    for k, (i, j) in enumerate(UPPER):
        omega[:, i, j] = upper[:, k]
        omega[:, j, i] = -upper[:, k]
    return omega


def algebra_from_parts(b: torch.Tensor, om: torch.Tensor) -> torch.Tensor:
    """[G, d] + [G, d, d] -> [G, 9, 9] time-first generator A."""
    G = b.shape[0]
    A = b.new_zeros(G, D + 1, D + 1)
    A[:, 1:, 1:] = om
    A[:, 1:, 0] = b
    A[:, 0, 1:] = b
    return A


def low_rank_parts(f: torch.Tensor, g: torch.Tensor):
    """[G, 9] x [G, 9] -> (b, Omega) of A_aux = f g^T J - g f^T J."""
    f0, g0 = f[:, :1], g[:, :1]
    fs, gs = f[:, 1:], g[:, 1:]
    b = g0 * fs - f0 * gs
    om = gs.unsqueeze(-1) * fs.unsqueeze(-2) - fs.unsqueeze(-1) * gs.unsqueeze(-2)
    return b, om


def ambient_apply(b: torch.Tensor, om: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """A X for X [B,G,9,H,W]: (b . z, t b + Omega z)."""
    t, z = X[:, :, :1], X[:, :, 1:]
    bmap = b[None, :, :, None, None]
    uz = torch.einsum("gij,bgjhw->bgihw", om, z) + t * bmap
    ut = (z * bmap).sum(dim=2, keepdim=True)
    return torch.cat([ut, uz], dim=2)


def apply_spatial_kernel(X: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Shared per-group 3x3 conv over the 9 ambient coordinates (replicate pad)."""
    return shared_group_conv(X, kernel)


def local_update(X: torch.Tensor, spatial: torch.Tensor, b: torch.Tensor,
                 om: torch.Tensor) -> torch.Tensor:
    """Production closed form: one base-point projection plus one retraction."""
    t, z = X[:, :, :1], X[:, :, 1:]
    bmap = b[None, :, :, None, None]
    dot = (z * bmap).sum(dim=2, keepdim=True)
    ua = torch.einsum("gij,bgjhw->bgihw", om, z) + t * bmap - z * dot / (1.0 + t)
    u = boost_spatial(X, spatial) + ua
    return inverse_boost(X, lift_grouped(u))


def local_update_dense(X: torch.Tensor, spatial: torch.Tensor, b: torch.Tensor,
                       om: torch.Tensor) -> torch.Tensor:
    """Dense reference: ambient S, tangent projection, retraction (FP64 in tests)."""
    S = spatial + ambient_apply(b, om, X)
    V = project_tangent(X, S)
    return retract(X, V)


def euclid_update(z: torch.Tensor, spatial: torch.Tensor,
                  b: torch.Tensor, om: torch.Tensor) -> torch.Tensor:
    """Euclidean counterpart: z' = z + S_sp + b + Omega z."""
    bmap = b[None, :, :, None, None]
    out = z + bmap + torch.einsum("gij,bgjhw->bgihw", om, z)
    if spatial is not None:
        out = out + spatial
    return out


def squared_distance_stable(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """d^2 with the h = cosh d - 1 form and a conservative small-h branch."""
    ds = ((X[:, :, 1:] - Y[:, :, 1:]) ** 2).sum(dim=2, keepdim=True)
    dt = (X[:, :, :1] - Y[:, :, :1]) ** 2
    h = (0.5 * (ds - dt)).clamp_min(0.0)
    small = h < 1e-4
    h_reg = h.clamp_min(1e-4)
    regular = 4.0 * torch.asinh((0.5 * h_reg).sqrt()).square()
    taylor = 2.0 * h - h * h / 3.0 + h * h * h / 45.0
    return torch.where(small, taylor, regular)


def kernel_from_branches(kind: str, main: torch.Tensor, h: torch.Tensor | None,
                         v: torch.Tensor | None, diag: torch.Tensor | None,
                         groups: int) -> torch.Tensor:
    """Sum of zero-sum branch kernels; each non-centre tap then carries 2 coeffs."""
    if kind == "none":
        return main.new_zeros(groups, 1, 3, 3)
    kernels = [main_kernel(main)]
    if kind == "rep":
        kernels += [h_kernel(h), v_kernel(v), diag_kernel(diag)]
    return fold_kernels(kernels)


class CTHGeometryLevel(nn.Module):
    """One group of d=8 coordinates; family h (Lorentz) or e (Euclidean)."""

    def __init__(self, groups: int, family: str = "h", spatial: str = "plain",
                 d: int = 8):
        super().__init__()
        assert d == D
        assert family in ("h", "e")
        assert spatial in ("none", "plain", "rep")
        self.groups = groups
        self.family, self.spatial, self.dims = family, spatial, d
        if spatial != "none":
            self.main = nn.Parameter(torch.zeros(groups, 8))
            if spatial == "rep":
                self.h = nn.Parameter(torch.zeros(groups, 2))
                self.v = nn.Parameter(torch.zeros(groups, 2))
                self.diag = nn.Parameter(torch.zeros(groups, 4))
        self.bias = nn.Parameter(torch.zeros(groups, d))
        self.omega = nn.Parameter(torch.zeros(groups, len(UPPER)))
        if spatial == "rep":
            # fixed spectral seed for f (induction coefficient, not optimized);
            # g starts at zero so the low-rank branch can move after step one
            self.f = nn.Parameter(_spectral_seed(groups, d + 1), requires_grad=False)
            self.g = nn.Parameter(torch.zeros(groups, d + 1))

    # -- parameter views ---------------------------------------------------
    def spatial_kernel(self) -> torch.Tensor:
        if self.spatial == "none":
            return self.bias.new_zeros(self.groups, 1, 3, 3)
        return kernel_from_branches(self.spatial, self.main,
                                    getattr(self, "h", None), getattr(self, "v", None),
                                    getattr(self, "diag", None), self.groups)

    def parts(self):
        b, om = self.bias, omega_from_upper(self.omega)
        if self.spatial == "rep":
            fb, fom = low_rank_parts(self.f, self.g)
            b, om = b + fb, om + fom
        return b, om

    def forward(self, za: torch.Tensor, zb: torch.Tensor, scale: torch.Tensor):
        """Native grouped features [B,G,8,H,W] -> squared distance [B,G,1,H,W]."""
        za = za * scale
        zb = zb * scale
        kernel = self.spatial_kernel()
        b, om = self.parts()
        if self.family == "h":
            Xa = lift_grouped(za)
            Xb = lift_grouped(zb)
            Ya = local_update(Xa, apply_spatial_kernel(Xa, kernel), b, om)
            Yb = local_update(Xb, apply_spatial_kernel(Xb, kernel), b, om)
            return squared_distance_stable(Ya, Yb), Ya, Yb
        za2 = euclid_update(za, apply_spatial_kernel(za, kernel), b, om)
        zb2 = euclid_update(zb, apply_spatial_kernel(zb, kernel), b, om)
        return ((za2 - zb2) ** 2).sum(dim=2, keepdim=True), za2, zb2


def _spectral_seed(groups: int, dim: int) -> torch.Tensor:
    """Deterministic unit rows with both time and spatial energy (per group)."""
    gen = torch.Generator().manual_seed(20241211)
    base = torch.randn(groups, dim, generator=gen)
    base[:, 0] += 1.0
    return base / base.norm(dim=1, keepdim=True)
