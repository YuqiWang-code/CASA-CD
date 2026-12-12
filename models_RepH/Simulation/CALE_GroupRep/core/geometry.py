"""CALE-R1 geometry: Lorentz model with J=diag(1,-I), curvature -1.

Conventions
-----------
- lift:  X = (sqrt(1+|z|^2), z), q(X) = t^2 - |x|^2 = 1, t > 0.
- squared distance: stable radial/angular formulas (no acosh gradient singularity).
- coordinates are (..., 1+d) with time first.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

EPS = 1e-12


def lift(z: torch.Tensor) -> torch.Tensor:
    """z: (..., d) -> X: (..., 1+d), t = sqrt(1+|z|^2)."""
    t = (1.0 + (z * z).sum(dim=-1, keepdim=True)).sqrt()
    return torch.cat([t, z], dim=-1)


def q_form(X: torch.Tensor) -> torch.Tensor:
    return X[..., 0] ** 2 - (X[..., 1:] ** 2).sum(dim=-1)


def normalize(X: torch.Tensor) -> torch.Tensor:
    """Project raw timelike vectors onto the hyperboloid (true Lorentz normalisation)."""
    q = q_form(X)
    if not bool(torch.isfinite(q).all()) or bool((q <= 0).any()):
        raise ValueError(f'q<=0 or non-finite: min q = {float(q.min())}')
    return X / q.sqrt()[..., None]


def mink_inner(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    return X[..., 0] * Y[..., 0] - (X[..., 1:] * Y[..., 1:]).sum(dim=-1)


def squared_distance(zx: torch.Tensor, zy: torch.Tensor) -> torch.Tensor:
    """Squared Lorentz geodesic distance from ambient spatial coords.

    h = cosh d - 1 = (|zx-zy|^2 - (tx-ty)^2)/2, d^2 = 4 asinh^2(sqrt(h/2)).
    Small h: d^2 = 2h - h^2/3 + O(h^3).
    """
    tx = (1.0 + (zx * zx).sum(dim=-1)).sqrt()
    ty = (1.0 + (zy * zy).sum(dim=-1)).sqrt()
    d2 = (zx - zy).pow(2).sum(dim=-1)
    dt = (tx - ty).pow(2)
    h = 0.5 * (d2 - dt)
    # h >= 0 mathematically; clamp tiny negative roundoff.
    h = h.clamp_min(0.0)
    small = h < 1e-6
    # R0 fix: protect the inactive regular branch as well. sqrt(0) has Inf
    # gradient; an unselected `where` branch with zero upstream grad still
    # produces NaN on some PyTorch versions. Clamp the regular input.
    h_regular = h.clamp_min(1e-6)
    a = torch.asinh((0.5 * h_regular).sqrt())
    regular = 4.0 * a * a
    taylor = 2.0 * h - h * h / 3.0
    return torch.where(small, taylor, regular)


def distance(zx: torch.Tensor, zy: torch.Tensor) -> torch.Tensor:
    return squared_distance(zx, zy).clamp_min(0.0).sqrt()


def radius(z: torch.Tensor) -> torch.Tensor:
    return torch.asinh(z.norm(dim=-1))


def radial_orthogonal(zx: torch.Tensor, zy: torch.Tensor) -> dict:
    """Decompose Delta = zx - zy wrt m = (zx+zy)/2; return energies and factors."""
    m = 0.5 * (zx + zy)
    delta = zx - zy
    mn2 = m.pow(2).sum(dim=-1)
    safe = mn2.clamp_min(1e-24)[..., None]
    radial = delta.mul(m).sum(dim=-1, keepdim=True).div(safe).mul(m)
    orth = delta - radial
    return {
        'mn': mn2.sqrt(),
        'radial_ratio': radial.pow(2).sum(-1).div(delta.pow(2).sum(-1).clamp_min(1e-24)),
        'orth_norm': orth.norm(dim=-1),
        'radial_norm': radial.norm(dim=-1),
        'delta_norm': delta.norm(dim=-1),
    }


def chord_bound_check(zx: torch.Tensor, zy: torch.Tensor) -> torch.Tensor:
    """d_H <= acosh(1 + |dz|^2/2); returns lhs-rhs (should be <= 0 up to fp)."""
    tx = (1.0 + (zx * zx).sum(dim=-1)).sqrt()
    ty = (1.0 + (zy * zy).sum(dim=-1)).sqrt()
    d2 = (zx - zy).pow(2).sum(dim=-1)
    dt = (tx - ty).pow(2)
    h = 0.5 * (d2 - dt)
    dH = distance(zx, zy)
    rhs = torch.acosh(1.0 + 0.5 * d2 - 1e-15)
    return dH - rhs
