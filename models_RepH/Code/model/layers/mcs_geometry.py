# -*- coding: utf-8 -*-
"""MCS geometry primitives: Lorentz midpoint frame + symmetric relative strain.

Conventions (same as the CTH / Lorenz code in this project):

    J = diag(1, -I_d),  <X, Y>_J = X^T J Y,  H^d = {(t, z): t>0, t^2-|z|^2=1}

For two lifts X_A, X_B the geometric midpoint M and the half displacement
Delta satisfy <M, Delta>_J = 0.  Sending M to the origin with the boost B_M
leaves the pair at (sqrt(1+|v|^2), -v) and (sqrt(1+|v|^2), v), with

    v = delta_z - m_z * delta_t / (1 + m_t)

The relative displacement is then deformed by a symmetric matrix W = I + S:

    v' = W v,        D_H = 4 asinh^2(|W v|)

which replaces the isometric (first-order blind) generators of the old CTH.
Everything here is differentiable and always maps *pairs* of points; the
function is not a pointwise Lorentz isometry and D_H is a pairwise evidence
functional, not a metric with a triangle inequality.
"""
from __future__ import annotations

import torch

D = 8


def lift(za: torch.Tensor) -> torch.Tensor:
    """Lift [.., d, ..] spatial coordinates to the future unit hyperboloid.

    Returns a tensor with one extra leading coordinate axis at dim=2.
    """
    t = (1.0 + za.square().sum(dim=2, keepdim=True)).clamp_min(1e-12).sqrt()
    return torch.cat((t, za), dim=2)


def midpoint_half_displacement(za: torch.Tensor, zb: torch.Tensor,
                               return_diag: bool = False):
    """Stable midpoint-frame half displacement v for [B, G, d, H, W] inputs.

    ``dt`` is the *full* time difference t_B - t_A computed as
    ``(zB-zA)·(zB+zA)/(tA+tB)`` to avoid catastrophic cancellation for large
    radii.  ``h_raw = 0.5 (|dz|^2 - dt^2)`` is the squared Minkowski norm of
    the half difference; den = sqrt(4 + 2 h_raw) >= 2 in exact arithmetic.
    """
    ta = (1.0 + za.square().sum(dim=2, keepdim=True)).clamp_min(1e-12).sqrt()
    tb = (1.0 + zb.square().sum(dim=2, keepdim=True)).clamp_min(1e-12).sqrt()
    dz = zb - za
    sz = zb + za
    tsum = (ta + tb).clamp_min(1e-12)
    dt = (dz * sz).sum(dim=2, keepdim=True) / tsum
    h_raw = 0.5 * (dz.square().sum(dim=2, keepdim=True) - dt.square())
    den = (4.0 + 2.0 * h_raw.clamp_min(0.0)).sqrt()
    mt = tsum / den
    mz = sz / den
    v = 0.5 * (dz - mz * dt / (1.0 + mt))
    if return_diag:
        return v, dict(mt=mt, mz=mz, h_raw=h_raw, dt=dt, den=den)
    return v


def d2_from_q(q: torch.Tensor, q0: float = 1e-4) -> torch.Tensor:
    """4 asinh^2(sqrt(q)) with a cubic Taylor branch for small q.

    The unselected branch is evaluated on clamped inputs so that autograd never
    sees ``0 * inf``; q is a sum of squares and never needs a cancellation-prone
    large-minus-large formula.
    """
    q = q.clamp_min(0.0)
    q_small = q.clamp_max(q0)
    small = 4.0 * q_small - (4.0 / 3.0) * q_small.square() + (32.0 / 45.0) * q_small.pow(3)
    regular = 4.0 * torch.asinh(q.clamp_min(q0).sqrt()).square()
    return torch.where(q < q0, small, regular)


def sym_from_upper(p: torch.Tensor, d: int = D) -> torch.Tensor:
    """Build symmetric [G, d, d] matrices from upper-triangular coefficients.

    The coefficients are the actual matrix entries: off-diagonals are copied to
    both sides, diagonals written once (no hidden 0.5 factor).
    """
    ij = torch.triu_indices(d, d, device=p.device)
    m = p.new_zeros(p.shape[0], d, d)
    m[:, ij[0], ij[1]] = p
    return m + m.transpose(-1, -2) - torch.diag_embed(m.diagonal(dim1=-2, dim2=-1))


def apply_sym(w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """[G, d, d] @ [B, G, d, H, W] -> [B, G, d, H, W]."""
    return torch.einsum("gij,bgjhw->bgihw", w, v)


def full_matrix(p_upper: torch.Tensor, a: torch.Tensor, alpha: torch.Tensor,
                d: int = D) -> torch.Tensor:
    """W* = I + S0 + alpha a a^T, the exact deployed matrix."""
    eye = torch.eye(d, device=p_upper.device, dtype=p_upper.dtype)
    w = eye.unsqueeze(0) + sym_from_upper(p_upper, d)
    aa = a.unsqueeze(-1) * a.unsqueeze(-2)
    return w + alpha.view(-1, 1, 1) * aa


# ---------------------------------------------------------------------------
# independent reference helpers (tests / simulations only, never the hot path)
# ---------------------------------------------------------------------------
def boost_matrix(mt: torch.Tensor, mz: torch.Tensor) -> torch.Tensor:
    """Explicit (d+1)x(d+1) boost sending M=(mt, mz) to the origin."""
    d = mz.shape[-1]
    b = mz.new_zeros(mz.shape[:-1] + (d + 1, d + 1))
    b[..., 0, 0] = mt
    b[..., 0, 1:] = -mz
    b[..., 1:, 0] = -mz
    eye = torch.eye(d, device=mz.device, dtype=mz.dtype)
    b[..., 1:, 1:] = eye + (mz.unsqueeze(-1) * mz.unsqueeze(-2)) / \
        (1.0 + mt).unsqueeze(-1).unsqueeze(-1)
    return b


def explicit_pair(za: torch.Tensor, zb: torch.Tensor, w: torch.Tensor):
    """Reference: build M, boost both points, deform v, boost back.

    Returns (YA, YB) as (d+1)-vectors in the original frame, used to check the
    production closed form (and hyperboloid legality) on CPU in FP64.
    """
    xa = lift(za)
    xb = lift(zb)
    sz = za + zb
    dz = zb - za
    ta = (1.0 + za.square().sum(dim=2, keepdim=True)).sqrt()
    tb = (1.0 + zb.square().sum(dim=2, keepdim=True)).sqrt()
    tsum = ta + tb
    dt = (dz * sz).sum(dim=2, keepdim=True) / tsum
    h = 0.5 * (dz.square().sum(dim=2, keepdim=True) - dt.square())
    den = (4.0 + 2.0 * h.clamp_min(0.0)).sqrt()
    mt = (tsum / den)[:, :, 0]                                   # [B,G,H,W]
    mz = (sz / den).permute(0, 1, 3, 4, 2)                       # [B,G,H,W,d]
    b = boost_matrix(mt, mz)                                    # [B,G,H,W,d+1,d+1]
    xa_p = xa.permute(0, 1, 3, 4, 2)                            # [B,G,H,W,d+1]
    xb_p = xb.permute(0, 1, 3, 4, 2)
    xa_local = torch.einsum("bghwij,bghwj->bghwi", b, xa_p)
    xb_local = torch.einsum("bghwij,bghwj->bghwi", b, xb_p)
    v = 0.5 * (xb_local[..., 1:] - xa_local[..., 1:])
    v = torch.einsum("gij,bghwj->bghwi", w, v)
    r2 = v.square().sum(dim=-1, keepdim=True)
    t = (1.0 + r2).sqrt()
    ya_local = torch.cat((t, -v), dim=-1)
    yb_local = torch.cat((t, v), dim=-1)
    binv = boost_matrix(mt, -mz)
    ya = torch.einsum("bghwij,bghwj->bghwi", binv, ya_local)
    yb = torch.einsum("bghwij,bghwj->bghwi", binv, yb_local)
    return (ya.permute(0, 1, 4, 2, 3).contiguous(),
            yb.permute(0, 1, 4, 2, 3).contiguous())
