"""Geometry primitives for the v9 CurvedRep exploratory simulations.

Conventions follow models_RepH/Code/model/layers/lgr_geometry.py:
    J = diag(+1, -I_d),  <X, Y>_J = X^T J Y
    H^d = {(t, z): t > 0, t^2 - |z|^2 = 1}
    future points satisfy <X, X>_J = 1.

The normalized feature z is lifted with a learnable curvature scale s_g:
    u = s_g * z,  Y(u) = (sqrt(1 + |u|^2), u).
This is curvature -s_g^2 in the normalized feature coordinates.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

D = 8
# (top-left, top, top-right, left, bottom-right, bottom, bottom-left, right)
OFFSET_INDEX = ((0, 0), (0, 1), (0, 2), (1, 0), (2, 2), (2, 1), (2, 0), (1, 2))
# cyclic clockwise order around the centre: TL, T, TR, R, BR, B, BL, L
CYCLIC_ORDER = (0, 1, 2, 7, 4, 5, 6, 3)
OFFSET_XY = tuple((i - 1, j - 1) for i, j in OFFSET_INDEX)


def sqnorm(x: torch.Tensor, dim: int = 2) -> torch.Tensor:
    return x.square().sum(dim=dim, keepdim=True)


def mink_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """<a,b>_J = t_a t_b - z_a . z_b (positive-time convention)."""
    return a[:, :, :1] * b[:, :, :1] - (a[:, :, 1:] * b[:, :, 1:]).sum(2, keepdim=True)


def offsets(x: torch.Tensor):
    n, g, d, h, w = x.shape
    z = F.pad(x.flatten(1, 2), (1, 1, 1, 1), mode="replicate")
    for i, j in OFFSET_INDEX:
        yield z[:, :, i:i + h, j:j + w].reshape(n, g, d, h, w)


def scales(log_s: torch.Tensor) -> torch.Tensor:
    return torch.exp(log_s).clamp(1e-3, 4.0)


def lift(z: torch.Tensor, s: torch.Tensor):
    """Lift [B,G,d,H,W] normalized features using per-group scale s [G]."""
    u = z * s.view(1, -1, 1, 1, 1)
    t = (1.0 + sqnorm(u)).clamp_min(1e-12).sqrt()
    x = torch.cat((t, u), dim=2)
    return x, u


def midpoint_half(za: torch.Tensor, zb: torch.Tensor):
    """Unit-hyperboloid midpoint + half-displacement v in midpoint frame.

    za, zb are *scaled* spatial coordinates u (after lift).  v is the local
    spatial vector such that, in the frame of M, XA=(sqrt(1+|v|^2),-v),
    XB=(sqrt(1+|v|^2),v).  This matches midpoint_half_displacement in Code.
    """
    ta = (1.0 + sqnorm(za)).clamp_min(1e-12).sqrt()
    tb = (1.0 + sqnorm(zb)).clamp_min(1e-12).sqrt()
    dz = zb - za
    sz = zb + za
    tsum = (ta + tb).clamp_min(1e-12)
    dt = (dz * sz).sum(2, keepdim=True) / tsum
    h_raw = 0.5 * (dz.square().sum(2, keepdim=True) - dt.square())
    den = (4.0 + 2.0 * h_raw.clamp_min(0.0)).sqrt()
    mt = tsum / den
    mz = sz / den
    v = 0.5 * (dz - mz * dt / (1.0 + mt))
    m = torch.cat((mt, mz), dim=2)
    return m, v


def embed_local(m: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Ambient tangent at m whose local spatial coordinates are u."""
    mt, mz = m[:, :, :1], m[:, :, 1:]
    zu = (mz * u).sum(2, keepdim=True)
    return torch.cat((zu, u + mz * zu / (1.0 + mt)), dim=2)


def local_from_ambient(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Spatial part of B_m v for ambient tangent v at m."""
    mt, mz = m[:, :, :1], m[:, :, 1:]
    w = v[:, :, 1:]
    s0 = v[:, :, :1]
    return w + mz * ((mz * w).sum(2, keepdim=True) / (1.0 + mt) - s0)


def pt_local(x: torch.Tensor, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Parallel transport of local spatial vector u from point x to point y."""
    v = embed_local(x, u)
    den = 1.0 + mink_inner(x, y)
    w = v - mink_inner(y, v) / den * (x + y)
    return local_from_ambient(y, w)


def transport_feature(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor,
                      s: torch.Tensor) -> torch.Tensor:
    """Transport a feature-unit tangent vector w from x to y."""
    factor = (s * 0.5).view(1, -1, 1, 1, 1)
    out = pt_local(x, w * factor, y)
    return out / factor


def boosted_spatial(m: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Spatial coordinates of point y in the frame of point m (B_m y)."""
    mt, mz = m[:, :, :1], m[:, :, 1:]
    y0, yz = y[:, :, :1], y[:, :, 1:]
    return yz + mz * ((mz * yz).sum(2, keepdim=True) / (1.0 + mt) - y0)


def log_local(m: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Riemannian log map at m to unit point y, in local orthonormal coords."""
    n = boosted_spatial(m, y)
    d = torch.asinh(n.norm(dim=2, keepdim=True))
    return n * (d / n.norm(dim=2, keepdim=True).clamp_min(1e-12))


def feature_change(m: torch.Tensor, xa: torch.Tensor, xb: torch.Tensor,
                   s: torch.Tensor) -> torch.Tensor:
    """2 * intrinsic half-log displacement in normalized feature units.

    Norm equals the geodesic distance between the two phase points under
    curvature -s^2; for small differences this tends to |zB - zA|.
    """
    fac = (2.0 / s).view(1, -1, 1, 1, 1)
    return fac * log_local(m, xb)


def neighbor_log(m: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Geodesic displacement from m to neighbor midpoint y in feature units."""
    fac = (1.0 / s).view(1, -1, 1, 1, 1)
    return fac * log_local(m, y)


def holonomy_pair(m: torch.Tensor, xa: torch.Tensor, xb: torch.Tensor,
                  nbr: torch.Tensor):
    """Closed-form loop holonomy H_+ and H_- in the tangent frame of m.

    Loop vertices: m -> X^A -> N -> X^B -> m (H_+) and reversed (H_-).
    v, n are spatial coordinates in m's frame (XA=(h,-v), XB=(h,v), N=(t,n)).
    Returns [B,G,H,W,d,d] tensors H_plus, H_minus.
    """
    v = boosted_spatial(m, xb)
    n = boosted_spatial(m, nbr)
    p = sqnorm(v, dim=2).squeeze(2)
    q = sqnorm(n, dim=2).squeeze(2)
    b = (v * n).sum(2)
    g = (p * q - b * b).clamp_min(0.0)
    t = (1.0 + q).clamp_min(1e-12).sqrt()
    h = (1.0 + v.square().sum(2, keepdim=True)).clamp_min(1e-12).sqrt()
    # h + t: h is [B,G,1,H,W], t is [B,G,H,W]
    d = h.squeeze(2) + t
    L = d * d + g
    eye = torch.eye(v.shape[2], device=v.device, dtype=v.dtype)
    eye = eye.view(1, 1, 1, 1, v.shape[2], v.shape[2])
    # K = n v^T - v n^T   (spatial tangent coordinates, d moved to the last axis)
    vl = v.permute(0, 1, 3, 4, 2)
    nl = n.permute(0, 1, 3, 4, 2)
    K = nl.unsqueeze(-1) * vl.unsqueeze(-2) - vl.unsqueeze(-1) * nl.unsqueeze(-2)
    K2 = K @ K
    kk = inv = 1.0 / L
    # K2 = -(g) * projection on plane? use direct formula
    Hp = eye + 2.0 / L[..., None, None] * (K2 + d[..., None, None] * K)
    Hm = eye + 2.0 / L[..., None, None] * (K2 - d[..., None, None] * K)
    return Hp, Hm


def explicit_loop(m, points, dtype=None):
    """Reference holonomy matrix from explicit parallel transports along points.

    points: list of [B,G,9,H,W] points; loop starts and ends at points[0]=m.
    Returns [B,G,H,W,d,d] matrix whose columns are transported basis vectors
    in local coordinates at m.
    """
    n, g, _, hh, ww = m.shape
    d = m.shape[2] - 1
    eye = torch.eye(d, dtype=dtype or m.dtype, device=m.device)
    cols = []
    for k in range(d):
        u = eye[k].view(1, 1, d, 1, 1).expand(n, g, d, hh, ww).contiguous()
        cur = m
        for nxt in points[1:]:
            u = pt_local(cur, u, nxt)
            cur = nxt
        cols.append(u)
    # cols: list over columns of [B,G,d,H,W] -> [B,G,H,W,d(row),d(col)]
    return torch.stack(cols, dim=-1).permute(0, 1, 3, 4, 2, 5)


def cyclic_holonomy(m, xa, xb, list_nbr, which="plus"):
    """Ordered product of per-direction holonomies in CYCLIC_ORDER.

    list_nbr is the list of eight neighbor midpoint tensors in OFFSET_INDEX
    order.  Returns [B,G,H,W,d,d].
    """
    hs = []
    for idx, nbr in enumerate(list_nbr):
        hp, hm = holonomy_pair(m, xa, xb, nbr)
        hs.append(hp if which == "plus" else hm)
    out = None
    for idx in CYCLIC_ORDER:
        out = hs[idx] if out is None else out @ hs[idx]
    return out


def exp_map(m: torch.Tensor, u_feat: torch.Tensor,
            s: torch.Tensor) -> torch.Tensor:
    """Riemannian exponential map at m of a scaled-feature tangent vector.

    u_feat uses the same *normalized feature* units as feature_change: the
    local orthonormal tangent step is (s/2) * u_feat.  Returns a point on the
    unit hyperboloid [B,G,d+1,H,W].
    """
    loc = u_feat * (s * 0.5).view(1, -1, 1, 1, 1)
    v = embed_local(m, loc)
    r = sqnorm(loc, dim=2).clamp_min(1e-24).sqrt()   # [B,G,1,H,W]
    sinc = torch.sinh(r) / r.clamp_min(1e-12)
    return m * r.cosh() + sinc * v


def holonomy_terms(m, xa, xb, nbr):
    """Sufficient statistics for the closed-loop holonomy action on a vector.

    For each pixel the loop geometry gives unit-hyperboloid points
    v = spatial(B_m X^B), n = spatial(B_m N), with
        p=|v|^2, q=|n|^2, b=v.n, g=pq-b^2,
        d = sqrt(1+p)+sqrt(1+q), L=d^2+g.
    The matrices satisfy Kx = n(v.x) - v(n.x),
        H_s x = x + (2/L) (K^2 x + s*d Kx), s in {+1,-1}.
    """
    v = boosted_spatial(m, xb)
    n = boosted_spatial(m, nbr)
    p = sqnorm(v, dim=2).squeeze(2)
    q = sqnorm(n, dim=2).squeeze(2)
    b = (v * n).sum(2)
    g = (p * q - b * b).clamp_min(0.0)
    d = (1.0 + p).clamp_min(1e-12).sqrt() + (1.0 + q).clamp_min(1e-12).sqrt()
    L = d * d + g
    return {"v": v, "n": n, "invL": 1.0 / L, "d": d, "L": L}


def holonomy_action(terms, x, sign: int = 1):
    """Apply H_sign (spatial [B,G,d,H,W]) to x via vector operations only."""
    v, n = terms["v"], terms["n"]
    vx = (v * x).sum(2, keepdim=True)
    nx = (n * x).sum(2, keepdim=True)
    Kx = n * vx - v * nx
    vK = (v * Kx).sum(2, keepdim=True)
    nK = (n * Kx).sum(2, keepdim=True)
    K2x = n * vK - v * nK
    coef = (2.0 * terms["invL"]).unsqueeze(2)
    dterm = (sign * terms["d"]).unsqueeze(2)
    return x + coef * (K2x + dterm * Kx)


def apply_spatial_matrix(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """[B,G,H,W,d,d] @ [B,G,d,H,W] -> [B,G,d,H,W]."""
    v = vec.permute(0, 1, 3, 4, 2).unsqueeze(-1)
    out = torch.matmul(mat, v).squeeze(-1)
    return out.permute(0, 1, 4, 2, 3)


def apply_matrix(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    return apply_spatial_matrix(mat, vec)


def local_norm(x: torch.Tensor) -> torch.Tensor:
    return x / F.avg_pool2d(x.abs(), 7, 1, 3).clamp_min(1e-3)
