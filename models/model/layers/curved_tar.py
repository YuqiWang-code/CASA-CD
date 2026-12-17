"""RepH-v9 curved hyperbolic re-parameterization for temporal fusion.

``MultiScaleTAR(variant="cg_curved")`` replaces the second (32x32)
``ChangeGateTARStage`` with :class:`CurvedTARStage`; the parallel variant
``cg_curved_all`` keeps all four ChangeGate front-ends and runs a curved
front-end in parallel at every scale through :class:`ParallelCurvedTARStage`.
This is a **parallel curved front-end** (and a foldable linear mixing of its
three branches), not a RepVGG-style zero-cost replacement: the cg front-end,
local normalization, parallel transport and holonomy still execute at test
time.  The operator is the three-branch curved tangent operator (T/S/H) over
per-group normalized features, with a learnable per-group curvature scale
``s_g``:

    u = s_g * z,   X = (sqrt(1 + |u|^2), u)
    M, v = midpoint_half(u_A, u_B)
    L = (2 / s) * log_M(X_B)
    u_T = W_T L
    u_S = W_S (L - sum_j a_j PT_{M_j -> M}(L_j))
    u_H = W_H ((Omega_+ - I) L)

\"Parallel transport\" and the closed-loop holonomy are evaluated from
coordinates without constructing per-pixel rotation matrices in the training
forward; the matrix form is kept for tests.  Deployment folds only the
``W_T/W_S/W_H`` linear channel mixing into one dense map over the branch
features ``[L, Lbar, h]``; the geometry is still evaluated, so deployment has
the same number of parameters as training (unlike a zero-cost branch fold).

The ``HypPlaneHead`` / ``HypProtoHead`` copy the simulation selection heads
with numerical parity.  On ``cg_curved_all`` they can be attached as
training-only auxiliary heads over each curved stage's ``(L, u)`` parts via
``CASANet(..., head="plane"|"proto")``; the shared Euclidean 1x1 read-out
remains the main segmentation head.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.str_reparam import fold_conv_bn
from model.str_dcr import RepLocalBlock

__all__ = [
    "OFFSET_INDEX", "CYCLIC_ORDER", "local_norm", "scales", "lift",
    "midpoint_half", "embed_local", "local_from_ambient", "pt_local",
    "transport_feature", "boosted_spatial", "log_local", "feature_change",
    "holonomy_terms", "holonomy_action", "holonomy_pair", "cyclic_holonomy",
    "exp_map", "GATE_INIT", "CurvedTriOp", "CurvedTARStage", "HypPlaneHead",
    "HypProtoHead", "ParallelCurvedTARStage",
]

# Same 8-neighbour order as the simulation and the project's local blocks:
# (top-left, top, top-right, left, bottom-right, bottom, bottom-left, right).
OFFSET_INDEX = ((0, 0), (0, 1), (0, 2), (1, 0), (2, 2), (2, 1), (2, 0), (1, 2))
# cyclic clockwise order around the centre: TL, T, TR, R, BR, B, BL, L
CYCLIC_ORDER = (0, 1, 2, 7, 4, 5, 6, 3)

MIN_SCALE = 1e-3
MAX_SCALE = 4.0
# Logit initialisation of the per-scale parallel gates: sigmoid(-4) ~= 0.018,
# so the initial function is close to the cg baseline while gradients still flow.
GATE_INIT = -4.0


def sqnorm(x: torch.Tensor, dim: int = 2) -> torch.Tensor:
    return x.square().sum(dim=dim, keepdim=True)


def mink_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Lorentz inner product ``<a, b>_J = t_a t_b - z_a . z_b``."""
    return a[:, :, :1] * b[:, :, :1] - (a[:, :, 1:] * b[:, :, 1:]).sum(2, keepdim=True)


def offsets(x: torch.Tensor):
    """Yield the eight replicate-padded (3x3) neighbours of ``[B,G,d,H,W]``."""
    n, g, d, h, w = x.shape
    z = F.pad(x.flatten(1, 2), (1, 1, 1, 1), mode="replicate")
    for i, j in OFFSET_INDEX:
        yield z[:, :, i:i + h, j:j + w].reshape(n, g, d, h, w)


def scales(log_s: torch.Tensor) -> torch.Tensor:
    return torch.exp(log_s).clamp(MIN_SCALE, MAX_SCALE)


def lift(z: torch.Tensor, s: torch.Tensor):
    """Lift normalized ``[B,G,d,H,W]`` features with per-group scale ``s``."""
    u = z * s.view(1, -1, 1, 1, 1)
    t = (1.0 + sqnorm(u)).clamp_min(1e-12).sqrt()
    return torch.cat((t, u), dim=2), u


def midpoint_half(za: torch.Tensor, zb: torch.Tensor):
    """Hyperboloid midpoint ``m`` and half-displacement ``v`` in m's frame.

    ``za, zb`` are scaled spatial coordinates (after ``lift``).  In the frame
    of ``m`` the two phase points are ``(sqrt(1+|v|^2), -v)`` and
    ``(sqrt(1+|v|^2), +v)``.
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
    """Ambient tangent at ``m`` whose local spatial coordinates are ``u``."""
    mt, mz = m[:, :, :1], m[:, :, 1:]
    zu = (mz * u).sum(2, keepdim=True)
    return torch.cat((zu, u + mz * zu / (1.0 + mt)), dim=2)


def local_from_ambient(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Spatial part of the local coordinates of ambient tangent ``v`` at m."""
    mt, mz = m[:, :, :1], m[:, :, 1:]
    w = v[:, :, 1:]
    s0 = v[:, :, :1]
    return w + mz * ((mz * w).sum(2, keepdim=True) / (1.0 + mt) - s0)


def pt_local(x: torch.Tensor, u: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Parallel transport of local spatial vector ``u`` from ``x`` to ``y``."""
    v = embed_local(x, u)
    den = (1.0 + mink_inner(x, y)).clamp_min(1e-12)
    w = v - mink_inner(y, v) / den * (x + y)
    return local_from_ambient(y, w)


def transport_feature(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor,
                      s: torch.Tensor) -> torch.Tensor:
    """Transport a feature-unit tangent vector ``w`` from point ``x`` to ``y``."""
    factor = (s * 0.5).view(1, -1, 1, 1, 1)
    out = pt_local(x, w * factor, y)
    return out / factor


def boosted_spatial(m: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Spatial coordinates of point ``y`` in the tangent frame of ``m``."""
    mt, mz = m[:, :, :1], m[:, :, 1:]
    y0, yz = y[:, :, :1], y[:, :, 1:]
    return yz + mz * ((mz * yz).sum(2, keepdim=True) / (1.0 + mt) - y0)


def log_local(m: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Riemannian log map at ``m`` to unit point ``y`` in local coordinates."""
    n = boosted_spatial(m, y)
    norm = n.norm(dim=2, keepdim=True).clamp_min(1e-12)
    return n * (torch.asinh(norm) / norm)


def feature_change(m: torch.Tensor, xa: torch.Tensor, xb: torch.Tensor,
                   s: torch.Tensor) -> torch.Tensor:
    """``(2/s) * log_m(X_B)`` in normalized feature units; norm is geodesic distance."""
    return (2.0 / s).view(1, -1, 1, 1, 1) * log_local(m, xb)


def holonomy_terms(m: torch.Tensor, xa: torch.Tensor, xb: torch.Tensor,
                   nbr: torch.Tensor):
    """Sufficient statistics for the closed-loop holonomy acting on a vector."""
    v = boosted_spatial(m, xb)
    n = boosted_spatial(m, nbr)
    p = sqnorm(v, dim=2).squeeze(2)
    q = sqnorm(n, dim=2).squeeze(2)
    b = (v * n).sum(2)
    g = (p * q - b * b).clamp_min(0.0)
    d = (1.0 + p).clamp_min(1e-12).sqrt() + (1.0 + q).clamp_min(1e-12).sqrt()
    L = d * d + g
    return {"v": v, "n": n, "invL": 1.0 / L.clamp_min(1e-12), "d": d, "L": L}


def holonomy_action(terms, x: torch.Tensor, sign: int = 1) -> torch.Tensor:
    """Apply ``H_sign`` to spatial vector ``x`` using vector operations only."""
    v, n = terms["v"], terms["n"]
    vx = (v * x).sum(2, keepdim=True)
    nx = (n * x).sum(2, keepdim=True)
    kx = n * vx - v * nx
    vk = (v * kx).sum(2, keepdim=True)
    nk = (n * kx).sum(2, keepdim=True)
    k2x = n * vk - v * nk
    coef = (2.0 * terms["invL"]).unsqueeze(2)
    dterm = (sign * terms["d"]).unsqueeze(2)
    return x + coef * (k2x + dterm * kx)


def holonomy_pair(m: torch.Tensor, xa: torch.Tensor, xb: torch.Tensor,
                  nbr: torch.Tensor):
    """Closed-form ``H_+`` and ``H_-`` matrices in the tangent frame of m."""
    v = boosted_spatial(m, xb)
    n = boosted_spatial(m, nbr)
    p = sqnorm(v, dim=2).squeeze(2)
    q = sqnorm(n, dim=2).squeeze(2)
    b = (v * n).sum(2)
    g = (p * q - b * b).clamp_min(0.0)
    h = (1.0 + p).clamp_min(1e-12).sqrt()
    t = (1.0 + q).clamp_min(1e-12).sqrt()
    d = h + t
    L = d * d + g
    eye = torch.eye(v.shape[2], device=v.device, dtype=v.dtype)
    eye = eye.view(1, 1, 1, 1, v.shape[2], v.shape[2])
    vl = v.permute(0, 1, 3, 4, 2)
    nl = n.permute(0, 1, 3, 4, 2)
    K = nl.unsqueeze(-1) * vl.unsqueeze(-2) - vl.unsqueeze(-1) * nl.unsqueeze(-2)
    K2 = K @ K
    coef = 2.0 / L.clamp_min(1e-12)[..., None, None]
    Hp = eye + coef * (K2 + d[..., None, None] * K)
    Hm = eye + coef * (K2 - d[..., None, None] * K)
    return Hp, Hm


def cyclic_holonomy(m: torch.Tensor, xa: torch.Tensor, xb: torch.Tensor,
                    list_nbr, which: str = "plus") -> torch.Tensor:
    """Matrix form of the ordered cyclic holonomy product over ``CYCLIC_ORDER``."""
    hs = []
    for nbr in list_nbr:
        hp, hm = holonomy_pair(m, xa, xb, nbr)
        hs.append(hp if which == "plus" else hm)
    out = None
    for idx in CYCLIC_ORDER:
        out = hs[idx] if out is None else out @ hs[idx]
    return out


def exp_map(m: torch.Tensor, u_feat: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Riemannian exponential map at ``m`` of a normalized-feature tangent vector."""
    loc = u_feat * (s * 0.5).view(1, -1, 1, 1, 1)
    v = embed_local(m, loc)
    r = sqnorm(loc, dim=2).clamp_min(1e-24).sqrt()
    sinc = torch.sinh(r) / r.clamp_min(1e-12)
    return m * r.cosh() + sinc * v


def local_norm(x: torch.Tensor) -> torch.Tensor:
    """Per-channel local mean-magnitude normalization with a 7x7 window.

    The window uses replicate padding instead of zero padding so boundary
    pixels at the coarser scales (stage 4 is 8x8) do not get a systematically
    smaller denominator and a spatial border artifact.
    """
    padded = F.pad(x.abs(), (3, 3, 3, 3), mode="replicate")
    return x / F.avg_pool2d(padded, 7, 1).clamp_min(1e-3)


def _origin(B: int, G: int, d: int, H: int, W: int, dtype, device):
    m = torch.zeros(B, G, d + 1, H, W, dtype=dtype, device=device)
    m[:, :, 0] = 1.0
    return m


class CurvedTriOp(nn.Module):
    """Three-branch curved tangent operator at the centre hyperbolic midpoint.

    Branch feature maps:
      * T: ``L`` (centre geodesic log difference);
      * S: ``L - Lbar`` (centre minus parallel-transported neighbour mean);
      * H: ``(Omega_+ - I) L`` (ordered cyclic holonomy, or the selected
        ``commutator``/``reverse``/``both`` control).
    """

    def __init__(self, groups: int = 4, d: int = 8, s0=0.25, use_T: bool = True,
                 use_S: bool = True, use_H: bool = True, curvature: str = "learn",
                 mat: str = "full", attn: str = "uniform", h_mode: str = "cyclic",
                 deploy: bool = False):
        super().__init__()
        if not (use_T or use_S or use_H):
            raise ValueError("at least one of T, S, H must be enabled")
        if curvature not in ("learn", "fixed"):
            raise ValueError(f"unknown curvature mode: {curvature}")
        if mat not in ("full", "diag"):
            raise ValueError(f"unknown mixing matrix mode: {mat}")
        if attn not in ("uniform", "hyp", "euc"):
            raise ValueError(f"unknown curvature attention: {attn}")
        if h_mode not in ("cyclic", "reverse", "commutator", "both"):
            raise ValueError(f"unknown holonomy mode: {h_mode}")
        self.groups, self.d = int(groups), int(d)
        self.use_T, self.use_S, self.use_H = use_T, use_S, use_H
        self.curvature = curvature
        self.mat = mat
        self.attn = attn
        self.h_mode = h_mode
        self.deploy = False

        s0_vec = torch.as_tensor(s0, dtype=torch.float32).reshape(-1)
        if s0_vec.numel() == 1:
            s0_vec = s0_vec.expand(self.groups).clone()
        elif s0_vec.numel() != self.groups:
            raise ValueError(f"s0 must be scalar or have {self.groups} entries")
        if not bool((s0_vec > 0).all()):
            raise ValueError("s0 must be positive")
        # Fixed and learnable modes must have the same admissible range.
        s0_vec = s0_vec.clamp(MIN_SCALE, MAX_SCALE)
        if curvature == "learn":
            self.log_s = nn.Parameter(torch.log(s0_vec))
        else:
            self.register_buffer("s_const", s0_vec)

        shape = (self.groups, self.d, self.d) if mat == "full" else (self.groups, self.d)

        def init(shape_):
            if mat == "full":
                w = torch.empty(*shape_)
                for g in range(self.groups):
                    nn.init.orthogonal_(w[g])
                return nn.Parameter(w / math.sqrt(3.0))
            return nn.Parameter(torch.ones(*shape_) / math.sqrt(3.0))

        self.W_T = init(shape) if use_T else None
        self.W_S = init(shape) if use_S else None
        self.W_H = init(shape) if use_H else None
        self.W_H2 = init(shape) if (use_H and h_mode == "both") else None
        if use_S and attn in ("hyp", "euc"):
            self.raw_beta = nn.Parameter(torch.full((self.groups,), 0.5413))
            self.attn_bias = nn.Parameter(torch.zeros(self.groups, 8))
        if deploy:
            self.switch_to_deploy()

    def get_scale(self) -> torch.Tensor:
        return scales(self.log_s) if self.curvature == "learn" else self.s_const

    @staticmethod
    def _mat_apply(w: torch.Tensor, x: torch.Tensor, mode: str = "full") -> torch.Tensor:
        if mode == "full":
            return torch.einsum("gij,bgjhw->bgihw", w, x)
        return x * w.view(1, -1, w.shape[-1] if w.dim() == 2 else 1, 1, 1)

    @staticmethod
    def _cyclic_action(terms, x: torch.Tensor) -> torch.Tensor:
        """Forward cyclic action used by the simulation: H_c0 ... H_c7 x."""
        for idx in reversed(CYCLIC_ORDER):
            x = holonomy_action(terms[idx], x, +1)
        return x

    @staticmethod
    def _rev_cyclic_action(terms, x: torch.Tensor) -> torch.Tensor:
        """Reverse multiplicative order: H_c7 ... H_c0 x."""
        for idx in CYCLIC_ORDER:
            x = holonomy_action(terms[idx], x, +1)
        return x

    def folded_weights(self):
        """Return ``(W_folded [G, K*d or K*d*d], feature_names)``.

        For full matrices the folded tensor is ``[G, d, K*d]``-flattenable:
        ``u = einsum('gik,bgkhw->bgihw', W_folded, cat(features))``.  Only the
        linear branch mixing is folded; Lbar and h depend on the input.
        """
        if self.deploy:
            return self.folded, list(self._fold_names)
        blocks, names = [], []
        wL = None
        if self.use_T:
            wL = self.W_T
        if self.use_S:
            wL = self.W_S if wL is None else wL + self.W_S
        if wL is not None:
            blocks.append(wL)
            names.append("L")
        if self.use_S:
            blocks.append(-self.W_S)
            names.append("Lbar")
        if self.use_H:
            blocks.append(self.W_H)
            names.append("hvec")
            if self.h_mode == "both":
                blocks.append(self.W_H2)
                names.append("hvec2")
        return torch.cat(blocks, dim=-1), names

    def _apply_folded(self, feats: dict) -> torch.Tensor:
        feat = torch.cat([feats[name] for name in self._fold_names], dim=2)
        if self.mat == "full":
            return torch.einsum("gik,bgkhw->bgihw", self.folded, feat)
        K = len(self._fold_names)
        w = self.folded.view(1, self.groups, K, self.d, 1, 1)
        x = feat.view(feat.shape[0], self.groups, K, self.d,
                      feat.shape[-2], feat.shape[-1])
        return (w * x).sum(dim=2)

    def forward(self, zA: torch.Tensor, zB: torch.Tensor, return_parts: bool = False):
        """Map normalized ``[B,G,d,H,W]`` feature pairs to ``(u, L)``."""
        s = self.get_scale()
        xa, ua = lift(zA, s)
        xb, ub = lift(zB, s)
        m, v = midpoint_half(ua, ub)
        L = feature_change(m, xa, xb, s)
        out = {"L": L, "m": m, "s": s, "v": v}
        nbr_m = list(offsets(m)) if (self.use_S or self.use_H) else None

        Lbar = None
        aw = None
        if self.use_S:
            nbr_L = list(offsets(L))
            if self.attn == "uniform":
                for j in range(8):
                    pt = transport_feature(nbr_m[j], nbr_L[j], m, s)
                    Lbar = pt if Lbar is None else Lbar + pt
                Lbar = Lbar / 8.0
            else:
                dvals = []
                for j in range(8):
                    nsp = boosted_spatial(m, nbr_m[j])
                    if self.attn == "hyp":
                        d_unit = torch.asinh(nsp.norm(dim=2, keepdim=True))
                        dvals.append((d_unit / s.view(1, -1, 1, 1, 1)).squeeze(2))
                    else:
                        dvals.append(nsp.norm(dim=2))
                dstack = torch.stack(dvals, dim=-1)
                beta = F.softplus(self.raw_beta).view(1, -1, 1, 1, 1)
                aw = torch.softmax(-beta * dstack.square()
                                   + self.attn_bias.view(1, -1, 1, 1, 8), dim=-1)
                for j in range(8):
                    pt = transport_feature(nbr_m[j], nbr_L[j], m, s)
                    Lbar = aw[..., j].unsqueeze(2) * pt if Lbar is None else \
                        Lbar + aw[..., j].unsqueeze(2) * pt
            out["Lbar"] = Lbar
            out["attn"] = aw

        hvec = hvec2 = None
        if self.use_H:
            terms = [holonomy_terms(m, xa, xb, nbr_m[j]) for j in range(8)]
            fwd = self._cyclic_action(terms, L)
            rev = self._rev_cyclic_action(terms, L)
            if self.h_mode in ("cyclic", "both"):
                hvec = fwd - L
            elif self.h_mode == "reverse":
                hvec = rev - L
            elif self.h_mode == "commutator":
                hvec = fwd - rev
            if self.h_mode == "both":
                hvec2 = fwd - rev
            out["hvec"] = hvec
            out["hvec2"] = hvec2

        if self.deploy:
            u = self._apply_folded({"L": L, "Lbar": Lbar, "hvec": hvec, "hvec2": hvec2})
            out["u"] = u
            return out if return_parts else (u, L)

        u = torch.zeros_like(L)
        if self.use_T:
            uT = self._mat_apply(self.W_T, L, self.mat)
            u = u + uT
            out["u_T"] = uT
        if self.use_S:
            uS = self._mat_apply(self.W_S, L - Lbar, self.mat)
            u = u + uS
            out["u_S"] = uS
        if self.use_H:
            uH = self._mat_apply(self.W_H, hvec, self.mat)
            if self.h_mode == "both":
                uH = uH + self._mat_apply(self.W_H2, hvec2, self.mat)
            u = u + uH
            out["u_H"] = uH
        out["u"] = u
        return out if return_parts else (u, L)

    def branch_statistics(self, zA: torch.Tensor, zB: torch.Tensor):
        """RMS magnitudes of the numeric branch terms (diagnostics only)."""
        with torch.no_grad():
            parts = self.forward(zA, zB, return_parts=True)
            names = {"L_rms": "L", "u_rms": "u", "u_T_rms": "u_T",
                     "u_S_rms": "u_S", "u_H_rms": "u_H", "Lbar_rms": "Lbar",
                     "hvec_rms": "hvec", "hvec2_rms": "hvec2"}
            return {key: float(parts[src].detach().float().pow(2).mean().sqrt())
                    for key, src in names.items()
                    if parts.get(src) is not None}

    def switch_to_deploy(self):
        if self.deploy:
            return self
        with torch.no_grad():
            folded, names = self.folded_weights()
            folded = folded.detach().clone()
        for name in ("W_T", "W_S", "W_H", "W_H2"):
            if hasattr(self, name):
                delattr(self, name)
        self.folded = nn.Parameter(folded)
        self._fold_names = tuple(names)
        self.deploy = True
        return self


class CurvedTARStage(nn.Module):
    """Second-scale TAR stage: curved T/S/H operator on locally normalized input.

    The fused stream is ``SiLU(1x1[L, u, L*u]) + delta`` followed by the
    existing foldable local block; ``delta = 1x1 L`` preserves the difference
    stream consumed by the manifold/difference context and edge supervision.
    ``groups=None`` uses groups of 8 channels (``groups = in_channels // 8``).
    When ``with_block=False`` the stage exposes the pre-block stream through
    :meth:`forward_pre`; :class:`ParallelCurvedTARStage` uses this to share the
    ChangeGate stage's :class:`RepLocalBlock`.
    """

    def __init__(self, in_channels: int = 32, dim: int = 64, groups: int | None = None,
                 s0=0.25, curvature: str = "learn", attn: str = "uniform",
                 h_mode: str = "cyclic", use_T: bool = True, use_S: bool = True,
                 use_H: bool = True, use_aux: bool = True,
                 use_residual: bool = True, deploy: bool = False,
                 with_block: bool = True):
        super().__init__()
        in_channels = int(in_channels)
        if groups is None:
            if in_channels % 8 != 0:
                raise ValueError(f"in_channels={in_channels} must be divisible by 8 "
                                 "when groups is not given")
            groups = in_channels // 8
        groups = int(groups)
        if in_channels % groups != 0:
            raise ValueError(f"in_channels={in_channels} must be divisible by groups={groups}")
        self.in_channels = in_channels
        self.dim = int(dim)
        self.groups = groups
        self.d = self.in_channels // self.groups
        self.deploy = bool(deploy)
        self.op = CurvedTriOp(groups=self.groups, d=self.d, s0=s0, curvature=curvature,
                              attn=attn, h_mode=h_mode, use_T=use_T, use_S=use_S,
                              use_H=use_H, deploy=deploy)
        if deploy:
            self.fuse = nn.Conv2d(3 * self.in_channels, self.dim, 1, bias=True)
            self.difference = nn.Conv2d(self.in_channels, self.dim, 1, bias=True)
        else:
            self.fuse = nn.Conv2d(3 * self.in_channels, self.dim, 1, bias=False)
            self.bn_fuse = nn.BatchNorm2d(self.dim)
            self.difference = nn.Conv2d(self.in_channels, self.dim, 1, bias=False)
            self.bn_difference = nn.BatchNorm2d(self.dim)
        self.block = (RepLocalBlock(self.dim, use_aux=use_aux,
                                    use_residual=use_residual, deploy=deploy)
                      if with_block else None)

    def forward_pre(self, P: torch.Tensor, Q: torch.Tensor, return_parts: bool = False):
        """Return ``(pre, delta)`` before the local refinement block.

        With ``return_parts=True`` an additional ``{"L", "u"}`` dict is
        returned for the optional auxiliary hyperbolic heads.
        """
        shape = P.shape
        pn = local_norm(P).reshape(shape[0], self.groups, self.d, shape[2], shape[3])
        qn = local_norm(Q).reshape(shape[0], self.groups, self.d, shape[2], shape[3])
        u, L = self.op(pn, qn)
        Lf, uf = L.flatten(1, 2), u.flatten(1, 2)
        readout = torch.cat((Lf, uf, Lf * uf), dim=1)
        if self.deploy:
            fused = F.silu(self.fuse(readout))
            delta = self.difference(Lf)
        else:
            fused = F.silu(self.bn_fuse(self.fuse(readout)))
            delta = self.bn_difference(self.difference(Lf))
        if return_parts:
            return fused + delta, delta, {"L": L, "u": u}
        return fused + delta, delta

    def branch_statistics(self, P: torch.Tensor, Q: torch.Tensor):
        """RMS magnitudes of the stage's curved branch terms on ``P, Q``."""
        shape = P.shape
        pn = local_norm(P).reshape(shape[0], self.groups, self.d, shape[2], shape[3])
        qn = local_norm(Q).reshape(shape[0], self.groups, self.d, shape[2], shape[3])
        return self.op.branch_statistics(pn, qn)

    def forward(self, P: torch.Tensor, Q: torch.Tensor):
        if self.block is None:
            raise RuntimeError("CurvedTARStage was built with with_block=False; "
                               "call forward_pre instead")
        pre, delta = self.forward_pre(P, Q)
        return self.block(pre), delta

    def switch_to_deploy(self):
        if self.deploy:
            return self
        weight, bias = fold_conv_bn(self.fuse.weight, None, self.bn_fuse)
        fuse = nn.Conv2d(3 * self.in_channels, self.dim, 1, bias=True)
        fuse.weight.data = weight.float()
        fuse.bias.data = bias.float()
        self.fuse = fuse
        weight, bias = fold_conv_bn(self.difference.weight, None, self.bn_difference)
        difference = nn.Conv2d(self.in_channels, self.dim, 1, bias=True)
        difference.weight.data = weight.float()
        difference.bias.data = bias.float()
        self.difference = difference
        for name in ("bn_fuse", "bn_difference"):
            if hasattr(self, name):
                delattr(self, name)
        self.op.switch_to_deploy()
        if self.block is not None:
            self.block.switch_to_deploy()
        self.deploy = True
        return self


class ParallelCurvedTARStage(nn.Module):
    """Run a ChangeGate front-end and a curved front-end in parallel per scale.

    The ChangeGate stage owns the single :class:`RepLocalBlock` at this scale
    (``cg_stage.block``); the curved front-end is built without its own block.
    One learnable scalar sigmoid gate with logit initialised at
    ``GATE_INIT=-4.0`` (``sigmoid(-4)≈0.018``) mixes both the pre-block
    features and the change/difference streams::

        pre   = (1 - a) * pre_cg + a * pre_curved
        delta = (1 - a) * delta_cg + a * delta_curved
        fused = cg_stage.block(pre)

    Using one shared gate keeps the gate active in the no-HRA arm, where the
    difference stream is not consumed by the context.  The gate is kept on
    this wrapper and is not folded at deployment.
    """

    def __init__(self, cg_stage, in_channels: int, dim: int = 64,
                 groups: int | None = None, s0=0.25, curvature: str = "learn",
                 attn: str = "uniform", h_mode: str = "cyclic",
                 use_T: bool = True, use_S: bool = True, use_H: bool = True,
                 gate_init: float = GATE_INIT, use_aux: bool = True,
                 use_residual: bool = True, deploy: bool = False):
        super().__init__()
        if getattr(cg_stage, "block", None) is None:
            raise ValueError("cg_stage must own the shared RepLocalBlock")
        self.cg = cg_stage
        self.curved = CurvedTARStage(
            in_channels=in_channels, dim=dim, groups=groups, s0=s0,
            curvature=curvature, attn=attn, h_mode=h_mode, use_T=use_T,
            use_S=use_S, use_H=use_H, use_aux=use_aux,
            use_residual=use_residual, deploy=deploy, with_block=False)
        self.raw_gate_fuse = nn.Parameter(torch.full((1,), float(gate_init)))
        self.deploy = bool(deploy)

    def gate_values(self):
        """Detached scalar gate shared by the curved weights in ``pre`` and ``delta``."""
        return {"curved": torch.sigmoid(self.raw_gate_fuse).detach()}

    def forward(self, P: torch.Tensor, Q: torch.Tensor, return_parts: bool = False):
        pre_cg, delta_cg = self.cg.forward_pre(P, Q)
        pre_cu, delta_cu, parts = self.curved.forward_pre(P, Q, return_parts=True)
        gate = torch.sigmoid(self.raw_gate_fuse)
        pre = (1.0 - gate) * pre_cg + gate * pre_cu
        delta = (1.0 - gate) * delta_cg + gate * delta_cu
        fused = self.cg.block(pre)
        if return_parts:
            return fused, delta, parts
        return fused, delta

    def branch_statistics(self, P: torch.Tensor, Q: torch.Tensor):
        """RMS magnitudes of the curved branch terms on this scale's input."""
        return self.curved.branch_statistics(P, Q)

    def switch_to_deploy(self):
        if self.deploy:
            return self
        self.cg.block.switch_to_deploy()
        self.curved.switch_to_deploy()
        self.deploy = True
        return self


def _feature_vector(parts: dict) -> torch.Tensor:
    L, u = parts["L"], parts["u"]
    B, G, d, H, W = L.shape
    return torch.cat((L, u, L * u), dim=2).reshape(B, 3 * G * d, H, W)


class _Encoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        return self.net(self.norm(flat)).reshape(B, H, W, -1).permute(0, 3, 1, 2)


class HypPlaneHead(nn.Module):
    """Signed distance to a learnable gyroplane through the origin.

    Selection head from the CurvedRepV9 simulation.  The MLP encodes
    ``[L, u, L*u]``; the tangent output is mapped to the hyperboloid with the
    operator's learnable curvature before scoring.  It returns per-pixel
    logits ``[B, H*W]``; :class:`CASANet` can wire it as an auxiliary head on
    each curved stage via ``head="plane"`` (the Euclidean decoder head stays).
    """

    def __init__(self, groups: int, d: int, hidden: int = 64,
                 in_dim: int | None = None):
        super().__init__()
        self.groups, self.d = groups, d
        in_dim = in_dim if in_dim is not None else 3 * groups * d
        self.encoder = _Encoder(in_dim, hidden, groups * d)
        self.w = nn.Parameter(torch.randn(groups, d) * 0.5)
        self.raw_scale = nn.Parameter(torch.full((groups,), 0.5413))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, parts: dict, op: CurvedTriOp) -> torch.Tensor:
        x = _feature_vector(parts)
        B, _, H, W = x.shape
        v = self.encoder(x).reshape(B, self.groups, self.d, H, W)
        y = exp_map(_origin(B, self.groups, self.d, H, W, x.dtype, x.device),
                    v, op.get_scale())
        yz = y[:, :, 1:]
        wn = F.normalize(self.w, dim=-1)
        proj = torch.einsum("bgdhw,gd->bghw", yz, wn)
        sc = torch.asinh(-proj)
        w = F.softplus(self.raw_scale).view(1, -1, 1, 1)
        logit = (w * sc).sum(dim=1) + self.bias
        return logit.reshape(logit.shape[0], -1)


class HypProtoHead(nn.Module):
    """Hyperbolic prototype log-sum-exp head for the same branch features.

    Selection head from the CurvedRepV9 simulation (optional alternative to
    ``HypPlaneHead``); :class:`CASANet` can wire it as the auxiliary head via
    ``head="proto"``.
    """

    def __init__(self, groups: int, d: int, prototypes: int = 2, hidden: int = 64,
                 in_dim: int | None = None):
        super().__init__()
        self.groups, self.d = groups, d
        self.prototypes = prototypes
        in_dim = in_dim if in_dim is not None else 3 * groups * d
        self.encoder = _Encoder(in_dim, hidden, groups * d)
        self.p = nn.Parameter(torch.randn(groups, 2, prototypes, d) * 0.35)
        self.raw_w = nn.Parameter(torch.full((groups,), 0.5413))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, parts: dict, op: CurvedTriOp) -> torch.Tensor:
        x = _feature_vector(parts)
        B, _, H, W = x.shape
        v = self.encoder(x).reshape(B, self.groups, self.d, H, W)
        y = exp_map(_origin(B, self.groups, self.d, H, W, x.dtype, x.device),
                    v, op.get_scale())
        yt, yz = y[:, :, 0], y[:, :, 1:]
        pz = self.p
        p0 = (1.0 + pz.square().sum(-1)).sqrt()
        dot = (torch.einsum("bghw,gck->bghwck", yt, p0)
               - torch.einsum("bgdhw,gckd->bghwck", yz, pz))
        dot = torch.logsumexp(dot, dim=-1)
        margin = dot[..., 1] - dot[..., 0]
        w = F.softplus(self.raw_w).view(1, -1, 1, 1)
        logit = (w * margin).sum(dim=1) + self.bias
        return logit.reshape(logit.shape[0], -1)
