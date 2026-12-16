"""Candidate operators for the RepH v9 exploratory simulations."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import hyperbolic as H


def _mat_apply(w: torch.Tensor, x: torch.Tensor, mode: str = "full") -> torch.Tensor:
    """w [G,d,d] or [G,d] applied to x [B,G,d,H,W]."""
    if mode == "full":
        return torch.einsum("gij,bgjhw->bgihw", w, x)
    if mode == "diag":
        return x * w.view(1, -1, w.shape[-1] if w.dim() == 2 else 1, 1, 1)
    raise ValueError(mode)


def _spatial_mat_apply(mat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """mat [B,G,H,W,d,d] @ x [B,G,d,H,W] -> [B,G,d,H,W]."""
    return torch.einsum("bghwij,bgjhw->bgihw", mat, x)


class CurvedTriOp(nn.Module):
    """Three-branch curved tangent operator.

    Branches (all output tangent vectors at the centre midpoint M):
      T: W_T @ L_centre
      S: W_S @ (L_centre - sum_j alpha_j PT_{M_j->M}(L_j))
      H: W_H @ ((Omega - I) L_centre), Omega = ordered cyclic product of
         closed-loop holonomies H_+_j around the centre-pair triangle.
    """

    def __init__(self, groups=4, d=8, s0=0.25, use_T=True, use_S=True,
                 use_H=True, curvature="learn", mat="full",
                 attn="hyp", h_mode="cyclic", include_edge_h=False):
        super().__init__()
        self.groups, self.d = groups, d
        self.use_T, self.use_S, self.use_H = use_T, use_S, use_H
        self.curvature = curvature
        self.mat = mat
        self.attn = attn
        self.h_mode = h_mode
        self.include_edge_h = include_edge_h
        if curvature == "learn":
            self.log_s = nn.Parameter(torch.full((groups,), math.log(s0)))
        else:
            self.register_buffer("s_const", torch.full((groups,), float(s0)))
        shape = (groups, d, d) if mat == "full" else (groups, d)
        # deterministic orthogonal-ish init, scaled so branch outputs O(1)
        def init(shape_):
            if mat == "full":
                w = torch.empty(*shape_)
                for g in range(groups):
                    nn.init.orthogonal_(w[g])
                return nn.Parameter(w / math.sqrt(3.0))
            return nn.Parameter(torch.ones(*shape_) / math.sqrt(3.0))
        self.W_T = init(shape) if use_T else None
        self.W_S = init(shape) if use_S else None
        self.W_H = init(shape) if use_H else None
        self.W_H2 = None
        if use_H and h_mode == "both":
            self.W_H2 = init(shape)
        if use_S and attn == "hyp":
            self.raw_beta = nn.Parameter(torch.full((groups,), 0.5413))  # softplus -> ~1
            self.attn_bias = nn.Parameter(torch.zeros(groups, 8))
        if use_S and attn == "euc":
            self.raw_beta = nn.Parameter(torch.full((groups,), 0.5413))
            self.attn_bias = nn.Parameter(torch.zeros(groups, 8))
        if include_edge_h:
            self.W_HE = init(shape)

    def get_scale(self):
        return H.scales(self.log_s) if self.curvature == "learn" else self.s_const

    @staticmethod
    def _cyclic_action(terms, x):
        """Apply H_{c0} H_{c1} ... (matrix product order) to x."""
        for idx in reversed(H.CYCLIC_ORDER):
            x = H.holonomy_action(terms[idx], x, +1)
        return x

    @staticmethod
    def _rev_cyclic_action(terms, x):
        """Apply H_{c7} H_{c6} ... H_{c0} (reverse matrix product) to x."""
        for idx in H.CYCLIC_ORDER:
            x = H.holonomy_action(terms[idx], x, +1)
        return x

    def forward(self, zA, zB, return_parts=False):
        """zA, zB: [B,G,d,H,W] normalized-ish feature maps."""
        s = self.get_scale()
        xa, ua = H.lift(zA, s)
        xb, ub = H.lift(zB, s)
        m, v = H.midpoint_half(ua, ub)
        L = H.feature_change(m, xa, xb, s)          # [B,G,d,H,W]
        out = {"L": L, "m": m, "s": s, "v": v}
        u = torch.zeros_like(L)
        nbr_m = list(H.offsets(m)) if (self.use_S or self.use_H) else None
        if self.use_T:
            uT = _mat_apply(self.W_T, L, self.mat)
            u = u + uT
            out["u_T"] = uT
        if self.use_S:
            nbr_L = list(H.offsets(L))
            dvals = []
            for j in range(8):
                nsp = H.boosted_spatial(m, nbr_m[j])
                d_unit = torch.asinh(nsp.norm(dim=2, keepdim=True))
                if self.attn == "hyp":
                    dvals.append((d_unit / s.view(1, -1, 1, 1, 1)).squeeze(2))
                else:
                    # Euclidean control: raw feature-centre distance
                    dvals.append(nsp.norm(dim=2))
            dstack = torch.stack(dvals, dim=-1)      # [B,G,H,W,8]
            if self.attn == "uniform":
                aw = torch.full_like(dstack, 0.125)
            else:
                beta = F.softplus(self.raw_beta).view(1, -1, 1, 1, 1)
                logits = -beta * dstack.square() + self.attn_bias.view(1, -1, 1, 1, 8)
                aw = torch.softmax(logits, dim=-1)
            Lbar = torch.zeros_like(L)
            for j in range(8):
                pt = H.transport_feature(nbr_m[j], nbr_L[j], m, s)
                Lbar = Lbar + aw[..., j].unsqueeze(2) * pt
            uS = _mat_apply(self.W_S, L - Lbar, self.mat)
            u = u + uS
            out["u_S"] = uS
            out["attn"] = aw
            out["Lbar"] = Lbar
        if self.use_H:
            terms = [H.holonomy_terms(m, xa, xb, nbr_m[j]) for j in range(8)]
            hvec, hvec2 = None, None
            fwd = None
            if self.h_mode in ("cyclic", "commutator", "both", "reverse"):
                fwd = self._cyclic_action(terms, L)
                rev = self._rev_cyclic_action(terms, L)
            if self.h_mode in ("cyclic", "both"):
                hvec = fwd - L
            if self.h_mode == "reverse":
                hvec = rev - L
            if self.h_mode == "commutator":
                hvec = fwd - rev
            if self.h_mode == "both":
                hvec2 = fwd - rev
            if self.h_mode in ("abelian", "edge_sum"):
                hvec = torch.zeros_like(L)
                for t in terms:
                    hvec = hvec + (H.holonomy_action(t, L, +1) - L)
            if self.h_mode == "edge_mean":
                hvec = torch.zeros_like(L)
                for t in terms:
                    hvec = hvec + (H.holonomy_action(t, L, +1) - L) / 8.0
            if self.h_mode in ("odd", "even"):
                hvec = torch.zeros_like(L)
                for t in terms:
                    hpL = H.holonomy_action(t, L, +1)
                    hmL = H.holonomy_action(t, L, -1)
                    if self.h_mode == "odd":
                        hvec = hvec + 0.5 * (hpL - hmL) / 8.0
                    else:
                        hvec = hvec + (0.5 * (hpL + hmL) - L) / 8.0
            if hvec is None:
                raise ValueError(self.h_mode)
            if self.h_mode == "both":
                uH = _mat_apply(self.W_H, hvec, self.mat) + _mat_apply(self.W_H2, hvec2, self.mat)
            else:
                uH = _mat_apply(self.W_H, hvec, self.mat)
            if self.include_edge_h:
                rot_e = torch.zeros_like(L)
                for t in terms:
                    rot_e = rot_e + (H.holonomy_action(t, L, +1) - L)
                uH = uH + _mat_apply(self.W_HE, rot_e, self.mat)
                out["edge_h"] = rot_e
            u = u + uH
            out["u_H"] = uH
            out["hvec"] = hvec
            out["hvec2"] = hvec2
        out["u"] = u
        if return_parts:
            return out
        return u, L

    def folded_weights(self):
        """Deploy single fused linear map (full mat) from branch coefficients.

        Returns (W_fused [G,d,d*K], feature_names) such that
        u = sum_k W_fused[:, :, k*d:(k+1)*d] @ feature_k.
        """
        if self.mat != "full":
            raise ValueError("folded_weights implemented for full matrices")
        blocks, names = [], []

        def add(w):
            blocks.append(w)

        # L coefficient: W_T + W_S (if present)
        wL = None
        if self.use_T:
            wL = self.W_T
        if self.use_S:
            wL = self.W_S if wL is None else wL + self.W_S
        if wL is not None:
            add(wL); names.append("L")
        if self.use_S:
            add(-self.W_S); names.append("Lbar")
        if self.use_H:
            add(self.W_H)
            names.append("hvec")
            if self.h_mode == "both":
                add(self.W_H2); names.append("hvec2")
        if self.include_edge_h:
            add(self.W_HE); names.append("edge_h")
        return torch.cat(blocks, dim=-1), names


class OldV9Op(nn.Module):
    """Old v9 HolonomyTAR deployed single-form control.

    Uses per-(group, edge) deployable alpha/beta (a+c/sqrt2, b+c/sqrt2).
    s is fixed or learnable per group.
    """

    def __init__(self, groups=4, d=8, s0=0.133779, curvature="fixed"):
        super().__init__()
        self.groups, self.d = groups, d
        self.curvature = curvature
        if curvature == "learn":
            self.log_s = nn.Parameter(torch.full((groups,), math.log(s0)))
        else:
            self.register_buffer("s_const", torch.full((groups,), float(s0)))
        self.alpha = nn.Parameter(torch.ones(groups, 8))
        self.beta = nn.Parameter(torch.ones(groups, 8))

    def get_scale(self):
        return H.scales(self.log_s) if self.curvature == "learn" else self.s_const

    def forward(self, zA, zB, return_parts=False):
        s = self.get_scale()
        xa, ua = H.lift(zA, s)
        xb, ub = H.lift(zB, s)
        m, v = H.midpoint_half(ua, ub)
        L = H.feature_change(m, xa, xb, s)
        nbr_m = list(H.offsets(m))
        # per-group scale broadcast
        sb = s.view(1, -1, 1, 1, 1)
        p = v.square().sum(2, keepdim=True)
        den_r = (sb.square() + p).sqrt()
        r = v / den_r
        U = torch.zeros_like(v)
        for j, y in enumerate(nbr_m):
            n = H.boosted_spatial(m, y)
            q = n.square().sum(2, keepdim=True)
            b = (v * n).sum(2, keepdim=True)
            d = (1.0 + p).sqrt() + (1.0 + q).sqrt()
            g = (p * q - b * b).clamp_min(0.0)
            den2 = d * d + g
            x = self.alpha[:, j].view(1, -1, 1, 1, 1) * g / (sb.square() + p).sqrt()
            yy = self.beta[:, j].view(1, -1, 1, 1, 1) * d / (sb.square() + q).sqrt()
            uj = 2.0 * ((x + yy * q) * v - yy * b * n) / den2
            U = U + uj / 8.0
        # convert old U into a feature-scale tangent for the probe comparison
        # U is already a tangent-like spatial vector at M; keep scale factor 2/s
        U_feat = U * (2.0 / sb)
        if return_parts:
            return {"L": L, "u": U_feat, "U_raw": U, "r": r, "v": v}
        return U_feat, L


class EuclideanOp(nn.Module):
    """Capacity-matched Euclidean control: 3 branches but no curvature."""

    def __init__(self, groups=4, d=8, mat="full"):
        super().__init__()
        self.groups, self.d = groups, d
        self.mat = mat
        shape = (groups, d, d) if mat == "full" else (groups, d)

        def init():
            if mat == "full":
                w = torch.empty(*shape)
                for g in range(groups):
                    nn.init.orthogonal_(w[g])
                return nn.Parameter(w / math.sqrt(3.0))
            return nn.Parameter(torch.ones(*shape) / math.sqrt(3.0))
        self.W_T, self.W_S, self.W_E = init(), init(), init()
        self.bias = nn.Parameter(torch.zeros(groups, 8))
        self.raw_beta = nn.Parameter(torch.full((groups,), 0.5413))

    def forward(self, zA, zB, return_parts=False):
        # Euclidean midpoint and half difference in raw normalized features
        L = zB - zA
        v = 0.5 * (zB - zA)
        nbr_va = list(H.offsets(v))
        nbr_ma = list(H.offsets(0.5 * (zA + zB)))
        m = 0.5 * (zA + zB)
        dstack = torch.stack([
            (nbr_va[j] - v).square().sum(2) for j in range(8)
        ], dim=-1)  # [B,G,H,W,8]
        beta = F.softplus(self.raw_beta).view(1, -1, 1, 1, 1)
        aw = torch.softmax(-beta * dstack + self.bias.view(1, -1, 1, 1, 8), dim=-1)
        Lbar = torch.zeros_like(v)
        for j in range(8):
            Lbar = Lbar + aw[..., j].unsqueeze(2) * nbr_va[j]
        # Euclidean "third branch": cubic/elementwise interaction with local mean
        loc = torch.zeros_like(v)
        for j in range(8):
            loc = loc + aw[..., j].unsqueeze(2) * nbr_va[j]
        uT = _mat_apply(self.W_T, v, self.mat) * 2.0
        uS = _mat_apply(self.W_S, v - Lbar, self.mat) * 2.0
        uE = _mat_apply(self.W_E, (v - loc) * v.abs(), self.mat) * 2.0
        u = uT + uS + uE
        out = {"L": L, "u": u, "u_T": uT, "u_S": uS, "u_H": uE, "v": v}
        if return_parts:
            return out
        return u, L


def feature_vector(op, zA, zB):
    """Shared probe input from an operator: [L, u, L*u] flattened over G,d."""
    u, L = op(zA, zB)
    B = L * u
    Bsz = L.shape[0]
    return torch.cat((L.flatten(1, 2), u.flatten(1, 2), B.flatten(1, 2)), 1).reshape(
        Bsz, 3 * L.shape[1] * L.shape[2], L.shape[3], L.shape[4])


def feature_tensor(op, zA, zB):
    u, L = op(zA, zB)
    return torch.cat((L.flatten(1, 2), u.flatten(1, 2), (L * u).flatten(1, 2)), 1)
