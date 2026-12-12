"""H-TAR / E-TAR simulation math (shared-W gated radial re-parameterization).

Design document (RepH_1.md) equations:
  H-TAR: v = 0.5 * W (z_b - z_a) in the Euclidean characterization of the
         tangent half-difference; a = |v|; D = L(a); gate
         g = 1 + sigmoid(w_m . spatial(M) + w_a . a + w_q . |v|^2 + b);
         T = L(g a)  (same direction, geodesic length scaled by g in [1,2]).
  E-TAR: identical topology with the Euclidean analogue.
"""
from __future__ import annotations

import torch


def tar_forward(za: torch.Tensor, zb: torch.Tensor, Wm: torch.Tensor,
                gw: dict, hyp: bool = True, gate: bool = True):
    """za, zb: [B, G, D, H, W]; Wm: [D, D] shared 1x1 weight (owner W).

    Returns dict: v (tangent half difference), a (|v| per group), g (gate
    per group), T (gated vector).
    """
    wa = torch.einsum('oc,bgchw->bgohw', Wm, za)
    wb = torch.einsum('oc,bgchw->bgohw', Wm, zb)
    v = 0.5 * (wb - wa)
    a = v.norm(dim=2)                                  # [B,G,H,W]
    G = za.shape[1]
    if gate:
        a_bar = a.mean(dim=(0, 2, 3))                  # [G]
        q_bar = (v * v).sum(dim=2).mean(dim=(0, 2, 3))  # [G]
        m_bar = (0.5 * (za + zb)).mean(dim=(0, 2, 3, 4))  # [G]
        logits = gw['m'] * m_bar + gw['a'] * a_bar + gw['q'] * q_bar + gw['b']
        g = 1.0 + torch.sigmoid(logits)                # [G] in (1, 2)
    else:
        g = torch.ones(G, dtype=v.dtype)
    T = g.view(1, G, 1, 1, 1) * v
    return dict(v=v, a=a, g=g, T=T)


def identity_params(G, dtype=torch.float64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return dict(m=torch.zeros(G, dtype=dtype), a=torch.zeros(G, dtype=dtype),
                q=torch.zeros(G, dtype=dtype), b=torch.zeros(G, dtype=dtype))
