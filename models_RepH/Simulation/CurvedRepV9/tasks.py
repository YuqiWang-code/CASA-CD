"""Synthetic geometric tasks for evaluating CurvedRepV9 mechanisms."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import hyperbolic as H


def gaussian_blur5(x: torch.Tensor, sigma: float, depthwise_groups: int | None = None):
    """x [N,C,H,W] -> depthwise Gaussian blur with replicate padding."""
    if sigma <= 0:
        return x.clone()
    r = 2
    xs = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    k = k / k.sum()
    k2 = k[:, None] * k[None, :]
    k2 = k2.expand(x.shape[1], 1, 2 * r + 1, 2 * r + 1).contiguous()
    return F.conv2d(F.pad(x, (r, r, r, r), mode="replicate"), k2, groups=x.shape[1])


def _std1(x):
    return (x - x.mean(dim=(0, 1), keepdim=True)) / x.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def make_base(n, G, d, hw, seed=0, smooth_a=0.8, smooth_delta=0.7, delta_scale=0.8):
    """Generate paired raw normalized feature fields [n,G,d,hw,hw].

    The input distribution is shared across all task labels so that each task is
    a counterfactual relabeling of the same geometry.
    """
    g = torch.Generator().manual_seed(seed)
    zA = _std1(gaussian_blur5(torch.randn(n, G * d, hw, hw, generator=g), smooth_a))
    smooth = gaussian_blur5(torch.randn(n, G * d, hw, hw, generator=g), smooth_delta)
    white = torch.randn(n, G * d, hw, hw, generator=g)
    delta = smooth / smooth.std().clamp_min(1e-6) * 0.7 + white * 0.3
    delta = delta - delta.mean(dim=(0, 1), keepdim=True)
    delta = delta / delta.std().clamp_min(1e-6) * delta_scale
    zB = zA + delta
    # to [n,G,d,h,w]
    zA = zA.reshape(n, G, d, hw, hw)
    zB = zB.reshape(n, G, d, hw, hw)
    return zA.contiguous(), zB.contiguous()


@torch.no_grad()
def true_scores(zA, zB, s_true, chunk=16):
    """True geometric scores and labels-related quantities in FP32 (same math)."""
    n = zA.shape[0]
    outs = {k: [] for k in (
        "L_norm", "Lbar_resid", "holo_cyclic", "holo_abelian",
        "holo_nc", "holo_comm", "holo_reverse", "naive_resid", "delta_norm",
        "holo_odd", "holo_even", "holo_edge",
    )}
    for st in range(0, n, chunk):
        za = zA[st:st + chunk]
        zb = zB[st:st + chunk]
        s = s_true
        xa, ua = H.lift(za, s)
        xb, ub = H.lift(zb, s)
        m, v = H.midpoint_half(ua, ub)
        L = H.feature_change(m, xa, xb, s)
        nbrm = list(H.offsets(m))
        nbrL = list(H.offsets(L))
        # residual from transported neighbor mean
        Lbar = torch.zeros_like(L)
        naiver = torch.zeros_like(L)
        hs, hms = [], []
        for j in range(8):
            pt = H.transport_feature(nbrm[j], nbrL[j], m, s)
            Lbar = Lbar + pt / 8.0
            naiver = naiver + nbrL[j] / 8.0
            hp, hm = H.holonomy_pair(m, xa, xb, nbrm[j])
            hs.append(hp)
            hms.append(hm)
        eye = torch.eye(H.D, dtype=L.dtype, device=L.device)
        # cyclic forward product
        Om_f = hs[0]
        for idx in H.CYCLIC_ORDER[1:]:
            Om_f = Om_f @ hs[idx]
        # reverse cyclic (opposite traversal)
        rev_order = list(reversed(H.CYCLIC_ORDER))
        Om_r = hs[rev_order[0]]
        for idx in rev_order[1:]:
            Om_r = Om_r @ hs[idx]
        hf = H.apply_spatial_matrix(Om_f, L) - L
        hr = H.apply_spatial_matrix(Om_r, L) - L
        ab = torch.zeros_like(L)
        odd = torch.zeros_like(L)
        even = torch.zeros_like(L)
        edge = torch.zeros_like(L)
        for j in range(8):
            hpL = H.apply_spatial_matrix(hs[j], L)
            hmL = H.apply_spatial_matrix(hms[j], L)
            ab = ab + (hpL - L)
            odd = odd + 0.5 * (hpL - hmL) / 8.0
            even = even + (0.5 * (hpL + hmL) - L) / 8.0
            edge = edge + (hpL - L) / 8.0
        outs["L_norm"].append(L.norm(dim=2))
        outs["Lbar_resid"].append((L - Lbar).norm(dim=2))
        outs["holo_cyclic"].append(hf.norm(dim=2))
        outs["holo_abelian"].append(ab.norm(dim=2))
        outs["holo_nc"].append((hf - ab).norm(dim=2))
        outs["holo_comm"].append((hf - hr).norm(dim=2))
        outs["holo_reverse"].append(hr.norm(dim=2))
        outs["naive_resid"].append((L - naiver).norm(dim=2))
        outs["delta_norm"].append((zb - za).square().sum(2).sqrt())
        outs["holo_odd"].append(odd.norm(dim=2))
        outs["holo_even"].append(even.norm(dim=2))
        outs["holo_edge"].append(edge.norm(dim=2))
    return {k: torch.cat(v, dim=0) for k, v in outs.items()}


def relabel(scores, task, cfg=None):
    """Build binary labels from true score fields [n,G,H,W]."""
    cfg = cfg or {}
    if task in ("T", "S", "H", "Hnc", "Hcomm", "rev", "Hedge", "Hodd",
                "J", "J2", "Jorth"):
        if task == "T":
            sc = scores["L_norm"]
        elif task == "S":
            sc = scores["Lbar_resid"]
        elif task == "H":
            sc = scores["holo_cyclic"]
        elif task == "Hnc":
            sc = scores["holo_nc"]
        elif task == "rev":
            sc = scores["holo_reverse"]
        elif task == "Hcomm":
            sc = scores["holo_comm"]
        elif task == "Hedge":
            sc = scores["holo_edge"]
        elif task == "Hodd":
            sc = scores["holo_odd"]
        elif task in ("J", "J2"):
            def zn(x):
                return (x - x.mean()) / x.std().clamp_min(1e-9)
            hkey = "holo_comm" if task == "J2" else "holo_cyclic"
            sc = (zn(scores["L_norm"]) + zn(scores["Lbar_resid"])
                  + zn(scores[hkey]))
        elif task == "Jorth":
            def zn(x):
                return (x - x.mean()) / x.std().clamp_min(1e-9)
            z0 = zn(scores["L_norm"])
            z1 = zn(scores["Lbar_resid"])
            z2 = zn(scores["holo_cyclic"])
            r1 = zn(z1 - (z0 * z1).mean() * z0)
            r2 = zn(z2 - (z0 * z2).mean() * z0 - (r1 * z2).mean() * r1)
            sc = z0 + r1 + r2
        # combine the per-group score maps into one per-pixel task
        if sc.dim() == 4:
            sc = sc.mean(dim=1)
        flat = sc.flatten()
        med = flat.median()
        return (sc > med).float()
    raise ValueError(task)
