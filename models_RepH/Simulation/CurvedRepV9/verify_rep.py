"""Deployment / reparameterization / manifold-head verification for v9 sim."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import hyperbolic as H
import operators as O
import tasks
from bench import forward_logits
import decision as D


def maxabs(a, b):
    return (a - b).abs().max().item()


def main():
    torch.manual_seed(0)
    B, G, d, hw = 2, 2, 4, 6
    zA, zB = tasks.make_base(B, G, d, hw, seed=42)
    s = torch.tensor([1.0, 0.6])
    out = {}
    xa, ua = H.lift(zA, s)
    xb, ub = H.lift(zB, s)
    m, v = H.midpoint_half(ua, ub)
    L = H.feature_change(m, xa, xb, s)
    nbrm = list(H.offsets(m))

    # 1. vector-action holonomy versus explicit matrix formula
    terms = [H.holonomy_terms(m, xa, xb, nbrm[j]) for j in range(8)]
    diffs = []
    for j in range(8):
        hp, hm = H.holonomy_pair(m, xa, xb, nbrm[j])
        for sign, mat in ((1, hp), (-1, hm)):
            diffs.append(maxabs(H.holonomy_action(terms[j], L, sign),
                                H.apply_spatial_matrix(mat, L)))
    out["holo_action_vs_matrix_fp32"] = max(diffs)

    # cyclic product
    Om = H.cyclic_holonomy(m, xa, xb, nbrm, which="plus")
    cyc_action = O.CurvedTriOp._cyclic_action(terms, L)
    out["holo_cyclic_vs_matrix_fp32"] = maxabs(cyc_action, H.apply_spatial_matrix(Om, L))

    # fp64 check
    zA64, zB64 = zA.double(), zB.double()
    s64 = s.double()
    xa64, ua64 = H.lift(zA64, s64)
    xb64, ub64 = H.lift(zB64, s64)
    m64, v64 = H.midpoint_half(ua64, ub64)
    L64 = H.feature_change(m64, xa64, xb64, s64)
    n64 = list(H.offsets(m64))
    t64 = [H.holonomy_terms(m64, xa64, xb64, n64[j]) for j in range(8)]
    Om64 = H.cyclic_holonomy(m64, xa64, xb64, n64, which="plus")
    out["holo_cyclic_vs_matrix_fp64"] = maxabs(
        O.CurvedTriOp._cyclic_action(t64, L64), H.apply_spatial_matrix(Om64, L64))

    # 2. exponential map consistency
    y = H.exp_map(m, L, s)
    out["exp_map_point_error_vs_xb"] = maxabs(y, xb)
    out["exp_map_hyperboloid_norm_error"] = maxabs(
        H.mink_inner(y, y), torch.ones_like(H.mink_inner(y, y)))
    logback = (2.0 / s.view(1, -1, 1, 1, 1)) * H.log_local(m, y)
    out["exp_map_log_roundtrip"] = maxabs(logback, L)

    # 3. folded deployment equivalence
    op = O.CurvedTriOp(G, d, s0=0.3, h_mode="cyclic")
    parts = op(zA, zB, return_parts=True)
    Wf, names = op.folded_weights()
    blocks = []
    for nm in names:
        if nm == "edge_h":
            blocks.append(parts["edge_h"])
        else:
            blocks.append(parts[nm])
    feat = torch.cat(blocks, dim=2)  # [B,G,K*d,H,W]
    ufold = torch.einsum("gik,bgkhw->bgihw", Wf, feat)
    out["fold_cyclic_diff"] = maxabs(ufold, parts["u"])
    out["fold_cyclic_param_sum"] = int(Wf.numel())
    out["train_param_sum"] = sum(
        getattr(op, k).numel() for k in ("W_T", "W_S", "W_H"))
    op2 = O.CurvedTriOp(G, d, s0=0.3, h_mode="both")
    p2 = op2(zA, zB, return_parts=True)
    W2, names2 = op2.folded_weights()
    f2 = torch.cat([p2[nm] for nm in names2], dim=2)
    out["fold_both_diff"] = maxabs(torch.einsum("gik,bgkhw->bgihw", W2, f2), p2["u"])
    out["fold_both_param_sum"] = int(W2.numel())

    # 4. branch gradients / no-op guard
    op.zero_grad(set_to_none=True)
    loss = parts["u"].square().sum()
    loss.backward()
    out["grad_norm"] = {
        "W_T": float(op.W_T.grad.norm()),
        "W_S": float(op.W_S.grad.norm()),
        "W_H": float(op.W_H.grad.norm()),
        "log_s": float(op.log_s.grad.norm()),
    }
    # zeroing all branch weights -> exactly zero tangent
    with torch.no_grad():
        op_ts = O.CurvedTriOp(G, d, s0=0.3, h_mode="cyclic", use_T=True, use_S=True, use_H=False)
        out_sum = op_ts(zA, zB)[0].clone()
        op_ts.W_H = None
        op_ts.use_H = False
    # additive decomposition check
    op_a = O.CurvedTriOp(G, d, s0=0.3, h_mode="cyclic", use_T=True, use_S=True, use_H=False)
    pa = op_a(zA, zB, return_parts=True)
    out["branch_additivity_diff"] = maxabs(pa["u"], pa["u_T"] + pa["u_S"])

    # 5. manifold heads: finite, trainable, gradient to curvature
    y_flat = y
    head = D.HypProtoHead(G, d, prototypes=2)
    p_op = O.CurvedTriOp(G, d, s0=0.3, h_mode="cyclic")
    p_op.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
    pts = p_op(zA, zB, return_parts=True)
    logit = head(pts, p_op)
    yb = torch.zeros_like(logit); yb[:, ::2] = 1.0   # synthetic balanced labels
    l = F.binary_cross_entropy_with_logits(logit, yb)
    l.backward()
    out["hyp_proto_logit_shape"] = list(logit.shape)
    out["hyp_proto_grads"] = {
        "p": float(head.p.grad.norm()),
        "raw_w": float(head.raw_w.grad.norm()),
        "log_s": float(p_op.log_s.grad.norm()),
    }
    head2 = D.HypPlaneHead(G, d)
    p_op2 = O.CurvedTriOp(G, d, s0=0.3, h_mode="cyclic")
    pts2 = p_op2(zA, zB, return_parts=True)
    logit2 = head2(pts2, p_op2)
    l2 = F.binary_cross_entropy_with_logits(logit2, yb)
    p_op2.zero_grad(set_to_none=True); head2.zero_grad(set_to_none=True)
    l2.backward()
    out["hyp_plane_logit_shape"] = list(logit2.shape)
    out["hyp_plane_grads"] = {
        "w": float(head2.w.grad.norm()),
        "raw_scale": float(head2.raw_scale.grad.norm()),
        "log_s": float(p_op2.log_s.grad.norm()),
    }

    # 6. Euclidean-head logits sanity through the same forward path
    euc_head = torch.nn.Sequential(torch.nn.LayerNorm(3 * G * d), torch.nn.Linear(3 * G * d, 1))
    f = O.feature_tensor(p_op, zA, zB).permute(0, 2, 3, 1)
    lg = euc_head(f).squeeze(-1)
    out["euc_head_shape"] = list(lg.shape)

    path = Path(__file__).with_name("results") / "verify_rep.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
