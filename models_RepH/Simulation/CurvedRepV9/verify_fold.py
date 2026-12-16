"""Fold-equivalence and branch-gradient checks for the final v9 design."""
from __future__ import annotations

import json
from pathlib import Path

import torch

import hyperbolic as H
import operators as O
import tasks


def maxabs(a, b):
    return float((a - b).abs().max().item())


def fold_forward(op, parts):
    W, names = op.folded_weights()
    feat = torch.cat([parts[n] for n in names], dim=2)  # [B,G,K*d,H,W]
    return torch.einsum("gik,bgkhw->bgihw", W, feat), W, names


def check_case(name, kw, dtype=torch.float64):
    torch.manual_seed(7)
    G, d = 2, 4
    zA, zB = tasks.make_base(3, G, d, 5, seed=123)
    zA, zB = zA.to(dtype), zB.to(dtype)
    op = O.CurvedTriOp(G, d, s0=0.4, **kw).to(dtype)
    parts = op(zA, zB, return_parts=True)
    ufold, W, names = fold_forward(op, parts)
    d_fold = maxabs(ufold, parts["u"])
    # branch-gradient check on each trainable leaf
    op.zero_grad(set_to_none=True)
    loss = parts["u"].square().mean()
    loss.backward()
    grads = {}
    for n, p in op.named_parameters():
        grads[n] = float(0.0 if p.grad is None else p.grad.norm().item())
    # no-op guard: perturbing the first fold block must change u
    Wp = W.clone()
    Wp[:, :, 0] += 0.1
    with torch.no_grad():
        feat = torch.cat([parts[n] for n in names], dim=2)
        u2 = torch.einsum("gik,bgkhw->bgihw", Wp, feat)
    return {
        "dtype": str(dtype),
        "names": names,
        "fold_maxabs": d_fold,
        "fold_rel": d_fold / max(float(parts["u"].abs().max()), 1e-12),
        "fold_param_count": int(W.numel()),
        "train_branch_param_count": int(sum(
            p.numel() for n, p in op.named_parameters()
            if n in ("W_T", "W_S", "W_H", "W_H2"))),
        "grads": grads,
        "perturb_diff": maxabs(u2, parts["u"]),
    }


def main():
    out = {}
    final_kw = dict(use_T=True, use_S=True, use_H=True, h_mode="both", attn="hyp")
    for label, kw in [
        ("final_both", final_kw),
        ("final_uniform", dict(use_T=True, use_S=True, use_H=True, h_mode="cyclic", attn="uniform")),
        ("cyclic", dict(use_T=True, use_S=True, use_H=True, h_mode="cyclic", attn="hyp")),
        ("T+S", dict(use_T=True, use_S=True, use_H=False, attn="hyp")),
        ("T+H", dict(use_T=True, use_S=False, use_H=True, h_mode="cyclic")),
        ("S+H", dict(use_T=False, use_S=True, use_H=True, h_mode="cyclic")),
    ]:
        out[label] = check_case(label, kw, torch.float64)
        out[label + "_fp32"] = check_case(label, kw, torch.float32)
    # explicit reverse holonomy product vs the tasks.py label computation
    torch.manual_seed(0)
    G, d = 2, 4
    zA = torch.randn(2, G, d, 3, 3) * 0.3
    zB = zA + torch.randn_like(zA) * 0.15
    s = torch.tensor([0.8, 0.5])
    xa, ua = H.lift(zA, s)
    xb, ub = H.lift(zB, s)
    m, v = H.midpoint_half(ua, ub)
    L = H.feature_change(m, xa, xb, s)
    nbr = list(H.offsets(m))
    terms = [H.holonomy_terms(m, xa, xb, y) for y in nbr]
    hs, hms = zip(*[H.holonomy_pair(m, xa, xb, y) for y in nbr])
    order = list(H.CYCLIC_ORDER)
    om_f = hs[order[0]]
    for i in order[1:]:
        om_f = om_f @ hs[i]
    rev = list(reversed(order))
    om_r = hs[rev[0]]
    for i in rev[1:]:
        om_r = om_r @ hs[i]
    fwd = O.CurvedTriOp._cyclic_action(terms, L)
    rv = O.CurvedTriOp._rev_cyclic_action(terms, L)
    out["action_vs_matrix"] = {
        "fwd": maxabs(fwd, H.apply_spatial_matrix(om_f, L)),
        "rev": maxabs(rv, H.apply_spatial_matrix(om_r, L)),
        "comm": maxabs(fwd - rv, H.apply_spatial_matrix(om_f - om_r, L)),
    }
    path = Path(__file__).with_name("results") / "verify_fold.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
