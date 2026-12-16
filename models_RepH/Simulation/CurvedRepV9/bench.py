"""Training/evaluation loop for CurvedRepV9 synthetic mechanism benchmarks."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import decision as D
import hyperbolic as H
import operators as O
import tasks


def build_model(name: str, G: int, d: int, s_init: float):
    s_init_t = torch.full((G,), s_init)
    kw = dict(groups=G, d=d, s0=s_init)
    if name == "euc":
        return O.EuclideanOp(G, d)
    if name == "old_v9_fixed":
        return O.OldV9Op(G, d, s0=s_init, curvature="fixed")
    if name == "old_v9_learn":
        return O.OldV9Op(G, d, s0=s_init, curvature="learn")
    parts = name.split("+")
    if len(parts) == 1:
        mode = parts[0]
    else:
        mode = parts[0]
    # syntax: T, S, H_cyclic, H_comm, H_ab, H_rev, full_comm, ...
    if name.startswith("full"):
        if name == "full_comm":
            return O.CurvedTriOp(**kw, h_mode="commutator")
        if name == "full_both":
            return O.CurvedTriOp(**kw, h_mode="both")
        if name == "full_cyclic":
            return O.CurvedTriOp(**kw, h_mode="cyclic")
        if name == "full_cyclic_diag":
            return O.CurvedTriOp(**kw, h_mode="cyclic", mat="diag")
        if name == "full_edge":
            return O.CurvedTriOp(**kw, h_mode="edge_mean")
        if name == "full_odd":
            return O.CurvedTriOp(**kw, h_mode="odd")
        if name == "full_even":
            return O.CurvedTriOp(**kw, h_mode="even")
        if name == "full_ab":
            return O.CurvedTriOp(**kw, h_mode="abelian")
        if name == "full_rev":
            return O.CurvedTriOp(**kw, h_mode="reverse")
        if name == "full_comm_diag":
            return O.CurvedTriOp(**kw, h_mode="commutator", mat="diag")
        if name == "full_comm_uniform":
            return O.CurvedTriOp(**kw, h_mode="commutator", attn="uniform")
        if name == "full_cyclic_uniform":
            return O.CurvedTriOp(**kw, h_mode="cyclic", attn="uniform")
        if name == "full_cyclic_eucattn":
            return O.CurvedTriOp(**kw, h_mode="cyclic", attn="euc")
        if name == "full_both_uniform":
            return O.CurvedTriOp(**kw, h_mode="both", attn="uniform")
        if name == "full_both_eucattn":
            return O.CurvedTriOp(**kw, h_mode="both", attn="euc")
        if name == "full_comm_fixed":
            return O.CurvedTriOp(**kw, h_mode="commutator", curvature="fixed")
        if name == "full_both_fixed":
            return O.CurvedTriOp(**kw, h_mode="both", curvature="fixed")
        if name == "full_cyclic_fixed":
            return O.CurvedTriOp(**kw, h_mode="cyclic", curvature="fixed")
        raise ValueError(name)
    if name == "T":
        return O.CurvedTriOp(**kw, use_T=True, use_S=False, use_H=False, curvature="fixed")
    if name == "T_learn":
        return O.CurvedTriOp(**kw, use_T=True, use_S=False, use_H=False, curvature="learn")
    if name == "S":
        return O.CurvedTriOp(**kw, use_T=False, use_S=True, use_H=False, curvature="learn")
    if name == "H_comm":
        return O.CurvedTriOp(**kw, use_T=False, use_S=False, use_H=True,
                             h_mode="commutator", curvature="learn")
    if name == "H_comm_fixed":
        return O.CurvedTriOp(**kw, use_T=False, use_S=False, use_H=True,
                             h_mode="commutator", curvature="fixed")
    if name == "H_cyclic":
        return O.CurvedTriOp(**kw, use_T=False, use_S=False, use_H=True,
                             h_mode="cyclic", curvature="learn")
    if name == "H_edge":
        return O.CurvedTriOp(**kw, use_T=False, use_S=False, use_H=True,
                             h_mode="edge_mean", curvature="learn")
    if name == "H_odd":
        return O.CurvedTriOp(**kw, use_T=False, use_S=False, use_H=True,
                             h_mode="odd", curvature="learn")
    if name == "H_even":
        return O.CurvedTriOp(**kw, use_T=False, use_S=False, use_H=True,
                             h_mode="even", curvature="learn")
    if name == "H_ab":
        return O.CurvedTriOp(**kw, use_T=False, use_S=False, use_H=True,
                             h_mode="abelian", curvature="learn")
    if name == "T+S":
        return O.CurvedTriOp(**kw, use_T=True, use_S=True, use_H=False, curvature="learn")
    if name == "T+H_comm":
        return O.CurvedTriOp(**kw, use_T=True, use_S=False, use_H=True,
                             h_mode="commutator", curvature="learn")
    if name == "S+H_comm":
        return O.CurvedTriOp(**kw, use_T=False, use_S=True, use_H=True,
                             h_mode="commutator", curvature="learn")
    if name == "T+H_cyclic":
        return O.CurvedTriOp(**kw, use_T=True, use_S=False, use_H=True,
                             h_mode="cyclic", curvature="learn")
    if name == "S+H_cyclic":
        return O.CurvedTriOp(**kw, use_T=False, use_S=True, use_H=True,
                             h_mode="cyclic", curvature="learn")
    raise ValueError(name)


class Probe(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, f):
        b, c, h, w = f.shape
        ff = f.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return self.net(self.norm(ff)).squeeze(-1)


def forward_logits(op, probe, head, zA, zB):
    if head == "euc":
        return probe(O.feature_tensor(op, zA, zB))
    return probe(op(zA, zB, return_parts=True), op)


def auc_score(scores, labels):
    # labels binary float
    s = scores.reshape(-1)
    y = labels.reshape(-1)
    npos = (y > 0.5).sum()
    nneg = y.numel() - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    order = torch.argsort(s)
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(1, s.numel() + 1, dtype=torch.float)
    # average ties
    return ((ranks[y > 0.5].sum() - npos * (npos + 1) / 2) / (npos * nneg)).item()


@torch.no_grad()
def evaluate(op, probe, head, zA, zB, y, bs=32):
    op.eval(); probe.eval()
    logits = []
    for i in range(0, zA.shape[0], bs):
        za, zb = zA[i:i + bs], zB[i:i + bs]
        logits.append(forward_logits(op, probe, head, za, zb))
    logits = torch.cat(logits, 0)
    yflat = y.reshape(logits.shape[0], -1)
    loss = F.binary_cross_entropy_with_logits(logits, yflat).item()
    acc = ((logits > 0) == (yflat > 0.5)).float().mean().item()
    auc = auc_score(logits, yflat)
    pred = logits > 0
    pos = yflat > 0.5
    tp = (pred & pos).sum().item()
    fp = (pred & ~pos).sum().item()
    fn = (~pred & pos).sum().item()
    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
    return {"loss": loss, "acc": acc, "auc": auc, "f1": f1}


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    G, d, hw = args.groups, args.dim, args.hw
    zA_tr, zB_tr = tasks.make_base(args.n_train, G, d, hw, seed=1000 + args.seed)
    zA_va, zB_va = tasks.make_base(args.n_val, G, d, hw, seed=2000 + args.seed,
                                   smooth_a=args.smooth_a, smooth_delta=args.smooth_delta)
    s_true = torch.tensor([float(x) for x in args.s_true.split(",")])
    assert s_true.numel() == G
    sc_tr = tasks.true_scores(zA_tr, zB_tr, s_true)
    sc_va = tasks.true_scores(zA_va, zB_va, s_true)
    y_tr = tasks.relabel(sc_tr, args.task)
    y_va = tasks.relabel(sc_va, args.task)
    op = build_model(args.model, G, d, args.s_init)
    if args.s_fixed_per_group and hasattr(op, "s_const"):
        vals = [float(x) for x in args.s_fixed_per_group.split(",")]
        assert len(vals) == G
        op.s_const.copy_(torch.tensor(vals))
    elif args.s_fixed_per_group and hasattr(op, "log_s"):
        # freeze a learnable-curvature model at requested per-group scales
        vals = torch.tensor([float(x) for x in args.s_fixed_per_group.split(",")])
        assert len(vals) == G
        with torch.no_grad():
            op.log_s.copy_(torch.log(vals))
        del op._parameters["log_s"]
        op.register_buffer("s_const", vals)
        op.curvature = "fixed"
    nparams = sum(p.numel() for p in op.parameters())
    if args.head == "euc":
        probe = Probe(3 * G * d, args.hidden)
    elif args.head == "hyp_proto":
        probe = D.HypProtoHead(G, d, args.protos)
    elif args.head == "hyp_plane":
        probe = D.HypPlaneHead(G, d)
    else:
        raise ValueError(args.head)
    nparams_head = sum(p.numel() for p in probe.parameters())
    lr_head = args.lr if args.lr_head is None else args.lr_head
    params = [
        {"params": [p for n, p in op.named_parameters() if n != "log_s"], "lr": args.lr},
        {"params": [p for n, p in op.named_parameters() if n == "log_s"], "lr": args.lr_s},
        {"params": probe.parameters(), "lr": lr_head},
    ]
    params = [p for p in params if p["params"]]
    opt = torch.optim.AdamW(params, weight_decay=args.wd)
    gen = torch.Generator().manual_seed(args.seed + 7)
    step_times = []
    hist = []
    for step in range(1, args.steps + 1):
        t0 = time.time()
        op.train(); probe.train()
        idx = torch.randint(0, zA_tr.shape[0], (args.batch,), generator=gen)
        za, zb, yy = zA_tr[idx], zB_tr[idx], y_tr[idx]
        logits = forward_logits(op, probe, args.head, za, zb)
        loss = F.binary_cross_entropy_with_logits(logits, yy.reshape(logits.shape[0], -1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step_times.append(time.time() - t0)
        if step % args.eval_every == 0 or step == args.steps:
            with torch.no_grad():
                op.eval(); probe.eval()
                sc = evaluate(op, probe, args.head, zA_va, zB_va, y_va, bs=args.eval_bs)
            s_val = op.get_scale().detach().tolist() if hasattr(op, "get_scale") else None
            hist.append({"step": step, "loss": loss.item(), **sc,
                         "s": [round(float(v), 5) for v in s_val] if s_val else None})
    final = hist[-1]
    if hasattr(op, "log_s"):
        learned = op.get_scale().detach().tolist()
    elif hasattr(op, "s_const"):
        learned = op.s_const.tolist()
    else:
        learned = None
    res = {
        "model": args.model, "task": args.task, "head": args.head,
        "groups": G, "dim": d, "hw": hw,
        "s_true": s_true.tolist(), "s_init": args.s_init, "seed": args.seed,
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "lr_s": args.lr_s,
        "lr_head": lr_head, "protos": args.protos if args.head == "hyp_proto" else None,
        "nparams_op": nparams, "nparams_head": nparams_head,
        "final": final, "learned_s": learned,
        "mean_step_sec": sum(step_times) / len(step_times),
        "hist": hist,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("model", "task", "final", "learned_s", "mean_step_sec")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="full_comm")
    ap.add_argument("--task", default="J")
    ap.add_argument("--head", default="euc", choices=["euc", "hyp_proto", "hyp_plane"])
    ap.add_argument("--protos", type=int, default=2)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--dim", type=int, default=4)
    ap.add_argument("--hw", type=int, default=6)
    ap.add_argument("--s-true", default="1.0,0.6")
    ap.add_argument("--s-init", type=float, default=0.134)
    ap.add_argument("--s-fixed-per-group", default=None)
    ap.add_argument("--n-train", type=int, default=384)
    ap.add_argument("--n-val", type=int, default=192)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-s", type=float, default=1e-2)
    ap.add_argument("--lr-head", type=float, default=None)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--smooth-a", type=float, default=0.8)
    ap.add_argument("--smooth-delta", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--out", default="results/raw/run.json")
    args = ap.parse_args()
    run(args)
