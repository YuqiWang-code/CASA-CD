# -*- coding: utf-8 -*-
"""S0 smoke for LA-LGR-Corrected (R0.2): synthetic shapes + REAL train batch.

Two modes:
  * default (synthetic): random tensors only prove shapes/identity/deploy; the
    loss is BCEWithLogits on the RAW logits (forward(..., return_aux=True)).
  * --real-data: loads a real train batch (A/B/label lists) and runs 3 Adam
    steps with the real label mask; prints fresh-init branch gradients and the
    low-rank auxiliary activation after the first step.

usage:
  python tools/smoke_la_corrected.py --arm h-la-c-rep
  python tools/smoke_la_corrected.py --arm h-la-c-rep --real-data \
      --dataset-root /share_datasets/CD/SYSU-CD-256 --steps 3
"""
import argparse
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from model.casa_net import CASANet
from model.layers.la_lgr_corrected import LA_CORRECTED_ARMS, low_rank_parts

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def real_batch(root, size=256, count=4):
    names = [line.strip() for line in
             open(Path(root) / "list" / "train.txt", encoding="utf-8") if line.strip()]
    imgs, labels = [], []
    for name in names[:count]:
        pre = cv2.cvtColor(cv2.imread(str(Path(root) / "A" / name)), cv2.COLOR_BGR2RGB)
        post = cv2.cvtColor(cv2.imread(str(Path(root) / "B" / name)), cv2.COLOR_BGR2RGB)
        lab = cv2.imread(str(Path(root) / "label" / name), 0)
        pre = (cv2.resize(pre, (size, size)).astype(np.float32) / 255.0 - MEAN) / STD
        post = (cv2.resize(post, (size, size)).astype(np.float32) / 255.0 - MEAN) / STD
        imgs.append(np.concatenate([pre.transpose(2, 0, 1), post.transpose(2, 0, 1)], 0))
        labels.append((cv2.resize(lab, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32))
    x = torch.from_numpy(np.stack(imgs)).float()
    return x[:, :3], x[:, 3:], torch.from_numpy(np.stack(labels)).unsqueeze(1)


def grad_norms(model):
    if model.la is None:
        return {}
    out = {}
    for level in (1, 2):
        la = model.la.layers[level]
        for name in ("free", "b", "upper", "f", "g"):
            attr = getattr(la, name, None)
            if attr is None:
                continue
            if isinstance(attr, torch.nn.ParameterDict):
                for key, value in attr.items():
                    if value.grad is not None:
                        out[f"l{level}.free.{key}"] = float(value.grad.norm())
            elif attr.grad is not None:
                out[f"l{level}.{name}"] = float(attr.grad.norm())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="h-la-c-rep")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--pretrained", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--real-data", action="store_true")
    ap.add_argument("--dataset-root", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    base = CASANet(args.pretrained, module="none", la_arm="none")
    model = CASANet(args.pretrained, module="none", la_arm=args.arm)
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    unexpected = [k for k in unexpected if not k.startswith("la.")]
    assert not unexpected, unexpected
    assert all(k.startswith("la.") for k in missing)
    print("[S0] missing (expected la.* only):", len(missing), flush=True)
    model.to(args.device)

    if args.real_data:
        assert args.dataset_root, "--real-data needs --dataset-root"
        a, b, label = real_batch(args.dataset_root, args.size)
        a, b, label = a.to(args.device), b.to(args.device), label.to(args.device)
        print("[S0] real batch", tuple(a.shape), "positive frac",
              float(label.mean()), flush=True)
    else:
        a = torch.randn(2, 3, args.size, args.size, device=args.device)
        b = torch.randn(2, 3, args.size, args.size, device=args.device)
        label = (torch.rand_like(a[:, :1]) > 0.5).float()

    with torch.no_grad():
        base = base.to(args.device).eval()
        y_base = base(a, b)
        model.eval()
        y_new = model(a, b)
    init_diff = max(float((x - y).abs().max()) for x, y in zip(y_base, y_new))
    print("[S0] initial max diff (all levels):", init_diff, flush=True)

    model.train()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    for step in range(args.steps):
        logits, _ = model(a, b, return_aux=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[0], label)
        opt.zero_grad()
        loss.backward()
        if step == 0:
            print("[S0] fresh-init grads:", grad_norms(model), flush=True)
        opt.step()
        print(f"[S0] step {step} bce {float(loss.detach()):.4f}", flush=True)

    if args.arm in LA_CORRECTED_ARMS and LA_CORRECTED_ARMS[args.arm] and \
            LA_CORRECTED_ARMS[args.arm].get("lowrank"):
        la = model.la.layers[1]
        b_aux, om_aux = low_rank_parts(la.f, la.g)
        print("[S0] A_aux b:", float(b_aux.abs().max()),
              "om:", float(om_aux.abs().max()), flush=True)

    model.eval()
    with torch.no_grad():
        y = model(a, b)
    deploy = copy.deepcopy(model).eval()
    deploy.switch_to_deploy()
    with torch.no_grad():
        yd = deploy(a, b)
    print("[S0] deploy maxdiff per level:",
          [float((x - z).abs().max()) for x, z in zip(y, yd)], flush=True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[S0] trainable {trainable}", flush=True)
    if torch.cuda.is_available() and args.device != "cpu":
        print("[S0] max memory MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)
    print("[S0] OK", flush=True)


if __name__ == "__main__":
    main()
