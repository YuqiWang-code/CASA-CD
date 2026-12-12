"""LR6-B step 2: same-capacity E/H probe on cached frozen features (server GPU/CPU)."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SIM = Path('/home/yqwang/projects/CASA-CD/lr6b_sim')
sys.path.insert(0, str(SIM))
from core.probe import Detector  # noqa: E402

CACHE = Path('/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1/lr6b')
OUT = CACHE
ARMS = ['pixel', 'e_shared_plain', 'e_shared_rep', 'e_dw', 'h_common_plain', 'h_lc_plain']
STEPS = 600
BATCH = 8
LR = 3e-3
SEED = 2333


def load_split(dataset, split):
    z = np.load(CACHE / f'{dataset}_{split}.npz')
    fa = torch.from_numpy(z['fa']).float()
    fb = torch.from_numpy(z['fb']).float()
    mk = torch.from_numpy(z['mask']).float()
    X = torch.cat([fa, fb], dim=1)
    return X, mk


def dice_loss(logit, tgt):
    p = torch.sigmoid(logit)
    inter = (p * tgt).sum()
    return 1 - (2 * inter + 1) / (p.sum() + tgt.sum() + 1)


def ap(scores, labels):
    s = np.asarray(scores).ravel(); y = np.asarray(labels).ravel()
    o = np.argsort(-s); y = y[o]; s = s[o]
    tp = np.cumsum(y)
    return float((tp / (np.arange(len(y)) + 1) * y).sum() / max(y.sum(), 1))


def row_deploy(model):
    try:
        op = model.op.operator()
        n = sum(int(t.numel()) for t in op) if isinstance(op, (tuple, list)) else int(op.numel())
    except Exception:
        n = 0
    return n + sum(p.numel() for p in model.head.parameters())


def f1_at(probs, labels):
    p = probs.ravel() > 0.5; y = labels.ravel() > 0.5
    tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum()
    pr = tp / max(tp + fp, 1e-9); rc = tp / max(tp + fn, 1e-9)
    return float(2 * pr * rc / max(pr + rc, 1e-9)), float(pr), float(rc)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = []
    for dataset in ('SYSU-CD-256', 'LEVIR-CD-256'):
        Xtr, Mtr = load_split(dataset, 'train')
        Xva, Mva = load_split(dataset, 'val')
        for arm in ARMS:
            torch.manual_seed(SEED)
            model = Detector(arm, in_ch=Xtr.shape[1], dim=64, groups=8, seed=SEED).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            rng = np.random.RandomState(SEED)
            model.train()
            for it in range(STEPS):
                idx = rng.choice(Xtr.shape[0], BATCH, replace=False)
                x = Xtr[idx].to(dev); y = Mtr[idx].to(dev).unsqueeze(1)
                logit = model(x)
                loss = F.binary_cross_entropy_with_logits(logit, y) + dice_loss(logit, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{arm} non-finite loss at {it}')
                opt.zero_grad(); loss.backward()
                for p in model.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        raise FloatingPointError(f'{arm} non-finite grad at {it}')
                opt.step()
            model.eval()
            with torch.no_grad():
                logits = model(Xva.to(dev)).cpu().numpy()[:, 0]
            probs = 1 / (1 + np.exp(-logits))
            f1, pr, rc = f1_at(probs, Mva.numpy()[:, None])
            a = ap(probs, Mva.numpy()[:, None])
            row = {'dataset': dataset, 'arm': arm, 'f1': f1, 'precision': pr, 'recall': rc, 'ap': a,
                   'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
                   'deploy': row_deploy(model)}
            rows.append(row)
            print(f'{dataset} {arm:16s} F1={f1:.4f} AP={a:.4f} P={pr:.3f} R={rc:.3f} tr={row["trainable"]}', flush=True)
    with open(OUT / 'lr6b_probe.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('saved', OUT / 'lr6b_probe.csv')


if __name__ == '__main__':
    main()
