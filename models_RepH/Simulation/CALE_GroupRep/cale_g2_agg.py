"""CALE G2: grouped common-information aggregation (learned kernels).

Arms
----
H-Group-Plain          per-group non-negative 3x3 kernel; ambient Lorentz weighted
                       sum on future-unit points, normalize, per-group squared distance
E-Group-Positive-Plain same normalized kernel, Euclidean weighted sum, squared distance
E-Group-Free-Plain     per-group free 3x3 kernel (signed), Euclidean
E-DW                   per-channel 3x3 kernel on 320 channels (576 coefs), Euclidean
E-Pixel / H-Pixel      no aggregation (G1 E-Fixed / H-Fixed), head trained here

Shared: 1x1 projection W (320 -> 8x8 groups) for grouped arms; head G->16->1.
Protocol: Adam 1e-2, 600 steps, batch 2 image pairs, seeds 2333-2337,
val reported only. Kernel init: center 0.6 others 0.05 (softplus^-1) / N(0,0.1) for Free.
"""
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = '/home/yqwang/projects/CASA-CD'
BASE = Path('/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1/cale')
CACHE = BASE / 'cache'
OUT = BASE / 'g2'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(REPO) / 'models' / 'model'))
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    pass
from core import geometry as G  # noqa: E402
from core import metrics as M  # noqa: E402

SEEDS = tuple(int(x) for x in os.environ.get('CALE_G2_SEEDS', '2333,2334,2335,2336,2337').split(','))
ARMS = tuple(os.environ.get('CALE_G2_ARMS', 'H-Group-Plain,E-Group-Positive-Plain,E-Group-Free-Plain,E-DW,E-Pixel,H-Pixel').split(','))
STEPS = int(os.environ.get('CALE_G2_STEPS', '600'))
GG, GD = 8, 8
LR = 1e-2
BATCH = 2
HIDDEN = 16
SMOKE = os.environ.get('CALE_G2_SMOKE', '')
torch.set_num_threads(int(os.environ.get('CALE_THREADS', '8')))


def sp_inv(x):
    return float(np.log(np.expm1(x)))


class Agg(torch.nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.hyper = arm.startswith('H')
        self.pixel = arm in ('E-Pixel', 'H-Pixel')
        self.dw = arm == 'E-DW'
        if self.pixel:
            self.head = torch.nn.Sequential(torch.nn.Linear(1, HIDDEN), torch.nn.SiLU(), torch.nn.Linear(HIDDEN, 1))
            return
        self.W = torch.nn.Linear(320, GG * GD, bias=False)
        torch.nn.init.kaiming_uniform_(self.W.weight, a=5 ** 0.5)
        if self.dw:
            self.k = torch.nn.Parameter(torch.randn(320, 1, 3, 3) * 0.1)
            self.head = torch.nn.Sequential(torch.nn.Linear(1, HIDDEN), torch.nn.SiLU(), torch.nn.Linear(HIDDEN, 1))
            return
        if arm.endswith('Free-Plain'):
            self.raw = torch.nn.Parameter(torch.randn(GG, 3, 3) * 0.1)
        else:
            theta = torch.full((GG, 3, 3), sp_inv(0.05))
            theta[:, 1, 1] = sp_inv(0.6)
            self.raw = torch.nn.Parameter(theta)
        self.head = torch.nn.Sequential(torch.nn.Linear(GG, HIDDEN), torch.nn.SiLU(), torch.nn.Linear(HIDDEN, 1))

    def kernels(self):
        if self.arm.endswith('Free-Plain'):
            return self.raw
        a = F.softplus(self.raw)
        return a / a.sum(dim=(1, 2), keepdim=True)

    def forward_pair(self, fa, fb):
        B = fa.shape[0]
        if self.pixel:
            if self.arm == 'E-Pixel':
                d = ((fa - fb) ** 2).sum(1, keepdim=True).permute(0, 2, 3, 1).reshape(-1, 1)
            else:
                d = G.squared_distance(fa.permute(0, 2, 3, 1).reshape(-1, 320),
                                       fb.permute(0, 2, 3, 1).reshape(-1, 320)).unsqueeze(-1)
            return d, self.head(d).squeeze(-1)
        if self.dw:
            a = F.pad(fa, (1, 1, 1, 1), mode='replicate')
            b = F.pad(fb, (1, 1, 1, 1), mode='replicate')
            ya = F.conv2d(a, self.k, groups=320)
            yb = F.conv2d(b, self.k, groups=320)
            d = (ya - yb).pow(2).sum(1, keepdim=True).permute(0, 2, 3, 1).reshape(-1, 1)
            return d, self.head(d).squeeze(-1)
        za = self.W(fa.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).reshape(B, GG, GD, fa.shape[2], fa.shape[3])
        zb = self.W(fb.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).reshape(B, GG, GD, fa.shape[2], fa.shape[3])
        k = self.kernels()
        if self.hyper:
            Hh, Ww = fa.shape[2], fa.shape[3]
            Xa = G.lift(za.permute(0, 1, 3, 4, 2))  # (B,G,H,W,1+D)
            Xb = G.lift(zb.permute(0, 1, 3, 4, 2))
            Xa = Xa.permute(0, 1, 4, 2, 3).reshape(B, GG * 9, Hh, Ww)
            Xb = Xb.permute(0, 1, 4, 2, 3).reshape(B, GG * 9, Hh, Ww)
            w = k[:, None].expand(GG, 9, 3, 3).reshape(GG * 9, 1, 3, 3)
            Sa = F.conv2d(F.pad(Xa, (1, 1, 1, 1), mode='replicate'), w, groups=GG * 9)
            Sb = F.conv2d(F.pad(Xb, (1, 1, 1, 1), mode='replicate'), w, groups=GG * 9)
            Sa = Sa.reshape(B, GG, 9, Hh, Ww)
            Sb = Sb.reshape(B, GG, 9, Hh, Ww)
            qa = Sa[:, :, 0].pow(2) - Sa[:, :, 1:].pow(2).sum(2)
            qb = Sb[:, :, 0].pow(2) - Sb[:, :, 1:].pow(2).sum(2)
            qa = qa.clamp_min(1e-10); qb = qb.clamp_min(1e-10)
            Ya = Sa / qa.sqrt().unsqueeze(2)
            Yb = Sb / qb.sqrt().unsqueeze(2)
            da = Ya[:, :, 1:].permute(0, 1, 3, 4, 2).reshape(-1, GD)
            db = Yb[:, :, 1:].permute(0, 1, 3, 4, 2).reshape(-1, GD)
            d = G.squared_distance(da, db).reshape(B, GG, Hh, Ww).permute(0, 2, 3, 1).reshape(-1, GG)
        else:
            kk = k[:, None].expand(GG, GD, 3, 3).reshape(GG * GD, 1, 3, 3)  # same kernel per (g,d)
            ya = F.conv2d(F.pad(za.reshape(B, GG * GD, fa.shape[2], fa.shape[3]), (1, 1, 1, 1), mode='replicate'), kk, groups=GG * GD)
            yb = F.conv2d(F.pad(zb.reshape(B, GG * GD, fa.shape[2], fa.shape[3]), (1, 1, 1, 1), mode='replicate'), kk, groups=GG * GD)
            ya = ya.reshape(B, GG, GD, fa.shape[2], fa.shape[3])
            yb = yb.reshape(B, GG, GD, fa.shape[2], fa.shape[3])
            d = (ya - yb).pow(2).sum(2).permute(0, 2, 3, 1).reshape(-1, GG)
        return d, self.head(d).squeeze(-1)


def train_eval(dataset, seed):
    tr = np.load(CACHE / f'{dataset}_train_s4.npz')
    va = np.load(CACHE / f'{dataset}_val_s4.npz')
    ftr = torch.tensor(tr['feats']).float()
    ltr = torch.tensor(tr['labels']).float()
    fva = torch.tensor(va['feats']).float()
    lva = torch.tensor(va['labels']).float()
    n = ftr.shape[0]
    rows = []
    order = np.random.default_rng(seed).integers(0, n, size=(STEPS, BATCH))
    print(f'[{dataset}/{seed}] START', flush=True)
    for arm in ARMS:
        torch.manual_seed(seed * 131 + ARMS.index(arm))
        m = Agg(arm)
        opt = torch.optim.Adam(m.parameters(), lr=LR)
        t0 = time.time()
        losses = []
        for step in range(STEPS):
            idx = order[step]
            fa = torch.cat([ftr[i, 0] for i in idx], 1)  # (320, 128)
            fb = torch.cat([ftr[i, 1] for i in idx], 1)
            lab = torch.cat([ltr[i] for i in idx])       # (128,)
            fa = fa.reshape(320, BATCH, 64).permute(1, 0, 2).reshape(BATCH, 320, 8, 8)
            fb = fb.reshape(320, BATCH, 64).permute(1, 0, 2).reshape(BATCH, 320, 8, 8)
            _, logit = m.forward_pair(fa, fb)
            loss = F.binary_cross_entropy_with_logits(logit, lab)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        with torch.no_grad():
            scores = []
            for i in range(fva.shape[0]):
                fa = fva[i, 0].reshape(1, 320, 8, 8)
                fb = fva[i, 1].reshape(1, 320, 8, 8)
                _, lg = m.forward_pair(fa, fb)
                scores.append(lg.numpy())
        imgs = [{'name': str(i), 'scores': s, 'labels': lva[i].numpy().astype(int)} for i, s in enumerate(scores)]
        macro = M.macro_ap(imgs)['macro_ap_pos_images']
        mic = M.micro_ap_auroc(imgs)
        np_ = sum(p.numel() for p in m.parameters())
        rows.append({'dataset': dataset, 'seed': seed, 'arm': arm, 'lr': LR, 'steps': STEPS,
                     'train_loss': float(np.mean(losses[-20:])), 'val_macro_ap': macro,
                     'val_micro_ap': mic['micro_ap'], 'val_micro_auroc': mic['micro_auroc'],
                     'params': int(np_), 'seconds': round(time.time() - t0, 1)})
        print(f'[{dataset}/{seed}] {arm:24s} macroAP={macro:.4f} microAP={mic["micro_ap"]:.4f} '
              f'microAUC={mic["micro_auroc"]:.4f} loss={rows[-1]["train_loss"]:.4f} p={np_}', flush=True)
    return rows


def main():
    rows = []
    if SMOKE:
        torch.manual_seed(0)
        fva = torch.randn(4, 2, 320, 8, 8)
        lva = torch.randint(0, 2, (4, 64)).float()
        for arm in ARMS:
            m = Agg(arm)
            opt = torch.optim.Adam(m.parameters(), lr=LR)
            steps = 5
            for _ in range(steps):
                fa = fva[:, 0]; fb = fva[:, 1]
                _, logit = m.forward_pair(fa, fb)
                lab = lva.reshape(-1)
                loss = F.binary_cross_entropy_with_logits(logit, lab)
                opt.zero_grad(); loss.backward(); opt.step()
            print('SMOKE OK', arm, 'loss', float(loss), flush=True)
        return
    for dataset in [d for d in os.environ.get('CALE_G2_DATASETS', '').split(',') if d] or ['SYSU-CD-256', 'LEVIR-CD-256']:
        for seed in SEEDS:
            rows += train_eval(dataset, seed)
            with open(OUT / 'g2_runs.csv', 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    print('saved', OUT / 'g2_runs.csv', flush=True)


if __name__ == '__main__':
    main()
