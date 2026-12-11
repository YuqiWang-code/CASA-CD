"""CALE G1: short-training probe of learned euclidean vs hyperbolic site metrics.

Frozen encoder (Run7 CTRL), S4 features (320x8x8, 64 sites/image), per-site
binary labels (coverage > 0.5). All arms are evaluated per site on the val split.

Arms (7): E-Fixed, H-Fixed, E-Learn, H-Learn, E-Learn-Scale, H-Learn-Scale, Pixel-D
Protocol (pre-registered in the conclusion doc):
  * Adam lr 1e-2, 600 steps, batch = 2 image pairs (128 sites),
  * seeds 2333-2337, identical data order across arms within a seed,
  * val used for reporting only (no early stopping / lr selection),
  * metrics: per-image AP (macro over positive images), micro AP/AUROC.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

REPO = '/home/yqwang/projects/CASA-CD'
DATA = Path('/share_datasets/CD')
BASE = Path('/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1/cale')
CACHE = BASE / 'cache'
OUT = BASE / 'g1'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(REPO) / 'models' / 'model'))
from mobilenet_v2 import MobileNetV2  # noqa: E402

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:
    pass
from core import geometry as G  # noqa: E402
from core import metrics as M  # noqa: E402

CK = {
    'SYSU-CD-256': '/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run7/CTRL/SYSU-CD-256/best_model.pth',
    'LEVIR-CD-256': '/share_datasets/yqwang/checkpoints/CASA-CD/CASA-MinorGoal/Run7/CTRL/LEVIR-CD-256/best_model.pth',
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
import os as _os
SEEDS = tuple(int(x) for x in _os.environ.get('CALE_G1_SEEDS', '2333,2334,2335,2336,2337').split(','))
ARMS = tuple(_os.environ.get('CALE_G1_ARMS',
             'E-Fixed,H-Fixed,E-Learn,H-Learn,E-Learn-Scale,H-Learn-Scale,Pixel-D').split(','))
STEPS_OVERRIDE = int(_os.environ.get('CALE_G1_STEPS', '0'))
DS_OVERRIDE = _os.environ.get('CALE_G1_DATASETS', '')
LR = 1e-2
STEPS = STEPS_OVERRIDE or 600
BATCH_PAIRS = 2
HIDDEN = 16
G_GROUPS = 8
G_DIM = 8
torch.set_num_threads(int(__import__('os').environ.get('CALE_THREADS', '8')))


def load_img(p):
    im = Image.open(p).convert('RGB')
    x = torchvision.transforms.functional.pil_to_tensor(im).float() / 255.0
    return (x - MEAN) / STD


def site_labels(root, name, H, W):
    mask = torchvision.transforms.functional.pil_to_tensor(
        Image.open(root / 'label' / name).convert('L')).float() / 255.0
    m = torch.nn.functional.adaptive_avg_pool2d(mask.view(1, 1, *mask.shape[-2:]), (H, W))[0, 0]
    return m.reshape(-1)


def build_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    for dataset, ck in CK.items():
        for split in ('train', 'val'):
            path = CACHE / f'{dataset}_{split}_s4.npz'
            if path.exists():
                print('cache exists', path.name, flush=True)
                continue
            net = MobileNetV2()
            sd = torch.load(ck, map_location='cpu', weights_only=False)
            sd = sd.get('model', sd) if isinstance(sd, dict) else sd
            enc = {k[len('encoder.'):]: v for k, v in sd.items() if k.startswith('encoder.')}
            net.load_state_dict(enc, strict=False)
            net.eval()
            root = DATA / dataset
            names = [r.strip() for r in (root / 'list' / f'{split}.txt').read_text().splitlines() if r.strip()]
            feats, labs = [], []
            for name in names:
                outs = net(load_img(root / 'A' / name).unsqueeze(0))
                ob = net(load_img(root / 'B' / name).unsqueeze(0))
                H, W = outs[-1].shape[-2], outs[-1].shape[-1]
                fa = outs[-1][0].reshape(320, -1).double()
                fb = ob[-1][0].reshape(320, -1).double()
                lab = (site_labels(root, name, H, W) > 0.5).double()
                feats.append(torch.stack([fa, fb]))
                labs.append(lab)
            torch.set_grad_enabled(True)
            np.savez_compressed(path, feats=torch.stack(feats).numpy().astype(np.float32),
                                labels=torch.stack(labs).numpy().astype(np.float32),
                                names=np.array(names))
            print('cached', path.name, len(names), flush=True)


class Arm:
    def __init__(self, name):
        self.name = name
        core = name.split('-')[0]
        self.learn = 'Learn' in name
        self.kind = core
        self.scale = 'Scale' in name
        ps = []
        self.W = None
        if self.learn:
            self.W = torch.nn.Linear(320, G_GROUPS * G_DIM, bias=False)
            torch.nn.init.kaiming_uniform_(self.W.weight, a=5 ** 0.5)
            ps += list(self.W.parameters())
        if self.scale:
            self.s = torch.nn.Parameter(torch.zeros(G_GROUPS))
            ps.append(self.s)
        head_in = G_GROUPS if self.learn else 1
        self.head = torch.nn.Sequential(torch.nn.Linear(head_in, HIDDEN), torch.nn.SiLU(),
                                        torch.nn.Linear(HIDDEN, 1))
        ps += list(self.head.parameters())
        self.params = ps

    def distances(self, fa, fb):
        """fa, fb: (B, 320). Returns (B, G) where G=groups for learn arms else 1."""
        if self.learn:
            za = self.W(fa)
            zb = self.W(fb)
            if self.kind == 'E':
                d = ((za.reshape(-1, G_GROUPS, G_DIM) - zb.reshape(-1, G_GROUPS, G_DIM)) ** 2).sum(-1)
            else:
                d = torch.stack([G.squared_distance(za.reshape(-1, G_GROUPS, G_DIM)[:, g],
                                                    zb.reshape(-1, G_GROUPS, G_DIM)[:, g])
                                 for g in range(G_GROUPS)], dim=1)
        else:
            if self.name == 'Pixel-D':
                d = ((fa - fb) ** 2).sum(-1, keepdim=True)
            elif self.kind == 'E':
                d = ((fa - fb) ** 2).sum(-1, keepdim=True)
            else:
                d = G.squared_distance(fa, fb).unsqueeze(-1)
        if self.scale:
            d = d * torch.nn.functional.softplus(self.s).unsqueeze(0)
        return d

    def logits(self, fa, fb):
        return self.head(self.distances(fa, fb)).squeeze(-1)


def eval_arm(arm, fva, lva):
    arm.head.eval()
    scores = []
    with torch.no_grad():
        for i in range(fva.shape[0]):
            d = arm.logits(fva[i, 0].t(), fva[i, 1].t())
            scores.append(d.detach().numpy())
    imgs = [{'name': str(i), 'scores': s, 'labels': lva[i].numpy().astype(int)}
            for i, s in enumerate(scores)]
    return M.macro_ap(imgs)['macro_ap_pos_images'], M.micro_ap_auroc(imgs)


def main():
    build_cache()
    torch.set_grad_enabled(True)
    rows = []
    import os
    datasets = [d for d in os.environ.get('CALE_G1_DATASETS', '').split(',') if d] or list(CK)
    for dataset in datasets:
        tr = np.load(CACHE / f'{dataset}_train_s4.npz')
        va = np.load(CACHE / f'{dataset}_val_s4.npz')
        ftr = torch.tensor(tr['feats']).float()
        ltr = torch.tensor(tr['labels']).float()
        fva = torch.tensor(va['feats']).float()
        lva = torch.tensor(va['labels']).float()
        n = ftr.shape[0]
        for seed in SEEDS:
            data_rng = np.random.default_rng(seed)
            order = data_rng.integers(0, n, size=(STEPS, BATCH_PAIRS))
            print(f'[{dataset}/{seed}] START', flush=True)
            for name in ARMS:
                torch.manual_seed(seed * 100 + ARMS.index(name))
                arm = Arm(name)
                opt = torch.optim.Adam(arm.params, lr=LR)
                t0 = time.time()
                losses = []
                for step in range(STEPS):
                    idx = order[step]
                    fa = torch.cat([ftr[i, 0] for i in idx], dim=1).t()  # (128, 320)
                    fb = torch.cat([ftr[i, 1] for i in idx], dim=1).t()
                    lab = torch.cat([ltr[i] for i in idx])
                    logit = arm.logits(fa, fb)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, lab)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss))
                macro, mic = eval_arm(arm, fva, lva)
                nparams = sum(p.numel() for p in arm.params)
                rows.append({'dataset': dataset, 'seed': seed, 'arm': name, 'lr': LR, 'steps': STEPS,
                             'train_loss': float(np.mean(losses[-20:])), 'val_macro_ap': macro,
                             'val_micro_ap': mic['micro_ap'], 'val_micro_auroc': mic['micro_auroc'],
                             'val_pos_images': mic['n_images'], 'params': int(nparams),
                             'seconds': round(time.time() - t0, 1)})
                print(f'[{dataset}/{seed}] {name:14s} macroAP={macro:.4f} microAP={mic["micro_ap"]:.4f} '
                      f'microAUC={mic["micro_auroc"]:.4f} loss={rows[-1]["train_loss"]:.4f} p={nparams}', flush=True)
            with open(OUT / 'g1_runs.csv', 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    print('saved', OUT / 'g1_runs.csv', flush=True)


if __name__ == '__main__':
    main()
