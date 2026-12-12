# -*- coding: utf-8 -*-
"""D1 (RepH v5): diagnostics on the frozen Run4 LA-Corrected checkpoint.

Reads a best_model.pth (train state) and the Run4 runtime Code, then:
  1. val F1 at 0.5 (sanity, same protocol);
  2. per-scale input radius stats: median |z|, q90/q95/q99, sqrt(1+|z|^2);
  3. calibrated fixed scale s_i = min(1, 2/q95(|z|)) per scale for the H path;
  4. train->deploy parity: max abs logit diff + binary disagreement on val;
  5. parameter ledger (train params / deploy params).
No test set is touched.
"""
import argparse
import importlib
import json
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.abspath(__file__))


def load_state(model, path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'] if 'model' in ck else ck, strict=True)
    return ck


class PairDS(Dataset):
    def __init__(self, data_root, split):
        self.a = os.path.join(data_root, 'A')
        self.b = os.path.join(data_root, 'B')
        self.l = os.path.join(data_root, 'label')
        names = os.path.join(data_root, 'list', f'{split}.txt')
        if os.path.exists(names):
            self.names = [n.strip() for n in open(names) if n.strip()]
        elif os.path.exists(names.replace('list/', 'list_')):  # LEVIR flat lists
            self.names = [n.strip() for n in open(names.replace('list/', 'list_')) if n.strip()]
        else:
            raise FileNotFoundError(names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        a = torch.from_numpy(__import__('numpy').array(
            Image.open(os.path.join(self.a, n)).convert('RGB')))
        b = torch.from_numpy(__import__('numpy').array(
            Image.open(os.path.join(self.b, n)).convert('RGB')))
        y = torch.from_numpy(__import__('numpy').array(
            Image.open(os.path.join(self.l, n)).convert('L')))
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        a = (a.permute(2, 0, 1).float() / 255.0 - mean) / std
        b = (b.permute(2, 0, 1).float() / 255.0 - mean) / std
        x = torch.cat([a, b], 0)
        return x, y.float().div_(255.0).gt_(0.5).float().unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runtime', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--dataset-root', required=True)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.runtime)
    from model.casa_net import CASANet

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = CASANet(pretrained_path=None, module='none',
                    reph_arm='legacy', la_arm=args.arm,
                    tar_variant='reparam', decoder_variant='reparam')
    model = model.to(device)
    load_state(model, args.checkpoint)

    ds = PairDS(args.dataset_root, 'val')
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    model.eval()
    lvl = []
    for x, y in dl:
        x = x.to(device); y = y.to(device)
        with torch.no_grad():
            logits = model(x[:, :3], x[:, 3:])
        lvl.append(logits[0].squeeze(1))
    prob = torch.cat(lvl, 0)  # CASANet returns sigmoid probabilities
    # F1 on the first level
    pred = prob.squeeze(1).gt(0.5)
    lab = torch.cat([b[1].to(device) for b in dl], 0).squeeze(1).gt(0.5)
    tp = (pred & lab).sum().item(); fp = (pred & ~lab).sum().item()
    fn = (~pred & lab).sum().item()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)

    # radius stats on the TAR inputs (scale 2 output of the decoder is after
    # LA; use tar inputs by running the encoder directly)
    radii = []
    for x, y in dl:
        x = x.to(device)
        with torch.no_grad():
            fa = model.encoder(x[:, :3]); fb = model.encoder(x[:, 3:])
            outs = model.tar(fa[1:], fb[1:])
        for fi in outs[:2]:
            z = fi.reshape(fi.shape[0], 8, 8, fi.shape[2], fi.shape[3])
            r = torch.sqrt((z * z).sum(2))
            radii.append(r.flatten())
    r = torch.cat(radii)
    q = {str(p): float(torch.quantile(r, p).item()) for p in (0.5, 0.9, 0.95, 0.99)}
    q['max'] = float(r.max().item())
    q['scale_calibrated'] = float(min(1.0, 2.0 / (q['0.99'] + 1e-8)))

    # deploy parity (strict FP32: no TF32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dep = model.switch_to_deploy()
    dep.eval()
    lvl2 = []
    for x, y in dl:
        x = x.to(device)
        with torch.no_grad():
            logits = dep(x[:, :3], x[:, 3:])
        lvl2.append(logits[0].squeeze(1))
    logit2 = torch.cat(lvl2, 0)
    maxdiff = float((prob - torch.cat(lvl2, 0)).abs().max().item())
    dis = float(((prob.gt(0.5) ^ torch.cat(lvl2, 0).gt(0.5)).float().mean()).item())

    n_train = sum(p.numel() for p in model.parameters())
    n_dep = sum(p.numel() for p in dep.parameters())
    out = dict(arm=args.arm, dataset=os.path.basename(args.dataset_root),
               val_f1=round(f1, 4), radius=q,
               deploy_maxdiff=maxdiff, deploy_binary_disagreement=dis,
               train_params=n_train, deploy_params=n_dep)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
