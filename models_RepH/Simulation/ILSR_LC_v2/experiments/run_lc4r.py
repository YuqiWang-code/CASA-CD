"""LC4-R: operator learnability (T1) and local-structure recovery (T2)."""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from core.data import euclid_field, task2_pair, teacher_kernel
from core.geometry import lift
from core.ops import LCOperator, operator_folded
from core.train import ARM_KIND

DIM, H, W = 8, 32, 32
SEEDS = [2333, 2334, 2335, 2336, 2337]
LRS = [1e-3, 3e-3, 1e-2]
ARMS_T1 = ['E-Plain', 'E-Rep', 'H-Plain-Common', 'H-Rep-Common', 'H-Plain-LC', 'H-Rep-LC', 'H-Rep-Duplicate']
ARMS_T2 = ARMS_T1 + ['H-Plain-LR', 'H-Rep-LR']


class OpModel(torch.nn.Module):
    def __init__(self, arm, dim, seed=0):
        super().__init__()
        self.arm = arm
        self.kind = ARM_KIND[arm]
        self.op = LCOperator(dim, self.kind, seed=seed)

    def forward(self, X):
        if X.dim() == 4:
            return torch.stack([self.forward(x) for x in X])
        Y = self.op(X)
        return Y if self.kind.startswith('e_') else Y[1:]

    def folded_kernels(self):
        return self.op.folded_kernels()


def make_data_t1(n, seed, teacher):
    gen = torch.Generator().manual_seed(seed)
    at, bt = teacher
    items = []
    for i in range(n):
        r = 0.5 + 1.5 * torch.rand(1, generator=gen).item()
        z = euclid_field(DIM, H, W, gen, r)
        X = lift(z)
        Yt, _ = operator_folded(X, at, bt, local=False)
        items.append((X, Yt[1:].clone()))
    return items


def make_data_t2(n, seed):
    gen = torch.Generator().manual_seed(seed)
    items = []
    for i in range(n):
        z, tgt, _ = task2_pair(DIM, H, W, gen)
        items.append((lift(z), tgt))
    return items


def fit(model, items, lr, steps, batch, seed):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.RandomState(seed)
    losses = []
    for it in range(steps):
        idx = rng.choice(len(items), size=min(batch, len(items)), replace=False)
        X = torch.stack([items[i][0] for i in idx])
        T = torch.stack([items[i][1] for i in idx])
        pred = model(X)
        loss = ((pred - T) ** 2).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite loss')
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def mse(model, items):
    model.eval()
    tot, n = 0.0, 0
    for X, T in items:
        tot += float(((model(X) - T) ** 2).mean()) * X.shape[1] * X.shape[2]
        n += X.shape[1] * X.shape[2]
    return tot / n


def main(task):
    rows = []
    teacher = teacher_kernel(DIM, torch.Generator().manual_seed(777))
    tr = make_data_t1(96, 10001, teacher) if task == 't1' else make_data_t2(96, 10001)
    va = make_data_t1(32, 20001, teacher) if task == 't1' else make_data_t2(32, 20001)
    te = make_data_t1(32, 30001, teacher) if task == 't1' else make_data_t2(32, 30001)
    arms = ARMS_T1 if task == 't1' else ARMS_T2
    for arm in arms:
        # learning-rate selection on the validation split (single seed budget)
        best = (float('inf'), None)
        for lr in LRS:
            m = OpModel(arm, DIM, seed=999)
            fit(m, tr, lr, 150, 8, 3333)
            v = mse(m, va)
            if v < best[0]:
                best = (v, lr)
        lr = best[1]
        for seed in SEEDS:
            m = OpModel(arm, DIM, seed=seed)
            losses = fit(m, tr, lr, 600, 8, seed)
            v = mse(m, va); t = mse(m, te)
            kern = float('nan')
            if task == 't1' and not m.kind.startswith('e_'):
                if arm in ('H-Plain-LC', 'H-Rep-LC', 'H-Rep-Duplicate'):
                    a, b = m.folded_kernels()
                    at, bt = teacher
                    kern = float((a - at).abs().max() + (b - bt).abs().max())
            rows.append(dict(arm=arm, task=task, seed=seed, lr=lr, train_loss=losses[-1],
                             val_loss=v, test_loss=t, kernel_err=kern))
            print(arm, seed, 'lr', lr, 'val', round(v, 4), 'test', round(t, 4), flush=True)
    os.makedirs('results', exist_ok=True)
    fn = f'results/lc4r_{task}.csv'
    with open(fn, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('saved', fn)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='all')
    a = ap.parse_args()
    for t in (['t1', 't2'] if a.task == 'all' else [a.task]):
        main(t)
