"""LC5-R: synthetic bi-temporal change detection (fixed metrics, independent splits)."""
import argparse, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
import torch.nn.functional as F
from core.data import change_set
from core.train import Detector, ARM_KIND, fit, evaluate, legality_diag

DIM, H, W = 8, 32, 32
SEEDS = [2333, 2334, 2335, 2336, 2337]
LRS = [1e-3, 3e-3, 1e-2]
ARMS = ['Pixel-D', 'Local-D', 'E-Plain', 'E-Rep', 'H-Plain-Common', 'H-Plain-LC',
        'H-Rep-LC', 'H-Rep-Common', 'H-Plain-LR', 'H-Rep-LR']
TYPES = ['A', 'B', 'C', 'D', 'E']


def make_set(n_per_type, seed):
    items = []
    gen = torch.Generator().manual_seed(seed)
    for ct in TYPES:
        items += change_set(DIM, H, W, n_per_type, gen, ctypes=(ct,))
    return items


def split_by_type(items, n_per_type):
    out = {}
    for i, ct in enumerate(TYPES):
        out[ct] = items[i * n_per_type:(i + 1) * n_per_type]
    return out


@torch.no_grad()
def eval_full(model, items_by_type):
    model.eval()
    rows, logits_all, masks_all = {}, [], []
    for ct, items in items_by_type.items():
        lg, ms, ps = None, None, None
        logits, masks, pseudos = [], [], []
        for FA, FB, mk, psm in items:
            D = (FB[1:] - FA[1:]).abs().unsqueeze(0)
            logits.append(model(D)[0].numpy())
            masks.append(mk.numpy().astype(np.uint8))
            pseudos.append(psm.numpy())
        from core.train import eval_scores, binary_metrics
        m = eval_scores(logits, masks)
        # pseudo FPR (predicted positive on pseudo pixels)
        if ct == 'D':
            pred = np.concatenate([(l > 0).ravel() for l in logits])
            pe = np.concatenate([p.ravel() for p in pseudos]).astype(bool)
            mm = np.concatenate([x.ravel() for x in masks]).astype(bool)
            sel = pe & ~mm
            rows['pseudo_fpr'] = float(pred[sel].mean()) if sel.any() else float('nan')
        if ct == 'E':
            pred = np.concatenate([(l > 0).ravel() for l in logits])
            rows['bg_fpr'] = float(pred.mean())
        # recall on positives
        if m['ap'] == m['ap']:
            pred = np.concatenate([(l > 0).ravel() for l in logits])
            gt = np.concatenate([x.ravel() for x in masks]).astype(bool)
            rows[ct + '_recall'] = float(pred[gt].mean()) if gt.any() else float('nan')
        rows[ct + '_ap'] = m['ap']
        logits_all += logits; masks_all += masks
    from core.train import eval_scores
    overall = eval_scores(logits_all, masks_all)
    return overall, rows


def main():
    tr = make_set(96, 10001); va = make_set(32, 20001); te = make_set(32, 30001)
    tr_by = split_by_type(tr, 96); va_by = split_by_type(va, 32); te_by = split_by_type(te, 32)
    rows = []
    for arm in ARMS:
        best = (float('inf'), None)
        for lr in LRS:
            m = Detector(arm, DIM, seed=999)
            fit(m, tr, steps=150, batch=8, lr=lr, seed=3333)
            overall, _ = eval_full(m, va_by)
            if overall['ap'] == overall['ap']:
                score = -overall['ap']
                if score < best[0]:
                    best = (score, lr)
        lr = best[1]
        for seed in SEEDS:
            m = Detector(arm, DIM, seed=seed)
            fit(m, tr, steps=600, batch=8, lr=lr, seed=seed)
            overall, extra = eval_full(m, te_by)
            diag = legality_diag(m)
            row = dict(arm=arm, seed=seed, lr=lr, ap=overall['ap'], auroc=overall['auroc'],
                       f1=overall['f1'], iou=overall['iou'],
                       weak_recall=extra.get('C_recall', float('nan')),
                       small_recall=extra.get('B_recall', float('nan')),
                       pseudo_fpr=extra.get('pseudo_fpr', float('nan')),
                       bg_fpr=extra.get('bg_fpr', float('nan')),
                       min_q=diag['min_q'], max_rho=diag['max_rho'], min_margin=diag['min_margin'],
                       trainable=m.trainable_params(), deploy=m.deploy_params())
            for ct in TYPES:
                row[ct + '_ap'] = extra.get(ct + '_ap', float('nan'))
            rows.append(row)
            print(arm, seed, 'lr', lr, 'AP', round(overall['ap'], 4), flush=True)
    os.makedirs('results', exist_ok=True)
    fn = 'results/lc5r_runs.csv'
    with open(fn, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('saved', fn)


if __name__ == '__main__':
    main()
