"""S13-v2 full grid: main x hard-regime x qmode x positive control."""
import csv, os, sys, time
from multiprocessing import Pool

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 's13v2_runs.csv')
FIELDS = ['arm', 'd', 'amp', 'noise', 'seed', 'qmode', 'auprc', 'auroc', 'f1',
          'test_auprc', 'test_auroc', 'test_f1', 'recall_weak', 'pseudo_fpr',
          'fold_rel', 'fold_abs', 'legality', 'contraction',
          'attn_acc', 'attn_p_true', 'attn_p_other', 'attn_peak', 'loss']
ARMS = ['E-Base', 'H-Base', 'H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen']
SEEDS = [11, 12, 13, 14, 15]


REGIMES = [(0.30, 0.50), (0.80, 0.35), (0.80, 0.70), (0.95, 0.35)]


def tasks():
    ts = []
    for arm in ARMS:
        for d in (8, 16, 32):
            for noise, amp in REGIMES:
                for sd in SEEDS[:4]:
                    ts.append(dict(arm=arm, d=d, amp=amp, noise=noise, seed=sd, steps=700))
    for d in (8, 16, 32):
        for noise, amp in REGIMES:
            for sd in SEEDS[:4]:
                ts.append(dict(arm='LOGREG', d=d, amp=amp, noise=noise, seed=sd, steps=400))
    for arm in ['E-Base', 'H-Rep-BN']:
        for qm in ('d', 'td'):
            for d in (8, 16):
                for sd in (11, 12):
                    ts.append(dict(arm=arm, d=d, amp=0.35, noise=0.80, seed=sd, qmode=qm, steps=700))
    return ts


def work(t):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import s13v2 as M
    _, r = M.train_arm(t['arm'], t['d'], t['amp'], t['noise'], seed=t['seed'],
                       steps=t.get('steps', 700), batch=t.get('batch', 8),
                       C=8, logreg=(t['arm'] == 'LOGREG'),
                       qmode=t.get('qmode', 't'))
    r.update({k: t[k] for k in ('arm', 'd', 'amp', 'noise', 'seed')})
    r.setdefault('qmode', t.get('qmode', 't'))
    return r


if __name__ == '__main__':
    ts = tasks()
    print(f'{len(ts)} runs', flush=True)
    import os as _os; _os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    t0 = time.time()
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        f.flush()
        with Pool(6) as pool:
            for k, r in enumerate(pool.imap_unordered(work, ts, chunksize=1), 1):
                row = {f: r.get(f, '') for f in FIELDS}
                w.writerow(row)
                f.flush()
                if k % 10 == 0:
                    el = time.time() - t0
                    print(f'{k}/{len(ts)} done, {el/60:.1f} min, eta {el/k*(len(ts)-k)/60:.0f} min', flush=True)
    print('GRID DONE', flush=True)
