"""S13-v2 补充：查询输入消融 (t/d/td) + 同信息量级阳性对照 LOGP-PROTO + POOL-DIFF 基线。"""
import csv, os, sys, time
from multiprocessing import Pool
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s13v2 as M

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 's13v2_qmode.csv')
FIELDS = ['arm', 'd', 'amp', 'noise', 'seed', 'qmode', 'test_auprc', 'test_auroc', 'test_f1',
          'recall_weak', 'pseudo_fpr', 'fold_rel', 'fold_abs', 'legality', 'loss']

REGIMES = [(0.30, 0.50), (0.80, 0.35), (0.80, 0.70), (0.95, 0.35)]
SEEDS = [11, 12]


def proto_logreg(d, noise, amp, seed, steps=500, batch=8, C=8):
    tr = M.make_scenes(256, d, amp, noise, seed=10_000 + seed)
    va = M.make_scenes(64, d, amp, noise, seed=20_000 + seed)
    te = M.make_scenes(128, d, amp, noise, seed=30_000 + seed)
    W = torch.nn.Linear(3 * d, 1)
    opt = torch.optim.Adam(W.parameters(), lr=5e-3)
    bce = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed + 3)
    def feats(ds, i):
        cb = M.scene_cb(ds['FB'][i], ds['FA'][i], C)
        proto = cb['poolB'][ds['cls']].t()          # 类原型（块索引，与 guide 同信息），(d,N)
        D = ds['FB'][i] - ds['FA'][i]
        back = ds['FB'][i] - proto
        return torch.cat([ds['FB'][i], back, D], 0).t()
    for it in range(steps):
        i = int(rng.integers(256)); opt.zero_grad()
        loss = bce(W(feats(tr, i)).squeeze(1), tr['y'][i]); loss.backward(); opt.step()
    def ev(ds):
        with torch.no_grad():
            return np.concatenate([W(feats(ds, i)).squeeze(1).numpy() for i in range(ds['FA'].shape[0])])
    sv, st = ev(va), ev(te); yv, yt = M._ynp(va), M._ynp(te)
    thr = M.best_threshold(sv, yv)
    return dict(arm='LOGP-PROTO', d=d, amp=amp, noise=noise, seed=seed, qmode='t',
                test_auprc=M.auprc(st, yt), test_auroc=M.auroc(st, yt), test_f1=M.f1_at(st, yt, thr),
                recall_weak=float((st[yt == 1] > thr).mean()) if (yt == 1).any() else float('nan'),
                pseudo_fpr=float((st[M._pnp(te) == 1] > thr).mean()) if M._pnp(te).any() else float('nan'),
                fold_rel=float('nan'), fold_abs=float('nan'), legality=1.0, loss=float(loss))


def work(t):
    torch.set_num_threads(1)
    if t['kind'] == 'qmode':
        _, r = M.train_arm(t['arm'], t['d'], t['amp'], t['noise'], seed=t['seed'],
                           steps=700, batch=8, C=8, qmode=t['qmode'])
        r['qmode'] = t['qmode']
    elif t['kind'] == 'pool':
        _, r = M.train_arm('POOL-DIFF', t['d'], t['amp'], t['noise'], seed=t['seed'], steps=5, C=8)
    else:
        r = proto_logreg(t['d'], t['noise'], t['amp'], t['seed'])
        r['qmode'] = 't'
    r.update({k: t[k] for k in ('d', 'amp', 'noise', 'seed')})
    return r


if __name__ == '__main__':
    ts = []
    for arm in ['E-Base', 'H-Rep-BN']:
        for qm in ['d', 'td']:
            for d in (8, 32):
                for sd in SEEDS:
                    ts.append(dict(kind='qmode', arm=arm, d=d, amp=0.35, noise=0.80, seed=sd, qmode=qm))
    for d in (8, 16, 32):
        for noise, amp in REGIMES:
            for sd in SEEDS:
                ts.append(dict(kind='proto', d=d, amp=amp, noise=noise, seed=sd))
                ts.append(dict(kind='pool', d=d, amp=amp, noise=noise, seed=sd))
    print(len(ts), 'runs', flush=True)
    t0 = time.time()
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); f.flush()
        with Pool(6) as pool:
            for k, r in enumerate(pool.imap_unordered(work, ts), 1):
                w.writerow({f: r.get(f, '') for f in FIELDS}); f.flush()
                if k % 8 == 0:
                    el = time.time() - t0
                    print(f'{k}/{len(ts)} done, {el/60:.1f} min', flush=True)
    print('DONE', flush=True)
