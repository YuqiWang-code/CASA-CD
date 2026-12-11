"""S13-v2 汇总：臂×工况中位数、配对差、退化计数、几何/部署指标。"""
import csv, statistics as st, numpy as np

rows = [r for r in csv.DictReader(open('results/s13v2_runs.csv', encoding='utf-8'))]
t = [r for r in rows if r['qmode'] == 't']
ARMS = ['LOGREG', 'E-Base', 'H-Base', 'H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen']
REG = [(0.3, 0.5), (0.8, 0.35), (0.8, 0.7), (0.95, 0.35)]
DIMS = [8, 16, 32]
F = lambda r, k: float(r[k]) if r[k] not in ('', 'nan') else None

def sel(arm, d=None, noise=None, amp=None, key=None):
    out = []
    for r in t:
        if r['arm'] != arm: continue
        if d is not None and int(r['d']) != d: continue
        if noise is not None and abs(float(r['noise']) - noise) > 1e-9: continue
        if amp is not None and abs(float(r['amp']) - amp) > 1e-9: continue
        v = F(r, key) if key else r
        if v is not None: out.append(v)
    return out

def md(xs):
    return st.median(xs) if xs else float('nan')

L = []
L.append('S13-v2 汇总（qmode=t，中位数）')
L.append('=' * 78)
L.append('')
L.append('一、各臂总体（全部 48 组/臂；LOGREG 48 组）')
L.append(f"{'arm':14s} {'median AP':>10s} {'mean AP':>9s} {'median AUROC':>13s} {'collapse(<0.3)':>15s}")
for arm in ARMS:
    ap = sel(arm, key='test_auprc'); au = sel(arm, key='test_auroc')
    bad = sum(1 for r in t if r['arm'] == arm and F(r, 'test_auprc') is not None and F(r, 'test_auprc') < 0.3)
    L.append(f"{arm:14s} {md(ap):10.3f} {np.mean(ap):9.3f} {md(au):13.3f} {bad:>15d}")
L.append('')
L.append('二、逐工况×维度（median test AUPRC）')
for (nz, am) in REG:
    L.append(f"  regime noise={nz}, amp={am}")
    L.append('   ' + ' '.join(f"{a:>12s}" for a in ['E-Base', 'H-Base', 'H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen']))
    for d in DIMS:
        vals = ' '.join(f"{md(sel(a, d, nz, am, 'test_auprc')):12.3f}" for a in
                        ['E-Base', 'H-Base', 'H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen'])
        L.append(f"d={d:<2d} " + vals)
L.append('')
L.append('三、配对差（同 d/噪声/变化强度/种子，Δ = A − B）')
pairs = [('H-Rep', 'E-Base'), ('H-Base', 'E-Base'), ('H-Plain', 'H-Rep'),
         ('H-Rep-BN', 'H-Rep'), ('H-Rep-Frozen', 'H-Rep-BN'),
         ('H-Rep-BN', 'E-Base'), ('H-Rep-BN', 'H-Base')]
for a, b in pairs:
    A = {(int(r['d']), float(r['noise']), float(r['amp']), int(r['seed'])): F(r, 'test_auprc') for r in t if r['arm'] == a}
    B = {(int(r['d']), float(r['noise']), float(r['amp']), int(r['seed'])): F(r, 'test_auprc') for r in t if r['arm'] == b}
    ks = [k for k in set(A) & set(B) if A[k] is not None and B[k] is not None]
    dd = [A[k] - B[k] for k in ks]
    if dd:
        L.append(f"  {a:13s} − {b:13s}  n={len(dd):2d}  mean {np.mean(dd):+.3f}  sd {np.std(dd, ddof=1):.3f}  median {np.median(dd):+.3f}")
L.append('')
L.append('四、退化（test AUPRC < 0.3）明细')
for arm in ARMS:
    bad = [r for r in t if r['arm'] == arm and F(r, 'test_auprc') is not None and F(r, 'test_auprc') < 0.3]
    if bad:
        L.append(f"  {arm}: " + '; '.join(f"noise={r['noise']} amp={r['amp']} d={r['d']} seed={r['seed']} AP={F(r,'test_auprc'):.3f}" for r in bad))
    else:
        L.append(f"  {arm}: 无")
L.append('')
L.append('五、几何与部署指标（qmode=t）')
for arm in ['H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen']:
    fr = sel(arm, key='fold_rel'); lg = sel(arm, key='legality')
    ct = sel(arm, key='contraction'); at = sel(arm, key='attn_acc')
    L.append(f"  {arm:14s} fold_abs {md([F(r,'fold_abs') for r in t if r['arm']==arm]):.2e}  fold_rel {md(fr):.2e}  legality {md(lg):.3f}  contraction {md(ct):.3f}  attn_acc {md(at):.3f}")
L.append('')
L.append('六、查询输入消融（qmode=d/td，仅 E-Base/H-Base 各 8 组）')
for arm in ['E-Base', 'H-Base']:
    for qm in ['t', 'd', 'td']:
        xs = [F(r, 'test_auprc') for r in rows if r['arm'] == arm and r['qmode'] == qm]
        L.append(f"  {arm:8s} qmode={qm:2s}  median AP {md([x for x in xs if x is not None]):.3f}")
L.append('')
L.append('七、阳性对照（逐站点逻辑回归，[F_A;F_B] 输入）')
for d in DIMS:
    ap = [F(r, 'test_auprc') for r in t if r['arm'] == 'LOGREG' and int(r['d']) == d]
    f1 = [F(r, 'test_f1') for r in t if r['arm'] == 'LOGREG' and int(r['d']) == d]
    L.append(f"  d={d:<2d}  median test AP {md([x for x in ap if x is not None]):.3f}  F1 {md([x for x in f1 if x is not None]):.3f}")
L.append('')
L.append('八、弱变化召回与伪变化误检（qmode=t，中位数）')
for arm in ARMS:
    rw = sel(arm, key='recall_weak'); pf = sel(arm, key='pseudo_fpr')
    L.append(f"  {arm:14s} recall_weak {md(rw):.3f}  pseudo_fpr {md(pf):.3f}")
txt = '\n'.join(L)
open('results/s13v2_summary.txt', 'w', encoding='utf-8').write(txt + '\n')
print(txt)
