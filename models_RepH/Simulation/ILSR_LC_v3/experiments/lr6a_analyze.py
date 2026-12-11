"""LR6-A: summarize frozen-feature geometry (local CSVs -> lr6a_summary.txt + figure)."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results" / "lr6a"
FIG = Path(__file__).resolve().parents[1] / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

rows = []
for p in sorted(RES.glob('lr6a_*.csv')):
    if 'separability' in p.name:
        continue
    with open(p, newline='') as fh:
        rows += list(csv.DictReader(fh))

groups = defaultdict(list)
for r in rows:
    groups[(r['dataset'], r['split'], r['view'])].append(r)

lines = ['LR6-A frozen-feature geometry (Run7 CTRL MobileNetV2 encoder, last stage 320-d)',
         'rho = asinh||z||  (Log norm); spatial/rho = ||z||/rho; AB rows: geodesic/acosh(chord) ratio', '']
for key in sorted(groups):
    rs = groups[key]
    if key[2] == 'AB':
        ratio = np.array([float(r['spatial_over_rho']) for r in rs if r['spatial_over_rho'] != 'nan'])
        lines.append(f'{key[0]:14s} {key[1]:5s} AB  pairs={len(rs):3d}  dG/acosh(1+chord^2/2) mean={ratio.mean():.4f} std={ratio.std():.4f} '
                     f'p5={np.quantile(ratio,0.05):.4f} p95={np.quantile(ratio,0.95):.4f}')
        continue
    rho = np.array([float(r['rho_mean']) for r in rs])
    ratio = np.array([float(r['spatial_over_rho']) for r in rs])
    q10 = np.array([float(r['rho_q10']) for r in rs]); q50 = np.array([float(r['rho_q50']) for r in rs]); q90 = np.array([float(r['rho_q90']) for r in rs])
    lines.append(f'{key[0]:14s} {key[1]:5s} {key[2]}  maps={len(rs):3d}  rho mean={rho.mean():6.3f} std={rho.std():5.3f} '
                 f'q10={np.median(q10):6.3f} q50={np.median(q50):6.3f} q90={np.median(q90):6.3f}  '
                 f'spatial/rho={ratio.mean():.4f}')
lines.append('')
lines.append('Interpretation: large rho (e.g. median rho_q50 >> 1) means the frozen features sit at a large')
lines.append('background radius; LR2 predicts the H-Global contrast response then scales like 1/rho.')


import statistics as st

sep = RES / 'lr6a_separability.csv'
if sep.exists():
    srows = list(csv.DictReader(open(sep, newline='')))
    lines.append('')
    lines.append('LR6-A2 distance separability (frozen features, per-pair mean AP)')
    lines.append('dataset/split         n   AP_euclid  AP_cosine  AP_geodesic')
    for ds in ('SYSU-CD-256', 'LEVIR-CD-256'):
        for split in ('train', 'val'):
            rs = [r for r in srows if r['dataset'] == ds and r['split'] == split]
            def mean(k):
                v = [float(r[k]) for r in rs if r[k] != 'nan']
                return st.mean(v) if v else float('nan')
            lines.append(f'{ds:12s}/{split:5s} {len(rs):3d}   {mean("ap_euclid"):.3f}      {mean("ap_cosine"):.3f}      {mean("ap_geo"):.3f}')


out = RES / 'lr6a_summary.txt'
out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))

import statistics as st

sep = RES / 'lr6a_separability.csv'
if sep.exists():
    srows = list(csv.DictReader(open(sep, newline='')))
    lines.append('')
    lines.append('LR6-A2 distance separability (frozen features, per-pair mean AP)')
    lines.append('dataset/split        n   AP_euclid  AP_cosine  AP_geodesic')
    for ds in ('SYSU-CD-256', 'LEVIR-CD-256'):
        for split in ('train', 'val'):
            rs = [r for r in srows if r['dataset'] == ds and r['split'] == split]
            def mean(k):
                v = [float(r[k]) for r in rs if r[k] != 'nan']
                return st.mean(v) if v else float('nan')
            lines.append(f'{ds:12s}/{split:5s} {len(rs):3d}   {mean("ap_euclid"):.3f}      {mean("ap_cosine"):.3f}      {mean("ap_geo"):.3f}')
    lines.append('note: AP_geodesic = Lorentz distance on unit-hyperboloid-normalized features;')
    lines.append('      AP_cosine = 1 - cos similarity; AP_euclid = ||fA - fB||.')
    lines.append('')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, key in zip(axes, [('SYSU-CD-256', 'train'), ('LEVIR-CD-256', 'train')]):
    rho = [float(r['rho_q50']) for r in rows if r['dataset'] == key[0] and r['split'] == key[1] and r['view'] == 'A']
    ax.hist(rho, bins=12, color='#4a70b0', alpha=0.85)
    ax.set_xlabel('median per-map rho (view A)'); ax.set_ylabel('maps'); ax.set_title(f'{key[0]} train')
fig.tight_layout()
fig.savefig(FIG / 'lr6a_radius_hist.png', dpi=120)
print('figure ->', FIG / 'lr6a_radius_hist.png')
