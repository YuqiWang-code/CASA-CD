"""G2 analysis: paired per-seed deltas + summary table.

Reads results/g2_runs.csv, writes results/g2_summary.txt and figures/g2_ap.png.
"""
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get('CALE_RESULTS', HERE / 'results'))
FIG = Path(os.environ.get('CALE_FIGURES', HERE / 'figures'))
OUT = RES / 'g2_analysis'
OUT.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(RES / 'g2_runs.csv', encoding='utf-8')))
by = defaultdict(dict)
for r in rows:
    by[(r['dataset'], r['arm'])][int(r['seed'])] = r

datasets = sorted({k[0] for k in by})
arms = sorted({k[1] for k in by})
lines = []
lines.append('G2 paired analysis (val macro AP; test set untouched)\n')
for ds in datasets:
    lines.append(f'== {ds} ==')
    lines.append(f'{"arm":26s} {"macroAP mean":>13s} {"std":>7s}  n')
    for arm in arms:
        vals = [float(v['val_macro_ap']) for s, v in sorted(by[(ds, arm)].items())]
        if not vals:
            continue
        lines.append(f'{arm:26s} {np.mean(vals):13.4f} {np.std(vals):7.4f}  {len(vals)}')

def paired(ds, a, b, key='val_macro_ap'):
    out = []
    for s in sorted(set(by[(ds, a)]) & set(by[(ds, b)])):
        out.append(float(by[(ds, b)][s][key]) - float(by[(ds, a)][s][key]))
    return np.array(out)

comp = [('H-Group-Plain', 'E-Group-Positive-Plain'), ('H-Group-Plain', 'E-Group-Free-Plain'),
        ('H-Group-Plain', 'E-DW'), ('E-Group-Positive-Plain', 'E-Group-Free-Plain'),
        ('H-Group-Plain', 'H-Pixel'), ('E-Group-Positive-Plain', 'E-Pixel')]
for ds in datasets:
    lines.append(f'\n== {ds} paired deltas (B - A; + favors B) ==')
    for a, b in comp:
        if (ds, a) in by and (ds, b) in by:
            d = paired(ds, a, b)
            if len(d) == 0:
                continue
            lines.append(f'{b} - {a}: mean {d.mean():+.4f}  sd {d.std():.4f}  wins {(d>0).sum()}/{len(d)}  '
                         f'min {d.min():+.4f} max {d.max():+.4f}')

text = '\n'.join(lines) + '\n'
(OUT / 'g2_summary.txt').write_text(text, encoding='utf-8')
print(text)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
if not os.environ.get('SKIP_FIG'):
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        x = np.arange(len(arms))
        means, stds = [], []
        for arm in arms:
            vals = [float(v['val_macro_ap']) for v in by[(ds, arm)].values()]
            means.append(np.mean(vals)); stds.append(np.std(vals))
        ax.bar(x, means, yerr=stds, capsize=3, color='#4C78A8')
        ax.set_xticks(x); ax.set_xticklabels(arms, rotation=35, ha='right', fontsize=7)
        ax.set_title(ds); ax.set_ylabel('val macro AP')
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / 'g2_ap.png', dpi=130)
    print('saved', FIG / 'g2_ap.png')
