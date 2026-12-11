"""S13-v2 figures: test AP by arm/regime/d, and fold/legality bars."""
import csv, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open('results/s13v2_runs.csv', encoding='utf-8')))
F = lambda r, k: float(r[k]) if r[k] not in ('', 'nan') else float('nan')
ARMS = ['E-Base', 'H-Base', 'H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen']
REG = [(0.3, 0.5), (0.8, 0.35), (0.8, 0.7), (0.95, 0.35)]
COL = {'E-Base': '#2ca02c', 'H-Base': '#1f77b4', 'H-Plain': '#ff7f0e',
       'H-Rep': '#9467bd', 'H-Rep-BN': '#d62728', 'H-Rep-Frozen': '#8c564b'}

fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
for ax, (noise, amp) in zip(axes, REG):
    x = np.arange(len(ARMS))
    for j, d in enumerate([8, 16, 32]):
        vals = []
        for arm in ARMS:
            xs = [F(r, 'test_auprc') for r in rows
                  if r['arm'] == arm and r['qmode'] == 't'
                  and abs(float(r['noise']) - noise) < 1e-9 and abs(float(r['amp']) - amp) < 1e-9
                  and int(r['d']) == d]
            xs = [v for v in xs if v == v]
            vals.append(st.median(xs) if xs else float('nan'))
        ax.bar(x + (j - 1) * 0.26, vals, width=0.25, color=[COL[a] for a in ARMS],
               alpha=0.35 + 0.25 * j, edgecolor='k', linewidth=0.4, label=f'd={d}')
    ax.set_xticks(x); ax.set_xticklabels([a.replace('H-Rep-', 'H-Rep\n') for a in ARMS], fontsize=7)
    ax.set_title(f'noise {noise}, amp {amp}', fontsize=9)
    ax.axhline(0.125, color='gray', ls='--', lw=0.8)
fig.suptitle('S13-v2 test AUPRC (median over seeds; dashed = chance)', fontsize=10)
fig.tight_layout(); fig.savefig('figures/s13v2_auprc.png', dpi=160)

fig2, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for j, arm in enumerate(['H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen']):
    xs = [F(r, 'fold_rel') for r in rows if r['arm'] == arm]
    xs = [v for v in xs if v == v]
    if xs:
        ax[0].bar(j, st.median(xs), color=COL[arm], edgecolor='k', lw=0.4)
        ax[0].text(j, st.median(xs) * 1.3, f'{st.median(xs):.1e}', ha='center', fontsize=7)
ax[0].set_yscale('log'); ax[0].set_xticks(range(4))
ax[0].set_xticklabels(['H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen'], fontsize=8)
ax[0].set_title('fold relative error (median)', fontsize=9)
for j, arm in enumerate(['H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen']):
    xs = [F(r, 'legality') for r in rows if r['arm'] == arm]
    xs = [v for v in xs if v == v]
    if xs:
        ax[1].bar(j, st.median(xs), color=COL[arm], edgecolor='k', lw=0.4)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(['H-Plain', 'H-Rep', 'H-Rep-BN', 'H-Rep-Frozen'], fontsize=8)
ax[1].set_title('legality fraction (median)', fontsize=9); ax[1].set_ylim(0, 1.05)
fig2.tight_layout(); fig2.savefig('figures/s13v2_fold.png', dpi=160)
print('figures written')
