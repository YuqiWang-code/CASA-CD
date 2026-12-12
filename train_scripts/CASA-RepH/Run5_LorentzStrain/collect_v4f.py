"""Collect V4-F val probe results into one CSV."""
import csv, glob, json, os

ROOT = '/home/yqwang/outputs/CASA-CD/CASA-RepH/Run5'
ARMS = ['none', 'e-la-c-plain', 'e-la-c-rep', 'h-la-c-plain', 'h-la-c-rep']
DATASETS = ['LEVIR-CD-256', 'SYSU-CD-256']
rows = []
for ds in DATASETS:
    for arm in ARMS:
        for seed in (2333, 2334, 2335):
            pat = f'{ROOT}/outputs/V4F/{ds}/{arm}/seed{seed}/steps40000/attempt*/val_probe_result.json'
            files = sorted(glob.glob(pat))
            if not files:
                continue
            with open(files[-1], encoding='utf-8') as f:
                d = json.load(f)
            m = d.get('metrics', {})
            dep = d.get('deploy', {})
            rows.append(dict(dataset=ds, arm=arm, seed=seed,
                             best_epoch=d.get('best_epoch'),
                             val_f1=m.get('F1'),
                             tp=m.get('TP'), fp=m.get('FP'), fn=m.get('FN'),
                             changed_f1=m.get('changed_F1'),
                             unchanged_f1=m.get('unchanged_F1'),
                             deploy_maxdiff=dep.get('max_prob_diff'),
                             deploy_disagreement=dep.get('binary_disagreement'),
                             lr=d.get('lr')))
with open(f'{ROOT}/results_v4f.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['dataset'])
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(r['dataset'], r['arm'], r['seed'], r['best_epoch'], r['val_f1'])
print(len(rows), 'rows')
