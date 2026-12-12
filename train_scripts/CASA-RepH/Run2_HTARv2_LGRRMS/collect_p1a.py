#!/usr/bin/env python3
"""Collect P1-A val-probe results from <Run2>/outputs/*/*/train.log."""
import re
import sys
from pathlib import Path

ROOT = Path('/home/yqwang/outputs/CASA-CD/CASA-RepH/Run2')
F53 = re.compile(r'^Epoch \d+/\d+ \| Loss=([\d.]+) \| Recall=([\d.]+) \| Precision=([\d.]+) \| OA=([\d.]+) \| F1=([\d.]+)')
RE_KV = re.compile(r'\[(MODE|TOTAL-PARAMS|BEST-EPOCH|DEPLOY-CHECK)\]\s*(.*)')
RE_PROBE = re.compile(r'Recall=([\d.]+) \| Precision=([\d.]+) \| OA=([\d.]+) \| F1=([\d.]+)')


def parse(path):
    rec = {}
    last_epoch = None
    in_probe = False
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        m = F53.match(line)
        if m:
            last_epoch = dict(loss=float(m.group(1)), recall=float(m.group(2)),
                              precision=float(m.group(3)), oa=float(m.group(4)),
                              f1=float(m.group(5)))
        if '=== VAL PROBE ===' in line:
            in_probe = True
        if '=== END VAL PROBE ===' in line:
            in_probe = False
        m = RE_PROBE.search(line)
        if m and in_probe:
            rec['probe'] = dict(recall=float(m.group(1)), precision=float(m.group(2)),
                                oa=float(m.group(3)), f1=float(m.group(4)))
        k = RE_KV.match(line)
        if k and in_probe:
            rec[k.group(1)] = k.group(2).strip()
    rec['last_epoch'] = last_epoch or {}
    rec['done'] = 'END VAL PROBE' in path.read_text(encoding='utf-8', errors='replace')
    return rec


def main(out_csv=None):
    rows = []
    for log in sorted(ROOT.glob('outputs/*/*/train.log')):
        ds, arm = log.parts[-3], log.parts[-2]
        r = parse(log)
        rows.append(dict(dataset=ds, arm=arm, done=r['done'],
                         params=r.get('TOTAL-PARAMS', ''),
                         best_epoch=r.get('BEST-EPOCH', ''),
                         probe_f1=round(r.get('probe', {}).get('f1', float('nan')), 4),
                         deploy=r.get('DEPLOY-CHECK', '')))
    header = ['dataset', 'arm', 'done', 'params', 'best_epoch', 'probe_f1', 'deploy']
    text = ','.join(header) + '\n' + '\n'.join(','.join(str(r[h]) for h in header) for r in rows)
    print(text)
    if out_csv:
        Path(out_csv).write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
