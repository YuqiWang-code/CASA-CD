"""Run1 result digest: pull the finished runs and apply the pre-registered gates.

Usage (on the server, inside the Run1 folder):
    python compare.py            # gates over whatever has landed under ROOT
    python compare.py --path <overrides-from-root>
"""
import argparse
import json
from pathlib import Path

import config as C
from config import ROOT


def load(job, name):
    for candidate in (ROOT / '/'.join(job) / name, ROOT / 'comparisons' / '/'.join(job) / name):
        candidate = Path(str(candidate))
        if candidate.is_file():
            return json.loads(candidate.read_text())
    return None


def arm_stats(result):
    """Extract the values the gate table needs from a training ``result.json``."""
    stats = result.get('stats', {})
    metrics = result.get('metrics', {})
    return dict(
        f1=metrics.get('F1', metrics.get('f1', float('nan'))),
        iou=metrics.get('iou', float('nan')),
        recall=metrics.get('recall', float('nan')),
        precision=metrics.get('precision', float('nan')),
        best_epoch=result.get('best_epoch'),
        selection_split=result.get('selection_split', C.SELECTION),
        independent_test=bool(result.get('independent_test', False)),
        deploy_max_diff=result.get('deploy_max_diff', float('nan')),
        deploy_binary_disagreement=result.get('deploy_binary_disagreement', float('nan')),
        train_params_m=result.get('total_params_m', float('nan')),
        deploy_params_m=result.get('deploy_params_m', float('nan')),
        optimizer_steps=result.get('optimizer_steps'),
        hours=stats.get('hours', float('nan')),
        gpu=stats.get('gpu'),
    )


def means(rows):
    return {key: sum(row[key] for row in rows) / len(rows)
            for key in ('f1', 'iou', 'recall', 'precision')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=str(ROOT), help='override the results root')
    args = parser.parse_args()
    root = Path(args.path)

    table = []
    for arm, dataset in C.experiments():
        result = load((arm, dataset), 'result.json')
        if result is None:
            table.append(dict(arm=arm, dataset=dataset, status='missing'))
            continue
        row = dict(arm=arm, dataset=dataset, status='ok')
        row.update(arm_stats(result))
        table.append(row)

    gates = []
    for dataset in C.DATASETS:
        pairs = {}
        for row in table:
            if row['dataset'] != dataset:
                continue
            seeds = C.seed_of(row['arm'])
            if seeds not in pairs:
                pairs[seeds] = {}
            pairs[seeds][C.base_of(row['arm'])] = row
        for seed, arms in pairs.items():
            if arms.get(C.PRIMARY_CONTRAST[0]) and arms.get(C.PRIMARY_CONTRAST[1]):
                delta = arms[C.PRIMARY_CONTRAST[0]]['f1'] - arms[C.PRIMARY_CONTRAST[1]]['f1']
                gates.append(dict(dataset=dataset, seed=seed, delta_f1=delta))
    report = dict(table=table, gates=gates, accuracy=C.ACCURACY_GATE,
                  efficiency=C.EFFICIENCY_GATE, protocol=C.PROTOCOL)
    print(json.dumps(report, indent=2))

    # gate verdict
    for gate in gates:
        floor = C.ACCURACY_GATE['floor']
        improvement = C.ACCURACY_GATE['improvement']
        verdict = ('PASS' if floor <= gate['delta_f1'] <= improvement
                   else 'EFFICIENCY-ONLY' if gate['delta_f1'] > improvement
                   else 'FAIL')
        print(f"[GATE] {gate['dataset']} seed={gate['seed']}: "
              f"delta(LREPOPT-CTRL)={gate['delta_f1']:+.4f} -> {verdict}")


if __name__ == '__main__':
    main()
