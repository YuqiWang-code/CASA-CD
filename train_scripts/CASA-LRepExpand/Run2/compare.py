"""Run2 result digest: pull the finished runs and apply the pre-registered gates.

Usage (on the server, inside the Run2 folder):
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

    def delta(candidate_base, reference_base, dataset, seed):
        """Paired F1 delta for one seed, or None."""
        def value(base):
            arm = C.arm_name(base, seed)
            for row in table:
                if row['arm'] == arm and row['dataset'] == dataset and row['status'] == 'ok':
                    return row['f1']
            return None
        left = value(candidate_base)
        right = value(reference_base)
        if left is None or right is None:
            return None
        return left - right

    gates = []
    for dataset in C.DATASETS:
        for seed in C.SEEDS:
            pair = {}
            for candidate, reference, gate in (
                    (*C.PRIMARY_CONTRAST, C.ACCURACY_GATE),
                    (*C.HRA_GATE['contrast'], C.HRA_GATE)):
                value = delta(candidate, reference, dataset, seed)
                if value is None:
                    continue
                verdict = ('PASS' if gate['floor'] <= value <= gate['improvement']
                           else 'EFFICIENCY-ONLY' if value > gate['improvement']
                           else 'HRA-ONLY' if gate is C.HRA_GATE and value >= gate['floor']
                           else 'FAIL')
                pair[f'{candidate}-{reference}'] = dict(delta_f1=value, verdict=verdict)
            gates.append(dict(dataset=dataset, seed=seed, **pair))
    report = dict(table=table, gates=gates, accuracy=C.ACCURACY_GATE,
                  hra=C.HRA_GATE, efficiency=C.EFFICIENCY_GATE,
                  protocol=C.PROTOCOL)
    print(json.dumps(report, indent=2))

    # gate verdict
    for gate in gates:
        for key, value in gate.items():
            if not isinstance(value, dict):
                continue
            print(f"[GATE] {gate['dataset']} seed={gate['seed']} {key}: "
                  f"delta={value['delta_f1']:+.4f} -> {value['verdict']}")


if __name__ == '__main__':
    main()
