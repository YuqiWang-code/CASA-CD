"""Compare predeclared windows and fixed-budget same-split repeatability."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

from config import DATASETS, WINDOWS, experiments

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools'))

METRICS = ('val_F1', 'val_Precision', 'val_Recall', 'val_boundary_1px_F1', 'val_interior_recall')
PAIRS = (('A_H', 'H_REPEAT'), ('A_E', 'E_REPEAT'), ('A_H', 'A_E'),
         ('A_H', 'CTRL_ANCHOR'), ('A_E', 'CTRL_ANCHOR'),
         ('H_REPEAT', 'CTRL_REPEAT'), ('E_REPEAT', 'CTRL_REPEAT'),
         ('H2', 'H_REPEAT'), ('E2', 'E_REPEAT'), ('A_H', 'H2'), ('A_E', 'E2'), ('H2', 'E2'),
         ('DETAIL_ON', 'DETAIL_OFF'), ('DETAIL_HARD', 'DETAIL_ON'),
         ('DETAIL_H', 'H_REPEAT'), ('DETAIL_E', 'E_REPEAT'),
         ('CTRL_ANCHOR', 'CTRL_REPEAT'), ('CTRL_ANCHOR', 'DETAIL_OFF'), ('CTRL_REPEAT', 'DETAIL_OFF'),
         ('A_H_S2334', 'H_REPEAT_S2334'), ('A_E_S2334', 'E_REPEAT_S2334'),
         ('A_H_S2334', 'A_E_S2334'), ('A_H_S2334', 'CTRL_S2334'), ('A_E_S2334', 'CTRL_S2334'))
OLD_PAIRS = (('H_SIMPLE', 'M0_CTRL'), ('E_SIMPLE', 'M0_CTRL'), ('H_SIMPLE', 'E_SIMPLE'))


def describe(rows, start, stop, fields):
    window = [rows[i] for i in range(start, stop+1)]
    return {field: 100*statistics.mean(float(r[field]) for r in window) for field in fields}


def paired(first, second, start, stop, fields):
    result = {}
    for field in fields:
        delta = [100*(float(first[i][field])-float(second[i][field])) for i in range(start, stop+1)]
        result[field] = dict(mean_pp=statistics.mean(delta), sd_pp=statistics.pstdev(delta),
                             positive_fraction=sum(x > 0 for x in delta)/len(delta), n=len(delta))
    return result


def peak_window(control, width=16):
    start = max(range(min(control), max(control)-width+2),
                key=lambda i: statistics.mean(control[j]['val_F1'] for j in range(i,i+width)))
    return start, start+width-1


def historical(root):
    report = {}
    for dataset, windows in WINDOWS.items():
        trials = {}
        for arm in ('H_SIMPLE', 'E_SIMPLE', 'M0_CTRL'):
            p = root / arm / dataset / 'epochs.csv'
            with p.open(encoding='utf8', newline='') as stream:
                trials[arm] = {int(r['epoch']):r for r in csv.DictReader(stream)}
        report[dataset] = dict(pairs={f'{a}-{b}': {w:paired(trials[a], trials[b], lo, hi, METRICS)
                                                   for w,(lo,hi) in windows.items()} for a,b in OLD_PAIRS})
    return dict(split='historical test selection', datasets=report)


def formal(root):
    from export_training_records import parse_log
    summary, trials, final_val = {}, {}, {}
    for name in experiments():
        folder = root / name
        d = json.loads((folder/'result.json').read_text())
        rows, _ = parse_log((folder/'train_log.txt').read_text(encoding='utf8'))
        metrics = {row['epoch']:row for row in rows if 'val_F1' in row}
        trials[name] = metrics
        final = max(metrics)
        manifest = json.loads((folder/'run_manifest.json').read_text())
        if d['selection_split'] != 'test' or d['independent_test']:
            raise RuntimeError(f'expected test selection for {name}')
        final_val[name] = 100*d['last_val_f1']
        summary[name] = dict(seed=manifest['seed'], selected_test_F1_pct=100*metrics[d['best_epoch']]['val_F1'],
                             final_test_F1_pct=100*d['metrics']['F1'],
                             calibrated_test_F1_pct=100*d['test_calibrated']['F1'],
                             test_selection_last10=describe(metrics, final-9, final, METRICS),
                             windows={w:describe(metrics, lo, hi, METRICS)
                                      for w,(lo,hi) in WINDOWS[name.split('/')[1]].items()})
    pairs, peaks, floor = {}, {}, {}
    ctrl_pairs = {('CTRL_ANCHOR', 'CTRL_REPEAT'), ('CTRL_ANCHOR', 'DETAIL_OFF'), ('CTRL_REPEAT', 'DETAIL_OFF')}
    for d in DATASETS:
        anchor = 'CTRL_ANCHOR' if f'CTRL_ANCHOR/{d}' in trials else 'DETAIL_OFF'
        control = trials[f'{anchor}/{d}']
        peaks[d] = peak_window(control)
        windows = dict(**WINDOWS[d], last10=(max(control)-9,max(control)), exploratory_peak=peaks[d])
        pairs[d] = {}
        for a,b in PAIRS:
            left,right = f'{a}/{d}',f'{b}/{d}'
            if left not in trials or right not in trials:
                continue
            values = {w:paired(trials[left],trials[right],lo,hi,METRICS) for w,(lo,hi) in windows.items()}
            pairs[d][f'{a}-{b}'] = values
            if (a,b) in ctrl_pairs:
                floor[f'{a}-{b}/{d}'] = values['last10']['val_F1']
        for name, trial in trials.items():
            if name.endswith('/'+d):
                summary[name]['exploratory_test_selection_peak'] = describe(trial,*peaks[d],METRICS)
    frozen = json.loads((root/'analysis/frozen_summary.json').read_text())['datasets']
    repeats = {}
    for d in DATASETS[:2]:
        for old, new in (('H_SIMPLE','H_REPEAT'), ('E_SIMPLE','E_REPEAT'), ('M0_CTRL','CTRL_REPEAT')):
            a = 100*frozen[d]['arms'][old]['fixed_budget_val']['F1']
            b = final_val[f'{new}/{d}']
            repeats[f'{new}/{d}'] = dict(run11_final_checkpoint_val=a, run12_final_checkpoint_val=b,
                                         delta_pp=b-a)
    whu = DATASETS[0]
    seed_effects = {}
    for family in ('H', 'E'):
        for comparator in (f'{family}_REPEAT', 'CTRL'):
            first = 'CTRL_ANCHOR' if comparator == 'CTRL' else comparator
            second = f'{comparator}_S2334'
            seed_effects[f'A_{family}-{comparator}'] = {
                '2333': pairs[whu][f'A_{family}-{first}']['plateau']['val_F1'],
                '2334': pairs[whu][f'A_{family}_S2334-{second}']['plateau']['val_F1'],
            }
    return dict(selection_split='test', independent_test=False, calibration_split='val',
                primary_test_threshold=.5, arms=summary, test_selection_pairs=pairs,
                exploratory_peak_windows_zero_based=peaks, same_seed_numeric_floor_last10=floor,
                whu_two_seed_plateau_effects=seed_effects,
                historical_single_final_checkpoint_val_secondary=repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--historical', action='store_true')
    args = parser.parse_args()
    report = historical(args.source) if args.historical else formal(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
