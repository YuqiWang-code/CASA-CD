"""Summarize full frozen-val interventions and match the CTRL false-positive count."""
import argparse
import json
from pathlib import Path

from config import DATASETS


def summarize(directory):
    datasets = {}
    for dataset, count in zip(DATASETS, (743, 4000)):
        key = dataset.split('-')[0]
        arms = ('H_SIMPLE', 'E_SIMPLE', 'M0_CTRL')
        reports = {arm: json.loads((directory / f'{key}_{arm}.json').read_text()) for arm in arms}
        references = {arm: json.loads((directory / f'{key}_{arm}_last.json').read_text()) for arm in arms}
        wide = {arm: json.loads((directory / f'{key}_{arm}_wide.json').read_text()) for arm in arms}
        if any(r['samples'] != count or r['split'] != 'val' or r['device'] != 'cpu'
               for r in (*reports.values(), *references.values(), *wide.values())):
            raise RuntimeError(f'incomplete frozen validation: {dataset}')
        target_fp = wide['M0_CTRL']['operating_point']['default']['fp']
        items = {}
        for arm, report in reports.items():
            calibration = wide[arm]
            point = calibration['operating_point']
            curve = point['curve']
            match = min(range(len(curve)), key=lambda i: (abs(curve[i]['fp']-target_fp),
                                                         abs(curve[i]['threshold']-.5)))
            indices = calibration['default_threshold_index'], match
            items[arm] = dict(default=point['default'], calibrated=point['best'],
                              val_f1_calibration_gain_pp=100*(point['best']['F1']-point['default']['F1']),
                              matched_fp=curve[match], matched_fp_error=curve[match]['fp']-target_fp,
                              original_narrow_grid_best=report['operating_point']['best'],
                              component_area_bins=calibration['component_area_bins'],
                              component_pixels=calibration['interior_component_pixels'],
                              component_fn_default=[row[indices[0]] for row in calibration['interior_component_fn_by_threshold']],
                              component_fn_matched_fp=[row[indices[1]] for row in calibration['interior_component_fn_by_threshold']],
                              fixed_budget_val=references[arm]['interventions']['baseline']['global_score'],
                              interventions=report['interventions'])
        datasets[dataset] = dict(samples=count, ctrl_fp=target_fp, arms=items)
    return dict(completed=True, selection_split='val', device='cpu', datasets=datasets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    (args.directory / 'frozen_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for dataset, record in report['datasets'].items():
        for name, item in record['arms'].items():
            modes = item['interventions']
            base = modes['baseline']
            delta = {mode: round(100*(v['boundary']['1']['F1']-base['boundary']['1']['F1']), 4)
                     for mode, v in modes.items()}
            print(dataset, name, 'F1@.5', round(100*item['default']['F1'], 4),
                  'tau*', item['calibrated']['threshold'], 'gain pp', round(item['val_f1_calibration_gain_pp'], 4),
                  'boundary1px delta pp', delta)


if __name__ == '__main__':
    main()
