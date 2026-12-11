"""Paired analysis of LC4-R / LC5-R runs (per-seed paired deltas, mean, sd, CI)."""
import csv, math, os
import numpy as np


def load(fn):
    with open(fn, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def paired(rows, arm_a, arm_b, key, seeds):
    a = {int(r['seed']): float(r[key]) for r in rows if r['arm'] == arm_a}
    b = {int(r['seed']): float(r[key]) for r in rows if r['arm'] == arm_b}
    ds = [b[s] - a[s] for s in seeds if s in a and s in b]
    if not ds:
        return None
    ds = np.array(ds)
    n = len(ds)
    mean = ds.mean(); sd = ds.std(ddof=1) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    ci = (mean - 1.96 * se, mean + 1.96 * se) if n > 1 else (mean, mean)
    return dict(n=n, mean=float(mean), sd=float(sd), ci_lo=float(ci[0]), ci_hi=float(ci[1]),
                wins=int((ds < 0).sum()), losses=int((ds > 0).sum()), diffs=[float(x) for x in ds])


def arm_summary(rows, key, arms, seeds):
    out = {}
    for arm in arms:
        vals = [float(r[key]) for r in rows if r['arm'] == arm and int(r['seed']) in seeds]
        if vals:
            out[arm] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
    return out


def main():
    seeds = [2333, 2334, 2335, 2336, 2337]
    lines = ['# LC4-R / LC5-R paired analysis', '']
    for task in ('t1', 't2'):
        fn = f'results/lc4r_{task}.csv'
        if not os.path.exists(fn):
            continue
        rows = load(fn)
        lines += [f'## LC4-R {task} (MSE; lower is better)', '']
        arms = ['E-Plain', 'E-Rep', 'H-Plain-Common', 'H-Rep-Common', 'H-Plain-LC', 'H-Rep-LC',
                'H-Rep-Duplicate', 'H-Plain-LR', 'H-Rep-LR']
        sm = arm_summary(rows, 'test_loss', arms, seeds)
        for arm, (m, s) in sm.items():
            lines.append(f'- {arm}: test MSE {m:.3e} ± {s:.1e}')
        lines.append('')
        pairs = [('E-Rep', 'E-Plain', 'ΔE = MSE(E-Rep) − MSE(E-Plain)'),
                 ('H-Rep-LC', 'H-Plain-LC', 'ΔH = MSE(H-Rep-LC) − MSE(H-Plain-LC)'),
                 ('H-Rep-Common', 'H-Plain-Common', 'ΔH_common = MSE(H-Rep-Common) − MSE(H-Plain-Common)'),
                 ('H-Rep-Duplicate', 'H-Plain-Common', 'ΔH_dup = MSE(H-Rep-Duplicate) − MSE(H-Plain-Common)')]
        if 'H-Plain-LR' in sm:
            pairs += [('H-Rep-LR', 'H-Plain-LR', 'ΔLR = MSE(H-Rep-LR) − MSE(H-Plain-LR)'),
                      ('H-Rep-LR', 'H-Rep-LC', 'ΔLR-rep = MSE(H-Rep-LR) − MSE(H-Rep-LC)'),
                      ('H-Plain-LR', 'H-Plain-LC', 'ΔLR-plain = MSE(H-Plain-LR) − MSE(H-Plain-LC)')]
        for a, b, label in pairs:
            p = paired(rows, a, b, 'test_loss', seeds)
            if p:
                lines.append(f'- {label}: mean {p["mean"]:+.3e} sd {p["sd"]:.1e} '
                             f'CI[{p["ci_lo"]:+.1e},{p["ci_hi"]:+.1e}] wins {p["wins"]}/{p["n"]} '
                             f'({p["diffs"]})')
        lines.append('')
    fn = 'results/lc5r_runs.csv'
    if os.path.exists(fn):
        rows = load(fn)
        lines += ['## LC5-R (AP; higher is better)', '']
        arms = sorted({r['arm'] for r in rows})
        sm = arm_summary(rows, 'ap', arms, seeds)
        for arm, (m, s) in sm.items():
            lines.append(f'- {arm}: AP {m:.4f} ± {s:.4f}')
        lines.append('')
        pairs = [('H-Rep-LC', 'H-Plain-LC'), ('H-Rep-LR', 'H-Plain-LR'), ('H-Rep-Common', 'H-Plain-Common'),
                 ('E-Rep', 'E-Plain'), ('H-Rep-LR', 'H-Rep-LC'), ('H-Plain-LR', 'H-Plain-LC')]
        for a, b in pairs:
            if a in sm and b in sm:
                p = paired(rows, b, a, 'ap', seeds)
                if p:
                    lines.append(f'- ΔAP({a} − {b}): mean {p["mean"]:+.4f} sd {p["sd"]:.4f} '
                                 f'CI[{p["ci_lo"]:+.4f},{p["ci_hi"]:+.4f}] wins {p["wins"]}/{p["n"]} '
                                 f'({p["diffs"]})')
        lines.append('')
        for key, name in [('weak_recall', 'weak recall'), ('small_recall', 'small-target recall'),
                          ('pseudo_fpr', 'pseudo FPR'), ('bg_fpr', 'background FPR')]:
            smk = arm_summary(rows, key, arms, seeds)
            lines.append(f'### {name}')
            for arm, (m, s) in smk.items():
                lines.append(f'- {arm}: {m:.4f} ± {s:.4f}')
            lines.append('')
    with open('results/analysis_learning.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:60]))
    print('... saved results/analysis_learning.md')


if __name__ == '__main__':
    main()
