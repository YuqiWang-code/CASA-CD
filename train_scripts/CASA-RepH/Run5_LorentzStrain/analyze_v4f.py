"""Paired analysis of V4-F (5 arms x 2 datasets x 3 seeds, val probe F1)."""
import csv
import statistics as st

PATH = 'results_v4f.csv'
rows = list(csv.DictReader(open(PATH, encoding='utf-8')))
data = {}
for r in rows:
    data[(r['dataset'], r['arm'], int(r['seed']))] = float(r['val_f1'])

def pair(ds, a, b):
    ds_d = []
    for s in (2333, 2334, 2335):
        ds_d.append((data[(ds, a, s)] - data[(ds, b, s)]) * 100)
    return st.mean(ds_d), st.stdev(ds_d) if len(ds_d) > 1 else 0.0, ds_d

comparisons = [
    ('rep_H', 'h-la-c-rep', 'h-la-c-plain'),
    ('rep_E', 'e-la-c-rep', 'e-la-c-plain'),
    ('geo_plain', 'h-la-c-plain', 'e-la-c-plain'),
    ('geo_rep', 'h-la-c-rep', 'e-la-c-rep'),
    ('h_plain_vs_ctrl', 'h-la-c-plain', 'none'),
    ('h_rep_vs_ctrl', 'h-la-c-rep', 'none'),
    ('e_plain_vs_ctrl', 'e-la-c-plain', 'none'),
    ('e_rep_vs_ctrl', 'e-la-c-rep', 'none'),
]
print('n=', len(rows))
for cname, a, b in comparisons:
    out = []
    for ds in ('LEVIR-CD-256', 'SYSU-CD-256'):
        m, sd, ds_d = pair(ds, a, b)
        out.append(f'{ds.split("-")[0]} {m:+.2f}±{sd:.2f} (seeds {["%+.2f" % v for v in ds_d]})')
    print(f'{cname:20s} ' + ' | '.join(out))
# interaction (H rep effect - E rep effect), per dataset
print()
for ds in ('LEVIR-CD-256', 'SYSU-CD-256'):
    inter = []
    for s in (2333, 2334, 2335):
        h = data[(ds, 'h-la-c-rep', s)] - data[(ds, 'h-la-c-plain', s)]
        e = data[(ds, 'e-la-c-rep', s)] - data[(ds, 'e-la-c-plain', s)]
        inter.append((h - e) * 100)
    print(f'interaction {ds.split("-")[0]}: {st.mean(inter):+.2f}±{st.stdev(inter):.2f} pp')
