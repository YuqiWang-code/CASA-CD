# V4-F paired analysis

| dataset | arm | n | mean F1 | std |
|---|---|---:|---:|---:|
| LEVIR-CD-256 | none | 2 | 0.91468 | 0.00083 |
| LEVIR-CD-256 | e-la-c-plain | 1 | 0.91448 | 0.00000 |
| LEVIR-CD-256 | e-la-c-rep | 1 | 0.91391 | 0.00000 |
| LEVIR-CD-256 | h-la-c-plain | 1 | 0.91424 | 0.00000 |
| LEVIR-CD-256 | h-la-c-rep | 1 | 0.91607 | 0.00000 |
| SYSU-CD-256 | none | 1 | 0.80842 | 0.00000 |
| SYSU-CD-256 | e-la-c-plain | 1 | 0.81476 | 0.00000 |
| SYSU-CD-256 | e-la-c-rep | 1 | 0.80907 | 0.00000 |
| SYSU-CD-256 | h-la-c-plain | 1 | 0.81097 | 0.00000 |
| SYSU-CD-256 | h-la-c-rep | 1 | 0.80796 | 0.00000 |

## LEVIR-CD-256 paired deltas (pp)

| pair | seeds | mean Δ (pp) | sd (pp) |
|---|---:|---:|---:|
| H-Rep − H-Plain | 1 | +0.183 | 0.000 |
| E-Rep − E-Plain | 1 | -0.057 | 0.000 |
| H-Rep − CTRL | 1 | +0.081 | 0.000 |
| E-Rep − CTRL | 1 | -0.135 | 0.000 |
| H-Plain − E-Plain | 1 | -0.024 | 0.000 |
| interaction (ΔH−ΔE) | 1 | +0.240 | 0.000 |

## SYSU-CD-256 paired deltas (pp)

| pair | seeds | mean Δ (pp) | sd (pp) |
|---|---:|---:|---:|
| H-Rep − H-Plain | 1 | -0.301 | 0.000 |
| E-Rep − E-Plain | 1 | -0.569 | 0.000 |
| H-Rep − CTRL | 1 | -0.046 | 0.000 |
| E-Rep − CTRL | 1 | +0.065 | 0.000 |
| H-Plain − E-Plain | 1 | -0.379 | 0.000 |
| interaction (ΔH−ΔE) | 1 | +0.268 | 0.000 |

Notes: single-seed rows give no sd; do not claim stability before 3 seeds. All values are val-probe F1 at best val F1 epoch, test never used.