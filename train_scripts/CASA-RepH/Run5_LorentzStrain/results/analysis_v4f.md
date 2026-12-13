# V4-F paired analysis

| dataset | arm | n | mean F1 | std |
|---|---|---:|---:|---:|
| LEVIR-CD-256 | none | 2 | 0.91468 | 0.00083 |
| LEVIR-CD-256 | e-la-c-plain | 2 | 0.91461 | 0.00018 |
| LEVIR-CD-256 | e-la-c-rep | 2 | 0.91421 | 0.00042 |
| LEVIR-CD-256 | h-la-c-plain | 2 | 0.91419 | 0.00007 |
| LEVIR-CD-256 | h-la-c-rep | 2 | 0.91595 | 0.00018 |
| SYSU-CD-256 | none | 2 | 0.80970 | 0.00180 |
| SYSU-CD-256 | e-la-c-plain | 2 | 0.81387 | 0.00126 |
| SYSU-CD-256 | e-la-c-rep | 2 | 0.80481 | 0.00602 |
| SYSU-CD-256 | h-la-c-plain | 2 | 0.80734 | 0.00514 |
| SYSU-CD-256 | h-la-c-rep | 2 | 0.80655 | 0.00201 |

## LEVIR-CD-256 paired deltas (pp)

| pair | seeds | mean Δ (pp) | sd (pp) |
|---|---:|---:|---:|
| H-Rep − H-Plain | 2 | +0.176 | 0.010 |
| E-Rep − E-Plain | 2 | -0.040 | 0.024 |
| H-Rep − CTRL | 2 | +0.127 | 0.065 |
| E-Rep − CTRL | 2 | -0.046 | 0.125 |
| H-Plain − E-Plain | 2 | -0.042 | 0.025 |
| interaction (ΔH−ΔE) | 2 | +0.216 | 0.034 |

## SYSU-CD-256 paired deltas (pp)

| pair | seeds | mean Δ (pp) | sd (pp) |
|---|---:|---:|---:|
| H-Rep − H-Plain | 2 | -0.079 | 0.313 |
| E-Rep − E-Plain | 2 | -0.905 | 0.476 |
| H-Rep − CTRL | 2 | -0.315 | 0.381 |
| E-Rep − CTRL | 2 | -0.488 | 0.783 |
| H-Plain − E-Plain | 2 | -0.653 | 0.388 |
| interaction (ΔH−ΔE) | 2 | +0.826 | 0.789 |

Notes: single-seed rows give no sd; do not claim stability before 3 seeds. All values are val-probe F1 at best val F1 epoch, test never used.