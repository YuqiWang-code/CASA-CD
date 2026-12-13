# V4-F paired analysis

| dataset | arm | n | mean F1 | std |
|---|---|---:|---:|---:|
| LEVIR-CD-256 | none | 3 | 0.91447 | 0.00069 |
| LEVIR-CD-256 | e-la-c-plain | 3 | 0.91482 | 0.00039 |
| LEVIR-CD-256 | e-la-c-rep | 3 | 0.91441 | 0.00045 |
| LEVIR-CD-256 | h-la-c-plain | 3 | 0.91404 | 0.00027 |
| LEVIR-CD-256 | h-la-c-rep | 3 | 0.91511 | 0.00145 |
| SYSU-CD-256 | none | 3 | 0.80902 | 0.00173 |
| SYSU-CD-256 | e-la-c-plain | 3 | 0.81111 | 0.00485 |
| SYSU-CD-256 | e-la-c-rep | 3 | 0.80652 | 0.00518 |
| SYSU-CD-256 | h-la-c-plain | 3 | 0.80804 | 0.00383 |
| SYSU-CD-256 | h-la-c-rep | 3 | 0.80612 | 0.00160 |

## LEVIR-CD-256 paired deltas (pp)

| pair | seeds | mean Δ (pp) | sd (pp) |
|---|---:|---:|---:|
| H-Rep − H-Plain | 3 | +0.108 | 0.118 |
| E-Rep − E-Plain | 3 | -0.042 | 0.017 |
| H-Rep − CTRL | 3 | +0.064 | 0.118 |
| E-Rep − CTRL | 3 | -0.007 | 0.112 |
| H-Plain − E-Plain | 3 | -0.079 | 0.066 |
| interaction (ΔH−ΔE) | 3 | +0.149 | 0.117 |

## SYSU-CD-256 paired deltas (pp)

| pair | seeds | mean Δ (pp) | sd (pp) |
|---|---:|---:|---:|
| H-Rep − H-Plain | 3 | -0.192 | 0.295 |
| E-Rep − E-Plain | 3 | -0.459 | 0.843 |
| H-Rep − CTRL | 3 | -0.290 | 0.273 |
| E-Rep − CTRL | 3 | -0.250 | 0.690 |
| H-Plain − E-Plain | 3 | -0.307 | 0.659 |
| interaction (ΔH−ΔE) | 3 | +0.267 | 1.118 |

Notes: single-seed rows give no sd; do not claim stability before 3 seeds. All values are val-probe F1 at best val F1 epoch, test never used.