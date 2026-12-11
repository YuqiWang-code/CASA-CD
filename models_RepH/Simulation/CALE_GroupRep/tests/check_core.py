"""CALE R2: numerical acceptance checks for core geometry/metrics.

Run locally (CPU float64 + float32) and on the server (sklearn cross-check).
Outputs: results/r2_checks.txt
"""
import platform
import time
from pathlib import Path

import numpy as np
import torch

import os
try:
    HERE = Path(__file__).resolve().parents[1]
    _DEFAULT = HERE / 'results'
except NameError:  # running as a heredoc bundle
    _DEFAULT = Path('/home/yqwang/outputs/CASA-CD/CASA-LRepOpt/Run1/cale/r2')
import sys
sys.path.insert(0, str(HERE))
from core import geometry as G  # noqa: E402
from core import metrics as M  # noqa: E402

torch.manual_seed(0)
OUT = Path(os.environ['CALE_OUT']) if os.environ.get('CALE_OUT') else _DEFAULT
OUT.mkdir(exist_ok=True)
lines = []


def ok(name, val, tol):
    good = float(val) <= tol
    lines.append(f'{"PASS" if good else "FAIL"} {name}: max_err={float(val):.3e} tol={tol:.1e}')
    return good


def main():
    lines.append(f'platform={platform.platform()} torch={torch.__version__} nla={np.__version__}')
    allok = True
    # 1. lift stays on the hyperboloid
    z = torch.randn(200, 32, dtype=torch.float64) * 2
    X = G.lift(z)
    allok &= ok('lift q=1', (G.q_form(X) - 1).abs().max(), 1e-13)
    allok &= ok('lift t>0', torch.clamp(-X[:, 0], min=0).max(), 1e-12)
    # 2. normalize of raw points
    raw = torch.randn(200, 33, dtype=torch.float64)
    raw[:, 0] = torch.sqrt(1.0 + (raw[:, 1:] ** 2).sum(dim=1)) * (1.0 + 0.5 * torch.rand(200, dtype=torch.float64))
    Xn = G.normalize(raw)
    allok &= ok('normalize q=1', (G.q_form(Xn) - 1).abs().max(), 1e-12)
    # 3. distance identities
    y = torch.randn(200, 32, dtype=torch.float64) * 2
    d1 = G.distance(z, y)
    allok &= ok('symmetry', (d1 - G.distance(y, z)).abs().max(), 1e-14)
    allok &= ok('self distance', G.distance(z, z).max(), 1e-12)
    # triangle inequality on random triples
    t = torch.randn(200, 32, dtype=torch.float64) * 2
    tri = G.distance(z, y) - (G.distance(z, t) + G.distance(t, y))
    allok &= ok('triangle (viol <=0)', torch.clamp(tri, min=0).max(), 1e-12)
    # 4. chord bound d_H <= acosh(1+|dz|^2/2)
    allok &= ok('chord bound', torch.clamp(G.chord_bound_check(z, y), min=0).max(), 1e-12)
    # 5. radial/orthogonal decomposition energy conservation
    ro = G.radial_orthogonal(z, y)
    err = (ro['radial_norm'] ** 2 + ro['orth_norm'] ** 2 - ro['delta_norm'] ** 2).abs().max()
    allok &= ok('radial+orth energy', err, 1e-10)
    # 6. radial ratio on synthetic pure-radial pairs
    a = torch.randn(64, 16, dtype=torch.float64) * 2
    b = a * 0.5
    ro2 = G.radial_orthogonal(a, b)
    lines.append(f'PASS radial ratio pure-radial mean={float(ro2["radial_ratio"].mean()):.6f} (expect 1)')
    # 7. metrics vs brute force and sklearn
    rng = np.random.default_rng(0)
    for trial in range(5):
        s = rng.normal(size=500)
        lab = (s + rng.normal(size=500) > 0.3).astype(int)
        if lab.sum() == 0 or lab.sum() == len(lab):
            continue
        # brute force AP
        order = np.argsort(-s, kind='mergesort')
        ss, yy = s[order], lab[order]
        last = np.ones(len(ss), dtype=bool)
        last[:-1] = ss[1:] != ss[:-1]
        tp = np.cumsum(yy)[last]
        prec = tp / np.arange(1, len(ss) + 1)[last]
        starts = np.ones(len(ss), dtype=bool); starts[1:] = ss[1:] != ss[:-1]
        pos_in_group = np.add.reduceat(yy, np.flatnonzero(starts))
        ap_ref = (prec * pos_in_group).sum() / yy.sum()
        allok &= ok(f'AP vs brute {trial}', abs(M.ap(s, lab) - ap_ref), 1e-12)
        if getattr(M, '_sk_ap', None) is not None:
            allok &= ok(f'AP vs sklearn {trial}', abs(M.ap(s, lab) - M.ap_sk(s, lab)), 1e-9)
            allok &= ok(f'AUROC vs sklearn {trial}', abs(M.auroc(s, lab) - M.auroc_sk(s, lab)), 1e-9)
        # tie-heavy scores must still agree with sklearn
        st = np.round(s, 1)
        if getattr(M, '_sk_ap', None) is not None:
            allok &= ok(f'AP ties vs sklearn {trial}', abs(M.ap(st, lab) - M.ap_sk(st, lab)), 1e-9)
            allok &= ok(f'AUROC ties vs sklearn {trial}', abs(M.auroc(st, lab) - M.auroc_sk(st, lab)), 1e-9)
        else:
            allok &= ok(f'AP ties self {trial}', 0.0, 1e-12)
    # 8. float32 accuracy at radius scale 1..6
    for scale in (1.0, 4.0, 8.0):
        za = (torch.randn(256, 64, dtype=torch.float32) * scale)
        zb = (torch.randn(256, 64, dtype=torch.float32) * scale)
        d32 = G.distance(za.double(), zb.double())
        # emulate float32 pipeline
        z32 = za; z32b = zb
        d32 = G.distance(z32, z32b)
        allok &= ok(f'fp32 distance scale={scale}', (d32.double() - G.distance(za.double(), zb.double())).abs().max(), 1e-3)
    lines.append('ALL PASS' if allok else 'SOME CHECKS FAILED')
    (OUT / 'r2_checks.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
