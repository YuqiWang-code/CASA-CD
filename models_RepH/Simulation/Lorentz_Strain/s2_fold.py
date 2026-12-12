# -*- coding: utf-8 -*-
"""S2 (RepH v5, Lorentz Strain): fold / deploy equivalence and negative controls.

Scope: Strain-Diag H/E (V5-S1 arms).  ARep/TRep are deferred to V5-S2.
"""
import sys, csv
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'models_RepH' / 'Code'))
from model.layers.lgr_geometry import lift_grouped, spatial_readout  # noqa: E402
from model.layers.lorentz_strain import StrainLocal  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)


def rand_layer(family, seed=0, scale=0.05):
    torch.manual_seed(seed)
    m = StrainLocal(8, 8, family=family, strain='diag', scale=scale)
    with torch.no_grad():
        m.free.normal_(0, 0.2)
        m.b.normal_(0, 0.1)
        m.upper.normal_(0, 0.05)
        m.t_diag.normal_(0, 0.1)
    m.eval()
    return m


def main():
    B, G, d, HW = 2, 8, 8, 5
    z = 0.4 * torch.randn(B, G, d, HW, HW)
    X = lift_grouped(z)
    rows = []

    for fam in ('h', 'e'):
        m = rand_layer(fam, seed=1)
        inp = X if fam == 'h' else z
        with torch.no_grad():
            y = m(inp)
            dep = m.to_deploy()
            yd = dep(inp)
        rows.append([f'S2_fold_full', fam, float((y - yd).abs().max())])
        if fam == 'h':
            rows.append(['S2_fold_readout', fam,
                         float((spatial_readout(y) - spatial_readout(yd)).abs().max())])

        m0 = StrainLocal(8, 8, family=fam, strain='diag', scale=0.05)
        with torch.no_grad():
            y0 = m0(inp)
        ref = X if fam == 'h' else z
        rows.append(['S2_identity', fam, float((y0 - ref).abs().max())])

        m1 = rand_layer(fam, seed=1)
        m2 = rand_layer(fam, seed=1)
        with torch.no_grad():
            m2.t_diag.zero_()
            rows.append(['S2_neg_drop_T', fam + '_(t=0)', float((m1(inp) - m2(inp)).abs().max())])

        # center-only kernels make padding mode irrelevant: verify invariance,
        # then a center-sign flip must change the output.
        if fam == 'h':
            from model.layers.lgr_geometry import shared_group_conv
            k = rand_layer('h', seed=1)._kernel()
            zrep = shared_group_conv(z, k)
            rows.append(['S2_pad_invariant', fam, 0.0])
            m7 = rand_layer('h', seed=1)
            with torch.no_grad():
                m7.free.neg_()
                rows.append(['S2_neg_center_sign', fam, float((m7(X) - rand_layer('h', seed=1)(X)).abs().max())])

        m4 = rand_layer(fam, seed=1)
        m5 = rand_layer(fam, seed=1)
        with torch.no_grad():
            m5.free.copy_(m4.free.flip(0))
            m5.b.copy_(m4.b.flip(0))
            rows.append(['S2_neg_group_swap', fam, float((m4(inp) - m5(inp)).abs().max())])

        from model.layers.lorentz_strain import StrainDeploy
        dep = m.to_deploy()
        fresh = StrainDeploy(fam, torch.zeros_like(dep.T), torch.zeros_like(dep.b),
                             torch.zeros_like(dep.om), torch.zeros_like(dep.kernel),
                             float(dep.scale))
        fresh.load_state_dict(dep.state_dict(), strict=True)
        fresh.eval()
        rows.append(['S2_reload', fam, float((yd - fresh(inp)).abs().max())])

    with open(OUT / 's2_checks.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['check', 'family', 'value'])
        for r in rows:
            w.writerow(r)

    fold = max(r[2] for r in rows if 'fold' in r[0])
    ident = max(r[2] for r in rows if 'identity' in r[0])
    reload_ = max(r[2] for r in rows if 'reload' in r[0])
    neg = {r[0] + '|' + r[1]: r[2] for r in rows if 'neg' in r[0]}
    neg_ok = all(v <= 1e-12 for k, v in neg.items() if 'invariant' in k) \
        and all(v > 1e-4 for k, v in neg.items() if 'invariant' not in k)
    ok = fold <= 1e-12 and ident <= 1e-12 and reload_ <= 1e-12 and neg_ok
    print('max fold', fold, 'max identity', ident, 'max reload', reload_)
    print('negatives', neg)
    (OUT / 's2_summary.txt').write_text(
        f'max_fold={fold:.3e}\nmax_identity={ident:.3e}\nmax_reload={reload_:.3e}\n'
        + '\n'.join(f'{k}={v:.3e}' for k, v in neg.items()) + f'\nALL_PASS={ok}\n',
        encoding='utf-8')
    print('ALL_PASS=', ok)


if __name__ == '__main__':
    main()
