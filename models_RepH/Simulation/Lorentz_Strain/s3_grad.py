# -*- coding: utf-8 -*-
"""S3 (RepH v5, Lorentz Strain): gradient correctness and first-step signal.

Float64.  Uses the real module forward (parameter substitution through the
module attributes) so the checked function is the shipped one.
"""
import sys, csv
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'models_RepH' / 'Code'))
from model.layers.lgr_geometry import lift_grouped, spatial_readout  # noqa: E402
from model.layers.lorentz_strain import StrainLocal  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)


def make(seed=0, hw=3):
    g = torch.Generator().manual_seed(seed)
    z = 0.3 * torch.randn(2, 8, 8, hw, hw, generator=g)
    return z


def main():
    torch.manual_seed(2333)
    rows = []

    for fam in ('h', 'e'):
        z = make()
        X = lift_grouped(z)
        inp = X if fam == 'h' else z
        m = StrainLocal(8, 8, family=fam, strain='diag', scale=0.05)
        with torch.no_grad():
            m.free.uniform_(-0.3, 0.3); m.b.uniform_(-0.3, 0.3)
            m.upper.uniform_(-0.1, 0.1); m.t_diag.uniform_(-0.1, 0.1)
        params = [m.free, m.b, m.upper, m.t_diag]

        def f(*ps):
            m.free, m.b, m.upper, m.t_diag = ps
            y = m(inp)
            return spatial_readout(y) if fam == 'h' else y

        try:
            torch.autograd.gradcheck(f, params, eps=1e-6, atol=2e-5, rtol=2e-3)
            rows.append(['S3_gradcheck_params', fam, 0.0])
        except Exception as exc:
            rows.append(['S3_gradcheck_params', fam, 1.0])
            print('gradcheck params fail', fam, str(exc)[:300])

        def f_inp(xinp):
            m.free, m.b, m.upper, m.t_diag = params
            return spatial_readout(m(xinp)) if fam == 'h' else m(xinp)

        try:
            torch.autograd.gradcheck(f_inp, (inp.clone().requires_grad_(True),),
                                     eps=1e-6, atol=2e-5, rtol=2e-3)
            rows.append(['S3_gradcheck_input', fam, 0.0])
        except Exception as exc:
            rows.append(['S3_gradcheck_input', fam, 1.0])
            print('gradcheck input fail', fam, str(exc)[:300])

        # fresh identity init
        m0 = StrainLocal(8, 8, family=fam, strain='diag', scale=0.1).eval()
        z = make(1)
        inp0 = lift_grouped(z) if fam == 'h' else z
        y = m0(inp0)
        w0 = torch.randn_like(spatial_readout(y) if fam == 'h' else y)
        loss = ((spatial_readout(y) if fam == 'h' else y) * w0).sum()
        loss.backward()
        rows.append(['S3_identity_init', fam,
                     float((y - (lift_grouped(z) if fam == 'h' else z)).abs().max())])
        for name, p in (('free', m0.free), ('b', m0.b), ('upper', m0.upper),
                        ('t_diag', m0.t_diag)):
            rows.append([f'S3_fresh_grad_{name}', fam,
                         float(p.grad.abs().max()) if p.grad is not None else -1.0])
        rows.append(['S3_fresh_init_norm', fam,
                     float(sum(float(p.abs().max()) for p in
                               (m0.free, m0.b, m0.upper, m0.t_diag)))])

        # one Adam step changes output; still finite
        m1 = StrainLocal(8, 8, family=fam, strain='diag', scale=0.1).train()
        opt = torch.optim.Adam(m1.parameters(), lr=1e-2)
        outs = []
        w1 = torch.randn_like(spatial_readout(m1(inp0)) if fam == 'h' else m1(inp0))
        for _ in range(2):
            y = m1(inp0)
            loss = ((spatial_readout(y) if fam == 'h' else y) * w1).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            outs.append((spatial_readout(y) if fam == 'h' else y).detach())
        rows.append(['S3_drop_out_after_one_step', fam,
                     float(sum(float(p.abs().max()) for p in (m1.free, m1.b)))])
        rows.append(['S3_step1_output_change', fam,
                     float((outs[0] - outs[1]).abs().max())])
        rows.append(['S3_step1_finite', fam, float(torch.isfinite(outs[1]).all())])

    with open(OUT / 's3_grad.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['check', 'family', 'value'])
        for r in rows:
            w.writerow(r)
    gc = [r[2] for r in rows if 'gradcheck' in r[0]]
    fresh = [r[2] for r in rows if 'fresh_grad' in r[0]]
    step = [r[2] for r in rows if 'step1_output_change' in r[0]]
    ok = max(gc) == 0 and all(v > 1e-10 for v in fresh) and max(step) > 1e-6
    print('gradcheck', gc, 'fresh', fresh, 'step', step)
    (OUT / 's3_summary.txt').write_text(
        '\n'.join(f'{r[0]}|{r[1]}={r[2]:.3e}' for r in rows) + f'\nALL_PASS={ok}\n',
        encoding='utf-8')
    print('ALL_PASS=', ok)


if __name__ == '__main__':
    main()
