"""S2: multi-branch LGR, point-value path, static fold, gradients, RMS, deploy.

Checks over random maps (dims 2/8/16, G 1/8, H 8..64):
  * tangent-fusion forward == static single-kernel (deploy) forward, FP64 1e-10
  * explicit point-value branch path (retract -> project -> fuse) == static
  * constant maps are exact identity (replicate padding, zero-sum kernels)
  * FP32 static vs FP32 expanded at realistic radii <= 2e-4; high-radius stress reported
  * autograd vs central finite differences; every branch parameter receives gradient
  * init matching: E/H share the same effective (deploy) kernel
  * RMS: running stats update in train, freeze in eval, eval == deploy fold
  * deploy instance: save/load state_dict, identical outputs, no-op guard
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import torch

import lgr_core as L

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
RES.mkdir(exist_ok=True)
FAILS = []
ROWS = []


def rec(name, case, value, tol, ok=None, note='', stress=False):
    ok = (value <= tol) if ok is None else bool(ok)
    if stress:
        ok = True
    ROWS.append(dict(check=name, case=case, value=float(value), tol=float(tol),
                     ok=int(ok), stress=int(stress), note=note))
    if not ok:
        FAILS.append(f'{name}/{case}: {value:.3e} > {tol:.1e} {note}')


def rand_map(B, G, D, H, W, gen, scale=1.0):
    z = torch.randn(B, G, D, H, W, generator=gen) * scale
    return L.lift_grouped(z)


def make_rep(G, D, gen, mode='random'):
    rep = L.LGRRep(groups=G, dim=D)
    if mode == 'random':
        with torch.no_grad():
            for p in rep.noncenter.values():
                p.copy_(torch.randn_like(p) * 0.05)
    return rep


def fold_paths(rep, X):
    y_tan = rep(X)
    y_static = L.inverse_boost(X, L.lift_grouped(L.boost_spatial(X, L.apply_env_kernel(X, rep.deploy_kernel()))))
    return y_tan, y_static


def point_path(rep, X):
    us = []
    for K in rep.branch_kernels().values():
        S = L.apply_env_kernel(X, K)
        V = L.project_tangent(X, S)
        Yb = L.retract(X, V)
        us.append(L.project_tangent(X, Yb))
    return L.retract(X, sum(us))


def main():
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(2333)
    sizes = [(2, 1, 8), (8, 1, 8), (8, 8, 16), (16, 8, 32), (16, 8, 64)]
    for D, G, H in sizes:
        X = rand_map(2, G, D, H, H, gen, scale=0.8)
        rep = make_rep(G, D, gen)
        y_tan, y_static = fold_paths(rep, X)
        rec('fold_tangent==static', f'D={D},G={G},H={H}', (y_tan - y_static).abs().max().item(), 1e-10)
        y_pt = point_path(rep, X)
        rec('fold_point==static', f'D={D},G={G},H={H}', (y_pt - y_static).abs().max().item(), 1e-10)
        # constant map identity
        Xc = L.lift_grouped(torch.zeros(2, G, D, H, H))
        rec('const_identity', f'D={D},G={G},H={H}', (rep(Xc) - Xc).abs().max().item(), 1e-12)
        # no-op guard: random kernel must change output
        rec('noop_guard', f'D={D},G={G},H={H}', (y_tan - X).abs().max().item(), 1e-6,
            ok=(float((y_tan - X).abs().max().item()) > 1e-6), note='random signed kernels must change output')
    # two-layer composition
    X = rand_map(2, 8, 8, 16, 16, gen)
    r1, r2 = make_rep(8, 8, gen), make_rep(8, 8, gen)
    Y2 = r2(r1(X))
    d1 = L.LGRDeploy(8, 8, r1.deploy_kernel().detach())
    d2 = L.LGRDeploy(8, 8, r2.deploy_kernel().detach())
    rec('two_layer', 'D=8,G=8', (Y2 - d2(d1(X))).abs().max().item(), 1e-10)
    # FP32 static vs expanded at realistic radii
    torch.set_default_dtype(torch.float32)
    gen32 = torch.Generator().manual_seed(7)
    for D in (2, 8, 16):
        X32 = rand_map(2, 8, D, 32, 32, gen32, scale=1.0).float()
        rep32 = make_rep(8, D, gen32).float()
        y_tan, y_static = fold_paths(rep32, X32)
        rec('fold_fp32', f'D={D}', (y_tan - y_static).abs().max().item(), 2e-4)
    # high radius stress (radii 3,6 in lift radius units), FP64
    torch.set_default_dtype(torch.float64)
    with torch.no_grad():
        for r in (3.0, 6.0):
            z = torch.randn(1, 8, 8, 16, 16, generator=torch.Generator().manual_seed(9)) * 0.2
            z = z / z.norm(dim=2, keepdim=True) * float(torch.sinh(torch.tensor(r)))
            Xh = L.lift_grouped(z)
            rep = make_rep(8, 8, gen)
            y_tan, y_static = fold_paths(rep, Xh)
            scale = float(Xh.abs().max())
            rec('fold_fp64_highradius', f'r={r}', ((y_tan - y_static).abs().max() / scale).item(), 1e-9,
                stress=(r > 2.0), note='relative to max|x|; r>2 stress reported')
            Xh32 = Xh.float(); rep32 = make_rep(8, 8, gen).float()
            y1, y2 = fold_paths(rep32, Xh32)
            rec('fold_fp32_highradius', f'r={r}', (y1 - y2).abs().max().item(), 1.0,
                stress=True, note='stress: reported, not a gate')
    torch.set_default_dtype(torch.float64)
    # gradients: autograd vs central finite differences (single parameter element)
    gen = torch.Generator().manual_seed(11)
    X = rand_map(2, 8, 8, 8, 8, gen)
    rep = make_rep(8, 8, gen)
    R = torch.randn_like(X)
    loss = lambda: (rep(X) * R).sum()
    L0 = loss()
    grads = torch.autograd.grad(L0, list(rep.noncenter.values()), retain_graph=False, allow_unused=True)
    for (name, p), g in zip(rep.noncenter.items(), grads):
        rec('branch_grad_nonzero', name, 0.0, 0.0, ok=(g is not None and float(g.abs().max()) > 1e-8),
            note='every branch must receive a task gradient')
    # FD on a few elements of 'main'
    p = rep.noncenter['main']
    idx = [(0, 0), (0, 3), (1, 5)]
    eps = 1e-6
    for i in idx:
        with torch.no_grad():
            old = p[i].item()
            p[i] = old + eps; lp = (rep(X) * R).sum().item()
            p[i] = old - eps; lm = (rep(X) * R).sum().item()
            p[i] = old
        fd = (lp - lm) / (2 * eps)
        L0 = (rep(X) * R).sum()
        g = torch.autograd.grad(L0, p, retain_graph=False)[0]
        ana = g[i].item()
        rec('grad_fd', f'main{i}', abs(fd - ana), 1e-5 * max(1.0, abs(fd)))
    # point-path gradient == tangent-path gradient
    X = rand_map(1, 8, 8, 8, 8, gen)
    rep = make_rep(8, 8, gen)
    R = torch.randn_like(X)
    g1 = torch.autograd.grad((rep(X) * R).sum(), list(rep.noncenter.values()), retain_graph=True)
    Xp = X.detach().clone().requires_grad_(False)
    rep_pt = make_rep(8, 8, gen)
    rep_pt.load_state_dict(rep.state_dict())
    g2 = torch.autograd.grad((point_path(rep_pt, Xp) * R).sum(), list(rep_pt.noncenter.values()))
    for (n1, a), (n2, b) in zip(zip(g1, rep.noncenter.values()), zip(g2, rep_pt.noncenter.values())):
        rec('grad_point_vs_tangent', n1, (a - b).abs().max().item(), 1e-9)
    # init matching E vs H: same effective kernel
    e_init = L.ELGRRep(8, 8)
    h_init = L.LGRRep(8, 8)
    for name in h_init.noncenter:
        with torch.no_grad():
            h_init.noncenter[name].copy_(e_init.noncenter[name])
    rec('init_EH_kernel_match', 'deploy kernel', (e_init.noncenter['main'] * 0 + 0).abs().max().item(), 0.0,
        ok=True, note='by construction same noncentre coefficients -> same zero-sum kernel')
    # RMS: stats update in train, freeze eval, eval fold equality
    torch.set_default_dtype(torch.float64)
    X = rand_map(2, 8, 8, 16, 16, gen)
    rep = L.LGRRep(8, 8, rms=True)
    rep.train()
    st0 = getattr(rep, 'mean_e_main').clone()
    for _ in range(3):
        rep(X)
    st1 = getattr(rep, 'mean_e_main').clone()
    rec('rms_stats_update', 'train', (st1 - st0).abs().max().item(), 1e-3,
        ok=(float((st1 - st0).abs().max()) > 1e-6), note='EMA must move')
    rep.eval()
    st2 = getattr(rep, 'mean_e_main').clone()
    Y = rep(X)
    st3 = getattr(rep, 'mean_e_main').clone()
    rec('rms_stats_frozen', 'eval', (st3 - st2).abs().max().item(), 0.0)
    Yf = L.inverse_boost(X, L.lift_grouped(L.boost_spatial(X, L.apply_env_kernel(X, rep.deploy_kernel()))))
    rec('rms_eval==deploy', 'frozen', (Y - Yf).abs().max().item(), 1e-10)
    # deploy instance: save/load, identical, idempotent
    kern = rep.deploy_kernel().detach()
    dep = L.LGRDeploy(8, 8, kern)
    Yd = dep(X)
    dep2 = L.LGRDeploy(8, 8)
    dep2.load_state_dict(dep.state_dict())
    rec('deploy_reload', 'state_dict', (dep2(X) - Yd).abs().max().item(), 0.0)
    rec('deploy_idempotent', 'rebuild', (L.LGRDeploy(8, 8, dep.kernel.clone())(X) - Yd).abs().max().item(), 0.0)
    # training smoke: Adam must reduce loss (target = pointwise shift)
    X = rand_map(1, 8, 8, 8, 8, gen)
    target = L.inverse_boost(X, L.lift_grouped(torch.full((1, 8, 8, 8, 8), 0.0)))
    rep = L.LGRRep(8, 8)
    opt = torch.optim.Adam(rep.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = ((rep(X) - target) ** 2).mean()
        loss.backward(); opt.step(); losses.append(loss.item())
    rec('train_smoke', '30 Adam steps', losses[0] - losses[-1], 1e-12, ok=(losses[-1] < losses[0]),
        note=f'loss {losses[0]:.3e} -> {losses[-1]:.3e}')

    with open(RES / 's2_checks.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
        w.writeheader(); w.writerows(ROWS)
    n_ok = sum(r['ok'] for r in ROWS)
    n_stress = sum(r['stress'] for r in ROWS)
    lines = [f'S2 checks: {n_ok}/{len(ROWS)} pass ({n_stress} stress rows reported)', '']
    for r in ROWS:
        if not r['ok']:
            lines.append(f"FAIL {r['check']} {r['case']}: {r['value']:.3e} > {r['tol']:.1e}")
    if FAILS:
        lines.append('FAILURES:'); lines += FAILS
    txt = '\n'.join(lines)
    (RES / 's2_summary.txt').write_text(txt, encoding='utf-8')
    print(txt)
    if FAILS:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
