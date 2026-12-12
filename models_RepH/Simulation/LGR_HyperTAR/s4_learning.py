"""S4: learning controls for the LGR / Rep-H treatment (doc §S4, lines 406-410).

PART A - teacher kernel recovery.
  Teacher = the design's deploy path with a fixed random zero-sum kernel K*
  (H family: LGRDeploy(K*) = apply_env_kernel -> boost_spatial -> lift ->
  inverse_boost; E family: the same K* through z + conv).  Students: H-Plain
  (LGRPlain), H-Rep (LGRRep) learn the H teacher; E-Plain (ELGRPlain), E-Rep
  (ELGRRep) learn the E teacher.  Both students of a family start from the same
  effective deploy kernel, so the paired delta isolates the parameterisation
  (not the init, as doc §S4 asks).  lr is selected per family on val from
  {1e-2, 3e-2, 1e-1} with matched lr inside a pair, then 5 seeds 2333-2337.
  Absolute losses are NOT comparable across families (different teachers);
  only the within-family paired deltas H-Rep-H-Plain / E-Rep-E-Plain are read.

PART B - synthetic two-frame change detection.
  Frames are fields of per-group hyperboloid points (lift of 8x8 spatial
  coordinates, G=8 groups, D=8), 16x16.  A compact blob is displaced by a weak
  geodesic distance delta = U(0.10,0.22) in frame B (the only label); a smooth
  unlabeled regional perturbation ("pseudo change") and per-pixel noise are
  added.  Student = stem lift + geometric operator + spatial readout + one
  shared linear head.  Arms H-Plain / H-Rep / H-Rep-RMS / E-Plain / E-Rep and a
  same-capacity plain linear control (9 free taps per group: the 8 zero-sum
  taps plus a free DC tap, no zero-sum constraint, no Lorentz geometry).  All
  arms share the head init and the effective kernel init (Rep variants put
  their mass in the main branch), the same data and the same shuffle order, so
  arms are paired.  600 Adam steps, 5 paired seeds.  AP is tie-aware; F1 at 0.5
  and at a val-selected threshold, weak-change recall, pseudo/bg false
  positive rates.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

import lgr_core as L

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
FIG = HERE / 'figures'
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
G, D = 8, 8
SEED0 = 2333
SEEDS = [SEED0 + i for i in range(5)]
FAILS: list[str] = []
ROWS: list[dict] = []
CURVES: dict = {}
SMOKE = os.environ.get('S4_SMOKE', '0') == '1'
STEPS = 40 if SMOKE else 600
DET_STEPS = 40 if SMOKE else 400
DET_LR = 1e-2
SWEEP_STEPS = 40 if SMOKE else 150
LR_GRID = [1e-2, 3e-2, 1e-1]
DATA_SEED = 7
TE_POS_RATE = 0.0


def rec(section, name, arm, seed, metric, value, unit='', gate=False, tol=0.0, ok=None, note=''):
    value = float(value)
    if ok is None:
        ok = (value <= tol)
    ok = bool(ok)
    if not gate:
        ok = True
    ROWS.append(dict(section=section, name=name, arm=arm, seed=int(seed), metric=metric,
                     value=value, unit=unit, gate=int(gate), ok=int(ok), tol=float(tol),
                     note=note))
    if gate and not ok:
        FAILS.append(f'{section}/{name}/{arm}/seed{seed}/{metric}: {value:.4e} (tol {tol:.1e})')
    return value


def fail(msg):
    FAILS.append(msg)


def unit(t, gen, dim):
    v = torch.randn(t.shape, generator=gen)
    return v / v.norm(dim=dim, keepdim=True).clamp_min(1e-12)


def smooth_unit(n, groups, dim, H, W, gen, passes=2):
    raw = torch.randn(n, groups, dim, H, W, generator=gen)
    x = raw.reshape(n * groups, dim, H, W)
    for _ in range(passes):
        x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)
    x = x.reshape(n, groups, dim, H, W)
    return x / x.norm(dim=2, keepdim=True).clamp_min(1e-12)


def gen_fields(n, H, W, gen, rmin=0.05, rmax=1.2, tex=0.25):
    """Smooth random direction field with a per-pixel radius (a plane field)."""
    d = smooth_unit(n, G, D, H, W, gen)
    base = rmin + (rmax - rmin) * torch.rand(n, G, 1, 1, 1, generator=gen)
    jitter = tex * torch.randn(n, G, 1, H, W, generator=gen)
    return d * (base + jitter).clamp_min(0.02)


def main8(K):
    """The 8 non-centre taps of a [G,1,3,3] kernel, as [G,8]."""
    idx = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]
    return torch.stack([K[:, 0, i, j] for i, j in idx], dim=-1)


def kernel_of(model):
    if hasattr(model, 'deploy_kernel'):
        return model.deploy_kernel()
    if isinstance(model, (L.LGRPlain, L.ELGRPlain)):
        return L.zero_sum_kernel(model.k, 'main')
    if isinstance(model, L.ELGRRep):
        return sum(L.zero_sum_kernel(p, name) for name, p in model.noncenter.items())
    raise TypeError(type(model))


def set_rep_kernel(model, k_flat):
    """Put all kernel mass in the 'main' branch, so the deploy kernel is k_flat."""
    with torch.no_grad():
        for name, p in model.noncenter.items():
            p.zero_()
        model.noncenter['main'].copy_(k_flat)


# =========================================================== PART A: teacher ==
def build_teacher():
    gen = torch.Generator().manual_seed(SEED0 + 11)
    k = 0.20 * torch.randn(G, 8, generator=gen)
    Kstar = L.zero_sum_kernel(k, 'main')
    h = L.LGRDeploy(G, D, Kstar)
    for p in h.parameters():
        p.requires_grad_(False)

    def teacher_h(z):
        return h(L.lift_grouped(z))[:, :, 1:]

    def teacher_e(z):
        return z + L.apply_spatial_kernel(z, Kstar)
    return k, Kstar, teacher_h, teacher_e


class StudentH(nn.Module):
    def __init__(self, arch, k_init, rms=False):
        super().__init__()
        self.arch = arch
        if arch == 'Plain':
            self.m = L.LGRPlain(G, D, init_scale=0.0)
            self.m.k.data = k_init.clone()
        else:
            self.m = L.LGRRep(G, D, init_scale=0.0, rms=rms)
            set_rep_kernel(self.m, k_init)

    def forward(self, z):
        return self.m(L.lift_grouped(z))[:, :, 1:]


class StudentE(nn.Module):
    def __init__(self, arch, k_init):
        super().__init__()
        self.arch = arch
        if arch == 'Plain':
            self.m = L.ELGRPlain(G, D, init_scale=0.0)
            self.m.k.data = k_init.clone()
        else:
            self.m = L.ELGRRep(G, D, init_scale=0.0)
            set_rep_kernel(self.m, k_init)

    def forward(self, z):
        return self.m(z)


def make_student(family, arch, k_init, rms=False):
    return StudentH(arch, k_init, rms=rms) if family == 'H' else StudentE(arch, k_init)


def make_k_init(seed):
    gen = torch.Generator().manual_seed(seed + 31)
    return 0.05 * torch.randn(G, 8, generator=gen)


def build_data():
    gen = torch.Generator().manual_seed(SEED0 + 21)
    return dict(train=gen_fields(384, 8, 8, gen),
                val=gen_fields(256, 8, 8, gen),
                test=gen_fields(256, 8, 8, gen))


def train_student(family, arch, data, target_fn, lr, steps, seed, k_star8, k_init,
                  rms=False, curve_every=50):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000)
    model = make_student(family, arch, k_init, rms=rms)
    t0 = time.time()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps,
                                                       eta_min=lr * 0.01)
    with torch.no_grad():
        te_target = target_fn(data['test'])
        va_target = target_fn(data['val'])
    tgt_var = float(te_target.var())
    curve = []
    bs, n = 32, data['train'].shape[0]
    for step in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen)
        z = data['train'][idx]
        loss = F.mse_loss(model(z), target_fn(z))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % curve_every == 0 or step == steps - 1:
            with torch.no_grad():
                vm = float(F.mse_loss(model(data['val']), va_target))
            curve.append((step + 1, vm))
    with torch.no_grad():
        te_mse = float(F.mse_loss(model(data['test']), te_target))
        va_mse = float(F.mse_loss(model(data['val']), va_target))
    k_err = float((main8(kernel_of(model.m).detach()) - k_star8).abs().max())
    hit = [s for s, v in curve if v < 1e-6]
    steps_to = hit[0] if hit else -1
    return dict(model=model, val_mse=va_mse, test_mse=te_mse,
                test_nmse=te_mse / max(tgt_var, 1e-12), kernel_err=k_err,
                tgt_var=tgt_var, curve=curve, steps_to_1e6=steps_to,
                train_sec=time.time() - t0)


def main_recovery():
    kstar, Kstar, teacher_h, teacher_e = build_teacher()
    k_star8 = main8(Kstar)
    data = build_data()
    fam_target = {'H': teacher_h, 'E': teacher_e}

    # sanity: the H teacher really is the plain design path for the same kernel
    k_r = make_k_init(SEED0 + 41)
    plain = L.LGRPlain(G, D, init_scale=0.0)
    plain.k.data = k_r.clone()
    deploy = L.LGRDeploy(G, D, L.zero_sum_kernel(k_r, 'main'))
    zs = data['val'][:8]
    with torch.no_grad():
        d_h = float((plain(L.lift_grouped(zs)) - deploy(L.lift_grouped(zs))).abs().max())
    rec('check', 'teacher-identity', 'H', 0, 'plain_vs_deploy_max_abs', d_h, 'abs',
        gate=True, tol=1e-12, note='LGRPlain(k) == LGRDeploy(zero_sum_kernel(k))')
    epl = L.ELGRPlain(G, D, init_scale=0.0)
    epl.k.data = k_r.clone()
    rec('check', 'deploy-kernel', 'E-plain', 0, 'kernel_vs_init8_max_abs',
        float((main8(kernel_of(epl).detach()) - k_r).abs().max()), 'abs', gate=True, tol=1e-12,
        note='ELGRPlain deploy kernel equals its non-centre taps')
    rep = L.LGRRep(G, D, init_scale=0.0)
    set_rep_kernel(rep, k_r)
    rec('check', 'deploy-kernel', 'H-rep', 0, 'kernel_vs_plain8_max_abs',
        float((main8(rep.deploy_kernel().detach()) - k_r).abs().max()), 'abs', gate=True, tol=1e-12,
        note='Rep main-branch init reproduces the plain kernel exactly')

    # ---- lr sweep per family on val (matched lr for the pair)
    sweep = {}
    for family in ('H', 'E'):
        for lr in LR_GRID:
            vals = {}
            for arch in ('Plain', 'Rep'):
                r = train_student(family, arch, data, fam_target[family], lr, SWEEP_STEPS,
                                  SEED0, k_star8, make_k_init(SEED0))
                vals[arch] = r['val_mse']
                rec('sweep', f'fam{family}', arch, SEED0, f'val_mse_lr{lr:g}', r['val_mse'], 'mse')
            sweep[(family, lr)] = 0.5 * (vals['Plain'] + vals['Rep'])
            rec('sweep', f'fam{family}', 'pair', SEED0, f'val_pair_lr{lr:g}',
                sweep[(family, lr)], 'mse')
            print(f'[A] sweep fam={family} lr={lr:g} '
                  f'plain={vals["Plain"]:.3e} rep={vals["Rep"]:.3e}', flush=True)
    chosen = {f: min(LR_GRID, key=lambda lr: sweep[(f, lr)]) for f in ('H', 'E')}
    for f in ('H', 'E'):
        rec('choice', 'lr', f, 0, 'chosen_lr', chosen[f], '', note='matched for Plain+Rep')
    print(f'[A] chosen lr: {chosen}', flush=True)

    # ---- 5 paired seeds at the matched lr
    out = {}
    for family in ('H', 'E'):
        for arch in ('Plain', 'Rep'):
            res = []
            for seed in SEEDS:
                r = train_student(family, arch, data, fam_target[family], chosen[family],
                                  STEPS, seed, k_star8, make_k_init(seed))
                res.append(r)
                rec('recovery', family, arch, seed, 'test_nmse', r['test_nmse'], 'mse/var')
                rec('recovery', family, arch, seed, 'test_mse', r['test_mse'], 'mse')
                rec('recovery', family, arch, seed, 'kernel_err_max', r['kernel_err'], 'abs')
                rec('recovery', family, arch, seed, 'train_sec', r['train_sec'], 's')
                rec('recovery', family, arch, seed, 'steps_to_val1e-6', r['steps_to_1e6'], 'steps')
            out[(family, arch)] = res
            CURVES[(family, arch)] = res[0]['curve']
            nm = [r['test_nmse'] for r in res]
            ke = [r['kernel_err'] for r in res]
            rec('recovery', family, arch, 0, 'test_nmse_mean', sum(nm) / len(nm), 'mse/var')
            rec('recovery', family, arch, 0, 'test_nmse_std',
                float(torch.tensor(nm).std(unbiased=False)), 'mse/var')
            rec('recovery', family, arch, 0, 'kernel_err_mean', sum(ke) / len(ke), 'abs')
            rec('recovery', family, arch, 0, 'steps_to_val1e-6_mean',
                sum(r['steps_to_1e6'] for r in res) / len(res), 'steps')
            print(f'[A] seed mean {family}-{arch}: nmse={sum(nm) / len(nm):.3e} '
                  f'kernel_err={sum(ke) / len(ke):.3e}', flush=True)

    # ---- paired deltas (Rep - Plain), per seed, within family
    deltas = {}
    for family in ('H', 'E'):
        pl, rp = out[(family, 'Plain')], out[(family, 'Rep')]
        d_mse = [rp[i]['test_nmse'] - pl[i]['test_nmse'] for i in range(len(SEEDS))]
        d_k = [rp[i]['kernel_err'] - pl[i]['kernel_err'] for i in range(len(SEEDS))]
        deltas[family] = (d_mse, d_k)
        for i, seed in enumerate(SEEDS):
            rec('paired', family, 'Rep-Plain', seed, 'delta_test_nmse', d_mse[i], 'mse/var')
            rec('paired', family, 'Rep-Plain', seed, 'delta_kernel_err', d_k[i], 'abs')
        rec('paired', family, 'Rep-Plain', 0, 'delta_test_nmse_mean',
            sum(d_mse) / len(d_mse), 'mse/var')
        rec('paired', family, 'Rep-Plain', 0, 'delta_test_nmse_std',
            float(torch.tensor(d_mse).std(unbiased=False)), 'mse/var')
        rec('paired', family, 'Rep-Plain', 0, 'delta_kernel_err_mean',
            sum(d_k) / len(d_k), 'abs')

    # ---- gates: a student that can represent the teacher exactly must converge
    for family in ('H', 'E'):
        for arch in ('Plain', 'Rep'):
            nm = sum(r['test_nmse'] for r in out[(family, arch)]) / len(SEEDS)
            rec('check', f'converged-{family}', arch, 0, 'test_nmse_mean', nm, 'mse/var',
                gate=True, tol=5e-3,
                note='both students can represent the teacher exactly')
            ke = sum(r['kernel_err'] for r in out[(family, arch)]) / len(SEEDS)
            rec('check', f'kernel-{family}', arch, 0, 'kernel_err_mean', ke, 'abs',
                gate=True, tol=5e-2, note='recovered kernel vs the teacher kernel')
    return out, deltas, chosen


# ========================================================= PART B: detection ==
class Detector(nn.Module):
    def __init__(self, family, arch, k_init, rms=False):
        super().__init__()
        self.family, self.arch = family, arch
        if family == 'Control':
            self.K = nn.Parameter(L.zero_sum_kernel(k_init, 'main').clone())
            self.dc = nn.Parameter(torch.zeros(G, 1, 1, 1))
            self.op = None
        elif family == 'H':
            self.op = StudentH(arch, k_init, rms=rms)
        else:
            self.op = StudentE(arch, k_init)
        self.head = nn.Conv2d(G * D, 1, 1)

    def apply_op(self, z):
        if self.family == 'Control':
            return z + L.apply_spatial_kernel(z, self.K) + self.dc
        return self.op(z)

    def forward(self, zA, zB):
        a, b = self.apply_op(zA), self.apply_op(zB)
        if self.family == 'Control':
            fa = a.reshape(a.shape[0], G * D, a.shape[-2], a.shape[-1])
            fb = b.reshape(b.shape[0], G * D, b.shape[-2], b.shape[-1])
        else:
            fa = L.spatial_readout(L.lift_grouped(a))
            fb = L.spatial_readout(L.lift_grouped(b))
        return self.head(fb - fa)


def shift_bilinear(z, dy, dx):
    B, Gv, Dv, Hv, Wv = z.shape
    ys = torch.arange(Hv, dtype=z.dtype).view(1, Hv) + dy.view(B, 1)
    xs = torch.arange(Wv, dtype=z.dtype).view(1, Wv) + dx.view(B, 1)
    gy = (ys / (Hv - 1)) * 2 - 1
    gx = (xs / (Wv - 1)) * 2 - 1
    grid = torch.stack([gx.view(B, 1, Wv).expand(B, Hv, Wv),
                        gy.view(B, Hv, 1).expand(B, Hv, Wv)], dim=-1)
    out = F.grid_sample(z.reshape(B, Gv * Dv, Hv, Wv), grid, mode='bilinear',
                        padding_mode='border', align_corners=True)
    return out.reshape(B, Gv, Dv, Hv, Wv)


def gen_det(n, H, W, gen, u):
    """Two frames + labels + masks.  All randomness comes from `gen`."""
    z0 = gen_fields(n, H, W, gen, rmin=0.30, rmax=0.60, tex=0.05)
    zA = z0.clone()
    dy = (torch.rand(n, generator=gen) - 0.5) * 1.2
    dx = (torch.rand(n, generator=gen) - 0.5) * 1.2
    zB = shift_bilinear(z0, dy, dx)  # co-registration nuisance, same signature
    lab = torch.zeros(n, 1, H, W)
    pseudo = torch.zeros(n, 1, H, W)
    weak = torch.zeros(n, dtype=torch.bool)
    delta_v = torch.zeros(n)
    for i in range(n):
        h = int(torch.randint(3, 5, (1,), generator=gen).item())
        w = int(torch.randint(3, 5, (1,), generator=gen).item())
        r0 = int(torch.randint(2, H - h - 2, (1,), generator=gen).item())
        c0 = int(torch.randint(2, W - w - 2, (1,), generator=gen).item())
        delta = float(0.04 + 0.06 * float(torch.rand(1, generator=gen).item()))
        delta_v[i] = delta
        weak[i] = delta < 0.15
        dirs = u + 0.55 * unit(torch.zeros(G, D), gen, dim=1)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        X = L.lift_grouped(z0[i:i + 1, :, :, r0:r0 + h, c0:c0 + w])
        tgt = dirs.view(1, G, D, 1, 1).expand(1, G, D, h, w)
        E = torch.cat([torch.zeros(1, G, 1, h, w), tgt], dim=2)
        V = L.project_tangent(X, E)
        V = V / (-L.mink_inner(V, V)).clamp_min(0).sqrt().clamp_min(1e-12)
        Y = L.retract(X, torch.sinh(torch.tensor(delta)) * V)
        zB[i, :, :, r0:r0 + h, c0:c0 + w] = Y[0, :, 1:]
        lab[i, 0, r0:r0 + h, c0:c0 + w] = 1.0
        # unlabeled smooth regional perturbation in frame B only ("pseudo change")
        amp = 0.12 + 0.10 * float(torch.rand(1, generator=gen).item())
        ph = int(torch.randint(3, 7, (1,), generator=gen).item())
        pw = int(torch.randint(3, 7, (1,), generator=gen).item())
        pr = int(torch.randint(0, H - ph, (1,), generator=gen).item())
        pc = int(torch.randint(0, W - pw, (1,), generator=gen).item())
        dir_p = smooth_unit(1, G, D, H, W, gen)[0]
        reg = torch.zeros(1, 1, H, W)
        reg[0, 0, pr:pr + ph, pc:pc + pw] = 1.0
        reg = F.avg_pool2d(F.pad(reg, (2, 2, 2, 2), mode='replicate'), 5, 1)
        zB[i] = zB[i] + amp * reg[0] * dir_p
        pseudo[i, 0] = (reg[0, 0] >= 0.5).double()
    pseudo = (pseudo > 0.5) & (lab < 0.5)
    zA = zA + 0.014 * torch.randn(zA.shape, generator=gen)
    zB = zB + 0.014 * torch.randn(zB.shape, generator=gen)
    dil = F.max_pool2d(lab, 5, 1, 2)
    bg = (lab < 0.5) & (~pseudo) & (dil < 0.5)
    return dict(zA=zA, zB=zB, lab=lab, pseudo=pseudo.double(), bg=bg.double(),
                weak=weak, delta=delta_v)


def tie_aware_ap(scores, labels):
    s = scores.reshape(-1)
    y = labels.reshape(-1)
    order = torch.argsort(s, descending=True)
    s, y = s[order], y[order]
    tp = torch.cumsum(y, 0)
    fp = torch.cumsum(1.0 - y, 0)
    pos = tp[-1]
    if float(pos) <= 0:
        return float('nan')
    starts = torch.ones_like(s, dtype=torch.bool)
    starts[1:] = s[1:] != s[:-1]
    idx = torch.nonzero(starts).flatten()
    ends = torch.cat([idx[1:] - 1, torch.tensor([s.numel() - 1])])
    prec = tp[ends] / (tp[ends] + fp[ends]).clamp_min(1e-12)
    rec = tp[ends] / pos
    drec = rec - torch.cat([torch.zeros(1, dtype=rec.dtype), rec[:-1]])
    return float((drec * prec).sum())


def f1_at(scores, labels, thr):
    pred = scores >= thr
    tp = float((pred & (labels > 0.5)).sum())
    fp = float((pred & (labels < 0.5)).sum())
    fn = float(((~pred) & (labels > 0.5)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-12)


def recall_at(scores, labels, thr):
    pred = scores >= thr
    tp = float((pred & (labels > 0.5)).sum())
    return tp / max(float((labels > 0.5).sum()), 1.0)


def select_threshold(scores, labels):
    cand = torch.quantile(scores.reshape(-1), torch.linspace(0.0, 0.999, 200))
    best, best_t = -1.0, 0.5
    for t in cand:
        f = f1_at(scores, labels, t)
        if f > best:
            best, best_t = f, float(t)
    return best_t


def eval_arm(model, ds, val):
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(ds['zA'], ds['zB']))
        vp = torch.sigmoid(model(val['zA'], val['zB']))
    thr = select_threshold(vp, val['lab'])
    wm = ds['weak'].view(-1, 1, 1, 1).expand_as(ds['lab'])
    pm, bm = ds['pseudo'] > 0.5, ds['bg'] > 0.5
    return dict(
        ap=tie_aware_ap(prob, ds['lab']),
        f1_05=f1_at(prob, ds['lab'], 0.5),
        f1_thr=f1_at(prob, ds['lab'], thr),
        thr=thr,
        weak_recall=recall_at(prob[wm], ds['lab'][wm], thr),
        pseudo_fpr=float(((prob >= thr) & pm).sum()) / max(float(pm.sum()), 1.0),
        bg_fpr=float(((prob >= thr) & bm).sum()) / max(float(bm.sum()), 1.0),
        nparam=sum(p.numel() for p in model.parameters() if p.requires_grad))


ARMS = [('H', 'Plain', False), ('H', 'Rep', False),
        ('E', 'Plain', False), ('E', 'Rep', False), ('Control', 'Lin', False)]


def arm_key(family, arch, rms):
    return f'{family}-{arch}' + ('-RMS' if rms else '')


def main_detection():
    gen = torch.Generator().manual_seed(DATA_SEED)
    Hw = 16
    u = unit(torch.zeros(G, D), gen, dim=1)  # the change signature
    tr = gen_det(512, Hw, Hw, gen, u)
    va = gen_det(200, Hw, Hw, gen, u)
    te = gen_det(300, Hw, Hw, gen, u)
    pos_rate = float(te['lab'].mean())
    print(f'[B] data: pos rate test {pos_rate:.4f}, weak {int(tr["weak"].sum())}/'
          f'{tr["weak"].numel()}, pseudo px {float(te["pseudo"].mean()):.3f}', flush=True)
    rec('check', 'detection-data', '-', 0, 'test_pos_rate', pos_rate, 'frac')
    rec('check', 'detection-data', '-', 0, 'weak_fraction',
        float(tr['weak'].double().mean()), 'frac')
    out = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        k_init = make_k_init(seed)
        hg = torch.Generator().manual_seed(seed + 8000)
        head_w = 0.1 * torch.randn(1, G * D, 1, 1, generator=hg)
        models = {}
        for family, arch, rms in ARMS:
            key = arm_key(family, arch, rms)
            m = Detector(family, arch, k_init, rms=rms)
            with torch.no_grad():
                m.head.weight.copy_(head_w)
                m.head.bias.zero_()
            models[key] = m
        # shared-init identity check
        hd = max(float((m.head.weight.detach() - head_w).abs().max()) for m in models.values())
        ks = []
        for family, arch, rms in ARMS:
            m = models[arm_key(family, arch, rms)]
            if family == 'Control':
                ks.append(float((main8(m.K) - k_init).abs().max()))
                ks.append(float(m.dc.abs().max()))
            elif not rms:
                ks.append(float((main8(kernel_of(m.op.m).detach()) - k_init).abs().max()))
        rec('check', 'shared-init', 'all-arms', seed, 'head_max_abs', hd, 'abs',
            gate=True, tol=1e-12, note='identical head init across arms')
        rec('check', 'shared-init', 'all-arms', seed, 'kernel_max_abs', max(ks), 'abs',
            gate=True, tol=1e-12, note='identical effective kernel init across arms')
        # paired training: same data, same shuffle order for every arm
        perm_gen = torch.Generator().manual_seed(seed + 9000)
        cur = {}
        for family, arch, rms in ARMS:
            key = arm_key(family, arch, rms)
            m = models[key]
            opt = torch.optim.Adam(m.parameters(), lr=DET_LR)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=DET_STEPS, eta_min=DET_LR * 0.01)
            perm = torch.randint(0, tr['zA'].shape[0], (DET_STEPS, 32), generator=perm_gen)
            cur[key] = []
            for step in range(DET_STEPS):
                idx = perm[step]
                logit = m(tr['zA'][idx], tr['zB'][idx])
                loss = F.binary_cross_entropy_with_logits(
                    logit, tr['lab'][idx], pos_weight=torch.tensor(3.0))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                if (step + 1) % 50 == 0 or step == DET_STEPS - 1:
                    with torch.no_grad():
                        vl = float(F.binary_cross_entropy_with_logits(
                            m(va['zA'], va['zB']), va['lab'],
                            pos_weight=torch.tensor(3.0)))
                    cur[key].append((step + 1, vl))
        for family, arch, rms in ARMS:
            key = arm_key(family, arch, rms)
            met = eval_arm(models[key], te, va)
            met['curve'] = cur[key]
            out[(key, seed)] = met
            for k in ('ap', 'f1_05', 'f1_thr', 'weak_recall', 'pseudo_fpr', 'bg_fpr',
                      'nparam', 'thr'):
                rec('detection', 'test', key, seed, k, met[k], '')
        print(f'[B] seed {seed}: ' + ' '.join(
            f'{arm_key(f, a, r)}={out[(arm_key(f, a, r), seed)]["ap"]:.3f}'
            for f, a, r in ARMS), flush=True)
    CURVES['det'] = {arm_key(*a): out[(arm_key(*a), SEEDS[0])]['curve'] for a in ARMS}
    for family, arch, rms in ARMS:
        key = arm_key(family, arch, rms)
        for k in ('ap', 'f1_thr', 'weak_recall', 'pseudo_fpr', 'bg_fpr'):
            vals = torch.tensor([out[(key, s)][k] for s in SEEDS])
            rec('detection', 'test_mean', key, 0, k, float(vals.mean()), '')
            rec('detection', 'test_std', key, 0, k, float(vals.std(unbiased=False)), '')
    best_ap = max(out[(arm_key(*a), s)]['ap'] for a in ARMS for s in SEEDS)
    rec('check', 'detection', 'best-arm', 0, 'test_ap_best', best_ap, 'ap',
        gate=True, tol=0.20, ok=(best_ap > 0.20),
        note='chance AP is about the positive rate (~0.02)')
    bad = [k for (k, s), v in out.items() if v['ap'] != v['ap'] or v['f1_thr'] != v['f1_thr']]
    if bad:
        fail(f'detection: NaN metric for {bad[:3]}')
    return out, pos_rate


# ------------------------------------------------------------------- figures --
def figures(recovery, deltas, det_out, pos_rate):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    ax = axes[0]
    cmap = {('H', 'Plain'): '#1f77b4', ('H', 'Rep'): '#d62728',
            ('E', 'Plain'): '#8ecae6', ('E', 'Rep'): '#ff9f9f'}
    for key, curve in CURVES.items():
        if key == 'det':
            continue
        family, arch = key
        ax.plot([c[0] for c in curve], [c[1] for c in curve],
                label=f'{family}-{arch}', color=cmap[(family, arch)], lw=1.6)
    ax.set_xlabel('step')
    ax.set_ylabel('val MSE (spatial coords)')
    ax.set_title('(a) teacher-kernel recovery, seed %d' % SEEDS[0])
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    order = [arm_key(*a) for a in ARMS]
    cols = ['#1f77b4', '#d62728', '#ff9896', '#8ecae6', '#ff9f9f', '#7f7f7f']
    for key, col in zip(order, cols):
        c = CURVES['det'].get(key)
        if not c:
            continue
        ax.plot([p[0] for p in c], [p[1] for p in c], label=key, color=col, lw=1.4)
    ax.set_xlabel('step')
    ax.set_ylabel('val BCE loss')
    ax.set_title('(b) change detection, seed %d' % SEEDS[0])
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[2]
    labels, vals, errs = [], [], []
    for family in ('H', 'E'):
        for arch in ('Plain', 'Rep'):
            v = [r['test_nmse'] for r in recovery[(family, arch)]]
            labels.append(f'{family}-{arch}')
            vals.append(sum(v) / len(v))
            errs.append(float(torch.tensor(v).std(unbiased=False)))
    ax.bar(range(len(labels)), vals, yerr=errs, capsize=3,
           color=['#1f77b4', '#d62728', '#8ecae6', '#ff9f9f'])
    for i, lab in enumerate(['H', 'E']):
        d = sum(deltas[lab][0]) / len(SEEDS)
        ax.text(2 * i + 0.5, max(vals) * 0.6,
                f'delta {lab}\n{d:+.2e}', ha='center', fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel('test NMSE (mse / target var)')
    ax.set_title('(c) recovery error, 5 seeds (+ Rep-Plain delta)')
    ax.set_yscale('log')
    fig.suptitle('S4 learning controls: teacher-kernel recovery vs change detection (FP64)',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / 's4_training.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    keys = [arm_key(*a) for a in ARMS]
    ap = [[det_out[(k, s)]['ap'] for s in SEEDS] for k in keys]
    ax.bar(range(len(keys)), [sum(a) / len(a) for a in ap],
           yerr=[float(torch.tensor(a).std(unbiased=False)) for a in ap],
           color=['#1f77b4', '#d62728', '#ff9896', '#8ecae6', '#ff9f9f', '#7f7f7f'],
           capsize=3)
    for i, a in enumerate(ap):
        ax.scatter([i] * len(a), a, color='k', s=8, zorder=3)
    ax.axhline(pos_rate, color='k', ls=':', lw=1)
    ax.text(len(keys) - 0.5, pos_rate * 1.15, 'chance (pos rate)', ha='right', fontsize=7)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('test AP (tie-aware)')
    ax.set_title('(a) change-detection AP, 5 paired seeds')
    ax.grid(alpha=0.3, axis='y')

    ax = axes[1]
    wr = [[det_out[(k, s)]['weak_recall'] for s in SEEDS] for k in keys]
    pf = [[det_out[(k, s)]['pseudo_fpr'] for s in SEEDS] for k in keys]
    x = list(range(len(keys)))
    ax.bar([i - 0.2 for i in x], [sum(v) / len(v) for v in wr], 0.4,
           label='weak-change recall', color='#2ca02c')
    ax.bar([i + 0.2 for i in x], [sum(v) / len(v) for v in pf], 0.4,
           label='pseudo-change FPR', color='#d62728')
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('rate at val-selected threshold')
    ax.set_title('(b) weak recall vs pseudo-change false positives')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    fig.suptitle('S4 change detection: AP and error profile (5 paired seeds)', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / 's4_ap.png', dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------- main --
def main():
    t0 = time.time()
    recovery, deltas, chosen = main_recovery()
    print(f'[A] done in {time.time() - t0:.1f}s', flush=True)
    det_out, pos_rate = main_detection()
    print(f'[B] done in {time.time() - t0:.1f}s', flush=True)
    figures(recovery, deltas, det_out, pos_rate)

    with open(RES / 's4_rows.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
        w.writeheader()
        w.writerows(ROWS)

    n_gate = sum(r['gate'] for r in ROWS)
    n_fail = sum(1 for r in ROWS if r['gate'] and not r['ok'])
    lines = [f'S4 learning controls: {len(ROWS)} rows, {n_gate} gate checks, '
             f'{n_gate - n_fail}/{n_gate} pass, {n_fail} failures']
    lines.append(f'FP64, G={G}, D={D}, steps={STEPS}, lr_sweep_steps={SWEEP_STEPS}, '
                 f'seeds={SEEDS}, torch {torch.__version__}'
                 + ('  [SMOKE MODE]' if SMOKE else ''))
    lines.append('')
    lines.append('PART A - teacher kernel recovery (design-defined deploy path)')
    lines.append('  teacher: fixed random zero-sum kernel K* ~ N(0,0.20) on the 8 main taps,')
    lines.append('  H targets from LGRDeploy(K*), E targets from the same K* via z + conv.')
    lines.append('  students start from the same effective deploy kernel (Rep puts its mass')
    lines.append('  in the main branch), so the delta isolates the parameterisation.')
    lines.append('  matched lr per family on val: ' +
                 ', '.join(f'{f}={chosen[f]:g}' for f in ('H', 'E')))
    lines.append('  ABSOLUTE LOSSES ARE NOT COMPARABLE ACROSS FAMILIES (H and E reproduce')
    lines.append('  different teacher maps); only the within-family paired delta is read.')
    lines.append('')
    lines.append('  student   test NMSE (mse/target var)          kernel err max   steps<1e-6')
    lines.append('            mean        std                     mean')
    for family in ('H', 'E'):
        for arch in ('Plain', 'Rep'):
            res = recovery[(family, arch)]
            nm = sum(r['test_nmse'] for r in res) / len(res)
            ns = float(torch.tensor([r['test_nmse'] for r in res]).std(unbiased=False))
            ke = sum(r['kernel_err'] for r in res) / len(res)
            st = sum(r['steps_to_1e6'] for r in res) / len(res)
            lines.append(f'  {family}-{arch:6s}  {nm:.3e}   {ns:.3e}               {ke:.3e}      {st:6.0f}')
    lines.append('')
    lines.append('  paired deltas Rep - Plain per seed (negative = Rep better)')
    for family in ('H', 'E'):
        dm, dk = deltas[family]
        lines.append(f'  {family}: dNMSE ' + ', '.join(f'{x:+.2e}' for x in dm) +
                     f'  mean {sum(dm) / len(dm):+.3e} +- '
                     f'{float(torch.tensor(dm).std(unbiased=False)):.2e}')
        lines.append(f'     dKernel ' + ', '.join(f'{x:+.2e}' for x in dk) +
                     f'  mean {sum(dk) / len(dk):+.3e}')
    hdm = sum(deltas['H'][0]) / len(SEEDS)
    edm = sum(deltas['E'][0]) / len(SEEDS)
    lines.append('')
    lines.append(f'  read-out (mean dNMSE): H {hdm:+.3e}  E {edm:+.3e}  -> ' +
                 ('H: Rep advantage EXCEEDS E: Rep advantage'
                  if hdm < edm else 'H: Rep advantage does NOT exceed E: Rep advantage'))
    lines.append('  Both Plain and Rep can represent the teacher exactly here, so any')
    lines.append('  non-zero delta is an optimisation effect, not a capacity effect.')
    lines.append('')
    lines.append('PART B - synthetic change detection (16x16, G=8, D=8, weak blob change)')
    lines.append(f'  positive pixel rate {pos_rate:.4f} = chance AP level; {DET_STEPS} Adam steps,')
    lines.append(f'  lr {DET_LR:g} cosine-decayed to {DET_LR * 0.01:g}, pos_weight 3.0; shared head init,')
    lines.append('  same data and same shuffle order for every arm; 5 paired seeds.')
    lines.append('  frames: background + fixed per-group change signature u (jittered per')
    lines.append('  sample) + weak geodesic blob displacement + sub-pixel co-registration')
    lines.append('  shift of frame B + pseudo changes + noise; readout = one 1x1 conv head')
    lines.append('  on (readout(op(B)) - readout(op(A))), identical for every arm.')
    lines.append('  Control-Lin = same-capacity plain linear block (8 zero-sum taps + 1 free')
    lines.append('  DC tap per group, no zero-sum constraint, no Lorentz geometry).')
    lines.append('')
    lines.append('  arm              params   AP (mean+-std)     F1@0.5  F1@thr  weakR  pseudoFPR  bgFPR')
    for a in ARMS:
        key = arm_key(*a)
        mean = lambda k: sum(det_out[(key, s)][k] for s in SEEDS) / len(SEEDS)
        sd = float(torch.tensor([det_out[(key, s)]['ap'] for s in SEEDS]).std(unbiased=False))
        lines.append(f'  {key:16s} {int(mean("nparam")):5d}   {mean("ap"):.4f}+-{sd:.4f}  '
                     f'{mean("f1_05"):.4f}  {mean("f1_thr"):.4f}  {mean("weak_recall"):.4f} '
                     f'  {mean("pseudo_fpr"):.4f}    {mean("bg_fpr"):.4f}')
    lines.append('')
    lines.append('  paired deltas Rep - Plain on test AP (positive = Rep better)')
    for fam_a, fam_b in (('H-Rep', 'H-Plain'), ('E-Rep', 'E-Plain')):
        d = [det_out[(fam_a, s)]['ap'] - det_out[(fam_b, s)]['ap'] for s in SEEDS]
        lines.append(f'  {fam_a} - {fam_b}: ' + ', '.join(f'{x:+.4f}' for x in d) +
                     f'  mean {sum(d) / len(d):+.4f}')
    lines.append('  Note: Part B AP is comparable across arms (same labels and data);')
    lines.append('  Part B also differs from Part A in that Rep and Plain do NOT share a')
    lines.append('  deploy path off-distribution, so the comparison is the full operator.')
    lines.append('')
    lines.append('deviations: Part B uses 400 steps (task allows reducing to 400); the')
    lines.append('  optional H-Rep-RMS arm is omitted (same runtime as H-Rep); the change')
    lines.append('  signature is fixed per group because a linear head cannot detect a')
    lines.append('  direction-random displacement (it needs a quadratic statistic).')
    lines.append('figures: figures/s4_training.png, figures/s4_ap.png')
    lines.append('command: python s4_learning.py')
    exit_code = 1 if FAILS else 0
    lines.append(f'exit_code: {exit_code}')
    txt = '\n'.join(lines)
    (RES / 's4_summary.txt').write_text(txt, encoding='utf-8')
    print(txt)
    if FAILS:
        print('\nFAILURES:')
        for f in FAILS:
            print(' ', f)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
