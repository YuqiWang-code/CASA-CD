"""S3: synthetic mechanism scenes for signed local updates vs positive aggregation.

Doc §S3 (RepH_1.md lines 402-404).  All operators use explicit hand kernels
(no learning).  Scene field convention is lgr_core's [B,G,Q,H,W] / [B,G,D,H,W].

Scenes (32x32, G=8 groups, D=8 dims): constant background, vertical step,
horizontal step, diagonal step, 1px line, 2x2 object, 4x4 object, isolated
noise pixels, plus weak-amplitude variants (weak 2x2 object, weak noise).

Construction modes
  spatial_amp   : foreground = background + A * e_g (fixed spatial amplitude A=1.0)
  geodesic_d    : background/sides separated by exactly d=0.5 geodesic distance
  common_boost  : the geodesic_d scene transformed by one common Lorentz boost
                  (velocity 0.4) applied to both phases (a frame change; it is
                  an isometry, so an exactly geometric operator must be invariant)

Operators
  H-group-pos     : exp_o( sum_i p_i log_o(X_i) ), p_i = softplus(a_i)/sum, positive
                    aggregation over a half window (centre + 4-neighbour, weights
                    1 : 0.125); the old CALE G2 positive-aggregation analogue.
  H-group-pos-G2  : literal G2 analogue that pools the *group* axis at the origin
                    (uniform positive weights), kept as a diagnostic.
  E-signed        : y = x + conv_zerp(x) with 3x3 signed hand kernels.
  H-LGR signed    : LGRDeploy with the same hand kernels, i.e. the deployed path
                    apply_env_kernel -> boost_spatial -> lift -> inverse_boost.

Hand kernels (main 8 = the 8 non-centre positions)
  smooth      main +0.125, centre -1      -> 8-neighbour mean (positive smoothing)
  extrap      main -0.125, centre +1      -> 2x - neighbour mean (negative
                                             extrapolation / unsharp masking)
  h / v       +0.25 on left+right / up+down, centre -0.5   (directional)
  diag        +0.25 on the 4 corners, centre -1            (diagonal)
  smooth-eps  main +0.125, centre -1+0.05  (literal doc reading of a non-zero-sum
                                             centre; the H path ignores the DC
                                             component, the E path does not)

Reported per cell: interior displacement d(Y,X), cross-edge distance ratio,
within-region std of the output, weak-change response, isolated-noise response
and residual contrast.  Gate rows are hard expectations only (constant-region
no-op, boost invariance of the H path, E local limit, noise amplification of
extrapolation, group-pooling damage).  Everything else is report-only; the
known failure mode of pure local extrapolation (noise amplification) is
reported, never hidden.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import lgr_core as L

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
FIG = HERE / 'figures'
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

torch.set_default_dtype(torch.float64)
SEED = 2333
G, D, H, W = 8, 8, 32, 32
FAILS: list[str] = []
ROWS: list[dict] = []
STORE: dict = {}

MODES = ['spatial_amp', 'geodesic_d', 'common_boost']
SCENES = ['constant', 'vstep', 'hstep', 'dstep', 'line', 'obj2', 'obj4', 'noise',
          'weakobj2', 'weaknoise']
KERNEL_NAMES = ['smooth', 'extrap', 'h', 'v', 'diag', 'smooth-eps']
ALL_OPS = ([f'H-{n}' for n in KERNEL_NAMES] + [f'E-{n}' for n in KERNEL_NAMES]
           + ['H-group-pos', 'H-group-pos-G2'])

# isolated noise pixels: a fixed 6x6 lattice, 5 px apart, away from borders
NOISE_PIX = [(r, c) for r in (3, 8, 13, 18, 23, 28) for c in (3, 8, 13, 18, 23, 28)]
# half window: centre + 4 neighbours, relative weights 1 : 0.125
HALF_WINDOW = [(0, 0, 1.0), (0, -1, 0.125), (0, 1, 0.125), (-1, 0, 0.125), (1, 0, 0.125)]


# ---------------------------------------------------------------- reporting --
def rec(section, scene, mode, operator, metric, value, unit='', gate=False,
        tol=0.0, ok=None, note=''):
    value = float(value)
    if ok is None:
        ok = (value <= tol) if gate else True
    ok = bool(ok) and (bool(ok) if gate else True)
    gate = bool(gate)
    if not gate:
        ok = True
    ROWS.append(dict(section=section, scene=scene, mode=mode, operator=operator,
                     metric=metric, value=value, unit=unit, gate=int(gate),
                     ok=int(ok), tol=float(tol), note=note))
    if gate and not ok:
        FAILS.append(f'{mode}/{scene}/{operator}/{metric}: {value:.4e} (tol {tol:.1e}) {note}')


# -------------------------------------------------------------------- utils --
def unit_dirs(n, gen):
    v = torch.randn(n, D, generator=gen)
    return v / v.norm(dim=-1, keepdim=True)


def shift(x, dr, dc):
    """y[..., r, c] = x[..., r+dr, c+dc] with replicate padding."""
    p = max(abs(dr), abs(dc))
    h, w = x.shape[-2], x.shape[-1]
    xr = x.reshape(-1, 1, h, w)
    xp = F.pad(xr, (p, p, p, p), mode='replicate')
    xp = xp.reshape(*x.shape[:-2], h + 2 * p, w + 2 * p)
    return xp[..., p + dr:p + dr + h, p + dc:p + dc + w]


def boost_matrix(v):
    d = v.numel()
    b2 = (v * v).sum()
    assert float(b2) < 1.0
    gamma = 1.0 / torch.sqrt(1.0 - b2)
    Lm = torch.eye(d + 1, dtype=v.dtype)
    Lm[0, 0] = gamma
    Lm[0, 1:] = gamma * v
    Lm[1:, 0] = gamma * v
    if float(b2) > 1e-14:
        Lm[1:, 1:] = Lm[1:, 1:] + (gamma - 1.0) * torch.outer(v, v) / b2
    return Lm


def apply_boost(Lm, X):
    return torch.einsum('ij,bgjhw->bgihw', Lm, X)


def build_kernels():
    ks = {
        'smooth': L.zero_sum_kernel(torch.full((G, 8), 0.125), 'main'),
        'extrap': L.zero_sum_kernel(torch.full((G, 8), -0.125), 'main'),
        'h': L.zero_sum_kernel(torch.full((G, 2), 0.25), 'h'),
        'v': L.zero_sum_kernel(torch.full((G, 2), 0.25), 'v'),
        'diag': L.zero_sum_kernel(torch.full((G, 4), 0.25), 'diag'),
    }
    k = torch.zeros(G, 1, 3, 3)
    for i, j in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        k[:, 0, i, j] = 0.125
    k[:, 0, 1, 1] = -1.0 + 0.05
    ks['smooth-eps'] = k
    return ks


# ---------------------------------------------------------------- operators --
def exp_origin(V):
    """exp_o(V) in spatial coords: cosh(|V|) e0 + sinh(|V|)/|V| * V."""
    r = V.norm(dim=2, keepdim=True)
    scale = torch.where(r > 1e-8, torch.sinh(r) / r.clamp_min(1e-24), torch.ones_like(r))
    return V * scale


def h_group_pos(z):
    """Positive log-space aggregation over the half window (G2 analogue)."""
    X = L.lift_grouped(z)
    lg = L.log_origin_readout(X)
    wsum = sum(w for _, _, w in HALF_WINDOW)
    acc = 0.0
    for dr, dc, w in HALF_WINDOW:
        acc = acc + (w / wsum) * shift(lg, dr, dc)
    return exp_origin(acc)


def h_group_pos_g2(z):
    """Literal old-G2 pool over the group axis at the origin (uniform weights)."""
    X = L.lift_grouped(z)
    lg = L.log_origin_readout(X)
    acc = lg.mean(dim=1, keepdim=True).expand_as(lg)
    return exp_origin(acc)


def make_ops(kernels):
    deploy = {name: L.LGRDeploy(G, D, kernels[name]) for name in kernels}

    def apply(op, z):
        if op == 'H-group-pos':
            return h_group_pos(z)
        if op == 'H-group-pos-G2':
            return h_group_pos_g2(z)
        if op.startswith('H-'):
            Y = deploy[op[2:]](L.lift_grouped(z))
            return Y[:, :, 1:]
        if op.startswith('E-'):
            return z + L.apply_spatial_kernel(z, kernels[op[2:]])
        raise ValueError(op)
    return apply


# ------------------------------------------------------------------- scenes --
def grid():
    rr = torch.arange(H).view(H, 1).expand(H, W)
    cc = torch.arange(W).view(1, W).expand(H, W)
    return rr, cc


def scene_spec(scene):
    """Field construction masks (fld_*) are disjoint and cover the field, so a
    step is crisp at the centre.  Measurement masks (bg/fg) are pulled away from
    the transition band so a measurement never straddles a moving edge."""
    rr, cc = grid()
    interior = (rr >= 2) & (rr <= H - 3) & (cc >= 2) & (cc <= W - 3)
    if scene == 'constant':
        return dict(struct=None, fld_bg=torch.ones(H, W, dtype=torch.bool),
                    fld_fg=None, bg=interior, fg=None, edge=None)
    if scene == 'vstep':
        return dict(struct=None, fld_bg=cc <= 15, fld_fg=cc >= 16,
                    bg=interior & (cc <= 12), fg=interior & (cc >= 19), edge='v')
    if scene == 'hstep':
        return dict(struct=None, fld_bg=rr <= 15, fld_fg=rr >= 16,
                    bg=interior & (rr <= 12), fg=interior & (rr >= 19), edge='h')
    if scene == 'dstep':
        return dict(struct=None, fld_bg=rr + cc <= 31, fld_fg=rr + cc >= 32,
                    bg=interior & (rr + cc <= 26), fg=interior & (rr + cc >= 38), edge='d')
    if scene == 'line':
        struct = (cc == W // 2) & (rr >= 2) & (rr <= H - 3)
        return dict(struct=struct, fld_bg=torch.ones(H, W, dtype=torch.bool),
                    fld_fg=None, bg=interior & (((cc - W // 2).abs() >= 3)),
                    fg=None, edge=None)
    if scene in ('obj2', 'weakobj2', 'obj4'):
        half = 0.5 if scene.endswith('obj2') else 1.5   # 2x2 or 4x4 centred at (15.5,15.5)
        cheb_c = torch.maximum((rr - 15.5).abs(), (cc - 15.5).abs())
        box = cheb_c <= half
        cheb = cheb_c
        return dict(struct=box, fld_bg=torch.ones(H, W, dtype=torch.bool), fld_fg=None,
                    bg=interior & (cheb >= 7), fg=None, edge=None)
    if scene in ('noise', 'weaknoise'):
        noise = torch.zeros(H, W, dtype=torch.bool)
        cheb = torch.full((H, W), 1e9)
        for r, c in NOISE_PIX:
            noise[r, c] = True
            cheb = torch.minimum(cheb, torch.maximum((rr - r).abs(), (cc - c).abs()).float())
        return dict(struct=noise, fld_bg=torch.ones(H, W, dtype=torch.bool), fld_fg=None,
                    bg=interior & (cheb >= 4), fg=None, edge=None)
    raise ValueError(scene)


def make_field(z_bg, z_fg, scene):
    spec = scene_spec(scene)
    z = z_bg.view(1, G, D, 1, 1).expand(1, G, D, H, W).clone()
    if spec['fld_fg'] is not None:
        m = spec['fld_fg']
        z[0][:, :, m] = z_fg[:, :, None].expand(G, D, int(m.sum()))
    if spec['struct'] is not None:
        m = spec['struct']
        z[0][:, :, m] = z_fg[:, :, None].expand(G, D, int(m.sum()))
    return z


# ------------------------------------------------------------------ metrics --
def dmap(z_a, z_b):
    Xa = L.lift_grouped(z_a)
    Xb = L.lift_grouped(z_b)
    return L.squared_distance(Xa, Xb).clamp_min(0).sqrt().mean(dim=1)  # [B,1,H,W]


def mean_d(z_a, z_b, mask):
    if mask is None or int(mask.sum()) == 0:
        return float('nan')
    d = dmap(z_a, z_b)[0, 0]
    return float(d[mask].mean())


def consistency(z, mask):
    if mask is None or int(mask.sum()) == 0:
        return float('nan')
    vals = z[0][:, :, mask]  # [G,D,N]
    return float(vals.std(dim=-1, unbiased=False).mean())


def group_dispersion(z, mask):
    """std across the G groups: 0 means the operator collapsed group identity."""
    if mask is None or int(mask.sum()) == 0:
        return float('nan')
    vals = z[0][:, :, mask]  # [G,D,N]
    return float(vals.std(dim=0, unbiased=False).mean())


def pair_d(z_a, z_b, ra, ca, rb, cb):
    Xa = L.lift_grouped(z_a)
    Xb = L.lift_grouped(z_b)
    # (ra, ca) are flat pairs: gather -> [B,G,Q,N] -> keep as an H=1,W=N field
    A = torch.stack([Xa[0, :, :, r, c] for r, c in zip(ra.tolist(), ca.tolist())], dim=-1)
    B = torch.stack([Xb[0, :, :, r, c] for r, c in zip(rb.tolist(), cb.tolist())], dim=-1)
    A = A.unsqueeze(0).unsqueeze(-2)   # [1,G,Q,1,N]
    B = B.unsqueeze(0).unsqueeze(-2)
    return float(L.squared_distance(A, B).clamp_min(0).sqrt().mean())


def edge_indices(edge):
    if edge == 'v':
        rows = torch.arange(2, H - 2)
        w0 = W // 2
        return rows, torch.full_like(rows, w0 - 1), rows, torch.full_like(rows, w0)
    if edge == 'h':
        cols = torch.arange(2, W - 2)
        h0 = H // 2
        return torch.full_like(cols, h0 - 1), cols, torch.full_like(cols, h0), cols
    if edge == 'd':
        rows = torch.arange(2, H - 3)
        return rows, 31 - rows, rows, 32 - rows
    raise ValueError(edge)


def contrast(z_in, z_out, struct):
    """d(Y_struct, Y_ring) / d(X_struct, X_ring) over the outside 4-neighbourhood."""
    Xi = L.lift_grouped(z_in)
    Xo = L.lift_grouped(z_out)
    num = den = 0.0
    n = 0
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb = shift(struct.float(), dr, dc) > 0.5
        sel = struct & (~nb)
        k = int(sel.sum())
        if k == 0:
            continue
        Yo = shift(Xo, dr, dc)
        Yi = shift(Xi, dr, dc)
        do = L.squared_distance(Xo, Yo).clamp_min(0).sqrt()[0, :, 0][:, sel].mean()
        di = L.squared_distance(Xi, Yi).clamp_min(0).sqrt()[0, :, 0][:, sel].mean()
        num += float(do) * k
        den += float(di) * k
        n += k
    if n == 0 or den <= 0:
        return float('nan'), float('nan'), float('nan')
    return num / n, den / n, (num / n) / (den / n)


def cell_metrics(z_in, z_out, scene):
    spec = scene_spec(scene)
    out = {}
    out['interior_disp'] = mean_d(z_out, z_in, spec['bg'])
    out['consistency_bg'] = consistency(z_out, spec['bg'])
    out['group_dispersion_in'] = group_dispersion(z_in, spec['bg'])
    out['group_dispersion'] = group_dispersion(z_out, spec['bg'])
    if spec['fg'] is not None:
        out['fg_disp'] = mean_d(z_out, z_in, spec['fg'])
        out['consistency_fg'] = consistency(z_out, spec['fg'])
    if spec['edge'] is not None:
        ra, ca, rb, cb = edge_indices(spec['edge'])
        di = pair_d(z_in, z_in, ra, ca, rb, cb)
        do = pair_d(z_out, z_out, ra, ca, rb, cb)
        out['edge_in'] = di
        out['edge_out'] = do
        out['edge_ratio'] = do / di if di > 0 else float('nan')
    if spec['struct'] is not None:
        out['struct_disp'] = mean_d(z_out, z_in, spec['struct'])
        cout, ci, ratio = contrast(z_in, z_out, spec['struct'])
        out['struct_contrast_in'] = ci
        out['struct_contrast'] = cout
        out['contrast_ratio'] = ratio
        out['contrast_gain'] = out['struct_disp'] / ci if ci > 0 else float('nan')
        if scene in ('noise', 'weaknoise'):
            out['noise_disp'] = out['struct_disp']
            out['noise_contrast'] = cout
            out['noise_contrast_ratio'] = ratio
            out['noise_gain'] = out['struct_disp'] / ci if ci > 0 else float('nan')
    return out


# ------------------------------------------------------------------- points --
def build_points(mode, u, v, e, dist_strong=0.5, dist_weak=0.075,
                 amp_strong=1.0, amp_weak=0.15, boost_v=0.4):
    rho = 0.5
    z_bg = rho * u
    if mode == 'spatial_amp':
        return z_bg, z_bg + amp_strong * v, z_bg + amp_weak * v
    Xb = L.lift_grouped(z_bg.view(1, G, D, 1, 1))
    E = torch.cat([torch.zeros(1, G, 1, 1, 1), e.view(1, G, D, 1, 1)], dim=2)
    V = L.project_tangent(Xb, E)
    vn = (-L.mink_inner(V, V)).clamp_min(0).sqrt()
    V = V / vn.clamp_min(1e-12)
    Xs = L.retract(Xb, torch.sinh(torch.tensor(dist_strong)) * V)
    Xw = L.retract(Xb, torch.sinh(torch.tensor(dist_weak)) * V)
    if mode == 'common_boost':
        Lm = boost_matrix(boost_v * unit_dirs(1, torch.Generator().manual_seed(SEED + 77))[0])
        Xb, Xs, Xw = apply_boost(Lm, Xb), apply_boost(Lm, Xs), apply_boost(Lm, Xw)
    return (Xb[:, :, 1:, 0, 0].squeeze(0), Xs[:, :, 1:, 0, 0].squeeze(0),
            Xw[:, :, 1:, 0, 0].squeeze(0))




# ------------------------------------------------------------------- figure --
def make_figure():
    ops = ['H-smooth', 'E-smooth', 'H-extrap', 'E-extrap', 'H-h', 'H-v', 'H-diag',
           'H-group-pos', 'H-group-pos-G2']
    colors = ['#1f77b4', '#8ecae6', '#d62728', '#ff9f9f', '#9467bd', '#9467bd',
              '#9467bd', '#2ca02c', '#808080']
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    ax = axes[0]
    vals = [STORE[('geodesic_d', 'vstep', op)]['edge_ratio'] for op in ops]
    ax.bar(range(len(ops)), vals, color=colors)
    ax.axhline(1.0, color='k', lw=1, ls='--')
    ax.set_xticks(range(len(ops)))
    ax.set_xticklabels(ops, rotation=55, ha='right', fontsize=8)
    ax.set_ylabel('cross-edge distance ratio')
    ax.set_title('(a) vertical step, geodesic d=0.5: <1 blur, >1 sharpen')

    ax = axes[1]
    kinds = ['line', 'obj2', 'obj4', 'weaknoise']
    labels = ['1px line', '2x2 obj', '4x4 obj', 'isolated noise']
    sel_ops = ['H-smooth', 'H-extrap', 'H-diag', 'H-group-pos', 'H-group-pos-G2']
    sel_colors = ['#1f77b4', '#d62728', '#9467bd', '#2ca02c', '#808080']
    width = 0.16
    for j, (op, col) in enumerate(zip(sel_ops, sel_colors)):
        vals = [STORE[('geodesic_d', k, op)]['contrast_ratio'] for k in kinds]
        ax.bar([i + (j - 2) * width for i in range(len(kinds))], vals, width,
               label=op, color=col)
    ax.axhline(1.0, color='k', lw=1, ls='--')
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('residual contrast ratio')
    ax.set_title('(b) structure vs noise retention')
    ax.legend(fontsize=7, ncol=2)

    ax = axes[2]
    scenes = [('vstep', 'edge_ratio', 'vstep'), ('obj4', 'struct_contrast', 'obj4'),
              ('weaknoise', 'noise_contrast', 'weaknoise')]
    fops = ['H-smooth', 'H-extrap', 'E-smooth', 'E-extrap', 'H-group-pos', 'H-group-pos-G2']
    fcolors = ['#1f77b4', '#d62728', '#8ecae6', '#ff9f9f', '#2ca02c', '#808080']
    width = 0.14
    for j, (op, col) in enumerate(zip(fops, fcolors)):
        rel = []
        for scene, key, _ in scenes:
            a = STORE[('geodesic_d', scene, op)][key]
            b = STORE[('common_boost', scene, op)][key]
            rel.append(abs(b - a) / abs(a) if abs(a) > 1e-14 else 1e-16)
        ax.bar([i + (j - 2.5) * width for i in range(len(scenes))], rel, width,
               label=op, color=col)
    ax.set_yscale('log')
    ax.set_xticks(range(len(scenes)))
    ax.set_xticklabels([sc for _, _, sc in scenes])
    ax.set_ylabel('relative deviation under a common boost')
    ax.set_title('(c) frame (boost) invariance: H exact, others not')
    ax.legend(fontsize=7, ncol=2)
    ax.axhline(1e-12, color='k', lw=1, ls=':')

    fig.suptitle('S3 mechanism scenes: signed local updates vs positive aggregation '
                 '(FP64, G=8, D=8, 32x32)', fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / 's3_responses.png', dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------- main --
def main():
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(SEED)
    u, v, e = unit_dirs(G, gen), unit_dirs(G, gen), unit_dirs(G, gen)
    kernels = build_kernels()
    apply = make_ops(kernels)
    point_store = {}

    for mode in MODES:
        z_bg, z_fg, z_fgw = build_points(mode, u, v, e)
        point_store[mode] = (z_bg, z_fg, z_fgw)
        Xb = L.lift_grouped(z_bg.view(1, G, D, 1, 1))
        Xs = L.lift_grouped(z_fg.view(1, G, D, 1, 1))
        Xw = L.lift_grouped(z_fgw.view(1, G, D, 1, 1))
        d_s = L.squared_distance(Xb, Xs).clamp_min(0).sqrt()
        d_w = L.squared_distance(Xb, Xw).clamp_min(0).sqrt()
        # construction validity: geodesic modes must hit exactly d=0.5 / 0.075
        geod = mode in ('geodesic_d', 'common_boost')
        rec('check', 'bg-fg', mode, '-', 'constructed_side_distance_strong',
            d_s.mean(), 'geodesic', gate=geod, tol=1e-12,
            ok=(abs(float(d_s.mean()) - 0.5) <= 1e-12) if geod else True,
            note='construction check: |d-0.5|<=1e-12 in the geodesic modes')
        rec('check', 'bg-fg', mode, '-', 'constructed_side_distance_weak',
            d_w.mean(), 'geodesic', gate=geod, tol=1e-12,
            ok=(abs(float(d_w.mean()) - 0.075) <= 1e-12) if geod else True,
            note='construction check: |d-0.075|<=1e-12 in the geodesic modes')
        for scene in SCENES:
            z_in = make_field(z_bg, z_fgw if scene.startswith('weak') else z_fg, scene)
            spec = scene_spec(scene)
            for op in ALL_OPS:
                z_out = apply(op, z_in)
                met = cell_metrics(z_in, z_out, scene)
                STORE[(mode, scene, op)] = met
                for key, val in met.items():
                    unit = 'dist' if key.endswith('disp') or key in ('edge_in', 'edge_out') else 'ratio'
                    rec('mechanism', scene, mode, op, key, val, unit, gate=False)
            # gates on the flat background: signed ops and spatial group-pos are no-ops
            for op in ALL_OPS:
                met = STORE[(mode, scene, op)]
                if scene == 'constant':
                    if op == 'H-group-pos-G2':
                        rec('check', scene, mode, op, 'interior_disp', met['interior_disp'],
                            'dist', gate=True, tol=1e-6,
                            ok=(met['interior_disp'] > 1e-6),
                            note='expected nonzero: group pooling at the origin is not a no-op')
                    elif op == 'H-group-pos-G2':
                        pass
                    elif op in ('E-smooth-eps', 'H-smooth-eps'):
                        note = ('non-zero-sum kernel: the E path keeps the DC gain and moves a '
                                'constant field' if op == 'E-smooth-eps'
                                else 'H path drops the DC gain, so a constant field is untouched')
                        rec('check', scene, mode, op, 'interior_disp', met['interior_disp'],
                            'dist', gate=False, note=note)
                    else:
                        rec('check', scene, mode, op, 'interior_disp', met['interior_disp'],
                            'dist', gate=True, tol=1e-12,
                            note='constant background must be an exact no-op')
                if scene in ('vstep', 'obj4', 'weakobj2') and op != 'H-group-pos-G2':
                    if met['consistency_bg'] > 1e-12:
                        rec('check', scene, mode, op, 'consistency_bg', met['consistency_bg'],
                            'std', gate=True, tol=1e-12,
                            note='constant input region must stay constant')
        # G2 collapses the group axis on a constant background (all groups equal)
        met = STORE[(mode, 'constant', 'H-group-pos-G2')]
        rec('check', 'constant', mode, 'H-group-pos-G2', 'group_dispersion',
            met['group_dispersion'], 'std', gate=True, tol=1e-12,
            note='uniform origin pooling sets every group to the same mean (group collapse)')
        met = STORE[(mode, 'constant', 'H-group-pos')]
        rec('check', 'constant', mode, 'H-group-pos', 'group_dispersion',
            met['group_dispersion'], 'std', gate=True, tol=1e-6,
            ok=(met['group_dispersion'] > 1e-6),
            note='positive weights keep the groups distinct')
        # H path ignores the kernel DC component; the E path does not
        for scene in ('vstep', 'obj4'):
            z_in = make_field(z_bg, z_fg, scene)
            dh = (apply('H-smooth', z_in) - apply('H-smooth-eps', z_in)).abs().max()
            de = (apply('E-smooth', z_in) - apply('E-smooth-eps', z_in)).abs().max()
            rec('check', scene, mode, 'H-smooth/eps', 'dc_invariance', dh, 'abs',
                gate=True, tol=1e-12, note='boost_spatial annihilates the X component')
            rec('check', scene, mode, 'E-smooth/eps', 'dc_sensitivity', de, 'abs',
                gate=True, tol=1e-6, ok=(float(de) > 1e-6),
                note='E path keeps the kernel DC gain (expected nonzero)')

    # ---- local limit: E signed must be the first-order limit of H-LGR signed
    gen2 = torch.Generator().manual_seed(SEED)
    u2, v2, e2 = unit_dirs(G, gen2), unit_dirs(G, gen2), unit_dirs(G, gen2)
    z_bg2 = 0.5 * u2
    for amp in (1e-4, 0.15, 1.0):
        z_in = make_field(z_bg2, z_bg2 + amp * e2, 'vstep')
        for name in ('smooth', 'extrap'):
            zH = apply(f'H-{name}', z_in)
            zE = apply(f'E-{name}', z_in)
            rel = float((zH - zE).abs().max() / (zE - z_in).abs().max().clamp_min(1e-30))
            rec('check', 'vstep', 'local_limit', f'amplitude={amp:g}', name, rel, 'rel',
                gate=(amp == 1e-4), tol=1e-2,
                note='E signed = first-order limit of H-LGR signed')

    # ---- common-boost (frame) invariance
    metric_of = {}
    for scene in ('vstep', 'hstep', 'obj4', 'line', 'weakobj2', 'weaknoise'):
        spec = scene_spec(scene)
        if spec['edge'] is not None:
            key = 'edge_ratio'
        elif scene in ('noise', 'weaknoise'):
            key = 'noise_contrast'
        else:
            key = 'struct_contrast'
        metric_of[scene] = key
    h_ops = [op for op in ALL_OPS if op.startswith('H-') and not op.startswith('H-group')]
    for scene in ('vstep', 'hstep', 'obj4', 'line', 'weakobj2', 'weaknoise'):
        key = metric_of[scene]
        for op in ALL_OPS:
            a = STORE[('geodesic_d', scene, op)].get(key, float('nan'))
            b = STORE[('common_boost', scene, op)].get(key, float('nan'))
            if not (a == a) or not (b == b) or abs(a) < 1e-14:
                continue
            rel = abs(b - a) / abs(a)
            if op in h_ops:
                rec('check', scene, 'common_boost', op, f'frame_dev_{key}', rel, 'rel',
                    gate=True, tol=1e-9,
                    note='H signed update is a Lorentz isometry -> frame invariant')
            else:
                rec('check', scene, 'common_boost', op, f'frame_dev_{key}', rel, 'rel',
                    gate=False, note='non-geometric path: frame dependence reported')

    # ---- write csv
    with open(RES / 's3_rows.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
        w.writeheader()
        w.writerows(ROWS)
    n_gate = sum(r['gate'] for r in ROWS)
    n_fail = sum(1 for r in ROWS if r['gate'] and not r['ok'])
    n_ok = n_gate - n_fail

    # ---- summary tables
    lines = []
    lines.append(f'S3 mechanism scenes: {len(ROWS)} rows, {n_gate} gate checks, '
                 f'{n_ok}/{n_gate} gates pass, {n_fail} failures')
    lines.append(f'FP64, G={G}, D={D}, field {H}x{W}, seed {SEED}, torch {torch.__version__}')
    lines.append('scenes: ' + ', '.join(SCENES))
    lines.append('modes : ' + ', '.join(MODES))
    lines.append('operators: ' + ', '.join(ALL_OPS))
    lines.append('')

    def table(title, op_list, scene, mode, key, fmt='{:.4f}'):
        lines.append(title)
        lines.append('  ' + 'operator'.ljust(18) + 'value')
        for op in op_list:
            v = STORE[(mode, scene, op)].get(key, float('nan'))
            lines.append('  ' + op.ljust(18) + fmt.format(v))
        lines.append('')

    ops_main = ['H-smooth', 'E-smooth', 'H-extrap', 'E-extrap', 'H-h', 'H-v', 'H-diag',
                'H-smooth-eps', 'H-group-pos', 'H-group-pos-G2']
    table('[1] cross-edge distance ratio, vertical step, geodesic d=0.5 '
          '(<1 blur, >1 sharpen)', ops_main, 'vstep', 'geodesic_d', 'edge_ratio')
    table('[2] cross-edge distance ratio, vertical step, spatial amplitude A=1.0',
          ops_main, 'vstep', 'spatial_amp', 'edge_ratio')
    table('[3] cross-edge distance ratio, horizontal step, geodesic d=0.5',
          ops_main, 'hstep', 'geodesic_d', 'edge_ratio')
    table('[4] cross-edge distance ratio, diagonal step, geodesic d=0.5',
          ops_main, 'dstep', 'geodesic_d', 'edge_ratio')
    table('[5] residual contrast ratio, 1px line, geodesic d=0.5',
          ops_main, 'line', 'geodesic_d', 'contrast_ratio')
    table('[6] residual contrast ratio, 2x2 object, geodesic d=0.5',
          ops_main, 'obj2', 'geodesic_d', 'contrast_ratio')
    table('[7] residual contrast ratio, 4x4 object, geodesic d=0.5',
          ops_main, 'obj4', 'geodesic_d', 'contrast_ratio')
    table('[8] isolated-noise contrast ratio, weak amplitude, geodesic d=0.5',
          ops_main, 'weaknoise', 'geodesic_d', 'noise_contrast_ratio')
    table('[9] isolated-noise displacement gain, weak amplitude, geodesic d=0.5',
          ops_main, 'weaknoise', 'geodesic_d', 'noise_gain')
    table('[10] weak 2x2 object displacement gain, geodesic d=0.5',
          ops_main, 'weakobj2', 'geodesic_d', 'contrast_gain')
    lines.append('[11] within-region std on the constant background (must be 0 for '
                 'all except group pooling)')
    lines.append('  ' + 'operator'.ljust(18) + 'consistency_bg')
    for op in ops_main:
        v = STORE[('geodesic_d', 'constant', op)]['consistency_bg']
        lines.append('  ' + op.ljust(18) + f'{v:.3e}')
    lines.append('')
    lines.append('[12] selectivity: structure retention vs isolated-noise retention '
                 '(ratio of contrast_ratio over noise contrast_ratio)')
    lines.append('  ' + 'operator'.ljust(18) + 'line'.ljust(10) + 'obj2'.ljust(10)
                 + 'obj4'.ljust(10) + 'noise'.ljust(10) + 'line/noise'.ljust(12)
                 + 'obj4/noise')
    for op in ops_main:
        line_r = STORE[('geodesic_d', 'line', op)]['contrast_ratio']
        o2 = STORE[('geodesic_d', 'obj2', op)]['contrast_ratio']
        o4 = STORE[('geodesic_d', 'obj4', op)]['contrast_ratio']
        nz = STORE[('geodesic_d', 'weaknoise', op)]['noise_contrast_ratio']
        sel_l = line_r / nz if nz > 1e-12 else float('inf')
        sel_o = o4 / nz if nz > 1e-12 else float('inf')
        lines.append('  ' + op.ljust(18) + f'{line_r:.4f}'.ljust(10) + f'{o2:.4f}'.ljust(10)
                     + f'{o4:.4f}'.ljust(10) + f'{nz:.4f}'.ljust(10)
                     + f'{sel_l:.3f}'.ljust(12) + f'{sel_o:.3f}')
    lines.append('')
    lines.append('[13] common-boost frame deviation (relative), geodesic vs boosted frame')
    lines.append('  ' + 'operator'.ljust(18) + 'vstep edge_ratio'.ljust(20)
                 + 'obj4 contrast'.ljust(20) + 'weaknoise contrast')
    for op in ['H-smooth', 'H-extrap', 'E-smooth', 'E-extrap', 'H-group-pos', 'H-group-pos-G2']:
        vals = []
        for scene, key in (('vstep', 'edge_ratio'), ('obj4', 'struct_contrast'),
                           ('weaknoise', 'noise_contrast')):
            a = STORE[('geodesic_d', scene, op)].get(key, float('nan'))
            b = STORE[('common_boost', scene, op)].get(key, float('nan'))
            vals.append(abs(b - a) / abs(a) if abs(a) > 1e-14 else float('nan'))
        lines.append('  ' + op.ljust(18) + f'{vals[0]:.3e}'.ljust(20)
                     + f'{vals[1]:.3e}'.ljust(20) + f'{vals[2]:.3e}')
    lines.append('')
    lines.append('[14] hand kernels (per group; kernel sum is over the 3x3 window)')
    for name, K in kernels.items():
        lines.append(f'  {name:11s} sum={float(K.sum(0).sum()):+.4f} '
                     f'centre={float(K[0,0,1,1]):+.4f} '
                     f'main8={[round(float(K[0,0,i,j]),4) for i,j in ((0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,1),(2,2))]}')
    lines.append('')
    lines.append('[15] construction distances (mean over groups)')
    for mode in MODES:
        _, ds, dw = point_store[mode]
        z_bg = point_store[mode][0]
        Xb = L.lift_grouped(z_bg.view(1, G, D, 1, 1))
        ds = L.squared_distance(Xb, L.lift_grouped(point_store[mode][1].view(1, G, D, 1, 1))).clamp_min(0).sqrt()
        dw = L.squared_distance(Xb, L.lift_grouped(point_store[mode][2].view(1, G, D, 1, 1))).clamp_min(0).sqrt()
        lines.append(f'  {mode:13s} strong={float(ds.mean()):.6f} weak={float(dw.mean()):.6f}')
    lines.append('')
    sm = STORE[('geodesic_d', 'weaknoise', 'H-smooth')]['noise_contrast_ratio']
    ex = STORE[('geodesic_d', 'weaknoise', 'H-extrap')]['noise_contrast_ratio']
    exl = STORE[('geodesic_d', 'line', 'H-extrap')]['contrast_ratio']
    dg_n = STORE[('geodesic_d', 'weaknoise', 'H-diag')]['noise_contrast_ratio']
    dg_o2 = STORE[('geodesic_d', 'obj2', 'H-diag')]['contrast_ratio']
    dg_o4 = STORE[('geodesic_d', 'obj4', 'H-diag')]['contrast_ratio']
    g2 = STORE[('geodesic_d', 'constant', 'H-group-pos-G2')]
    lines.append('Interpretation (report; these are mechanism readings, not a success claim):')
    lines.append(f'  * constant regions: every signed kernel is an exact no-op (displacement 0);')
    lines.append(f'    positive half-window log-space aggregation is also a no-op there, while')
    lines.append(f'    origin group pooling (G2) moves every point (disp {g2["interior_disp"]:.4f}) and')
    lines.append(f'    collapses the group axis (group std {g2["group_dispersion"]:.1e} vs input '
                 f'{g2["group_dispersion_in"]:.3f}).')
    lines.append(f'  * positive smoothing blurs: cross-edge ratio '
                 f'{STORE[("geodesic_d", "vstep", "H-smooth")]["edge_ratio"]:.3f} (H) / '
                 f'{STORE[("geodesic_d", "vstep", "E-smooth")]["edge_ratio"]:.3f} (E); negative')
    lines.append(f'    extrapolation sharpens: {STORE[("geodesic_d", "vstep", "H-extrap")]["edge_ratio"]:.3f} (H) / '
                 f'{STORE[("geodesic_d", "vstep", "E-extrap")]["edge_ratio"]:.3f} (E).')
    lines.append(f'  * pure local extrapolation amplifies isolated noise to {ex:.2f}x its input')
    lines.append(f'    contrast while also boosting the 1px-line contrast to {exl:.2f}x (selectivity')
    lines.append(f'    {exl / ex:.2f}): it does not separate structure from noise; smoothing')
    lines.append(f'    removes both (noise {sm:.3f}x, selectivity '
                 f'{STORE[("geodesic_d", "line", "H-smooth")]["contrast_ratio"] / sm:.2f}).')
    lines.append(f'  * the diagonal-only kernel zeroes isolated noise ({dg_n:.4f}) but also destroys')
    lines.append(f'    2x2/4x4 objects ({dg_o2:.4f}/{dg_o4:.4f}); no single local signed kernel here')
    lines.append(f'    gives high structure retention with low noise retention, so "the receptive')
    lines.append(f'    radius grew" is not evidence of success.')
    dev_h = [r['value'] for r in ROWS if r['metric'].startswith('frame_dev_')
             and r['operator'].startswith('H-') and not r['operator'].startswith('H-group')]
    dev_e = [r['value'] for r in ROWS if r['metric'].startswith('frame_dev_')
             and r['operator'].startswith('E-')]
    dev_g = [r['value'] for r in ROWS if r['metric'].startswith('frame_dev_')
             and r['operator'].startswith('H-group')]
    lines.append(f'  * H signed updates are invariant to a common Lorentz boost (max relative')
    lines.append(f'    deviation {max(dev_h):.1e}), while E signed updates deviate by')
    lines.append(f'    {min(dev_e):.1e}..{max(dev_e):.1e} and origin aggregation by '
                 f'{min(dev_g):.1e}..{max(dev_g):.1e}.')
    lines.append(f'  * the H path annihilates the kernel DC component exactly (smooth == smooth-eps),')
    lines.append(f'    so a non-zero-sum centre is invisible to it; the E path keeps the DC gain and')
    lines.append(f'    therefore drifts on constant regions (E-smooth-eps moves a constant field).')
    lines.append('')
    make_figure()
    lines.append('figure: figures/s3_responses.png')
    lines.append('command: python s3_mech.py')
    lines.append(f'exit_code: {1 if FAILS else 0}')
    txt = '\n'.join(lines)
    (RES / 's3_summary.txt').write_text(txt, encoding='utf-8')
    print(txt)
    if FAILS:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
