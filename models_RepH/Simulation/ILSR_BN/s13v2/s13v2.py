"""S13-v2: learnable Q/K retrieval with foldable Lorentz branches (torch, float64).

Protocol: change-discrimination synthetic scenes (not matrix fitting);
learnable Q/K projections; prototypes from a learnable guide (per-class pooled
features; no labels); per-sample prototype retrieval; pseudo-change and
exposure drift actually injected.

Six geometric arms share projections/dims/init; only the geometry differs:
  E-Base        learnable projections + Euclidean distance
  H-Base        Lorentz lift, Lorentz distance
  H-Plain       learnable single matrix, Y = N(M X), legality tracked
  H-Rep         ILSR-4, no centring
  H-Rep-BN      ILSR-4, dynamic centring (batch statistics in training,
                EMA statistics for deployment)
  H-Rep-Frozen  ILSR-4, centring from a frozen calibration batch
"""
import numpy as np, torch
torch.set_default_dtype(torch.float64)
DT = torch.float64

# ---------------------------------------------------------------- geometry ---
def lift(z):
    t = torch.sqrt(1.0 + (z * z).sum(0, keepdim=True))
    return torch.cat([t, z], 0)

def norm_lorentz(S, eps=1e-12):
    q = S[0] ** 2 - (S[1:] ** 2).sum(0)
    return S / torch.sqrt(torch.clamp(q, min=eps)), q

def center_boost(mu, eta):
    t, z = mu[0], mu[1:]
    r = torch.linalg.vector_norm(z)
    rho = torch.asinh(r)
    if float(r) < 1e-14:
        te = torch.ones_like(t); ze = torch.zeros_like(z)
    else:
        te = torch.cosh(eta * rho); ze = torch.sinh(eta * rho) / r * z
    I = torch.eye(mu.numel() - 1, dtype=DT)
    C = torch.cat([
        torch.cat([te.reshape(1, 1), (-ze).reshape(1, -1)], 1),
        torch.cat([(-ze).reshape(-1, 1), I + torch.outer(ze, ze) / (1 + te)], 1)], 0)
    return C, torch.cat([te.reshape(1), ze])

def lorentz_sqdist(Q, K):
    D = K.unsqueeze(1) - Q.unsqueeze(2)
    q = D[0] ** 2 - (D[1:] ** 2).sum(0)
    return torch.clamp(-q, min=0.0)

def euclid_sqdist(q, k):
    return ((q.unsqueeze(2) - k.unsqueeze(1)) ** 2).sum(0)

def centroids(Ls, X, eta):
    out = []
    for Li in Ls:
        v = Li @ X.mean(1)
        out.append(norm_lorentz(v.reshape(-1, 1))[0][:, 0])
    return torch.stack(out)

def boost_exp(v):
    """Exact proper orthochronous Lorentz boost exp([[0,v^T],[v,0]]) in O(1,m-1)."""
    m = v.numel() + 1
    s = torch.linalg.vector_norm(v)
    if float(s) < 1e-8:
        G = torch.eye(m, dtype=DT) + torch.cat([
            torch.cat([torch.zeros(1, 1, dtype=DT), v.reshape(1, -1)], 1),
            torch.cat([v.reshape(-1, 1), torch.zeros(m - 1, m - 1, dtype=DT)], 1)], 0)
        return G
    c, sn = torch.cosh(s), torch.sinh(s)
    k = sn / s
    g = (c - 1) / (s * s)
    top = torch.cat([c.reshape(1, 1), (k * v).reshape(1, -1)], 1)
    bot = torch.cat([(k * v).reshape(-1, 1), torch.eye(m - 1, dtype=DT) + g * torch.outer(v, v)], 1)
    return torch.cat([top, bot], 0)

class ILSRArm(torch.nn.Module):
    """ILSR layer: K exact Lorentz boosts with non-negative mixing + optional centring.

    mode 'none'  : no centring
    mode 'bn'    : centring with dynamic batch statistics in training (EMA for deploy)
    mode 'frozen': centring with frozen calibration statistics
    All branches are exact cone-preserving maps, so legality is 1 by construction.
    """
    def __init__(self, m, K=4, eta=0.5, mode='bn', seed=0, scale=0.01):
        super().__init__()
        self.m, self.K, self.eta, self.mode = m, K, eta, mode
        g = torch.Generator().manual_seed(seed)
        self.vs = torch.nn.ParameterList([
            torch.nn.Parameter(scale * torch.randn(m - 1, generator=g, dtype=DT)) for _ in range(K)])
        self.alpha = torch.nn.Parameter(torch.zeros(K, dtype=DT))
        self.register_buffer('rbarq', torch.zeros(K, m, dtype=DT), persistent=False)
        self.register_buffer('rbark', torch.zeros(K, m, dtype=DT), persistent=False)

    @torch.no_grad()
    def stash_init(self, Xq, Xk):
        self.rbarq.copy_(centroids(self.Ls(), Xq, self.eta))
        self.rbark.copy_(centroids(self.Ls(), Xk, self.eta))

    def Ls(self):
        return [boost_exp(v) for v in self.vs]

    @torch.no_grad()
    def ema_update(self, Xq, Xk, beta=0.1):
        if self.mode != 'bn': return
        self.rbarq.mul_(1 - beta).add_(beta * centroids(self.Ls(), Xq, self.eta))
        self.rbark.mul_(1 - beta).add_(beta * centroids(self.Ls(), Xk, self.eta))

    def forward(self, X, stream='q', train=True):
        w = torch.softmax(self.alpha, 0)
        S = torch.zeros_like(X)
        rb = self.rbarq if stream == 'q' else self.rbark
        dynamic = (self.mode == 'bn' and train and self.eta > 0)
        Ls = self.Ls()
        nu = centroids(Ls, X, self.eta) if dynamic else None
        for i in range(self.K):
            Li = Ls[i]
            if self.eta == 0:
                S = S + w[i] * (Li @ X)
            else:
                mu = Li @ (nu[i] if dynamic else rb[i])
                Ci, _ = center_boost(mu, self.eta)
                S = S + w[i] * (Ci @ (Li @ X))
        return norm_lorentz(S)[0]

class S13V2(torch.nn.Module):
    def __init__(self, d, arm, K=4, eta=0.5, seed=0, tau=0.5, qmode='t'):
        super().__init__()
        self.d, self.m, self.arm, self.tau, self.K = d, d + 1, arm, tau, K
        self.qmode = qmode
        qin = {'t': d, 'd': d, 'td': 2 * d}[qmode]
        self.Wq = torch.nn.Linear(qin, d, dtype=DT)
        self.Wk = torch.nn.Linear(2 * d, d, dtype=DT)
        self.delta = torch.nn.Parameter(torch.tensor(1.0, dtype=DT))
        self.eps = torch.nn.Parameter(torch.tensor(0.0, dtype=DT))
        self.ilsr = None
        if arm in ('H-Rep', 'H-Rep-BN', 'H-Rep-Frozen'):
            mode = 'none' if arm == 'H-Rep' else ('bn' if arm == 'H-Rep-BN' else 'frozen')
            self.ilsr = ILSRArm(self.m, K=K, eta=(0.0 if arm == 'H-Rep' else eta), mode=mode, seed=seed)
        self.vp = torch.nn.Parameter(0.01 * torch.randn(self.m - 1, dtype=DT)) if arm == 'H-Plain' else None

    def endpoints(self, FA, FB, cb):
        if self.qmode == 't':
            zq = self.Wq(((FA + FB) * 0.5).t())
        elif self.qmode == 'd':
            zq = self.Wq((FB - FA).t())
        else:
            zq = self.Wq(torch.cat([(FA + FB) * 0.5, FB - FA], 0).t())
        zk = self.Wk(torch.cat([cb['poolB'], cb['poolD']], 1))
        u = torch.linalg.vector_norm(cb['poolD'] - cb['poolD'].mean(0, keepdim=True), dim=1)
        if self.arm == 'E-Base':
            return zq, zk, u
        Q, K = lift(zq.t()), lift(zk.t())
        if self.ilsr is not None:
            Q = self.ilsr(Q, 'q', self.training); K = self.ilsr(K, 'k', self.training)
        elif self.arm == 'H-Plain':
            Mp = boost_exp(self.vp)
            Q = norm_lorentz(Mp @ Q)[0]; K = norm_lorentz(Mp @ K)[0]
        return Q, K, u

    def forward(self, FA, FB, cls, cb, return_p=False):
        Q, K, u = self.endpoints(FA, FB, cb)
        if self.arm == 'E-Base':
            P = torch.softmax(-euclid_sqdist(Q.t(), K.t()) / self.tau, 1)
        else:
            P = torch.softmax(-lorentz_sqdist(Q, K) / self.tau, 1)
        logit = self.delta * (P @ u) + self.eps
        return (logit, P) if return_p else logit

    def query_feature(self, FA, FB):
        if self.qmode == 't':
            return self.Wq(((FA + FB) * 0.5).t())
        if self.qmode == 'd':
            return self.Wq((FB - FA).t())
        return self.Wq(torch.cat([(FA + FB) * 0.5, FB - FA], 0).t())

    @torch.no_grad()
    def diag(self, FA, FB, cls, cb):
        """attention discriminability + transform contraction ratio"""
        self.eval()
        logit, P = self.forward(FA, FB, cls, cb, return_p=True)
        qf = self.query_feature(FA, FB).t()
        if self.ilsr is not None:
            Q0 = lift(qf)
            Q1 = self.ilsr(Q0, 'q', False)
            r0 = torch.acosh(torch.clamp(Q0[0], min=1.0)).mean()
            r1 = torch.acosh(torch.clamp(Q1[0], min=1.0)).mean()
            ratio = float(r1 / r0)
        else:
            ratio = 1.0
        c_true = cls.t()
        P_true = P.gather(1, c_true.reshape(-1, 1)).squeeze(1)
        oh = torch.zeros_like(P); oh.scatter_(1, c_true.reshape(-1, 1), 1)
        P_other = (P * (1 - oh)).max(1).values
        return dict(attn_acc=float((P.argmax(1) == c_true).float().mean()),
                    attn_p_true=float(P_true.mean()),
                    attn_p_other=float(P_other.mean()),
                    attn_peak=float(P.max(1).values.mean()),
                    contraction=float(ratio))

    @torch.no_grad()
    def fold_matrices(self):
        if self.arm == 'H-Plain':
            Mp = boost_exp(self.vp.detach())
            return Mp.clone(), Mp.clone()
        if self.ilsr is None:
            return None, None
        m = self.m; w = torch.softmax(self.ilsr.alpha, 0)
        def build(rb):
            Ms = torch.zeros(m, m, dtype=DT)
            Ls = self.ilsr.Ls()
            for i in range(self.ilsr.K):
                Li = Ls[i]
                if self.ilsr.eta == 0:
                    Mi = Li
                else:
                    Ci, _ = center_boost(Li @ rb[i], self.ilsr.eta)
                    Mi = Ci @ Li
                Ms = Ms + w[i] * Mi
            return Ms
        return build(self.ilsr.rbarq), build(self.ilsr.rbark)

# ------------------------------------------------------------------- data ---
def make_scenes(n_scenes, d, amp, noise, seed, C=8, sites=24, drift=0.25, pseudo=0.12):
    """Fixed change direction u0 (scene independent) so a linear positive control
    can learn the task; pseudo sites carry the SAME per-site signal, hence they are
    indistinguishable per site and separable only by cell-level pooling."""
    rng = np.random.default_rng(seed)
    N = C * sites; cls = np.repeat(np.arange(C), sites)
    u0 = np.random.default_rng(5000 + d).normal(0, 1, d)
    u0 = u0 / np.linalg.norm(u0)
    FA = np.zeros((n_scenes, d, N)); FB = np.zeros((n_scenes, d, N))
    Y = np.zeros((n_scenes, N)); PSE = np.zeros((n_scenes, N), bool)
    for s in range(n_scenes):
        h = rng.normal(0, 1, (d, 1)); p = rng.normal(0, 1, (d, C))
        cstar = rng.integers(C); ch = (cls == cstar)
        drift_v = rng.normal(0, drift, (d, 1))
        fa = h + p[:, cls] + rng.normal(0, noise, (d, N))
        fb = fa + u0[:, None] * amp * ch[None, :] + drift_v
        mask = (~ch) & (rng.random(N) < pseudo)
        fb[:, mask] += u0[:, None] * amp
        FA[s], FB[s], Y[s], PSE[s] = fa, fb, ch.astype(float), mask
    return dict(FA=torch.tensor(FA), FB=torch.tensor(FB), y=torch.tensor(Y),
                pseudo=torch.tensor(PSE), cls=torch.tensor(cls, dtype=torch.long),
                C=C, N=N, weak=(amp < 0.6))

def scene_cb(FB, FA, C):
    d, N = FA.shape
    poolB = torch.zeros(C, d, dtype=DT); poolD = torch.zeros(C, d, dtype=DT)
    for c in range(C):
        m = torch.zeros(N, dtype=torch.bool)
        m[c * (N // C):(c + 1) * (N // C)] = True
        poolB[c] = FB[:, m].mean(1); poolD[c] = (FB[:, m] - FA[:, m]).mean(1)
    return dict(C=C, poolB=poolB, poolD=poolD)

# ----------------------------------------------------------------- metrics ---
def auprc(scores, labels):
    """Tie-aware average precision (same convention as sklearn)."""
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    P = int(y.sum())
    if P == 0: return float('nan')
    tp = fp = 0; ap = 0.0; prev = 0.0
    for v in np.unique(s)[::-1]:
        m = s == v
        tp += int(y[m].sum()); fp += int((1 - y[m]).sum())
        rec = tp / P
        ap += (rec - prev) * (tp / (tp + fp))
        prev = rec
    return float(ap)

def auroc(scores, labels):
    s = np.asarray(scores, float); y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    allv = np.r_[pos, neg]; r = np.argsort(np.argsort(allv)) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def f1_at(scores, labels, thr):
    y = np.asarray(labels, int); p = (np.asarray(scores, float) >= thr).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)

def best_threshold(scores, labels):
    y = np.asarray(labels, int)
    qs = np.unique(np.quantile(np.asarray(scores, float), np.linspace(0.5, 0.9995, 80)))
    return max(qs, key=lambda q: f1_at(scores, labels, q))

# ------------------------------------------------------------------ train ---
def train_arm(arm, d, amp, noise, seed, steps=400, batch=8, lr=3e-3, C=8, sites=24,
              logreg=False, qmode='t'):
    tr = make_scenes(256, d, amp, noise, seed=10_000 + seed)
    va = make_scenes(64, d, amp, noise, seed=20_000 + seed)
    te = make_scenes(128, d, amp, noise, seed=30_000 + seed)
    cb_tr = [scene_cb(tr['FB'][i], tr['FA'][i], C) for i in range(256)]
    if logreg:                              # positive control: logistic on [FB; FA]
        W = torch.nn.Linear(2 * d, 1, dtype=DT)
        opt = torch.optim.Adam(W.parameters(), lr=lr, weight_decay=1e-4)
        bce = torch.nn.BCEWithLogitsLoss()
        rng = np.random.default_rng(seed + 7)
        for step in range(steps):
            i = int(rng.integers(256)); opt.zero_grad()
            x = torch.cat([tr['FB'][i], tr['FA'][i]], 0).t()
            loss = bce(W(x).squeeze(1), tr['y'][i]); loss.backward(); opt.step()
        def ev(ds):
            with torch.no_grad():
                out = []
                for i in range(ds['FA'].shape[0]):
                    x = torch.cat([ds['FB'][i], ds['FA'][i]], 0).t()
                    out.append(W(x).squeeze(1).numpy())
            return np.concatenate(out)
        sv, st = ev(va), ev(te)
        _yv, _yt = _ynp(va), _ynp(te)
        thr = best_threshold(sv, _ynp(va))
        return None, dict(arm='LOGREG', d=d, amp=amp, noise=noise, seed=seed,
                          auprc=auprc(sv, _ynp(va)), auroc=auroc(sv, _ynp(va)),
                          f1=f1_at(sv, _ynp(va), thr), test_auprc=auprc(st, _ynp(te)),
                          test_auroc=auroc(st, _ynp(te)), test_f1=f1_at(st, _ynp(te), thr),
                          recall_weak=float((st[_ynp(te) == 1] > thr).mean()) if (_ynp(te) == 1).any() else float('nan'),
                          pseudo_fpr=float((st[_pnp(te) == 1] > thr).mean()) if _pnp(te).any() else float('nan'),
                          fold_rel=float('nan'), fold_abs=float('nan'), legality=1.0,
                          loss=float(loss))
    model = S13V2(d, arm, seed=seed, qmode=qmode)
    if model.ilsr is not None:
        with torch.no_grad():
            zqs = torch.stack([lift(model.query_feature(tr['FA'][i], tr['FB'][i]).t()) for i in range(8)])
            zks = torch.stack([lift(model.Wk(torch.cat([cb_tr[i]['poolB'], cb_tr[i]['poolD']], 1)).t()) for i in range(8)])
            model.ilsr.stash_init(torch.cat(list(zqs), 1), torch.cat(list(zks), 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed + 7); bce = torch.nn.BCEWithLogitsLoss()
    hist = []
    for step in range(steps):
        idx = rng.choice(256, batch, replace=False); opt.zero_grad()
        loss = torch.zeros((), dtype=DT)
        with torch.enable_grad():
            model.train(True)
            for i in idx.tolist():
                logit = model(tr['FA'][i], tr['FB'][i], tr['cls'], cb_tr[i])
                loss = loss + bce(logit, tr['y'][i])
            loss = loss / len(idx)
            if model.ilsr is not None and arm == 'H-Rep-BN':
                with torch.no_grad():
                    i = idx[0]; cb = cb_tr[i]
                    model.ilsr.ema_update(
                        lift(model.query_feature(tr['FA'][i], tr['FB'][i]).t()),
                        lift(model.Wk(torch.cat([cb['poolB'], cb['poolD']], 1)).t()))
            loss.backward(); opt.step(); hist.append(float(loss.detach()))
    model.eval()
    def ev(ds):
        out = []
        with torch.no_grad():
            for i in range(ds['FA'].shape[0]):
                cb = scene_cb(ds['FB'][i], ds['FA'][i], C)
                out.append(model(ds['FA'][i], ds['FB'][i], ds['cls'], cb).numpy())
        return np.concatenate(out)
    sv, st = ev(va), ev(te); yv, yt = _ynp(va), _ynp(te)
    thr = best_threshold(sv, yv)
    fold_abs = fold_rel = float('nan'); legality = 1.0
    Mq, Mk = model.fold_matrices()
    if Mq is not None:
        with torch.no_grad():
            i = 0; cb = scene_cb(va['FB'][i], va['FA'][i], C)
            Q = lift(model.query_feature(va['FA'][i], va['FB'][i]).t())
            Qe = model.ilsr(Q, 'q', False) if model.ilsr is not None else norm_lorentz(boost_exp(model.vp) @ Q)[0]
            Qf, qv = norm_lorentz(Mq @ Q)
            legality = float((qv > 0).float().mean())
            fold_abs = float((Qe - Qf).abs().max()); fold_rel = fold_abs / float(Qe.abs().max())
    try:
        cb0 = scene_cb(va['FB'][0], va['FA'][0], C)
        dg = model.diag(va['FA'][0], va['FB'][0], va['cls'], cb0)
    except Exception as _e:
        dg = dict(attn_acc=float('nan'), attn_p_true=float('nan'), attn_p_other=float('nan'),
                  attn_peak=float('nan'), contraction=float('nan'))
    res = dict(arm=arm, d=d, amp=amp, noise=noise, seed=seed, qmode=qmode,
               auprc=auprc(sv, yv), auroc=auroc(sv, yv), f1=f1_at(sv, yv, thr),
               test_auprc=auprc(st, yt), test_auroc=auroc(st, yt), test_f1=f1_at(st, yt, thr),
               recall_weak=float((st[yt == 1] > thr).mean()) if (yt == 1).any() else float('nan'),
               pseudo_fpr=float((st[_pnp(te) == 1] > thr).mean()) if _pnp(te).any() else float('nan'),
               fold_rel=fold_rel, fold_abs=fold_abs, legality=legality, loss=float(np.mean(hist[-20:])),
               **dg)
    return model, res

def _ynp(ds): return ds['y'].numpy().astype(int).ravel()
def _pnp(ds): return ds['pseudo'].numpy().astype(int).ravel()
