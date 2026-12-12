"""Legal Lorentz kernels: u (common information) and v (comparison) coefficients.

Per group:
    u_delta > 0 (delta != 0) on the full support, v_delta > 0 on cross only,
    b_delta = v_delta (delta in cross), a_delta = u_delta (delta != 0),
    a_0 = u_0 + sum_cross b_delta,  kt = a + b,  ks = a - b.
Strict zero support: parameters outside a branch support are never registered.
"""
import torch
import torch.nn.functional as F

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1)]
CROSS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # left, down, right, up (dy, dx)
SUPPORTS = {
    'J3': OFFSETS,
    'Jh': [(0, -1), (0, 0), (0, 1)],
    'Jv': [(-1, 0), (0, 0), (1, 0)],
    'J1': [(0, 0)],
}


def inv_softplus(y):
    return torch.log(torch.expm1(torch.as_tensor(y)))


def softplus(p):
    return F.softplus(p)


def scatter_kernel(u, v, support='J3'):
    """u: dict offset->value (>=0), v: dict cross offset->value. Returns (a,b) 3x3."""
    vals = list(u.values()) + list(v.values())
    dt = vals[0].dtype if vals else torch.get_default_dtype()
    dev = vals[0].device if vals else torch.device('cpu')
    a = torch.zeros(3, 3, dtype=dt, device=dev)
    b = torch.zeros(3, 3, dtype=dt, device=dev)
    for (dy, dx), val in u.items():
        a[dy + 1, dx + 1] = val
    for (dy, dx), val in v.items():
        b[dy + 1, dx + 1] = val
    a[1, 1] = a[1, 1] + sum(v.values())
    return a, b


def kernel_a_b(u9, v4):
    """u9: (9,) >=0 ordered as OFFSETS; v4: (4,) >=0 ordered as CROSS."""
    a = u9.view(3, 3).clone()
    b = torch.zeros(3, 3, dtype=u9.dtype)
    b[1, 0], b[2, 1] = v4[0], v4[1]
    b[1, 2], b[0, 1] = v4[2], v4[3]
    a[1, 1] = a[1, 1] + v4.sum()
    return a, b


class LorentzKernel(torch.nn.Module):
    """One branch: 9 common coefficients + 4 comparison coefficients (strict support)."""

    def __init__(self, u_init=None, v_init=None, support='J3', with_v=True):
        super().__init__()
        self.support = support
        self.with_v = with_v
        self.u_raw = torch.nn.Parameter(torch.zeros(len(SUPPORTS[support])))
        v_len = len([c for c in SUPPORTS[support] if c in CROSS]) if with_v else 0
        self.v_raw = torch.nn.Parameter(torch.zeros(v_len))
        if u_init is not None:
            self.set_from_folded(*u_init)

    def set_from_folded(self, a_target, b_target):
        u = {}
        v = {}
        for (dy, dx) in SUPPORTS[self.support]:
            u[(dy, dx)] = float(a_target[dy + 1, dx + 1])
            if (dy, dx) in CROSS:
                v[(dy, dx)] = float(b_target[dy + 1, dx + 1])
        u0 = u[(0, 0)] - sum(v.values())
        if u0 < 0:
            raise ValueError('target kernel inconsistent: a0 < sum(b)')
        u[(0, 0)] = u0
        with torch.no_grad():
            self.u_raw.copy_(inv_softplus(torch.tensor([max(u[o], 1e-12) for o in SUPPORTS[self.support]])))
            if self.v_raw.numel() > 0:
                self.v_raw.copy_(inv_softplus(torch.tensor([max(v[c], 1e-12) for c in SUPPORTS[self.support] if c in CROSS])))

    def coefficients(self):
        u = softplus(self.u_raw)
        v = softplus(self.v_raw) if self.with_v else torch.zeros(0)
        u_d = {o: u[i] for i, o in enumerate(SUPPORTS[self.support])}
        v_d = {c: v[i] for i, c in enumerate([c for c in SUPPORTS[self.support] if c in CROSS])} if self.with_v else {}
        return u_d, v_d

    def folded(self):
        u_d, v_d = self.coefficients()
        return scatter_kernel(u_d, v_d, self.support)


class BranchSet(torch.nn.Module):
    """Explicit multi-branch Lorentz kernel set with matched folded initialisation."""

    def __init__(self, supports, target_a, target_b, share_frac=None):
        super().__init__()
        self.branches = torch.nn.ModuleList([LorentzKernel(support=s) for s in supports])
        # inverse-distribution of the target folded kernel over branch owners
        owners = {o: [j for j, s in enumerate(supports) if o in SUPPORTS[s]] for o in OFFSETS}
        u_t = {o: float(target_a[o[0] + 1, o[1] + 1]) for o in OFFSETS}
        b_t = {o: float(target_b[o[0] + 1, o[1] + 1]) for o in OFFSETS}
        u0 = u_t[(0, 0)] - sum(b_t[c] for c in CROSS if b_t[c] > 0)
        u_t[(0, 0)] = max(u0, 0.0)
        with torch.no_grad():
            for j, br in enumerate(self.branches):
                for i, o in enumerate(SUPPORTS[supports[j]]):
                    share = 1.0 / len(owners[o]) if share_frac is None else share_frac[j]
                    val = max(u_t[o] * share, 1e-12) if o != (0, 0) else max(u_t[o] * share, 1e-12)
                    br.u_raw[i] = float(inv_softplus(torch.tensor(val)))
                for i, c in enumerate([c for c in SUPPORTS[supports[j]] if c in CROSS]):
                    share = 1.0 / len(owners[c]) if share_frac is None else share_frac[j]
                    br.v_raw[i] = float(inv_softplus(torch.tensor(max(b_t[c] * share, 1e-12))))

    def folded(self):
        dt = self.branches[0].u_raw.dtype
        a = torch.zeros(3, 3, dtype=dt)
        b = torch.zeros(3, 3, dtype=dt)
        for br in self.branches:
            aj, bj = br.folded()
            a = a + aj
            b = b + bj
        return a, b


def conv3x3_shared(X, k):
    """Depthwise 3x3 conv with one scalar kernel shared by all channels, replicate pad."""
    c = X.shape[0]
    Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(Xp, k.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c)


def shifted(X, dy, dx):
    H, W = X.shape[-2:]
    Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
    return Xp[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]


def shifted_3t(X, dy, dx):
    """Shift of a 3-tensor (t, z) along spatial axes (channel 0 included)."""
    H, W = X.shape[-2:]
    Xp = F.pad(X, (1, 1, 1, 1), mode='replicate')
    return Xp[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
