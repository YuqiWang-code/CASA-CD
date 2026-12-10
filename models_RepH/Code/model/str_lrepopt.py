"""LRepExpand: hyperbolic multi-branch structural re-parameterization.

Every block here is a *hyperbolic* re-parameterization: the train-time branches
act in the tangent space anchored at the origin of the Lorentz hyperboloid and
the aggregate passes through the spatial part of the Lorentz exponential

    y = sinhc(s*|v|) * s * v,   |y_s| = sinh(s*|v|),  y_0 = cosh(s*|v|)

(``s`` is a learnable curvature scale).  The branches are chosen so that after
the batch norms are folded the training graph is *exactly* one convolution
followed by the same anchor (verified by ``test_lrepopt.py``):

* LRepDW3          3x3 + 1x3 + 3x1 + 1x1 depthwise branches + boost
* LRepPW1x1        dense 1x1 + Lorentz-hyperplane normals + low-rank + diagonal + boost
* LRepTemporal1x1  content [P,Q] + signed difference (Q-P) + low-rank + boost
* LRepPairFuse1x1  content [L,H] + signed difference (H-L) + low-rank + boost
* LRepSPPBlock     multi-scale depthwise (1/3/5/7 + dilated 3x3) -> anchor ->
                   pointwise expansion -> anchor, residual + x
* LRepLocalBlock   hyperbolic depthwise -> SiLU -> hyperbolic pointwise -> SiLU

Fold algebra (train -> deploy):
    BN:    t = gamma / sqrt(var + eps),  W <- W*t,  b <- (b - mu)*t + beta
    pad:   embed (1x3 / 3x1 / dilated) kernels into the deploy kernel
    fan:   W[0,0] += gamma * e e^T
    boost: W[c,c] += sc,  b += sh
    diff:  cat([-W; +W]) against (Q-P);  boost2: W += cosh(xi)*Wb,  b += sinh(xi)
"""

import math

import torch
from torch import nn

_EPS = 1e-5
# The Lorentz exponential grows like sinh(s*|v|); raw conv outputs reach
# channel norms of tens at initialisation, so the argument is capped to keep
# the block numerically stable (the cap is part of the anchor, hence identical
# in the train and deploy graphs and it does not affect the folding algebra).
_A_MAX = 4.0


def _sinhc(a):
    """sinh(a)/a with the Taylor branch; finite at a=0."""
    small = a < 1e-2
    safe = torch.where(small, torch.ones_like(a), a)
    return torch.where(small, 1.0 + a * a / 6.0, torch.sinh(safe) / safe)


class _Anchor(nn.Module):
    """Spatial part of the Lorentz exponential with a learnable scale."""

    def __init__(self, scale=0.1):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, v):
        u = self.scale * v
        a = u.norm(dim=1, keepdim=True)          # (B, 1, H, W)
        return _sinhc(a.clamp(max=_A_MAX)) * u


def _fold_bn(w, b, bn):
    """Fold BatchNorm2d into (weight, bias)."""
    t = bn.weight / (bn.running_var + bn.eps).sqrt()
    return w * t.view(-1, 1, 1, 1), (b - bn.running_mean) * t + bn.bias


def _pad_to(w, kh, kw):
    """Embed a (C,1,h,w) depthwise kernel into (C,1,kh,kw), centred."""
    c = w.shape[0]
    out = w.new_zeros(c, 1, kh, kw)
    oi = (kh - w.shape[2]) // 2
    oj = (kw - w.shape[3]) // 2
    out[:, :, oi:oi + w.shape[2], oj:oj + w.shape[3]] = w
    return out


class LRepDW3(nn.Module):
    """Hyperbolic depthwise: 3x3 + 1x3 + 3x1 + 1x1 branches + boost."""

    def __init__(self, channels, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.channels = channels
        self.use_aux = use_aux
        self.use_residual = use_residual
        self.deploy = deploy
        self.anchor = _Anchor()
        if deploy:
            self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels,
                                bias=True)
            return

        def branch(kh, kw, kaiming):
            conv = nn.Conv2d(channels, channels, (kh, kw),
                             padding=(kh // 2, kw // 2), groups=channels, bias=True)
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(conv.bias)
            bn = nn.BatchNorm2d(channels)
            if not kaiming:
                nn.init.zeros_(bn.weight)
            return conv, bn

        self.dw3, self.bn3 = branch(3, 3, True)
        self.dw13, self.bn13 = branch(1, 3, False)
        self.dw31, self.bn31 = branch(3, 1, False)
        self.dw11, self.bn11 = branch(1, 1, False)
        self.boost = nn.Parameter(torch.ones(1))

    def forward(self, x):
        if self.deploy:
            return self.anchor(self.dw(x))
        v = self.bn3(self.dw3(x)) + self.bn13(self.dw13(x)) + \
            self.bn31(self.dw31(x)) + self.bn11(self.dw11(x)) + self.boost * x
        return self.anchor(v)

    def fold(self):
        w3, b3 = _fold_bn(self.dw3.weight, self.dw3.bias, self.bn3)
        w13, b13 = _fold_bn(self.dw13.weight, self.dw13.bias, self.bn13)
        w31, b31 = _fold_bn(self.dw31.weight, self.dw31.bias, self.bn31)
        w11, b11 = _fold_bn(self.dw11.weight, self.dw11.bias, self.bn11)
        K = 3
        W = w3 + _pad_to(w13, K, K) + _pad_to(w31, K, K) + _pad_to(w11, K, K)
        W = W.clone()
        W[:, :, 1, 1] += self.boost.to(device=W.device, dtype=W.dtype)
        b = b3 + b13 + b31 + b11
        return W, b

    def switch_to_deploy(self):
        if self.deploy:
            return self
        W, b = self.fold()
        self.dw = nn.Conv2d(self.channels, self.channels, 3, padding=1,
                            groups=self.channels, bias=True,
                            device=W.device, dtype=W.dtype)
        with torch.no_grad():
            self.dw.weight.copy_(W)
            self.dw.bias.copy_(b)
        for name in ("dw3", "dw13", "dw31", "dw11",
                     "bn3", "bn13", "bn31", "bn11", "boost"):
            if hasattr(self, name):
                delattr(self, name)
        self.deploy = True
        return self

    def branch_stats(self):
        return {"dw3": self.dw3.weight.norm().item() if not self.deploy else 0.0,
                "dw13": self.dw13.weight.norm().item() if not self.deploy else 0.0,
                "dw31": self.dw31.weight.norm().item() if not self.deploy else 0.0,
                "dw11": self.dw11.weight.norm().item() if not self.deploy else 0.0,
                "boost": self.boost.item() if not self.deploy else 0.0}


class LRepPW1x1(nn.Module):
    """Hyperbolic pointwise: dense + fan + low-rank + diagonal + boost."""

    def __init__(self, channels, use_aux=True, use_residual=True, deploy=False, rank=None):
        super().__init__()
        self.channels = channels
        self.rank = max(8, channels // 2) if rank is None else rank
        self.deploy = deploy
        self.anchor = _Anchor()
        if deploy:
            self.pw = nn.Conv2d(channels, channels, 1, bias=True)
            return
        self.pw_main = nn.Conv2d(channels, channels, 1, bias=True)
        nn.init.kaiming_normal_(self.pw_main.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.pw_main.bias)
        self.bn_main = nn.BatchNorm2d(channels)
        self.fan_e = nn.Parameter(torch.randn(channels) / math.sqrt(channels))
        self.fan_gamma = nn.Parameter(torch.zeros(1))
        self.U = nn.Parameter(torch.randn(channels, self.rank) / math.sqrt(self.rank))
        self.V = nn.Parameter(torch.randn(self.rank, channels) / math.sqrt(channels))
        self.lowrank_gamma = nn.Parameter(torch.zeros(1))
        self.diag = nn.Parameter(torch.zeros(channels))
        self.boost = nn.Parameter(torch.ones(1))

    def forward(self, x):
        if self.deploy:
            return self.anchor(self.pw(x))
        v = self.bn_main(self.pw_main(x))
        e = self.fan_e.view(1, -1, 1, 1)
        v = v + self.fan_gamma * e * (e * x).sum(dim=1, keepdim=True)
        v = v + self.lowrank_gamma * torch.einsum(
            "or,brhw->bohw", self.U @ self.V, x)
        v = v + (self.diag.view(1, -1, 1, 1) + self.boost) * x
        return self.anchor(v)

    def fold(self):
        Wm, bm = _fold_bn(self.pw_main.weight, self.pw_main.bias, self.bn_main)
        W = Wm.clone()
        W[:, :, 0, 0] += self.fan_gamma.to(W) * (self.fan_e.view(-1, 1) @ self.fan_e.view(1, -1))
        W[:, :, 0, 0] += self.lowrank_gamma.to(W) * (self.U @ self.V)
        idx = torch.arange(self.channels, device=W.device)
        W[idx, idx, 0, 0] += self.diag.to(W) + self.boost.to(W)
        return W, bm

    def switch_to_deploy(self):
        if self.deploy:
            return self
        W, b = self.fold()
        self.pw = nn.Conv2d(self.channels, self.channels, 1, bias=True,
                            device=W.device, dtype=W.dtype)
        with torch.no_grad():
            self.pw.weight.copy_(W)
            self.pw.bias.copy_(b)
        for name in ("pw_main", "bn_main", "fan_e", "fan_gamma", "U", "V",
                     "lowrank_gamma", "diag", "boost"):
            delattr(self, name)
        self.deploy = True
        return self

    def branch_stats(self):
        return {"main": self.pw_main.weight.norm().item() if not self.deploy else 0.0,
                "fan_gamma": self.fan_gamma.item() if not self.deploy else 0.0,
                "lowrank_gamma": self.lowrank_gamma.item() if not self.deploy else 0.0,
                "diag": self.diag.norm().item() if not self.deploy else 0.0,
                "boost": self.boost.item() if not self.deploy else 0.0}


class LRepTemporal1x1(nn.Module):
    """Hyperbolic bi-temporal projection: content + signed diff + low-rank + boost."""

    def __init__(self, in_channels, out_channels, use_aux=True, deploy=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deploy = deploy
        self.anchor = _Anchor()
        self.rank = max(4, out_channels // 2)
        if deploy:
            self.proj = nn.Conv2d(2 * in_channels, out_channels, 1, bias=True)
            return
        self.content = nn.Conv2d(2 * in_channels, out_channels, 1, bias=True)
        nn.init.kaiming_normal_(self.content.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.content.bias)
        self.bn_content = nn.BatchNorm2d(out_channels)
        self.diff = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        nn.init.kaiming_normal_(self.diff.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.diff.bias)
        self.bn_diff = nn.BatchNorm2d(out_channels)
        nn.init.zeros_(self.bn_diff.weight)
        self.U = nn.Parameter(torch.randn(2 * in_channels, self.rank) / math.sqrt(self.rank))
        self.V = nn.Parameter(torch.randn(self.rank, out_channels) / math.sqrt(out_channels))
        self.lowrank_gamma = nn.Parameter(torch.zeros(1))
        self.Wb = nn.Parameter(torch.zeros(out_channels, 2 * in_channels))
        self.xi = nn.Parameter(torch.zeros(out_channels))

    def _aggregate(self, P, Q):
        x = torch.cat([P, Q], dim=1)                     # (B, 2C, H, W)
        v = self.bn_content(self.content(x))
        v = v + self.bn_diff(self.diff(Q - P))
        v = v + self.lowrank_gamma * torch.einsum(
            "or,brhw->bohw", (self.U @ self.V).t(), x)
        scale = torch.cosh(self.xi).view(1, -1, 1, 1)
        v = v + scale * torch.einsum("oc,bchw->bohw", self.Wb, x) + \
            torch.sinh(self.xi).view(1, -1, 1, 1)
        return v

    def forward(self, P, Q):
        if self.deploy:
            return self.anchor(self.proj(torch.cat([P, Q], dim=1)))
        return self.anchor(self._aggregate(P, Q))

    def fold(self):
        if self.deploy:
            return self.proj.weight, self.proj.bias
        Wc, bc = _fold_bn(self.content.weight, self.content.bias, self.bn_content)
        Wd, bd = _fold_bn(self.diff.weight, self.diff.bias, self.bn_diff)
        C = self.in_channels
        W = Wc.clone()
        W[:, :C] -= Wd
        W[:, C:] += Wd
        W = W + self.lowrank_gamma.to(W) * (self.U @ self.V).t().view(
            self.out_channels, 2 * C, 1, 1)
        W = W + torch.cosh(self.xi).view(-1, 1, 1, 1).to(W) * self.Wb.view(
            self.out_channels, 2 * C, 1, 1)
        b = bc + bd + torch.sinh(self.xi).to(W)
        return W, b

    def switch_to_deploy(self):
        if self.deploy:
            return self
        W, b = self.fold()
        self.proj = nn.Conv2d(2 * self.in_channels, self.out_channels, 1, bias=True,
                              device=W.device, dtype=W.dtype)
        with torch.no_grad():
            self.proj.weight.copy_(W)
            self.proj.bias.copy_(b)
        for name in ("content", "bn_content", "diff", "bn_diff", "U", "V",
                     "lowrank_gamma", "Wb", "xi"):
            delattr(self, name)
        self.deploy = True
        return self

    def branch_stats(self):
        return {"content": self.content.weight.norm().item() if not self.deploy else 0.0,
                "diff": self.diff.weight.norm().item() if not self.deploy else 0.0,
                "lowrank_gamma": self.lowrank_gamma.item() if not self.deploy else 0.0,
                "Wb": self.Wb.norm().item() if not self.deploy else 0.0,
                "xi": self.xi.norm().item() if not self.deploy else 0.0}


class LRepPairFuse1x1(nn.Module):
    """Hyperbolic cross-scale fusion: content + signed diff + low-rank + boost."""

    def __init__(self, channels, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.channels = channels
        self.deploy = deploy
        self.anchor = _Anchor()
        self.rank = max(8, channels // 2)
        if deploy:
            self.fuse = nn.Conv2d(2 * channels, channels, 1, bias=True)
            return
        self.content = nn.Conv2d(2 * channels, channels, 1, bias=True)
        nn.init.kaiming_normal_(self.content.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.content.bias)
        self.bn_content = nn.BatchNorm2d(channels)
        self.diff = nn.Conv2d(channels, channels, 1, bias=True)
        nn.init.kaiming_normal_(self.diff.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.diff.bias)
        self.bn_diff = nn.BatchNorm2d(channels)
        nn.init.zeros_(self.bn_diff.weight)
        self.U = nn.Parameter(torch.randn(2 * channels, self.rank) / math.sqrt(self.rank))
        self.V = nn.Parameter(torch.randn(self.rank, channels) / math.sqrt(channels))
        self.lowrank_gamma = nn.Parameter(torch.zeros(1))
        self.Wb = nn.Parameter(torch.zeros(channels, 2 * channels))
        self.xi = nn.Parameter(torch.zeros(channels))

    def _aggregate(self, L, H):
        x = torch.cat([L, H], dim=1)
        v = self.bn_content(self.content(x))
        v = v + self.bn_diff(self.diff(H - L))
        v = v + self.lowrank_gamma * torch.einsum(
            "or,brhw->bohw", (self.U @ self.V).t(), x)
        scale = torch.cosh(self.xi).view(1, -1, 1, 1)
        v = v + scale * torch.einsum("oc,bchw->bohw", self.Wb, x) + \
            torch.sinh(self.xi).view(1, -1, 1, 1)
        return v

    def forward(self, L, H):
        if self.deploy:
            return self.anchor(self.fuse(torch.cat([L, H], dim=1)))
        return self.anchor(self._aggregate(L, H))

    def fold(self):
        if self.deploy:
            return self.fuse.weight, self.fuse.bias
        Wc, bc = _fold_bn(self.content.weight, self.content.bias, self.bn_content)
        Wd, bd = _fold_bn(self.diff.weight, self.diff.bias, self.bn_diff)
        C = self.channels
        W = Wc.clone()
        W[:, :C] -= Wd
        W[:, C:] += Wd
        W = W + self.lowrank_gamma.to(W) * (self.U @ self.V).t().view(
            self.channels, 2 * C, 1, 1)
        W = W + torch.cosh(self.xi).view(-1, 1, 1, 1).to(W) * self.Wb.view(
            self.channels, 2 * C, 1, 1)
        b = bc + bd + torch.sinh(self.xi).to(W)
        return W, b

    def switch_to_deploy(self):
        if self.deploy:
            return self
        W, b = self.fold()
        self.fuse = nn.Conv2d(2 * self.channels, self.channels, 1, bias=True,
                              device=W.device, dtype=W.dtype)
        with torch.no_grad():
            self.fuse.weight.copy_(W)
            self.fuse.bias.copy_(b)
        for name in ("content", "bn_content", "diff", "bn_diff", "U", "V",
                     "lowrank_gamma", "Wb", "xi"):
            delattr(self, name)
        self.deploy = True
        return self

    def branch_stats(self):
        return {"content": self.content.weight.norm().item() if not self.deploy else 0.0,
                "diff": self.diff.weight.norm().item() if not self.deploy else 0.0,
                "lowrank_gamma": self.lowrank_gamma.item() if not self.deploy else 0.0,
                "Wb": self.Wb.norm().item() if not self.deploy else 0.0,
                "xi": self.xi.norm().item() if not self.deploy else 0.0}


class LRepSPPBlock(nn.Module):
    """Hyperbolic pyramid: multi-scale depthwise -> anchor -> pointwise -> anchor -> +x."""

    def __init__(self, dim, kernels=(1, 3, 5, 7), use_aux=True, use_residual=True,
                 deploy=False):
        super().__init__()
        self.dim = dim
        self.kernels = tuple(kernels)
        self.deploy = deploy
        self.anchor1 = _Anchor()
        self.anchor2 = _Anchor()
        rank = max(8, dim // 2)
        if deploy:
            self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=True)
            self.pw = nn.Conv2d(dim, dim, 1, bias=True)
            return
        self.dw_branches = nn.ModuleList()
        self.bn_branches = nn.ModuleList()
        for k in self.kernels:
            conv = nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim, bias=True)
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(conv.bias)
            bn = nn.BatchNorm2d(dim)
            if k != max(self.kernels):
                nn.init.zeros_(bn.weight)
            self.dw_branches.append(conv)
            self.bn_branches.append(bn)
        self.dw_d3 = nn.Conv2d(dim, dim, 3, padding=2, dilation=2, groups=dim, bias=True)
        nn.init.kaiming_normal_(self.dw_d3.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.dw_d3.bias)
        self.bn_d3 = nn.BatchNorm2d(dim)
        nn.init.zeros_(self.bn_d3.weight)
        self.boost = nn.Parameter(torch.ones(1))

        self.pw_main = nn.Conv2d(dim, dim, 1, bias=True)
        nn.init.kaiming_normal_(self.pw_main.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.pw_main.bias)
        self.bn_pw = nn.BatchNorm2d(dim)
        self.pw_zero = nn.Conv2d(dim, dim, 1, bias=True)
        nn.init.kaiming_normal_(self.pw_zero.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.pw_zero.bias)
        self.bn_pw_zero = nn.BatchNorm2d(dim)
        nn.init.zeros_(self.bn_pw_zero.weight)
        self.U1 = nn.Parameter(torch.randn(dim, rank) / math.sqrt(rank))
        self.V1 = nn.Parameter(torch.randn(rank, dim) / math.sqrt(dim))
        self.U2 = nn.Parameter(torch.randn(dim, rank) / math.sqrt(rank))
        self.V2 = nn.Parameter(torch.randn(rank, dim) / math.sqrt(dim))
        self.lowrank_gamma = nn.Parameter(torch.zeros(1))
        self.fan1 = nn.Parameter(torch.randn(dim) / math.sqrt(dim))
        self.fan2 = nn.Parameter(torch.randn(dim) / math.sqrt(dim))
        self.fan_gamma = nn.Parameter(torch.zeros(1))
        self.diag = nn.Parameter(torch.zeros(dim))
        self.pw_boost = nn.Parameter(torch.ones(1))

    def forward(self, x):
        if self.deploy:
            y = self.anchor1(self.dw(x))
            y2 = self.anchor2(self.pw(y))
            return y2 + x
        v = self.boost * x
        for conv, bn in zip(self.dw_branches, self.bn_branches):
            v = v + bn(conv(x))
        v = v + self.bn_d3(self.dw_d3(x))
        y = self.anchor1(v)
        u = self.bn_pw(self.pw_main(y)) + self.bn_pw_zero(self.pw_zero(y))
        u = u + self.lowrank_gamma * (
            torch.einsum("or,brhw->bohw", self.U1 @ self.V1, y)
            + torch.einsum("or,brhw->bohw", self.U2 @ self.V2, y))
        e1 = self.fan1.view(1, -1, 1, 1)
        e2 = self.fan2.view(1, -1, 1, 1)
        u = u + self.fan_gamma * (e1 * (e1 * y).sum(1, keepdim=True)
                                  + e2 * (e2 * y).sum(1, keepdim=True))
        u = u + (self.diag.view(1, -1, 1, 1) + self.pw_boost) * y
        y2 = self.anchor2(u)
        return y2 + x

    def fold(self):
        Kh = 7
        W = None
        b = None
        for conv, bn in zip(self.dw_branches, self.bn_branches):
            Wk, bk = _fold_bn(conv.weight, conv.bias, bn)
            Wk = _pad_to(Wk, Kh, Kh)
            b = bk if b is None else b + bk
            W = Wk if W is None else W + Wk
        Wd3, bd3 = _fold_bn(self.dw_d3.weight, self.dw_d3.bias, self.bn_d3)
        Wd3_full = Wd3.new_zeros(self.dim, 1, Kh, Kh)
        for u in range(3):
            for v in range(3):
                Wd3_full[:, :, 3 + (u - 1) * 2, 3 + (v - 1) * 2] = Wd3[:, :, u, v]
        W = W + Wd3_full
        W = W.clone()
        W[:, :, 3, 3] += self.boost.to(W)
        b = b + bd3

        Wp, bp = _fold_bn(self.pw_main.weight, self.pw_main.bias, self.bn_pw)
        Wz, bz = _fold_bn(self.pw_zero.weight, self.pw_zero.bias, self.bn_pw_zero)
        Wp = Wp + Wz
        dim = self.dim
        Wp = Wp + self.lowrank_gamma.to(Wp) * (
            (self.U1 @ self.V1) + (self.U2 @ self.V2)).view(dim, dim, 1, 1)
        fan = (self.fan1.view(-1, 1) @ self.fan1.view(1, -1)
               + self.fan2.view(-1, 1) @ self.fan2.view(1, -1)).view(dim, dim, 1, 1)
        Wp = Wp + self.fan_gamma.to(Wp) * fan
        idx = torch.arange(dim, device=Wp.device)
        Wp[idx, idx, 0, 0] += self.diag.to(Wp) + self.pw_boost.to(Wp)
        return W, b, Wp, bp + bz

    def switch_to_deploy(self):
        if self.deploy:
            return self
        Wd, bd, Wp, bp = self.fold()
        self.dw = nn.Conv2d(self.dim, self.dim, 7, padding=3, groups=self.dim,
                            bias=True, device=Wd.device, dtype=Wd.dtype)
        self.pw = nn.Conv2d(self.dim, self.dim, 1, bias=True,
                            device=Wp.device, dtype=Wp.dtype)
        with torch.no_grad():
            self.dw.weight.copy_(Wd)
            self.dw.bias.copy_(bd)
            self.pw.weight.copy_(Wp)
            self.pw.bias.copy_(bp)
        for name in ("dw_branches", "bn_branches", "dw_d3", "bn_d3", "boost",
                     "pw_main", "bn_pw", "pw_zero", "bn_pw_zero", "U1", "V1",
                     "U2", "V2", "lowrank_gamma", "fan1", "fan2", "fan_gamma",
                     "diag", "pw_boost"):
            if hasattr(self, name):
                delattr(self, name)
        self.deploy = True
        return self

    def branch_stats(self):
        out = {"boost": self.boost.item() if not self.deploy else 0.0}
        if not self.deploy:
            for i, (conv, bn) in enumerate(zip(self.dw_branches, self.bn_branches)):
                out["dw_k%d" % self.kernels[i]] = conv.weight.norm().item()
            out["dw_d3"] = self.dw_d3.weight.norm().item()
            out["lowrank_gamma"] = self.lowrank_gamma.item()
            out["fan_gamma"] = self.fan_gamma.item()
            out["diag"] = self.diag.norm().item()
            out["pw_boost"] = self.pw_boost.item()
        return out


class LRepLocalBlock(nn.Module):
    """Local refinement: hyperbolic depthwise -> SiLU -> hyperbolic pointwise -> SiLU."""

    def __init__(self, dim, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.dim = dim
        self.dw = LRepDW3(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.pw = LRepPW1x1(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.act(self.dw(x))
        x = self.act(self.pw(x))
        return x

    def switch_to_deploy(self):
        self.dw.switch_to_deploy()
        self.pw.switch_to_deploy()
        return self

    def branch_stats(self):
        return {"dw": self.dw.branch_stats(), "pw": self.pw.branch_stats()}
