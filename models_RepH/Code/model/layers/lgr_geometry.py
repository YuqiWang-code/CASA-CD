"""Local Lorentz geometric re-parameterization v2 (RepH v2, 2026-12-12).

Points live on the top branch of q(x) = t^2 - |x|^2 = 1, J = diag(1, -I).
Grouped tensors use the layout [B, G, C, H, W] with C the Lorentz coordinates
(time first) and G a fixed group count (8 groups of 8 spatial dims).

Training uses signed zero-sum 3x3 kernels centred on the pixel.  The plain
mode has one kernel (8 free coefficients); the rep mode has four kernels
(main 8 + horizontal 2 + vertical 2 + diagonal 4 = 16 free coefficients per
group) summed in the tangent bundle.  The fold identity

    u = sum_b boost_spatial(X, Conv(X, K_b));  Y = B_X^{-1} L(u)

shows that the deploy path is one signed 3x3 kernel plus one boost/retraction.
`LGRLocal.to_deploy()` returns the frozen single-kernel module.  The Euclidean
counterparts (ELGR) perform the same kernel algebra without lifting.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


# --------------------------------------------------------------------------- #
# geometry primitives
# --------------------------------------------------------------------------- #
def lift_grouped(z: torch.Tensor) -> torch.Tensor:
    """z: [B,G,d,H,W] -> [B,G,d+1,H,W] on q=1 (grouped lift)."""
    t = torch.sqrt(1.0 + (z * z).sum(dim=2, keepdim=True))
    return torch.cat([t, z], dim=2)


def lift_one(z: torch.Tensor) -> torch.Tensor:
    """z: [B,d,H,W] -> [B,d+1,H,W]."""
    t = torch.sqrt(1.0 + (z * z).sum(dim=1, keepdim=True))
    return torch.cat([t, z], dim=1)


def q_form(X: torch.Tensor) -> torch.Tensor:
    """Minkowski form q(X)=t^2-|x|^2 for [B,G,C,H,W] (C is coordinate dim)."""
    t = X[:, :, :1]
    return t * t - (X[:, :, 1:] ** 2).sum(dim=2, keepdim=True)


def mink_inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """<a,b>_J for [B,G,C,H,W] tensors (C is coordinate dim)."""
    return a[:, :, :1] * b[:, :, :1] - (a[:, :, 1:] * b[:, :, 1:]).sum(dim=2, keepdim=True)


def normalize_future(X: torch.Tensor) -> torch.Tensor:
    """Strict normalisation of a future causal vector (A+B of legal points).

    Raises instead of silently clamping: q must be finite and > 0.  Only
    round-off level values are tolerated (q >= 1e-6)."""
    q = q_form(X)
    if not torch.isfinite(q).all():
        raise FloatingPointError("non-finite q in normalize_future")
    if not torch.isfinite(X).all():
        raise FloatingPointError("non-finite coordinates in normalize_future")
    if float(q.detach().min()) <= 1e-6:
        raise FloatingPointError(f"midpoint is not future causal: min q={float(q.min()):.3e}")
    return X / q.sqrt()


def project_tangent(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """P_X(S) = S - <X,S>_J X (orthogonal projection to T_X H^d)."""
    return S - mink_inner(X, S) * X


def retract(X: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """R_X(V) = sqrt(1+|V|^2) X + V with |V|^2 = -<V,V>_J; returns q=1 points."""
    vv = -mink_inner(V, V)
    return torch.sqrt((1.0 + vv).clamp_min(1e-12)) * X + V


def boost_spatial(X: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    """u = [B_X S]_space for the ambient vector S [B,G,C,H,W] (spatial part only).

    u = w + z * (z.w/(1+t) - s0); this is linear in S for fixed X."""
    z = X[:, :, 1:]
    s0 = S[:, :, :1]
    w = S[:, :, 1:]
    c = (z * w).sum(dim=2, keepdim=True)
    return w + z * (c / (1.0 + X[:, :, :1]) - s0)


def inverse_boost(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Y = B_X^{-1}(0,u) for a unit point Y=(tY,u); returns X + B_X^{-1} H_Y."""
    z = X[:, :, 1:]
    u = Y[:, :, 1:]
    zu = (z * u).sum(dim=2, keepdim=True)
    r = torch.sqrt(1.0 + (u * u).sum(dim=2, keepdim=True))
    zy = u + z * (zu / (1.0 + X[:, :, :1]) + r)
    ty = X[:, :, :1] * r + zu
    return torch.cat([ty, zy], dim=2)


def squared_distance(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Stable d^2 between full unit points (backward safe at zero).

    h = cosh d - 1 = 0.5*(|x-y|^2 - (t_x-t_y)^2); d^2 = 4 asinh^2(sqrt(h/2)),
    Taylor 2h - h^2/3 for small h.
    """
    ds = ((X[:, :, 1:] - Y[:, :, 1:]) ** 2).sum(dim=2, keepdim=True)
    dt = (X[:, :, :1] - Y[:, :, :1]) ** 2
    h = (0.5 * (ds - dt)).clamp_min(0.0)
    small = h < 1e-6
    h_reg = h.clamp_min(1e-6)
    regular = 4.0 * torch.asinh((0.5 * h_reg).sqrt()).square()
    taylor = 2.0 * h - h * h / 3.0
    return torch.where(small, taylor, regular)


def spatial_readout(Y: torch.Tensor) -> torch.Tensor:
    """[B,G,d+1,H,W] -> [B,G*d,H,W] spatial coordinates."""
    return Y[:, :, 1:].reshape(Y.shape[0], -1, Y.shape[3], Y.shape[4])


# --------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------- #
_MAIN_SLOTS = ((1, 0), (1, 2), (0, 1), (2, 1), (0, 0), (0, 2), (2, 0), (2, 2))
_H_SLOTS = ((1, 0), (1, 2))            # (0,-1),(0,+1): same row, left/right
_V_SLOTS = ((0, 1), (2, 1))            # (-1,0),(+1,0): same column, up/down
_DIAG_SLOTS = ((0, 0), (0, 2), (2, 0), (2, 2))


def _zero_sum_kernel(free: torch.Tensor, slots) -> torch.Tensor:
    """Embed free coefficients at `slots` and set the centre to -sum."""
    G = free.shape[0]
    k = free.new_zeros(G, 1, 3, 3)
    for index, (i, j) in enumerate(slots):
        k[:, 0, i, j] = free[:, index]
    k[:, 0, 1, 1] = -k.sum(dim=(2, 3)).reshape(-1)
    return k


def main_kernel(free: torch.Tensor) -> torch.Tensor:
    return _zero_sum_kernel(free, _MAIN_SLOTS)


def h_kernel(free: torch.Tensor) -> torch.Tensor:
    return _zero_sum_kernel(free, _H_SLOTS)


def v_kernel(free: torch.Tensor) -> torch.Tensor:
    return _zero_sum_kernel(free, _V_SLOTS)


def diag_kernel(free: torch.Tensor) -> torch.Tensor:
    return _zero_sum_kernel(free, _DIAG_SLOTS)


def shared_group_conv(X: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Conv2d over [B,G,C,H,W] where one [1,3,3] kernel is shared by all C.

    Batch stays in the conv batch dimension (B is never folded into groups).
    Replicate padding keeps the border coordinates legal.
    """
    B, G, C, H, W = X.shape
    x = X.reshape(B, G * C, H, W)
    k = kernel[:, None].expand(G, C, 1, 3, 3).reshape(G * C, 1, 3, 3)
    y = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k, groups=G * C)
    return y.reshape(B, G, C, H, W)


def fold_kernels(kernels) -> torch.Tensor:
    """Sum branch kernels (same [G,1,3,3] shape) into the deploy kernel."""
    total = None
    for k in kernels:
        total = k if total is None else total + k
    return total


# --------------------------------------------------------------------------- #
# training / deploy modules
# --------------------------------------------------------------------------- #
class LGRLocal(nn.Module):
    """Signed zero-sum local update in H (Lorentz) or E (Euclidean).

    kind: "plain" (8 free coefficients) or "rep" (16 free coefficients).
    rms:  None | "dynamic" | "frozen" (branch geometric-energy scaling).
    dc:   optional fixed-origin radial branch (b per group, init 0).
    euclid: E-LGR (no lift, no retraction).
    """

    def __init__(self, d: int = 8, groups: int = 8, kind: str = "plain",
                 rms: str | None = None, dc: bool = False, euclid: bool = False,
                 tau: float = 1.0, ema: float = 0.1):
        super().__init__()
        assert kind in ("plain", "rep")
        self.groups = groups
        self.dims = d
        self.kind = kind
        self.rms = rms
        self.dc = dc
        self.euclid = euclid
        self.tau = float(tau)
        self.ema = float(ema)
        self.free = nn.ParameterDict()
        self.free["main"] = nn.Parameter(torch.zeros(groups, 8))
        self.nb = 1
        if kind == "rep":
            self.free["h"] = nn.Parameter(torch.zeros(groups, 2))
            self.free["v"] = nn.Parameter(torch.zeros(groups, 2))
            self.free["diag"] = nn.Parameter(torch.zeros(groups, 4))
            self.nb = 4
        if rms is not None:
            self.log_gamma = nn.Parameter(torch.full((groups, self.nb), math.log(math.e - 1.0)))
            self.register_buffer("running_e", torch.zeros(groups, self.nb))
            self.register_buffer("e_ref", torch.zeros(groups, self.nb))
            self.register_buffer("e_count", torch.zeros((), dtype=torch.long))
        if dc:
            self.dc_b = nn.Parameter(torch.zeros(groups))

    # -- kernels ----------------------------------------------------------
    def kernels(self):
        out = [("main", main_kernel(self.free["main"]))]
        if self.kind == "rep":
            out.append(("h", h_kernel(self.free["h"])))
            out.append(("v", v_kernel(self.free["v"])))
            out.append(("diag", diag_kernel(self.free["diag"])))
        return out

    def kernel_parameters(self):
        return [self.free[name] for name, _ in self.kernels()]

    # -- energy statistics -------------------------------------------------
    def _reference_e(self) -> torch.Tensor:
        if self.rms == "dynamic":
            return self.running_e
        return self.e_ref

    def _alphas(self, e: torch.Tensor, gamma: torch.Tensor | None = None) -> torch.Tensor:
        gamma = torch.nn.functional.softplus(self.log_gamma) if gamma is None else gamma
        return gamma / (1.0 + e / (self.tau ** 2)).sqrt()

    # -- forward -----------------------------------------------------------
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        branches = []
        for name, kernel in self.kernels():
            S = shared_group_conv(X, kernel)
            if self.euclid:
                u = S
            else:
                u = boost_spatial(X, S)
            branches.append(u)
        e = torch.stack([(u * u).sum(dim=2).mean(dim=(0, 2, 3)) for u in branches], dim=1)
        if self.rms is None:
            u = sum(branches)
        elif self.rms == "dynamic":
            if self.training:
                alpha = self._alphas(e)
                with torch.no_grad():
                    self.running_e.lerp_(e.detach(), self.ema)
            else:
                alpha = self._alphas(self.running_e)
            u = sum(alpha[:, b].view(1, -1, 1, 1, 1) * branch
                    for b, branch in enumerate(branches))
        else:  # frozen reference energy
            if self.training and int(self.e_count.item()) == 0:
                with torch.no_grad():
                    self.e_ref.copy_(e.detach())
                    self.e_count += 1
            alpha = self._alphas(self._reference_e())
            u = sum(alpha[:, b].view(1, -1, 1, 1, 1) * branch
                    for b, branch in enumerate(branches))
        if self.dc:
            z = X if self.euclid else X[:, :, 1:]
            u = u - self.dc_b.view(1, -1, 1, 1, 1) * z
        if self.euclid:
            return X + u
        return inverse_boost(X, lift_grouped(u))

    # -- deploy -----------------------------------------------------------
    def to_deploy(self) -> "LGRDeploy":
        kernels = [k for _, k in self.kernels()]
        if self.rms is None:
            total = fold_kernels(kernels)
        else:
            alpha = self._alphas(self._reference_e()).detach()
            total = fold_kernels([alpha[:, b].view(-1, 1, 1, 1) * k
                                  for b, k in enumerate(kernels)])
        return LGRDeploy(total.detach().clone(),
                         dc_b=None if not self.dc else self.dc_b.detach().clone(),
                         euclid=self.euclid)


class LGRDeploy(nn.Module):
    """Single signed 3x3 kernel (+ optional DC bias); no training parameters."""

    def __init__(self, kernel: torch.Tensor, dc_b: torch.Tensor | None = None,
                 euclid: bool = False):
        super().__init__()
        self.register_buffer("kernel", kernel.detach().clone())
        self.euclid = euclid
        self.dc = dc_b is not None
        if self.dc:
            self.register_buffer("dc_b", dc_b.detach().clone())

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        S = shared_group_conv(X, self.kernel)
        if self.euclid:
            u = S
        else:
            u = boost_spatial(X, S)
        if self.dc:
            z = X if self.euclid else X[:, :, 1:]
            u = u - self.dc_b.view(1, -1, 1, 1, 1) * z
        if self.euclid:
            return X + u
        return inverse_boost(X, lift_grouped(u))


def build_local(family: str, kind: str, groups: int = 8, d: int = 8,
                rms: str | None = None, dc: bool = False) -> nn.Module | None:
    """Factory: ID returns None (true identity, no parameters)."""
    if kind == "id":
        return None
    return LGRLocal(d=d, groups=groups, kind=kind, rms=rms, dc=dc,
                    euclid=(family == "e"))


def lgr_parameter_count(model: nn.Module) -> int:
    """Trainable LGR kernel/gamma/DC parameters (not deploy buffers)."""
    total = 0
    for module in model.modules():
        if isinstance(module, LGRLocal):
            total += sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total


def lgr_kernel_parameters(model: nn.Module) -> list:
    out = []
    for module in model.modules():
        if isinstance(module, LGRLocal):
            out.extend(module.kernel_parameters())
    return out


# --------------------------------------------------------------------------- #
# RepH v2 arm table (explicit; no string-prefix heuristics)
# --------------------------------------------------------------------------- #
REPH_ARMS = {
    "legacy": None,
    "e-tar-v2-id": dict(family="e", kind="id", rms=None, dc=False, matched_step=False),
    "h-tar-v2-id": dict(family="h", kind="id", rms=None, dc=False, matched_step=False),
    "e-lgr-v2-plain": dict(family="e", kind="plain", rms=None, dc=False, matched_step=False),
    "h-lgr-v2-plain": dict(family="h", kind="plain", rms=None, dc=False, matched_step=False),
    "e-lgr-v2-rep": dict(family="e", kind="rep", rms=None, dc=False, matched_step=False),
    "h-lgr-v2-rep": dict(family="h", kind="rep", rms=None, dc=False, matched_step=False),
    "e-lgr-v2-matchedstep": dict(family="e", kind="rep", rms=None, dc=False, matched_step=True),
    "h-lgr-v2-matchedstep": dict(family="h", kind="rep", rms=None, dc=False, matched_step=True),
    "e-lgr-v2-rep-rms": dict(family="e", kind="rep", rms="dynamic", dc=False, matched_step=False),
    "h-lgr-v2-rep-rms": dict(family="h", kind="rep", rms="dynamic", dc=False, matched_step=False),
    "h-lgr-v2-plain-rms": dict(family="h", kind="plain", rms="dynamic", dc=False, matched_step=False),
    "h-lgr-v2-frozen-rms": dict(family="h", kind="rep", rms="frozen", dc=False, matched_step=False),
    "h-lgr-v2-plain-dc": dict(family="h", kind="plain", rms=None, dc=True, matched_step=False),
    "e-lgr-v2-plain-dc": dict(family="e", kind="plain", rms=None, dc=True, matched_step=False),
}
