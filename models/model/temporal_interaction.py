"""Run7 temporal interaction blocks at S2 and S3.

A block updates the two temporal streams symmetrically: ``a' = a + R`` and
``b' = b - R``.  ``L`` uses only the local symmetric response ``R = W_loc v``.
``E`` adds a Euclidean compressed-KV retrieval aggregate and ``H`` replaces the
aggregate with the three-step Lorentz parallel transport at curvature -1.
The same alpha is used by E and H.

The two interaction stages keep their Conv+BN inference path at deployment:
folding those projections after optimizer updates causes observed FP32 output
drift above 2e-4 through the downstream MCCD-GP/DCR path.  The output
projection(s) are zero initialized so initial outputs equal B; the internal
convolutions and the shared retrieval map use ordinary initialization.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.str_reparam import fold_conv_bn

INTERACTION_MODES = ("local", "euclidean", "hyperbolic")
GROUP_COUNT = 4
GROUP_DIM = 8


def bounded_norm_map(x):
    """b(x) = 2x / sqrt(4 + ||x||^2), with the norm over the last dimension."""
    squared = (x * x).sum(dim=-1, keepdim=True)
    return 2.0 * x * torch.rsqrt(4.0 + squared)


def unit_last_dim(x):
    """Normalize the last dimension to unit length; zero vectors stay zero."""
    return torch.nn.functional.normalize(x, p=2, dim=-1, eps=1e-5)


class ConvBNSiLU(nn.Module):
    """Switchable 1x1 or 3x3 conv + BatchNorm + SiLU."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.SiLU()
        nn.init.kaiming_normal_(
            self.conv.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        if self.bn is not None:
            x = self.bn(self.conv(x))
        else:
            x = self.conv(x)
        return self.activation(x)

    def switch_to_deploy(self):
        if self.bn is None:
            return self
        kernel, bias = fold_conv_bn(self.conv.weight, None, self.bn)
        conv = nn.Conv2d(
            self.conv.in_channels, self.conv.out_channels,
            self.conv.kernel_size, self.conv.stride, self.conv.padding,
            self.conv.dilation, self.conv.groups, bias=True,
            device=self.conv.weight.device, dtype=torch.float32)
        with torch.no_grad():
            conv.weight.copy_(kernel.float())
            conv.bias.copy_(bias.float())
        self.conv = conv
        self.bn = None
        return self


def _group_map(x):
    """B,C=32,H,W -> B,N,4,8 with groups along the last dimension."""
    b, c, h, w = x.shape
    if c != GROUP_COUNT * GROUP_DIM:
        raise ValueError(f"expected {GROUP_COUNT * GROUP_DIM} channels, got {c}")
    return (x.view(b, GROUP_COUNT, GROUP_DIM, h, w)
             .permute(0, 3, 4, 1, 2).reshape(b, h * w, GROUP_COUNT, GROUP_DIM))


def _ungroup_map(x, height, width):
    """B,N,4,8 -> B,32,H,W."""
    b, n, groups, dim = x.shape
    if groups != GROUP_COUNT or dim != GROUP_DIM:
        raise ValueError("unexpected grouped map shape")
    return (x.reshape(b, n, groups * dim)
             .transpose(1, 2).reshape(b, groups * dim, height, width))


class TemporalInteraction(nn.Module):
    """Symmetric two-phase update at one encoder stage (S2: c=32, S3: c=96)."""

    def __init__(self, channels, mode="local"):
        super().__init__()
        if mode not in INTERACTION_MODES:
            raise ValueError(f"unknown interaction mode: {mode!r}")
        if channels not in (32, 96):
            raise ValueError(f"unexpected interaction channels: {channels}")
        self.channels = int(channels)
        self.mode = mode
        self.phi1 = ConvBNSiLU(channels, 32, 1)
        self.phi3 = ConvBNSiLU(3 * 32, 32, 3)
        self.w_loc = nn.Conv2d(32, channels, 1, bias=False)
        nn.init.zeros_(self.w_loc.weight)
        if mode in ("euclidean", "hyperbolic"):
            self.w_m = nn.Conv2d(32, 32, 1, bias=False)
            nn.init.kaiming_normal_(
                self.w_m.weight, mode="fan_out", nonlinearity="relu")
            self.w_ctx = nn.Conv2d(32, channels, 1, bias=False)
            nn.init.zeros_(self.w_ctx.weight)
        else:
            self.w_m = None
            self.w_ctx = None

    def _local(self, a, b):
        fg = self.phi1(torch.cat((a, b), dim=0))
        f, g = fg.chunk(2, dim=0)
        m = 0.5 * (f + g)
        d = f - g
        abs_d = d.abs()
        plus_input = torch.cat((m, abs_d, d), dim=1)
        minus_input = torch.cat((m, abs_d, -d), dim=1)
        both = torch.cat((plus_input, minus_input), dim=0)
        plus, minus = self.phi3(both).chunk(2, dim=0)
        v = 0.5 * (plus - minus)
        return m, v

    def _alpha_and_values(self, m, v):
        height, width = m.shape[-2:]
        n = self.w_m(m)
        v_abs = v.abs()
        n_q = _group_map(n)
        v_q = _group_map(v)
        v_abs_q = _group_map(v_abs)
        n_k = _group_map(F.adaptive_avg_pool2d(n, (8, 8)))
        d_k = _group_map(F.adaptive_avg_pool2d(v, (8, 8)))
        v_abs_k = _group_map(F.adaptive_avg_pool2d(v_abs, (8, 8)))
        p = bounded_norm_map(n_q)
        k = bounded_norm_map(n_k)
        q = unit_last_dim(torch.cat((p, v_abs_q), dim=-1))
        h = unit_last_dim(torch.cat((k, v_abs_k), dim=-1))
        logits = torch.einsum("bngd,bkgd->bgnk", q, h) * 4.0
        alpha = torch.softmax(logits, dim=-1)
        return p, k, d_k, alpha, height, width

    @staticmethod
    def _aggregate_euclidean(alpha, d_k, height, width):
        u = torch.einsum("bgnk,bkgd->bngd", alpha, d_k)
        return _ungroup_map(u, height, width)

    @staticmethod
    def _aggregate_hyperbolic(p, k, d_k, alpha, height, width,
                              curvature=1.0):
        """Three-step parallel transport; matrix form from Run7 plan 4.3.

        ``curvature=1`` is the negative-curvature model.  ``curvature=0``
        collapses every base point to the origin and recovers E.
        """
        kappa = float(curvature)
        if kappa < 0.0 or not math.isfinite(kappa):
            raise ValueError("curvature must be finite and non-negative")
        p_g = p.permute(0, 2, 1, 3).float()
        k_g = k.permute(0, 2, 1, 3).float()
        d_g = d_k.permute(0, 2, 1, 3).float()
        alpha_f = alpha.float()
        scale = math.sqrt(kappa)
        p_g = p_g * scale
        k_g = k_g * scale
        t = torch.sqrt(1.0 + (p_g * p_g).sum(dim=-1))
        s = torch.sqrt(1.0 + (k_g * k_g).sum(dim=-1))
        u_dot = (k_g * d_g).sum(dim=-1)
        v_prime = d_g + (u_dot / (1.0 + s))[..., None] * k_g
        denominator = (
            1.0 + t[..., :, None] * s[..., None, :]
            - torch.einsum("bgnd,bgkd->bgnk", p_g, k_g))
        numerator = (
            torch.einsum("bgnd,bgkd->bgnk", p_g, v_prime)
            - t[..., :, None] * u_dot[..., None, :])
        b_matrix = alpha_f * numerator / denominator
        b_sum = b_matrix.sum(dim=-1)
        s_v = (
            torch.einsum("bgnk,bgkd->bgnd", alpha_f, v_prime)
            + torch.einsum("bgnk,bgkd->bgnd", b_matrix, k_g)
            + b_sum[..., None] * p_g)
        s_0 = (
            torch.einsum("bgnk,bgk->bgn", alpha_f, u_dot)
            + torch.einsum("bgnk,bgk->bgn", b_matrix, s)
            + b_sum * t)
        u_h = s_v - (s_0 / (1.0 + t))[..., None] * p_g
        return _ungroup_map(u_h.permute(0, 2, 1, 3), height, width)

    def forward(self, a, b, mode=None):
        mode = self.mode if mode is None else mode
        if mode not in INTERACTION_MODES:
            raise ValueError(f"unknown interaction mode: {mode!r}")
        m, v = self._local(a, b)
        r = self.w_loc(v)
        if mode != "local":
            if self.w_m is None or self.w_ctx is None:
                raise ValueError("retrieval mode requires E/H interaction weights")
            p, k, d_k, alpha, height, width = self._alpha_and_values(m, v)
            if mode == "euclidean":
                u = self._aggregate_euclidean(alpha, d_k, height, width)
            else:
                u = self._aggregate_hyperbolic(
                    p, k, d_k, alpha, height, width, curvature=1.0)
            r = r + self.w_ctx(u)
        return a + r, b - r

    def switch_to_deploy(self):
        # Keep the Conv+BN inference path for both S2/S3 interactions.
        # Folding phi1/phi3 amplifies rounding by ~1e3 through the downstream
        # MCCD-GP/DCR path on updated weights (observed >2e-4), so these two
        # projections deliberately stay in Conv+BN form at deployment.
        return self
