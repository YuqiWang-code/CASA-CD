"""Dual-stream hyperbolic prototype retrieval and separation regularizers.

Two independent cross-scale prototype banks (M and Delta) are pooled with the
same guide-derived class weights.  Each stream has its own Q/K/V/O projections,
learnable temperatures and scale bias, and the readout is an even/odd-preserving
gated residual with zero-initialized channel scales.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.dual_tar import RMSNorm


def _feature_regions(x, grid):
    b, c, h, w = x.shape
    if h % grid or w % grid:
        raise ValueError(f"feature map {(h, w)} is not divisible by grid {grid}")
    gh, gw = h // grid, w // grid
    return x.reshape(b, c, grid, gh, grid, gw).permute(0, 2, 4, 3, 5, 1).reshape(
        b, grid * grid, gh * gw, c)


def class_weights(prob, grid, eps=1e-6):
    """Cell/class normalized pooling weights and support from a guide map."""
    positive = _feature_regions(prob, grid)[..., 0]
    memberships = torch.stack((positive, 1.0 - positive), dim=2)
    weights = (memberships + eps).square()
    weights = weights / weights.sum(dim=-1, keepdim=True)
    support = (weights * memberships.square()).sum(dim=-1).flatten(1).clamp_min(eps)
    return weights, support


def pool_features(x, weights, grid):
    regions = _feature_regions(x, grid)
    return torch.einsum("brtp,brpc->brtc", weights, regions).flatten(1, 2)


def lift(v):
    """Tangent vector -> upper sheet Lorentz point (time first)."""
    n2 = (v * v).sum(dim=-1, keepdim=True)
    return torch.cat((torch.sqrt(1.0 + n2), v), dim=-1)


def acosh1p_sq(z):
    """Square of arcosh(1 + z), stable near z=0."""
    z = z.clamp_min(0.0)
    zc = z.clamp_min(1e-12)
    large = torch.log1p(zc + torch.sqrt(zc * (zc + 2.0))).pow(2)
    small = 2.0 * z - z.pow(2) / 3.0 + 4.0 * z.pow(3) / 45.0 - z.pow(4) / 35.0
    return torch.where(z < 1.0e-3, small, large)


def acosh1p_dist(z):
    """arcosh(1 + z), with a tiny floor to keep backward finite at z=0."""
    return torch.sqrt(acosh1p_sq(z.clamp_min(1.0e-6)))


def geodesic_sq(q_geom, k_geom):
    """Squared Lorentz geodesic distance between two hyperboloid point tensors."""
    q0, k0 = q_geom[..., 0], k_geom[..., 0]
    qs, ks = q_geom[..., 1:], k_geom[..., 1:]
    inner = (
        -q0.unsqueeze(-1) * k0.permute(0, 2, 1).unsqueeze(1)
        + torch.einsum("bphd,bqhd->bphq", qs, ks)
    )
    return acosh1p_sq((-inner - 1.0).clamp_min(0.0))


def paired_geometry_losses(u_m, u_d, radius, margin):
    """Tangent orthogonality and fixed-radius hyperbolic separation losses."""
    cos = (u_m * u_d).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    orth = cos.pow(2).mean()
    cosh_sq = math.cosh(radius) ** 2
    sinh_sq = math.sinh(radius) ** 2
    cosh_d = (cosh_sq - sinh_sq * cos).clamp_min(1.0 + 1e-6)
    dist = acosh1p_dist(cosh_d - 1.0)
    sep = F.relu(margin - dist).pow(2).mean()
    return orth, sep, cos, dist


def _inverse_softplus(value):
    return value if value > 20.0 else math.log(math.expm1(value))


class DualStreamContext(nn.Module):
    """Two-bank hyperbolic attention context with geometry regularizers."""

    def __init__(self, channels=64, heads=1, qk_dim=32, grid_sizes=(8, 4, 4, 4),
                 temp_init=0.5, guide_input="abs", sep_margin=0.5,
                 sep_radius=1.0, eps=1e-6, collect_diag=True):
        super().__init__()
        if heads < 1 or qk_dim % heads:
            raise ValueError("qk_dim must be divisible by heads")
        if temp_init <= 0.0:
            raise ValueError("temp_init must be positive")
        if guide_input not in ("abs", "raw"):
            raise ValueError(f"unknown guide_input: {guide_input}")
        if sep_radius <= 0.0 or sep_margin < 0.0 or sep_margin >= 2.0 * sep_radius:
            raise ValueError("require sep_radius > 0 and 0 <= sep_margin < 2 * sep_radius")

        self.channels = channels
        self.heads = heads
        self.qk_dim = qk_dim
        self.head_dim = qk_dim // heads
        self.grid_sizes = tuple(grid_sizes)
        self.temp_init = temp_init
        self.guide_input = guide_input
        self.sep_margin = sep_margin
        self.sep_radius = sep_radius
        self.eps = eps
        self.collect_diag = collect_diag
        self.tokens_per_scale = tuple(2 * g * g for g in self.grid_sizes)

        self.norm_m = nn.ModuleList(
            [RMSNorm(channels, eps=eps) for _ in self.grid_sizes])
        self.norm_d = nn.ModuleList(
            [RMSNorm(channels, eps=eps) for _ in self.grid_sizes])
        self.guide = nn.Conv2d(channels, 1, 1)

        for stream in ("m", "d"):
            setattr(self, f"proj_q_{stream}", nn.Conv2d(channels, qk_dim, 1, bias=False))
            setattr(self, f"proj_k_{stream}", nn.Conv2d(channels, qk_dim, 1, bias=False))
            setattr(self, f"proj_v_{stream}", nn.Conv2d(channels, qk_dim, 1, bias=False))
            setattr(self, f"proj_o_{stream}", nn.Conv2d(qk_dim, channels, 1, bias=False))
            gate = nn.Conv2d(channels + qk_dim + 2, heads, 1, bias=False)
            nn.init.zeros_(gate.weight)
            setattr(self, f"gate_{stream}", gate)
            setattr(
                self, f"raw_temperature_{stream}",
                nn.Parameter(torch.full((heads,), _inverse_softplus(temp_init))),
            )
            setattr(
                self, f"scale_log_temperature_{stream}",
                nn.Parameter(torch.zeros(len(self.grid_sizes), heads)),
            )
            setattr(
                self, f"scale_bias_{stream}",
                nn.Parameter(torch.zeros(heads, len(self.grid_sizes), len(self.grid_sizes))),
            )
            setattr(
                self, f"gamma_{stream}",
                nn.Parameter(torch.zeros(len(self.grid_sizes), channels)),
            )
        self.last_diag = {}

    def _position(self, h, w, device, dtype):
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((gx, gy), dim=0).unsqueeze(0)

    def _bias_tokens(self, bias, query_scale):
        parts = [
            bias[:, source, query_scale].unsqueeze(1).expand(self.heads, n)
            for source, n in enumerate(self.tokens_per_scale)
        ]
        return torch.cat(parts, dim=1)

    def _attend(self, stream, inputs, normalized, prototypes, support):
        b, n, _ = prototypes.shape
        qk_dim = self.qk_dim
        proj_k = getattr(self, f"proj_k_{stream}")
        proj_v = getattr(self, f"proj_v_{stream}")
        proj_q = getattr(self, f"proj_q_{stream}")
        proj_o = getattr(self, f"proj_o_{stream}")
        gate_conv = getattr(self, f"gate_{stream}")
        gamma = getattr(self, f"gamma_{stream}")
        raw_temp = getattr(self, f"raw_temperature_{stream}")
        scale_log_temp = getattr(self, f"scale_log_temperature_{stream}")
        scale_bias = getattr(self, f"scale_bias_{stream}")

        k = F.linear(prototypes, proj_k.weight[:, :, 0, 0]).reshape(
            b, n, self.heads, self.head_dim)
        k = lift(k / math.sqrt(self.head_dim))
        v = F.linear(prototypes, proj_v.weight[:, :, 0, 0]).reshape(
            b, n, self.heads, self.head_dim)
        support_log = torch.log(support.clamp_min(self.eps))

        outputs, entropies, gate_means = [], [], []
        for r, (residual, xhat) in enumerate(zip(inputs, normalized)):
            h, w = xhat.shape[-2:]
            p = h * w
            q = F.linear(
                xhat.permute(0, 2, 3, 1), proj_q.weight[:, :, 0, 0]
            ).reshape(b, p, self.heads, self.head_dim)
            q = lift(q / math.sqrt(self.head_dim))
            d_sq = geodesic_sq(q, k)
            tau = F.softplus(raw_temp).clamp_min(1e-8) * torch.exp(scale_log_temp[r])
            logits = -d_sq / (2.0 * tau.view(1, 1, self.heads, 1).pow(2))
            logits = logits + support_log.view(b, 1, 1, n)
            logits = logits + self._bias_tokens(scale_bias, r).view(1, 1, self.heads, n)
            alpha = torch.softmax(logits, dim=-1)
            h_tokens = torch.einsum("bphq,bqhd->bphd", alpha, v)
            h_map = h_tokens.reshape(b, p, qk_dim).transpose(1, 2).reshape(
                b, qk_dim, h, w)
            centered = h_map - h_map.mean(dim=(2, 3), keepdim=True)
            position = self._position(h, w, xhat.device, xhat.dtype).expand(
                xhat.shape[0], -1, -1, -1)
            gate_map = torch.sigmoid(gate_conv(torch.cat(
                (xhat.abs(), h_map.abs(), position), dim=1)))
            gate_full = (gate_map.repeat_interleave(self.head_dim, dim=1)
                         if self.heads > 1 else gate_map)
            update = proj_o(centered * gate_full)
            outputs.append(residual + gamma[r].view(1, self.channels, 1, 1) * update)
            if self.collect_diag:
                with torch.no_grad():
                    entropies.append(
                        (-(alpha * alpha.clamp_min(1e-12).log()).sum(-1)).mean().item())
                    gate_means.append(gate_map.mean().item())
        return outputs, entropies, gate_means

    def forward(self, m_list, delta_list, return_aux=False):
        if len(m_list) != len(self.grid_sizes) or len(delta_list) != len(self.grid_sizes):
            raise ValueError("DualStreamContext expects four scales")
        m_hat_list, d_hat_list = [], []
        guide_logits, support_list, weights_list = [], [], []
        proto_m_list, proto_d_list = [], []

        for i, (m, d, grid) in enumerate(zip(m_list, delta_list, self.grid_sizes)):
            m_hat = self.norm_m[i](m)
            d_hat = self.norm_d[i](d)
            m_hat_list.append(m_hat)
            d_hat_list.append(d_hat)
            guide_in = d_hat.abs() if self.guide_input == "abs" else d_hat
            logit = self.guide(guide_in)
            guide_logits.append(logit)
            weights, support = class_weights(torch.sigmoid(logit), grid, self.eps)
            weights_list.append(weights)
            support_list.append(support)
            proto_m_list.append(pool_features(m_hat, weights, grid))
            proto_d_list.append(pool_features(d_hat, weights, grid))

        proto_m = torch.cat(proto_m_list, dim=1)
        proto_d = torch.cat(proto_d_list, dim=1)
        support = torch.cat(support_list, dim=1).clamp_min(self.eps)

        m_out, ent_m, gate_m = self._attend(
            "m", m_list, m_hat_list, proto_m, support)
        d_out, ent_d, gate_d = self._attend(
            "d", delta_list, d_hat_list, proto_d, support)

        geo_m = []
        geo_d = []
        for m_hat, d_hat, weights, grid in zip(
                m_hat_list, d_hat_list, weights_list, self.grid_sizes):
            detached = weights.detach()
            geo_m.append(pool_features(m_hat, detached, grid))
            geo_d.append(pool_features(d_hat, detached, grid))
        u_m = torch.cat(geo_m, dim=1)
        u_d = torch.cat(geo_d, dim=1)
        u_m = u_m / u_m.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        u_d = u_d / u_d.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        orth, sep, cos, dist = paired_geometry_losses(
            u_m, u_d, self.sep_radius, self.sep_margin)

        if self.collect_diag:
            with torch.no_grad():
                tau_m = F.softplus(self.raw_temperature_m).detach()
                tau_d = F.softplus(self.raw_temperature_d).detach()
                support_entropy = -(support * support.log()).sum(-1).mean()
                self.last_diag = {
                    "cos2_mean": float(cos.pow(2).mean()),
                    "sep_dist_mean": float(dist.mean()),
                    "sep_violation_frac": float((dist < self.sep_margin).float().mean()),
                    "support_entropy": float(support_entropy),
                    "support_mean": float(support.mean()),
                    "tau_m": [float(x) for x in tau_m],
                    "tau_d": [float(x) for x in tau_d],
                    "attention_entropy_m": float(sum(ent_m) / max(len(ent_m), 1)),
                    "attention_entropy_d": float(sum(ent_d) / max(len(ent_d), 1)),
                    "gate_mean_m": float(sum(gate_m) / max(len(gate_m), 1)),
                    "gate_mean_d": float(sum(gate_d) / max(len(gate_d), 1)),
                    "gamma_norm_m": [float(self.gamma_m[i].detach().norm())
                                     for i in range(len(self.grid_sizes))],
                    "gamma_norm_d": [float(self.gamma_d[i].detach().norm())
                                     for i in range(len(self.grid_sizes))],
                    "prototype_norm_m": float(proto_m.detach().norm(dim=-1).mean()),
                    "prototype_norm_d": float(proto_d.detach().norm(dim=-1).mean()),
                }

        auxiliary = None
        if return_aux:
            auxiliary = {
                "guide_logits": tuple(guide_logits),
                "dual_geom": {
                    "orth": orth,
                    "sep": sep,
                    "cos2_mean": cos.pow(2).mean().detach(),
                    "sep_dist_mean": dist.mean().detach(),
                    "sep_violation_frac": (dist < self.sep_margin).float().mean().detach(),
                    "support_entropy": (-(support * support.log()).sum(-1).mean()).detach(),
                },
            }
        return m_out, d_out, auxiliary

    def diagnostics(self):
        return dict(self.last_diag)


class DualStreamFusion(nn.Module):
    """Per-scale 1x1 fusion of the two context outputs into decoder channels."""

    def __init__(self, dim=64, scales=4):
        super().__init__()
        self.scales = scales
        self.fuse = nn.ModuleList(
            [nn.Conv2d(2 * dim, dim, 1, bias=False) for _ in range(scales)])

    def forward(self, m_list, d_list):
        return [conv(torch.cat((m, d), dim=1))
                for conv, m, d in zip(self.fuse, m_list, d_list)]
