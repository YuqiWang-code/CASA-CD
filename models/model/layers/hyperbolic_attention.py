"""Hyperbolic paired-prototype attention for DualStream-Run3 (GHPA-R3).

Complete spatial queries (M) attend over eight learnable change/no-change
prototype pairs (K, P+, P-) per scale.  Distances are Lorentz inner products
with fixed curvature -1 and fixed temperature 0.16.  Run3 adds per-scale
learnable projection scales (A2), equal-radius prototype anchors, per-scale
evidence affine calibration, and direct evidence supervision.  The returned
evidence values are calibrated evidence logits.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.dual_tar import RMSNorm


def lorentz_lift(vector):
    """Map spatial coordinates (..., D) onto the curvature -1 hyperboloid."""
    first = torch.sqrt(1.0 + vector.pow(2).sum(dim=-1, keepdim=True))
    return torch.cat((first, vector), dim=-1)


def lorentz_distance(first, second):
    """H(x, y) = -<x, y>_L = x0*y0 - vec(x).vec(y), so H >= 1."""
    return (first[..., 0] * second[..., 0]
            - (first[..., 1:] * second[..., 1:]).sum(dim=-1))


class HyperbolicPairedAttention(nn.Module):
    """Four-scale paired-prototype hyperbolic attention."""

    def __init__(self, channels=64, dim=16, groups=8, scales=4,
                 temperature=0.16, init_variance=1.0 / 16.0,
                 collect_diag=False):
        super().__init__()
        if channels <= 0 or dim <= 0 or groups <= 0 or scales != 4:
            raise ValueError("invalid HyperbolicPairedAttention configuration")
        if temperature <= 0 or init_variance <= 0:
            raise ValueError("temperature and init_variance must be positive")
        self.channels = channels
        self.dim = dim
        self.groups = groups
        self.scales = scales
        self.temperature = float(temperature)
        self.init_variance = float(init_variance)
        self.collect_diag = bool(collect_diag)

        self.norm_m = nn.ModuleList([RMSNorm(channels) for _ in range(scales)])
        self.norm_d = nn.ModuleList([RMSNorm(channels) for _ in range(scales)])
        self.proj_m = nn.Conv2d(channels, dim, 1, bias=False)
        self.proj_d = nn.Conv2d(channels, dim, 1, bias=False)
        self.anchors = nn.Parameter(torch.empty(scales, groups, 3, dim))
        nn.init.normal_(self.anchors, mean=0.0, std=math.sqrt(init_variance))
        # A log-radius keeps the learned radius strictly positive and makes
        # the initial radius exp(0) = 1 match the equal-radius Run3 design.
        self.anchor_log_radius = nn.Parameter(torch.zeros(scales))
        self.evidence_log_scale = nn.Parameter(
            torch.full((scales,), math.log(2.0)))
        self.evidence_bias = nn.Parameter(torch.zeros(scales))
        self.proj_log_scale = nn.Parameter(
            torch.full((scales, 2), math.log(0.25)))
        self.guide = nn.Conv2d(channels, 1, 1)
        self.last_diag = {}

    def _project(self, m_list, d_list):
        for index in range(self.scales):
            m_hat = self.norm_m[index](m_list[index])
            d_hat = self.norm_d[index](d_list[index])
            # Geometry is evaluated at full float32 precision.
            scale = torch.exp(self.proj_log_scale[index].float())
            u = self.proj_m(m_hat.float()) * scale[0]
            v = self.proj_d(d_hat.float()).abs() * scale[1]
            yield index, m_hat, d_hat, u, v

    def forward(self, m_list, d_list, return_aux=True):
        if len(m_list) != self.scales or len(d_list) != self.scales:
            raise ValueError("HyperbolicPairedAttention expects four scales")
        evidence = []
        guide_logits = []
        diag_entropy, diag_abs = [], []

        for index, m_hat, d_hat, u, v in self._project(m_list, d_list):
            batch, _, height, width = u.shape
            tokens = height * width

            q = lorentz_lift(u.flatten(2).transpose(1, 2))  # B, N, D+1
            x = lorentz_lift(v.flatten(2).transpose(1, 2))   # B, N, D+1
            raw_anchors = self.anchors[index].float()
            directions = raw_anchors / raw_anchors.norm(
                dim=-1, keepdim=True).clamp_min(1e-8)
            radius = torch.exp(self.anchor_log_radius[index].float())
            anchors = lorentz_lift(directions * radius)  # G, 3, D+1
            keys = anchors[:, 0]                             # G, D+1
            positive = anchors[:, 1]
            negative = anchors[:, 2]

            # H(Q, K): B, N, G
            qk = (q[..., :1] * keys[:, 0].view(1, 1, -1)
                  - torch.einsum("bnd,gd->bng", q[..., 1:], keys[:, 1:]))
            logits = -(qk - 1.0) / self.temperature
            attention = torch.softmax(logits, dim=-1)

            # H(X, P+/-): B, N, G
            xp_plus = (x[..., :1] * positive[:, 0].view(1, 1, -1)
                       - torch.einsum("bnd,gd->bng", x[..., 1:], positive[:, 1:]))
            xp_minus = (x[..., :1] * negative[:, 0].view(1, 1, -1)
                        - torch.einsum("bnd,gd->bng", x[..., 1:], negative[:, 1:]))
            contrast = (xp_minus - xp_plus) / (xp_minus + xp_plus).clamp_min(1e-6)
            value = (attention * contrast).sum(dim=-1)
            evidence_logit = (
                torch.exp(self.evidence_log_scale[index].float()) * value
                + self.evidence_bias[index].float())
            evidence.append(evidence_logit.view(batch, 1, height, width))

            if return_aux and self.guide is not None:
                guide_logits.append(self.guide(d_hat.abs()))

            if self.collect_diag:
                with torch.no_grad():
                    entropy = -(attention * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
                    diag_entropy.append(float(entropy.mean()))
                    diag_abs.append(float(evidence[-1].abs().mean()))

        auxiliary = {}
        if return_aux:
            auxiliary["evidence_logits"] = tuple(evidence)
            if guide_logits:
                auxiliary["guide_logits"] = tuple(guide_logits)
        if self.collect_diag:
            self.last_diag = {
                "attention_entropy": tuple(diag_entropy),
                "evidence_abs_mean": tuple(diag_abs),
                "anchors": int(self.anchors.numel()),
            }
        return evidence, auxiliary

    def switch_to_deploy(self):
        """The training-only area guide is removed for deployment."""
        self.guide = None
        return self

    def diagnostics(self):
        return dict(self.last_diag)
