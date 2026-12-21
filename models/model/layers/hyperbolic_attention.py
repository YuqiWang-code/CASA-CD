"""Hyperbolic paired-prototype attention for DualStream-Run4 (GHPA-R4).

Four-scale content/difference streams attend over eight learnable prototype
pairs (K, P+, P-) per scale.  Content weights use the stable geodesic-distance
score ``G(H)=0.5*acosh(H)^2`` at fixed curvature -1 and temperature 0.16.
Positive and negative paired evidence are weighted separately; their relative
radius ``r_att`` (the same local difference-strength radius used by MCCD-GP)
enters through the exact expansion ``e = 0.75 e0 + 0.25 (2 delta - 1) T`` with
``delta = r_att^2/2``.  Only a content distance and paired inner products are
needed in deployment.  The training-only area guide is unchanged and removed
by ``switch_to_deploy``.
"""
import math

import torch
import torch.nn as nn

from model.dual_tar import RMSNorm


def lorentz_lift(vector):
    """Map spatial coordinates (..., D) onto the curvature -1 hyperboloid."""
    first = torch.sqrt(1.0 + vector.pow(2).sum(dim=-1, keepdim=True))
    return torch.cat((first, vector), dim=-1)


def lorentz_distance(first, second):
    """H(x, y) = -<x, y>_L = x0*y0 - vec(x).vec(y), so H >= 1."""
    return (first[..., 0] * second[..., 0]
            - (first[..., 1:] * second[..., 1:]).sum(dim=-1))


def geodesic_content_score(inner):
    """Return G(H) = 0.5 * arcosh(H)^2 for H >= 1 without unstable slopes.

    Near H = 1, ``G(1+x) = x - x^2/6 + O(x^3)`` is evaluated through the
    second-order branch.  The regular ``arcosh`` branch clamps its input to
    ``1 + 1e-4`` so the unselected branch also has a finite derivative.
    """
    x = (inner - 1.0).clamp_min(0.0)
    safe_x = x.clamp_min(1e-4)
    regular = 0.5 * torch.acosh(1.0 + safe_x).square()
    small = x - x.square() / 6.0
    return torch.where(x < 1e-4, small, regular)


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
        # the initial radius exp(0) = 1 match the equal-radius design.
        self.anchor_log_radius = nn.Parameter(torch.zeros(scales))
        self.evidence_log_scale = nn.Parameter(
            torch.full((scales,), math.log(2.0)))
        self.evidence_bias = nn.Parameter(torch.zeros(scales))
        self.proj_log_scale = nn.Parameter(
            torch.full((scales, 2), math.log(0.25)))
        self.guide = nn.Conv2d(channels, 1, 1)
        self.last_diag = {}

    @staticmethod
    def _radius_map(radii, index, batch, height, width, reference):
        if radii is None:
            radius = reference.new_ones((batch, 1, height, width))
        else:
            value = radii[index]
            if isinstance(value, (int, float)):
                radius = reference.new_full((batch, 1, height, width),
                                            float(value))
            else:
                radius = value.float()
                if radius.shape != (batch, 1, height, width):
                    radius = radius.expand(batch, 1, height, width)
        return radius

    def _project(self, m_list, d_list, radii):
        for index in range(self.scales):
            m_hat = self.norm_m[index](m_list[index])
            d_hat = self.norm_d[index](d_list[index])
            # Geometry is evaluated at full float32 precision.
            scale = torch.exp(self.proj_log_scale[index].float())
            batch, _, height, width = m_hat.shape
            radius = self._radius_map(
                radii, index, batch, height, width, m_hat)
            u = self.proj_m(m_hat.float()) * scale[0]
            v = self.proj_d(d_hat.float()).abs() * scale[1] * radius
            yield index, d_hat, u, v, radius

    def forward(self, m_list, d_list, radii=None, return_aux=True,
                return_controls=False):
        """Compute four-scale evidence; evaluation controls are optional.

        ``evidence_net`` and the separate positive/negative control maps are
        only used by the validation calibration candidates.  Keeping them
        behind ``return_controls`` avoids extra tensors and arithmetic in
        normal training and test forwards.
        """
        if len(m_list) != self.scales or len(d_list) != self.scales:
            raise ValueError("HyperbolicPairedAttention expects four scales")
        evidence = []
        evidence_control = []
        evidence_net = []
        guide_logits = []
        diag_entropy, diag_abs = [], []

        for index, d_hat, u, v, radius in self._project(m_list, d_list, radii):
            batch, _, height, width = u.shape
            tokens = height * width

            q = lorentz_lift(u.flatten(2).transpose(1, 2))  # B, N, D+1
            x = lorentz_lift(v.flatten(2).transpose(1, 2))   # B, N, D+1
            raw_anchors = self.anchors[index].float()
            directions = raw_anchors / raw_anchors.norm(
                dim=-1, keepdim=True).clamp_min(1e-8)
            anchor_radius = torch.exp(self.anchor_log_radius[index].float())
            anchors = lorentz_lift(directions * anchor_radius)  # G, 3, D+1
            keys = anchors[:, 0]                             # G, D+1
            positive = anchors[:, 1]
            negative = anchors[:, 2]

            # H(Q, K): B, N, G.  Content weights use geodesic distance squared.
            qk = (q[..., :1] * keys[:, 0].view(1, 1, -1)
                  - torch.einsum("bnd,gd->bng", q[..., 1:], keys[:, 1:]))
            content_score = geodesic_content_score(qk)
            logits = -content_score / self.temperature
            attention = torch.softmax(logits, dim=-1)

            # H(X, P+/-): B, N, G
            xp_plus = (x[..., :1] * positive[:, 0].view(1, 1, -1)
                       - torch.einsum("bnd,gd->bng", x[..., 1:], positive[:, 1:]))
            xp_minus = (x[..., :1] * negative[:, 0].view(1, 1, -1)
                        - torch.einsum("bnd,gd->bng", x[..., 1:], negative[:, 1:]))
            contrast = (xp_minus - xp_plus) / (xp_minus + xp_plus).clamp_min(1e-6)
            gamma = torch.exp(self.evidence_log_scale[index].float())
            value = gamma * contrast + self.evidence_bias[index].float()

            # The ordinary positive/negative partial sums are expanded into
            # e0 = V+ - V- (one signed linear form) and T = V+ + V- = sum
            # alpha*|value| so v = 0 does not truncate two ReLU gradients.
            control = (attention * value).sum(dim=-1)       # V+ - V- = e0
            total = (attention * value.abs()).sum(dim=-1)   # V+ + V- = T
            radius_flat = radius.reshape(batch, 1, tokens).transpose(1, 2)
            radius_flat = radius_flat.squeeze(-1)           # B, N
            delta = 0.5 * radius_flat.square()
            coefficient = 2.0 * delta - 1.0
            final_value = 0.75 * control + 0.25 * coefficient * total

            evidence.append(final_value.view(batch, 1, height, width))
            if return_controls:
                net_value = 0.75 * control + 0.25 * coefficient * control.abs()
                evidence_control.append(control.view(batch, 1, height, width))
                evidence_net.append(net_value.view(batch, 1, height, width))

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
            if return_controls:
                auxiliary["evidence_control_logits"] = tuple(evidence_control)
                auxiliary["evidence_net_logits"] = tuple(evidence_net)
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
