"""Hyperbolic prototype attention for DualStream-Run5.

Two attention formulas are retained for the Run5 arms:

``HyperbolicPairedAttention``
    The Run4 GHPA-R4 formula kept by ``R4_SUP``: eight geodesic content
    prototypes select a group, and each group has a paired positive/negative
    contrast with Run4 shared radius and evidence affine transform.

``HyperbolicJointAttention``
    The Run5 joint retrieval formula used by ``TIED`` and ``ALL``.  Every
    location competes over the 8 groups x 2 classes plus one parameter-free
    neutral option (17-way normalisation) with weights ``1 / (m_g * h_g)``.
    Readout weights are fixed to ``+4`` (positive), ``-4`` (negative) and
    ``0`` (neutral).  ``ALL`` stores free spatial coordinates for every
    prototype; ``TIED`` stores free content keys and free paired difference
    directions with one shared log-radius per (scale, group) pair.

Both formulas keep the two-stream RMSNorm/projection front end, the optional
training-only area guide, and the fixed curvature -1 Lorentz geometry.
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
    """H(x, y) = x0*y0 - vec(x).vec(y) = cosh(d_H(x, y)) >= 1."""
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
    """Run4 GHPA-R4 paired-prototype hyperbolic attention (R4_SUP arm)."""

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
        # Run4 keeps one shared learned radius per scale for all three
        # anchor roles.  Initial exp(0) = 1 preserves the equal-radius design.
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
            return reference.new_ones((batch, 1, height, width))
        value = radii[index]
        if isinstance(value, (int, float)):
            return reference.new_full((batch, 1, height, width), float(value))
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

    def forward(self, m_list, d_list, radii=None, return_aux=True):
        """Return four-scale GHPA-R4 evidence and optional auxiliary data."""
        if len(m_list) != self.scales or len(d_list) != self.scales:
            raise ValueError("HyperbolicPairedAttention expects four scales")
        evidence = []
        guide_logits = []
        diag_entropy, diag_abs = [], []

        for index, d_hat, u, v, radius in self._project(m_list, d_list, radii):
            batch, _, height, width = u.shape

            q = lorentz_lift(u.flatten(2).transpose(1, 2))  # B, N, D+1
            x = lorentz_lift(v.flatten(2).transpose(1, 2))   # B, N, D+1
            raw_anchors = self.anchors[index].float()
            directions = raw_anchors / raw_anchors.norm(
                dim=-1, keepdim=True).clamp_min(1e-8)
            anchor_radius = torch.exp(self.anchor_log_radius[index].float())
            anchors = lorentz_lift(directions * anchor_radius)  # G, 3, D+1
            keys = anchors[:, 0]
            positive = anchors[:, 1]
            negative = anchors[:, 2]

            qk = (q[..., :1] * keys[:, 0].view(1, 1, -1)
                  - torch.einsum("bnd,gd->bng", q[..., 1:], keys[:, 1:]))
            content_score = geodesic_content_score(qk)
            logits = -content_score / self.temperature
            attention = torch.softmax(logits, dim=-1)

            xp_plus = (x[..., :1] * positive[:, 0].view(1, 1, -1)
                       - torch.einsum("bnd,gd->bng", x[..., 1:], positive[:, 1:]))
            xp_minus = (x[..., :1] * negative[:, 0].view(1, 1, -1)
                        - torch.einsum("bnd,gd->bng", x[..., 1:], negative[:, 1:]))
            contrast = (xp_minus - xp_plus) / (xp_minus + xp_plus).clamp_min(1e-6)
            gamma = torch.exp(self.evidence_log_scale[index].float())
            value = gamma * contrast + self.evidence_bias[index].float()

            control = (attention * value).sum(dim=-1)
            total = (attention * value.abs()).sum(dim=-1)
            radius_flat = radius.reshape(batch, height * width)
            delta = 0.5 * radius_flat.square()
            coefficient = 2.0 * delta - 1.0
            final_value = 0.75 * control + 0.25 * coefficient * total
            evidence.append(final_value.view(batch, 1, height, width))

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


class HyperbolicJointAttention(nn.Module):
    r"""Run5 joint 17-way hyperbolic prototype retrieval (TIED / ALL arms).

    For every scale and query location the model forms

        m_g = H(Q, K_g), h_g^+ = H(X, P_g^+), h_g^- = H(X, P_g^-)

    with curvature -1 inner products clamped below at 1.  The positive and
    negative joint candidates and a parameter-free neutral candidate share a
    single normalisation:

        a_g^\pm = 1 / (m_g h_g^\pm),  Z = 1 + sum_g (a_g^+ + a_g^-)

        e_s = 4 * sum_g (a_g^+ - a_g^-) / Z

    ``e_s`` is bilinearly upsampled and averaged over the four scales.  No
    temperature, evidence gain, evidence bias, or affine post-processing is
    applied.  In ``ALL`` mode every prototype's spatial coordinates are free
    (direction and radius are jointly optimised).  In ``TIED`` mode content
    keys are free, each positive/negative prototype is normalised each forward
    and scaled by a shared per-(scale, group) learned radius.
    """

    def __init__(self, channels=64, dim=16, groups=8, scales=4,
                 tied_radius=False, init_variance=1.0 / 16.0,
                 collect_diag=False):
        super().__init__()
        if channels <= 0 or dim <= 0 or groups <= 0 or scales != 4:
            raise ValueError("invalid HyperbolicJointAttention configuration")
        if init_variance <= 0:
            raise ValueError("init_variance must be positive")
        self.channels = channels
        self.dim = dim
        self.groups = groups
        self.scales = scales
        self.tied_radius = bool(tied_radius)
        self.init_variance = float(init_variance)
        self.collect_diag = bool(collect_diag)

        self.norm_m = nn.ModuleList([RMSNorm(channels) for _ in range(scales)])
        self.norm_d = nn.ModuleList([RMSNorm(channels) for _ in range(scales)])
        self.proj_m = nn.Conv2d(channels, dim, 1, bias=False)
        self.proj_d = nn.Conv2d(channels, dim, 1, bias=False)

        # Keep the RNG consumption order identical for TIED and ALL so that
        # equal seeds produce identical projections, keys and paired anchors
        # (the plan requires their initial forward passes to coincide).
        initial = torch.empty(scales, groups, 3, dim)
        nn.init.normal_(initial, mean=0.0, std=math.sqrt(init_variance))
        initial = initial / initial.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if self.tied_radius:
            self.content_keys = nn.Parameter(initial[:, :, 0, :].clone())
            self.diff_directions = nn.Parameter(initial[:, :, 1:, :].clone())
            # One log-radius per (scale, group), shared by P_g^+ and P_g^-.
            self.diff_log_radius = nn.Parameter(torch.zeros(scales, groups))
        else:
            self.prototypes = nn.Parameter(initial)
        self.proj_log_scale = nn.Parameter(
            torch.full((scales, 2), math.log(0.25)))
        self.guide = nn.Conv2d(channels, 1, 1)
        self.last_diag = {}

    @staticmethod
    def _radius_map(radii, index, batch, height, width, reference):
        if radii is None:
            return reference.new_ones((batch, 1, height, width))
        value = radii[index]
        if isinstance(value, (int, float)):
            return reference.new_full((batch, 1, height, width), float(value))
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

    def _prototypes(self, index):
        if self.tied_radius:
            keys = self.content_keys[index].float()
            directions = self.diff_directions[index].float()
            directions = directions / directions.norm(
                dim=-1, keepdim=True).clamp_min(1e-8)
            log_radius = self.diff_log_radius[index].float()
            difference = directions * torch.exp(log_radius)[:, None, None]
            return keys, difference[:, 0], difference[:, 1]
        raw = self.prototypes[index].float()
        return raw[:, 0], raw[:, 1], raw[:, 2]

    def forward(self, m_list, d_list, radii=None, return_aux=True):
        """Return four-scale joint evidence and optional auxiliary data."""
        if len(m_list) != self.scales or len(d_list) != self.scales:
            raise ValueError("HyperbolicJointAttention expects four scales")
        evidence = []
        guide_logits = []
        diag_entropy, diag_neutral, diag_abs = [], [], []

        for index, d_hat, u, v, _radius in self._project(m_list, d_list, radii):
            batch, _, height, width = u.shape
            tokens = height * width
            q = lorentz_lift(u.flatten(2).transpose(1, 2).float())  # B,N,D+1
            x = lorentz_lift(v.flatten(2).transpose(1, 2).float())  # B,N,D+1

            keys_raw, positive_raw, negative_raw = self._prototypes(index)
            keys = lorentz_lift(keys_raw)                 # G,D+1
            positive = lorentz_lift(positive_raw)         # G,D+1
            negative = lorentz_lift(negative_raw)         # G,D+1

            qk = (q[..., :1] * keys[:, 0].view(1, 1, -1)
                  - torch.einsum("bnd,gd->bng", q[..., 1:], keys[:, 1:]))
            xp_plus = (x[..., :1] * positive[:, 0].view(1, 1, -1)
                       - torch.einsum("bnd,gd->bng", x[..., 1:], positive[:, 1:]))
            xp_minus = (x[..., :1] * negative[:, 0].view(1, 1, -1)
                        - torch.einsum("bnd,gd->bng", x[..., 1:], negative[:, 1:]))
            m_g = qk.clamp_min(1.0)
            h_plus = xp_plus.clamp_min(1.0)
            h_minus = xp_minus.clamp_min(1.0)

            a_plus = 1.0 / (m_g * h_plus)
            a_minus = 1.0 / (m_g * h_minus)
            denominator = 1.0 + (a_plus + a_minus).sum(dim=-1)
            out = 4.0 * ((a_plus - a_minus).sum(dim=-1) / denominator)
            evidence.append(out.view(batch, 1, height, width))

            if return_aux and self.guide is not None:
                guide_logits.append(self.guide(d_hat.abs()))

            if self.collect_diag:
                with torch.no_grad():
                    neutrals = 1.0 / denominator
                    probs = torch.cat(
                        (a_plus / denominator.unsqueeze(-1),
                         a_minus / denominator.unsqueeze(-1),
                         neutrals.unsqueeze(-1)), dim=-1)
                    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
                    diag_entropy.append(float(entropy.mean()))
                    diag_neutral.append(float(neutrals.mean()))
                    diag_abs.append(float(out.abs().mean()))

        auxiliary = {}
        if return_aux:
            auxiliary["evidence_logits"] = tuple(evidence)
            if guide_logits:
                auxiliary["guide_logits"] = tuple(guide_logits)
        if self.collect_diag:
            self.last_diag = {
                "attention_entropy": tuple(diag_entropy),
                "neutral_probability": tuple(diag_neutral),
                "evidence_abs_mean": tuple(diag_abs),
                "prototype_count": int(self.scales * self.groups * 3),
                "tied_radius": self.tied_radius,
            }
        return evidence, auxiliary

    def switch_to_deploy(self):
        """The training-only area guide is removed for deployment."""
        self.guide = None
        return self

    def diagnostics(self):
        return dict(self.last_diag)
