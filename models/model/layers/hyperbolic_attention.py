"""Hyperbolic joint prototype attention for CASA-DualStream Run6.

GHPA-R6 keeps Run5's complete-query, 16 positive/negative joint matches and
one neutral option with fixed readout weights +4/0/-4.  The Run6 changes are
local to the query geometry and readout:

* query directions are unit-normalised before a bounded per-scale learned
  radius is applied (``query_log_radius``);
* optional per-scale inverse temperature and neutral-prior bias calibrate the
  17-way joint softmax (``match_log_scale``, ``match_bias``);
* optional per-scale evidence weights combine the four scales
  (``scale_logits``).

The 8 x 3 prototypes remain free 16-dimensional coordinates.  They follow
Run5's initialisation exactly: sample N(0, 1/16) once, unit-normalise each
prototype vector, then optimise all coordinates freely (no forward-time
prototype normalisation and no shared radius).
"""
import math

import torch
import torch.nn as nn

from model.dual_tar import RMSNorm

RADIUS_LIMIT = 1.5
MATCH_SCALE_LIMIT = math.log(4.0)
BIAS_LIMIT = 2.0
UNIT_EPS = 1e-6


def lorentz_lift(vector):
    """Map spatial coordinates (..., D) onto the curvature -1 hyperboloid."""
    first = torch.sqrt(1.0 + vector.pow(2).sum(dim=-1, keepdim=True))
    return torch.cat((first, vector), dim=-1)


def lorentz_distance(first, second):
    """H(x, y) = x0*y0 - vec(x).vec(y) = cosh(d_H(x, y)) >= 1."""
    return (first[..., 0] * second[..., 0]
            - (first[..., 1:] * second[..., 1:]).sum(dim=-1))


def unit(vector, eps=UNIT_EPS):
    """Normalise the last dimension by sqrt(||v||^2 + eps)."""
    return vector / torch.sqrt(vector.pow(2).sum(dim=-1, keepdim=True) + eps)


def _unit_channels(field, eps=UNIT_EPS):
    """Unit-normalise a B x D x H x W projection field across channels."""
    return field / torch.sqrt(field.pow(2).sum(dim=1, keepdim=True) + eps)


class HyperbolicJointAttention(nn.Module):
    r"""Run6 GHPA-R6 joint 17-way hyperbolic prototype retrieval.

    For every scale and query location the model forms

        m_g = max(H(Q, K_g), 1), h_g^\pm = max(H(X, P_g^\pm), 1)

        c_g^\pm = log m_g + log h_g^\pm
        a_g^\pm = exp(b_s - beta_s * c_g^\pm),  a_0 = 1

        Z = 1 + sum_g (a_g^+ + a_g^-),  e_s = 4 sum_g(a_g^+ - a_g^-) / Z.

    ``arm`` selects which Run6 parameters are active:

    ``R6_QNORM``  unit queries with bounded per-scale radii only;
    ``R6_MATCH``  adds per-scale (beta_s, b_s);
    ``R6_SCALE``  adds per-scale evidence softmax weights;
    ``ALL``       same parameters as ``R6_SCALE`` (training adds L_ev).
    """

    ARMS = ("R6_QNORM", "R6_MATCH", "R6_SCALE", "ALL")

    def __init__(self, channels=64, dim=16, groups=8, scales=4, arm="ALL",
                 init_variance=1.0 / 16.0, collect_diag=False):
        super().__init__()
        if channels <= 0 or dim <= 0 or groups <= 0 or scales != 4:
            raise ValueError("invalid HyperbolicJointAttention configuration")
        if arm not in self.ARMS:
            raise ValueError(f"unknown GHPA-R6 arm: {arm!r}")
        if init_variance <= 0:
            raise ValueError("init_variance must be positive")
        self.channels = channels
        self.dim = dim
        self.groups = groups
        self.scales = scales
        self.arm = arm
        self.match_calibration = arm in ("R6_MATCH", "R6_SCALE", "ALL")
        self.scale_weights = arm in ("R6_SCALE", "ALL")
        self.init_variance = float(init_variance)
        self.collect_diag = bool(collect_diag)

        self.norm_m = nn.ModuleList(
            [RMSNorm(channels) for _ in range(scales)])
        self.norm_d = nn.ModuleList(
            [RMSNorm(channels) for _ in range(scales)])
        self.proj_m = nn.Conv2d(channels, dim, 1, bias=False)
        self.proj_d = nn.Conv2d(channels, dim, 1, bias=False)

        # Match Run5 and tied-radius arms: one Gaussian sample followed by a
        # one-time unit normalisation.  Later optimisation is free in R^16;
        # there is no prototype normalisation in the forward path.
        initial = torch.empty(scales, groups, 3, dim)
        nn.init.normal_(initial, mean=0.0, std=math.sqrt(self.init_variance))
        initial = initial / initial.norm(dim=-1, keepdim=True).clamp_min(
            1e-8)
        self.prototypes = nn.Parameter(initial)

        # 8 bounded query-radius scalars; log(1.0) = 0 at initialisation.
        self.query_log_radius = nn.Parameter(torch.zeros(scales, 2))
        if self.match_calibration:
            self.match_log_scale = nn.Parameter(torch.zeros(scales))
            self.match_bias = nn.Parameter(torch.zeros(scales))
        else:
            self.match_log_scale = None
            self.match_bias = None
        if self.scale_weights:
            self.scale_logits = nn.Parameter(torch.zeros(scales))
        else:
            self.scale_logits = None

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

    def _query_radii(self, reference=None):
        device = reference.device if reference is not None else \
            self.query_log_radius.device
        theta = self.query_log_radius.float().to(device)
        return torch.exp(torch.clamp(theta, -RADIUS_LIMIT, RADIUS_LIMIT))

    def _betas(self, reference=None):
        if self.match_log_scale is None:
            device = reference.device if reference is not None else \
                self.query_log_radius.device
            return torch.ones(self.scales, device=device, dtype=torch.float32)
        raw = self.match_log_scale.float()
        if reference is not None:
            raw = raw.to(reference.device)
        return torch.exp(torch.clamp(raw, -MATCH_SCALE_LIMIT,
                                     MATCH_SCALE_LIMIT))

    def _biases(self, reference=None):
        if self.match_bias is None:
            device = reference.device if reference is not None else \
                self.query_log_radius.device
            return torch.zeros(self.scales, device=device, dtype=torch.float32)
        raw = self.match_bias.float()
        if reference is not None:
            raw = raw.to(reference.device)
        return 2.0 * torch.tanh(raw / 2.0)

    def evidence_weights(self, reference=None):
        """Return the current per-scale evidence weights (float32)."""
        if self.scale_logits is None:
            device = reference.device if reference is not None else \
                self.query_log_radius.device
            return torch.full((self.scales,), 1.0 / self.scales,
                              device=device, dtype=torch.float32)
        raw = self.scale_logits.float()
        if reference is not None:
            raw = raw.to(reference.device)
        return torch.softmax(raw, dim=0)

    def _project(self, m_list, d_list, radii):
        for index in range(self.scales):
            m_hat = self.norm_m[index](m_list[index])
            d_hat = self.norm_d[index](d_list[index])
            batch, _, height, width = m_hat.shape
            radius = self._radius_map(
                radii, index, batch, height, width, m_hat)
            theta = self.query_log_radius[index].float()
            rho = torch.exp(torch.clamp(theta, -RADIUS_LIMIT, RADIUS_LIMIT))
            # Geometry is evaluated at full float32 precision.
            m_norm = _unit_channels(self.proj_m(m_hat.float()))
            d_direction = _unit_channels(
                self.proj_d(d_hat.float()).abs())
            u = m_norm * rho[0]
            v = d_direction * rho[1] * radius
            yield index, d_hat, u, v

    def _prototypes(self, index):
        raw = self.prototypes[index].float()
        return raw[:, 0], raw[:, 1], raw[:, 2]

    def forward(self, m_list, d_list, radii=None, return_aux=True):
        """Return four-scale GHPA-R6 evidence and auxiliary data."""
        if len(m_list) != self.scales or len(d_list) != self.scales:
            raise ValueError("HyperbolicJointAttention expects four scales")
        evidence = []
        guide_logits = []
        diag_entropy, diag_neutral = [], []
        diag_positive, diag_negative = [], []
        diag_abs, diag_std, diag_mean = [], [], []
        diag_conditional_entropy, diag_content_mass = [], []
        diag_content_balance = []

        reference = m_list[0]
        betas = self._betas(reference)
        biases = self._biases(reference)
        weights = self.evidence_weights(reference)

        for index, d_hat, u, v in self._project(m_list, d_list, radii):
            batch, _, height, width = u.shape
            q = lorentz_lift(u.flatten(2).transpose(1, 2).float())
            x = lorentz_lift(v.flatten(2).transpose(1, 2).float())
            keys_raw, positive_raw, negative_raw = self._prototypes(index)
            keys = lorentz_lift(keys_raw)
            positive = lorentz_lift(positive_raw)
            negative = lorentz_lift(negative_raw)

            qk = (q[..., :1] * keys[:, 0].view(1, 1, -1)
                  - torch.einsum("bnd,gd->bng", q[..., 1:], keys[:, 1:]))
            xp_plus = (x[..., :1] * positive[:, 0].view(1, 1, -1)
                       - torch.einsum("bnd,gd->bng", x[..., 1:],
                                      positive[:, 1:]))
            xp_minus = (x[..., :1] * negative[:, 0].view(1, 1, -1)
                        - torch.einsum("bnd,gd->bng", x[..., 1:],
                                       negative[:, 1:]))
            m_g = qk.clamp_min(1.0)
            h_plus = xp_plus.clamp_min(1.0)
            h_minus = xp_minus.clamp_min(1.0)
            c_plus = torch.log(m_g) + torch.log(h_plus)
            c_minus = torch.log(m_g) + torch.log(h_minus)
            beta_s = betas[index]
            bias_s = biases[index]
            a_plus = torch.exp(bias_s - beta_s * c_plus)
            a_minus = torch.exp(bias_s - beta_s * c_minus)
            denominator = 1.0 + (a_plus + a_minus).sum(dim=-1)
            out = 4.0 * ((a_plus - a_minus).sum(dim=-1) / denominator)
            evidence.append(out.view(batch, 1, height, width))

            if return_aux and self.guide is not None:
                guide_logits.append(self.guide(d_hat.abs()))

            if self.collect_diag:
                with torch.no_grad():
                    neutral = 1.0 / denominator
                    positive_mass = a_plus.sum(dim=-1) / denominator
                    negative_mass = a_minus.sum(dim=-1) / denominator
                    probs = torch.cat(
                        (a_plus, a_minus), dim=-1) / denominator.unsqueeze(-1)
                    probs = torch.cat(
                        (probs, neutral.unsqueeze(-1)), dim=-1)
                    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(
                        dim=-1)
                    # Conditional (non-neutral) softmax entropy, and the
                    # positive-minus-negative mass among non-neutral content.
                    content = positive_mass + negative_mass
                    content_probs = torch.cat(
                        (a_plus, a_minus), dim=-1)
                    conditional = content_probs / content_probs.sum(
                        dim=-1, keepdim=True).clamp_min(1e-12)
                    cond_entropy = -(
                        conditional * conditional.clamp_min(1e-12).log()).sum(
                        dim=-1)
                    diag_entropy.append(entropy.mean())
                    diag_neutral.append(neutral.mean())
                    diag_positive.append(positive_mass.mean())
                    diag_negative.append(negative_mass.mean())
                    diag_abs.append(out.abs().mean())
                    diag_std.append(out.std(unbiased=False))
                    diag_mean.append(out.mean())
                    diag_conditional_entropy.append(cond_entropy.mean())
                    diag_content_mass.append(content.mean())
                    diag_content_balance.append(
                        (positive_mass - negative_mass).mean())

        auxiliary = {"evidence_weights": weights}
        if return_aux:
            auxiliary["evidence_logits"] = tuple(evidence)
            if guide_logits:
                auxiliary["guide_logits"] = tuple(guide_logits)
        if self.collect_diag:
            summary = torch.stack((
                torch.stack(diag_entropy), torch.stack(diag_neutral),
                torch.stack(diag_positive), torch.stack(diag_negative),
                torch.stack(diag_abs), torch.stack(diag_std),
                torch.stack(diag_mean),
                torch.stack(diag_conditional_entropy),
                torch.stack(diag_content_mass),
                torch.stack(diag_content_balance),
            )).detach().cpu().tolist()
            self.last_diag = {
                "attention_entropy": tuple(summary[0]),
                "neutral_probability": tuple(summary[1]),
                "positive_probability": tuple(summary[2]),
                "negative_probability": tuple(summary[3]),
                "evidence_abs_mean": tuple(summary[4]),
                "evidence_std": tuple(summary[5]),
                "evidence_mean": tuple(summary[6]),
                "conditional_entropy": tuple(summary[7]),
                "content_probability": tuple(summary[8]),
                "content_balance": tuple(summary[9]),
                "prototype_count": int(self.scales * self.groups * 3),
                "arm": self.arm,
            }
        return evidence, auxiliary

    def switch_to_deploy(self):
        """The training-only area guide is removed for deployment."""
        self.guide = None
        return self

    def diagnostics(self):
        if self.last_diag:
            return dict(self.last_diag)
        return {"arm": self.arm,
                "prototype_count": int(self.scales * self.groups * 3)}
