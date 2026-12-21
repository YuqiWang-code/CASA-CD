"""Multi-scale symmetric/antisymmetric decomposition for DualStream-Run4.

Four encoder scales are normalized to 64 channels.  S1 keeps the original
plain mean/difference decomposition.  S4 uses the plain projection but scales
its difference stream by the relative difference strength.  S2 and S3 use the
content-conditioned decomposition (MCCD) with grouped 32+32 channels and
per-group energy radii.  Only the difference stream is propagated from coarse
to fine, with gated bilinear propagation and a depthwise 3x3 alignment
convolution.  The content stream stays local.

When MCCD is disabled (WO_MCCD / attention-only), every scale uses the plain
mean/difference decomposition with Run3 propagation and unit radii.  Both
modes have exactly the same parameter count because 2 x (input -> 64) equals
4 x (input -> 32).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Per-channel unbiased RMS normalization for B x C x H x W features."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x):
        scale = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return x * scale * self.weight.view(1, -1, 1, 1)


def mccd_terms(pre, post):
    """Return m, d, p, C, R for the content-conditioned decomposition.

    m = (pre + post) / 2
    d = pre - post
    p = |pre| - |post|
    C = sign(m) * relu(|m| - |d| / 2)
    R = m - C
    """
    m = 0.5 * (pre + post)
    d = pre - post
    p = pre.abs() - post.abs()
    c = torch.sign(m) * F.relu(m.abs() - 0.5 * d.abs())
    r = m - c
    return m, d, p, c, r


def energy_radii(pre, post, eps=1e-6):
    """Per-position difference-strength radii from the two raw feature maps.

    With C input channels, S = mean_c(pre^2 + post^2) and d = pre - post,
    p = |pre| - |post|, the normalized energies

        e_d = mean_c(d^2) / (2 (S + eps))
        e_p = mean_c(p^2) / (2 (S + eps))

    define the group radii r_d = 2 sqrt(e_d), r_p = 2 sqrt(e_p) and the combined
    radius r = sqrt(2 (e_d + e_p)) = sqrt((r_d^2 + r_p^2) / 2).  Vector norms
    are used in the numerators so the zero-input derivative remains finite.
    """
    if pre.shape != post.shape:
        raise ValueError("energy_radii expects matching feature shapes")
    channels = pre.shape[1]
    if channels <= 0:
        raise ValueError("energy_radii requires at least one channel")
    def safe_norm(value):
        squared = value.pow(2).sum(dim=1, keepdim=True)
        active = squared > 0
        safe_squared = torch.where(active, squared, torch.ones_like(squared))
        return torch.where(active, torch.sqrt(safe_squared),
                           torch.zeros_like(squared))

    norm_sum = (pre.pow(2).sum(dim=1, keepdim=True)
                + post.pow(2).sum(dim=1, keepdim=True)) / channels
    denom = norm_sum + eps
    difference = pre - post
    amplitude = pre.abs() - post.abs()
    d_norm = safe_norm(difference)
    p_norm = safe_norm(amplitude)
    inv_root = torch.rsqrt(denom)
    factor = math.sqrt(2.0 / channels)
    r_d = factor * d_norm * inv_root
    r_p = factor * p_norm * inv_root
    combined = d_norm.square() + p_norm.square()
    active = combined > 0
    safe_ratio = torch.where(
        active, combined / (channels * denom), torch.ones_like(combined))
    r = torch.where(active, torch.sqrt(safe_ratio), torch.zeros_like(combined))
    return r_d, r_p, r


class PlainDualDecompositionStage(nn.Module):
    """One scale of symmetric content M and antisymmetric difference D."""

    def __init__(self, in_channels, dim=64, use_energy=False):
        super().__init__()
        self.dim = int(dim)
        self.use_energy = bool(use_energy)
        self.proj_m = nn.Conv2d(in_channels, dim, 1, bias=False)
        self.proj_d = nn.Conv2d(in_channels, dim, 1, bias=False)
        self.norm_m = RMSNorm(dim)
        self.norm_d = RMSNorm(dim)

    def forward_detail(self, pre, post):
        content = 0.5 * (self.proj_m(pre) + self.proj_m(post))
        difference = self.proj_d(pre) - self.proj_d(post)
        m_out = self.norm_m(content)
        d_out = self.norm_d(difference)
        if self.use_energy:
            r_d, r_p, radius = energy_radii(pre, post)
            return m_out, radius * d_out, r_d, r_p, radius
        return m_out, d_out, None, None, None

    def forward(self, pre, post):
        m_out, d_out, _, _, _ = self.forward_detail(pre, post)
        return m_out, d_out


class MCCDDecompositionStage(nn.Module):
    """Grouped 32+32 decomposition with energy-preserving difference radii.

    M = N_m([W_C C ; W_R R])
    D_local = [r_d N_32^d(W_d d) ; r_p N_32^p(W_p p)]

    The two 32-channel RMSNorm groups reuse the first/second halves of the
    original 64-channel difference RMSNorm gain, so the parameter count is
    unchanged.  The content norm remains a single 64-channel RMSNorm.
    """

    def __init__(self, in_channels, dim=64):
        super().__init__()
        if dim % 2:
            raise ValueError("MCCD decomposition requires an even channel dimension")
        self.dim = int(dim)
        self.half = self.dim // 2
        self.proj_c = nn.Conv2d(in_channels, self.half, 1, bias=False)
        self.proj_r = nn.Conv2d(in_channels, self.half, 1, bias=False)
        self.proj_d = nn.Conv2d(in_channels, self.half, 1, bias=False)
        self.proj_p = nn.Conv2d(in_channels, self.half, 1, bias=False)
        self.norm_m = RMSNorm(dim)
        self.norm_d = RMSNorm(dim)

    def _group_norm_difference(self, difference, r_d, r_p):
        half = self.half
        gain = self.norm_d.weight.view(1, -1, 1, 1)
        eps = self.norm_d.eps
        signed = difference[:, :half]
        magnitude = difference[:, half:]
        signed_scale = torch.rsqrt(
            signed.pow(2).mean(dim=1, keepdim=True) + eps)
        magnitude_scale = torch.rsqrt(
            magnitude.pow(2).mean(dim=1, keepdim=True) + eps)
        signed_out = signed * signed_scale * gain[:, :half] * r_d
        magnitude_out = magnitude * magnitude_scale * gain[:, half:] * r_p
        return torch.cat((signed_out, magnitude_out), dim=1)

    def forward_detail(self, pre, post):
        _, d, p, c, r = mccd_terms(pre, post)
        r_d, r_p, radius = energy_radii(pre, post)
        content = torch.cat((self.proj_c(c), self.proj_r(r)), dim=1)
        difference = torch.cat((self.proj_d(d), self.proj_p(p)), dim=1)
        m_out = self.norm_m(content)
        d_out = self._group_norm_difference(difference, r_d, r_p)
        return m_out, d_out, r_d, r_p, radius

    def forward(self, pre, post):
        m_out, d_out, _, _, _ = self.forward_detail(pre, post)
        return m_out, d_out

    def plain_control_detail(self, pre, post):
        """Same-weights plain control used by no-op guards.

        The four grouped projections keep their shapes but receive the plain
        mean/difference signals, isolating the effect of the (C, R)/(d, p)
        decomposition from projection weights and energy radii.
        """
        m = 0.5 * (pre + post)
        d = pre - post
        content = torch.cat((self.proj_c(m), self.proj_r(m)), dim=1)
        difference = torch.cat((self.proj_d(d), self.proj_p(d)), dim=1)
        r_d, r_p, radius = energy_radii(pre, post)
        m_out = self.norm_m(content)
        d_out = self.norm_d(difference)
        return m_out, d_out, r_d, r_p, radius

    def plain_control(self, pre, post):
        m_out, d_out, _, _, _ = self.plain_control_detail(pre, post)
        return m_out, d_out


class MultiScaleDualTAR(nn.Module):
    """Four-scale DualStream decomposition with MCCD-GP D propagation."""

    def __init__(self, in_channels=(24, 32, 96, 320), dim=64, use_mccd=True):
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError("MultiScaleDualTAR expects four feature scales")
        self.use_mccd = bool(use_mccd)
        stages = []
        for index, channels in enumerate(in_channels):
            if self.use_mccd and index in (1, 2):
                stages.append(MCCDDecompositionStage(channels, dim))
            elif self.use_mccd and index == 3:
                stages.append(
                    PlainDualDecompositionStage(channels, dim, use_energy=True))
            else:
                stages.append(PlainDualDecompositionStage(channels, dim))
        self.stages = nn.ModuleList(stages)

        initial_gates = (0.25, 0.45, 0.80)
        self.prop_gate_logits = nn.Parameter(torch.tensor(
            [math.log(value / (1.0 - value)) for value in initial_gates],
            dtype=torch.float32))
        self.prop_norms = nn.ModuleList([RMSNorm(dim) for _ in range(3)])
        self.align_convs = nn.ModuleList([
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim,
                      bias=False)
            for _ in range(3)
        ])
        for conv in self.align_convs:
            nn.init.zeros_(conv.weight)
            with torch.no_grad():
                conv.weight[:, :, 1, 1] = 1.0

    def forward(self, pre_feats, post_feats):
        if len(pre_feats) != len(self.stages) or len(post_feats) != len(self.stages):
            raise ValueError("MultiScaleDualTAR expects four feature scales")
        m_list, d_list, local_radii = [], [], [None] * 4
        for index, (stage, pre, post) in enumerate(
                zip(self.stages, pre_feats, post_feats)):
            m_out, d_out, _, _, radius = stage.forward_detail(pre, post)
            m_list.append(m_out)
            d_list.append(d_out)
            if self.use_mccd and radius is not None:
                local_radii[index] = radius
        for index in range(len(d_list) - 2, -1, -1):
            up = F.interpolate(
                d_list[index + 1], size=d_list[index].shape[-2:],
                mode="bilinear", align_corners=False,
            )
            up = self.align_convs[index](up)
            gate = torch.sigmoid(self.prop_gate_logits[index])
            propagated = self.prop_norms[index](d_list[index] + gate * up)
            if self.use_mccd and index in (1, 2):
                propagated = local_radii[index] * propagated
            d_list[index] = propagated
        radii = []
        for index, m in enumerate(m_list):
            if self.use_mccd and local_radii[index] is not None:
                radii.append(local_radii[index])
            else:
                radii.append(m.new_ones(
                    (m.shape[0], 1, m.shape[2], m.shape[3])))
        return m_list, d_list, radii

    def switch_to_deploy(self):
        """Only 1x1 convolutions, RMSNorm and interpolation: nothing to fold."""
        return self

    def diagnostics(self):
        return {
            "use_mccd": self.use_mccd,
            "prop_gates": [float(torch.sigmoid(value).detach())
                           for value in self.prop_gate_logits],
            "alignment": "depthwise3x3_identity_init",
        }
