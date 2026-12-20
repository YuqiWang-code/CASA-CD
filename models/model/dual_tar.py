"""Multi-scale symmetric/antisymmetric decomposition for DualStream-Run3.

Four encoder scales are normalized to 64 channels.  S1 and S4 use the plain
shared mean/difference decomposition; S2 and S3 use the content-conditioned
decomposition (MCCD) in grouped 32+32 channels.  Only the difference stream is
propagated from coarse to fine.  Run3 uses gated bilinear propagation with a
depthwise 3x3 alignment convolution and a post-residual RMSNorm (MCCD-GP);
the content stream stays local.

When MCCD is disabled (WO_MCCD / attention-only), every scale uses the plain
mean/difference decomposition.  Both modes have exactly the same parameter
count because 2 x (input -> 64) equals 4 x (input -> 32).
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


class PlainDualDecompositionStage(nn.Module):
    """One scale of symmetric content M and antisymmetric difference D."""

    def __init__(self, in_channels, dim=64):
        super().__init__()
        self.proj_m = nn.Conv2d(in_channels, dim, 1, bias=False)
        self.proj_d = nn.Conv2d(in_channels, dim, 1, bias=False)
        self.norm_m = RMSNorm(dim)
        self.norm_d = RMSNorm(dim)

    def forward(self, pre, post):
        m = 0.5 * (self.proj_m(pre) + self.proj_m(post))
        d = self.proj_d(pre) - self.proj_d(post)
        return self.norm_m(m), self.norm_d(d)


class MCCDDecompositionStage(nn.Module):
    """Grouped 32+32 decomposition: [W_C C; W_R R] and [W_d d; W_p p]."""

    def __init__(self, in_channels, dim=64):
        super().__init__()
        if dim % 2:
            raise ValueError("MCCD decomposition requires an even channel dimension")
        half = dim // 2
        self.proj_c = nn.Conv2d(in_channels, half, 1, bias=False)
        self.proj_r = nn.Conv2d(in_channels, half, 1, bias=False)
        self.proj_d = nn.Conv2d(in_channels, half, 1, bias=False)
        self.proj_p = nn.Conv2d(in_channels, half, 1, bias=False)
        self.norm_m = RMSNorm(dim)
        self.norm_d = RMSNorm(dim)

    def forward(self, pre, post):
        _, d, p, c, r = mccd_terms(pre, post)
        content = torch.cat((self.proj_c(c), self.proj_r(r)), dim=1)
        difference = torch.cat((self.proj_d(d), self.proj_p(p)), dim=1)
        return self.norm_m(content), self.norm_d(difference)

    def plain_control(self, pre, post):
        """Same-weights plain control used by no-op guards.

        The four grouped projections keep their shapes but receive the plain
        mean/difference signals, isolating the effect of the (C, R)/(d, p)
        decomposition from random initialization.
        """
        m = 0.5 * (pre + post)
        d = pre - post
        content = torch.cat((self.proj_c(m), self.proj_r(m)), dim=1)
        difference = torch.cat((self.proj_d(d), self.proj_p(d)), dim=1)
        return self.norm_m(content), self.norm_d(difference)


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
        m_list, d_list = [], []
        for stage, pre, post in zip(self.stages, pre_feats, post_feats):
            m, d = stage(pre, post)
            m_list.append(m)
            d_list.append(d)
        for index in range(len(d_list) - 2, -1, -1):
            up = F.interpolate(
                d_list[index + 1], size=d_list[index].shape[-2:],
                mode="bilinear", align_corners=False,
            )
            up = self.align_convs[index](up)
            gate = torch.sigmoid(self.prop_gate_logits[index])
            d_list[index] = self.prop_norms[index](
                d_list[index] + gate * up)
        return m_list, d_list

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
