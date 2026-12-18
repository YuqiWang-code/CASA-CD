"""Multi-scale symmetric/antisymmetric decomposition for DualStream-Run2.

Four encoder scales are normalized to 64 channels.  S1 and S4 use the plain
shared mean/difference decomposition; S2 and S3 use the content-conditioned
decomposition (MCCD) in grouped 32+32 channels.  Only the difference stream is
propagated from coarse to fine with bilinear residual addition; the content
stream stays local.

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
    """Four-scale DualStream decomposition with coarse-to-fine D propagation."""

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

    def forward(self, pre_feats, post_feats):
        if len(pre_feats) != len(self.stages) or len(post_feats) != len(self.stages):
            raise ValueError("MultiScaleDualTAR expects four feature scales")
        m_list, d_list = [], []
        for stage, pre, post in zip(self.stages, pre_feats, post_feats):
            m, d = stage(pre, post)
            m_list.append(m)
            d_list.append(d)
        for index in range(len(d_list) - 2, -1, -1):
            d_list[index] = d_list[index] + F.interpolate(
                d_list[index + 1], size=d_list[index].shape[-2:],
                mode="bilinear", align_corners=False,
            )
        return m_list, d_list

    def switch_to_deploy(self):
        """Only 1x1 convolutions, RMSNorm and interpolation: nothing to fold."""
        return self

    def diagnostics(self):
        return {"use_mccd": self.use_mccd}
