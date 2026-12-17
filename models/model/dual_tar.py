"""Strict symmetric / antisymmetric multi-scale decomposition for DualStream-v1.

Only the difference stream is propagated from coarse to fine.  The content
stream is a shared-weight mean of the two dates; the difference stream is the
shared-weight signed difference.  Unbiased RMSNorm keeps both streams in a
well-scaled range without introducing batch-dependent statistics.
"""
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


class DualDecompositionStage(nn.Module):
    """One scale: symmetric content M and antisymmetric difference Delta."""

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


class MultiScaleDualTAR(nn.Module):
    """Four-scale DualStream decomposition with coarse-to-fine Delta propagation."""

    def __init__(self, in_channels=(24, 32, 96, 320), dim=64):
        super().__init__()
        self.stages = nn.ModuleList(
            [DualDecompositionStage(c, dim) for c in in_channels]
        )

    def forward(self, pre_feats, post_feats):
        if len(pre_feats) != len(self.stages) or len(post_feats) != len(self.stages):
            raise ValueError("MultiScaleDualTAR expects four feature scales")
        m_list, d_list = [], []
        for stage, pre, post in zip(self.stages, pre_feats, post_feats):
            m, d = stage(pre, post)
            m_list.append(m)
            d_list.append(d)
        for i in range(len(d_list) - 2, -1, -1):
            d_list[i] = d_list[i] + F.interpolate(
                d_list[i + 1], size=d_list[i].shape[-2:],
                mode="bilinear", align_corners=False,
            )
        return m_list, d_list

    def switch_to_deploy(self):
        # Only 1x1 convolutions, RMSNorm and interpolation: nothing to fold.
        return self
