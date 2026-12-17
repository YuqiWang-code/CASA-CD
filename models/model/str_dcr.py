"""Top-down DCR decoder and parameter-free plain upsample decoder.

DCR fuses 64-channel features at 8/16/32/64 spatial resolution with foldable
re-parameterized 1x1 pairwise fusion and local refinement blocks.  The plain
decoder replaces all learned DCR layers with top-down bilinear upsampling plus
same-scale residual addition, keeping the four-scale output contract.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.str_reparam import (
    RepDW3,
    RepPW1x1,
    RepPairFuse1x1,
    switch_module_to_deploy,
)


class RepLocalBlock(nn.Module):
    """Local refinement: foldable depthwise 3x3 -> SiLU -> pointwise 1x1 -> SiLU."""

    def __init__(self, dim, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.dw = RepDW3(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.pw = RepPW1x1(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.act(self.dw(x))
        return self.act(self.pw(x))

    def switch_to_deploy(self):
        self.dw.switch_to_deploy()
        self.pw.switch_to_deploy()
        return self


class DCRDecoder(nn.Module):
    """Coarse-to-fine decoder over four 64-channel pyramid levels."""

    def __init__(self, dim=64, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.dim = dim
        self.use_aux = use_aux
        self.act = nn.SiLU()
        self.fuse3 = RepPairFuse1x1(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.block3 = RepLocalBlock(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.fuse2 = RepPairFuse1x1(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.block2 = RepLocalBlock(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.fuse1 = RepPairFuse1x1(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.block1 = RepLocalBlock(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.refine = RepLocalBlock(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)

    def forward(self, feats):
        return self.forward_pyramid(feats)[0]

    def forward_pyramid(self, feats):
        t1, t2, t3, t4 = feats
        d4 = t4
        u4 = F.interpolate(d4, size=t3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.block3(self.act(self.fuse3(t3, u4)))
        u3 = F.interpolate(d3, size=t2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.block2(self.act(self.fuse2(t2, u3)))
        u2 = F.interpolate(d2, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.block1(self.act(self.fuse1(t1, u2)))
        return [self.refine(d1), d2, d3, d4]

    def switch_to_deploy(self):
        switch_module_to_deploy(self)
        return self


class PlainDecoder(nn.Module):
    """Ablation decoder: top-down bilinear upsampling with same-scale residuals."""

    def forward(self, feats):
        return self.forward_pyramid(feats)[0]

    def forward_pyramid(self, feats):
        t1, t2, t3, t4 = feats
        d4 = t4
        d3 = t3 + F.interpolate(d4, size=t3.shape[-2:], mode="bilinear", align_corners=False)
        d2 = t2 + F.interpolate(d3, size=t2.shape[-2:], mode="bilinear", align_corners=False)
        d1 = t1 + F.interpolate(d2, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        return [d1, d2, d3, d4]

    def switch_to_deploy(self):
        return self


def build_decoder(decoder="dcr", dim=64, use_aux=True, use_residual=True, deploy=False):
    if decoder == "dcr":
        return DCRDecoder(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
    if decoder == "plain":
        return PlainDecoder()
    raise ValueError(f"unknown decoder: {decoder}")
