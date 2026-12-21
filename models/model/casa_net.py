"""MobileNetV2 encoder -> DualStream-Run5 -> DCR network.

Run5 keeps the shared MCCD-GP decomposition, DualStreamFusion and DCR
decoder for all four arms.  Only the retrieval stage changes:
  WO_ATTN : no attention (residual evidence is absent, main head decides)
  R4_SUP  : Run4 GHPA-R4 paired-prototype attention (control arm)
  TIED    : Run5 17-way joint attention, tied positive/negative radius
  ALL     : Run5 17-way joint attention, free spatial coordinates per prototype

There is no plain encoder-concat baseline in Run5 and no calibration or
evidence-classifier head in the model.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.dual_tar import MultiScaleDualTAR
from model.layers.hyperbolic_attention import (
    HyperbolicJointAttention,
    HyperbolicPairedAttention,
)
from model.mobilenet_v2 import mobilenet_v2
from model.str_dcr import DCRDecoder

ARMS = ("WO_ATTN", "R4_SUP", "TIED", "ALL")


class DualStreamFusion(nn.Module):
    """Per-scale concat fusion: [M; D] (128) -> 64."""

    def __init__(self, channels=128, dim=64, scales=4):
        super().__init__()
        self.fuse = nn.ModuleList(
            [nn.Conv2d(channels, dim, 1, bias=False) for _ in range(scales)])

    def forward(self, m_list, d_list):
        if len(m_list) != len(self.fuse) or len(d_list) != len(self.fuse):
            raise ValueError("DualStreamFusion expects four feature scales")
        return [layer(torch.cat((m, d), dim=1))
                for layer, m, d in zip(self.fuse, m_list, d_list)]


class CASANet(nn.Module):
    def __init__(self, pretrained_path=None, arm="ALL", attention_seed=2333,
                 collect_diag=False):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.use_mccd = True
        self.use_attention = arm != "WO_ATTN"
        self.use_joint_attention = arm in ("TIED", "ALL")
        self.use_tied_radius = arm == "TIED"
        self.encoder = mobilenet_v2(pretrained_path)

        self.dual_tar = MultiScaleDualTAR(
            (24, 32, 96, 320), dim=64, use_mccd=True)
        self.attention = None
        if self.use_attention:
            devices = (list(range(torch.cuda.device_count()))
                       if torch.cuda.is_available() else [])
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(attention_seed)
                if self.use_joint_attention:
                    self.attention = HyperbolicJointAttention(
                        channels=64, dim=16, groups=8, scales=4,
                        tied_radius=self.use_tied_radius,
                        collect_diag=collect_diag)
                else:
                    self.attention = HyperbolicPairedAttention(
                        channels=64, dim=16, groups=8, scales=4,
                        temperature=0.16, collect_diag=collect_diag)
        self.fuse = DualStreamFusion(channels=128, dim=64, scales=4)
        self.decoder = DCRDecoder(dim=64)
        self.head = nn.Conv2d(64, 1, 1)

    def _decode_streams(self, a, b, return_aux):
        features_a, features_b = self.encoder(a), self.encoder(b)
        m_list, d_list, radii = self.dual_tar(
            features_a[1:], features_b[1:])
        evidence = None
        auxiliary = {}
        if self.attention is not None:
            evidence, auxiliary = self.attention(
                m_list, d_list, radii, return_aux=return_aux)
        enhanced = self.fuse(m_list, d_list)
        return enhanced, evidence, auxiliary

    @staticmethod
    def _resize(logits, size):
        return F.interpolate(logits, size=size, mode="bilinear",
                             align_corners=False)

    @staticmethod
    def _mean_maps(maps, size):
        resized = [CASANet._resize(item.float(), size) for item in maps]
        return torch.stack(resized, dim=0).mean(dim=0).float()

    @staticmethod
    def _fuse_evidence(z0, evidence_logits, size):
        """Direct equal-weight residual fusion of final evidence logits."""
        return z0.float() + CASANet._mean_maps(evidence_logits, size)

    def forward(self, a, b, return_aux=False):
        """Return four probabilities, or raw logits and optional auxiliary data."""
        enhanced, evidence, auxiliary = self._decode_streams(
            a, b, return_aux)
        pyramid = self.decoder.forward_pyramid(enhanced)
        z0 = self._resize(self.head(pyramid[0]), a.shape[-2:])
        primary = z0
        evidence_mean = None
        if evidence is not None:
            evidence_mean = self._mean_maps(evidence, a.shape[-2:])
            primary = z0.float() + evidence_mean
        logits = (primary, *(self._resize(self.head(feature), a.shape[-2:])
                             for feature in pyramid[1:]))
        if return_aux:
            extra = dict(auxiliary)
            if evidence is not None:
                extra["z0"] = z0
                extra["evidence_mean"] = evidence_mean
            return logits, extra
        return tuple(logit.sigmoid() for logit in logits)

    def predict(self, a, b):
        """Return final change probability at input resolution."""
        return self.forward(a, b)[0]

    def switch_to_deploy(self):
        self.dual_tar.switch_to_deploy()
        if self.attention is not None:
            self.attention.switch_to_deploy()
        self.decoder.switch_to_deploy()
        return self

    def diagnostics(self):
        if self.attention is not None:
            return self.attention.diagnostics()
        return {"arm": self.arm, "attention": "none"}
