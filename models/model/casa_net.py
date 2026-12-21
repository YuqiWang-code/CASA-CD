"""MobileNetV2 encoder -> DualStream-Run4 -> DCR network.

Four clean ablation arms are supported:
  ALL      : MCCD-GP decomposition + GHPA-R4 attention + fusion + DCR
  WO_ATTN  : MCCD-GP decomposition + fusion + DCR (no attention)
  WO_MCCD  : plain decomposition + GHPA-R4 attention + fusion + DCR
  BASE     : per-scale encoder concat fusion + DCR

Only DCR is retained as the decoder.  There is no plain decoder, detail head,
dual-bank retrieval or geometry regularizer in this tree.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.dual_tar import MultiScaleDualTAR
from model.layers.hyperbolic_attention import HyperbolicPairedAttention
from model.mobilenet_v2 import mobilenet_v2
from model.str_dcr import DCRDecoder

ARMS = ("ALL", "WO_ATTN", "WO_MCCD", "BASE")


class EncoderFusion(nn.Module):
    """Bi-temporal baseline without DualStream: concat and 1x1 project each scale."""

    def __init__(self, in_channels=(24, 32, 96, 320), dim=64):
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Conv2d(2 * channels, dim, 1, bias=False) for channels in in_channels])

    def forward(self, pre_feats, post_feats):
        return [projection(torch.cat((pre, post), dim=1))
                for projection, pre, post in zip(self.projections, pre_feats, post_feats)]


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
        self.use_mccd = arm in ("ALL", "WO_ATTN")
        self.use_attention = arm in ("WO_MCCD", "ALL")
        self.use_dualstream = arm != "BASE"
        self.encoder = mobilenet_v2(pretrained_path)

        self.dual_tar = None
        self.attention = None
        if self.use_dualstream:
            self.dual_tar = MultiScaleDualTAR(
                (24, 32, 96, 320), dim=64, use_mccd=self.use_mccd)
            if self.use_attention:
                devices = (list(range(torch.cuda.device_count()))
                           if torch.cuda.is_available() else [])
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(attention_seed)
                    self.attention = HyperbolicPairedAttention(
                        channels=64, dim=16, groups=8, scales=4,
                        temperature=0.16, collect_diag=collect_diag)
            self.fuse = DualStreamFusion(channels=128, dim=64, scales=4)
        else:
            self.encoder_fusion = EncoderFusion((24, 32, 96, 320), dim=64)

        self.decoder = DCRDecoder(dim=64)
        self.head = nn.Conv2d(64, 1, 1)

    def _decode_streams(self, a, b, return_aux, return_controls=False):
        features_a, features_b = self.encoder(a), self.encoder(b)
        if not self.use_dualstream:
            return (self.encoder_fusion(features_a[1:], features_b[1:]),
                    None, {})
        m_list, d_list, radii = self.dual_tar(features_a[1:], features_b[1:])
        evidence = None
        auxiliary = {}
        if self.attention is not None:
            evidence, auxiliary = self.attention(
                m_list, d_list, radii, return_aux=return_aux,
                return_controls=return_controls)
        enhanced = self.fuse(m_list, d_list)
        return enhanced, evidence, auxiliary

    @staticmethod
    def _resize(logits, size):
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    @staticmethod
    def _fuse_evidence(z0, evidence_logits, size):
        """Direct equal-weight residual fusion of final evidence logits."""
        return z0.float() + CASANet._mean_maps(evidence_logits, size)

    @staticmethod
    def _mean_maps(maps, size):
        resized = [CASANet._resize(item.float(), size) for item in maps]
        return torch.stack(resized, dim=0).mean(dim=0).float()

    def forward(self, a, b, return_aux=False, return_controls=False):
        """Return four probabilities, or raw logits and optional auxiliary data."""
        enhanced, evidence, auxiliary = self._decode_streams(
            a, b, return_aux, return_controls=return_controls)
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
                if "evidence_control_logits" in auxiliary:
                    extra["evidence_control_mean"] = self._mean_maps(
                        auxiliary["evidence_control_logits"], a.shape[-2:])
                if "evidence_net_logits" in auxiliary:
                    extra["evidence_net_mean"] = self._mean_maps(
                        auxiliary["evidence_net_logits"], a.shape[-2:])
            return logits, extra
        return tuple(logit.sigmoid() for logit in logits)

    def predict(self, a, b):
        """Return final change probability at input resolution."""
        return self.forward(a, b)[0]

    def switch_to_deploy(self):
        if self.dual_tar is not None:
            self.dual_tar.switch_to_deploy()
        if self.attention is not None:
            self.attention.switch_to_deploy()
        self.decoder.switch_to_deploy()
        return self

    def diagnostics(self):
        if self.attention is not None:
            return self.attention.diagnostics()
        return {}
