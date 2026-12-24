"""MobileNetV2 encoder -> CASA-DualStream All Run7 / DCR network.

Four arms are selected on the model side:
  B: Run3 WO_ATTN-style backbone (four-scale MCCD-GP + fusion + DCR), no
     temporal interaction.
  L: adds two symmetric local temporal interactions (S2 and S3).
  E: adds compressed-KV Euclidean retrieval inside the same interactions.
  H: same E parameters with three-step Lorentz parallel transport (curvature -1)
     instead of the Euclidean aggregate.

The ranking loss R is a training objective switch, not a separate model arm.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.dual_tar import MultiScaleDualTAR
from model.mobilenet_v2 import mobilenet_v2
from model.str_dcr import DCRDecoder
from model.temporal_interaction import TemporalInteraction

ARMS = ("B", "L", "E", "H")
ARM_INTERACTION_MODE = {"B": None, "L": "local", "E": "euclidean", "H": "hyperbolic"}
ENCODER_INTERACTION_INDEX = {"2": 6, "3": 13}
ENCODER_FEATURE_INDICES = (3, 6, 13, 17)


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
    def __init__(self, pretrained_path=None, arm="B", interaction_seed=2333):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.interaction_mode = ARM_INTERACTION_MODE[arm]
        self.encoder = mobilenet_v2(pretrained_path)
        self.dual_tar = MultiScaleDualTAR(
            (24, 32, 96, 320), dim=64, use_mccd=True)
        self.interactions = nn.ModuleDict()
        if self.interaction_mode is not None:
            devices = (list(range(torch.cuda.device_count()))
                       if torch.cuda.is_available() else [])
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(interaction_seed)
                self.interactions["s2"] = TemporalInteraction(
                    32, mode=self.interaction_mode)
                self.interactions["s3"] = TemporalInteraction(
                    96, mode=self.interaction_mode)
        self.fuse = DualStreamFusion(channels=128, dim=64, scales=4)
        self.decoder = DCRDecoder(dim=64)
        self.head = nn.Conv2d(64, 1, 1)

    def _encode_dual(self, a, b):
        features_a, features_b = [], []
        for index, layer in enumerate(self.encoder.features):
            a = layer(a)
            b = layer(b)
            if index == ENCODER_INTERACTION_INDEX["2"] and "s2" in self.interactions:
                a, b = self.interactions["s2"](a, b)
            elif index == ENCODER_INTERACTION_INDEX["3"] and "s3" in self.interactions:
                a, b = self.interactions["s3"](a, b)
            if index in ENCODER_FEATURE_INDICES:
                features_a.append(a)
                features_b.append(b)
        return features_a, features_b

    @staticmethod
    def _resize(logits, size):
        return F.interpolate(logits, size=size, mode="bilinear",
                             align_corners=False)

    def forward(self, a, b, return_aux=False):
        """Return four input-resolution probabilities, or logits and metadata."""
        features_a, features_b = self._encode_dual(a, b)
        m_list, d_list = self.dual_tar(features_a, features_b)
        enhanced = self.fuse(m_list, d_list)
        pyramid = self.decoder.forward_pyramid(enhanced)
        logits = tuple(
            self._resize(self.head(feature), a.shape[-2:])
            for feature in pyramid)
        if return_aux:
            return logits, {
                "arm": self.arm,
                "interaction_mode": self.interaction_mode,
                "interaction_stages": list(self.interactions.keys()),
            }
        return tuple(logit.sigmoid() for logit in logits)

    def predict(self, a, b):
        """Return final change probability at input resolution."""
        return self.forward(a, b)[0]

    def switch_to_deploy(self):
        self.dual_tar.switch_to_deploy()
        for interaction in self.interactions.values():
            interaction.switch_to_deploy()
        self.decoder.switch_to_deploy()
        return self

    def diagnostics(self):
        return {
            "arm": self.arm,
            "interaction_mode": self.interaction_mode,
            "interaction_stages": list(self.interactions.keys()),
        }
