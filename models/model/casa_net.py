"""MobileNetV2 encoder -> DualStream -> decoder (DCR or plain) network."""
import torch
from torch import nn
from torch.nn import functional as F

from model.dual_tar import MultiScaleDualTAR
from model.layers.dual_stream_context import DualStreamContext, DualStreamFusion
from model.mobilenet_v2 import mobilenet_v2
from model.str_dcr import build_decoder


class EncoderFusion(nn.Module):
    """Bi-temporal baseline without DualStream: concat and 1x1 project each scale."""

    def __init__(self, in_channels=(24, 32, 96, 320), dim=64):
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Conv2d(2 * c, dim, 1, bias=False) for c in in_channels])

    def forward(self, pre_feats, post_feats):
        return [proj(torch.cat((pre, post), dim=1))
                for proj, pre, post in zip(self.projections, pre_feats, post_feats)]


class CASANet(nn.Module):
    def __init__(self, pretrained_path=None, module="dualstream", decoder="dcr",
                 dual_heads=1, dual_temp_init=0.5, dual_sep_margin=0.5,
                 dual_sep_radius=1.0, dual_guide_input="abs", detail_head=False,
                 detail_target="area", context_seed=2333, collect_diag=True):
        super().__init__()
        if module not in ("dualstream", "encoder"):
            raise ValueError(f"unknown module: {module}")
        if decoder not in ("dcr", "plain"):
            raise ValueError(f"unknown decoder: {decoder}")
        self.module = module
        self.decoder_name = decoder
        self.encoder = mobilenet_v2(pretrained_path)

        if module == "dualstream":
            self.dual_tar = MultiScaleDualTAR((24, 32, 96, 320), dim=64)
            with torch.random.fork_rng():
                torch.manual_seed(context_seed)
                self.context = DualStreamContext(
                    channels=64, heads=dual_heads, qk_dim=32,
                    temp_init=dual_temp_init, guide_input=dual_guide_input,
                    sep_margin=dual_sep_margin, sep_radius=dual_sep_radius,
                    collect_diag=collect_diag,
                )
            self.fuse = DualStreamFusion(dim=64, scales=4)
        else:
            self.encoder_fusion = EncoderFusion((24, 32, 96, 320), dim=64)

        self.decoder = build_decoder(decoder=decoder, dim=64, use_aux=True,
                                     use_residual=True)
        self.head = nn.Conv2d(64, 1, 1)

        self.detail = None
        self.detail_target = detail_target
        if detail_head:
            self.detail = nn.Sequential(
                nn.Conv2d(32, 64, 1, bias=False),
                nn.Conv2d(64, 64, 3, padding=1, padding_mode="replicate",
                          groups=64, bias=False),
                nn.SiLU(),
                nn.Conv2d(64, 1, 1),
            )
            nn.init.zeros_(self.detail[-1].weight)
            nn.init.zeros_(self.detail[-1].bias)

    def _decode(self, a, b, return_aux=False):
        features_a, features_b = self.encoder(a), self.encoder(b)
        if self.module == "dualstream":
            m_list, d_list = self.dual_tar(features_a[1:], features_b[1:])
            m_out, d_out, auxiliary = self.context(m_list, d_list,
                                                   return_aux=return_aux)
            enhanced = self.fuse(m_out, d_out)
        else:
            enhanced = self.encoder_fusion(features_a[1:], features_b[1:])
            auxiliary = None
        detail = (self.detail(torch.cat((features_a[0], features_b[0]), 1))
                  if self.detail is not None else None)
        return self.decoder.forward_pyramid(enhanced), auxiliary, detail

    @staticmethod
    def _resize(logits, size):
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def _primary(self, coarse, detail, size):
        primary = self._resize(coarse, size)
        return primary if detail is None else primary + self._resize(detail, size)

    def forward(self, a, b, return_aux=False):
        """Return four probabilities, or raw logits and optional auxiliary data."""
        pyramid, auxiliary, detail = self._decode(a, b, return_aux=return_aux)
        coarse = self.head(pyramid[0])
        primary = self._primary(coarse, detail, a.shape[-2:])
        if return_aux:
            auxiliary = dict(auxiliary or {})
            if detail is not None:
                auxiliary["detail_logits"] = (
                    self._resize(coarse, detail.shape[-2:]) + detail)
                auxiliary["detail_target"] = self.detail_target
        logits = (primary, *(self._resize(self.head(feature), a.shape[-2:])
                             for feature in pyramid[1:]))
        if return_aux:
            return logits, auxiliary
        return tuple(logit.sigmoid() for logit in logits)

    def predict(self, a, b):
        """Return final change probability at input resolution."""
        pyramid, _, detail = self._decode(a, b)
        return self._primary(self.head(pyramid[0]), detail, a.shape[-2:]).sigmoid()

    def switch_to_deploy(self):
        if hasattr(self, "dual_tar"):
            self.dual_tar.switch_to_deploy()
        self.decoder.switch_to_deploy()
        return self

    def diagnostics(self):
        if hasattr(self, "context"):
            return self.context.diagnostics()
        return {}
