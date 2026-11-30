"""CASA-CD network: shared MobileNetV2, competitive TAR, DCR and FineRefine.

The 64x64 decoder output is refined once at 128x128 against the raw stem.  The
Run13 local decomposition (``lsd``) writes a semantic-conditioned residual into
the FineRefine hidden features, so the finest prediction only sees local
structure after the semantic path has formed.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.mobilenet_v2 import mobilenet_v2
from model.str_dcr import build_decoder
from model.str_tar import MultiScaleTAR
from model.layers.hra_lsd import DiffGuideContext, HRALSDContext

MODULES = ("guide", "lsd")


class FineRefine(nn.Module):
    """One 128x128 refinement of the change logits, fused with the raw stem.

    ``1x1(1 + stem) -> BN -> SiLU -> DW3x3 -> BN -> SiLU -> 1x1 -> 0``, added to
    the upsampled logit.  The last 1x1 is zero-initialised, so the block starts
    as an exact identity.  ``features``/``head`` expose the hidden map and the
    final projection separately for the Run13 write-back.
    """

    def __init__(self, stem_channels=32, dim=64):
        super().__init__()
        self.stem_channels = stem_channels
        self.dim = dim
        self.deploy = False
        self.fuse = nn.Conv2d(1 + stem_channels, dim, 1, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, padding_mode="replicate",
                            groups=dim, bias=False)
        self.dw_norm = nn.BatchNorm2d(dim)
        self.out = nn.Conv2d(dim, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def head_in(self, logits, stem):
        """1x1 fusion -> BN -> SiLU: the 64-channel 128x128 feature map."""
        x = self.fuse(torch.cat((logits, stem), dim=1))
        if not self.deploy:
            x = self.norm(x)
        return F.silu(x)

    def head_out(self, hidden):
        """DW3x3 -> BN -> SiLU -> 1x1: spatial, non-linear read-out."""
        x = self.dw(hidden)
        if not self.deploy:
            x = self.dw_norm(x)
        return self.out(F.silu(x))

    def forward(self, logits, stem):
        return logits + self.head_out(self.head_in(logits, stem))

    def switch_to_deploy(self):
        """Keep the two BatchNorms: folding them is numerically unsafe here.

        The head runs at 128x128 where several channels are dead, so
        ``running_var`` reaches 1e-45 and ``gamma / sqrt(var + eps)`` reaches
        1e7.  A trained checkpoint showed a 4.8e-2 probability gap with the
        folded graph, while the two BatchNorms cost far less than a deploy graph
        that disagrees with the scored model.
        """
        return self


class CASANet(nn.Module):
    """Shared encoder, TAR/DCR trunk and one of the Run13 context heads."""

    def __init__(self, pretrained_path=None, module="guide", context_seed=2333,
                 tar_variant="cg", decoder_variant="reparam",
                 lsd_geometry="euclidean", lsd_detail=True, lsd_dim=16):
        super().__init__()
        if module not in MODULES:
            raise ValueError(f"module must be one of {MODULES}, got {module!r}")
        if tar_variant not in ("cg",):
            raise ValueError("Run13 uses the competitive cg TAR")
        if lsd_dim < 1:
            raise ValueError("the local embedding width must be positive")
        self.module = module
        self.tar_variant = tar_variant
        self.decoder_variant = decoder_variant
        self.encoder = mobilenet_v2(pretrained_path)
        self.tar = MultiScaleTAR((24, 32, 96, 320), dim=64,
                                 use_temporal_aux=True, use_dcr_aux=True,
                                 use_residual=True, variant=tar_variant,
                                 return_difference=True)
        self.decoder = build_decoder(dim=64, use_aux=True, use_residual=True,
                                     variant=decoder_variant)
        self.head = nn.Conv2d(64, 1, 1)
        self.fine = FineRefine(stem_channels=32, dim=64)
        with torch.random.fork_rng():
            torch.manual_seed(context_seed)
            if module == "guide":
                self.context = DiffGuideContext(channels=64)
            else:
                self.context = HRALSDContext(channels=64, stem_channels=16,
                                             geometry=lsd_geometry,
                                             detail=lsd_detail, d=lsd_dim)

    def _decode(self, a, b, return_aux=False):
        features_a, features_b = self.encoder(a), self.encoder(b)
        tar, difference = self.tar(features_a[1:], features_b[1:])
        needs_auxiliary = self.training or return_aux
        if self.module == "lsd":
            enhanced = list(tar)
            auxiliary = self.context.make_guide(difference) if needs_auxiliary else None
        else:
            enhanced, auxiliary = self.context(tar, difference,
                                               return_aux=needs_auxiliary)
        stem = torch.cat((features_a[0], features_b[0]), 1)
        pyramid = self.decoder.forward_pyramid(enhanced)
        return pyramid, auxiliary, stem, features_a[0], features_b[0]

    @staticmethod
    def _resize(logits, size):
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def _primary(self, coarse, semantic, stem, stem_a, stem_b, mask=None):
        """64x64 logit -> 128x128 FineRefine (plus optional HRA-LSD) -> logits.

        ``semantic`` is the DCR's finest fused map (64 channels at 64x64); it is
        the only semantic condition the local decomposition may read.
        """
        base = self._resize(coarse, stem.shape[-2:])
        hidden = self.fine.head_in(base, stem)
        if self.module == "lsd":
            # write-back happens before DW3x3 + BN + SiLU, so the update is
            # reshaped by a spatial convolution and a non-linearity instead of
            # being absorbed by the final linear 1x1 head.
            hidden = self.context.refine(stem_a, stem_b, semantic, hidden, mask=mask)
        return base + self.fine.head_out(hidden)

    def forward(self, a, b, return_aux=False, mask=None):
        """Return four probabilities, or raw logits and the guide supervision."""
        pyramid, auxiliary, stem, stem_a, stem_b = self._decode(a, b, return_aux=return_aux)
        primary = self._resize(self._primary(self.head(pyramid[0]), pyramid[0], stem,
                                             stem_a, stem_b, mask=mask), a.shape[-2:])
        logits = (primary, *(self._resize(self.head(feature), a.shape[-2:])
                             for feature in pyramid[1:]))
        return (logits, auxiliary) if return_aux else tuple(x.sigmoid() for x in logits)

    def predict(self, a, b):
        """Return the final change probability without auxiliary prediction heads."""
        pyramid, _, stem, stem_a, stem_b = self._decode(a, b)
        refined = self._primary(self.head(pyramid[0]), pyramid[0], stem, stem_a, stem_b)
        return self._resize(refined, a.shape[-2:]).sigmoid()

    def switch_to_deploy(self):
        self.tar.switch_to_deploy()
        self.decoder.switch_to_deploy()
        self.fine.switch_to_deploy()
        # the guide is training-only; keep the parameters for auxiliary evaluation
        return self

    def diagnostics(self):
        return self.context.diagnostics()
