"""The finest prediction head: the new SSR and the frozen Run13 control.

``SubpixelSemanticRefine`` (SSR) replaces the single-channel logit refinement
with a direct 256x256 prediction: the DCR's finest semantic map (``U``), a
bidirectional local spatio-temporal block on the 128x128 stems (``T0``), the
full-resolution sub-pixel difference evidence (``R``) and the STRAC context
(``C``) are fused, mixed and rearranged into the four sub-pixel logits of every
2x2 block.  There is no coarse-logit bypass and no zero-initialised gate.

``LegacyFineRefine`` keeps the Run13 guide-mode head bit for bit (its two
BatchNorms are not folded, because the 128x128 head has near-dead channels with
``running_var`` down to 1e-45).  It is only used by the ``LEGACY`` control arm.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import skip_init

from model.layers.temporal_spatial_rep import BiTemporalSpatialRep
from model.str_dcr import RepLocalBlock
from model.str_reparam import fold_conv_bn

FUSE_SEED = 0x5F0
EXTRA_SEED = 0x5F1
COMMON_COLUMNS = 80


class SubpixelSemanticRefine(nn.Module):
    """Fuse U/T0/R/(C) and predict 256x256 logits through PixelShuffle."""

    def __init__(self, with_context=False, dim=32, stem_channels=16):
        super().__init__()
        # Run1 fixes this interface; the channel arithmetic below assumes it.
        if dim != 32:
            raise ValueError("Run1 fixes the SSR width at 32")
        if stem_channels != 16:
            raise ValueError("Run1 fixes the 128x128 stem at 16 channels")
        self.with_context = bool(with_context)
        self.dim = dim
        self.deploy = False
        self.sem = nn.Conv2d(64, dim, 1)
        self.local = BiTemporalSpatialRep(stem_channels, dim, aux=True)
        self.raw = nn.Conv2d(12, 16, 1)
        # skip_init keeps the shared 80 columns on the same RNG path whether or
        # not the 32 context columns exist; the two groups are then drawn from
        # dedicated generators so the comparison is explicit, not incidental.
        self.fuse = skip_init(nn.Conv2d, COMMON_COLUMNS + (dim if self.with_context else 0),
                              dim, 1, bias=False)
        self._init_fuse()
        self.norm = nn.BatchNorm2d(dim)
        self.mix = RepLocalBlock(dim, use_aux=True, use_residual=True)
        self.out = nn.Conv2d(dim, 4, 1)
        nn.init.zeros_(self.out.bias)

    def _init_fuse(self):
        columns = self.fuse.weight.shape[1]
        common = torch.empty(self.dim, COMMON_COLUMNS, 1, 1)
        nn.init.kaiming_uniform_(common, a=math.sqrt(5),
                                 generator=torch.Generator().manual_seed(FUSE_SEED))
        weight = torch.empty(self.dim, columns, 1, 1)
        weight[:, :COMMON_COLUMNS] = common
        if columns > COMMON_COLUMNS:
            extra = torch.empty(self.dim, columns - COMMON_COLUMNS, 1, 1)
            nn.init.kaiming_uniform_(extra, a=math.sqrt(5),
                                     generator=torch.Generator().manual_seed(EXTRA_SEED))
            scale = 0.25 * float(common.std()) / max(float(extra.std()), 1e-12)
            weight[:, COMMON_COLUMNS:] = extra * scale
        with torch.no_grad():
            self.fuse.weight.copy_(weight)

    def project_semantics(self, feature):
        """Shared 64->32 semantic projection, one activation per call."""
        if feature.shape[1] != 64:
            raise ValueError(f"the semantic projection expects 64 channels, got "
                             f"{feature.shape[1]}")
        return F.silu(self.sem(feature))

    def forward(self, a, b, stem_a, stem_b, u, context=None, drop=()):
        """Fuse ``[U, T0, R(, C)]``; ``drop`` is a diagnostics-only switch.

        ``drop`` never changes the default path (the empty tuple is bit-exact with
        the trained model); ``tools/CASA-STRAC/Run1/branch_probe.py`` uses it for
        the published counterfactuals instead of re-implementing the head.
        """
        if tuple(a.shape[-2:]) != (256, 256) or tuple(stem_a.shape[-2:]) != (128, 128):
            raise ValueError("Run1 fixes the input at 256x256 and the stem at 128x128")
        if tuple(u.shape[1:]) != (self.dim, 128, 128):
            raise ValueError(f"the semantic condition must be [B,32,128,128], got "
                             f"{tuple(u.shape)}")
        unknown = set(drop) - {"U", "T0", "R", "C"}
        if unknown:
            raise ValueError(f"unknown SSR counterfactual {sorted(unknown)}")
        local = self.local.average(stem_a, stem_b)
        raw = F.silu(self.raw(F.pixel_unshuffle((a - b).abs(), 2)))
        if "U" in drop:
            u = torch.zeros_like(u)
        if "T0" in drop:
            local = torch.zeros_like(local)
        if "R" in drop:
            raw = torch.zeros_like(raw)
        parts = [u, local, raw]
        if self.with_context:
            if context is None or context.shape != u.shape:
                raise ValueError("the STRAC context must match the 32x128x128 condition")
            if "C" in drop:
                context = torch.zeros_like(context)
            parts.append(context)
        elif context is not None:
            raise ValueError("the REFINE head does not accept an attention context")
        fused = self.fuse(torch.cat(parts, dim=1))
        if not self.deploy:
            fused = self.norm(fused)
        return F.pixel_shuffle(self.out(self.mix(F.silu(fused))), 2)

    def switch_to_deploy(self):
        if self.deploy:
            return self
        kernel, bias = fold_conv_bn(self.fuse.weight, None, self.norm)
        channels = self.fuse.weight.shape[1]
        folded = nn.Conv2d(channels, self.dim, 1, bias=True)
        folded.weight.data = kernel.float().to(self.fuse.weight.device)
        folded.bias.data = bias.float().to(self.fuse.weight.device)
        del self.norm
        self.fuse = folded
        self.mix.switch_to_deploy()
        self.local.switch_to_deploy()
        self.deploy = True
        return self


class LegacyFineRefine(nn.Module):
    """Run13 guide-mode head: 1x1(1+stem) -> BN -> SiLU -> DW3x3 -> BN -> SiLU -> 1x1.

    The last 1x1 is zero-initialised, so the block starts as an exact identity.
    ``switch_to_deploy`` deliberately keeps both BatchNorms: folding them was
    measured at a 4.8e-2 probability gap on a trained checkpoint.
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
        return self
