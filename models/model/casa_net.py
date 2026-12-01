"""CASA-CD network: shared MobileNetV2, competitive TAR, DCR and a finest head.

Run1 keeps the shared encoder, the four-level ``cg`` TAR, the re-parameterised
DCR body and the unchanged training protocol.  The active HRA-LSD / hyperbolic
line is gone; the finest head is one of

``legacy``  Run13 guide-mode FineRefine, frozen as the same-round control;
``refine``  the new SSR (multi-channel semantics, T0, sub-pixel evidence);
``strac``   SSR plus the cross-date / cross-level compressed-KV attention.

Only the ``strac`` mode builds attention parameters.  ``forward`` keeps the
four-level deep-supervision contract ``(a, b, return_aux=False, mask=None)`` and
``predict`` returns the single primary probability.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.fine_refine import LegacyFineRefine, SubpixelSemanticRefine
from model.layers.diff_guide import GuideContext
from model.layers.strac import STRAC
from model.mobilenet_v2 import mobilenet_v2
from model.str_dcr import build_decoder
from model.str_tar import MultiScaleTAR

MODULES = ("legacy", "refine", "strac")


class STRACContext(GuideContext):
    """Shared DiffGuide plus the STRAC attention module.

    The guide is constructed first, so every arm receives the same guide tensors
    under the same context seed.  The attention block is part of ``context`` so
    the existing context optimiser groups keep their meaning.
    """

    mode = "strac"
    # The attention lives on the ordinary 2-D grid; the compression is the
    # mechanism, not a separate geometry.  Keep this value plain so the manifest
    # never implies a non-Euclidean space.
    geometry = "euclidean"
    writeback = "ssr_context_fusion"

    def __init__(self, channels=64, kv_mode="change", source_rep="rep",
                 chunk_windows=8, attention_checkpoint=False):
        super().__init__(channels)
        self.kv_mode = kv_mode
        self.source_rep = source_rep
        self.strac = STRAC(kv_mode=kv_mode, source_rep=source_rep,
                           chunk_windows=chunk_windows,
                           attention_checkpoint=attention_checkpoint)

    # ------------------------------------------------------------------ diagnostics
    def begin_diagnostics(self):
        super().begin_diagnostics()
        self.strac.diag_sink = self._note_compression

    def finish_diagnostics(self):
        self.strac.diag_sink = None
        return super().finish_diagnostics()

    def _note_compression(self, prefix, weights):
        from model.layers.compress_kv import prototype_stats
        stats = prototype_stats(weights)
        for key, value in stats.items():
            if key == "cells":
                self.note(f"{prefix}.{key}", value.numel(), 1)
            else:
                self.note(f"{prefix}.{key}", value.sum(), value.numel())

    def axis_report(self):
        report = super().axis_report()
        report.update(self.strac.axis_report())
        return report


class CASANet(nn.Module):
    """Shared encoder, TAR/DCR trunk and one of the three Run1 heads."""

    def __init__(self, pretrained_path=None, module="strac", context_seed=2333,
                 tar_variant="cg", decoder_variant="reparam",
                 kv_mode="change", source_rep="rep", chunk_windows=8,
                 attention_checkpoint=False):
        super().__init__()
        if module not in MODULES:
            raise ValueError(f"module must be one of {MODULES}, got {module!r}")
        if tar_variant != "cg":
            raise ValueError("Run1 uses the competitive cg TAR")
        if decoder_variant != "reparam":
            raise ValueError("Run1 uses the re-parameterised DCR decoder")
        if module != "strac" and (kv_mode != "change" or source_rep != "rep"):
            raise ValueError("--kv-mode/--source-rep are only valid with --module strac")
        self.module = module
        self.tar_variant = tar_variant
        self.decoder_variant = decoder_variant
        self.kv_mode = kv_mode
        self.source_rep = source_rep

        self.encoder = mobilenet_v2(pretrained_path)
        self.tar = MultiScaleTAR((24, 32, 96, 320), dim=64,
                                 use_temporal_aux=True, use_dcr_aux=True,
                                 use_residual=True, variant=tar_variant,
                                 return_difference=True)
        self.decoder = build_decoder(dim=64, use_aux=True, use_residual=True,
                                     variant=decoder_variant)
        self.head = nn.Conv2d(64, 1, 1)
        # The head is built before the context, exactly like Run13, so the legacy
        # control reproduces the frozen initial weights under the same seed.
        if module == "legacy":
            self.fine = LegacyFineRefine(stem_channels=32, dim=64)
        else:
            self.fine = SubpixelSemanticRefine(with_context=module == "strac")
        with torch.random.fork_rng():
            torch.manual_seed(context_seed)
            if module == "strac":
                self.context = STRACContext(channels=64, kv_mode=kv_mode,
                                            source_rep=source_rep,
                                            chunk_windows=chunk_windows,
                                            attention_checkpoint=attention_checkpoint)
            else:
                self.context = GuideContext(channels=64)

    @staticmethod
    def _resize(logits, size):
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def _features(self, a, b, return_aux=False):
        """One shared encoder/TAR/DCR pass and the guide logits it needs."""
        encoder_a, encoder_b = self.encoder(a), self.encoder(b)
        tar, difference = self.tar(encoder_a[1:], encoder_b[1:])
        pyramid = self.decoder.forward_pyramid(tar)
        needs_auxiliary = self.training or return_aux
        guide, auxiliary = None, None
        if needs_auxiliary:
            guide = self.context.guide(difference)
            auxiliary = dict(guide_logits=guide)
        elif self.module == "strac" and self.kv_mode == "change":
            guide = self.context.guide(difference[:2])
        return dict(encoder_a=encoder_a, encoder_b=encoder_b, pyramid=pyramid,
                    difference=difference, guide=guide, auxiliary=auxiliary)

    def _primary(self, features, a, b, mask=None):
        """The single primary prediction shared by ``forward``, ``predict`` and probes."""
        pyramid = features["pyramid"]
        stem_a, stem_b = features["encoder_a"][0], features["encoder_b"][0]
        if self.module == "legacy":
            base = self._resize(self.head(pyramid[0]), stem_a.shape[-2:])
            primary = self.fine(base, torch.cat((stem_a, stem_b), 1))
            return self._resize(primary, a.shape[-2:])
        semantic1 = self.fine.project_semantics(pyramid[0])
        condition = self._resize(semantic1, stem_a.shape[-2:])
        context = None
        if self.module == "strac":
            semantic2 = self.fine.project_semantics(pyramid[1])
            guide = None
            if self.kv_mode == "change":
                guide = tuple(features["guide"][:2])
            context = self.context.strac(stem_a, stem_b,
                                         features["encoder_a"][1:3],
                                         features["encoder_b"][1:3],
                                         condition, (semantic1, semantic2), guide)
        return self.fine(a, b, stem_a, stem_b, condition, context)

    def forward(self, a, b, return_aux=False, mask=None):
        """Return four probabilities, or raw logits and the guide supervision."""
        if a.shape != b.shape:
            raise ValueError("the two dates must share shape")
        features = self._features(a, b, return_aux=return_aux)
        primary = self._primary(features, a, b, mask=mask)
        logits = (primary, *(self._resize(self.head(feature), a.shape[-2:])
                             for feature in features["pyramid"][1:]))
        return (logits, features["auxiliary"]) if return_aux else tuple(
            value.sigmoid() for value in logits)

    def predict(self, a, b):
        """Return the primary change probability without the guide or extra heads."""
        features = self._features(a, b)
        return self._primary(features, a, b).sigmoid()

    def switch_to_deploy(self):
        if getattr(self, "deploy", False):
            return self
        self.tar.switch_to_deploy()
        self.decoder.switch_to_deploy()
        self.fine.switch_to_deploy()
        if self.module == "strac":
            self.context.strac.switch_to_deploy()
        self.deploy = True
        return self

    def diagnostics(self):
        return self.context.diagnostics()
