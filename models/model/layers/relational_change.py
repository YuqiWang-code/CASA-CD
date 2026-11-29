"""Local, position-aligned relational change evidence for the Run12 HRA.

The Run11 HRA read the *fused* TAR feature ``T_s`` and retrieved over class
prototypes, so every query aggregated a whole scale into a handful of tokens and
lost the target's identity and its spatial correspondence.  This module reads the
raw two-date encoder features before fusion and compares them where they are:

* ``s0`` (24 channels, 64x64) of the shared MobileNetV2 gives ``z`` per date.
* A shared ``LayerNorm -> 1x1`` projection maps both dates to ``width`` dims.
* Per position we build a 21-channel evidence field ``R``: the absolute centre
  displacement, the centre distance, and four neighbour-relation differences.
* A 1x1 projection maps ``R`` back to the decoder width and a zero-initialised
  per-channel gate writes it into the DCR finest level ``d1`` (64x64) before the
  head and ``FineRefine``.

The Euclidean and Lorentz variants share every parameter and only differ in the
distance used for the centre and the four relations, so ``H_REL - E_REL`` is a
single geometry axis.  There is no prototype compression, no global QK, no
support prior, no temperature and no level/gate path here.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.layers.lorentz_ops import point_sq_distance
from model.layers.pyramid_context import channel_norm

OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def neighbor_from_padded(xpad, height, width, dy, dx):
    """Crop the neighbour view ``(dy, dx)`` out of a replicate-padded map."""
    return xpad[..., 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]


class DiffGuide(nn.Module):
    """One shared training guide on the TAR difference stream.

    Run11 computed the control guide by normalising the difference stream twice
    (``norm_diff`` inside the HRA then ``norm`` inside ``AuxiliaryContext``) while
    the HRA arms normalised it once.  Run12 uses this single ``LayerNorm`` for
    every arm so the auxiliary objective is the same computation everywhere.
    """

    def __init__(self, channels=64):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.guide = nn.Conv2d(channels, 1, 1)

    def forward(self, difference):
        return tuple(self.guide(channel_norm(self.norm, feature)) for feature in difference)


class RelationalChangeResidual(nn.Module):
    """Position-aligned two-date relation differences, written back to ``d1``."""

    def __init__(self, in_ch=24, out_ch=64, width=16, geometry="euclidean", relations=True):
        super().__init__()
        if geometry not in ("euclidean", "lorentz"):
            raise ValueError(f"unknown relational geometry: {geometry!r}")
        self.width = width
        self.geometry = geometry
        self.relations = relations
        self.norm = nn.LayerNorm(in_ch)
        self.project = nn.Conv2d(in_ch, width, 1, bias=False)
        # POINT keeps the four relation columns but they are exact zeros, so it has
        # the same parameter count as E_REL/H_REL and the same output projection.
        self.out = nn.Conv2d(width + 1 + len(OFFSETS), out_ch, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(out_ch))
        self.collect_diag = True
        self.last_evidence_rms = 0.0

    def embed(self, feature):
        normalised = self.norm(feature.movedim(1, -1)).movedim(-1, 1)
        return self.project(normalised.contiguous()) / math.sqrt(self.width)

    def evidence(self, fa, fb):
        a, b = self.embed(fa), self.embed(fb)
        # The geometry is always evaluated in float32: autocast must not turn the
        # acosh into a half-precision branch.
        a, b = a.float(), b.float()
        height, width = a.shape[-2:]
        ta = tb = None
        if self.geometry == "lorentz":
            ta = (1 + a.square().sum(1, keepdim=True)).sqrt()
            tb = (1 + b.square().sum(1, keepdim=True)).sqrt()
        centre = point_sq_distance(a, b, self.geometry, ta, tb).log1p()
        maps = [(a - b).abs(), centre]
        if self.relations:
            ap = F.pad(a, (1, 1, 1, 1), mode="replicate")
            bp = F.pad(b, (1, 1, 1, 1), mode="replicate")
            tap = F.pad(ta, (1, 1, 1, 1), mode="replicate") if ta is not None else None
            tbp = F.pad(tb, (1, 1, 1, 1), mode="replicate") if tb is not None else None
            for dy, dx in OFFSETS:
                aj = neighbor_from_padded(ap, height, width, dy, dx)
                bj = neighbor_from_padded(bp, height, width, dy, dx)
                taj = neighbor_from_padded(tap, height, width, dy, dx) if tap is not None else None
                tbj = neighbor_from_padded(tbp, height, width, dy, dx) if tbp is not None else None
                da = point_sq_distance(a, aj, self.geometry, ta, taj).log1p()
                db = point_sq_distance(b, bj, self.geometry, tb, tbj).log1p()
                maps.append((da - db).abs())
        else:
            maps.extend(torch.zeros_like(centre) for _ in OFFSETS)
        return torch.cat(maps, dim=1)

    def forward(self, fa, fb, decoded):
        assert fa.shape == fb.shape, (fa.shape, fb.shape)
        assert fa.shape[-2:] == decoded.shape[-2:], (fa.shape, decoded.shape)
        evidence = self.evidence(fa, fb)
        update = self.out(evidence.to(self.out.weight.dtype))
        residual = self.gamma[None, :, None, None] * update
        if self.collect_diag:
            self.last_evidence_rms = float(evidence.detach().square().mean().sqrt())
        return decoded + residual.to(decoded.dtype), residual


class RelationalContext(nn.Module):
    """Run12 HRA: the shared difference guide plus the local relation residual.

    It deliberately exposes the small surface ``make_guide``/``refine`` instead of
    the Run10 ``forward(tar, difference)`` contract; ``CASANet._decode`` owns the
    ordering because the evidence comes from ``s0`` and the write-back happens
    after the DCR.
    """

    geometry = "relational_local"
    value_geometry = "not_used"
    initial_compression_power = 0
    compression_power = 0
    support_power = 0
    self_reference = False
    key_mode = "none"
    grid_sizes = ()
    tokens_per_scale = (0, 0, 0, 0)

    def __init__(self, channels=64, in_ch=24, width=16, geometry="euclidean",
                 relations=True):
        super().__init__()
        # Construction order matters: the guide must be created first so that a
        # control arm and a relational arm have bit-identical guide parameters for
        # the same context seed.
        self.guide = DiffGuide(channels)
        self.residual = RelationalChangeResidual(in_ch=in_ch, out_ch=channels,
                                                 width=width, geometry=geometry,
                                                 relations=relations)
        self.collect_diag = True
        self.last_diag = {}

    def make_guide(self, difference):
        return dict(guide_logits=self.guide(difference))

    def refine(self, features_a, features_b, decoded):
        self.residual.collect_diag = self.collect_diag
        refined, residual = self.residual(features_a, features_b, decoded)
        if self.collect_diag:
            self.last_diag = dict(
                geometry=self.residual.geometry,
                relations=self.residual.relations,
                actual_evidence_rms=self.residual.last_evidence_rms,
                actual_residual_rms=float(residual.detach().square().mean().sqrt()),
                gamma_rms=float(self.residual.gamma.detach().square().mean().sqrt()),
            )
        return refined

    def axis_report(self):
        return dict(geometry=self.residual.geometry, relations=self.residual.relations,
                    width=self.residual.width, evidence_channels=(self.residual.width + 1
                                                                   + len(OFFSETS)),
                    grid_sizes=list(self.grid_sizes),
                    kv_tokens=sum(self.tokens_per_scale))


class DiffGuideContext(nn.Module):
    """Run12 control: identity on the main path, only the shared difference guide.

    It replaces ``--module none --guide-source diff`` for the Run12 control.  The
    historical Run11 control normalised the difference stream twice (once in
    ``AuxiliaryContext.norm_diff`` and once in its guide ``norm``); this control
    uses the same single ``LayerNorm`` as the relational arms so the guide
    objective has one computation graph in all four arms.
    """

    geometry = "none"
    value_geometry = "not_used"
    initial_compression_power = 0
    compression_power = 0
    support_power = 0
    self_reference = False
    key_mode = "none"
    grid_sizes = ()
    tokens_per_scale = (0, 0, 0, 0)

    def __init__(self, channels=64):
        super().__init__()
        self.guide = DiffGuide(channels)
        self.collect_diag = False
        self.last_diag = {}

    def make_guide(self, difference):
        return dict(guide_logits=self.guide(difference))

    def forward(self, tar, difference=None, return_aux=False):
        return list(tar), self.make_guide(difference)

    def axis_report(self):
        return dict(geometry="none", relations=False, width=0, evidence_channels=0,
                    grid_sizes=[], kv_tokens=0)
