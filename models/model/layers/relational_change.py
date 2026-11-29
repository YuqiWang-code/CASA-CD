"""High-resolution local relational change refinement for Run12R.

Run11 retrieved over class prototypes built from the *fused* TAR feature, so a
query aggregated a whole scale into a handful of tokens and lost the target's
identity and its spatial correspondence.  Run12 moved the evidence before the
fusion but still read ``s0`` (24ch, 64x64) and wrote back into the DCR finest
level ``d1``.  Run12R keeps the same research question and moves the operator
one step finer:

* evidence comes from the raw encoder **stem** (16ch, 128x128), i.e. before any
  TAR fusion and before the first down-sampling of the change evidence;
* the centre evidence is a true hyperbolic displacement (midpoint Log +
  parallel transport to the origin) for the Lorentz arm, not an absolute
  difference of spatial coordinates;
* eight neighbours (four axis + four diagonal) contribute geodesic relation
  differences;
* the write-back happens after ``FineRefine`` on the 128x128 main logits, so
  the already trained control path is untouched and the shallow evidence is
  never down-sampled again.

There are no prototypes, no global QK, no support prior, no temperature and no
level/gate retrieval path.  ``HighResolutionRelationalResidual`` is the Run12R
operator; ``RelationalChangeResidual`` is the frozen Run12 64x64 operator kept
only for historical reference.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.layers.lorentz_ops import point_displacement_and_sq_distance, point_sq_distance
from model.layers.pyramid_context import channel_norm

# Run12 four-neighbour order: up, down, left, right.
OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))
# Run12R eight-neighbour order: up, down, left, right, up-left, up-right,
# down-left, down-right.
OFFSETS_8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def neighbor_from_padded(xpad, height, width, dy, dx):
    """Crop the neighbour view ``(dy, dx)`` out of a replicate-padded map."""
    return xpad[..., 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]


class DiffGuide(nn.Module):
    """One shared training guide on the TAR difference stream.

    Run11 computed the control guide by normalising the difference stream twice
    (``norm_diff`` inside the HRA then ``norm`` inside ``AuxiliaryContext``) while
    the HRA arms normalised it once.  Run12/Run12R use this single ``LayerNorm``
    for every arm so the auxiliary objective is the same computation everywhere.
    The guide is training-only and is skipped by the pure prediction path.
    """

    def __init__(self, channels=64):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.guide = nn.Conv2d(channels, 1, 1)

    def forward(self, difference):
        return tuple(self.guide(channel_norm(self.norm, feature)) for feature in difference)


class HighResolutionRelationalResidual(nn.Module):
    """Run12R operator: stem 16ch / 128x128 evidence, post-FineRefine write-back.

    Parameters (864 without the shared guide):

    =========================  =====
    shared ``LayerNorm(16)``       32
    shared ``1x1(16->16)``        256
    ``1x1(25->16)``               400
    ``DW3x3(16)``                 144
    ``gamma(16)``                  16
    ``1x1(16->1)``                 16
    =========================  =====

    ``gamma`` is zero-initialised while ``mix/local/out`` use their regular
    initialisation, so the operator starts as an identity but is not a dead
    branch: the first step can produce a non-zero task gradient on ``gamma``.
    No bias or BN is used, so zero evidence gives a zero correction even for a
    non-zero gamma.
    """

    def __init__(self, in_ch=16, hidden=16, width=16, geometry="euclidean", relations=True):
        super().__init__()
        if geometry not in ("euclidean", "lorentz"):
            raise ValueError(f"unknown relational geometry: {geometry!r}")
        self.in_ch = in_ch
        self.hidden = hidden
        self.width = width
        self.geometry = geometry
        self.relations = relations
        self.norm = nn.LayerNorm(in_ch)
        self.project = nn.Conv2d(in_ch, width, 1, bias=False)
        self.mix = nn.Conv2d(width + 1 + len(OFFSETS_8), hidden, 1, bias=False)
        self.local = nn.Conv2d(hidden, hidden, 3, padding=1,
                               padding_mode="replicate", groups=hidden, bias=False)
        self.gamma = nn.Parameter(torch.zeros(hidden))
        self.out = nn.Conv2d(hidden, 1, 1, bias=False)
        # diagnostics are off by default and never touch the device->CPU sync
        # path unless the caller explicitly turns them on for a sampled batch.
        self.collect_diag = False
        self.last_diag_stats = {}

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
        displacement, squared = point_displacement_and_sq_distance(a, b, self.geometry, ta, tb)
        maps = [displacement.abs(), squared.log1p()]
        if self.relations:
            ap = F.pad(a, (1, 1, 1, 1), mode="replicate")
            bp = F.pad(b, (1, 1, 1, 1), mode="replicate")
            tap = F.pad(ta, (1, 1, 1, 1), mode="replicate") if ta is not None else None
            tbp = F.pad(tb, (1, 1, 1, 1), mode="replicate") if tb is not None else None
            for dy, dx in OFFSETS_8:
                aj = neighbor_from_padded(ap, height, width, dy, dx)
                bj = neighbor_from_padded(bp, height, width, dy, dx)
                taj = neighbor_from_padded(tap, height, width, dy, dx) if tap is not None else None
                tbj = neighbor_from_padded(tbp, height, width, dy, dx) if tbp is not None else None
                da = point_sq_distance(a, aj, self.geometry, ta, taj).log1p()
                db = point_sq_distance(b, bj, self.geometry, tb, tbj).log1p()
                maps.append((da - db).abs())
        else:
            maps.extend(torch.zeros_like(maps[-1]) for _ in OFFSETS_8)
        return torch.cat(maps, dim=1)

    def forward(self, fa, fb, base_logits):
        assert fa.shape == fb.shape, (fa.shape, fb.shape)
        assert fa.shape[-2:] == base_logits.shape[-2:], (fa.shape, base_logits.shape)
        evidence = self.evidence(fa, fb)
        hidden = F.silu(self.mix(evidence))
        hidden = F.silu(self.local(hidden))
        residual = self.out(hidden * self.gamma[None, :, None, None])
        if self.collect_diag:
            self.last_diag_stats = dict(
                evidence_rms=evidence.detach().square().mean().sqrt(),
                residual_rms=residual.detach().square().mean().sqrt(),
                gamma_rms=self.gamma.detach().square().mean().sqrt(),
                displacement_rms=evidence.detach()[:, :self.width].square().mean().sqrt(),
                centre_distance_mean=evidence.detach()[:, self.width].mean(),
            )
        return base_logits + residual.to(base_logits.dtype)

    def diag(self):
        """Detached diagnostics, converted to floats only when explicitly asked."""
        return {name: float(value) for name, value in self.last_diag_stats.items()}


class LegacyRelationalChangeResidual(nn.Module):
    """Frozen Run12 operator: s0 24ch evidence written back to the 64x64 d1."""

    def __init__(self, in_ch=24, out_ch=64, width=16, geometry="euclidean", relations=True):
        super().__init__()
        if geometry not in ("euclidean", "lorentz"):
            raise ValueError(f"unknown relational geometry: {geometry!r}")
        self.width = width
        self.geometry = geometry
        self.relations = relations
        self.norm = nn.LayerNorm(in_ch)
        self.project = nn.Conv2d(in_ch, width, 1, bias=False)
        self.out = nn.Conv2d(width + 1 + len(OFFSETS), out_ch, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(out_ch))
        self.collect_diag = False
        self.last_evidence_rms = 0.0

    def embed(self, feature):
        normalised = self.norm(feature.movedim(1, -1)).movedim(-1, 1)
        return self.project(normalised.contiguous()) / math.sqrt(self.width)

    def evidence(self, fa, fb):
        a, b = self.embed(fa), self.embed(fb)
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
    """Run12R HRA: the shared difference guide plus the high-resolution residual.

    ``make_guide`` keeps the Run12 guide contract; ``refine`` takes the two raw
    encoder stems and the 128x128 base logits produced by ``FineRefine``.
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

    def __init__(self, channels=64, in_ch=16, width=16, geometry="euclidean",
                 relations=True):
        super().__init__()
        # Construction order matters: the guide must be created first so that a
        # control arm and a relational arm have bit-identical guide parameters for
        # the same context seed.
        self.guide = DiffGuide(channels)
        self.residual = HighResolutionRelationalResidual(
            in_ch=in_ch, hidden=width, width=width, geometry=geometry, relations=relations)
        self.collect_diag = False
        self.last_diag = {}

    def make_guide(self, difference):
        return dict(guide_logits=self.guide(difference))

    def refine(self, stem_a, stem_b, base_logits):
        self.residual.collect_diag = self.collect_diag
        refined = self.residual(stem_a, stem_b, base_logits)
        if self.collect_diag:
            self.last_diag = dict(geometry=self.residual.geometry,
                                  relations=self.residual.relations,
                                  **self.residual.diag())
        return refined

    def axis_report(self):
        return dict(geometry=self.residual.geometry, relations=self.residual.relations,
                    width=self.residual.width, input_stem=0,
                    input_channels=self.residual.in_ch, evidence_channels=(self.residual.width
                                                                           + 1 + len(OFFSETS_8)),
                    writeback="post_fine_128_logit",
                    neighbourhood=("eight" if self.residual.relations else "centre_only"),
                    local="PW25->16+SiLU+DW3x3+SiLU+gamma+PW16->1",
                    prototypes=False, grid_sizes=list(self.grid_sizes),
                    kv_tokens=sum(self.tokens_per_scale))

    def extra_repr(self):
        return f"geometry={self.residual.geometry}, relations={self.residual.relations}"


class DiffGuideContext(nn.Module):
    """Run12R control: identity on the main path, only the shared difference guide.

    The historical Run11 control normalised the difference stream twice (once in
    ``AuxiliaryContext.norm_diff`` and once in its guide ``norm``); this control
    uses the same single ``LayerNorm`` as the relational arms so the guide
    objective has one computation graph in all four arms.  The guide is
    training-only: ``predict()`` and eval forwards without ``return_aux`` skip it
    while the parameters stay registered for the auxiliary re-measurement.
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

    def forward(self, tar, difference=None, return_aux=False):
        auxiliary = self.make_guide(difference) if return_aux else None
        return list(tar), auxiliary

    def make_guide(self, difference):
        return dict(guide_logits=self.guide(difference))

    def axis_report(self):
        return dict(geometry="none", relations=False, width=0, input_stem=None,
                    input_channels=None, evidence_channels=0, writeback=None,
                    neighbourhood="centre_only", local=None, prototypes=False,
                    grid_sizes=list(self.grid_sizes), kv_tokens=sum(self.tokens_per_scale))
