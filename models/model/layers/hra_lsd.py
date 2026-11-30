"""HRA-LSD: semantic-conditioned local spatial decomposition on the 128x128 stem.

The module does not compress spatial positions and does not build global
queries or prototypes.  Each date is embedded with a shared LayerNorm + 1x1
projection; a shared 3x3 local average forms a per-date regional reference, and
the two dates are compared in the common tangent space anchored at the midpoint
of the two references.  The resulting regional change ``L`` and local detail
``H`` are turned into a residual on the FineRefine hidden features, gated by a
low-cost semantic condition read from the DCR's finest fused map.

``DiffGuide`` is the single-layer training-only guide used by every Run13 arm;
``DiffGuideContext`` is the CTRL arm (guide only, no residual).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.layers.lorentz_ops import spatial_change_split


def channel_norm(layer, x):
    """Apply a channel-wise normalisation to an NCHW tensor."""
    return layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DiffGuide(nn.Module):
    """Training-only change guide on the four temporal-difference maps."""

    geometry = "none"

    def __init__(self, channels=64):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.guide = nn.Conv2d(channels, 1, 1)

    def forward(self, difference):
        return tuple(self.guide(channel_norm(self.norm, feature)) for feature in difference)


class DiffGuideContext(nn.Module):
    """CTRL arm: the shared DiffGuide and an identity feature path."""

    geometry = "none"
    value_geometry = "not_used"
    key_mode = "none"
    compression_power = 0
    support_power = 0
    self_reference = False
    grid_sizes = ()
    tokens_per_scale = (0, 0, 0, 0)

    def __init__(self, channels=64):
        super().__init__()
        self.guide = DiffGuide(channels)
        self.last_diag = {}

    def make_guide(self, difference):
        return dict(guide_logits=self.guide(difference))

    def diagnostics(self):
        return {}

    def forward(self, tar, difference=None, return_aux=False):
        auxiliary = self.make_guide(difference) if return_aux else None
        return list(tar), auxiliary

    def axis_report(self):
        return dict(geometry="none", evidence_channels=0, writeback="none",
                    neighbourhood="none", prototypes=False, kv_tokens=0,
                    grid_sizes=[])


class HRALocalDecomposition(nn.Module):
    """Shared local low-pass / detail decomposition with semantic write-back.

    ``detail=False`` keeps the same parameters and semantic path but zeroes the
    high-frequency block (the E_LOW control); it is not a cheaper code path and
    must not be reported as one.
    """

    def __init__(self, geometry="euclidean", detail=True, d=8, stem_channels=16):
        super().__init__()
        if geometry not in ("euclidean", "lorentz"):
            raise ValueError(f"unknown geometry: {geometry!r}")
        self.geometry = geometry
        self.detail = detail
        self.d = d
        self.norm = nn.LayerNorm(stem_channels)
        self.project = nn.Conv2d(stem_channels, d, 1, bias=False)
        self.mix = nn.Conv2d(2 * d, 16, 1, bias=False)
        self.local = nn.Conv2d(16, 16, 3, padding=1, groups=16,
                               padding_mode="replicate", bias=False)
        self.semantic = nn.Conv2d(64, 16, 1, bias=False)
        self.gate = nn.Conv2d(32, 16, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.out = nn.Conv2d(16, 64, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(64))
        self.collect_diag = False
        self.last_diag = {}

    def embed(self, feature):
        feature = channel_norm(self.norm, feature).contiguous()
        return self.project(feature) / math.sqrt(self.d)

    def evidence(self, stem_a, stem_b):
        """Per-position 2d-channel evidence: |regional change| and |local detail|."""
        if stem_a.shape != stem_b.shape:
            raise ValueError("the two dates must have the same stem shape")
        a, b = self.embed(stem_a), self.embed(stem_b)
        with torch.autocast(device_type=a.device.type, enabled=False):
            low, high = spatial_change_split(a.float(), b.float(), self.geometry)
        if not self.detail:
            high = torch.zeros_like(high)
        return torch.cat((low.abs(), high.abs()), 1).to(self.mix.weight.dtype)

    def forward(self, stem_a, stem_b, d1, fine_hidden):
        if stem_a.shape[-2:] != fine_hidden.shape[-2:]:
            raise ValueError("the stem and the FineRefine hidden map must share H/W")
        evidence = self.evidence(stem_a, stem_b)
        hidden = F.silu(self.mix(evidence))
        hidden = hidden + F.silu(self.local(hidden))
        semantic = F.interpolate(self.semantic(d1.float()), size=hidden.shape[-2:],
                                 mode="bilinear", align_corners=False)
        gate = 0.25 + 0.75 * torch.sigmoid(self.gate(torch.cat((semantic, hidden), 1)))
        delta = self.out(gate * hidden)
        update = self.gamma[None, :, None, None] * delta
        if self.collect_diag:
            with torch.no_grad():
                self.last_diag = dict(
                    geometry=self.geometry, detail=bool(self.detail),
                    evidence_rms=float(evidence.square().mean().sqrt()),
                    delta_rms=float(delta.square().mean().sqrt()),
                    update_rms=float(update.square().mean().sqrt()),
                    gamma_rms=float(self.gamma.square().mean().sqrt()),
                    gate_mean=float(gate.mean()), gate_min=float(gate.min()),
                )
        return fine_hidden + update.to(fine_hidden.dtype)


class HRALSDContext(nn.Module):
    """Run13 context: shared guide plus the local decomposition write-back."""

    geometry = "relational_local"
    value_geometry = "not_used"
    key_mode = "none"
    compression_power = 0
    support_power = 0
    self_reference = False
    grid_sizes = ()
    tokens_per_scale = (0, 0, 0, 0)

    def __init__(self, channels=64, stem_channels=16, geometry="euclidean",
                 detail=True, d=8):
        super().__init__()
        # the guide is created first so CTRL and every LSD arm share its
        # initialisation bit for bit under the same context seed
        self.guide = DiffGuide(channels)
        self.residual = HRALocalDecomposition(geometry=geometry, detail=detail,
                                              d=d, stem_channels=stem_channels)
        self.last_diag = {}

    @property
    def collect_diag(self):
        return self.residual.collect_diag

    @collect_diag.setter
    def collect_diag(self, value):
        self.residual.collect_diag = bool(value)

    def make_guide(self, difference):
        return dict(guide_logits=self.guide(difference))

    def refine(self, stem_a, stem_b, d1, fine_hidden):
        return self.residual(stem_a, stem_b, d1, fine_hidden)

    def diagnostics(self):
        # Always report the last saved measurement: the training loop turns the
        # collector on for the evaluation pass and off again before printing, so
        # gating on ``collect_diag`` here would drop every diagnostic.
        return dict(self.residual.last_diag)

    def axis_report(self):
        return dict(geometry=self.residual.geometry,
                    detail=bool(self.residual.detail),
                    input_stem=0, input_channels=16,
                    embed_dim=self.residual.d,
                    evidence_channels=2 * self.residual.d,
                    neighbourhood="3x3_replicate_uniform_lowpass",
                    writeback="post_fine_refine_hidden",
                    local_mix="pw16+dw3x3+gamma+pw16to64",
                    semantic_condition="dcr_finest_pw64to16_upsample",
                    prototypes=False, kv_tokens=0, grid_sizes=[])
