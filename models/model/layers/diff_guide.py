"""Training-only change guide on the four propagated temporal-difference maps.

``DiffGuide`` is the single-layer guide shared by every Run1 arm: a per-position
LayerNorm over the 64 temporal-difference channels followed by a 1x1 projection
to one logit per position.  The guide is supervised with the unchanged area BCE
and, in the change-aware STRAC arms, it also drives the two soft KV prototypes.

The module keeps the Run13 weights and semantics bit for bit (LayerNorm(64) with
193 parameters), so the auxiliary objective is identical across arms.
"""
import torch
from torch import nn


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


class GuideContext(nn.Module):
    """Base context: the shared DiffGuide and an identity feature path.

    ``LEGACY`` and ``REFINE`` use this context; ``STRAC`` subclasses it with the
    attention module so every arm keeps one guide graph and one guide seed.
    """

    mode = "guide"
    writeback = "none"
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

    def begin_diagnostics(self):
        return None

    def finish_diagnostics(self):
        return {}

    def forward(self, tar, difference=None, return_aux=False):
        auxiliary = self.make_guide(difference) if return_aux else None
        return list(tar), auxiliary

    def axis_report(self):
        return dict(mode=self.mode, geometry="none", evidence_channels=0,
                    writeback=self.writeback, neighbourhood="none",
                    prototypes=False, kv_tokens=0, grid_sizes=[],
                    query_hw=None, query_tokens=0, source_hw=[], pool_sizes=[],
                    tokens_per_cell=[], unique_kv_tokens=0, per_query_kv=0,
                    heads=0, head_dim=0, cross_date=False, cross_level=False,
                    source_rep=None, kv_mode=None)


# Backwards-compatible name used by the Run1 runner and the audit scripts.
DiffGuideContext = GuideContext
