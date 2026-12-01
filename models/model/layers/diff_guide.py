"""Training-only change guide on the four propagated temporal-difference maps.

``DiffGuide`` is the single-layer guide shared by every Run1 arm: a per-position
LayerNorm over the 64 temporal-difference channels followed by a 1x1 projection
to one logit per position.  The guide is supervised with the unchanged area BCE
and, in the change-aware STRAC arms, it also drives the two soft KV prototypes.

The module keeps the Run13 weights and semantics bit for bit (LayerNorm(64) with
193 parameters), so the auxiliary objective is identical across arms.

Diagnostics are opt-in and side-effect free by default: ``collect_diag`` is
``False`` during normal training and prediction, and only an explicit
``begin_diagnostics()``/``finish_diagnostics()`` pair accumulates detached FP32
scalars on the device.  Nothing here calls ``.item()`` outside ``finish``, so a
plain forward never synchronises the GPU.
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
    geometry = "none"
    writeback = "none"
    grid_sizes = ()
    tokens_per_scale = (0, 0, 0, 0)

    def __init__(self, channels=64):
        super().__init__()
        self.guide = DiffGuide(channels)
        self.collect_diag = False
        self._diag_sums = {}
        self._diag_counts = {}
        self.last_diag = {}

    def make_guide(self, difference):
        return dict(guide_logits=self.guide(difference))

    # ------------------------------------------------------------------ diagnostics
    def begin_diagnostics(self):
        """Start a new accumulation window; never synchronises."""
        self._diag_sums = {}
        self._diag_counts = {}
        self.last_diag = {}

    def note(self, key, total, count=1):
        """Accumulate a detached scalar sum and its sample count (device side)."""
        if not self.collect_diag:
            return
        total = torch.as_tensor(total, dtype=torch.float32, device=self._diag_device())
        count = torch.as_tensor(count, dtype=torch.float32, device=total.device)
        if key in self._diag_sums:
            self._diag_sums[key] = self._diag_sums[key] + total
            self._diag_counts[key] = self._diag_counts[key] + count
        else:
            self._diag_sums[key] = total
            self._diag_counts[key] = count

    def _diag_device(self):
        for parameter in self.parameters():
            return parameter.device
        return torch.device("cpu")

    def finish_diagnostics(self):
        """Freeze the accumulated means into ``last_diag`` (one CPU transfer)."""
        finished = {}
        for key, total in self._diag_sums.items():
            count = self._diag_counts[key].clamp_min(1.0)
            finished[key] = float((total / count).item())
        self.last_diag = finished
        self._diag_sums = {}
        self._diag_counts = {}
        return dict(finished)

    def diagnostics(self):
        """Return the last finished diagnostics cache (never recompute here)."""
        return dict(self.last_diag)

    def forward(self, tar, difference=None, return_aux=False):
        auxiliary = self.make_guide(difference) if return_aux else None
        return list(tar), auxiliary

    def axis_report(self):
        return dict(mode=self.mode, geometry=self.geometry, evidence_channels=0,
                    writeback=self.writeback, neighbourhood="none",
                    prototypes=False, kv_tokens=0, grid_sizes=[],
                    query_hw=None, query_tokens=0, source_hw=[], pool_sizes=[],
                    positions_per_cell=[], unique_kv_tokens=0, per_query_kv=0,
                    heads=0, head_dim=0, cross_date=False, cross_level=False,
                    source_rep=None, kv_mode=None)


# Backwards-compatible name used by the Run1 runner and the audit scripts.
DiffGuideContext = GuideContext
