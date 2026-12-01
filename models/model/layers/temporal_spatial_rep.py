"""Foldable bidirectional temporal + spatial re-parameterisation.

``BiTemporalSpatialRep`` stacks the two dates as ``[A; B]`` and ``[B; A]`` in the
batch dimension, so both directions are computed with one set of BatchNorms.  The
1x1 temporal projection is the existing ``TemporalRep1x1`` (concat + sum +
signed-difference, each with its own BN) and the spatial mixer is the existing
``RepDW3`` (3x3 + 1x3 + 3x1 + alpha identity).  Both fold exactly:

    W_A = W'_c,A + W'_s - W'_d,  W_B = W'_c,B + W'_s + W'_d,  b = b'_c+b'_s+b'_d
    W   = W'_3 + pad(W'_{1x3}) + pad(W'_{3x1}) + alpha I

The direction pair is averaged after the non-linearities, so the local output is
invariant to exchanging A and B while the shared signed-difference branch does
not cancel out.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.str_tar import TemporalRep1x1
from model.str_reparam import RepDW3, switch_module_to_deploy


class BiTemporalSpatialRep(nn.Module):
    """Shared temporal projection plus shared spatial mixer for both directions."""

    def __init__(self, cin, dim=32, aux=True):
        super().__init__()
        self.in_channels = cin
        self.dim = dim
        self.aux = bool(aux)
        self.temporal = TemporalRep1x1(cin, dim, use_aux=aux)
        self.spatial = RepDW3(dim, use_aux=aux, use_residual=True)

    def forward(self, a, b):
        if a.shape != b.shape:
            raise ValueError("the two dates must share shape")
        x = torch.cat((a, b), dim=0)
        y = torch.cat((b, a), dim=0)
        z = F.silu(self.temporal(x, y))
        z = F.silu(self.spatial(z))
        return z.chunk(2, dim=0)

    def average(self, a, b):
        """Symmetric local output: average of the two directions after SiLU."""
        t_ab, t_ba = self.forward(a, b)
        return (t_ab + t_ba) * 0.5

    def switch_to_deploy(self):
        self.temporal.switch_to_deploy()
        self.spatial.switch_to_deploy()
        return self


__all__ = ["BiTemporalSpatialRep", "switch_module_to_deploy"]
