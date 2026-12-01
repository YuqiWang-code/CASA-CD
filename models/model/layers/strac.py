"""STRAC: spatio-temporal re-parameterised, change-aware compressed-KV cross-attention.

One shared asymmetric multi-head attention reads the *other* date at two decoder
scales (64x64 and 32x32).  Queries are the full 128x128 grid conditioned on the
semantic SSR projection ``u``; keys are appearance projections of the source
features; values are the bidirectional ``BiTemporalSpatialRep`` pair features of
the same two dates fused with the shared semantic projection.  The guide logits
``G1``/``G2`` (or a fixed checkerboard in the control arm) compress every cell of
both scales into two soft prototypes, and the same weights are used by both dates
of K and by both directions of V.

Direction is explicit and asymmetric: ``Q_A`` reads ``K_B``/``V_AB`` and
``Q_B`` reads ``K_A``/``V_BA``.  Each 16x16 query window retrieves 8 local tokens
(2x2 cells x 2 prototypes at 64x64) and the 32 global tokens of the 32x32 grid,
so one query never sees more than 40 KV pairs per direction.

Run1 fixes the resolution: 256x256 input, 128x128 queries, 64x64 and 32x32
sources.  Any other shape raises instead of silently interpolating.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model.layers.compress_kv import (cell_weights, fixed_cell_weights,
                                      global_tokens, local_windows,
                                      pool_with_weights,
                                      q_windows, undo_q_windows)
from model.layers.diff_guide import channel_norm
from model.layers.temporal_spatial_rep import BiTemporalSpatialRep

HEADS = 4
HEAD_DIM = 8
DIM = 32
LEVEL1_CELL = 4
LEVEL2_CELL = 8
LOCAL_TOKENS = 8
GLOBAL_TOKENS = 32
KV_PER_QUERY = LOCAL_TOKENS + GLOBAL_TOKENS


def _split_heads(x):
    """``[B, W, N, C]`` -> ``[B*W, heads, N, head_dim]``."""
    b, w, n, c = x.shape
    return x.reshape(b * w, n, HEADS, HEAD_DIM).transpose(1, 2).contiguous()


def _merge_heads(x, width):
    """``[B*W, heads, N, head_dim]`` -> ``[B, W, N, C]``."""
    batch = x.shape[0] // width
    return x.transpose(1, 2).contiguous().reshape(batch, width, x.shape[2], DIM)


class STRAC(nn.Module):
    """Cross-date, cross-level, multi-head attention with compressed KV."""

    def __init__(self, dim=DIM, kv_mode="change", source_rep="rep",
                 chunk_windows=8, attention_checkpoint=False):
        super().__init__()
        if dim != DIM:
            raise ValueError("Run1 fixes the attention width at 32")
        if kv_mode not in ("fixed", "change"):
            raise ValueError(f"unknown kv mode: {kv_mode!r}")
        if source_rep not in ("plain", "rep"):
            raise ValueError(f"unknown source re-parameterisation: {source_rep!r}")
        self.dim = dim
        self.kv_mode = kv_mode
        self.source_rep = source_rep
        self.chunk_windows = int(chunk_windows)
        if not 1 <= self.chunk_windows <= 64:
            raise ValueError("chunk_windows must be an integer in [1, 64]")
        self.attention_checkpoint = bool(attention_checkpoint)
        self.last_diag = {}
        # Set by STRACContext during an explicit diagnostics window; never during
        # ordinary training or prediction.
        self.diag_sink = None

        self.q_norm_in = nn.LayerNorm(16)
        self.q_proj = nn.Conv2d(16 + dim + 2, dim, 1)
        self.q_norm = nn.LayerNorm(dim)

        self.k_norm1 = nn.LayerNorm(24)
        self.k_proj1 = nn.Conv2d(24 + 2, dim, 1)
        self.k_norm2 = nn.LayerNorm(32)
        self.k_proj2 = nn.Conv2d(32 + 2, dim, 1)
        self.k_out_norm = nn.LayerNorm(dim)

        aux = source_rep == "rep"
        self.v_rep1 = BiTemporalSpatialRep(24, dim, aux=aux)
        self.v_rep2 = BiTemporalSpatialRep(32, dim, aux=aux)
        self.v_proj = nn.Conv2d(2 * dim, dim, 1)
        self.out = nn.Conv2d(dim, dim, 1)

        self.register_buffer("coord128", self._coordinate(128), persistent=False)
        self.register_buffer("coord64", self._coordinate(64), persistent=False)
        self.register_buffer("coord32", self._coordinate(32), persistent=False)

    @staticmethod
    def _coordinate(size):
        """Pixel-centre coordinates in [-1, 1], channel order (x, y)."""
        axis = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        return torch.stack((x, y), dim=0).unsqueeze(0)

    def _coordinate_for(self, feature):
        size = feature.shape[-1]
        if feature.shape[-2] != size:
            raise ValueError(f"Run1 requires square source grids, got {tuple(feature.shape)}")
        buffer = {128: self.coord128, 64: self.coord64, 32: self.coord32}.get(size)
        if buffer is None:
            raise ValueError(f"unsupported source grid {size}; Run1 fixes 128/64/32")
        return buffer.to(device=feature.device, dtype=feature.dtype)

    def query(self, stem, semantic):
        """``Q_t = LN32(P_Q([LN16(S_t), U, coord]))`` on the full 128x128 grid."""
        if stem.shape[1] != 16 or tuple(stem.shape[-2:]) != (128, 128):
            raise ValueError(f"the query stem must be [B,16,128,128], got {tuple(stem.shape)}")
        if tuple(semantic.shape[1:]) != (self.dim, 128, 128):
            raise ValueError(f"the semantic condition must be [B,32,128,128], got "
                             f"{tuple(semantic.shape)}")
        coord = self._coordinate_for(stem).expand(stem.shape[0], -1, -1, -1)
        parts = torch.cat((channel_norm(self.q_norm_in, stem), semantic, coord), dim=1)
        return channel_norm(self.q_norm, self.q_proj(parts))

    def keys(self, feature, scale):
        """``K = P_K^s([LN(F_s), coord_s])`` before compression (both dates share it)."""
        norm, project = (self.k_norm1, self.k_proj1) if scale == 1 else (self.k_norm2, self.k_proj2)
        channels = 24 if scale == 1 else 32
        size = 64 if scale == 1 else 32
        if feature.shape[1] != channels or tuple(feature.shape[-2:]) != (size, size):
            raise ValueError(f"unexpected level-{scale} feature {tuple(feature.shape)}")
        coord = self._coordinate_for(feature).expand(feature.shape[0], -1, -1, -1)
        return project(torch.cat((channel_norm(norm, feature), coord), dim=1))

    def values(self, feature_a, feature_b, semantic, scale):
        """``V_AB/V_BA = P_V([T_AB/T_BA, S_s])`` from the bidirectional pair block."""
        rep = self.v_rep1 if scale == 1 else self.v_rep2
        if tuple(semantic.shape[1:]) != (self.dim, feature_a.shape[-2], feature_a.shape[-1]):
            raise ValueError(f"the level-{scale} semantic map does not match "
                             f"{tuple(feature_a.shape)}")
        t_ab, t_ba = rep(feature_a, feature_b)
        return (self.v_proj(torch.cat((t_ab, semantic), dim=1)),
                self.v_proj(torch.cat((t_ba, semantic), dim=1)))

    def weights_for(self, guide, scale, batch, device, dtype=torch.float32):
        """Two soft prototypes per cell; the same weights serve K_A/K_B and V_AB/V_BA."""
        if self.kv_mode == "change":
            if guide is None:
                raise ValueError("change-aware compression requires the guide logits")
            size = 64 if scale == 1 else 32
            if guide.dim() != 4 or guide.shape[0] != batch or guide.shape[1] != 1 \
                    or tuple(guide.shape[-2:]) != (size, size):
                raise ValueError(f"the level-{scale} guide must be [B,1,{size},{size}], "
                                 f"got {tuple(guide.shape)}")
            return cell_weights(guide, LEVEL1_CELL if scale == 1 else LEVEL2_CELL, "change")
        grid = 16 if scale == 1 else 4
        return fixed_cell_weights(LEVEL1_CELL if scale == 1 else LEVEL2_CELL, batch,
                                  grid, grid, device=device, dtype=dtype)

    def compress(self, feature, scale, weights, normalise):
        """Pool one K/V map with the shared assignment; LN32 on K tokens only."""
        p = LEVEL1_CELL if scale == 1 else LEVEL2_CELL
        tokens = pool_with_weights(feature, p, weights)
        if normalise:
            tokens = self.k_out_norm(tokens)
        return local_windows(tokens) if scale == 1 else global_tokens(tokens)

    def attend(self, qw, local_k, local_v, global_k, global_v):
        """Chunked SDPA over 64 query windows with 8 local + 32 global KV."""
        if local_k.shape[2] != LOCAL_TOKENS or global_k.shape[1] != GLOBAL_TOKENS:
            raise ValueError("unexpected local/global token counts")
        out = []
        for first in range(0, 64, self.chunk_windows):
            last = min(first + self.chunk_windows, 64)
            width = last - first
            k = torch.cat((local_k[:, first:last],
                           global_k[:, None].expand(-1, width, -1, -1)), dim=2)
            v = torch.cat((local_v[:, first:last],
                           global_v[:, None].expand(-1, width, -1, -1)), dim=2)
            q = qw[:, first:last]
            if self.attention_checkpoint and self.training:
                from torch.utils.checkpoint import checkpoint
                z = checkpoint(self._sdpa, _split_heads(q), _split_heads(k),
                               _split_heads(v), use_reentrant=False)
            else:
                z = self._sdpa(_split_heads(q), _split_heads(k), _split_heads(v))
            out.append(_merge_heads(z, width))
        return torch.cat(out, dim=1)

    @staticmethod
    def _sdpa(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

    def forward(self, stem_a, stem_b, levels_a, levels_b, u, semantics, guide=None, drop=()):
        """Return ``C`` [B,32,128,128] for the SSR fusion.

        ``levels_a``/``levels_b`` are the 64x64 and 32x32 features of each date,
        ``u`` is the 128x128 semantic condition and ``semantics`` holds the
        per-scale projections ``(S1, S2)``.
        """
        if len(levels_a) != 2 or len(levels_b) != 2 or len(semantics) != 2:
            raise ValueError("STRAC reads exactly the 64x64 and 32x32 source levels")
        unknown = set(drop) - {"local", "global", "swap", "sem"}
        if unknown:
            raise ValueError(f"unknown STRAC counterfactual {sorted(unknown)}")
        if "sem" in drop:
            u = torch.zeros_like(u)
        batch, device = stem_a.shape[0], stem_a.device
        weights1 = self.weights_for(guide[0] if guide is not None else None, 1,
                                    batch, device)
        weights2 = self.weights_for(guide[1] if guide is not None else None, 2,
                                    batch, device)

        k1_a = self.compress(self.keys(levels_a[0], 1), 1, weights1, True)
        k1_b = self.compress(self.keys(levels_b[0], 1), 1, weights1, True)
        k2_a = self.compress(self.keys(levels_a[1], 2), 2, weights2, True)
        k2_b = self.compress(self.keys(levels_b[1], 2), 2, weights2, True)

        v1_ab, v1_ba = self.values(levels_a[0], levels_b[0], semantics[0], 1)
        v2_ab, v2_ba = self.values(levels_a[1], levels_b[1], semantics[1], 2)
        v1_ab = self.compress(v1_ab, 1, weights1, False)
        v1_ba = self.compress(v1_ba, 1, weights1, False)
        v2_ab = self.compress(v2_ab, 2, weights2, False)
        v2_ba = self.compress(v2_ba, 2, weights2, False)

        # Q_A -> K_B/V_AB, Q_B -> K_A/V_BA; both directions in one batch.
        qw = q_windows(torch.cat((self.query(stem_a, u), self.query(stem_b, u)), dim=0))
        local_k = torch.cat((k1_b, k1_a), dim=0)
        local_v = torch.cat((v1_ab, v1_ba), dim=0)
        global_k = torch.cat((k2_b, k2_a), dim=0)
        global_v = torch.cat((v2_ab, v2_ba), dim=0)
        if "swap" in drop:  # retrieve from the same date instead of the partner
            local_k, global_k = torch.cat((k1_a, k1_b), dim=0), torch.cat((k2_a, k2_b), dim=0)
            local_v, global_v = torch.cat((v1_ba, v1_ab), dim=0), torch.cat((v2_ba, v2_ab), dim=0)
        if "local" in drop:
            local_k = torch.zeros_like(local_k)
            local_v = torch.zeros_like(local_v)
        if "global" in drop:
            global_k = torch.zeros_like(global_k)
            global_v = torch.zeros_like(global_v)

        merged = self.attend(qw, local_k, local_v, global_k, global_v)
        context = undo_q_windows(merged)
        ab, ba = context.chunk(2, dim=0)
        if self.diag_sink is not None:
            self.diag_sink("compression.level1", weights1)
            self.diag_sink("compression.level2", weights2)
        return self.out((ab + ba) * 0.5)

    def switch_to_deploy(self):
        """Fold the two source pair blocks; attention, LN and softmax stay."""
        self.v_rep1.switch_to_deploy()
        self.v_rep2.switch_to_deploy()
        return self

    def axis_report(self):
        """Truthful structure report for the run manifest."""
        return dict(
            mode="strac", prototypes=True, prototypes_per_cell=2,
            query_hw=[128, 128], query_tokens=2 * 128 * 128,
            source_hw=[64, 32], pool_sizes=[LEVEL1_CELL, LEVEL2_CELL],
            positions_per_cell=[LEVEL1_CELL ** 2, LEVEL2_CELL ** 2],
            unique_kv_tokens=[16 * 16 * 2, 4 * 4 * 2],
            kv_tokens=sum([16 * 16 * 2, 4 * 4 * 2]),
            grid_sizes=[16, 4],
            per_query_kv=KV_PER_QUERY, heads=HEADS, head_dim=HEAD_DIM,
            cross_date=True, cross_level=True, source_rep=self.source_rep,
            kv_mode=self.kv_mode, chunk_windows=self.chunk_windows,
            attention_checkpoint=bool(self.attention_checkpoint),
            window=16, windows=64, writeback="ssr_context_fusion")
