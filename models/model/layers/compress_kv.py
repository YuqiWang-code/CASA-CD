"""Cell layout, guide-driven soft prototypes and window gather for STRAC.

The spatial compression keeps every source position in exactly one cell and pools
it with one of two softmax-normalised prototypes.  The same cell layout and the
same weights are used by both dates of K and by both directions of V, so the
compressed token at a cell index always refers to the same source positions.

Layout vocabulary (256x256 input):

=================  ==========  =========  ==========  ======================
tensor             shape in     cell size  grid        tokens
=================  ==========  =========  ==========  ======================
K/V level 1        64x64       4          16x16       16*16*2 = 512
K/V level 2        32x32       8          4x4         4*4*2   = 32
queries            128x128     16          8x8         8*8*256 = 16384
=================  ==========  =========  ==========  ======================
"""
import torch


def to_cells(x, p):
    """NCHW -> ``[B, Gh, Gw, p*p, C]`` with row-major position order."""
    if x.dim() != 4:
        raise ValueError(f"expected an NCHW tensor, got {tuple(x.shape)}")
    b, c, h, w = x.shape
    if h % p or w % p:
        raise ValueError(f"spatial size {(h, w)} is not divisible by cell size {p}")
    return (x.reshape(b, c, h // p, p, w // p, p)
            .permute(0, 2, 4, 3, 5, 1).reshape(b, h // p, w // p, p * p, c))


def cell_weights(g, p, mode):
    """Two soft prototypes per cell: ``[B, Gh, Gw, 2, p*p]``.

    ``change`` normalises the guide logits inside each cell (std floor 0.25,
    clip +-3) and applies softmax to ``z`` and ``-z``.  ``fixed`` ignores the
    content and uses the checkerboard pattern ``z_ij = (-1)^(i+j)``, which still
    produces two distinct soft prototypes with the same token budget.
    """
    if g.dim() != 4 or g.shape[1] != 1:
        raise ValueError(f"the guide must be [B,1,H,W], got {tuple(g.shape)}")
    x = to_cells(g.float(), p)[..., 0]
    if mode == "change":
        centred = x - x.mean(-1, keepdim=True)
        scale = (centred.square().mean(-1, keepdim=True) + 1e-6).sqrt().clamp_min(0.25)
        z = (centred / scale).clamp(-3.0, 3.0)
    elif mode == "fixed":
        z = fixed_scores(p, x.shape[0], x.shape[1], x.shape[2],
                         device=x.device, dtype=x.dtype)
    else:
        raise ValueError(f"unknown kv mode: {mode!r}")
    return torch.stack((z.softmax(-1), (-z).softmax(-1)), dim=-2)


def fixed_scores(p, batch, gh, gw, device=None, dtype=torch.float32):
    """Checkerboard scores ``[B, Gh, Gw, p*p]`` without touching the guide."""
    t = torch.arange(p, device=device)
    pattern = (1 - 2 * ((t[:, None] + t[None, :]) % 2)).to(dtype).flatten()
    return pattern.view(1, 1, 1, p * p).expand(batch, gh, gw, p * p)


def fixed_cell_weights(p, batch, gh, gw, device=None, dtype=torch.float32):
    """Two fixed soft prototypes per cell: ``[B, Gh, Gw, 2, p*p]``."""
    z = fixed_scores(p, batch, gh, gw, device=device, dtype=dtype)
    return torch.stack((z.softmax(-1), (-z).softmax(-1)), dim=-2)


def pool_with_weights(x, p, w):
    """Weighted prototype pooling: ``[B, Gh, Gw, 2, C]``."""
    cells = to_cells(x, p)
    if cells.shape[0] != w.shape[0] or cells.shape[1:3] != w.shape[1:3]:
        raise ValueError(f"cells {tuple(cells.shape)} and weights {tuple(w.shape)} disagree")
    if cells.shape[3] != w.shape[-1]:
        raise ValueError("the weight vector must cover every position of a cell")
    return torch.matmul(w.to(cells.dtype), cells)


def q_windows(q):
    """``[B, C, 128, 128]`` -> ``[B, 64, 256, C]`` (window order is row-major)."""
    b, c, h, w = q.shape
    if (h, w) != (128, 128):
        raise ValueError("Run1 fixes the query grid at 128x128")
    return to_cells(q, 16).reshape(b, 64, 256, c)


def local_windows(x):
    """``[B, 16, 16, 2, C]`` -> ``[B, 64, 8, C]`` ordered by 2x2 cells, two prototypes."""
    b = x.shape[0]
    if x.shape[1:4] != (16, 16, 2):
        raise ValueError(f"unexpected level-1 token grid {tuple(x.shape)}")
    return (x.reshape(b, 8, 2, 8, 2, 2, x.shape[-1])
             .permute(0, 1, 3, 2, 4, 5, 6).reshape(b, 64, 8, x.shape[-1]))


def global_tokens(x):
    """``[B, 4, 4, 2, C]`` -> ``[B, 32, C]``."""
    if x.shape[1:4] != (4, 4, 2):
        raise ValueError(f"unexpected level-2 token grid {tuple(x.shape)}")
    return x.reshape(x.shape[0], 32, x.shape[-1])


def undo_q_windows(x):
    """Inverse of :func:`q_windows`: ``[B, 64, 256, C]`` -> ``[B, C, 128, 128]``."""
    b = x.shape[0]
    if x.shape[1:3] != (64, 256):
        raise ValueError(f"unexpected window tensor {tuple(x.shape)}")
    c = x.shape[-1]
    return x.reshape(b, 8, 8, 16, 16, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, 128, 128)


def prototype_summary(weights):
    """Cheap diagnostics: normalised entropy and prototype separation."""
    w = weights.detach().float()
    positive, negative = w[..., 0, :], w[..., 1, :]
    entropy = -(positive.clamp_min(1e-12).log() * positive).sum(-1)
    normaliser = torch.log(torch.tensor(float(positive.shape[-1]),
                                        device=w.device, dtype=w.dtype))
    return dict(entropy=(entropy / normaliser.clamp_min(1e-12)).mean().item(),
                separation=(positive - negative).abs().sum(-1).mean().item(),
                degenerate=(positive - negative).abs().sum(-1).lt(1e-4).float().mean().item())
