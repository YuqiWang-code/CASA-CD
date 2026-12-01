"""Counterfactual branch probe for a trained Run1 arm.

Each variant switches off exactly one evidence path of the 128² head and scores
the same validation images, so a report can attribute the delta to U, T0, R, C,
the guide-driven assignment or one attention half.  ``--dry-run`` skips the
checkpoint and only proves the plumbing on random weights.
"""
import contextlib
import json
import sys

import torch

import common
from model.layers.compress_kv import fixed_cell_weights
from model.layers.strac import _merge_heads, _split_heads


class Zero(torch.nn.Module):
    """Zeros with the channel count the replaced module would emit."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x, *args, **kwargs):
        return x.new_zeros(x.shape[0], self.channels, x.shape[-2], x.shape[-1])


def _zero_average(a, b):
    return b.new_zeros(b.shape[0], 32, b.shape[-2], b.shape[-1])


def attend_variant(strac, qw, local_k, local_v, global_k, global_v, mode):
    """One attention pass with the requested subset of KV (same chunking)."""
    import torch.nn.functional as F

    def swap(tensor):
        return torch.cat((tensor[1::2], tensor[0::2]), dim=0)

    if mode == "swap_dates":
        local_k, local_v = swap(local_k), swap(local_v)
        global_k, global_v = swap(global_k), swap(global_v)
    pieces = []
    for first in range(0, 64, strac.chunk_windows):
        last = min(first + strac.chunk_windows, 64)
        width = last - first
        local = (local_k[:, first:last], local_v[:, first:last])
        global_ = (global_k[:, None].expand(-1, width, -1, -1),
                   global_v[:, None].expand(-1, width, -1, -1))
        if mode == "local_only":
            keys, values = local
        elif mode == "global_only":
            keys, values = global_
        else:
            keys = torch.cat((local[0], global_[0]), dim=2)
            values = torch.cat((local[1], global_[1]), dim=2)
        query = qw[:, first:last]
        merged = F.scaled_dot_product_attention(_split_heads(query), _split_heads(keys),
                                                _split_heads(values), dropout_p=0.0,
                                                is_causal=False)
        pieces.append(_merge_heads(merged, width))
    return torch.cat(pieces, dim=1)


def _zero_weights(scale, batch, device, dtype, fixed):
    cell, grid = (4, 16) if scale == 1 else (8, 4)
    if fixed:
        return fixed_cell_weights(cell, batch, grid, grid, device, dtype)
    return torch.full((batch, grid, grid, 2, cell * cell), 1.0 / (cell * cell),
                      device=device, dtype=dtype)


@contextlib.contextmanager
def patched(model, variant):
    undo = []
    fine = model.fine
    strac = getattr(model.context, "strac", None)

    def replace(obj, name, value):
        undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def wrap_forward(u_zero, zero_context):
        original = fine.forward

        def forward(a, b, stem_a, stem_b, u, context=None):
            if u_zero:
                u = torch.zeros_like(u)
            if zero_context and context is not None:
                context = torch.zeros_like(context)
            return original(a, b, stem_a, stem_b, u, context)

        replace(fine, "forward", forward)

    if variant in {"no_R", "only_U"}:
        replace(fine, "raw", Zero(16))
    if variant in {"no_T0", "only_U"}:
        replace(fine.local, "average", _zero_average)
    if variant in {"no_U", "only_detail"}:
        wrap_forward(u_zero=True, zero_context=variant == "only_detail")
    if variant in {"no_C", "only_U"}:
        wrap_forward(u_zero=False, zero_context=True)
    if variant in {"fixed_assignment", "uniform_assignment"} and strac is not None:
        fixed = variant == "fixed_assignment"
        reference_dtype = next(strac.parameters()).dtype

        def weights_for(guide, scale, batch, device, dtype=None):
            return _zero_weights(scale, batch, device, dtype or reference_dtype, fixed)

        replace(strac, "weights_for", weights_for)
    if variant in {"local_only", "global_only", "swap_dates"} and strac is not None:
        replace(strac, "attend",
                lambda qw, lk, lv, gk, gv: attend_variant(strac, qw, lk, lv, gk, gv, variant))
    try:
        yield model
    finally:
        for obj, name, original in reversed(undo):
            setattr(obj, name, original)


VARIANTS = ("full", "no_U", "no_T0", "no_R", "no_C", "only_U", "only_detail",
            "fixed_assignment", "uniform_assignment", "local_only", "global_only", "swap_dates")
ATTENTION_ONLY = {"local_only", "global_only", "swap_dates"}


def main():
    parser = common.common_parser(__doc__)
    parser.add_argument("--variants", nargs="*", default=None)
    args = parser.parse_args()
    model = common.load(args.arm, args.checkpoint, args.seed,
                        trained=not args.dry_run, device=args.device)
    module = common.training_module()
    loader = (common.synthetic_loader(args.batch_size, args.synthetic)
              if args.synthetic else common.val_loader(args.dataset, args.batch_size))
    has_attention = getattr(model.context, "strac", None) is not None
    variants = args.variants or [v for v in VARIANTS if has_attention or v not in ATTENTION_ONLY]
    reference_batch = next(iter(loader))
    with torch.no_grad():
        reference_logits, _ = model(reference_batch[0][:, :3].to(args.device),
                                    reference_batch[0][:, 3:].to(args.device), return_aux=True)
    payload = dict(protocol="casa_strac_run1_v1", arm=args.arm, dataset=args.dataset,
                   checkpoint=args.checkpoint, dry_run=args.dry_run, variants={})
    for variant in variants:
        rows = []
        with patched(model, variant):
            with torch.no_grad():
                loss, score = module.evaluate(model, loader, args.device, per_image=rows)
        with patched(model, variant), torch.no_grad():
            variant_logits, _ = model(reference_batch[0][:, :3].to(args.device),
                                      reference_batch[0][:, 3:].to(args.device), return_aux=True)
        delta = float((variant_logits[0] - reference_logits[0]).abs().mean())
        payload["variants"][variant] = dict(loss=float(loss), f1=float(score["F1"]),
                                            precision=float(score["precision"]),
                                            recall=float(score["recall"]),
                                            mean_logit_delta=delta)
        print(f"[BRANCH] {variant:18s} f1={score['F1']:.4f} "
              f"p={score['precision']:.4f} r={score['recall']:.4f} "
              f"|dlogit|={delta:.3e}")
        if variant == "full" and rows:
            import numpy as np
            np.save(str(common.output_path(args, "branch-per-image")).replace(".json", ".npy"),
                    np.asarray(rows, dtype=np.int64))
    common.write(common.output_path(args, "branch"), payload)


if __name__ == "__main__":
    main()
