"""Branch counterfactuals of one trained Run1 arm on validation data.

A variant is produced with the default-off switches the model itself exposes
(``SubpixelSemanticRefine.forward(drop=...)`` and ``STRAC.forward(drop=...)``) or
by replacing the compression weights, never by re-implementing a forward.  That
keeps every variant inside the trained parameter space and makes the ``full``
variant a bit-exact check of the patches.

Coverage: the probe walks the whole validation split by default (``--limit``
truncates the last batch to an exact image count).  For every variant it reports
F1/precision/recall, absolute and RMS logit change with the 0.5 XOR count,
boundary F1 at 1/2 px, the four 256² area strata and the background FP rate, and
saves the full variant's per-image TP/FP/FN to ``<name>-per-image.npy``.

Variant availability is per arm: LEGACY has no U/T0/R and no attention, so it
reports only ``full``; REFINE reports the SSR branches; the STRAC arms report the
SSR, attention and assignment variants.  Unavailable variants are absent instead
of carrying fabricated zeros.
"""
import numpy as np
import torch

import common
from model.metric_tool import ComponentRecall

# name -> (kind, argument)
SSR_VARIANTS = {
    "full": ("none", None),
    "no_U_direct": ("fine", ("U",)),
    "no_T0": ("fine", ("T0",)),
    "no_R": ("fine", ("R",)),
    "only_U": ("fine", ("T0", "R")),
    "only_detail": ("fine", ("U", "T0")),
}
FUSION_VARIANTS = {"no_C": ("fine", ("C",)), **SSR_VARIANTS}
STRAC_VARIANTS = {
    "no_sem_condition": ("strac", ("sem",)),
    "local_only": ("strac", ("global",)),
    "global_only": ("strac", ("local",)),
    "swap_kv_direction": ("strac", ("swap",)),
    "fixed_assignment": ("weights", "fixed"),
    "uniform_assignment": ("weights", "uniform"),
}


def variants_for(arm, with_context):
    table = dict(FUSION_VARIANTS if with_context else SSR_VARIANTS)
    if arm.startswith("STRAC"):
        table.update(STRAC_VARIANTS)
    return table


def _patch_fine(model, drop):
    original = model.fine.forward

    def patched(a, b, stem_a, stem_b, u, context=None):
        return original(a, b, stem_a, stem_b, u, context, drop=drop)
    model.fine.forward = patched
    return lambda: setattr(model.fine, "forward", original)


def _patch_strac_drop(model, drop):
    strack = model.context.strac
    original = strack.forward

    def patched(*args, **kwargs):
        return original(*args, drop=drop, **kwargs)
    strack.forward = patched
    return lambda: setattr(strack, "forward", original)


def _patch_weights(model, mode):
    """Replace the learned assignment by fixed/checkerboard or uniform prototypes."""
    strack = model.context.strac
    original = strack.weights_for

    def patched(guide, scale, batch, device, dtype=None):
        height = width = 128 // (2 ** scale)
        cell = 4 * scale
        cells = height // cell, width // cell
        shape = (batch, cells[0], cells[1], 2, cell * cell)
        if mode == "fixed":
            from model.layers.compress_kv import fixed_cell_weights
            return fixed_cell_weights(cell, batch, cells[0], cells[1], device,
                                      dtype or torch.float32)
        return torch.full(shape, 0.5, device=device, dtype=dtype or torch.float32)
    strack.weights_for = patched
    return lambda: setattr(strack, "weights_for", original)


def apply_variant(model, spec):
    kind, argument = spec
    if kind == "none":
        return lambda: None
    if kind == "fine":
        return _patch_fine(model, argument)
    if kind == "strac":
        return _patch_strac_drop(model, argument)
    if kind == "weights":
        return _patch_weights(model, argument)
    raise ValueError(f"unknown variant kind {kind!r}")


def counts(logits, target):
    predicted = logits > 0
    truth = target > 0.5
    return (float((predicted & truth).sum()), float((predicted & ~truth).sum()),
            float((~predicted & truth).sum()))


def band_counts(logits, target, radius, module):
    """Counts restricted to the boundary band (pixels outside are forced negative)."""
    region = module.mask_boundary(target, radius=radius) > 0
    return counts(logits.masked_fill(~region, -1e4), target.masked_fill(~region, 0))


def dataset_pass(model, arm, batches, device, module):
    variants = variants_for(arm, hasattr(model.fine, "with_context") and model.fine.with_context)
    tally = {name: dict(tp=0.0, fp=0.0, fn=0.0, abs=0.0, sq=0.0, xor=0.0, n=0.0,
                        band1=[0.0, 0.0, 0.0], band2=[0.0, 0.0, 0.0],
                        components=ComponentRecall(), images=0)
             for name in variants}
    per_image = []
    for image, target in batches:
        image, target = image.to(device), target.to(device)
        with torch.no_grad():
            reference = model(image[:, :3], image[:, 3:], return_aux=False)[0]
        for name, spec in variants.items():
            undo = apply_variant(model, spec)
            with torch.no_grad():
                logits = model(image[:, :3], image[:, 3:], return_aux=False)[0]
            undo()
            entry = tally[name]
            tp, fp, fn = counts(logits, target)
            entry["tp"] += tp
            entry["fp"] += fp
            entry["fn"] += fn
            delta = logits - reference
            entry["abs"] += float(delta.abs().sum())
            entry["sq"] += float((delta ** 2).sum())
            entry["xor"] += float(((logits > 0) != (reference > 0)).sum())
            entry["n"] += float(logits.numel())
            for radius, key in ((1, "band1"), (2, "band2")):
                band_tp, band_fp, band_fn = band_counts(logits, target, radius, module)
                entry[key][0] += band_tp
                entry[key][1] += band_fp
                entry[key][2] += band_fn
            entry["components"].update((logits > 0).cpu().numpy()[:, 0],
                                       (target > 0.5).cpu().numpy()[:, 0])
            entry["images"] += logits.shape[0]
            if name == "full":
                per_image.append(dict(tp=tp, fp=fp, fn=fn))
    results = {}
    for name, entry in tally.items():
        tp, fp, fn = entry["tp"], entry["fp"], entry["fn"]
        scores = entry["components"].scores()
        tiny = scores["by_area"]["1-16"]
        total_pixels = entry["n"]
        predicted = entry["components"].predicted_pixels
        truth_pixels = entry["components"].gt_positive_pixels
        background = max(total_pixels - truth_pixels, 1)
        results[name] = dict(
            images=entry["images"],
            f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn) if tp + fn else None,
            mean_abs_logit=entry["abs"] / entry["n"],
            rms_logit=(entry["sq"] / entry["n"]) ** 0.5,
            xor_fraction=entry["xor"] / entry["n"],
            boundary_f1_1=2 * entry["band1"][0] / (2 * entry["band1"][0]
                                                   + entry["band1"][1] + entry["band1"][2]),
            boundary_f1_2=2 * entry["band2"][0] / (2 * entry["band2"][0]
                                                   + entry["band2"][1] + entry["band2"][2]),
            tiny_component_recall=tiny["component_recall"],
            tiny_pixel_recall=tiny["pixel_recall"],
            tiny_detected=f"{tiny['detected']}/{tiny['components']}",
            background_fp_rate=(predicted - entry["components"].tp_pixels.sum()) / background)
    return results, per_image


def pairing_check(model, device):
    """Batch pairing must not leak context between samples (B=2, then swap)."""
    torch.manual_seed(0)
    a = torch.randn(2, 3, 256, 256, device=device)
    b = torch.randn(2, 3, 256, 256, device=device)
    with torch.no_grad():
        batch = model(a, b, return_aux=False)[0]
        single = model(a[:1], b[:1], return_aux=False)[0]
        swapped = model.predict(torch.cat((a[1:], a[:1])), torch.cat((b[1:], b[:1])))
    return dict(same_sample_batch_gap=float((batch[:1] - single).abs().max()),
                distinct_sample_gap=float((batch[:1] - batch[1:]).abs().max()),
                swapped_output_gap=float((swapped[:1] - swapped[1:]).abs().max()),
                swapped_vs_original=float((swapped[:1] - batch[:1]).abs().max()))


def main():
    parser = common.common_parser(__doc__)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    checkpoint = common.resolve_checkpoint(args)
    model = common.load(args.arm, checkpoint, args.seed, trained=not args.dry_run,
                        device=args.device, kind=args.checkpoint_kind)
    module = common.training_module()
    loader = (common.synthetic_loader(args.batch_size, args.synthetic) if args.synthetic
              else common.val_loader(args.dataset, args.batch_size, workers=2))
    batches = list(common.batches(loader, args.limit))
    results, per_image = dataset_pass(model, args.arm, batches, args.device, module)
    payload = dict(common.provenance(args, model),
                   evaluated_images=results["full"]["images"],
                   batch_size=args.batch_size, variants=list(results),
                   results=results, pairing=pairing_check(model, args.device),
                   note="variants share the trained weights; full must be bit-exact")
    stem = common.output_path(args, "branch")
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(stem.with_suffix(".npy")), np.asarray(
        [(row["tp"], row["fp"], row["fn"]) for row in per_image], dtype=np.float64))
    common.write(stem, payload)


if __name__ == "__main__":
    main()
