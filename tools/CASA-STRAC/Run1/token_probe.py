"""Prototype statistics of the change-guided KV compression on validation data.

Reported per scale: the per-prototype entropy and participation of the soft
assignment, the separation ``|w+ - w-|``, the degenerate-cell fraction, and the
GT mass balance ``sum(w+ on GT cells) - sum(w- on GT cells)``.  The last number
is a diagnostics-only comparison: ground truth never enters the assignment, and
it is pooled over the whole split instead of holding every weight map in memory.

Earlier versions reported ``mass_mean``/``mass_imbalance``/``dominant_fraction``,
which are tautologies for a softmax and were removed.
"""
import numpy as np
import torch

import common
from model.layers.compress_kv import cell_weights, prototype_stats


def accumulate(entry, weights, target, scale):
    stats = prototype_stats(weights)
    entry["cells"] += int(stats["cells"].numel())
    for key in ("entropy_pos", "entropy_neg", "participation_pos",
                "participation_neg", "separation"):
        entry[key] += float(stats[key].sum())
    entry["degenerate"] += float(stats["degenerate"].sum())
    # GT mass balance at the cell grid: w+ attends changed cells, w- unchanged.
    grid = weights.shape[1], weights.shape[2]
    positive = torch.nn.functional.adaptive_avg_pool2d(target, grid)[:, 0] > 0.5
    positive = positive[:, None, :, :]  # [B,1,Gh,Gw]
    mass = (weights[:, :, :, 0] - weights[:, :, :, 1])  # [B,Gh,Gw,n]
    mass = mass.sum(dim=-1)  # [B,Gh,Gw]
    entry["gt_positive_mass"] += float((mass * positive[:, 0]).sum())
    entry["gt_negative_mass"] += float((mass * ~positive[:, 0]).sum())
    entry["cells_with_gt"] += int(positive.sum())


def summarise(entry, images):
    def mean(key):
        return entry[key] / entry["cells"] if entry["cells"] else None
    return dict(
        images=images, cells=entry["cells"],
        entropy_pos=mean("entropy_pos"), entropy_neg=mean("entropy_neg"),
        participation_pos=mean("participation_pos"),
        participation_neg=mean("participation_neg"),
        separation=mean("separation"),
        degenerate_fraction=(entry["degenerate"] / entry["cells"]
                             if entry["cells"] else None),
        gt_cells=entry["cells_with_gt"],
        gt_positive_mass=entry["gt_positive_mass"],
        gt_negative_mass=entry["gt_negative_mass"],
        gt_mass_balance=(entry["gt_positive_mass"] - entry["gt_negative_mass"]))


def main():
    parser = common.common_parser(__doc__)
    args = parser.parse_args()
    if not args.arm.startswith("STRAC"):
        raise SystemExit("prototype statistics only exist for the STRAC arms")
    torch.manual_seed(args.seed)
    checkpoint = common.resolve_checkpoint(args)
    model = common.load(args.arm, checkpoint, args.seed, trained=not args.dry_run,
                        device=args.device, kind=args.checkpoint_kind)
    if model.context.kv_mode != "change":
        raise SystemExit(f"{args.arm} uses the fixed assignment; nothing to measure")
    loader = (common.synthetic_loader(args.batch_size, args.synthetic) if args.synthetic
              else common.val_loader(args.dataset, args.batch_size, workers=2))
    batches = list(common.batches(loader, args.limit))
    entries = {1: {key: 0.0 for key in ("cells", "entropy_pos", "entropy_neg",
                                        "participation_pos", "participation_neg",
                                        "separation", "degenerate", "gt_positive_mass",
                                        "gt_negative_mass", "cells_with_gt")},
               2: {key: 0.0 for key in ("cells", "entropy_pos", "entropy_neg",
                                        "participation_pos", "participation_neg",
                                        "separation", "degenerate", "gt_positive_mass",
                                        "gt_negative_mass", "cells_with_gt")}}
    images = 0
    with torch.no_grad():
        for image, target in batches:
            image, target = image.to(args.device), target.to(args.device)
            features = model._features(image[:, :3], image[:, 3:])
            guide = features["guide"]
            if guide is None:
                guide = model.context.guide(features["difference"])
            guide = tuple(guide[:2])
            strack = model.context.strac
            for scale in (1, 2):
                weights = strack.weights_for(guide[scale - 1], scale,
                                             image.shape[0], image.device)
                accumulate(entries[scale], weights, target, scale)
            images += image.shape[0]
    payload = dict(common.provenance(args, model), evaluated_images=images,
                   batch_size=args.batch_size,
                   note="GT mass balance is diagnostic only; the assignment never "
                        "sees ground truth, and entropy/participation describe the "
                        "two prototypes of each cell",
                   scales={str(scale): summarise(entries[scale], images)
                           for scale in (1, 2)})
    common.write(common.output_path(args, "token"), payload)


if __name__ == "__main__":
    main()
