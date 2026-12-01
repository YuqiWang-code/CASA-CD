"""Prototype / KV-usage probe for a trained STRAC arm.

Runs the trained weights over validation images and describes how the two soft
prototypes are actually used: normalised entropy, separation, degenerate cells,
token mass, and how much the assignment follows the change guide.  No weights
are modified.
"""
import json

import numpy as np
import torch

import common
from model.layers.compress_kv import cell_weights, prototype_summary


def summarise(weights):
    """weights: [B, Gh, Gw, 2, n] -> flat statistics."""
    mass = weights.sum(dim=-1)                      # [B, Gh, Gw, 2]
    report = prototype_summary(weights)
    report["mass_mean"] = float(mass.mean())
    report["prototype_mass_imbalance"] = float((mass[..., 0] - mass[..., 1]).abs().mean())
    dominant = mass.argmax(dim=-1)
    report["dominant_fraction"] = float((dominant == 0).float().mean())
    # participation ratio 1/sum(w^2) in [1, n]: how many of the n cell pixels
    # the two prototypes actually split the cell between
    participation = 1.0 / (weights ** 2).sum(dim=-1).clamp_min(1e-12)
    report["participation_mean"] = float(participation.mean())
    report["participation_min"] = float(participation.min())
    return report


def main():
    parser = common.common_parser(__doc__)
    args = parser.parse_args()
    model = common.load(args.arm, args.checkpoint, args.seed,
                        trained=not args.dry_run, device=args.device)
    loader = (common.synthetic_loader(args.batch_size, args.synthetic)
              if args.synthetic else common.val_loader(args.dataset, args.batch_size))
    strac = getattr(model.context, "strac", None)
    if strac is None:
        raise SystemExit("token_probe needs a STRAC arm (--arm STRAC_FIXED/PLAIN/FULL)")
    payload = dict(protocol="casa_strac_run1_v1", arm=args.arm, dataset=args.dataset,
                   checkpoint=args.checkpoint, dry_run=args.dry_run, kv_mode=strac.kv_mode,
                   levels={}, guide_following={})
    batches = 0
    collected = {1: [], 2: []}
    agreement = []
    with torch.no_grad():
        for index, (image, target) in enumerate(loader):
            if args.limit and index >= args.limit:
                break
            image = image.to(args.device).float()
            features = model._features(image[:, :3], image[:, 3:])
            guide = features.get("guide")
            if strac.kv_mode == "change" and guide is None:
                guide = model.context.guide(features["difference"])
            for scale in (1, 2):
                weights = strac.weights_for(guide[scale - 1] if guide is not None else None,
                                            scale, image.shape[0], image.device)
                collected[scale].append(weights.cpu())
            if guide is not None:
                # does the soft assignment follow the guide?  Compare cell scores
                # to the guide aggregated per cell for the first level.
                scores = cell_weights(guide[0], 4, "change")
                z = scores[..., 0] - scores[..., 1]
                agreement.append(float(z.mean()))
            batches += 1
    for scale in (1, 2):
        if collected[scale]:
            payload["levels"][str(scale)] = summarise(torch.cat(collected[scale], dim=0))
    payload["guide_following"]["mean_prototype_score"] = (
        float(np.mean(agreement)) if agreement else None)
    payload["images"] = batches
    common.write(common.output_path(args, "token"), payload)


if __name__ == "__main__":
    main()
