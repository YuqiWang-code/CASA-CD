"""Test 2: discriminative power of L / H, tiny objects, edges and texture.

The probe reuses ``common.extract_lsd`` (the frozen decomposition) and reports
region statistics of the scalar evidence ``e(V)=sqrt(mean_c V_c^2)``, ROC-AUC /
average precision for the plan's tasks, tiny-component centre/halo response and
the six counterfactual read-outs with full validation metrics.

Pixel scores for the AUC tasks are kept memory-bounded with a deterministic
fixed subsample (all positives, at most ``--negatives`` negatives per image).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

REGIONS = ("changed", "changed_edge", "changed_interior",
           "near_background", "far_background", "textured_background")
SIGNALS = ("prob_native", "stem_delta", "z_delta", "L", "H", "L_plus_H",
           "mix", "local", "gated", "update", "gate")
TASKS = ("change", "tiny", "tiny_textured", "edge")
ABLATIONS = {
    "native": dict(),
    "H_off": dict(detail=False),
    "L_off": dict(low_zero=True),
    "gate_constant": dict(gate_mode="constant_initial"),
    "gate_spatial_off": dict(gate_mode="constant_channel_mean"),
    "semantic_off": dict(semantic_zero=True),
}
NEGATIVES = dict(change="far_background", tiny="near_background",
                 tiny_textured="textured_background", edge="textured_background")
POSITIVES = dict(change="change_positive", tiny="tiny_positive",
                 tiny_textured="tiny_positive", edge="edge_positive")


def auc_ap(scores, labels):
    """ROC-AUC (tie-aware Mann-Whitney) and average precision."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return dict(auc=None, ap=None, positives=positives, negatives=negatives)
    order = np.argsort(-scores, kind="mergesort")
    ranked = labels[order]
    tp = np.cumsum(ranked)
    fp = np.cumsum(~ranked)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    ap = float((np.diff(np.concatenate(([0.0], recall))) * precision).sum())
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    cumulative = np.concatenate(([0.0], np.cumsum(counts)))
    average_rank = (cumulative[:-1] + cumulative[1:] + 1) / 2.0
    ranks = average_rank[inverse]
    auc = float((ranks[labels].sum() - positives * (positives + 1) / 2) /
                (positives * negatives))
    return dict(auc=auc, ap=ap, positives=positives, negatives=negatives)


def scalar_map(tensor):
    """Per-pixel scalar evidence: |x| for one channel, channel RMS otherwise."""
    if tensor.shape[1] == 1:
        return tensor[:, 0].abs()
    return tensor.square().mean(1).sqrt()


def dilate(mask, radius=2):
    tensor = torch.as_tensor(mask, dtype=torch.float32)[None, None]
    return (F.max_pool2d(tensor, 2 * radius + 1, 1, radius)[0, 0] > 0).numpy()


def subsample(values, mask, negative_budget, rng):
    """All positives plus a deterministic cap on the negatives."""
    positive = values[mask]
    return positive


def collect_pixels(value, positive, negative, budget, rng):
    """Return (scores, labels) with all positives and capped negatives."""
    pieces = []
    labels = []
    if positive.any():
        pieces.append(value[positive])
        labels.append(np.ones(int(positive.sum()), dtype=bool))
    if negative.any():
        indices = np.flatnonzero(negative.reshape(-1))
        if indices.size > budget:
            indices = np.sort(rng.choice(indices, size=budget, replace=False))
        flat = value.reshape(-1)
        pieces.append(flat[indices])
        labels.append(np.zeros(indices.size, dtype=bool))
    if not pieces:
        return None, None
    return np.concatenate(pieces).astype(np.float32), np.concatenate(labels)


def main():
    parser = C.parse_common(__doc__, lambda p: p.add_argument(
        "--negatives", type=int, default=2048,
        help="max negative pixels per image and task for the AUC tasks"))
    args = parser.parse_args()
    args.seed = C.seed_from(args)
    C.seed_everything()
    C.add_runtime(args.runtime_root)
    device = C.setup(args.device)
    run_dir = C.resolve_run(args.run_root, args.arm, args.dataset)
    ckpt_dir = C.resolve_checkpoint(args.checkpoint_root, args.arm, args.dataset)
    model, manifest, record = C.load_model(run_dir, ckpt_dir, args.checkpoint, device)
    torch.set_grad_enabled(False)
    if model.module != "lsd":
        raise SystemExit("discrimination needs an LSD arm (E_LOW / E_FULL / H_FULL)")
    out = Path(args.output_dir) / "discrimination"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.arm}_{args.seed}_{args.dataset}_{args.checkpoint}"
    loader, files = C.build_loader(args.dataset, "val", args.batch_size, 0)
    res = model.context.residual
    rng = np.random.default_rng(C.TEXTURE_SEED)

    stats = {name: {region: C.Histogram() for region in REGIONS} for name in SIGNALS}
    ratio = C.Histogram(low=0.0, high=1.0)
    counts = {name: C.Counts() for name in ABLATIONS}
    boundaries = {name: C.BoundaryCounts() for name in ABLATIONS}
    components = {name: C.component_accumulator() for name in ABLATIONS}
    pixel_scores = {task: {name: [] for name in SIGNALS} for task in TASKS}
    pixel_labels = {task: {name: [] for name in SIGNALS} for task in TASKS}
    halo = dict(center=[], halo=[], delta=[])
    texture_threshold = None
    index = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        a, b = images[:, :3], images[:, 3:]
        pyramid, _, stem, stem_a, stem_b = model._decode(a, b)
        coarse = model.head(pyramid[0])
        base = model._resize(coarse, stem.shape[-2:])
        fine = model.fine.head_in(base, stem)
        native = C.extract_lsd(res, stem_a, stem_b, pyramid[0])
        native_logits = base + model.fine.head_out(fine + native["update"].to(fine.dtype))
        native_prob = model._resize(native_logits, targets.shape[-2:]).sigmoid()
        evidence = {
            "prob_native": native_prob,
            "gate": native["used_gate"],
            "stem_delta": (stem_b - stem_a).abs(),
            "z_delta": (native["zb"] - native["za"]).abs(),
            "L": native["low"], "H": native["high"],
            "L_plus_H": native["low"] + native["high"],
            "mix": native["mix"], "local": native["local"],
            "gated": native["gated"], "update": native["update"],
        }
        for name in ABLATIONS:
            parts = native if name == "native" else C.extract_lsd(
                res, stem_a, stem_b, pyramid[0], **ABLATIONS[name])
            logits = base + model.fine.head_out(fine + parts["update"].to(fine.dtype))
            prob = model._resize(logits, targets.shape[-2:]).sigmoid()
            truth = targets[:, 0]
            counts[name].add(prob.cpu().numpy()[:, 0] > 0.5, truth.cpu().numpy() > 0.5)
            boundaries[name].add(prob.cpu().numpy()[:, 0] > 0.5, truth.cpu().numpy() > 0.5)
            components[name].update(prob[:, 0].cpu().numpy() > 0.5, truth.cpu().numpy() > 0)
        scalars = {}
        for name in SIGNALS:
            tensor = scalar_map(evidence[name]).detach().float()
            if tensor.shape[-1] != evidence["H"].shape[-1]:
                tensor = torch.nn.functional.interpolate(
                    tensor.unsqueeze(1), size=evidence["H"].shape[-2:],
                    mode="area").squeeze(1)
            scalars[name] = tensor.cpu().numpy()
        for offset in range(images.shape[0]):
            gt = targets[offset, 0].cpu().numpy() > 0
            masks = C.region_masks(gt)
            # evidence lives on the 128x128 stem grid: nearest downsample by 2
            masks128 = {name: value[::2, ::2] for name, value in masks.items()}
            masks["changed"] = masks["gt"]
            masks128["changed"] = masks128["gt"]
            first, second = C.denormalize(images[offset])
            gradient = C.texture_gradient(first, second)
            far = masks["far_background"]
            if texture_threshold is None:
                texture_threshold = float(np.quantile(gradient[far], 0.75)) if far.any() else 0.0
            masks["textured_background"] = far & (gradient >= texture_threshold)
            masks128["textured_background"] = masks128["far_background"] & (
                gradient[::2, ::2] >= texture_threshold)
            label_map, areas = C.label_components(gt)
            tiny_ids = np.flatnonzero((areas >= 1) & (areas <= 16)) + 1
            tiny_mask = np.isin(label_map, tiny_ids)
            region_masks = dict(
                change_positive=masks["gt"], change_negative=masks["far_background"],
                tiny_positive=tiny_mask, tiny_negative=masks["near_background"],
                tiny_textured_negative=masks["textured_background"],
                edge_positive=masks["changed_edge"],
                edge_negative=masks["textured_background"],
                far_background=masks["far_background"],
                near_background=masks["near_background"],
                textured_background=masks["textured_background"])
            for name in SIGNALS:
                value = scalars[name][offset]
                for region in REGIONS:
                    mask = masks128[region]
                    if mask.any():
                        stats[name][region].add(value[mask])
                if name == "L":
                    ratio.add((scalars["H"][offset] /
                               (np.abs(value) + np.abs(scalars["H"][offset]) + 1e-6)))
                for task in TASKS:
                    positive = region_masks[POSITIVES[task]][::2, ::2]
                    negative = region_masks[NEGATIVES[task]][::2, ::2]
                    scores, labels = collect_pixels(value, positive, negative,
                                                    args.negatives, rng)
                    if scores is not None:
                        pixel_scores[task][name].append(scores)
                        pixel_labels[task][name].append(labels)
            detail = scalars["H"][offset]
            gt_small = gt[::2, ::2]
            for component_id in tiny_ids[:16]:
                component = (label_map == component_id)[::2, ::2]
                halo_mask = dilate(component, 2) & ~gt_small
                if not halo_mask.any():
                    continue
                halo["center"].append(float(detail[component].mean()))
                halo["halo"].append(float(detail[halo_mask].mean()))
                halo["delta"].append(halo["center"][-1] - halo["halo"][-1])
        index += images.shape[0]
        if (index // max(1, images.shape[0])) % 10 == 0:
            print(f"[discrimination] {tag} {index}/{len(files)} images", flush=True)
        if args.limit and index >= args.limit:
            break

    rows = []
    for name in SIGNALS:
        for region in REGIONS:
            rows.append(dict(arm=args.arm, seed=args.seed, dataset=args.dataset,
                             checkpoint=args.checkpoint, signal=name, region=region,
                             **stats[name][region].summary()))
    C.write_csv(out / f"region_stats_{tag}.csv", rows)

    separation = []
    for name in SIGNALS:
        for task in TASKS:
            scores = pixel_scores[task][name]
            labels = pixel_labels[task][name]
            if not scores:
                continue
            values = np.concatenate(scores)
            truth = np.concatenate(labels)
            result = auc_ap(values, truth)
            separation.append(dict(arm=args.arm, seed=args.seed, dataset=args.dataset,
                                   checkpoint=args.checkpoint, signal=name, task=task,
                                   negative_class=NEGATIVES[task], **result))
    C.write_csv(out / f"separation_{tag}.csv", separation)

    metrics = []
    for name in ABLATIONS:
        score = counts[name].rates()
        spatial = boundaries[name].scores()
        comp = components[name].scores()
        metrics.append(dict(
            arm=args.arm, seed=args.seed, dataset=args.dataset,
            checkpoint=args.checkpoint, mode=name, images=index,
            f1=score["f1"], recall=score["recall"], precision=score["precision"],
            bf1_2px=spatial["boundary_2px"]["F1"],
            interior_f1=spatial["interior"]["F1"],
            tiny_component_recall=comp["by_area"]["1-16"]["component_recall"],
            tiny_pixel_recall=comp["by_area"]["1-16"]["pixel_recall"],
            background_fp_rate=comp["background"]["fp_rate"]))
    C.write_csv(out / f"gate_ablation_{tag}.csv", metrics)
    C.write_json(out / f"statistics_{tag}.json", dict(
        tag=tag, images=index, files=len(files), record=record,
        texture_threshold=texture_threshold,
        halo=dict(pairs=len(halo["delta"]),
                  center_mean=float(np.mean(halo["center"])) if halo["center"] else None,
                  halo_mean=float(np.mean(halo["halo"])) if halo["halo"] else None,
                  delta_mean=float(np.mean(halo["delta"])) if halo["delta"] else None),
        ratio_h_over_sum=ratio.summary(),
        histograms={name: {region: stats[name][region].summary() for region in REGIONS}
                    for name in SIGNALS},
        negatives_budget=args.negatives))
    print(f"[discrimination] {tag} images={index} "
          f"native_f1={metrics[0]['f1']:.4f} H_off_f1={metrics[1]['f1']:.4f} "
          f"L_off_f1={metrics[2]['f1']:.4f} "
          f"tiny_halo_delta={np.mean(halo['delta']) if halo['delta'] else None}")


if __name__ == "__main__":
    main()
