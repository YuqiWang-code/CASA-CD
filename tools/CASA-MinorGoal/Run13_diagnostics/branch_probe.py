"""Test 1: branch contribution of the HRA update and the original FineRefine.

For a trained checkpoint the probe re-runs the frozen network once per batch and
evaluates five read-outs of the same 128x128 logit:

    full             base + head_out(fine + update)
    no_hra           base + head_out(fine)
    no_original_fine base + head_out(update)
    zero_hidden      base + head_out(0)
    coarse_only      base

``zero_hidden`` and ``coarse_only`` are kept apart: the DW3x3 + BN + SiLU + 1x1
head can turn a zero input into a non-zero logit correction.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


@torch.no_grad()
def readouts(model, a, b, gate_mode="native"):
    pyramid, _, stem, stem_a, stem_b = model._decode(a, b, return_aux=False)
    coarse = model.head(pyramid[0])
    base = model._resize(coarse, stem.shape[-2:])
    fine = model.fine.head_in(base, stem)
    if model.module == "lsd":
        parts = C.extract_lsd(model.context.residual, stem_a, stem_b, pyramid[0],
                              gate_mode=gate_mode)
        update = parts["update"].to(fine.dtype)
    else:
        parts = None
        update = torch.zeros_like(fine)
    zero = torch.zeros_like(fine)
    modes = {
        "full": base + model.fine.head_out(fine + update),
        "no_hra": base + model.fine.head_out(fine),
        "no_original_fine": base + model.fine.head_out(update),
        "zero_hidden": base + model.fine.head_out(zero),
        "coarse_only": base,
    }
    size = a.shape[-2:]
    return ({key: model._resize(value, size) for key, value in modes.items()},
            dict(fine=fine, update=update, base=base,
                 logits=model._resize(base + model.fine.head_out(fine + update), size)),
            parts)


def main():
    parser = C.parse_common(__doc__)
    args = parser.parse_args()
    args.seed = C.seed_from(args)
    C.seed_everything()
    C.add_runtime(args.runtime_root)
    device = C.setup(args.device)
    run_dir = C.resolve_run(args.run_root, args.arm, args.dataset)
    ckpt_dir = C.resolve_checkpoint(args.checkpoint_root, args.arm, args.dataset)
    model, manifest, record = C.load_model(run_dir, ckpt_dir, args.checkpoint, device)
    torch.set_grad_enabled(False)

    out = Path(args.output_dir) / "branch"
    out.mkdir(parents=True, exist_ok=True)
    loader, files = C.build_loader(args.dataset, "val", args.batch_size, 0)
    tag = f"{args.arm}_{args.seed}_{args.dataset}_{args.checkpoint}"

    modes = ("full", "no_hra", "no_original_fine", "zero_hidden", "coarse_only")
    counts = {m: C.Counts() for m in modes}
    boundaries = {m: C.BoundaryCounts() for m in modes}
    components = {m: C.component_accumulator() for m in modes}
    per_image = {m: [] for m in modes}
    region_names = ("changed", "changed_edge", "changed_interior",
                    "near_background", "far_background")
    region = {name: dict(count=0, signed=0.0, absolute=0.0, squares=0.0)
              for name in region_names}
    channel_fine = np.zeros(64, dtype=np.float64)
    channel_update = np.zeros(64, dtype=np.float64)
    channel_count = 0
    fine_rms = update_rms = sum_rms = 0.0
    cosine = 0.0
    interaction_square = 0.0
    interaction_pixels = 0
    sanity = {}
    index = 0
    seen = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        a, b = images[:, :3], images[:, 3:]
        logits, internals, _ = readouts(model, a, b)
        if not sanity:
            prediction = model.predict(a, b)
            full_prob = logits["full"].sigmoid()
            sanity = dict(
                full_max_abs=float((full_prob - prediction).abs().max()),
                full_binary_diff=int(((full_prob > 0.5) != (prediction > 0.5)).sum()))
        full_logit = logits["full"]
        interaction = (logits["full"] - logits["no_hra"]
                       - logits["no_original_fine"] + logits["zero_hidden"]).float()
        interaction_square += float(interaction.square().sum())
        interaction_pixels += interaction.numel()
        for name in modes:
            prob = logits[name].sigmoid()
            truth = labels
            counts[name].add(prob.cpu().numpy()[:, 0] > 0.5, truth.cpu().numpy()[:, 0] > 0.5)
            boundaries[name].add(prob.cpu().numpy()[:, 0] > 0.5, truth.cpu().numpy()[:, 0] > 0.5)
            components[name].update(prob[:, 0].cpu().numpy() > 0.5, truth[:, 0].cpu().numpy() > 0)
            for offset in range(prob.shape[0]):
                p = (prob[offset, 0].cpu().numpy() > 0.5)
                t = (truth[offset, 0].cpu().numpy() > 0.5)
                per_image[name].append(dict(
                    index=index + offset,
                    tp=int((p & t).sum()), fp=int((p & ~t).sum()),
                    fn=int((~p & t).sum()), tn=int((~p & ~t).sum())))
        # logit-level interaction / contribution regions
        diff = (full_logit - logits["no_hra"])[:, 0].cpu().numpy()
        for offset in range(diff.shape[0]):
            masks = C.region_masks(labels[offset, 0].cpu().numpy() > 0)
            masks["changed"] = masks["gt"]
            for name in region_names:
                mask = masks[name]
                if not mask.any():
                    continue
                values = diff[offset][mask]
                entry = region[name]
                entry["count"] += int(mask.sum())
                entry["signed"] += float(values.sum())
                entry["absolute"] += float(np.abs(values).sum())
                entry["squares"] += float((values ** 2).sum())
        fine = internals["fine"].float()
        update = internals["update"].float()
        base = internals["base"].float()
        channel_fine += fine.square().mean(dim=(0, 2, 3)).cpu().numpy()
        channel_update += update.square().mean(dim=(0, 2, 3)).cpu().numpy()
        channel_count += 1
        fine_rms += float(fine.square().mean().sqrt())
        update_rms += float(update.square().mean().sqrt())
        sum_rms += float((fine + update).square().mean().sqrt())
        flat_fine = fine.flatten()
        flat_update = update.flatten()
        cosine += float(F.cosine_similarity(flat_fine, flat_update, dim=0))
        index += labels.shape[0]
        seen += labels.shape[0]
        if (seen // max(1, labels.shape[0])) % 10 == 0:
            print(f"[branch] {tag} {seen}/{len(files)} images", flush=True)
        if args.limit and seen >= args.limit:
            break

    rows = []
    scores = {}
    for name in modes:
        score = counts[name].rates()
        spatial = boundaries[name].scores()
        comp = components[name].scores()
        scores[name] = dict(counts=score, spatial=spatial, components=comp)
        rows.append(dict(
            arm=args.arm, seed=args.seed, dataset=args.dataset, checkpoint=args.checkpoint,
            mode=name, images=seen,
            f1=score["f1"], recall=score["recall"], precision=score["precision"],
            oa=score["oa"], iou=score["iou"],
            bf1_1px=spatial["boundary_1px"]["F1"], bf1_2px=spatial["boundary_2px"]["F1"],
            boundary_2px_precision=spatial["boundary_2px"]["precision"],
            boundary_2px_recall=spatial["boundary_2px"]["recall"],
            tiny_component_recall=comp["by_area"]["1-16"]["component_recall"],
            tiny_components=comp["by_area"]["1-16"]["components"],
            tiny_detected=comp["by_area"]["1-16"]["detected"],
            tiny_pixel_recall=comp["by_area"]["1-16"]["pixel_recall"],
            small_component_recall=comp["by_area"]["17-64"]["component_recall"],
            background_fp_rate=comp["background"]["fp_rate"],
        ))
    C.write_csv(out / f"metrics_{tag}.csv", rows)

    def metric(name, key):
        score = scores[name]
        if key == "f1":
            return score["counts"]["f1"]
        if key == "bf1_2px":
            return score["spatial"]["boundary_2px"]["F1"]
        if key == "interior_f1":
            return score["spatial"]["interior"]["F1"]
        if key == "tiny_component_recall":
            return score["components"]["by_area"]["1-16"]["component_recall"]
        if key == "background_fp_rate":
            return score["components"]["background"]["fp_rate"]
        raise KeyError(key)

    def difference(left, right):
        first, second = metric(left, current_metric), metric(right, current_metric)
        if first is None or second is None:
            return None
        return 100.0 * (first - second)

    contrasts = []
    for current_metric in ("f1", "bf1_2px", "interior_f1",
                           "tiny_component_recall", "background_fp_rate"):
        contrasts.append(dict(
            arm=args.arm, seed=args.seed, dataset=args.dataset,
            checkpoint=args.checkpoint, metric=current_metric,
            hra_contribution=difference("full", "no_hra"),
            original_contribution=difference("full", "no_original_fine"),
            hra_alone=difference("no_original_fine", "zero_hidden"),
            original_alone=difference("no_hra", "zero_hidden"),
            backend_bias=difference("zero_hidden", "coarse_only")))
    C.write_csv(out / f"contrasts_{tag}.csv", contrasts)

    per_image_rows = []
    reference = "full"
    for name in modes:
        if name == reference:
            continue
        for left, right in zip(per_image[reference], per_image[name]):
            def f1(row):
                denom = 2 * row["tp"] + row["fp"] + row["fn"]
                return 100.0 * 2 * row["tp"] / denom if denom else None
            per_image_rows.append(dict(
                arm=args.arm, seed=args.seed, dataset=args.dataset,
                checkpoint=args.checkpoint,
                index=left["index"], comparison=f"{reference}-{name}",
                delta_f1=f1(left) - f1(right)))
    C.write_csv(out / f"paired_{tag}.csv", per_image_rows)

    region_rows = []
    for name in region_names:
        entry = region[name]
        count = entry["count"]
        region_rows.append(dict(
            arm=args.arm, seed=args.seed, dataset=args.dataset, checkpoint=args.checkpoint,
            region=name, pixels=count,
            mean_signed=(entry["signed"] / count) if count else None,
            mean_absolute=(entry["absolute"] / count) if count else None,
            rms=(np.sqrt(entry["squares"] / count)) if count else None))
    C.write_csv(out / f"region_{tag}.csv", region_rows)

    channel_rows = [dict(arm=args.arm, seed=args.seed, dataset=args.dataset,
                         checkpoint=args.checkpoint, channel=i,
                         fine_rms=float(channel_fine[i] / channel_count),
                         update_rms=float(channel_update[i] / channel_count))
                    for i in range(64)]
    C.write_csv(out / f"channels_{tag}.csv", channel_rows)

    payload = dict(tag=tag, images=seen, files=len(files), sanity=sanity,
                   interaction_rms=(interaction_square / interaction_pixels) ** 0.5,
                   scores=scores,
                   rms=dict(fine=fine_rms / channel_count, update=update_rms / channel_count,
                            sum=sum_rms / channel_count, cosine=cosine / channel_count),
                   record=record, manifest_core={k: manifest.get(k) for k in
                                                 ("module", "lsd_geometry", "lsd_detail",
                                                  "lsd_dim", "seed", "context_seed")})
    C.write_json(out / f"summary_{tag}.json", payload)
    print(f"[branch] {tag} images={seen} f1_full={scores['full']['counts']['f1']:.4f} "
          f"f1_no_hra={scores['no_hra']['counts']['f1']:.4f} "
          f"f1_no_fine={scores['no_original_fine']['counts']['f1']:.4f} "
          f"f1_zero={scores['zero_hidden']['counts']['f1']:.4f} "
          f"f1_coarse={scores['coarse_only']['counts']['f1']:.4f} "
          f"sanity={sanity.get('full_max_abs'):.2e}/{sanity.get('full_binary_diff')} "
          f"rms_fine={payload['rms']['fine']:.4e} rms_update={payload['rms']['update']:.4e}")


if __name__ == "__main__":
    main()
