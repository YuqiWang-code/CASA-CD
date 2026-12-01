"""Does the fused representation separate the classes the design claims?

Features are captured with forward hooks, so the model runs unchanged: ``U``
(``fine.sem``), ``T0`` (``fine.local``), ``R`` (``fine.raw``), ``C``
(``context.strac``), ``fused`` (``fine.fuse``), ``mix`` (``fine.mix``) stay at
128², and the primary logits are pooled to the same 2×2 cell grid.  Each cell is
scored by the channel L2 norm (logits by their mean), and every class contrast is
reported with ROC-AUC and AP plus positive/negative counts.

Classes at 256², mapped to the 2×2 cell grid with "any GT in the cell":

* ``change`` -- cells covering the target;
* ``far_background`` -- cells whose 5 px neighbourhood never touches the target;
* ``tiny`` -- cells covering an 8-connected GT component of 1-16 px;
* ``boundary_background`` -- background cells next to a changed cell;
* ``texture_background`` -- background cells in the top quartile of the raw
  |A-B| mean (visually changed but unlabelled);
* ``false_positive`` / ``true_negative`` -- logit-only classes for the 0.5
  decision, so a feature can be asked whether it separates errors from correct
  background.

CTX (``C``) does not exist for LEGACY/REFINE and is reported as null there.  A
cell-level mapping cannot resolve structure finer than 2 px; the artifact records
that limitation instead of pretending to original-resolution tiny statistics.
"""
import numpy as np
import torch
import torch.nn.functional as F

import common

FEATURES = ("U", "T0", "R", "C", "fused", "mix", "logits")
CAP = 100_000
CLASSES = ("change", "far_background", "tiny", "boundary_background",
           "texture_background", "false_positive", "true_negative")


def capture_hooks(model):
    store = {}

    def save(name):
        def hook(module, inputs, output):
            store[name] = output.detach()
        return hook
    handles = [model.fine.sem.register_forward_hook(save("U")),
               model.fine.local.register_forward_hook(save("T0")),
               model.fine.raw.register_forward_hook(save("R")),
               model.fine.fuse.register_forward_hook(save("fused")),
               model.fine.mix.register_forward_hook(save("mix"))]
    if getattr(model.context, "strac", None) is not None:
        handles.append(model.context.strac.register_forward_hook(save("C")))
    return store, handles


def component_tiny_mask(target):
    """1-16 px 8-connected GT components at 256², or None when cv2 is absent."""
    try:
        import cv2
    except ModuleNotFoundError:
        return None
    masks = np.zeros(target.shape, dtype=bool)
    binary = target.detach().cpu().numpy()
    for index in range(target.shape[0]):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (binary[index, 0] > 0.5).astype(np.uint8), connectivity=8)
        for label in range(1, count):
            if 1 <= stats[label, cv2.CC_STAT_AREA] <= 16:
                masks[index, 0] |= labels == label
    return torch.from_numpy(masks)


def classes(target, image, logits):
    """Boolean cell masks [B,1,128,128] for every class."""
    change = F.max_pool2d((target > 0.5).float(), 2) > 0.5
    dilate = F.max_pool2d(F.pad((target > 0.5).float(), (5, 5, 5, 5), mode="replicate"),
                          11, stride=1) > 0.5
    far = F.max_pool2d(1 - dilate.float(), 2) > 0.5
    boundary = F.max_pool2d(F.max_pool2d((target > 0.5).float(), 3, stride=1, padding=1), 2) > 0.5
    boundary_background = (~change) & boundary
    tiny = component_tiny_mask(target)
    if tiny is None:
        tiny_cells = change & (F.avg_pool2d((target > 0.5).float(), 2) * 4 <= 16) & (
            F.max_pool2d((target > 0.5).float(), 2) > 0)
    else:
        tiny_cells = F.max_pool2d(tiny.float(), 2) > 0.5
    activity = F.avg_pool2d((image[:, :3] - image[:, 3:]).abs().mean(dim=1, keepdim=True), 2)
    threshold = torch.quantile(activity[far].flatten(), 0.75) if far.any() else activity.new_tensor(0)
    texture = far & (activity >= threshold)
    predicted = F.max_pool2d((logits > 0).float(), 2) > 0.5
    return dict(change=change, far_background=far, tiny=tiny_cells,
                boundary_background=boundary_background, texture_background=texture,
                false_positive=predicted & far,
                true_negative=(~predicted) & far)


def samples(store, masks, delta):
    """Append up to ``CAP`` scalar scores per (feature, class)."""
    pooled = dict(store)
    pooled["logits"] = delta
    for name, value in pooled.items():
        if name in ("U", "T0", "R", "C", "fused", "mix") and value is not None:
            score = value.pow(2).mean(dim=1, keepdim=True).sqrt()
        else:
            score = delta
        for label, mask in masks.items():
            if score.shape[-2:] != mask.shape[-2:]:
                score_map = F.adaptive_avg_pool2d(score, mask.shape[-2:])
            else:
                score_map = score
            selected = score_map[mask.expand_as(score_map)]
            if selected.numel() == 0:
                continue
            if selected.numel() > 4096:
                index = torch.randint(0, selected.numel(), (4096,), device=selected.device)
                selected = selected[index]
            store.setdefault((name, label), []).append(selected.float().cpu().numpy())


def auc_ap(positive, negative):
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    if positive.size == 0 or negative.size == 0:
        return None, None
    scores = np.concatenate((positive, negative))
    labels = np.concatenate((np.ones_like(positive), np.zeros_like(negative)))
    order = np.argsort(scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, scores.size + 1)
    auc = (ranks[labels == 1].sum() - positive.size * (positive.size + 1) / 2) / (
        positive.size * negative.size)
    descending = np.argsort(-scores)
    hits = labels[descending]
    precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
    recall = np.cumsum(hits) / positive.size
    ap = float(np.trapezoid(precision, recall)) if hasattr(np, "trapezoid") else \
        float(np.trapz(precision, recall))
    return float(auc), float(ap)


def summarise(store):
    result = {}
    for feature in FEATURES:
        entry = {}
        for label in CLASSES:
            values = store.get((feature, label))
            if values is None:
                entry[label] = None
                continue
            pooled = np.concatenate(values)
            entry[label] = dict(mean=float(pooled.mean()), std=float(pooled.std()),
                                count=int(pooled.size))
        result[feature] = entry
    contrasts = {}
    for feature in FEATURES:
        entry = {}
        for name, positive, negative in (
                ("change_vs_far_background", "change", "far_background"),
                ("tiny_vs_far_background", "tiny", "far_background"),
                ("boundary_vs_texture_background", "boundary_background", "texture_background"),
                ("false_positive_vs_true_negative", "false_positive", "true_negative")):
            left = store.get((feature, positive))
            right = store.get((feature, negative))
            if left is None or right is None:
                entry[name] = None
                continue
            auc, ap = auc_ap(np.concatenate(left), np.concatenate(right))
            entry[name] = dict(auc=auc, ap=ap,
                               positives=int(sum(item.size for item in left)),
                               negatives=int(sum(item.size for item in right)))
        contrasts[feature] = entry
    return result, contrasts


def main():
    parser = common.common_parser(__doc__)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    checkpoint = common.resolve_checkpoint(args)
    model = common.load(args.arm, checkpoint, args.seed, trained=not args.dry_run,
                        device=args.device, kind=args.checkpoint_kind)
    store, handles = capture_hooks(model)
    loader = (common.synthetic_loader(args.batch_size, args.synthetic) if args.synthetic
              else common.val_loader(args.dataset, args.batch_size, workers=2))
    batches = list(common.batches(loader, args.limit))
    images = 0
    with torch.no_grad():
        for image, target in batches:
            image, target = image.to(args.device), target.to(args.device)
            logits = model(image[:, :3], image[:, 3:], return_aux=False)[0]
            delta = F.avg_pool2d(logits, 2)
            samples(store, classes(target, image, logits), delta)
            images += logits.shape[0]
    for handle in handles:
        handle.remove()
    summary, contrasts = summarise(store)
    payload = dict(common.provenance(args, model), evaluated_images=images,
                   feature_means=summary, contrasts=contrasts,
                   cell_grid="128x128 (2x2 cells of the 256x256 output)",
                   scoring="channel L2 norm per cell; logits by cell mean",
                   note="C is null for the non-attention arms; classes are cell-level "
                        "(2 px resolution limit) and negative sampling is capped at "
                        f"{CAP} values per feature/class")
    common.write(common.output_path(args, "discrimination"), payload)


if __name__ == "__main__":
    main()
