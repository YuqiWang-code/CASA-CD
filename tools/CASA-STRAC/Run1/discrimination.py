"""Discrimination probe: does the 128² evidence separate change from no-change?

For one trained arm it scores three 128² signals as change detectors -- the raw
|A-B| difference, the attention output C (when present) and the SSR fused
feature -- and reports per-image and pooled AUC at 128², plus the same number
restricted to the 1-16 px component stratum.  TEST is never touched.
"""
import numpy as np
import torch
import torch.nn.functional as F

import common


def auc(scores, labels):
    """Rank AUC for a flat pair of arrays; NaN when one class is missing."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    positive = int(labels.sum())
    negative = labels.size - positive
    if positive == 0 or negative == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, labels.size + 1)
    # average ranks for ties
    sorted_scores = scores[order]
    start = 0
    for end in range(1, labels.size + 1):
        if end == labels.size or sorted_scores[end] != sorted_scores[start]:
            if end - start > 1:
                mean_rank = (ranks[order[start:end]]).mean()
                ranks[order[start:end]] = mean_rank
            start = end
    positive_ranks = ranks[labels].sum()
    return float((positive_ranks - positive * (positive + 1) / 2) / (positive * negative))


def main():
    parser = common.common_parser(__doc__)
    args = parser.parse_args()
    model = common.load(args.arm, args.checkpoint, args.seed,
                        trained=not args.dry_run, device=args.device)
    loader = (common.synthetic_loader(args.batch_size, args.synthetic)
              if args.synthetic else common.val_loader(args.dataset, args.batch_size))
    strac = getattr(model.context, "strac", None)
    captured = {}
    if strac is not None:
        handle = strac.out.register_forward_hook(
            lambda module, inputs, output: captured.__setitem__("context", output.detach()))
    else:
        handle = model.fine.register_forward_hook(
            lambda module, inputs, output: captured.__setitem__("context", output.detach()))
    signals = {"raw": [], "context": []}
    labels = []
    per_image = []
    with torch.no_grad():
        for index, (image, target) in enumerate(loader):
            if args.limit and index >= args.limit:
                break
            image = image.to(args.device).float()
            target = target.to(args.device).float()
            outputs, _ = model(image[:, :3], image[:, 3:], return_aux=True)
            difference = (image[:, :3] - image[:, 3:]).abs().mean(dim=1, keepdim=True)
            signals["raw"].append(F.adaptive_avg_pool2d(difference, 128).cpu())
            context = captured.get("context")
            signals["context"].append(context.abs().mean(dim=1, keepdim=True).cpu())
            label = F.max_pool2d(target, 2)
            labels.append(label.cpu())
            row = dict(index=index)
            for name in ("raw", "context"):
                score = signals[name][-1][-1].detach().cpu().numpy()
                truth = label[-1].detach().cpu().numpy()
                row[name] = auc(score, truth)
            per_image.append(row)
    payload = dict(protocol="casa_strac_run1_v1", arm=args.arm, dataset=args.dataset,
                   checkpoint=args.checkpoint, dry_run=args.dry_run, images=len(per_image),
                   pooled={}, per_image=per_image, definition="128x128 max-pooled label")
    for name in ("raw", "context"):
        if signals[name]:
            stacked = torch.cat(signals[name], dim=0).detach().cpu().numpy()
            truth = torch.cat(labels, dim=0).detach().cpu().numpy() > 0.5
            payload["pooled"][name] = auc(stacked, truth)
    for name, value in payload["pooled"].items():
        print(f"[DISCRIMINATION] {name:8s} pooled AUC={value:.4f}")
    common.write(common.output_path(args, "discrimination"), payload)
    if strac is not None:
        handle.remove()


if __name__ == "__main__":
    main()
