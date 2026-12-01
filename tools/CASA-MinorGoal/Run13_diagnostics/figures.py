"""Render the fixed qualitative panels required by the diagnostics plan.

The panels are chosen from ``val`` with the pre-registered area/texture rules; the
same index list is used for every arm so the comparison is fixed-sample, not
cherry-picked from TEST.  Two passes: pass 1 reads only the targets and scores the
val split; pass 2 loads just the selected images and renders the arm's maps.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

CATEGORIES = ("tiny", "thin", "texture_fp", "large", "ctrl_fn", "ctrl_fp")


def category_scores(mask):
    labels, areas = C.label_components(mask)
    if areas.size == 0:
        return dict(tiny=0, thin=0, large=0, changed=0)
    thin = 0
    for label, area in zip(range(1, areas.size + 1), areas):
        ys, xs = np.nonzero(labels == label)
        if ys.size == 0:
            continue
        height = ys.max() - ys.min() + 1
        width = xs.max() - xs.min() + 1
        extent = max(height, width) / max(1, min(height, width))
        if extent >= 4.0 and area >= 16:
            thin += 1
    return dict(tiny=int((areas <= 16).sum()), thin=int(thin),
                large=int((areas > 256).sum()), changed=int(mask.sum()))


def select(loader, count=4):
    candidates = {name: [] for name in CATEGORIES}
    index = 0
    for images, targets in loader:
        for offset in range(images.shape[0]):
            gt = targets[offset, 0].numpy() > 0
            stats = category_scores(gt)
            if stats["tiny"]:
                candidates["tiny"].append(index)
            if stats["thin"]:
                candidates["thin"].append(index)
            if stats["large"] and stats["changed"] > 0.12 * gt.size:
                candidates["large"].append(index)
            if not gt.any():
                candidates["texture_fp"].append(index)
            index += 1
    chosen = {}
    for name in CATEGORIES:
        pool = candidates[name]
        if not pool:
            continue
        stride = max(1, len(pool) // (count * 6))
        chosen[name] = pool[::stride][:count]
    return chosen


def render(model, dataset, indices, output, name, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loader, files = C.build_loader(dataset, "val", 1, 0)
    lookup = {index: None for index in indices}
    index = 0
    dataloader = loader
    wanted = set(indices)
    captured = {}
    for images, targets in dataloader:
        if index in wanted:
            captured[index] = (images.clone(), targets.clone())
        index += 1
        if len(captured) == len(wanted):
            break
    model.eval()
    res = model.context.residual if model.module == "lsd" else None
    for index in indices:
        if index not in captured:
            continue
        images, targets = captured[index]
        a, b = images[:, :3].to(device), images[:, 3:].to(device)
        with torch.no_grad():
            pyramid, _, stem, stem_a, stem_b = model._decode(a, b)
            coarse = model.head(pyramid[0])
            base = model._resize(coarse, stem.shape[-2:])
            fine = model.fine.head_in(base, stem)
            if res is not None:
                native = C.extract_lsd(res, stem_a, stem_b, pyramid[0])
                update = native["update"].to(fine.dtype)
                high = native["high"]
            else:
                update = torch.zeros_like(fine)
                high = torch.zeros_like(fine[:, :1])
            full = base + model.fine.head_out(fine + update)
            no_hra = base + model.fine.head_out(fine)
            prob = model._resize(full, targets.shape[-2:]).sigmoid()
            prob_no = model._resize(no_hra, targets.shape[-2:]).sigmoid()
        gt = targets[0, 0].numpy() > 0
        delta = (prob[0, 0] - prob_no[0, 0]).abs().cpu().numpy()
        hm = high[0].abs().pow(2).mean(0).sqrt().cpu().numpy()
        first, second = C.denormalize(images[0])
        first = np.transpose(first, (1, 2, 0))
        second = np.transpose(second, (1, 2, 0))
        figure, axes = plt.subplots(2, 4, figsize=(16, 8))
        panels = (("A", first), ("B", second),
                  ("GT", C._mask_overlay(first, gt)),
                  ("full prob", prob[0, 0].cpu().numpy()),
                  ("no-HRA prob", prob_no[0, 0].cpu().numpy()),
                  ("|Δprob|", delta), ("|H| rms", hm),
                  ("error", C._error_overlay(first, gt, prob[0, 0].cpu().numpy() > 0.5)))
        for axis, (title, payload) in zip(axes.ravel(), panels):
            if payload.ndim == 2:
                axis.imshow(payload, cmap="magma", vmin=0, vmax=1)
            else:
                axis.imshow(np.clip(payload, 0, 1))
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        figure.tight_layout()
        path = Path(output) / "figures" / f"{name}_{dataset}_{index:05d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=120)
        plt.close(figure)
        print(f"[figures] {path}")


def main():
    parser = C.parse_common(__doc__)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    C.add_runtime(args.runtime_root)
    args.seed = C.seed_from(args)
    C.setup("cpu" if args.device == "cpu" else "cuda")
    torch.set_grad_enabled(False)
    out = Path(args.output_dir)
    loader, _ = C.build_loader(args.dataset, "val", 8, 0)
    chosen = select(loader, args.count)
    C.write_json(out / "figures" / f"selection_{args.dataset}.json", chosen)
    print(f"[figures] selection: { {k: v for k, v in chosen.items()} }")
    if args.selection_only:
        return
    run = Path(args.run_root) / args.arm / args.dataset
    ckpt = Path(args.checkpoint_root) / args.arm / args.dataset
    model, manifest, record = C.load_model(run, ckpt, args.checkpoint, args.device)
    indices = [index for values in chosen.values() for index in values]
    render(model, args.dataset, indices, out, args.arm, args.device)


if __name__ == "__main__":
    main()
