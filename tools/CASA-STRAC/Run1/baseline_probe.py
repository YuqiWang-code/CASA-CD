"""Paired baseline probe across trained Run1 arms.

Scores several checkpoints on the *same* validation split, with the identical
loader generator, and stores per-image TP/FP/FN so a paired bootstrap can put a
confidence interval on every arm-to-arm delta.  It never reads TEST.
"""
import re
from pathlib import Path

import numpy as np
import torch

import common

RUN = re.compile(r"^(?P<arm>[A-Z_]+)-(?P<seed>\d+)$")


def parse_run(spec):
    name, _, path = spec.partition("=")
    matched = RUN.match(name)
    arm = matched.group("arm") if matched else name.split("-")[0]
    seed = int(matched.group("seed")) if matched else None
    if arm not in common.ARM_OPTIONS:
        raise SystemExit(f"unknown arm in {name!r}; expected one of {tuple(common.ARM_OPTIONS)}")
    return name, arm, seed, Path(path)


def bootstrap(values, repeats=2000, seed=0):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return dict(mean=float("nan"), low=float("nan"), high=float("nan"))
    generator = np.random.default_rng(seed)
    draws = generator.choice(values, size=(repeats, values.size), replace=True).mean(axis=1)
    return dict(mean=float(values.mean()), low=float(np.quantile(draws, 0.025)),
                high=float(np.quantile(draws, 0.975)))


def f1_per_image(table):
    tp, fp, fn = table[:, 1].astype(np.float64), table[:, 2], table[:, 3]
    denominator = 2 * tp + fp + fn
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1e-9), 1.0)


def main():
    parser = common.common_parser(__doc__)
    parser.add_argument("--run", action="append", default=[],
                        help="NAME=checkpoint, e.g. LEGACY-2334=/path/best_model.pth")
    args = parser.parse_args()
    if not args.run:
        raise SystemExit("baseline_probe needs at least one --run NAME=checkpoint")
    module = common.training_module()
    loader = (common.synthetic_loader(args.batch_size, args.synthetic)
              if args.synthetic else common.val_loader(args.dataset, args.batch_size))
    payload = dict(protocol="casa_strac_run1_v1", dataset=args.dataset,
                   images={}, per_image={}, bootstrap={})
    tables = {}
    for spec in args.run:
        name, arm, seed, path = parse_run(spec)
        model = common.load(arm, None if args.dry_run else path, seed,
                            trained=not args.dry_run, device=args.device)
        rows = []
        with torch.no_grad():
            loss, score = module.evaluate(model, loader, args.device, per_image=rows)
        table = np.asarray(rows, dtype=np.int64)
        tables[name] = table
        payload["images"][name] = dict(arm=arm, seed=seed, checkpoint=str(path),
                                       loss=float(loss), f1=float(score["F1"]),
                                       precision=float(score["precision"]),
                                       recall=float(score["recall"]))
        np.savez(common.output_path(args, "baseline-table").with_suffix(f".{name}.npz"),
                 table=table)
        print(f"[BASELINE] {name:16s} f1={score['F1']:.4f} "
              f"p={score['precision']:.4f} r={score['recall']:.4f}")
        del model
        if args.device != "cpu":
            torch.cuda.empty_cache()
    names = list(tables)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if tables[left].shape != tables[right].shape:
                continue
            delta = f1_per_image(tables[left]) - f1_per_image(tables[right])
            payload["bootstrap"][f"{left} - {right}"] = bootstrap(delta)
    common.write(common.output_path(args, "baseline"), payload)


if __name__ == "__main__":
    main()
