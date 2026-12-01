"""Paired baseline probe across trained Run1 arms.

Scores several checkpoints on the *same* validation split with the identical
loader generator, storing per-image TP/FP/FN.  The paired bootstrap resamples
**images** and recomputes the pooled F1 ``2ΣTP/(2ΣTP+ΣFP+ΣFN)`` on both arms for
the same resample, so the interval describes the split, not the mean of
per-image F1s (which is reported separately as a macro average, with F1=1 for an
empty image, the usual convention).  Only runs with the same dataset and seed are
compared: image resampling says nothing about seed variance.  TEST is never read.
"""
import re
from pathlib import Path

import numpy as np
import torch

import common

RUN = re.compile(r"^(?P<arm>[A-Z_]+)-(?P<seed>\d+)$")
REPEATS = 2000


def parse_run(spec):
    name, _, path = spec.partition("=")
    matched = RUN.match(name)
    if matched is None:
        raise SystemExit(f"run names must look like ARM-SEED (=LEGACY-2334), got {name!r}")
    arm, seed = matched.group("arm"), int(matched.group("seed"))
    if arm not in common.ARM_OPTIONS:
        raise SystemExit(f"unknown arm in {name!r}; expected one of {tuple(common.ARM_OPTIONS)}")
    return name, arm, seed, Path(path)


def pooled(prediction, target, indices):
    tp = prediction[indices, 1].sum()
    fp = prediction[indices, 2].sum()
    fn = prediction[indices, 3].sum()
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator > 0 else 0.0


def macro(table):
    tp, fp, fn = table[:, 1], table[:, 2], table[:, 3]
    denominator = 2 * tp + fp + fn
    values = np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 1.0)
    return float(values.mean())


def bootstrap(prediction, target, repeats=REPEATS, seed=0):
    """Pooled-F1 delta with an image-resampled 95% interval, in points."""
    generator = np.random.default_rng(seed)
    size = prediction.shape[0]
    draws = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        indices = generator.integers(0, size, size)
        draws[repeat] = 100.0 * (pooled(prediction, target, indices) -
                                 pooled(target, target, indices))
    delta = 100.0 * (pooled(prediction, target, np.arange(size)) -
                     pooled(target, target, np.arange(size)))
    return dict(delta_points=float(delta), low=float(np.quantile(draws, 0.025)),
                high=float(np.quantile(draws, 0.975)), repeats=repeats,
                resampling="images, pooled 2*TP/(2*TP+FP+FN) recomputed per draw")


def read_table(rows):
    table = np.asarray(rows, dtype=np.int64)
    if table.ndim != 2 or table.shape[1] < 4:
        raise SystemExit("evaluate() returned per-image rows without TP/FP/FN")
    index = table[:, 0]
    if not np.array_equal(index, np.arange(index.size)):
        raise SystemExit("per-image rows are not in list order; paired resampling "
                         "requires a stable image index")
    return table


def main():
    parser = common.common_parser(__doc__)
    parser.add_argument("--run", action="append", default=[],
                        help="NAME=checkpoint, e.g. LEGACY-2334=/path/best_model.pth")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    if len(args.run) < 2:
        raise SystemExit("baseline_probe needs at least two --run NAME=checkpoint")
    module = common.training_module()
    loader = (common.synthetic_loader(args.batch_size, args.synthetic)
              if args.synthetic else common.val_loader(args.dataset, args.batch_size,
                                                       workers=2))
    runs, tables = {}, {}
    for spec in args.run:
        name, arm, seed, path = parse_run(spec)
        model = common.load(arm, None if args.dry_run else path, seed,
                            trained=not args.dry_run, device=args.device,
                            kind=args.checkpoint_kind)
        rows = []
        with torch.no_grad():
            _, score = module.evaluate(model, loader, args.device, per_image=rows)
        table = read_table(rows)
        tables[name] = table
        runs[name] = dict(arm=arm, seed=seed, checkpoint=str(path),
                          images=int(table.shape[0]),
                          f1_points=100.0 * float(score["F1"]),
                          precision_points=100.0 * float(score["precision"]),
                          recall_points=100.0 * float(score["recall"]),
                          macro_f1_points=100.0 * macro(table),
                          sourced_from=common.checkpoint_state(
                              path, args.checkpoint_kind)[1] if path.exists() else "dry-run")
        np.savez(common.output_path(args, "baseline-table").with_suffix(f".{name}.npz"),
                 table=table)
        print(f"[BASELINE] {name:16s} images={table.shape[0]:4d} "
              f"f1={100.0 * float(score['F1']):.2f} macro={100.0 * macro(table):.2f}")
        del model
        if args.device != "cpu":
            torch.cuda.empty_cache()
    size = {name: table.shape[0] for name, table in tables.items()}
    if len(set(size.values())) != 1:
        raise SystemExit(f"runs scored different image counts {size}; the list changed")
    pairs = {}
    names = list(tables)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if runs[left]["seed"] != runs[right]["seed"]:
                pairs[f"{left} - {right}"] = dict(
                    skipped="different seeds; an image-resampled interval does not "
                            "describe seed variance")
                continue
            if args.dry_run and (tables[left] == tables[right]).all():
                pairs[f"{left} - {right}"] = dict(skipped="dry-run, identical tables")
                continue
            pairs[f"{left} - {right}"] = bootstrap(tables[left], tables[right],
                                                   repeats=args.repeats, seed=args.seed)
    payload = dict(common.provenance(args, None), dataset=args.dataset,
                   checkpoint_kind=args.checkpoint_kind, images=int(next(iter(size.values()))),
                   runs=runs, pairs=pairs,
                   note="deltas are percentage points of pooled F1; intervals resample "
                        "images only; macro F1 treats an empty prediction on an empty "
                        "target as 1.0; no TEST data is read")
    common.write(common.output_path(args, "baseline"), payload)


if __name__ == "__main__":
    main()
