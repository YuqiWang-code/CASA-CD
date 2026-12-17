"""Turn the CASA-CurvedTriOp Run1 TEST blocks into arm rows and factorial contrasts.

Single-seed ablation: the deltas and nominal verdicts are exploratory.  The
thresholds in config.CONTRASTS are inherited from the Run7 SYSU noise scale,
not measured on this run; a multi-seed confirmation would be needed before
claiming a stable effect.
"""
import argparse
import json
import re
from pathlib import Path

import config as C

BLOCK = re.compile(r"=== TEST RESULTS ===(.*?)=== END TEST RESULTS ===", re.S)
F1 = re.compile(r"F1=([0-9.]+)")
EPOCH = re.compile(r"\[BEST-EPOCH\]\s*(\d+)")
RECALL = re.compile(r"Recall=([0-9.]+)")
PRECISION = re.compile(r"Precision=([0-9.]+)")


def read_block(directory):
    path = Path(directory) / "train_log.txt"
    if not path.is_file():
        return None
    match = BLOCK.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not match:
        return None
    block = match[-1]
    f1 = F1.search(block)
    if f1 is None:
        return None
    epoch = EPOCH.search(block)
    recall = RECALL.search(block)
    precision = PRECISION.search(block)
    return dict(f1=float(f1.group(1)) * 100,
                best_epoch=int(epoch.group(1)) if epoch else None,
                recall=round(float(recall.group(1)) * 100, 2) if recall else None,
                precision=round(float(precision.group(1)) * 100, 2) if precision else None)


def verdict(delta, spec):
    if delta is None:
        return "pending"
    if delta >= spec["minimum"]:
        return f"pass (>= {spec['minimum']:.2f})"
    if abs(delta) <= spec["noise"]:
        return f"inside noise ({spec['noise']:.2f})"
    if delta <= -spec["minimum"]:
        return f"worse (<= -{spec['minimum']:.2f})"
    return "directional"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(C.ROOT))
    args = parser.parse_args()
    root = Path(args.root)

    values = {}
    rows = []
    for arm in C.ARM_ORDER:
        for dataset in C.DATASETS:
            block = read_block(root / arm / dataset)
            key = (arm, dataset)
            values[key] = None if block is None else block["f1"]
            rows.append(dict(arm=arm, dataset=dataset, dataset_key=dataset.split("-")[0],
                             f1=None if block is None else round(block["f1"], 3),
                             best_epoch=None if block is None else block["best_epoch"],
                             recall=None if block is None else block["recall"],
                             precision=None if block is None else block["precision"]))

    contrasts = []
    for name, spec in C.CONTRASTS.items():
        if spec.get("kind") == "interaction":
            cells = spec["cells"]
            for dataset in C.DATASETS:
                vals = [values.get((arm, dataset)) for arm in cells]
                delta = (None if any(value is None for value in vals)
                         else round(vals[0] - vals[1] - vals[2] + vals[3], 3))
                contrasts.append(dict(
                    contrast=name, dataset=dataset, dataset_key=dataset.split("-")[0],
                    positive="-".join(cells), negative="",
                    delta_pp=delta, verdict=verdict(delta, spec),
                    note=spec["note"], minimum=spec["minimum"], noise=spec["noise"]))
        else:
            for dataset in C.DATASETS:
                positive = values.get((spec["positive"], dataset))
                negative = values.get((spec["negative"], dataset))
                delta = (None if positive is None or negative is None
                         else round(positive - negative, 3))
                contrasts.append(dict(
                    contrast=name, dataset=dataset, dataset_key=dataset.split("-")[0],
                    positive=spec["positive"], negative=spec["negative"],
                    delta_pp=delta, verdict=verdict(delta, spec),
                    note=spec["note"], minimum=spec["minimum"], noise=spec["noise"]))

    summary = {}
    for row in contrasts:
        if row["delta_pp"] is not None:
            summary.setdefault(row["contrast"], []).append(row["delta_pp"])
    summary = {name: dict(n=len(vals), mean_pp=round(sum(vals) / len(vals), 3))
               for name, vals in summary.items()}

    payload = dict(protocol=C.PROTOCOL, selection=C.SELECTION, seed=C.SEED,
                   rows=rows, contrasts=contrasts, summary=summary,
                   note="single-seed exploratory ablation; nominal thresholds inherited from Run7")
    (root / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = ["# CASA-CurvedTriOp Run1: paired ablation table", "",
             f"protocol `{C.PROTOCOL}`, val-selected, threshold 0.5, seed {C.SEED}", "",
             "| arm | dataset | F1 (%) | R / P | best ep |",
             "|---|---|---|---|---|"]
    for row in rows:
        lines.append("| {arm} | {dataset} | {f1} | {rp} | {ep} |".format(
            arm=row["arm"], dataset=row["dataset_key"],
            f1="—" if row["f1"] is None else f"{row['f1']:.2f}",
            rp="—" if row["recall"] is None else f"{row['recall']:.2f} / {row['precision']:.2f}",
            ep="—" if row["best_epoch"] is None else row["best_epoch"]))
    lines += ["", "## Factorial contrasts (positive − negative, pp)", "",
              "| contrast | dataset | positive | negative | delta (pp) | verdict |",
              "|---|---|---|---|---|---|"]
    for row in contrasts:
        lines.append("| {c} | {d} | {p} | {n} | {delta} | {v} |".format(
            c=row["contrast"], d=row["dataset_key"], p=row["positive"],
            n=row["negative"],
            delta="—" if row["delta_pp"] is None else f"{row['delta_pp']:+.3f}",
            v=row["verdict"]))
    lines += ["", "## Mean across datasets", ""]
    for name in sorted(summary):
        lines.append(f"- {name}: mean {summary[name]['mean_pp']:+.3f} pp over "
                     f"{summary[name]['n']} dataset(s)")
    lines += ["", "Single-seed ablation only. A delta inside the nominal ±0.32 pp noise "
              "band does not establish an effect; thresholds are inherited from Run7 SYSU noise."]
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
