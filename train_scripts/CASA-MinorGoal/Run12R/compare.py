"""Pre-registered Run12R verdict computed on validation, never on TEST.

The training protocol selects the best epoch by validation F1 at 0.5 and stores
``best_selection_f1`` in ``result.json``.  Structural decisions therefore have to
use that number: TEST is reported, but it is only a description of the frozen
checkpoint, not a trigger for tuning or for an extra seed.

The reference arm for every comparison is CTRL:

* ``POINT - CTRL`` asks whether a direct high-resolution two-date detail path adds
  anything (gate 0.59 pp, both seeds positive);
* ``E_REL - POINT`` isolates the eight neighbour relations (gate 0.36 pp);
* ``H_REL - E_REL`` isolates the Lorentz midpoint displacement (gate 0.36 pp) and
  a stable tie selects the Euclidean arm.

Each delta is paired by ``(dataset, seed)``.  If one of the two seeds is missing
the cell is ``pending_or_unpaired`` and no verdict is invented.
"""
import argparse
import json
import os
import re
from pathlib import Path

import config as C

BLOCK = re.compile(r"=== TEST RESULTS ===(.*?)=== END TEST RESULTS ===", re.S)
F1 = re.compile(r"F1=([0-9.]+)")
EPOCH = re.compile(r"\[BEST-EPOCH\]\s*(\d+)")
REQUIRED_SEEDS = set(C.SEEDS)


def _json(path, name):
    file = Path(path) / name
    if not file.is_file():
        return None
    return json.loads(file.read_text(encoding="utf-8"))


def read_validation(directory):
    """Validation F1 (%) of the selected epoch, from ``result.json``."""
    payload = _json(directory, "result.json")
    if payload is None or payload.get("best_selection_f1") is None:
        return None
    return dict(val_f1=round(float(payload["best_selection_f1"]) * 100, 4),
                best_epoch=payload.get("best_epoch"),
                selection_split=payload.get("selection_split"),
                independent_test=payload.get("independent_test"),
                protocol=payload.get("protocol"))


def read_test(directory):
    """TEST F1 (%) of the frozen checkpoint, for description only."""
    path = Path(directory) / "train_log.txt"
    if not path.is_file():
        return None
    blocks = BLOCK.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not blocks:
        return None
    block = blocks[-1]
    f1 = F1.search(block)
    if f1 is None:
        return None
    epoch = EPOCH.search(block)
    result = _json(directory, "result.json") or {}
    metrics = result.get("metrics") or {}
    return dict(test_f1=round(float(f1.group(1)) * 100, 4),
                best_epoch=int(epoch.group(1)) if epoch else None,
                recall=(round(metrics["Recall"] * 100, 2) if "Recall" in metrics else None),
                precision=(round(metrics["Precision"] * 100, 2) if "Precision" in metrics else None))


def _lookup(root, previous, arm, dataset, reader):
    """Current run first, then the read-only Run12 reference for reused CTRL."""
    for base in (root, previous):
        if base is None:
            continue
        value = reader(Path(base) / arm / dataset)
        if value is not None:
            return value
    return None


def collect(root, previous):
    rows = {}
    for dataset in C.DATASETS:
        for base in C.BASE_ORDER:
            per_seed = {}
            for seed in C.SEEDS:
                arm = C.arm_name(base, seed)
                per_seed[seed] = dict(
                    arm=arm,
                    validation=_lookup(root, previous, arm, dataset, read_validation),
                    test=_lookup(root, previous, arm, dataset, read_test))
            rows[(base, dataset)] = per_seed
    return rows


def paired_delta(rows, base, dataset, versus):
    """Paired-by-seed validation deltas of ``base`` minus ``versus``."""
    candidate = rows[(base, dataset)]
    reference = rows[(versus, dataset)]
    deltas, missing = {}, []
    for seed in C.SEEDS:
        left, right = candidate[seed]["validation"], reference[seed]["validation"]
        if left is None or right is None:
            missing.append(seed)
            continue
        deltas[seed] = round(left["val_f1"] - right["val_f1"], 4)
    if missing or set(deltas) != REQUIRED_SEEDS:
        return dict(deltas=deltas, mean=None, same_positive=False,
                    status="pending_or_unpaired", missing=missing)
    mean = round(sum(deltas.values()) / len(deltas), 4)
    return dict(deltas=deltas, mean=mean, same_positive=all(v > 0 for v in deltas.values()),
                status="paired", missing=[])


def verdict(delta, gate):
    if delta["status"] != "paired" or delta["mean"] is None:
        return "pending_or_unpaired"
    mean = delta["mean"]
    if mean >= gate["minimum"] and delta["same_positive"]:
        return f"pass (mean {mean:+.2f} >= {gate['minimum']:.2f}, both seeds positive)"
    if abs(mean) <= gate["noise"]:
        return f"inside noise (|{mean:+.2f}| <= {gate['noise']:.2f})"
    if mean <= -gate["minimum"]:
        return f"worse (mean {mean:+.2f} <= -{gate['minimum']:.2f})"
    if mean > 0:
        return f"directional only (mean {mean:+.2f}, seeds not both positive)"
    return f"directional loss (mean {mean:+.2f})"


def mean_test(rows, base, dataset):
    values = [rows[(base, dataset)][seed]["test"]["test_f1"]
              for seed in C.SEEDS
              if rows[(base, dataset)][seed]["test"] is not None]
    return round(sum(values) / len(values), 4) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(C.ROOT))
    parser.add_argument("--previous-root",
                        default=os.environ.get("MINOR_PREVIOUS_ROOT",
                                               "/home/yqwang/outputs/CASA-CD/CASA-MinorGoal/Run12"))
    parser.add_argument("--json", default=str(C.ROOT / "comparison_val.json"))
    parser.add_argument("--markdown", default=str(C.ROOT / "comparison_val.md"))
    parser.add_argument("--test-json", default=str(C.ROOT / "comparison_test.json"))
    parser.add_argument("--test-markdown", default=str(C.ROOT / "comparison_test.md"))
    args = parser.parse_args()
    root, previous = Path(args.root), Path(args.previous_root)
    rows = collect(root, previous)

    lines = ["# Run12R high-resolution relational change: pre-registered verdict", "",
             "Verdicts use validation F1 of the selected epoch (`best_selection_f1`);",
             "TEST is descriptive only. Every delta is paired by (dataset, seed) and",
             "compared with the same-run CTRL; the completed Run12 SYSU CTRL pair is",
             "reused read-only after the graph-equivalence check. Gates: 0.59 pp for",
             "POINT vs CTRL, 0.36 pp for each single axis, noise sigma 0.39 pp.", ""]
    payload = dict(protocol=C.PROTOCOL, selection="val", reference="CTRL", rows=[])
    test_lines = ["# Run12R TEST (descriptive, not used for any decision)", "",
                  "| dataset | arm | seeds | test F1 (%) |", "|---|---|---|---|"]
    for dataset in C.DATASETS:
        lines += [f"## {dataset}", "",
                  "| arm | val F1 (%) | vs | per-seed delta (pp) | mean delta (pp) | verdict |",
                  "|---|---|---|---|---|---|"]
        for base in C.BASE_ORDER:
            seeds = rows[(base, dataset)]
            val = [seeds[seed]["validation"]["val_f1"] for seed in C.SEEDS
                   if seeds[seed]["validation"] is not None]
            val_text = f"{sum(val) / len(val):.4f}" if len(val) == len(C.SEEDS) else "pending"
            gate = C.GATES.get(base)
            if gate is None:
                lines.append(f"| {base} | {val_text} | - | - | - | reference |")
                payload["rows"].append(dict(dataset=dataset, arm=base, val_f1=val_text,
                                            versus=None, deltas=None, mean=None,
                                            verdict="reference"))
                continue
            delta = paired_delta(rows, base, dataset, gate["versus"])
            cells = ", ".join(f"{seed}:{value:+.3f}" for seed, value in delta["deltas"].items()) or "-"
            mean_text = f"{delta['mean']:+.4f}" if delta["mean"] is not None else "pending"
            note = verdict(delta, gate)
            lines.append(f"| {base} | {val_text} | {gate['versus']} | {cells} | "
                         f"{mean_text} | {note} |")
            payload["rows"].append(dict(dataset=dataset, arm=base, val_f1=val_text,
                                        versus=gate["versus"], deltas=delta["deltas"],
                                        mean=delta["mean"], same_positive=delta["same_positive"],
                                        verdict=note))
        lines.append("")
        for base in C.BASE_ORDER:
            entry = mean_test(rows, base, dataset)
            text = f"{entry:.4f}" if entry is not None else "pending"
            test_lines.append(f"| {dataset} | {base} | {len(C.SEEDS)} | {text} |")
    print("\n".join(lines))
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n".join(test_lines))
    Path(args.test_markdown).write_text("\n".join(test_lines) + "\n", encoding="utf-8")
    Path(args.test_json).write_text(json.dumps(dict(protocol=C.PROTOCOL,
                                                    note="descriptive only",
                                                    rows=payload["rows"]), indent=2),
                                    encoding="utf-8")


if __name__ == "__main__":
    main()
