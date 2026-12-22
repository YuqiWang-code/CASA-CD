"""Rebuild the five-arm / ten-job comparison from downloaded Run6 artifacts."""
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
    matches = BLOCK.findall(path.read_text(encoding="utf-8", errors="replace"))
    if not matches:
        return None
    block = matches[-1]
    f1 = F1.search(block)
    if f1 is None:
        return None
    epoch = EPOCH.search(block)
    recall = RECALL.search(block)
    precision = PRECISION.search(block)
    result_path = Path(directory) / "result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    raw_f1 = (result.get("metrics") or {}).get("F1")
    return dict(
        f1=(float(raw_f1) if isinstance(raw_f1, (int, float)) else float(f1.group(1))) * 100,
        best_epoch=int(epoch.group(1)) if epoch else result.get("best_epoch"),
        recall=round(float(recall.group(1)) * 100, 2) if recall else None,
        precision=round(float(precision.group(1)) * 100, 2) if precision else None,
        deploy_params_m=result.get("deploy_params_m"),
        trainable_params_m=result.get("total_params_m"),
        elapsed_seconds=result.get("elapsed_seconds"),
    )


def delta(a, b):
    if a is None or b is None:
        return None
    return round(a - b, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(C.ROOT))
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, dataset in C.JOBS:
        block = read_block(root / arm / dataset)
        spec = C.ARMS[arm]
        rows.append(dict(
            arm=arm, dataset=dataset,
            dualstream=spec["dualstream"], mccd=spec["mccd"],
            attention=spec["attention"], attention_mode=spec["attention_mode"],
            evidence_weight=C.evidence_weight(arm),
            f1=None if block is None else round(block["f1"], 3),
            f1_raw=None if block is None else block["f1"],
            best_epoch=None if block is None else block["best_epoch"],
            recall=None if block is None else block["recall"],
            precision=None if block is None else block["precision"],
            deploy_params_m=None if block is None else block["deploy_params_m"],
            trainable_params_m=None if block is None else block["trainable_params_m"],
            elapsed_seconds=None if block is None else block["elapsed_seconds"],
        ))

    by_key = {(row["arm"], row["dataset"]): row for row in rows}
    pairs = {
        "all_vs_wo_attn": ("ALL", "WO_ATTN"),
        "all_vs_r6_scale": ("ALL", "R6_SCALE"),
        "all_vs_r6_qnorm": ("ALL", "R6_QNORM"),
        "r6_scale_vs_r6_match": ("R6_SCALE", "R6_MATCH"),
        "r6_match_vs_r6_qnorm": ("R6_MATCH", "R6_QNORM"),
        "r6_qnorm_vs_wo_attn": ("R6_QNORM", "WO_ATTN"),
    }
    comparisons = {}
    for name, (left_arm, right_arm) in pairs.items():
        comparisons[name] = {}
        for dataset in C.DATASETS:
            a = by_key[(left_arm, dataset)]["f1_raw"]
            b = by_key[(right_arm, dataset)]["f1_raw"]
            comparisons[name][dataset] = delta(a, b)

    for row in rows:
        row.pop("f1_raw")
    payload = dict(protocol=C.PROTOCOL, selection=C.SELECTION, seed=C.SEED,
                   rows=rows, comparisons=comparisons)
    (root / "comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = ["# CASA-DualStream Run6: 5-arm ablation", "",
             f"protocol `{C.PROTOCOL}`, selection `{C.SELECTION}`, seed `{C.SEED}`, "
             "test primary threshold 0.5", "",
             "| arm | dualstream | MCCD | attention | mode | ev_w | dataset | F1 (%) | R / P (%) | best epoch | deploy (M) |",
             "|---|---|---|---|---|---:|---|---:|---|---:|---:|"]
    for row in rows:
        lines.append("| {arm} | {ds_on} | {mccd} | {att} | {mode} | {evw} | {ds} | {f1} | {rp} | {ep} | {p} |".format(
            arm=row["arm"], ds_on=row["dualstream"], mccd=row["mccd"],
            att=row["attention"], mode=row["attention_mode"], ds=row["dataset"],
            evw=row["evidence_weight"],
            f1="—" if row["f1"] is None else f"{row['f1']:.2f}",
            rp="—" if row["recall"] is None else f"{row['recall']:.2f} / {row['precision']:.2f}",
            ep="—" if row["best_epoch"] is None else row["best_epoch"],
            p="—" if row["deploy_params_m"] is None else f"{row['deploy_params_m']:.4f}",
        ))
    lines += ["", "## Paired deltas (pp, left − right)", "",
              "| contrast | " + " | ".join(C.DATASETS) + " |",
              "|---|" + "|".join("---:" for _ in C.DATASETS) + "|"]
    for name, values in comparisons.items():
        cells = ["—" if values.get(ds) is None else f"{values[ds]:+.3f}"
                 for ds in C.DATASETS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    missing = [f"{row['arm']}/{row['dataset']}" for row in rows if row["f1"] is None]
    if missing:
        lines += ["", "Missing/incomplete jobs: " + ", ".join(missing) + "."]
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
