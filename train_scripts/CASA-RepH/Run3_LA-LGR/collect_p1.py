#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect P1 (RepH v3) val-probe results into one CSV."""
import csv
import json
import re
from pathlib import Path

ROOT = Path("/home/yqwang/outputs/CASA-CD/CASA-RepH/Run3")
BLOCK = re.compile(r"=== VAL PROBE ===(.*?)=== END VAL PROBE ===", re.S)


def parse(log: Path):
    if not log.is_file():
        return None
    text = log.read_text(encoding="utf-8", errors="ignore")
    m = BLOCK.search(text)
    if not m:
        return None
    body = m.group(1)
    mode = re.search(r"\[MODE\]\s*(\S+)", body)
    params = re.search(r"\[TOTAL-PARAMS\]\s*([0-9.]+) M", body)
    metrics = re.search(r"Recall=([0-9.]+) \| Precision=([0-9.]+) \| OA=([0-9.]+) \| "
                        r"F1=([0-9.]+) \| IoU=([0-9.]+)", body)
    epoch = re.search(r"\[BEST-EPOCH\]\s*(\d+)", body)
    deploy = re.search(r"\[DEPLOY-CHECK\] maxdiff=([0-9.e+-]+) binary_disagreement=(\d+)", body)
    if not (mode and params and metrics and epoch and deploy):
        return None
    result_json = log.parent / "val_probe_result.json"
    probe = json.loads(result_json.read_text()) if result_json.is_file() else {}
    return dict(mode=mode.group(1), params_m=params.group(1), best_epoch=int(epoch.group(1)),
                recall=metrics.group(1), precision=metrics.group(2), OA=metrics.group(3),
                F1=metrics.group(4), IoU=metrics.group(5),
                deploy_maxdiff=deploy.group(1), deploy_binary=int(deploy.group(2)),
                la_arm=probe.get("la_arm", "none"), reph_arm=probe.get("reph_arm", "legacy"))


def main():
    rows = []
    for dataset in ("SYSU-CD-256", "LEVIR-CD-256"):
        for run_dir in sorted((ROOT / "outputs" / dataset).glob("*")):
            row = parse(run_dir / "train.log")
            if row:
                row["dataset"] = dataset
                row["arm"] = run_dir.name
                rows.append(row)
    out = ROOT / "p1_results.csv"
    fields = ["dataset", "arm", "mode", "la_arm", "reph_arm", "params_m", "best_epoch",
              "recall", "precision", "OA", "F1", "IoU", "deploy_maxdiff", "deploy_binary"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})
    for row in rows:
        print(f"{row['dataset']:<12} {row['arm']:<18} F1={row['F1']} ep={row['best_epoch']} "
              f"params={row['params_m']}M fold={row['deploy_maxdiff']}")
    print(f"[COLLECT] {len(rows)} runs -> {out}")


if __name__ == "__main__":
    main()
