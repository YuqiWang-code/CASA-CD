"""Aggregate RepH v6 P1 runs into per-arm tables.

Reads every run directory under --root that contains val_probe_result.json (or
result.json), merges optional gradient diagnostics from --grads, and writes
p1_summary.csv plus a markdown table with per-dataset means and deltas against
the CTRL arm (arm = none).

Run from models_RepH/Code:
    python tools/collect_reph_v6.py --root /path/Run6/outputs/P1 \
        --grads results/p1_grads.csv --out results/p1_summary
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load_rows(root):
    rows = []
    for run_dir in sorted(root.glob("*/*/seed*/steps*/attempt01")):
        probe_path = run_dir / "val_probe_result.json"
        result_path = run_dir / "result.json"
        if probe_path.exists():
            payload = json.loads(probe_path.read_text(encoding="utf-8"))
            metrics = payload.get("val_probe", {})
            deploy = payload.get("deploy_check", {})
            arm = payload.get("reph_arm", "")
            arm = payload.get("la_arm") if payload.get("la_arm", "none") != "none" else arm
            arm = payload.get("strain_arm") if payload.get("strain_arm", "none") != "none" else arm
        elif result_path.exists():
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            metrics = payload.get("metrics", {})
            deploy = payload
            arm = payload.get("module", "")
        else:
            continue
        manifest = {}
        if (run_dir / "run_manifest.json").exists():
            manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        rows.append(dict(
            dataset=run_dir.parts[-5], arm=manifest.get("cth_arm") or arm or "none",
            seed=manifest.get("seed"), steps=manifest.get("max_steps_requested"),
            f1=metrics.get("F1"), iou=metrics.get("IoU"),
            recall=metrics.get("recall"), precision=metrics.get("precision"),
            oa=metrics.get("OA"),
            best_epoch=payload.get("best_epoch"),
            deploy_max_diff=deploy.get("max_diff"),
            binary_disagreement=deploy.get("binary_disagreement"),
            train_params=manifest.get("cth_assets", {}).get("train_params")
            if isinstance(manifest.get("cth_assets"), dict) else None,
            path=str(run_dir)))
    return rows


def merge_grads(rows, grads_path):
    if not grads_path or not Path(grads_path).exists():
        return rows
    table = {}
    with Path(grads_path).open() as handle:
        for entry in csv.DictReader(handle):
            table[entry["run"]] = entry
    for row in rows:
        key = row["path"].split("outputs/P1/")[-1].rstrip("/")
        entry = table.get(key) or table.get("outputs/P1/" + key)
        if entry:
            for name, value in entry.items():
                if name.startswith("grad_"):
                    row[name] = float(value) if value else None
    return rows


def write_markdown(rows, out_md):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["arm"])].append(row)
    lines = ["# RepH v6 CTH-Rep P1 summary", "",
             "| dataset | arm | n | val F1 (mean) | IoU | recall | precision | deploy maxdiff |",
             "|---|---|---|---|---|---|---|---|"]
    for (dataset, arm), items in sorted(groups.items()):
        def avg(key):
            values = [i[key] for i in items if i.get(key) is not None]
            return f"{mean(values):.4f}" if values else "-"
        diffs = [i["deploy_max_diff"] for i in items if i.get("deploy_max_diff") is not None]
        lines.append(f"| {dataset} | {arm} | {len(items)} | {avg('f1')} | {avg('iou')} | "
                     f"{avg('recall')} | {avg('precision')} | "
                     f"{max(diffs) if diffs else '-'} |")
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--grads", default=None)
    parser.add_argument("--out", default="results/p1_summary")
    args = parser.parse_args()

    rows = merge_grads(load_rows(args.root), args.grads)
    base = Path(args.out)
    base.parent.mkdir(parents=True, exist_ok=True)
    csv_path = base.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        fieldnames = list(rows[0]) if rows else ["dataset"]
        for row in rows:
            fieldnames += [key for key in row if key not in fieldnames]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    write_markdown(rows, base.with_suffix(".md"))
    print(f"{len(rows)} runs -> {csv_path}, {base.with_suffix('.md')}")


if __name__ == "__main__":
    main()
