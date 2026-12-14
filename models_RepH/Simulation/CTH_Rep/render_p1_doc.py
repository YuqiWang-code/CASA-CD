"""Render the P1 result tables into the RepH v6 conclusions document.

Reads p1_summary.csv (from tools/collect_reph_v6.py) and replaces the
`<!-- P1_TABLE -->` marker in the conclusions markdown with two markdown tables:
per-dataset arm means and deltas against CTRL, plus the geometry-gradient table
when grad columns are present.

Usage:
    python render_p1_doc.py --csv results/p1_summary.csv \
        --doc ../../docs/temporary/RepH/RepH_v6_CTH-Rep_结论.md
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ARMS = ["none", "e-metric-fixed", "e-metric-plain", "e-metric-rep",
        "h-metric-fixed", "h-metric-plain", "h-metric-rep"]


def fmt(value, digits=4):
    return "-" if value is None or value == "" else f"{float(value):.{digits}f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/p1_summary.csv")
    parser.add_argument("--doc", required=True)
    args = parser.parse_args()

    rows = [r for r in csv.DictReader(open(args.csv)) if r.get("f1")]
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["arm"])].append(row)
    datasets = sorted({r["dataset"] for r in rows})

    lines = ["", "| dataset | arm | n | val F1 | IoU | recall | precision | ΔF1 vs CTRL | deploy maxdiff |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ds in datasets:
        ctrl = groups.get((ds, "none"), [])
        ctrl_f1 = mean(float(r["f1"]) for r in ctrl) if ctrl else None
        for arm in ARMS:
            items = groups.get((ds, arm), [])
            if not items:
                continue
            f1 = mean(float(r["f1"]) for r in items)
            delta = "-" if ctrl_f1 is None or arm == "none" else f"{100 * (f1 - ctrl_f1):+.2f}pp"
            diffs = [float(r["deploy_max_diff"]) for r in items if r.get("deploy_max_diff")]
            lines.append(
                f"| {ds} | {arm} | {len(items)} | {fmt(f1)} | "
                f"{fmt(mean(float(r['iou']) for r in items if r.get('iou')))} | "
                f"{fmt(mean(float(r['recall']) for r in items if r.get('recall')))} | "
                f"{fmt(mean(float(r['precision']) for r in items if r.get('precision')))} | "
                f"{delta} | {(f'{max(diffs):.1e}' if diffs else '-')} |")
    lines.append("")

    grad_cols = [c for c in (rows[0].keys() if rows else []) if c.startswith("grad_")]
    if grad_cols:
        lines += ["", "| dataset | arm | encoder | tar | decoder | CTH geometry | CTH evidence |",
                  "|---|---|---|---|---|---|---|"]
        for ds in datasets:
            for arm in ARMS:
                items = groups.get((ds, arm), [])
                if not items:
                    continue
                values = []
                for col in ["grad_encoder", "grad_tar", "grad_decoder",
                            "grad_cth_geometry", "grad_cth_evidence"]:
                    nums = [float(r[col]) for r in items if r.get(col) not in (None, "")]
                    values.append(f"{max(nums):.2e}" if nums else "-")
                lines.append(f"| {ds} | {arm} | " + " | ".join(values) + " |")
        lines.append("")

    doc = Path(args.doc)
    text = doc.read_text(encoding="utf-8")
    start = "<!-- P1_TABLE_START -->"
    end = "<!-- P1_TABLE_END -->"
    if start not in text or end not in text:
        raise SystemExit("missing P1 table markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    text = head + start + "\n" + "\n".join(lines) + "\n" + end + tail
    doc.write_text(text, encoding="utf-8")
    print(f"updated {doc}")


if __name__ == "__main__":
    main()
