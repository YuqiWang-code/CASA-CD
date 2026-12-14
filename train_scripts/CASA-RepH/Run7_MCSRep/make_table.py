#!/usr/bin/env python3
"""Render the P1 markdown table from results/p1_summary.csv."""
import argparse
import csv
from collections import defaultdict

ORDER = [
    "none",
    "cth-v6-e-plain",
    "cth-v6-h-plain",
    "mcs-e-fixed",
    "mcs-h-fixed",
    "mcs-e-plain",
    "mcs-h-plain",
    "mcs-e-rep",
    "mcs-h-rep",
]
NAME = {
    "none": "CTRL",
    "cth-v6-e-plain": "CTH-v6 E-plain",
    "cth-v6-h-plain": "CTH-v6 H-plain",
    "mcs-e-fixed": "MCS E-fixed",
    "mcs-h-fixed": "MCS H-fixed",
    "mcs-e-plain": "MCS E-plain",
    "mcs-h-plain": "MCS H-plain",
    "mcs-e-rep": "MCS E-rep",
    "mcs-h-rep": "MCS H-rep",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/p1_summary.csv")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv)))
    data = defaultdict(dict)
    for r in rows:
        data[r["dataset"]][r["arm"]] = r

    def cell(ds, arm, key, fmt="{:.4f}"):
        r = data[ds].get(arm)
        if not r or r[key] == "":
            return "—"
        return fmt.format(float(r[key]))

    def delta(ds, arm):
        r = data[ds].get(arm)
        if not r or r.get("delta_pp", "") == "":
            return "—"
        return f"{float(r['delta_pp']):+.2f}"

    print("| 臂 | 几何+evidence | LEVIR F1 | Δ pp | SYSU F1 | Δ pp | deploy max\\|Δp\\| |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for arm in ORDER:
        if not any(arm in data[d] for d in data):
            continue
        p = cell("LEVIR-CD-256", arm, "geom_plus_evidence", "{:.0f}")
        if p == "—":
            p = cell("SYSU-CD-256", arm, "geom_plus_evidence", "{:.0f}")
        dep = max(
            [float(data[d][arm]["deploy_max_diff"]) for d in data if arm in data[d] and data[d][arm]["deploy_max_diff"]]
            or [0.0]
        )
        print(
            f"| {NAME[arm]} | {p} | {cell('LEVIR-CD-256', arm, 'F1')} | {delta('LEVIR-CD-256', arm)} "
            f"| {cell('SYSU-CD-256', arm, 'F1')} | {delta('SYSU-CD-256', arm)} | {dep:.1e} |"
        )


if __name__ == "__main__":
    main()
