#!/usr/bin/env python3
"""Render the P1 markdown table from results/p1_summary.csv (v8)."""
import argparse
import csv
from collections import defaultdict

ORDER = ["cg", "cg_mid_e_plain", "cg_mid_h_plain", "cg_mid_e_rep", "cg_mid_h_rep", "cg_mid_o_rep"]
NAME = {
    "cg": "CTRL (cg)",
    "cg_mid_e_plain": "Mid-E plain",
    "cg_mid_h_plain": "Mid-H plain",
    "cg_mid_e_rep": "Mid-E rep",
    "cg_mid_h_rep": "Mid-H rep",
    "cg_mid_o_rep": "Mid-O rep",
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
        if not r or r.get(key, "") == "":
            return "—"
        return fmt.format(float(r[key]))

    def delta(ds, arm):
        r = data[ds].get(arm)
        if not r or r.get("delta_pp", "") == "":
            return "—"
        return f"{float(r['delta_pp']):+.2f}"

    print(r"| 臂 | 总参数(M) | LEVIR F1 | Δ pp | SYSU F1 | Δ pp | deploy max\|Δp\| |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for arm in ORDER:
        if not any(arm in data[d] for d in data):
            continue
        p = cell("LEVIR-CD-256", arm, "total_params_m", "{:.3f}")
        if p == "—":
            p = cell("SYSU-CD-256", arm, "total_params_m", "{:.3f}")
        dep = max(
            [float(data[d][arm]["deploy_max_diff"]) for d in data
             if arm in data[d] and data[d][arm].get("deploy_max_diff")]
            or [0.0]
        )
        print(f"| {NAME[arm]} | {p} | {cell('LEVIR-CD-256', arm, 'F1')} | {delta('LEVIR-CD-256', arm)} "
              f"| {cell('SYSU-CD-256', arm, 'F1')} | {delta('SYSU-CD-256', arm)} | {dep:.1e} |")


if __name__ == "__main__":
    main()
