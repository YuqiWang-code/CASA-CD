#!/usr/bin/env python3
"""Render the P1 markdown table from results/p1_summary.csv (v8, seed-aware).

The table keeps every seed value and every paired comparison (CG, H-Plain,
E-Rep, H-O-Rep); missing jobs are listed explicitly and make the tool exit
non-zero unless --allow-missing is given.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["cg", "cg_mid_e_plain", "cg_mid_h_plain", "cg_mid_e_rep", "cg_mid_h_rep", "cg_mid_o_rep"]
NAME = {
    "cg": "CTRL (cg)",
    "cg_mid_e_plain": "Mid-E plain",
    "cg_mid_h_plain": "Mid-H plain",
    "cg_mid_e_rep": "Mid-E rep",
    "cg_mid_h_rep": "Mid-H rep",
    "cg_mid_o_rep": "Mid-O rep",
}
DATASETS = ["LEVIR-CD-256", "SYSU-CD-256"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fnum(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def lookup(means, dataset, arm):
    for row in means:
        if row.get("dataset") == dataset and row.get("arm") == arm:
            return row
    return None


def paired_cell(row, label):
    if not row:
        return "—"
    n = row.get(f"delta_pp_vs_{label}_n", "")
    mean = fnum(row.get(f"delta_pp_vs_{label}_mean"))
    std = fnum(row.get(f"delta_pp_vs_{label}_std"))
    if mean is None:
        return "—"
    per_seed = row.get(f"per_seed_delta_{label}", "") or "—"
    n_txt = n if n != "" else "?"
    txt = f"{mean:+.2f}±{std:.2f} [n={n_txt}] {per_seed}"
    return txt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", "--summary", dest="csv",
                    default=str(HERE / "results" / "p1_summary.csv"))
    ap.add_argument("--means", default=str(HERE / "results" / "p1_means.csv"))
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    summary = read_csv(args.csv)
    means = read_csv(args.means) if Path(args.means).is_file() else []
    missing = [r for r in summary if r.get("status") != "ok"]
    if missing:
        print(f"[make_table] {len(missing)} missing/invalid job(s):", file=sys.stderr)
        for row in missing:
            print(f"  MISSING {row.get('dataset')} {row.get('arm')} seed={row.get('seed')} "
                  f"steps={row.get('steps')}: {row.get('reason')}", file=sys.stderr)
        if not args.allow_missing:
            print("[make_table] refusing to render a complete table with missing jobs "
                  "(pass --allow-missing to render partial results)", file=sys.stderr)
            return 2
    if not means:
        print("[make_table] means csv missing; run collect_p1.py first", file=sys.stderr)
        return 2
    for dataset in DATASETS:
        print(f"\n### {dataset} (val selection; seed dimension preserved)\n")
        print("| Arm | params (M) | F1 per seed | F1 mean±std | Δ vs CG (pp) | "
              "Δ vs H-Plain (pp) | Δ vs E-Rep (pp) | Δ vs H-O-Rep (pp) | deploy max |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for arm in ORDER:
            row = lookup(means, dataset, arm)
            if row is None:
                print(f"| {NAME[arm]} | — | — | — | — | — | — | — | — |")
                continue
            params = fnum(row.get("total_params_m"))
            params_txt = f"{params:.3f}" if params is not None else "—"
            per_seed = row.get("per_seed_f1") or "—"
            mean = fnum(row.get("F1_mean"))
            std = fnum(row.get("F1_std"))
            mean_txt = (f"{mean:.4f}±{std:.4f}" if mean is not None and std is not None
                        else "—")
            if row.get("n_valid") not in (None, "") and \
                    int(float(row["n_valid"])) < int(float(row.get("n_expected") or 0)):
                mean_txt += f" ({row['n_valid']}/{row['n_expected']})"
            dep = fnum(row.get("deploy_max_diff_max"))
            dep_txt = f"{dep:.1e}" if dep is not None else "—"
            print(f"| {NAME[arm]} | {params_txt} | {per_seed} | {mean_txt} | "
                  f"{paired_cell(row, 'cg')} | {paired_cell(row, 'h_plain')} | "
                  f"{paired_cell(row, 'e_rep')} | {paired_cell(row, 'o_rep')} | {dep_txt} |")
    if missing:
        print("\nMissing jobs (partial table):")
        for row in missing:
            print(f"- {row.get('dataset')} {row.get('arm')} seed={row.get('seed')} "
                  f"steps={row.get('steps')}: {row.get('reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
