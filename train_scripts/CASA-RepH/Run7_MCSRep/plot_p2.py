#!/usr/bin/env python3
"""Plot RepH v7 P2 means (3 seeds): val F1 and paired delta vs CTRL."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ["none", "cth-v6-h-plain", "mcs-e-plain", "mcs-h-plain"]
LABELS = ["CTRL", "CTH-v6 H-plain", "MCS E-plain", "MCS H-plain"]
COLORS = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#d62728"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/p2_means.csv")
    ap.add_argument("--out", default="figures/p2_val_f1.png")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    by = defaultdict(dict)
    ds_list = []
    for r in rows:
        ds = r["dataset"]
        if ds not in ds_list:
            ds_list.append(ds)
        by[ds][r["arm"]] = r
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, ds in zip(axes, ["SYSU-CD-256", "LEVIR-CD-256"]):
        if ds not in by:
            continue
        ax.set_title(ds)
        xs = []
        for i, arm in enumerate(ARMS):
            r = by[ds].get(arm)
            if not r:
                continue
            m = float(r["F1_mean"])
            s = float(r["F1_std"] or 0)
            ax.bar(i, m, color=COLORS[i], alpha=0.85)
            ax.errorbar(i, m, yerr=s, fmt="none", ecolor="black", capsize=4)
            # per-seed scatter
            seeds = r["per_seed"].split(";")
            vals = [float(x.split(":")[1]) for x in seeds if x]
            ax.scatter([i] * len(vals), vals, color="black", s=10, zorder=3)
            ax.text(i, m + 0.0015, f"{m:.4f}", ha="center", fontsize=8)
            xs.append(i)
        ax.set_xticks(xs)
        ax.set_xticklabels([LABELS[i] for i in xs], rotation=20, ha="right", fontsize=8)
        lo = min(float(by[ds][a]["F1_mean"]) for a in by[ds]) - 0.01
        hi = max(float(by[ds][a]["F1_mean"]) + float(by[ds][a]["F1_std"] or 0) for a in by[ds]) + 0.01
        ax.set_ylim(lo, hi)
        ax.set_ylabel("val F1 (mean of 3 seeds)")
    plt.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
