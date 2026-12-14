"""Plot RepH v6 P1 results from p1_summary.csv.

Usage:
    python plot_p1.py --csv /path/p1_summary.csv --out figures
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ["none", "e-metric-fixed", "e-metric-plain", "e-metric-rep",
        "h-metric-fixed", "h-metric-plain", "h-metric-rep"]
SHORT = ["CTRL", "E-fixed", "E-plain", "E-rep", "H-fixed", "H-plain", "H-rep"]
COLORS = ["#888888", "#5b8fd6", "#7fb3e0", "#a8cbe8", "#d65b5b", "#e08f7f", "#e8b8a8"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/p1_summary.csv")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    datasets = sorted({r["dataset"] for r in rows})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.0), squeeze=False)
    for axis, ds in zip(axes[0], datasets):
        data = [r for r in rows if r["dataset"] == ds]
        ctrl = [float(r["f1"]) for r in data if r["arm"] == "none" and r["f1"]]
        ctrl_mean = float(np.mean(ctrl)) if ctrl else float("nan")
        for i, arm in enumerate(ARMS):
            values = [float(r["f1"]) for r in data if r["arm"] == arm and r["f1"]]
            if not values:
                continue
            axis.bar(i, float(np.mean(values)), color=COLORS[i], edgecolor="black", linewidth=0.5)
            axis.text(i, float(np.mean(values)) + 0.0004, f"{np.mean(values):.4f}",
                      ha="center", fontsize=7)
        axis.axhline(ctrl_mean, color="black", linestyle="--", linewidth=0.9)
        axis.set_xticks(range(len(ARMS)))
        axis.set_xticklabels(SHORT, rotation=20, fontsize=8)
        axis.set_title(ds.strip())
        axis.set_ylim(ctrl_mean - 0.02, ctrl_mean + 0.02)
        axis.set_ylabel("val F1 (best epoch, seed 2333)")
        axis.grid(axis="y", alpha=0.3)
    fig.suptitle("RepH v6 CTH-Rep P1: 8K steps, val-only, dashed = CTRL")
    fig.tight_layout()
    fig.savefig(out / "p1_val_f1.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for axis, ds in zip(axes, datasets):
        data = [r for r in rows if r["dataset"] == ds]
        names, vals = [], []
        for i, arm in enumerate(ARMS):
            items = [r for r in data if r["arm"] == arm]
            if not items:
                continue
            names.append(SHORT[i])
            diffs = [float(r["deploy_max_diff"]) for r in items if r["deploy_max_diff"]]
            vals.append(max(diffs) if diffs else 0.0)
        axis.bar(range(len(vals)), vals, color=COLORS[:len(vals)], edgecolor="black", linewidth=0.5)
        axis.axhline(2e-4, color="red", linestyle=":", linewidth=1.0)
        axis.set_yscale("log")
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels(names, rotation=20, fontsize=8)
        axis.set_title(f"{ds.strip()} deploy maxdiff (red = 2e-4)")
        axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "p1_deploy.png", dpi=200)
    plt.close(fig)

    if any(name.startswith("grad_") for name in rows[0]):
        groups = ["grad_encoder", "grad_cth_geometry", "grad_cth_evidence"]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), squeeze=False)
        for axis, ds in zip(axes[0], datasets):
            data = [r for r in rows if r["dataset"] == ds]
            width = 0.8 / len(groups)
            for gi, name in enumerate(groups):
                vals = []
                for arm in ["e-metric-plain", "h-metric-plain"]:
                    items = [float(r[name]) for r in data
                             if r["arm"] == arm and r.get(name) not in (None, "")]
                    vals.append(max(items) if items else 0.0)
                axis.bar([0 + gi * width, 1 + gi * width], vals, width=width,
                         label=name.replace("grad_", ""))
            axis.set_xticks([0.4, 1.4])
            axis.set_xticklabels(["E-plain", "H-plain"])
            axis.set_yscale("log")
            axis.set_title(f"{ds.strip()} CTH gradient norms")
            axis.legend(fontsize=6)
            axis.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "p1_grads.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
