#!/usr/bin/env python3
"""Plots for RepH v7 MCS-Rep P1 (val F1, deltas, deploy, params)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
LABEL = {
    "none": "CTRL",
    "cth-v6-e-plain": "CTH-v6\nE-plain",
    "cth-v6-h-plain": "CTH-v6\nH-plain",
    "mcs-e-fixed": "MCS\nE-fixed",
    "mcs-h-fixed": "MCS\nH-fixed",
    "mcs-e-plain": "MCS\nE-plain",
    "mcs-h-plain": "MCS\nH-plain",
    "mcs-e-rep": "MCS\nE-rep",
    "mcs-h-rep": "MCS\nH-rep",
}
COLOR = {
    "none": "#6e6e6e",
    "cth-v6-e-plain": "#7fb3d5",
    "cth-v6-h-plain": "#c39bd3",
    "mcs-e-fixed": "#aed6f1",
    "mcs-h-fixed": "#d2b4de",
    "mcs-e-plain": "#5dade2",
    "mcs-h-plain": "#a569bd",
    "mcs-e-rep": "#2874a6",
    "mcs-h-rep": "#7d3c98",
}


def load(path):
    rows = list(csv.DictReader(open(path)))
    data = defaultdict(dict)
    for r in rows:
        v = r["F1"]
        if not v:
            continue
        data[r["dataset"]][r["arm"]] = r
    return data


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/p1_summary.csv")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    data = load(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in ("LEVIR-CD-256", "SYSU-CD-256") if d in data]

    fig, axes = plt.subplots(2, len(datasets), figsize=(7.4 * len(datasets), 8.6), squeeze=False)
    for j, ds in enumerate(datasets):
        arms = [a for a in ORDER if a in data[ds]]
        vals = [fnum(data[ds][a]["F1"]) for a in arms]
        ctrl = fnum(data[ds]["none"]["F1"])
        ax = axes[0][j]
        ax.bar(range(len(arms)), vals, color=[COLOR.get(a, "#888888") for a in arms])
        ax.axhline(ctrl, ls="--", lw=1.2, color="k")
        for i, v in enumerate(vals):
            if v is not None:
                ax.text(i, v, f"{v*100:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([LABEL.get(a, a) for a in arms], fontsize=7.5)
        ax.set_ylim(ctrl - 0.03, ctrl + 0.03)
        ax.set_title(ds.replace("-256", ""))
        ax.set_ylabel("val F1 (best epoch)")
        ax.grid(axis="y", alpha=0.3)

        ax = axes[1][j]
        dl = [fnum(data[ds][a]["delta_pp"]) for a in arms]
        ax.bar(range(len(arms)), dl, color=[COLOR.get(a, "#888888") for a in arms])
        ax.axhline(0, color="k", lw=1)
        ax.axhline(0.3, ls=":", color="#c0392b", lw=1)
        ax.axhline(-0.3, ls=":", color="#c0392b", lw=1)
        for i, v in enumerate(dl):
            if v is not None:
                ax.text(i, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([LABEL.get(a, a) for a in arms], fontsize=7.5)
        ax.set_ylabel("Δ val F1 vs CTRL (pp)")
        ax.set_title("Δ vs CTRL (dotted ±0.3pp)")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("RepH v7 MCS-Rep P1: 8K steps, seed 2333, val-only", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "p1_val_f1.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    ax = axes[0]
    width = 0.38
    for j, ds in enumerate(datasets):
        arms = [a for a in ORDER if a in data[ds]]
        vals = [fnum(data[ds][a]["deploy_max_diff"]) for a in arms]
        xs = [i + (j - 0.5) * width for i in range(len(arms))]
        ax.bar(xs, vals, width=width, label=ds.replace("-256", ""))
    ax.axhline(2e-4, ls="--", color="#c0392b", lw=1)
    ax.set_yscale("log")
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL.get(a, a) for a in ORDER], fontsize=7.5)
    ax.set_ylabel("max |prob diff| (log)")
    ax.set_title("deploy fold consistency (--, 2e-4)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3, which="both")

    ax = axes[1]
    for j, ds in enumerate(datasets):
        arms = [a for a in ORDER if a in data[ds]]
        vals = []
        for a in arms:
            r = data[ds][a]
            vals.append(fnum(r.get("geom_plus_evidence")) or 0.0)
        xs = [i + (j - 0.5) * width for i in range(len(arms))]
        ax.bar(xs, vals, width=width, label=ds.replace("-256", ""))
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL.get(a, a) for a in ORDER], fontsize=7.5)
    ax.set_ylabel("geometry + evidence params")
    ax.set_title("deploy-time geometry + evidence")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out / "p1_deploy.png", dpi=170)
    plt.close(fig)
    print(f"wrote {out}/p1_val_f1.png, p1_deploy.png")


if __name__ == "__main__":
    main()
