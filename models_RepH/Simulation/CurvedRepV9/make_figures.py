"""Generate summary figures for CurvedRepV9 from result JSONs."""
from __future__ import annotations

import glob
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)


def load_suite(name: str):
    out = defaultdict(list)
    for f in sorted((RES / f"sweep_{name}").glob("*.json")):
        if f.name in ("analysis.json", "summary.json"):
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        out[f.stem].append(d)
    return out


def mean_std(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def bars(ax, labels, means, stds, title, ylim=(0.85, 1.0), color="#4472c4"):
    x = list(range(len(labels)))
    ax.bar(x, means, yerr=stds, capsize=3, color=color, alpha=0.88, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    for xi, m in zip(x, means):
        ax.text(xi, m + 0.003, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)


def fig_main():
    data = load_suite("main")
    models = ["euc", "old_v9_learn", "T_learn", "S", "H_cyclic", "T+S", "full_comm", "full_both", "full_cyclic"]
    short = {"euc": "Euc", "old_v9_learn": "Old v9", "T_learn": "T", "S": "S", "H_cyclic": "H",
             "T+S": "T+S", "full_comm": "Full(comm)", "full_both": "Full(both)", "full_cyclic": "Full(cyclic)"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, task in zip(axes, ["J", "J2"]):
        means, stds, labs = [], [], []
        for m in models:
            ds = [d for k, v in data.items()
                  if (mm := re.match(r"^(J2?)_(.+)_s(\d+)$", k)) and mm.group(1) == task and mm.group(2) == m
                  for d in v]
            a = [d["final"]["auc"] for d in ds]
            if not a:
                continue
            mm_, ss_ = mean_std(a)
            labs.append(short[m]); means.append(mm_); stds.append(ss_)
        bars(ax, labs, means, stds, f"Main sweep / {task}: AUC (3 seeds)")
    axes[0].set_ylabel("Validation AUC")
    fig.tight_layout()
    fig.savefig(FIG / "fig_main_auc.png", dpi=150)
    plt.close(fig)


def fig_curvature():
    data = load_suite("curvature")
    # group by s_true string and model label
    groups = defaultdict(lambda: defaultdict(list))
    for stem, v in data.items():
        m = re.match(r"^(J2?)_s(\d{4})_(.+)_s(\d+)$", stem)
        if not m:
            continue
        task, st, label, seed = m.groups()
        groups[(task, st)][label].extend(v)
    settings = sorted({k[1] for k in groups})
    labels = ["euc", "full_cyclic_fixed", "full_cyclic", "full_cyclic_true"]
    names = {"euc": "Euc", "full_cyclic_fixed": "Fixed s", "full_cyclic": "Learnable s", "full_cyclic_true": "True s"}
    colors = ["#a5a5a5", "#ffc000", "#4472c4", "#70ad47"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
    for ax, task in zip(axes, ["J", "J2"]):
        width = 0.2
        xs = range(len(settings))
        for j, lab in enumerate(labels):
            vals = [statistics.mean(d["final"]["auc"] for d in groups[(task, st)][lab]) for st in settings]
            ax.bar([x + (j - 1.5) * width for x in xs], vals, width=width, label=names[lab], color=colors[j], edgecolor="black", linewidth=0.4)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([{"0303": "0.3, 0.3", "0416": "0.4, 1.6", "2008": "2.0, 0.8"}.get(s, s) for s in settings])
        ax.set_xlabel("s_true per group")
        ax.set_ylim(0.85, 1.0)
        ax.set_title(f"Curvature sweep / {task}: AUC (3 seeds)")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Validation AUC")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_curvature.png", dpi=150)
    plt.close(fig)


def fig_roles():
    data = load_suite("roles")
    tasks = ["T", "S", "H", "Hcomm"]
    models = ["euc", "T_learn", "S", "H_cyclic", "H_comm", "full_cyclic"]
    names = {"euc": "Euc", "T_learn": "T", "S": "S", "H_cyclic": "H(cyclic)", "H_comm": "H(comm)", "full_cyclic": "Full(cyclic)"}
    mat = []
    for m in models:
        row = []
        for task in tasks:
            vals = []
            for stem, v in data.items():
                mm = re.match(r"^(J2?|Jorth|Hcomm|T|S|H)_(.+)_s(\d+)$", stem)
                if not mm:
                    continue
                if mm.group(1) == task and mm.group(2) == m:
                    vals += [d["final"]["auc"] for d in v]
            row.append(statistics.mean(vals) if vals else float("nan"))
        mat.append(row)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(mat, cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(tasks))); ax.set_xticklabels(["T", "S", "H(cyclic)", "H(comm)"])
    ax.set_yticks(range(len(models))); ax.set_yticklabels([names[m] for m in models])
    for i in range(len(models)):
        for j in range(len(tasks)):
            ax.text(j, i, f"{mat[i][j]:.3f}", ha="center", va="center", color="white" if mat[i][j] < 0.8 else "black", fontsize=8)
    ax.set_title("Role specialization: AUC per task (2 seeds)")
    fig.colorbar(im, ax=ax, label="AUC", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG / "fig_roles.png", dpi=150)
    plt.close(fig)


def fig_final():
    data = load_suite("final")
    order = [
        ("full_cyclic_uniform_hyp_plane", "cyc+uniform+plane"),
        ("full_cyclic_uniform_hyp_proto", "cyc+uniform+proto"),
        ("full_both_uniform_hyp_plane", "both+uniform+plane"),
        ("full_both_uniform_hyp_proto", "both+uniform+proto"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, task in zip(axes, ["J", "J2"]):
        labs, means, stds = [], [], []
        for model, lab in order:
            vals = [d["final"]["auc"] for stem, v in data.items()
                    if re.match(rf"^({task})_{re.escape(model)}_s(\d+)$", stem) for d in v]
            mm_, ss_ = mean_std(vals)
            labs.append(lab); means.append(mm_); stds.append(ss_)
        bars(ax, labs, means, stds, f"Final combo / {task}: AUC (3 seeds)", ylim=(0.9, 1.0), color="#2f5597")
    axes[0].set_ylabel("Validation AUC")
    fig.tight_layout()
    fig.savefig(FIG / "fig_final_combo.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_main()
    fig_curvature()
    fig_roles()
    fig_final()
    print("figures written to", FIG)
