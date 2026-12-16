#!/usr/bin/env python3
"""Plots for RepH v8 Midpoint-TAR P1 (val F1, paired deltas, deploy, params).

Every seed is drawn as its own marker; bars show the seed mean and error bars
show the standard deviation.  Partial results are refused unless --allow-missing.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ORDER = ["cg", "cg_mid_e_plain", "cg_mid_h_plain", "cg_mid_e_rep", "cg_mid_h_rep", "cg_mid_o_rep"]
LABEL = {"cg": "CTRL", "cg_mid_e_plain": "Mid-E\nplain", "cg_mid_h_plain": "Mid-H\nplain",
         "cg_mid_e_rep": "Mid-E\nrep", "cg_mid_h_rep": "Mid-H\nrep", "cg_mid_o_rep": "Mid-O\nrep"}
COLOR = {"cg": "#6e6e6e", "cg_mid_e_plain": "#aed6f1", "cg_mid_h_plain": "#d2b4de",
         "cg_mid_e_rep": "#2874a6", "cg_mid_h_rep": "#7d3c98", "cg_mid_o_rep": "#e67e22"}
SEED_MARKERS = ["o", "s", "^", "D", "v"]

BASELINES = [("cg", "CTRL (cg)"), ("cg_mid_h_plain", "H-Plain"),
             ("cg_mid_e_rep", "E-Rep"), ("cg_mid_o_rep", "H-O-Rep")]


def fnum(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def missing_check(rows, allow):
    missing = [r for r in rows if r.get("status") != "ok"]
    if missing:
        print(f"[plot] {len(missing)} missing/invalid job(s):", file=sys.stderr)
        for row in missing:
            print(f"  MISSING {row.get('dataset')} {row.get('arm')} seed={row.get('seed')} "
                  f"steps={row.get('steps')}: {row.get('reason')}", file=sys.stderr)
        if not allow:
            print("[plot] refusing to plot partial results (pass --allow-missing)",
                  file=sys.stderr)
            return False
    return True


def seed_offsets(n):
    if n <= 1:
        return [0.0]
    return [(-0.18 + 0.36 * i / (n - 1)) for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=str(HERE / "results" / "p1_summary.csv"))
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    rows = read_rows(args.csv)
    if not rows:
        print("summary csv is empty", file=sys.stderr)
        return 2
    if not missing_check(rows, args.allow_missing):
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    datasets = [d for d in ("LEVIR-CD-256", "SYSU-CD-256")
                if any(r["dataset"] == d for r in rows)]
    by = defaultdict(list)
    f1_lookup = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        by[(row["dataset"], row["arm"])].append(row)
        val = fnum(row.get("F1"))
        if val is not None:
            f1_lookup[(row["dataset"], row["arm"], int(float(row["seed"])))] = val
    for key in by:
        by[key].sort(key=lambda r: int(float(r["seed"])))

    fig, axes = plt.subplots(2, len(datasets), figsize=(7.6 * len(datasets), 8.8), squeeze=False)
    for j, ds in enumerate(datasets):
        arms = [a for a in ORDER if (ds, a) in by]
        seeds = sorted({int(float(r["seed"])) for a in arms for r in by[(ds, a)]})
        ax = axes[0][j]
        for i, arm in enumerate(arms):
            vals = [(int(float(r["seed"])), fnum(r["F1"])) for r in by[(ds, arm)]]
            vals = [(s, v) for s, v in vals if v is not None]
            if not vals:
                continue
            ys = [v for _, v in vals]
            mean = sum(ys) / len(ys)
            std = (sum((v - mean) ** 2 for v in ys) / max(1, len(ys) - 1)) ** 0.5 if len(ys) > 1 else 0.0
            ax.bar(i, mean, color=COLOR.get(arm, "#888888"), width=0.62)
            ax.errorbar(i, mean, yerr=std, color="k", capsize=3, lw=1.1)
            offsets = seed_offsets(len(vals))
            for k, (seed, val) in enumerate(vals):
                ax.scatter(i + offsets[k], val, marker=SEED_MARKERS[seeds.index(seed) % len(SEED_MARKERS)],
                           edgecolor="k", facecolor="white", zorder=5, s=26,
                           label=f"seed {seed}" if i == 0 else None)
            ax.text(i, max(ys), f"{mean*100:.2f}", ha="center", va="bottom", fontsize=7.5)
        if arms:
            ctrl = fnum(by[(ds, "cg")][0].get("F1")) if (ds, "cg") in by else None
            if ctrl is not None:
                ax.axhline(ctrl, ls="--", lw=1.0, color="k")
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([LABEL.get(a, a) for a in arms], fontsize=7.5)
        ax.set_ylabel("val F1")
        ax.set_title(ds.replace("-256", "") + " val F1 (mean±std, per-seed dots)")
        ax.legend(fontsize=7, loc="best")

        ax = axes[1][j]
        seed_values = []
        arm_labels = []
        for i, arm in enumerate(arms):
            deltas = []
            for row in by[(ds, arm)]:
                seed = int(float(row["seed"]))
                val = fnum(row.get("F1"))
                base = f1_lookup.get((ds, "cg", seed))
                if val is not None and base is not None:
                    deltas.append((seed, (val - base) * 100.0))
            if not deltas:
                continue
            ys = [d for _, d in deltas]
            mean = sum(ys) / len(ys)
            std = (sum((d - mean) ** 2 for d in ys) / max(1, len(ys) - 1)) ** 0.5 if len(ys) > 1 else 0.0
            x = len(seed_values)
            seed_values.append((arm, mean, std, deltas))
            ax.bar(x, mean, color=COLOR.get(arm, "#888888"), width=0.62)
            ax.errorbar(x, mean, yerr=std, color="k", capsize=3, lw=1.1)
            for k, (seed, val) in enumerate(deltas):
                off = seed_offsets(len(deltas))[k]
                ax.scatter(x + off, val, marker=SEED_MARKERS[seeds.index(seed) % len(SEED_MARKERS)],
                           edgecolor="k", facecolor="white", zorder=5, s=26)
            arm_labels.append(LABEL.get(arm, arm))
        ax.axhline(0.0, color="k", lw=1.0, ls="--")
        ax.set_xticks(range(len(arm_labels)))
        ax.set_xticklabels(arm_labels, fontsize=7.5)
        ax.set_ylabel("Δ val F1 vs CG (pp)")
        ax.set_title("paired per-seed Δ vs CG (mean±std)")
    fig.tight_layout()
    p1_path = out / "p1_val_f1.png"
    fig.savefig(p1_path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(datasets), figsize=(7.0 * len(datasets), 4.6), squeeze=False)
    for j, ds in enumerate(datasets):
        ax = axes[0][j]
        arms = [a for a in ORDER if (ds, a) in by]
        ds_seeds = sorted({int(float(r["seed"])) for a in arms for r in by[(ds, a)]})
        for i, arm in enumerate(arms):
            vals = [(int(float(r["seed"])), fnum(r.get("deploy_max_diff")))
                    for r in by[(ds, arm)]]
            vals = [(s, v) for s, v in vals if v is not None]
            if not vals:
                continue
            ys = [v for _, v in vals]
            ax.bar(i, max(ys), color=COLOR.get(arm, "#888888"), width=0.62, alpha=0.85)
            for k, (seed, val) in enumerate(vals):
                ax.scatter(i + seed_offsets(len(vals))[k], val,
                           marker=SEED_MARKERS[ds_seeds.index(seed) % len(SEED_MARKERS)],
                           edgecolor="k", facecolor="white", zorder=5, s=26)
        ax.axhline(2e-4, color="red", ls="--", lw=1.0, label="2e-4 policy")
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([LABEL.get(a, a) for a in arms], fontsize=7.5)
        ax.set_ylabel("deploy max |Δp|")
        all_deploy = [fnum(x.get("deploy_max_diff")) for a in arms for x in by[(ds, a)]]
        all_deploy = [v for v in all_deploy if v is not None]
        if all_deploy and all(v > 0 for v in all_deploy):
            ax.set_yscale("log")
        ax.set_title(ds.replace("-256", "") + " deploy max prob diff (per seed)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    deploy_path = out / "p1_deploy.png"
    fig.savefig(deploy_path, dpi=160)
    plt.close(fig)
    print(f"wrote {p1_path} and {deploy_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
