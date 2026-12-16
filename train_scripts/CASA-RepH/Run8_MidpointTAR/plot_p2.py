#!/usr/bin/env python3
"""Plots for RepH v8 Midpoint-TAR P2 (3 seeds): F1 and paired deltas.

Bars are seed means, error bars standard deviations, and every seed is plotted
as its own marker.  Paired deltas are shown against all four baselines
(CG, H-Plain, E-Rep, H-O-Rep) with n=pair counts; partial results are refused
unless --allow-missing is given.
"""
import argparse
import csv
import sys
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
BASELINES = [("cg", "vs CG"), ("cg_mid_h_plain", "vs H-Plain"),
             ("cg_mid_e_rep", "vs E-Rep"), ("cg_mid_o_rep", "vs H-O-Rep")]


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


def seed_offsets(n):
    if n <= 1:
        return [0.0]
    return [(-0.18 + 0.36 * i / (n - 1)) for i in range(n)]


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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", "--summary", dest="csv",
                    default=str(HERE / "results" / "p2_summary.csv"))
    ap.add_argument("--means", default=str(HERE / "results" / "p2_means.csv"))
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
    by = {}
    lookup = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        by.setdefault((row["dataset"], row["arm"]), []).append(row)
        val = fnum(row.get("F1"))
        if val is not None:
            lookup[(row["dataset"], row["arm"], int(float(row["seed"])))] = val
    for key in by:
        by[key].sort(key=lambda r: int(float(r["seed"])))

    fig, axes = plt.subplots(5, len(datasets), figsize=(7.0 * len(datasets), 18.0), squeeze=False)
    for j, ds in enumerate(datasets):
        arms = [a for a in ORDER if (ds, a) in by]
        seeds = sorted({int(float(r["seed"])) for a in arms for r in by[(ds, a)]})
        # Row 0: F1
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
            for k, (seed, val) in enumerate(vals):
                ax.scatter(i + seed_offsets(len(vals))[k], val,
                           marker=SEED_MARKERS[seeds.index(seed) % len(SEED_MARKERS)],
                           edgecolor="k", facecolor="white", zorder=5, s=26,
                           label=f"seed {seed}" if i == 0 else None)
            ax.text(i, max(ys), f"{mean*100:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([LABEL.get(a, a) for a in arms], fontsize=7.5)
        ax.set_ylabel("val F1")
        ax.set_title(ds.replace("-256", "") + " val F1 (mean±std, per-seed dots)")
        ax.legend(fontsize=7, loc="best")
        # Rows 1..4: paired delta against each baseline
        for b_index, (base_arm, base_title) in enumerate(BASELINES):
            ax = axes[1 + b_index][j]
            for i, arm in enumerate(arms):
                deltas = []
                for row in by[(ds, arm)]:
                    seed = int(float(row["seed"]))
                    val = fnum(row.get("F1"))
                    base = lookup.get((ds, base_arm, seed))
                    if val is not None and base is not None:
                        deltas.append((seed, (val - base) * 100.0))
                if not deltas:
                    continue
                ys = [d for _, d in deltas]
                mean = sum(ys) / len(ys)
                std = (sum((d - mean) ** 2 for d in ys) / max(1, len(ys) - 1)) ** 0.5 if len(ys) > 1 else 0.0
                ax.bar(i, mean, color=COLOR.get(arm, "#888888"), width=0.62)
                ax.errorbar(i, mean, yerr=std, color="k", capsize=3, lw=1.1)
                for k, (seed, val) in enumerate(deltas):
                    ax.scatter(i + seed_offsets(len(deltas))[k], val,
                               marker=SEED_MARKERS[seeds.index(seed) % len(SEED_MARKERS)],
                               edgecolor="k", facecolor="white", zorder=5, s=26)
                ax.text(i, max(ys), f"{mean:+.2f}\nn={len(ys)}", ha="center", va="bottom", fontsize=6.8)
            ax.axhline(0.0, color="k", lw=1.0, ls="--")
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels([LABEL.get(a, a) for a in arms], fontsize=7.5)
            ax.set_ylabel("Δ val F1 (pp)")
            ax.set_title(f"paired Δ {base_title} (mean±std, per-seed dots)")
    fig.tight_layout()
    f1_path = out / "p2_val_f1.png"
    fig.savefig(f1_path, dpi=150)
    fig_pairs = out / "p2_paired_deltas.png"
    fig.savefig(fig_pairs, dpi=150)
    plt.close(fig)
    print(f"wrote {f1_path} and {fig_pairs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
