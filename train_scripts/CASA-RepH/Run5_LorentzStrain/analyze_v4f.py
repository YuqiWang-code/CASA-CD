"""Analyze V4-F paired results: per-arm means, paired deltas, interaction.

Reads v4f_runs.csv (collect_v4f.py output); writes analysis_v4f.md.
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "results" / "v4f_runs.csv"
OUT = HERE / "results" / "analysis_v4f.md"
ARMS = ["none", "e-la-c-plain", "e-la-c-rep", "h-la-c-plain", "h-la-c-rep"]


def load():
    rows = []
    if not CSV.exists():
        return rows
    with CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = (r.get("val_f1") or r.get("probe_f1") or "").strip()
            if v.lower() in ("", "nan", "none"):
                continue
            try:
                rows.append({"ds": r["dataset"], "arm": r["arm"], "seed": int(r["seed"]),
                             "f1": float(v)})
            except ValueError:
                pass
    return rows


def main():
    rows = load()
    by = defaultdict(list)
    for r in rows:
        by[(r["ds"], r["arm"])].append(r["f1"])
    lines = ["# V4-F paired analysis", ""]
    lines.append("| dataset | arm | n | mean F1 | std |")
    lines.append("|---|---|---:|---:|---:|")
    for ds in ["LEVIR-CD-256", "SYSU-CD-256"]:
        for arm in ARMS:
            v = by.get((ds, arm), [])
            if v:
                lines.append(f"| {ds} | {arm} | {len(v)} | {statistics.mean(v):.5f} | "
                             f"{statistics.stdev(v) if len(v) > 1 else 0.0:.5f} |")
    lines.append("")
    pairs = [("H-Rep − H-Plain", "h-la-c-rep", "h-la-c-plain"),
             ("E-Rep − E-Plain", "e-la-c-rep", "e-la-c-plain"),
             ("H-Rep − CTRL", "h-la-c-rep", "none"),
             ("E-Rep − CTRL", "e-la-c-rep", "none"),
             ("H-Plain − E-Plain", "h-la-c-plain", "e-la-c-plain")]
    for ds in ["LEVIR-CD-256", "SYSU-CD-256"]:
        lines.append(f"## {ds} paired deltas (pp)")
        lines.append("")
        lines.append("| pair | seeds | mean Δ (pp) | sd (pp) |")
        lines.append("|---|---:|---:|---:|")
        per = defaultdict(dict)
        for r in rows:
            if r["ds"] == ds:
                per[r["seed"]][r["arm"]] = r["f1"]
        for name, a, b in pairs:
            ds_seeds = sorted(k for k, v in per.items() if a in v and b in v)
            deltas = [(per[s][a] - per[s][b]) * 100 for s in ds_seeds]
            if deltas:
                sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
                lines.append(f"| {name} | {len(deltas)} | {statistics.mean(deltas):+.3f} | {sd:.3f} |")
        # interaction: (Hrep-Hplain) - (Erep-Eplain)
        ds_seeds = sorted(k for k, v in per.items() if {"h-la-c-rep", "h-la-c-plain", "e-la-c-rep", "e-la-c-plain"} <= set(v))
        inter = [((per[s]["h-la-c-rep"] - per[s]["h-la-c-plain"]) -
                  (per[s]["e-la-c-rep"] - per[s]["e-la-c-plain"])) * 100 for s in ds_seeds]
        if inter:
            lines.append(f"| interaction (ΔH−ΔE) | {len(inter)} | {statistics.mean(inter):+.3f} | "
                         f"{(statistics.stdev(inter) if len(inter) > 1 else 0.0):.3f} |")
        lines.append("")
    lines.append("Notes: single-seed rows give no sd; do not claim stability before 3 seeds. "
                 "All values are val-probe F1 at best val F1 epoch, test never used.")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
