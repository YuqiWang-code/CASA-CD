"""Paired analysis for LC4R/LC5R (v2). Writes results/analysis_learning.md."""
import csv, statistics as st
from pathlib import Path

def load(fn):
    rows = list(csv.DictReader(open(fn, encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    return by

def paired(by, a, b, key):
    A = [float(r[key]) for r in by[a]]
    B = [float(r[key]) for r in by[b]]
    d = [x - y for x, y in zip(A, B)]
    m, sd = sum(d) / len(d), st.pstdev(d)
    return m, sd, d

def table(by, keys):
    out = []
    for arm, v in by.items():
        vals = []
        for k in keys:
            x = [float(r[k]) for r in v if r[k] not in ("", "nan")]
            vals.append(f"{sum(x)/len(x):.4f}" if x else "nan")
        out.append(f"| {arm} | " + " | ".join(vals) + " |")
    return out

def main():
    L = ["# LC4-R / LC5-R paired analysis (v2)", ""]
    by = load("results/lc4r_t2.csv")
    L.append("## LC4-R task2 (structure restoration) test loss, 5 seeds")
    L.append("| arm | mean | sd |")
    L.append("|---|---|---|")
    for a, v in by.items():
        x = [float(r["test_loss"]) for r in v]
        L.append(f"| {a} | {sum(x)/len(x):.6f} | {st.pstdev(x):.2e} |")
    L.append("")
    L.append("| comparison | mean diff | sd | per-seed |")
    L.append("|---|---|---|---|")
    for a, b in [("E-Rep", "E-Plain"), ("H-Rep-LC", "H-Plain-LC"),
                 ("H-Rep-Common", "H-Plain-Common"), ("H-Rep-Duplicate", "H-Plain-LC"),
                 ("H-Plain-LC", "H-Plain-Common"), ("H-Plain-LR", "H-Plain-LC"),
                 ("H-Rep-LR", "H-Plain-LR"), ("H-Rep-LR", "H-Rep-LC"),
                 ("H-Rep-LR", "E-Rep")]:
        m, sd, d = paired(by, a, b, "test_loss")
        L.append(f"| {a} - {b} | {m:.3e} | {sd:.2e} | {[round(x,7) for x in d]} |")
    L.append("")
    by = load("results/lc5r_runs.csv")
    keys = ["ap", "auroc", "f1", "iou", "weak_recall", "small_recall", "pseudo_fpr"]
    L.append("## LC5-R change detection (5 seeds)")
    L.append("| arm | " + " | ".join(keys) + " |")
    L.append("|---|" + "---|" * len(keys))
    L += table(by, keys)
    L.append("")
    L.append("| comparison | mean dAP | sd | per-seed |")
    L.append("|---|---|---|---|")
    for a, b in [("E-Rep", "E-Plain"), ("H-Rep-LC", "H-Plain-LC"),
                 ("H-Plain-LR", "H-Plain-LC"), ("H-Rep-LR", "H-Plain-LR"),
                 ("H-Rep-LR", "H-Rep-LC"), ("H-Rep-LR", "E-Rep"),
                 ("H-Rep-LR", "H-Rep-Common"), ("H-Rep-LR", "Local-D")]:
        m, sd, d = paired(by, a, b, "ap")
        L.append(f"| {a} - {b} | {m:+.4f} | {sd:.4f} | {[round(x,4) for x in d]} |")
    Path("results/analysis_learning.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote results/analysis_learning.md")

if __name__ == "__main__":
    main()
