"""Aggregate CurvedRepV9 result JSONs by suite and task."""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def label_from_name(stem: str, suite: str) -> tuple[str, str, str]:
    m = re.match(r"^(J2?|Jorth|Hcomm|T|S|H)_(.+)_s(\d+)$", stem)
    if not m:
        raise ValueError(stem)
    task, rest, seed = m.groups()
    if suite == "curvature":
        r = re.match(r"^s\d{4}_(.+)$", rest)
        if r:
            rest = r.group(1)
    return task, rest, seed


def summarize(suite: str, directory: Path):
    groups = defaultdict(list)
    for p in sorted(directory.glob("*.json")):
        if p.name in ("summary.json", "analysis.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        task, label, seed = label_from_name(p.stem, suite)
        groups[(task, label)].append((seed, d))
    out = {}
    for task in sorted({k[0] for k in groups}):
        print(f"\n## {suite} / {task}")
        print(f"{'label':34s} {'n':>2s} {'AUC':>7s} {'±':>6s} {'Acc':>7s} {'F1':>7s}  learned_s(mean)")
        rows = []
        for (t, label), items in sorted(groups.items()):
            if t != task:
                continue
            aucs = [d["final"]["auc"] for _, d in items]
            accs = [d["final"]["acc"] for _, d in items]
            f1s = [d["final"].get("f1", float("nan")) for _, d in items]
            ss = [d.get("learned_s") for _, d in items if d.get("learned_s")]
            s_text = ""
            if ss:
                n = len(ss[0])
                s_text = "[" + ", ".join(f"{statistics.mean(x[i] for x in ss):.3f}" for i in range(n)) + "]"
            sd = statistics.stdev(aucs) if len(aucs) > 1 else 0.0
            print(f"{label:34s} {len(items):2d} {statistics.mean(aucs):7.4f} {sd:6.4f} "
                  f"{statistics.mean(accs):7.4f} {statistics.mean(f1s):7.4f}  {s_text}")
            rows.append({"task": task, "label": label, "n": len(items),
                         "auc": statistics.mean(aucs), "auc_std": sd,
                         "acc": statistics.mean(accs), "f1": statistics.mean(f1s),
                         "learned_s": s_text,
                         "seeds": [s for s, _ in items],
                         "per_seed_auc": [round(a, 4) for a in aucs]})
        out[task] = rows
    (directory / "analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    summarize(args.suite, Path(args.dir))


if __name__ == "__main__":
    main()
