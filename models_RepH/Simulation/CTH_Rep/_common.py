"""Shared helpers for the CTH-Rep simulation suite."""
import csv
import json
import math
from pathlib import Path

import torch

RESULTS = Path(__file__).resolve().parent / "results"
FIELDS = {}


def ensure_results():
    RESULTS.mkdir(parents=True, exist_ok=True)


def write_csv(name, rows, header=None):
    ensure_results()
    path = RESULTS / name
    if not rows:
        path.write_text("empty\n", encoding="utf-8")
        return path
    header = header or list(rows[0].keys())
    for row in rows:
        for key in row:
            if key not in header:
                header.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_text(name, text):
    ensure_results()
    path = RESULTS / name
    path.write_text(text, encoding="utf-8")
    return path


def check(rows, label, value, threshold, passed=None, **extra):
    ok = bool(value <= threshold) if passed is None else bool(passed)
    row = dict(label=label, value=float(value), threshold=float(threshold),
               passed=ok, **extra)
    rows.append(row)
    return ok


def report(title, rows, extra=""):
    failed = [r for r in rows if not r["passed"]]
    lines = [f"== {title} ==", f"checks={len(rows)} failed={len(failed)}"]
    for row in rows:
        state = "PASS" if row["passed"] else "FAIL"
        lines.append(f"{state}\t{row['label']}\tvalue={row['value']:.6g}"
                     f"\tthreshold={row['threshold']:.6g}")
    lines.append(extra)
    text = "\n".join(lines) + "\n"
    print(text)
    write_text(f"{title.split()[0].lower()}_summary.txt", text)
    return len(failed) == 0


def random_features(groups, dim, height, width, batch=2, scale=0.5, seed=0,
                    dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(batch, groups, dim, height, width, generator=generator,
                    dtype=torch.float64) * scale
    return z.to(dtype)
